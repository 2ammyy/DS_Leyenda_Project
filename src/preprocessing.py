"""Phase 1 preparation. Source paths are dataset-relative, image paths repo-relative."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import PurePosixPath
from shutil import copyfile

import numpy as np
import pandas as pd
from PIL import Image


def load_retained(path, expected_counts, min_side_px):
    """Check the EDA handoff before creating any training samples."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing shared EDA metadata. Restore {path} from Git.")
    df = pd.read_csv(path)
    required = {
        "relative_path", "class_name", "width_px", "height_px", "size_bytes",
        "format", "color_mode", "sha256",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing EDA columns: {sorted(missing)}")
    if df.drop(columns="sha256").isna().any().any():
        raise ValueError("Incomplete EDA metadata. Check the export in section 9.2.")
    counts = df["class_name"].value_counts().to_dict()
    if counts != expected_counts:
        raise ValueError(f"Class counts differ from the approved EDA: {counts}")
    if not df["relative_path"].is_unique:
        raise ValueError("Repeated source paths in the EDA export.")
    if (df[["width_px", "height_px"]] < min_side_px).any().any():
        raise ValueError("A source falls below the EDA resolution threshold.")

    # Equal files must have equal byte sizes. EDA hashed only those candidates.
    repeated = df["size_bytes"].duplicated(keep=False)
    if df.loc[repeated, "sha256"].isna().any() or not df["sha256"].dropna().is_unique:
        raise ValueError("Missing or repeated candidate hashes. Check EDA section 8.")
    for row in df.itertuples(index=False):
        path = PurePosixPath(row.relative_path)
        if (len(path.parts) < 2 or path.parts[0] != row.class_name
                or ".." in path.parts or "\\" in row.relative_path or ":" in row.relative_path):
            raise ValueError(f"Invalid dataset-relative path: {row.relative_path}")
    return df.sort_values("relative_path", ignore_index=True)


def split_sources(df_clean, *, seed, val_fraction, test_fraction):
    """Shuffle sorted paths within each original class, then reserve both holdouts."""
    if min(val_fraction, test_fraction) <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Training, validation and test fractions must all be positive.")
    if not df_clean["relative_path"].is_unique:
        raise ValueError("Split the unique source images before generating any crops.")
    df = df_clean.sort_values("relative_path", ignore_index=True)
    rng = np.random.default_rng(seed)
    df["split"] = "train"
    for name, group in df.groupby("class_name", sort=True):
        n_val = round(len(group) * val_fraction)
        n_test = round(len(group) * test_fraction)
        if min(n_val, n_test, len(group) - n_val - n_test) < 1:
            raise ValueError(f"Too few images to stratify {name} with these fractions.")
        order = rng.permutation(group.index)
        df.loc[order[:n_val], "split"] = "val"
        df.loc[order[n_val:n_val + n_test], "split"] = "test"
    return df


def _rgb(image):
    """Use the same white background as the EDA quality checks."""
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", image.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def _prepare_file(row, raw_dir, cache_dir):
    source = raw_dir / row.relative_path
    try:
        size = source.stat().st_size
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Missing original {source}. Check LEYENDA_DATA_DIR and the five class folders."
        ) from error
    if size != row.size_bytes:
        raise ValueError(f"File size changed since EDA: {row.relative_path}")

    suffix = {"JPEG": ".jpg", "PNG": ".png"}.get(row.format)
    compatible = suffix is not None and row.color_mode in {"RGB", "L"}
    if compatible and row.format == "PNG":
        # A PNG can have a transparency key even without a separate alpha channel.
        with Image.open(source) as image:
            compatible = "transparency" not in image.info
    if compatible and source.suffix.lower() == suffix:
        return source, "reused"

    # Retain the original filename in the cache key to avoid stem collisions.
    target = cache_dir / (row.relative_path + (suffix if compatible else ".png"))
    target.parent.mkdir(parents=True, exist_ok=True)
    if compatible:
        copyfile(source, target)
        return target, "extension corrected"
    with Image.open(source) as image:
        _rgb(image).save(target, format="PNG")
    return target, "converted to RGB PNG"


def prepare_files(df_split, *, repo_root, raw_dir, cache_dir):
    """Reuse compatible originals and write only the exceptions to a local cache."""
    prepared = []
    for row in df_split.itertuples(index=False):
        path, action = _prepare_file(row, raw_dir, cache_dir)
        prepared.append((path.relative_to(repo_root).as_posix(), action))
    df = df_split.copy()
    df[["image_path", "action"]] = pd.DataFrame(prepared, index=df.index)
    return df


def square_boxes(width, height, *, multi_crop=False):
    """Return non-overlapping Pillow boxes (left, top, right, bottom) in pixels."""
    side, length = sorted((width, height))
    if side <= 0:
        raise ValueError("Image dimensions must be positive.")
    count = min(3, length // side) if multi_crop else 1
    gap = length - side
    if count == 1:
        offsets = [gap // 2]
    else:
        # Spread squares across the full long axis, even for extreme panoramas.
        offsets = [i * gap // (count - 1) for i in range(count)]
    if width >= height:
        return [(x, 0, x + side, side) for x in offsets]
    return [(0, y, side, y + side) for y in offsets]


def plan_crops(df_prepared):
    """Create lightweight sample rows. All views inherit their source split."""
    records = []
    for row in df_prepared.itertuples(index=False):
        eligible = row.split == "train" and row.class_name != "schematics"
        boxes = square_boxes(row.width_px, row.height_px, multi_crop=eligible)
        for index, box in enumerate(boxes):
            records.append((
                row.relative_path, row.image_path, row.class_name, row.split, index, *box
            ))
    return pd.DataFrame(records, columns=[
        "relative_path", "image_path", "class_name", "split", "crop_index",
        "left_px", "top_px", "right_px", "bottom_px",
    ])


def validate_crops(df_prepared, df_crops):
    """Reject missing sources, changed assignments and invalid crop geometry."""
    sources = df_prepared.set_index("relative_path", verify_integrity=True)
    if not sources["image_path"].is_unique or set(sources["split"]) != {"train", "val", "test"}:
        raise ValueError("Check the prepared paths and split names.")
    counts = df_crops.groupby("relative_path").size()
    if set(counts.index) != set(sources.index):
        raise ValueError("Crop and source manifests cover different images.")
    dims = sources[["width_px", "height_px"]]
    allowed = sources["split"].eq("train") & sources["class_name"].ne("schematics")
    expected = (dims.max(axis=1) // dims.min(axis=1)).clip(upper=3).where(allowed, 1)
    if not counts.reindex(sources.index).eq(expected).all():
        raise ValueError("Unexpected crop count. Check multi-crop eligibility.")

    ordered = df_crops.sort_values(["relative_path", "crop_index"], ignore_index=True)
    original = sources.loc[ordered["relative_path"]].reset_index(drop=True)
    for column in ("class_name", "split", "image_path"):
        if not ordered[column].equals(original[column]):
            raise ValueError(f"A crop changed its source {column}.")
    left, top = ordered["left_px"], ordered["top_px"]
    right, bottom = ordered["right_px"], ordered["bottom_px"]
    width, height = original["width_px"], original["height_px"]
    side = np.minimum(width, height)
    valid = ((left >= 0) & (top >= 0) & (right <= width) & (bottom <= height)
             & (right - left == side) & (bottom - top == side))
    single = ~ordered["relative_path"].duplicated(keep=False)
    centered = (left == (width - side) // 2) & (top == (height - side) // 2)
    same = ordered["relative_path"].eq(ordered["relative_path"].shift())
    overlap = same & (left < right.shift()) & (top < bottom.shift())
    if not valid.all() or not centered[single].all() or overlap.any():
        raise ValueError("Invalid bounds, off-center single crop or overlapping crops.")


def load_rgb(path, size, box=None):
    """Return one square RGB uint8 array. With no box, use the inference center crop."""
    with Image.open(path) as image:
        if box is None:
            box = square_boxes(*image.size)[0]
        left, top, right, bottom = box
        if not (0 <= left < right <= image.width and 0 <= top < bottom <= image.height
                and right - left == bottom - top):
            raise ValueError(f"Invalid square crop {box} for {path}")
        # A square RGB source already is the requested crop. Avoid two full-size copies.
        if box == (0, 0, *image.size) and image.mode == "RGB" and "transparency" not in image.info:
            return np.asarray(image.resize((size, size), Image.Resampling.LANCZOS))
        crop = image.crop(box)
        image.close()

    with crop:
        if crop.mode == "RGB" and "transparency" not in crop.info:
            return np.asarray(crop.resize((size, size), Image.Resampling.LANCZOS))
        with _rgb(crop) as rgb:
            return np.asarray(rgb.resize((size, size), Image.Resampling.LANCZOS))


def load_sample(row, repo_root, size):
    """Read a crop manifest row from itertuples() or iloc without loading its peers."""
    box = (row.left_px, row.top_px, row.right_px, row.bottom_px)
    return load_rgb(repo_root / row.image_path, size, box)


def audit_crops(df_crops, repo_root, *, size, workers):
    """Fingerprint the actual RGB inputs using a bounded number of image decoders."""
    def inspect(row):
        pixels = load_sample(row, repo_root, size)
        uniform = bool(np.all(pixels == pixels[0, 0]))
        return sha256(pixels.tobytes()).hexdigest(), uniform

    # Sorting before the parallel read makes the retained copy independent of split
    # and thread completion order. Each worker returns only a digest and a flag.
    ordered = df_crops.sort_values(["relative_path", "crop_index"], ignore_index=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(inspect, ordered.itertuples(index=False)))
    ordered[["pixel_sha256", "uniform_rgb"]] = pd.DataFrame(results)
    ordered["audit_size_px"] = size
    return ordered


def filter_crops(df_audit):
    """Keep the first nonuniform view per pixel hash and log every exclusion."""
    audited = df_audit.sort_values(["relative_path", "crop_index"], ignore_index=True)
    valid = audited.loc[~audited["uniform_rgb"]]
    groups = valid.groupby("pixel_sha256")
    if groups["class_name"].nunique().gt(1).any():
        raise ValueError("Identical nonblank crops have conflicting labels. Review before export.")

    representatives = valid.drop_duplicates("pixel_sha256")
    excluded = audited.drop(index=representatives.index).copy()
    excluded["reason"] = np.where(excluded["uniform_rgb"], "uniform_rgb", "duplicate")
    lookup = representatives.set_index("pixel_sha256")
    for column in ("relative_path", "crop_index", "split"):
        excluded[f"kept_{column}"] = excluded["pixel_sha256"].map(lookup[column])
    excluded["kept_crop_index"] = excluded["kept_crop_index"].astype("Int64")
    model_rows = representatives.drop(columns=["pixel_sha256", "uniform_rgb", "audit_size_px"])
    return model_rows.reset_index(drop=True), excluded.reset_index(drop=True)
