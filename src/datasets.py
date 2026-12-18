"""Use the same audited Phase 1 crops for all three classification strategies."""

import errno
import gc
import time
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import (
    BATCH_SIZE, CLASS_NAMES, CROP_PATH, DATA_DIR, IMG_SIZE, REPO_ROOT, SEED,
    SPLIT_PATH, SPLITS,
)
from .preprocessing import load_rgb, load_sample

STRATEGIES = {
    "Binary": ["photo", "not_photo"],
    "multi4": [name for name in CLASS_NAMES if name != "schematics"],
    "multi5": CLASS_NAMES,
}


def load_partitions(strategy):
    """Return crop rows with integer labels, keeping the original class for analysis."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Choose one of {list(STRATEGIES)}.")
    if not CROP_PATH.is_file():
        raise FileNotFoundError("Run 02_preprocessing.ipynb once to create phase1_crops.csv.")

    df = pd.read_csv(CROP_PATH)
    shared = pd.read_csv(SPLIT_PATH).set_index("relative_path", verify_integrity=True)
    # A local CSV can survive a branch switch or a change to the dataset location.
    assigned = shared.reindex(df["relative_path"]).reset_index()
    if (not assigned.equals(df[assigned.columns])
            or df.duplicated(["relative_path", "crop_index"]).any()
            or not df["image_path"].str.startswith(
                (DATA_DIR.as_posix() + "/", "data/processed/corrected/")
            ).all()):
        raise ValueError("Local crops disagree with the shared split or location. Rerun 02_preprocessing.ipynb.")

    names = STRATEGIES[strategy]
    if strategy == "Binary":
        df["label"] = df["class_name"].ne("photo").astype("int32")
    else:
        df = df.loc[df["class_name"].isin(names)].copy()
        mapping = {name: index for index, name in enumerate(names)}
        df["label"] = df["class_name"].map(mapping).astype("int32")

    return {part: df.loc[df["split"].eq(part)].reset_index(drop=True) for part in SPLITS}


def _dataset(rows, size, batch_size, n_classes, training):
    # Shuffle lightweight indices before decoding. Validation and test keep CSV order.
    samples = list(rows.itertuples(index=False))
    dataset = tf.data.Dataset.range(len(samples))
    if training:
        dataset = dataset.shuffle(len(samples), seed=SEED, reshuffle_each_iteration=True)

    def read(index):
        row = samples[int(index)]
        return load_sample(row, REPO_ROOT, size), np.int32(row.label)

    def decode(index):
        pixels, label = tf.numpy_function(read, [index], [tf.uint8, tf.int32])
        pixels.set_shape((size, size, 3))
        label.set_shape(())
        return pixels, tf.one_hot(label, depth=n_classes)

    return dataset.map(decode, num_parallel_calls=2, deterministic=True).batch(batch_size).prefetch(1)


def load_datasets(strategy, *, size=IMG_SIZE[0], batch_size=BATCH_SIZE):
    """Return (rows, datasets) keyed by train, val and test. Labels are one-hot in TF."""
    if size < 1 or batch_size < 1:
        raise ValueError("Image size and batch size must be positive.")
    rows = load_partitions(strategy)
    datasets = {
        part: _dataset(frame, size, batch_size, len(STRATEGIES[strategy]), part == "train")
        for part, frame in rows.items()
    }
    return rows, datasets


def ordered_pixels(rows, size):
    """Decode one original at a time into a preallocated batch of small RGB crops."""
    batch = np.empty((len(rows), size, size, 3), dtype=np.uint8)
    for i, row in enumerate(rows.itertuples(index=False)):
        try:
            batch[i] = load_sample(row, REPO_ROOT, size)
            continue
        except (MemoryError, OSError) as exc:
            if isinstance(exc, OSError) and exc.errno != errno.ENOMEM:
                raise
        # A mounted file read can fail during JPEG decoding. Retry with smaller
        # reads before Pillow allocates the decoded source image.
        gc.collect()
        time.sleep(0.5)
        box = (row.left_px, row.top_px, row.right_px, row.bottom_px)
        try:
            with BytesIO() as data:
                with (REPO_ROOT / row.image_path).open("rb", buffering=0) as source:
                    while block := source.read(16384):
                        data.write(block)
                data.seek(0)
                batch[i] = load_rgb(data, size, box)
        except (MemoryError, OSError) as exc:
            raise RuntimeError(
                f"Image read failed again: {row.image_path}. Free host RAM and retry this cell. "
                "Completed feature chunks are preserved."
            ) from exc
    return batch


def cached_features(encoder, rows, directory, *, size, batch_size, chunk_size=1024):
    """Extract pooled features in manifest order for a frozen, deterministic encoder.

    Separate chunks let an interrupted run reuse complete work. The cache key
    includes encoder weights, preprocessing, image size and ordered crop rows.
    """
    if encoder.trainable_weights:
        raise ValueError("Freeze the feature extractor before caching.")
    if min(size, batch_size, chunk_size) < 1 or rows.empty:
        raise ValueError("Expected positive sizes and at least one crop.")
    directory.mkdir(parents=True, exist_ok=True)
    signature = sha256(encoder.to_json().encode())
    signature.update(str(size).encode())
    for weight in encoder.weights:
        signature.update(weight.numpy().tobytes())

    width = int(encoder.output_shape[-1])
    features = np.empty((len(rows), width), dtype=np.float32)
    for start in range(0, len(rows), chunk_size):
        block = rows.iloc[start:start + chunk_size]
        key = signature.copy()
        key.update(block.to_csv(index=False, lineterminator="\n").encode())
        path = directory / f"{start:06d}-{key.hexdigest()[:20]}.npy"
        cached = path.is_file()
        if cached:
            values = np.load(path, allow_pickle=False)
        else:
            # Avoid parallel full-resolution decoders and tf.data prefetch on Docker mounts.
            values = features[start:start + len(block)]
            for offset in range(0, len(block), batch_size):
                pixels = ordered_pixels(block.iloc[offset:offset + batch_size], size)
                values[offset:offset + len(pixels)] = encoder(pixels, training=False).numpy()
        if values.shape != (len(block), width) or not np.isfinite(values).all():
            raise ValueError(f"Invalid features for {path.name}.")
        if not cached:
            temp = path.with_suffix(".tmp.npy")
            np.save(temp, values, allow_pickle=False)
            temp.replace(path)
        stop = start + len(block)
        features[start:stop] = values
        action = "reused" if cached else "extracted"
        print(f"{stop:,}/{len(rows):,} crops | {action} {len(block):,}", flush=True)
    return features
