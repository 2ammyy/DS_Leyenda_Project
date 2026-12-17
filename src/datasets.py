"""Use the same audited Phase 1 crops for all three classification strategies."""

import numpy as np
import pandas as pd
import tensorflow as tf

from .config import (
    BATCH_SIZE, CLASS_NAMES, CROP_PATH, DATA_DIR, IMG_SIZE, REPO_ROOT, SEED,
    SPLIT_PATH, SPLITS,
)
from .preprocessing import load_sample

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
