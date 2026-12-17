"""Phase 1 defaults shared by notebooks and loaders."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = REPO_ROOT / ".env"

# Default installations can run without an environment file or an extra package.
if ENV_PATH.is_file():
    from dotenv import load_dotenv

    load_dotenv(ENV_PATH, override=False, encoding="utf-8-sig")


def _positive_int(name, default):
    value = os.getenv(name, str(default))
    if not value.isdecimal() or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer. Check your .env file.")
    return int(value)


DATA_DIR = Path(os.getenv("LEYENDA_DATA_DIR", "data/raw/dataset_livrable_1"))
if DATA_DIR.anchor or DATA_DIR == Path("."):
    raise ValueError("Set LEYENDA_DATA_DIR to a folder relative to the repository root.")
BATCH_SIZE = _positive_int("LEYENDA_BATCH_SIZE", 32)
AUDIT_WORKERS = _positive_int("LEYENDA_AUDIT_WORKERS", 4)

# These values define the shared experiment. Local overrides would change comparisons.
SEED = 42
CLASS_NAMES = ["painting", "photo", "schematics", "sketch", "text"]
IMG_SIZE = (224, 224)
SPLITS = ["train", "val", "test"]
SHARED_DIR = REPO_ROOT / "data" / "model_ready"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
EDA_PATH = SHARED_DIR / "eda_retained.csv"
SPLIT_PATH = SHARED_DIR / "phase1_splits.csv"
CROP_PATH = PROCESSED_DIR / "phase1_crops.csv"
EXCLUSION_PATH = PROCESSED_DIR / "phase1_crop_exclusions.csv"
