# Leyenda · Phase 1 image classification

**Run [02_preprocessing.ipynb](notebooks/Phase1/02_preprocessing.ipynb) once, then open your model notebook.** [01_EDA.ipynb](notebooks/Phase1/01_EDA.ipynb) contains the analysis and the reasons for the filtering rules. You can read its saved results without running it.

## 1. Set up your images

1. Open the repository root in Jupyter or VS Code. Use the project kernel and check that `data/model_ready/` contains both `eda_retained.csv` and `phase1_splits.csv`. If either is missing, update your branch with the shared Phase 1 files.
2. Create `data/raw/` if needed. Copy the extracted `dataset_livrable_1` folder into it. The five folders directly under `data/raw/dataset_livrable_1/` must be `painting/`, `photo/`, `schematics/`, `sketch/` and `text/`.
3. In **02_preprocessing**, choose **Restart Kernel and Run All**. It runs on CPU and creates `data/processed/` automatically. Keep the originals in place because the loader still reads them.

<details>
<summary><strong>Optional settings for another dataset location or less memory</strong></summary>

Copy [.env.example](.env.example) to `.env` at the repository root. Edit only the values you need, then restart the kernel. The defaults work without this file. If your existing kernel lacks the .env reader, install `python-dotenv==1.0.1` from [requirements.txt](requirements.txt).

- `LEYENDA_DATA_DIR=../dataset` works when the five class folders are in a directory called `dataset` beside the repository. Use a path relative to the repository root and make sure your kernel can access it. Rerun preprocessing after changing the path.
- `LEYENDA_BATCH_SIZE=16` reduces training memory use. The default is 32.
- `LEYENDA_AUDIT_WORKERS=2` reduces parallel image decoding during preprocessing. The default is 4.

Git ignores `.env`, raw images and local outputs. The shared seed, class order and paths are in [src/config.py](src/config.py).

</details>

## 2. Check the outputs

Git supplies the metadata and fixed split for **30,907 original images**. Some wide or tall training images produce extra crops. The 224 × 224 pixel audit excludes 25 blank and 3 duplicate crops.

| Local output in `data/processed/` | Purpose |
| --- | --- |
| **`phase1_crops.csv`** | Use for modeling. Each row gives the image path, crop coordinates, original class and split. |
| `corrected/` | Holds 26 corrected files. The loader selects the correct file for each crop. |
| `phase1_crop_exclusions.csv` | Explains why each of the 28 excluded crops was removed. |

Expect **31,182 usable crops** across training (21,918), validation (4,631) and test (4,633). The model loader crops and resizes images on demand.

## 3. Start a model notebook

See [Binary 01 with shared crops](notebooks/Phase1/strategies/Binary/01_Binary_shared_crops.ipynb) for a complete example. Use the same loader for every strategy. It keeps all crops from one original in the same split.

**Migrating Binary 01?** Replace `prepare_binary_data` and `load_binary_partition` with `load_datasets`. Use `"val"` for validation. Calculate class weights from `rows["train"]["label"]` directly. Retrain before comparing scores because the old run used different images and splits.

<details>
<summary><strong>Show the three starter cells for any strategy</strong></summary>

**3.1. Put these imports in the first code cell and rerun it.**

```python
import sys
from pathlib import Path

import tensorflow as tf

cwd = Path.cwd()
repo_root = next(p for p in (cwd, *cwd.parents) if (p / "src/datasets.py").is_file())
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.config import SEED
from src.datasets import STRATEGIES, load_datasets
```

**3.2. Choose the strategy and image size.**

```python
STRATEGY = "Binary"  # "Binary", "multi4" or "multi5"
SIZE = 128
tf.keras.utils.set_random_seed(SEED)
```

**3.3. Load the rows and TensorFlow batches.**

```python
rows, datasets = load_datasets(STRATEGY, size=SIZE)
train_ds, val_ds, test_ds = datasets["train"], datasets["val"], datasets["test"]
images, labels = next(iter(train_ds))
print(f"RGB batch: {images.shape}. One-hot labels: {labels.shape}")
print(f"Class order: {STRATEGIES[STRATEGY]}")
```

Use `train_ds` and `validation_data=val_ds` in `model.fit`. The loader returns RGB pixels in the range 0–255 and one-hot labels for categorical cross-entropy. Normalize once and augment training only. Use `rows["test"]` to match final predictions to source images in order.

</details>

- **Binary** uses photo = 0 and non-photo = 1. The labels are already mapped.
- **multi4** excludes schematics for four-class training and scoring. Include them as non-photos in the shared binary comparison using the full Binary holdouts.
- **multi5** keeps all five classes.

Avoid raw-directory loaders and new random splits. Select the model and any threshold on validation. Evaluate the selected model once on test. Restart the kernel and run all cells before sharing your work.
