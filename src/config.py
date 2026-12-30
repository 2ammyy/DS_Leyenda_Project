"""
Configuration commune du projet (protocole IDENTIQUE pour les 3 personnes).
Ne modifier qu'après accord de l'équipe.
Les variables LEYENDA_* ne servent qu'aux tests rapides ; en conditions réelles ne rien définir.
"""
import os
import pathlib

SEED = 42
DATA_DIR = pathlib.Path(os.environ.get("LEYENDA_DATA_DIR", "data/raw/dataset_livrable_1"))
SPLITS_CSV = pathlib.Path("splits/splits.csv")   # À VERSIONNER (contrairement à data/)
CLASS_NAMES = ["painting", "photo", "schematics", "sketch", "text"]  # ordre alphabétique
N_CLASSES = len(CLASS_NAMES)
VAL_SIZE, TEST_SIZE = 0.15, 0.15                 # 70 / 15 / 15

IMG_SIZE = int(os.environ.get("LEYENDA_IMG_SIZE", 224))   # 224 = VGG19 ; 299 = InceptionV3
IMG_SHAPE = (IMG_SIZE, IMG_SIZE, 3)
BATCH_SIZE = 32

EPOCHS = int(os.environ.get("LEYENDA_EPOCHS", 30))
PATIENCE = 5
LR_SCRATCH = 1e-3
LR_TL = 1e-4
LR_FINETUNE = 1e-5

IMAGENET_WEIGHTS = None if os.environ.get("LEYENDA_WEIGHTS", "imagenet").lower() == "none" else "imagenet"

RESULTS_DIR = pathlib.Path("results")
LOGS_DIR = pathlib.Path("logs")
CKPT_DIR = pathlib.Path("checkpoints")
FIG_DIR = pathlib.Path("results/figures")
