"""
Chargement des données (stratégie MULTI-5, version P2 autonome).
Un SEUL fichier splits/splits.csv (path, class, label, split), généré une fois puis versionné :
tout le monde (binaire, multi-5, multi-4) lit les mêmes images en train / val / test.
"""
import pathlib
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src import config as cfg

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _is_readable(path):
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def build_splits(data_dir=cfg.DATA_DIR, out_csv=cfg.SPLITS_CSV, overwrite=False, check_images=True):
    """Crée (ou recharge) le split stratifié train/val/test. Si le CSV existe, il est rechargé tel quel."""
    out_csv = pathlib.Path(out_csv)
    if out_csv.exists() and not overwrite:
        print(f"[splits] {out_csv} existe déjà -> rechargé (non régénéré).")
        return pd.read_csv(out_csv)

    data_dir = pathlib.Path(data_dir)
    found = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    assert found == cfg.CLASS_NAMES, f"Dossiers trouvés {found} != attendus {cfg.CLASS_NAMES}"

    rows, skipped = [], []
    for label, cls in enumerate(cfg.CLASS_NAMES):
        for f in sorted((data_dir / cls).rglob("*")):
            if not f.is_file():
                continue
            if f.suffix.lower() not in VALID_EXT:
                skipped.append((str(f), "extension non supportée"))
                continue
            if check_images and not _is_readable(f):
                skipped.append((str(f), "illisible"))
                continue
            rows.append({"path": f.relative_to(data_dir).as_posix(), "class": cls, "label": label})
    df = pd.DataFrame(rows)
    if skipped:
        print(f"[splits] {len(skipped)} fichier(s) ignoré(s), ex. : {skipped[:3]}")

    train_df, rest_df = train_test_split(df, test_size=cfg.VAL_SIZE + cfg.TEST_SIZE,
                                         stratify=df["label"], random_state=cfg.SEED)
    val_df, test_df = train_test_split(rest_df, test_size=cfg.TEST_SIZE / (cfg.VAL_SIZE + cfg.TEST_SIZE),
                                       stratify=rest_df["label"], random_state=cfg.SEED)
    out = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"),
                     test_df.assign(split="test")]).sort_values("path").reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"[splits] {out_csv} créé : {len(out)} images")
    return out


def count_table(df):
    """Tableau classes x splits (EDA / vérification du stratifié)."""
    return pd.crosstab(df["class"], df["split"], margins=True)[["train", "val", "test", "All"]]


def _decode(path, label, img_size):
    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)  # force RGB (gris -> 3 canaux)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, (img_size, img_size))                    # float32, 0..255
    return img, label


# ---------------------------------------------------------------------------
# Les 3 stratégies de classification demandées par le prof.
# Toutes lisent le MÊME splits.csv : seules les étiquettes (et le filtre) changent.
#   binary : photo (0) / non_photo (1)
#   multi5 : painting, photo, schematics, sketch, text
#   multi4 : multi5 sans les schémas (optionnelle)
# ---------------------------------------------------------------------------
_NAMES4 = [c for c in cfg.CLASS_NAMES if c != "schematics"]
STRATEGIES = {
    "binary": {"class_names": ["photo", "non_photo"],
               "map": lambda c: 0 if c == "photo" else 1},
    "multi5": {"class_names": list(cfg.CLASS_NAMES),
               "map": lambda c: cfg.CLASS_NAMES.index(c)},
    "multi4": {"class_names": _NAMES4,
               "map": lambda c: None if c == "schematics" else _NAMES4.index(c)},
}


def class_names_for(strategy):
    """Noms des classes (dans l'ordre des labels entiers) pour une stratégie."""
    return list(STRATEGIES[strategy]["class_names"])


def split_frame(split, strategy="multi5", splits_csv=cfg.SPLITS_CSV):
    """Lignes du splits.csv pour un jeu ('train'|'val'|'test'), avec la colonne 'y' = label de la stratégie.
    L'ordre est celui du fichier : pour val/test il est identique à l'ordre du tf.data.Dataset."""
    assert split in ("train", "val", "test"), split
    assert strategy in STRATEGIES, f"stratégie inconnue : {strategy} ({list(STRATEGIES)})"
    df = pd.read_csv(splits_csv)
    df = df[df["split"] == split].copy()
    df["y"] = df["class"].map(STRATEGIES[strategy]["map"])
    df = df.dropna(subset=["y"]).reset_index(drop=True)      # multi4 : retire les schémas
    df["y"] = df["y"].astype("int32")
    return df


def load_split(split, strategy="multi5", splits_csv=cfg.SPLITS_CSV, data_dir=cfg.DATA_DIR,
               img_size=cfg.IMG_SIZE, batch_size=cfg.BATCH_SIZE):
    """tf.data.Dataset (images 0-255 float32, labels entiers) pour un jeu et une stratégie.

    - train : mélangé à chaque epoch ; val/test : ordre fixe (reproductible).
    - Le prétraitement (Rescaling / preprocess_input) est fait DANS le modèle.
    """
    df = split_frame(split, strategy, splits_csv)
    paths = [str(pathlib.Path(data_dir) / p) for p in df["path"]]
    ds = tf.data.Dataset.from_tensor_slices((paths, df["y"].values))
    if split == "train":
        ds = ds.shuffle(len(df), seed=cfg.SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: _decode(p, y, img_size), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.ignore_errors()  # saute les rares fichiers corrompus (ex. BMP tronqué) au lieu de planter
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def compute_class_weights(strategy="multi5", splits_csv=cfg.SPLITS_CSV):
    """class_weight 'balanced' calculé sur le TRAIN uniquement : w_c = N / (K * N_c)."""
    y = split_frame("train", strategy, splits_csv)["y"].values
    classes = np.arange(len(STRATEGIES[strategy]["class_names"]))
    w = compute_class_weight("balanced", classes=classes, y=y)
    return {int(c): float(x) for c, x in zip(classes, w)}


def count_by_strategy(strategy="multi5", splits_csv=cfg.SPLITS_CSV):
    """Tableau classes (de la stratégie) x jeux, pour l'EDA."""
    names = class_names_for(strategy)
    rows = {}
    for sp in ("train", "val", "test"):
        vc = split_frame(sp, strategy, splits_csv)["y"].value_counts()
        rows[sp] = [int(vc.get(i, 0)) for i in range(len(names))]
    out = pd.DataFrame(rows, index=names)
    out["All"] = out.sum(axis=1)
    return out
