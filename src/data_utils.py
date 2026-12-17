import hashlib
import pathlib
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = (224, 224)   # adapte selon l'architecture (224 pour VGG/Inception)
BATCH_SIZE = 32
SEED = 42
DATA_DIR = pathlib.Path("data/raw/dataset_livrable_1")

# Ordre alphabétique imposé par image_dataset_from_directory :
# ['painting', 'photo', 'schematics', 'sketch', 'text']
CLASS_NAMES = ['painting', 'photo', 'schematics', 'sketch', 'text']
PHOTO_IDX = CLASS_NAMES.index('photo')  # = 1


def count_images(data_dir=DATA_DIR):
    """EDA : nombre d'images par classe."""
    counts = {}
    for c in CLASS_NAMES:
        counts[c] = len(list((pathlib.Path(data_dir) / c).glob("*")))
    return counts


def load_multiclass(data_dir=DATA_DIR, img_size=IMG_SIZE, batch_size=BATCH_SIZE,
                    val_split=0.2, seed=SEED, label_mode="categorical"):
    """Charge le dataset en 5 classes (train + val)."""
    train_ds, val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="both",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode=label_mode,
    )
    return train_ds, val_ds


def _to_binary(image, label):
    """Mapping 5 classes one-hot -> binaire photo / pas photo.
    label shape (5,) -> (2,) : [photo, pas_photo]
    """
    is_photo = label[..., PHOTO_IDX:PHOTO_IDX + 1]   # (1,)
    not_photo = 1.0 - is_photo
    return image, tf.concat([is_photo, not_photo], axis=-1)


def load_binary(data_dir=DATA_DIR, img_size=IMG_SIZE, batch_size=BATCH_SIZE,
                val_split=0.2, seed=SEED):
    """Charge le dataset en binaire (photo=0, pas photo=1) par mapping."""
    train_multi, val_multi = load_multiclass(
        data_dir, img_size, batch_size, val_split, seed, label_mode="categorical"
    )
    train_bin = train_multi.map(_to_binary)
    val_bin = val_multi.map(_to_binary)
    return train_bin, val_bin


def compute_class_weights(dataset, n_classes):
    """Calcule les class_weight pour compenser le déséquilibre.
    dataset : tf.data.Dataset avec labels one-hot ou int.
    """
    labels = []
    for _, y in dataset.unbatch():
        labels.append(int(np.argmax(y.numpy())))
    labels = np.array(labels)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(n_classes),
        y=labels,
    )
    return dict(enumerate(weights))


## Zahra : 
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"
}


def find_dataset_directory(repo_root):
    """Repère les images à côté du dépôt ou dans son dossier data."""
    candidates = [repo_root.parent / "dataset", repo_root / DATA_DIR]

    for candidate in candidates:
        if all((candidate / category).is_dir() for category in CLASS_NAMES):
            return candidate

    searched = "\n".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Dossiers attendus : {', '.join(CLASS_NAMES)}.\n"
        f"Emplacements vérifiés :\n{searched}"
    )


def index_images(data_dir, class_names=CLASS_NAMES):
    """Catalogue les images lisibles et retire les fichiers identiques."""
    records = []
    unreadable = []
    visited_paths = set()

    for label, source in enumerate(class_names):
        folder = Path(data_dir) / source
        if not folder.is_dir():
            raise FileNotFoundError(f"Dossier absent pour {source} : {folder.resolve()}")

        count_before = len(records)

        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            path = path.resolve()
            if path in visited_paths:
                raise ValueError(f"Image référencée dans plusieurs dossiers : {path}")
            visited_paths.add(path)

            try:
                with Image.open(path) as image:
                    image.load()
                with path.open("rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest()
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                unreadable.append({"path": str(path), "error": str(error)})
                continue

            records.append({
                "path": str(path),
                "source": source,
                "label": label,
                "sha256": digest,
            })

        if len(records) == count_before:
            raise ValueError(f"Aucune image lisible dans {folder.resolve()}")

    catalog = pd.DataFrame(records)
    conflicting = catalog.groupby("sha256")["source"].transform("nunique").gt(1)

    if conflicting.any():
        examples = catalog.loc[conflicting, ["source", "path"]].head(6)
        raise ValueError(
            f"Doublons entre catégories à vérifier :\n"
            f"{examples.to_string(index=False)}"
        )

    unique_images = catalog.drop_duplicates("sha256").reset_index(drop=True)
    unreadable_images = pd.DataFrame(unreadable, columns=["path", "error"])
    duplicate_count = len(catalog) - len(unique_images)

    return unique_images, unreadable_images, duplicate_count


def split_catalog(catalog, validation_fraction, test_fraction, seed):
    """Répartit les images en train, validation et test par catégorie d’origine."""
    holdout_fraction = validation_fraction + test_fraction
    if validation_fraction <= 0 or test_fraction <= 0 or holdout_fraction >= 1:
        raise ValueError(
            "Chaque fraction doit être positive et leur somme inférieure à 1."
        )

    try:
        train, holdout = train_test_split(
            catalog,
            test_size=holdout_fraction,
            stratify=catalog["source"],
            random_state=seed,
        )
        validation, test = train_test_split(
            holdout,
            test_size=test_fraction / holdout_fraction,
            stratify=holdout["source"],
            random_state=seed,
        )
    except ValueError as error:
        raise ValueError(
            "Effectifs insuffisants pour les partitions stratifiées."
        ) from error

    splits = {"train": train, "validation": validation, "test": test}
    expected_sources = set(catalog["source"])

    for name, rows in splits.items():
        if set(rows["source"]) != expected_sources:
            raise ValueError(f"Catégories absentes de {name}. Augmenter les effectifs.")

    return {name: rows.reset_index(drop=True) for name, rows in splits.items()}


def to_rgb_white(image):
    """Convertit en RGB en posant les images transparentes sur un fond blanc.

    Un simple .convert("RGB") ignore la transparence : selon le fichier, les zones
    transparentes peuvent devenir noires.
    """
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(background, image)
    return image.convert("RGB")


def load_rgb_image(path, image_size):
    """Redimensionne une image RGB en gardant ses proportions."""
    height, width = image_size

    with Image.open(path) as image:
        rgb = to_rgb_white(image)
        resized = ImageOps.pad(
            rgb,
            (width, height),
            method=Image.Resampling.BILINEAR,
            color="white",
        )
        return np.asarray(resized, dtype=np.float32)


def load_binary_partition(
    rows,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    *,
    shuffle=False,
    seed=SEED,
):
    """Charge une partition et convertit ses catégories en Photo / Non-photo."""
    paths = rows["path"].to_numpy(dtype=str)
    labels = rows["label"].to_numpy(dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def read_image(path_bytes):
        return load_rgb_image(path_bytes.decode("utf-8"), image_size)

    @tf.autograph.experimental.do_not_convert
    def decode(path, label):
        image = tf.numpy_function(read_image, [path], tf.float32)
        image.set_shape((*image_size, 3))
        return _to_binary(image, tf.one_hot(label, depth=len(CLASS_NAMES)))

    if shuffle:
        dataset = dataset.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)

    dataset = dataset.map(
        decode, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True
    )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_partitions(csv_path, data_dir):
    """Relit le découpage produit par le notebook EDA (partitions.csv)."""
    manifest = pd.read_csv(csv_path)
    manifest["path"] = manifest["path"].map(
        lambda p: str((Path(data_dir) / p).resolve())
    )
    return {
        name: manifest[manifest["partition"] == name].reset_index(drop=True)
        for name in ("train", "validation", "test")
    }