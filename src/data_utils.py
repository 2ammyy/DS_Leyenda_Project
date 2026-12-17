import pathlib
import numpy as np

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
    import tensorflow as tf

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
    import tensorflow as tf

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
    from sklearn.utils.class_weight import compute_class_weight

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
