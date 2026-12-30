"""
Architectures du Livrable 1 (propriétaire : P2).
Convention : entrée = images brutes 0..255 ; prétraitement INCLUS dans le modèle ;
sortie softmax sur n_classes (labels entiers, sparse_categorical_crossentropy).
Binaire = n_classes=2, multi-5 = 5, multi-4 = 4 : même interface partout.
"""
from tensorflow import keras
from tensorflow.keras import layers

from src import config as cfg


def _augmentation_block():
    return keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(0.05),
                             layers.RandomZoom(0.1)], name="data_augmentation")


def build_cnn_scratch(input_shape=cfg.IMG_SHAPE, n_classes=cfg.N_CLASSES, dropout=0.3, augment=False):
    """Rescaling -> 3 x [Conv2D + MaxPool] -> Dropout -> GAP -> Dense(128) -> Dropout -> softmax."""
    inputs = keras.Input(shape=input_shape, name="image")
    x = _augmentation_block()(inputs) if augment else inputs
    x = layers.Rescaling(1.0 / 255, name="rescaling")(x)
    for i, filters in enumerate((16, 32, 64), start=1):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu", name=f"conv{i}")(x)
        x = layers.MaxPooling2D(name=f"pool{i}")(x)
    x = layers.Dropout(dropout, name="dropout_conv")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense")(x)
    x = layers.Dropout(dropout, name="dropout_dense")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="cnn_scratch")


_BACKBONES = {
    "vgg19": (keras.applications.VGG19, keras.applications.vgg19.preprocess_input, 224),
    "inception_v3": (keras.applications.InceptionV3, keras.applications.inception_v3.preprocess_input, 299),
}


def build_transfer_model(backbone="vgg19", input_shape=cfg.IMG_SHAPE, n_classes=cfg.N_CLASSES,
                         weights=cfg.IMAGENET_WEIGHTS, head_units=256, dropout=0.5, augment=False):
    """Backbone ImageNet GELÉ + tête (GAP -> Dense -> Dropout -> softmax)."""
    base_cls, preprocess, native = _BACKBONES[backbone]
    if input_shape[0] != native:
        print(f"[warn] {backbone} est prévu pour {native}x{native}, vous utilisez {input_shape[0]}x{input_shape[1]}.")
    base = base_cls(weights=weights, include_top=False, input_shape=input_shape)
    base.trainable = False

    inputs = keras.Input(shape=input_shape, name="image")
    x = _augmentation_block()(inputs) if augment else inputs
    x = layers.Lambda(preprocess, name=f"{backbone}_preprocess")(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(head_units, activation="relu", name="dense")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(n_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name=f"{backbone}_tl")


def unfreeze_top_layers(model, n_layers=4):
    """Fine-tuning : dégèle les n dernières couches du backbone (BatchNorm gelées). Recompiler ensuite (lr 1e-5)."""
    base = next(l for l in model.layers if isinstance(l, keras.Model))
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    print(f"[fine-tuning] {sum(l.trainable for l in base.layers)} couches entraînables sur {len(base.layers)}")
    return model
