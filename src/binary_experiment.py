from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras

from .data_utils import (
    BATCH_SIZE,
    PHOTO_IDX,
    SEED,
    index_images,
    load_binary_partition,
    load_partitions,
    load_rgb_image,
    split_catalog,
)
from .eval_utils import (
    BINARY_CLASS_NAMES,
    HoldoutHistory,
    calculate_metrics,
    evaluate_model,
    save_evaluation_results,
)

IMAGE_SIZE = (128, 128)
EPOCHS = 15                       # Mettre 15 pour la comparaison finale. (c'était 2 pour les tests rapides)
PATIENCE = 4
LEARNING_RATE = 1e-3
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15


def prepare_binary_data(data_dir, split_path=None):
    """Prépare les mêmes partitions et les mêmes entrées pour les trois CNN.

    Si split_path est fourni (recommandé), on relit le découpage produit par
    l'EDA : doublons, images inutilisables et quasi-doublons y sont déjà traités.
    Sinon, on retombe sur l'ancien comportement (indexation + découpage ici).
    """
    if split_path is not None:
        partitions = load_partitions(split_path, data_dir)
        unreadable, duplicates = [], "déjà traités dans l'EDA"
        total = sum(len(rows) for rows in partitions.values())
    else:
        catalog, unreadable, duplicates = index_images(data_dir)
        partitions = split_catalog(
            catalog, VALIDATION_FRACTION, TEST_FRACTION, SEED
        )
        total = len(catalog)

    manifest = pd.concat(
        [rows.assign(partition=name) for name, rows in partitions.items()],
        ignore_index=True,
    )
    datasets = {
        name: load_binary_partition(
            rows,
            IMAGE_SIZE,
            BATCH_SIZE,
            shuffle=(name == "train"),
            seed=SEED,
        )
        for name, rows in partitions.items()
    }

    print(
        f"Retained images: {total} | "
        f"Exact duplicates removed: {duplicates} | "
        f"Unreadable files: {len(unreadable)}"
    )
    return partitions, datasets, manifest, unreadable


def _plot_images(rows, titles):
    """Affiche les images et leurs titres avec la même mise en page."""
    figure, axes = plt.subplots(
        1, len(rows), figsize=(3 * len(rows), 3), squeeze=False
    )
    for axis, path, title in zip(axes[0], rows["path"], titles):
        axis.imshow(load_rgb_image(path, IMAGE_SIZE).astype(np.uint8))
        axis.set_title(title, fontsize=9)
        axis.axis("off")

    figure.tight_layout()
    plt.show()


def show_training_examples(train_rows):
    """Montre une image d’entraînement par catégorie d’origine."""
    examples = train_rows.groupby("source").sample(n=1, random_state=SEED)
    titles = [
        f"{row.source} → {BINARY_CLASS_NAMES[int(row.label != PHOTO_IDX)]}"
        for row in examples.itertuples(index=False)
    ]
    _plot_images(examples, titles)


def train_binary_model(model, datasets, *, class_weight=None, log_dir=None):
    """Train the CNN and restore the weights with the lowest validation loss."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    holdout_history = HoldoutHistory(datasets["test"])
    callbacks = [early_stopping, holdout_history]

    if log_dir is not None:
        callbacks.append(
            keras.callbacks.TensorBoard(log_dir=str(log_dir), update_freq="epoch")
        )

    history = model.fit(
        datasets["train"],
        validation_data=datasets["validation"],
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight,
        shuffle=False,
        verbose=2,
    )

    history_table = pd.DataFrame(history.history)
    history_table.index = pd.RangeIndex(1, len(history_table) + 1, name="Epoch")
    return history, holdout_history, history_table


def evaluate_binary_model(model, datasets, train_rows):
    """Évalue le CNN et le compare à la classe majoritaire."""
    validation = evaluate_model(
        model, datasets["validation"], BINARY_CLASS_NAMES, verbose=False
    )
    test = evaluate_model(
        model, datasets["test"], BINARY_CLASS_NAMES, verbose=False
    )

    majority_class = int(train_rows["label"].ne(PHOTO_IDX).mode().iloc[0])
    baseline = calculate_metrics(
        test["y_true"],
        np.full_like(test["y_true"], majority_class),
        BINARY_CLASS_NAMES,
    )

    metrics = ["accuracy", "balanced_accuracy", "f1_macro"]
    summary = pd.DataFrame.from_dict(
        {
            "validation": validation["metrics"],
            "test": test["metrics"],
            "test_baseline": baseline,
        },
        orient="index",
    )[metrics]

    return validation, test, summary


def analyze_binary_errors(test_rows, test):
    """Calcule les erreurs par catégorie d’origine et affiche des exemples."""
    results = test_rows.assign(
        cible=test["y_true"],
        prediction=test["y_pred"],
        score_photo=test["y_scores"][:, 0],
    )
    results["erreur"] = results["cible"].ne(results["prediction"])

    source_errors = results.groupby("source")["erreur"].agg(
        effectif="size", erreurs="sum", taux_erreur="mean"
    )

    examples = results.loc[results["erreur"]].groupby("cible").head(3)
    if not examples.empty:
        titles = [
            f"{row.source} → {BINARY_CLASS_NAMES[row.prediction]}\n"
            f"Score photo {row.score_photo:.2f}"
            for row in examples.itertuples(index=False)
        ]
        _plot_images(examples, titles)

    return source_errors.sort_values("taux_erreur", ascending=False)


def save_binary_experiment(
    model, output_dir, data_dir, manifest,
    history_table, validation, test, summary, source_errors,
):
    """Exporte les résultats dans le dossier propre au modèle."""
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save(output_dir / "classification_binaire.keras")
    save_evaluation_results(validation, output_dir / "validation")
    save_evaluation_results(test, output_dir / "test")
    summary.to_csv(output_dir / "synthese.csv")
    history_table.to_csv(output_dir / "entrainement.csv")
    source_errors.to_csv(output_dir / "erreurs_par_type.csv")

    dataset_root = data_dir.resolve()
    relative_paths = manifest["path"].map(
        lambda path: Path(path).relative_to(dataset_root).as_posix()
    )
    manifest.assign(path=relative_paths).to_csv(
        output_dir / "partitions.csv", index=False
    )

    print(f"Résultats enregistrés dans {output_dir}")