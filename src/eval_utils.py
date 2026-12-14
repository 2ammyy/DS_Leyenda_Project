import json
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)


# ============================================================
# CLASS DEFINITIONS
# ============================================================

BINARY_CLASS_NAMES = ["photo", "not_photo"]

MULTICLASS_CLASS_NAMES = [
    "painting",
    "photo",
    "schematics",
    "sketch",
    "text",
]


# ============================================================
# 1. PREDICTIONS
# ============================================================

def get_predictions(model, dataset, threshold=0.5):
    """
    Get predictions and ground-truth labels from a tf.data.Dataset.

    Supports:
        - Binary classification with 2 output neurons (softmax).
        - Binary classification with 1 output neuron (sigmoid).
        - Multiclass classification with softmax.

    Labels can be one-hot encoded or integer encoded.

    Returns:
        y_true: True class indices.
        y_pred: Predicted class indices.
        y_scores: Model output scores/probabilities.
    """

    y_true = []
    y_pred = []
    y_scores = []

    for images, labels in dataset:

        # Predict on the current batch
        predictions = model(images, training=False)

        predictions = predictions.numpy()
        labels = labels.numpy()

        # Convert one-hot labels to class indices
        if labels.ndim > 1 and labels.shape[-1] > 1:
            labels = np.argmax(labels, axis=-1)
        else:
            labels = labels.reshape(-1).astype(int)

        # Binary classification: sigmoid (one output neuron)
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        if predictions.shape[-1] == 1:

            positive_scores = predictions[:, 0]

            predicted_classes = (
                positive_scores >= threshold
            ).astype(int)

            # Convert to [P(class 0), P(class 1)]
            scores = np.column_stack([
                1.0 - positive_scores,
                positive_scores
            ])

        # Binary or multiclass: softmax (multiple outputs)
        else:

            scores = predictions

            predicted_classes = np.argmax(
                predictions,
                axis=1
            )

        y_true.extend(labels.tolist())
        y_pred.extend(predicted_classes.tolist())
        y_scores.extend(scores.tolist())

    return (
        np.asarray(y_true),
        np.asarray(y_pred),
        np.asarray(y_scores)
    )


# ============================================================
# 2. METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, class_names):
    """
    Calculate general and per-class classification metrics.

    Returns a dictionary containing:
        - Accuracy
        - Balanced accuracy
        - Macro precision / recall / F1
        - Weighted precision / recall / F1
        - Per-class specificity
        - Confusion matrix
        - Classification report
    """

    labels = np.arange(len(class_names))

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    # General metrics
    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "precision_macro": float(
            precision_score(
                y_true, y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro": float(
            recall_score(
                y_true, y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "f1_macro": float(
            f1_score(
                y_true, y_pred,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "precision_weighted": float(
            precision_score(
                y_true, y_pred,
                labels=labels,
                average="weighted",
                zero_division=0
            )
        ),

        "recall_weighted": float(
            recall_score(
                y_true, y_pred,
                labels=labels,
                average="weighted",
                zero_division=0
            )
        ),

        "f1_weighted": float(
            f1_score(
                y_true, y_pred,
                labels=labels,
                average="weighted",
                zero_division=0
            )
        )
    }

    # Per-class metrics
    class_metrics = {}

    for i, class_name in enumerate(class_names):

        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp

        specificity = (
            tn / (tn + fp)
            if (tn + fp) > 0 else 0.0
        )

        class_metrics[class_name] = {
            "precision": float(
                precision_score(
                    y_true, y_pred,
                    labels=[i],
                    average="micro",
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_true, y_pred,
                    labels=[i],
                    average="micro",
                    zero_division=0
                )
            ),

            "f1_score": float(
                f1_score(
                    y_true, y_pred,
                    labels=[i],
                    average="micro",
                    zero_division=0
                )
            ),

            "specificity": float(specificity)
        }

    metrics["per_class"] = class_metrics

    metrics["confusion_matrix"] = cm.tolist()

    metrics["classification_report"] = (
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0
        )
    )

    return metrics


# ============================================================
# 3. COMPLETE EVALUATION
# ============================================================

def evaluate_model(
    model,
    dataset,
    class_names,
    threshold=0.5,
    experiment_name="experiment",
    output_dir=None,
    verbose=True
):
    """
    Complete model evaluation.

    Args:
        model: Trained Keras model.
        dataset: Validation or test tf.data.Dataset.
        class_names: Ordered list of class names.
        threshold: Binary sigmoid classification threshold.
        experiment_name: Experiment identifier.
        output_dir: Optional directory for saving results.
        verbose: Print evaluation results.

    Returns:
        Dictionary containing predictions, scores and metrics.
    """

    # Get predictions
    y_true, y_pred, y_scores = get_predictions(
        model,
        dataset,
        threshold=threshold
    )

    # Calculate metrics
    metrics = calculate_metrics(
        y_true,
        y_pred,
        class_names
    )

    # Binary ROC-AUC: class index 1 is the positive class
    if len(class_names) == 2 and len(np.unique(y_true)) == 2:

        try:
            metrics["roc_auc"] = float(
                roc_auc_score(
                    y_true,
                    y_scores[:, 1]
                )
            )
        except ValueError:
            metrics["roc_auc"] = None

    # Store experiment information
    results = {
        "experiment_name": experiment_name,
        "class_names": class_names,
        "threshold": threshold,
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_scores": y_scores
    }

    if verbose:

        print("\n" + "=" * 55)
        print(f"EVALUATION: {experiment_name}")
        print("=" * 55)

        print(f"Accuracy:          {metrics['accuracy']:.4f}")
        print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        print(f"Macro F1:          {metrics['f1_macro']:.4f}")
        print(f"Weighted F1:       {metrics['f1_weighted']:.4f}")

        if metrics.get("roc_auc") is not None:
            print(f"ROC-AUC:           {metrics['roc_auc']:.4f}")

        print("\nClassification Report:")
        print(metrics["classification_report"])

    if output_dir is not None:

        save_evaluation_results(
            results,
            output_dir
        )

    return results


# ============================================================
# 4. CONFUSION MATRIX
# ============================================================

def plot_confusion_matrix(
    y_true,
    y_pred,
    class_names,
    normalize=False,
    figsize=(8, 6),
    cmap="Blues",
    save_path=None
):
    """
    Plot a confusion matrix.

    normalize:
        False -> raw counts
        True  -> normalized by actual class (rows)
    """

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names))
    )

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)

        cm = np.divide(
            cm,
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0
        )

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(cm, cmap=cmap)

    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix"
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=35,
        ha="right"
    )

    for i in range(len(class_names)):
        for j in range(len(class_names)):

            value = (
                f"{cm[i, j]:.2f}"
                if normalize
                else f"{int(cm[i, j])}"
            )

            ax.text(
                j, i,
                value,
                ha="center",
                va="center"
            )

    plt.tight_layout()

    if save_path:
        fig.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

    return fig, ax


# ============================================================
# 5. TRAINING HISTORY
# ============================================================

# def plot_training_history(
    history,
    metrics=None,
    figsize=(14, 5),
    save_path=None
# ):
#     """
#     Plot training and validation curves.

#     Args:
#         history: Keras History object.
#         metrics: Metrics to display.
#     """

#     history_data = history.history

#     if metrics is None:

#         metrics = [
#             key for key in history_data
#             if not key.startswith("val_")
#             and key != "loss"
#         ]

#     plots = ["loss"] + [
#         metric for metric in metrics
#         if metric in history_data
#     ]

#     fig, axes = plt.subplots(
#         1,
#         len(plots),
#         figsize=figsize
#     )

#     axes = np.atleast_1d(axes)

#     for ax, metric in zip(axes, plots):

#         ax.plot(
#             history_data[metric],
#             label="Training"
#         )

#         val_metric = f"val_{metric}"

#         if val_metric in history_data:

#             ax.plot(
#                 history_data[val_metric],
#                 label="Validation"
#             )

#         ax.set_title(metric.replace("_", " ").title())
#         ax.set_xlabel("Epoch")
#         ax.set_ylabel(metric)
#         ax.legend()
#         ax.grid(alpha=0.3)

#     plt.tight_layout()

#     if save_path:
#         fig.savefig(
#             save_path,
#             dpi=300,
#             bbox_inches="tight"
#         )

#     plt.show()

#     return fig, axes

class HoldoutHistory(tf.keras.callbacks.Callback):
    """Enregistre la perte et l’accuracy du test à chaque époque."""

    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
        self.losses = []
        self.accuracies = []

    def on_epoch_end(self, epoch, logs=None):
        labels, predictions, scores = get_predictions(self.model, self.dataset)
        losses = tf.keras.losses.sparse_categorical_crossentropy(labels, scores)

        self.losses.append(float(tf.reduce_mean(losses)))
        self.accuracies.append(float(accuracy_score(labels, predictions)))


def plot_training_history(
    history,
    metrics=None,
    figsize=(14, 5),
    save_path=None,
    holdout_history=None,
):
    """Trace les courbes d’entraînement, de validation et, si fourni, de test."""
    history_data = history.history

    if metrics is None:
        metrics = [
            name
            for name in history_data
            if name != "loss" and not name.startswith("val_")
        ]

    plots = ["loss"] + [name for name in metrics if name in history_data]
    epochs = range(1, len(history_data["loss"]) + 1)

    fig, axes = plt.subplots(1, len(plots), figsize=figsize)
    axes = np.atleast_1d(axes)

    test_metrics = {}
    if holdout_history is not None:
        test_metrics = {
            "loss": holdout_history.losses,
            "accuracy": holdout_history.accuracies,
        }

    for ax, metric in zip(axes, plots):
        ax.plot(epochs, history_data[metric], label="Training")

        validation_metric = f"val_{metric}"
        if validation_metric in history_data:
            ax.plot(epochs, history_data[validation_metric], label="Validation")

        if metric in test_metrics:
            ax.plot(epochs, test_metrics[metric], "--", label="Test")

        ax.set_title(metric.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()
    return fig, axes
# ============================================================
# 6. EXPORT RESULTS
# ============================================================

def save_evaluation_results(results, output_dir):
    """
    Save evaluation metrics and predictions.

    Generates:
        - metrics.json
        - predictions.csv
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save metrics
    metrics_to_save = {
        "experiment_name": results["experiment_name"],
        "class_names": results["class_names"],
        "threshold": results["threshold"],
        "metrics": results["metrics"]
    }

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metrics_to_save,
            f,
            indent=4,
            ensure_ascii=False
        )

    # Save predictions
    class_names = results["class_names"]

    with open(
        output_dir / "predictions.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "true_label",
            "predicted_label",
            "correct"
        ])

        for true, pred in zip(
            results["y_true"],
            results["y_pred"]
        ):

            writer.writerow([
                class_names[true],
                class_names[pred],
                true == pred
            ])

    print(f"Results saved to: {output_dir}")
