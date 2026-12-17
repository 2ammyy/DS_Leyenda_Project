"""Shared Phase 1 plots. Use the same class order as STRATEGIES[strategy]."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

PALETTE = ("#457B9D", "#2A9D8F", "#E9C46A", "#E76F51", "#705C94")
INK = "#203647"


def set_plot_style():
    """Call once in the notebook configuration cell."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "grid.alpha": 0.35,
        "figure.facecolor": "white", "figure.dpi": 105,
    })


def _count_bars(ax, counts, title, unit, colors):
    total = sum(counts.values())
    if not counts or total <= 0:
        raise ValueError(f"No counts to display for {title}.")
    bars = ax.barh(list(counts), list(counts.values()), color=colors, height=0.58)
    labels = [f"{n:,}  ({n / total:.1%})" for n in counts.values()]
    ax.bar_label(bars, labels=labels, padding=6, color=INK, fontsize=10)
    ax.set_title(title, loc="left", pad=12)
    ax.set_xlabel(unit)
    ax.set_xlim(0, max(counts.values()) * 1.55)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.grid(False)
    ax.invert_yaxis()


def plot_data_overview(split_counts, class_counts):
    """Plot ordered mappings of split sizes and training counts by target label."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
    _count_bars(axes[0], split_counts, "Crops by split", "Crops (count)", PALETTE)
    _count_bars(axes[1], class_counts, "Training crops by class", "Crops (count)", PALETTE)
    return fig


def plot_class_examples(examples):
    """Display a mapping of class names to equally sized lists of RGB images."""
    columns = len(examples)
    rows = len(next(iter(examples.values()))) if columns else 0
    if not rows or any(len(group) != rows for group in examples.values()):
        raise ValueError("Provide the same positive number of images for each class.")
    fig, axes = plt.subplots(rows, columns, squeeze=False, layout="constrained",
                             figsize=(2.55 * columns, 2.3 * rows + 0.8))
    fig.suptitle("Training crops by class", weight="bold", color=INK)
    for col, (name, group) in enumerate(examples.items()):
        for ax, image in zip(axes[:, col], group):
            ax.imshow(image)
            ax.set_axis_off()
        axes[0, col].set_title(name, fontsize=11)
    return fig


def plot_layer_parameters(layer_counts):
    """Show parameter-bearing layers in model order, including frozen weights."""
    counts = {name: n for name, n in layer_counts.items() if n}
    fig, ax = plt.subplots(figsize=(9, max(3, 0.4 * len(counts) + 1.4)), layout="constrained")
    _count_bars(ax, counts, "Parameters by layer", "Parameters (count)", PALETTE[0])
    return fig


def plot_training_history(history, metrics=None, figsize=(14, 4), *, best_epoch=None):
    """Plot a Keras History or metric mapping with one-based epoch numbers."""
    data = getattr(history, "history", history)
    if metrics is None:
        metrics = [k for k in data if k != "loss" and not k.startswith("val_")]
    keys = ["loss"] + [k for k in metrics if k in data and k != "loss"]
    epochs = np.arange(1, len(data["loss"]) + 1)
    fig, axes = plt.subplots(1, len(keys), figsize=figsize, layout="constrained")
    axes = np.atleast_1d(axes)
    titles = {"loss": "Loss", "accuracy": "Accuracy", "macro_f1": "Macro F1"}
    for ax, key in zip(axes, keys):
        title = titles.get(key, key.replace("_", " ").title())
        ax.plot(epochs, data[key], "o-", ms=4, color=PALETTE[0], label="Training")
        if f"val_{key}" in data:
            ax.plot(epochs, data[f"val_{key}"], "s-", ms=4, color=PALETTE[3], label="Validation")
        if best_epoch is not None:
            ax.axvline(best_epoch, color=INK, ls="--", lw=1, label=f"Epoch {best_epoch}")
        ax.set(title=title, xlabel="Epoch", ylabel=title)
        if key in ("accuracy", "macro_f1"):
            ax.set_ylim(-0.02, 1.02)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.legend(fontsize=9)
    return fig, axes


def plot_prediction_examples(groups, title="Validation predictions"):
    """Plot one row per (true label, predicted label), with (file ID, RGB) examples."""
    if not groups or not any(groups.values()):
        raise ValueError("Provide at least one labeled example.")
    ncols = max(map(len, groups.values()))
    fig, axes = plt.subplots(len(groups), ncols, squeeze=False, layout="constrained",
                             figsize=(2.3 * ncols + 1.65, 2.45 * len(groups) + 0.55))
    fig.suptitle(title, color=INK, weight="bold", fontsize=15)
    for row, ((actual, predicted), samples) in zip(axes, groups.items()):
        color = PALETTE[1] if actual == predicted else "#AE482B"
        for ax in row:
            ax.set(xticks=[], yticks=[])
            ax.set_frame_on(False)
        row[0].set_ylabel(f"True: {actual}\nPredicted: {predicted}", rotation=0,
                          ha="right", va="center", labelpad=10, color=color, weight="bold")
        for ax, (identifier, image) in zip(row, samples):
            ax.imshow(image)
            ax.set_xlabel(identifier, color=INK, fontsize=9)
    return fig


def plot_confusion_rates(rates, xlabel):
    """Plot directional error fractions, with ordered groups as the index."""
    fig, ax = plt.subplots(figsize=(9, 4.25), layout="constrained")
    rates.mul(100).plot.bar(ax=ax, rot=0, width=0.75, color=PALETTE)
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9, color=INK)
    ax.set(title="Validation errors by true class", xlabel=xlabel,
           ylabel="Share of the true class in each group (%)")
    ax.set_ylim(0, max(1, rates.max().max() * 135))
    ax.xaxis.grid(False)
    ax.legend(loc="upper center", ncol=len(rates.columns))
    return fig


def plot_photo_filter(curve, threshold, counts, split="Validation"):
    """Show validation threshold trade-offs and the chosen operating point."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained",
                             gridspec_kw={"width_ratios": [1.6, 1]})
    for key, color in zip(["precision", "recall", "f1"], [PALETTE[0], PALETTE[3], PALETTE[1]]):
        axes[0].plot(curve.index, curve[key] * 100, color=color, label=key.capitalize())
    axes[0].axvline(threshold, color=INK, ls="--", lw=1.2, label=f"Cutoff {threshold:.4f}")
    axes[0].set(title="Validation threshold selection", xlabel="Photo probability threshold",
                ylabel="Score (%)", xlim=(0, 1), ylim=(0, 102))
    axes[0].legend(loc="lower left", ncol=2, fontsize=9, frameon=True)
    matrix = np.array([[counts["tp"], counts["fn"]], [counts["fp"], counts["tn"]]])
    ax = axes[1]
    ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.grid(False)
    ax.set_xticks([0, 1], ["Accept", "Reject"])
    ax.set_yticks([0, 1], ["Photo", "Other"])
    ax.set(title=f"{split} decisions (images)", xlabel="Filter decision", ylabel="True class")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}", ha="center", va="center", weight="bold", fontsize=13,
                color="white" if value > 0.55 * matrix.max() else INK)
    return fig


def plot_cnn_blocks(size, filters, outputs, dropout):
    """Diagram for the single-convolution blocks in the original baseline."""
    fig, ax = plt.subplots(figsize=(12, 2.45), layout="constrained")
    blocks = [("RGB input", f"{size} x {size} x 3", "Rescale by 1/255")]
    for channels in filters:
        blocks.append(("Conv 3 x 3 + ReLU", f"{size} x {size} x {channels}",
                       f"Pool to {size//2} x {size//2}"))
        size //= 2
    blocks.extend([("Global average", f"{filters[-1]} features", f"Dropout {dropout:.0%}"),
                   ("Dense", f"{outputs} outputs", "Softmax")])
    ax.set(xlim=(0, len(blocks)), ylim=(0, 1))
    ax.set_axis_off()
    ax.set_title("Baseline CNN | feature dimensions after each convolution", pad=8)
    for i, (name, shape, detail) in enumerate(blocks):
        color = PALETTE[0] if 0 < i <= len(filters) else PALETTE[1]
        ax.add_patch(plt.Rectangle((i + .055, .1), .89, .78, color=color, alpha=.12))
        for y, label in zip([.7, .49, .28], [name, shape, detail]):
            ax.text(i+.5, y, label, ha="center", va="center", fontsize=9.5,
                    color=INK, weight="bold" if y == .7 else "normal")
        if i:
            ax.annotate("", (i+.06, .49), (i-.06, .49), arrowprops=dict(arrowstyle="->", color=INK))
    return fig
