"""Photo-positive scoring for the shared, ordered Phase 1 holdouts."""

from time import perf_counter

import numpy as np
import pandas as pd

from .preprocessing import load_sample


def score_split(model, frame, dataset, names, path):
    """Reuse probabilities only when IDs, true labels and output order still match."""
    ids = frame[["relative_path", "class_name"]].reset_index(drop=True)
    if path.exists():
        scores = pd.read_csv(path)
        if list(scores) != [*ids, *names] or not scores[list(ids)].equals(ids):
            raise ValueError(f"Cached scores do not match this manifest or class order: {path}")
    else:
        scores = ids.copy()
        scores[names] = model.predict(dataset, verbose=2)
    values = scores[names].to_numpy(dtype=np.float32)
    if not (np.all((0 <= values) & (values <= 1)) and np.allclose(values.sum(1), 1, atol=1e-5)):
        raise ValueError("Invalid softmax scores.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(path, index=False)
    return scores


def threshold_curve(scores):
    """Accept p(photo) >= threshold. Group ties before calculating metrics."""
    truth = scores["class_name"].eq("photo")
    if not (truth.any() and (~truth).any()):
        raise ValueError("The validation set needs both photos and non-photos.")
    totals = truth.groupby(scores["photo"]).agg(["sum", "size"]).sort_index(ascending=False).cumsum()
    curve = pd.DataFrame(index=totals.index.rename("threshold"))
    curve["precision"] = totals["sum"] / totals["size"]
    curve["recall"] = totals["sum"] / truth.sum()
    curve["f1"] = 2 * totals["sum"] / (totals["size"] + truth.sum())
    return curve


def metrics(scores, accepted):
    """Report the photo as positive, independent of the model's label index."""
    truth = scores["class_name"].eq("photo").to_numpy()
    keep = np.asarray(accepted, dtype=bool)
    if keep.shape != truth.shape:
        raise ValueError("Expected one decision per image.")
    tp, fp = int((truth & keep).sum()), int((~truth & keep).sum())
    fn, tn = int((truth & ~keep).sum()), int((~truth & ~keep).sum())

    def ratio(a, b):
        return a / b if b else np.nan

    recall = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=ratio(tp, tp + fp),
                recall=recall, specificity=specificity, f1=ratio(2 * tp, 2 * tp + fp + fn),
                balanced_accuracy=(recall + specificity) / 2)


def family_errors(scores, accepted):
    negatives = scores.assign(accepted=np.asarray(accepted, dtype=bool))
    negatives = negatives.loc[negatives["class_name"].ne("photo")]
    return negatives.groupby("class_name")["accepted"].agg(
        accepted="sum", total="size", rate="mean"
    )


def error_examples(scores, frame, threshold, root, size, count):
    """Highest-scored false positives and lowest-scored false negatives."""
    if scores["relative_path"].tolist() != frame["relative_path"].tolist():
        raise ValueError("Prediction and manifest order differ.")
    truth = scores["class_name"].eq("photo")
    keep = scores["photo"].ge(threshold)
    groups = {}
    for pair, mask, ascending in [
        (("non-photo", "photo"), ~truth & keep, False),
        (("photo", "non-photo"), truth & ~keep, True),
    ]:
        subset = scores.loc[mask].sort_values("photo", ascending=ascending).head(count)
        if not subset.empty:
            groups[pair] = [
                (f"{row.class_name} | {row.photo:.4f}", load_sample(frame.iloc[i], root, size))
                for i, row in subset.iterrows()
            ]
    return groups


def benchmark(model, images, repeats=10):
    """Median batch inference time per image in ms, excluding decoding and warmup."""
    model(images, training=False).numpy()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        model(images, training=False).numpy()
        times.append(perf_counter() - start)
    return float(1000 * np.median(times) / len(images))


def checkpoint_history(model_factory, run_dir, dataset, frame, names, epochs, output):
    """Reconstruct four-class test curves after selection, decoding each crop once."""
    if output.exists():
        history = pd.read_csv(output)
        if history["epoch"].tolist() != list(range(1, epochs + 1)):
            raise ValueError("Saved test history does not cover the expected epochs.")
        return history
    # The small baseline checkpoints fit together. Keep the selected model untouched.
    models = []
    for epoch in range(1, epochs + 1):
        candidate = model_factory()
        candidate.load_weights(str(run_dir / f"epoch-{epoch:02d}.weights.h5"))
        models.append(candidate)
    losses = np.zeros(epochs)
    correct = np.zeros(epochs)
    seen = 0
    for images, labels in dataset:
        target = labels.numpy().argmax(axis=1)
        for i, candidate in enumerate(models):
            scores = candidate(images, training=False).numpy()
            probs = scores[np.arange(len(target)), target]
            losses[i] -= np.log(np.clip(probs, 1e-7, 1 - 1e-7)).sum(dtype=np.float64)
            correct[i] += (scores.argmax(axis=1) == target).sum()
        seen += len(target)
    if not seen or seen != len(frame) or not frame["class_name"].isin(names).all():
        raise ValueError("Unexpected four-class test population.")
    history = pd.DataFrame(dict(epoch=np.arange(1, epochs + 1), loss=losses / seen,
                                accuracy=correct / seen))
    output.parent.mkdir(exist_ok=True, parents=True)
    history.to_csv(output, index=False)
    return history
