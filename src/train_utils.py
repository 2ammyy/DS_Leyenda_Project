"""
Entraînement, évaluation et sauvegarde des résultats (propriétaire : P2).

Chaque run produit :
  - logs/<strategie>/<nom>/{train,validation,cm}  -> TensorBoard (courbes + matrice de confusion par epoch)
  - checkpoints/<nom>.keras                        -> meilleur modèle (val_loss minimale)
  - results/<nom>.json                             -> TOUT ce dont la synthèse a besoin
  - results/figures/<nom>_*.png                    -> courbes + matrice de confusion

Règle : les métriques des runs sont calculées sur la VALIDATION.
Le jeu de TEST n'est utilisé qu'UNE fois, via evaluate_on_test(), sur le modèle retenu.
"""
import io
import json
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score

from src import config as cfg
from src import p2_data


# ---------------------------------------------------------------------------
# Utilitaires de base
# ---------------------------------------------------------------------------
def set_seed(seed=cfg.SEED):
    tf.keras.utils.set_random_seed(seed)


def run_name(strategy, arch, use_class_weight):
    """multi5_cnn_no_cw, binary_vgg19_cw ... (même convention pour les 3 personnes)."""
    return f"{strategy}_{arch}_{'cw' if use_class_weight else 'no_cw'}"


def photo_vs_rest(cm, class_names):
    """Métriques 'photo contre le reste' déduites d'une matrice de confusion (toute stratégie).

    Permet de comparer équitablement un modèle binaire et un modèle multiclasses sur
    le VRAI objectif métier de TouNum : isoler les photos.
    """
    cm = np.asarray(cm)
    i = list(class_names).index("photo")
    tp = int(cm[i, i]); fn = int(cm[i].sum() - tp); fp = int(cm[:, i].sum() - tp)
    tn = int(cm.sum() - tp - fn - fp)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": (tp + tn) / cm.sum(), "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_history(h, title="", save_path=None):
    """Courbes accuracy/val_accuracy et loss/val_loss côte à côte. h = dict ou History."""
    h = h.history if hasattr(h, "history") else h
    ep = range(1, len(h["loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, h["accuracy"], label="accuracy (train)")
    ax[0].plot(ep, h["val_accuracy"], label="val_accuracy")
    ax[0].set(title=f"{title} - Accuracy", xlabel="epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, h["loss"], label="loss (train)")
    ax[1].plot(ep, h["val_loss"], label="val_loss")
    ax[1].set(title=f"{title} - Loss", xlabel="epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout()
    if save_path:
        cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120)
    plt.show()
    return fig


def plot_confusion(cm, class_names, title="", save_path=None, normalize=True, show=True):
    cm = np.asarray(cm)
    shown = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig, ax = plt.subplots(figsize=(1.2 * len(class_names) + 3, 1.0 * len(class_names) + 2.5))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set(xticks=range(len(class_names)), yticks=range(len(class_names)),
           xticklabels=class_names, yticklabels=class_names,
           xlabel="Classe prédite", ylabel="Classe réelle", title=title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            txt = f"{cm[i, j]}" + (f"\n{shown[i, j]:.0%}" if normalize else "")
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if shown[i, j] > .5 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=.046)
    plt.tight_layout()
    if save_path:
        cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120)
    if show:
        plt.show()
    return fig


def plot_architecture(model, save_path=None, title=None):
    """Schéma de l'architecture dessiné avec matplotlib (aucune dépendance à graphviz).

    Une boîte par couche : type, hyper-paramètres, forme de sortie, nombre de paramètres.
    Un backbone imbriqué (VGG19...) est dessiné comme UNE boîte (gelé ou non).
    """
    colors = {"Conv2D": "#cfe8ff", "MaxPooling2D": "#ffe3b3", "Dense": "#d6f5d6",
              "Dropout": "#f5d0d0", "GlobalAveragePooling2D": "#e6d6f5", "Rescaling": "#eeeeee",
              "InputLayer": "#eeeeee", "Lambda": "#eeeeee", "Functional": "#ffd6e8",
              "Sequential": "#eeeeee"}
    rows = []
    for l in model.layers:
        kind = type(l).__name__
        try:
            out = tuple(l.output.shape[1:])
        except Exception:
            out = ""
        desc = kind
        if kind == "Conv2D":
            desc = f"Conv2D  {l.filters} filtres {l.kernel_size[0]}x{l.kernel_size[1]}, {l.activation.__name__}"
        elif kind == "MaxPooling2D":
            desc = "MaxPooling2D 2x2"
        elif kind == "Dense":
            desc = f"Dense  {l.units}, {l.activation.__name__}"
        elif kind == "Dropout":
            desc = f"Dropout  {l.rate}"
        elif kind == "Rescaling":
            desc = "Rescaling 1/255 (prétraitement)"
        elif kind == "Lambda":
            desc = f"Prétraitement {l.name.replace('_preprocess', '')}"
        elif kind == "Functional":
            frozen = "gelé" if not l.trainable else "dégelé (fine-tuning)"
            desc = f"Backbone {l.name.upper()} ImageNet, {frozen}"
        elif kind == "Sequential":
            desc = "Data augmentation (flip, rotation, zoom)"
        rows.append((kind, desc, out, l.count_params()))

    n = len(rows)
    fig, ax = plt.subplots(figsize=(7.5, 0.72 * n + 1.3))
    ax.set_xlim(0, 10); ax.set_ylim(0, n + 0.6); ax.axis("off")
    n_train = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    ax.set_title(title or (f"Architecture : {model.name}\n{model.count_params():,} paramètres "
                           f"dont {n_train:,} entraînables").replace(",", " "),
                 fontsize=11, fontweight="bold")
    for k, (kind, desc, out, npar) in enumerate(rows):
        y = n - k - 0.35
        ax.add_patch(FancyBboxPatch((0.4, y - 0.3), 9.2, 0.6, boxstyle="round,pad=0.02,rounding_size=0.1",
                                    fc=colors.get(kind, "#f2f2f2"), ec="#555555", lw=1))
        ax.text(0.6, y, desc, va="center", ha="left", fontsize=9, fontweight="bold")
        ax.text(7.2, y, str(out).replace("None, ", ""), va="center", ha="center", fontsize=8.5)
        ax.text(9.5, y, f"{npar:,}".replace(",", " ") if npar else "-", va="center", ha="right", fontsize=8)
        if k < n - 1:
            ax.annotate("", xy=(5, y - 0.38), xytext=(5, y - 0.3),
                        arrowprops=dict(arrowstyle="-|>", color="#555555"))
    ax.text(7.2, n + 0.25, "forme de sortie", ha="center", fontsize=8, style="italic")
    ax.text(9.5, n + 0.25, "paramètres", ha="right", fontsize=8, style="italic")
    plt.tight_layout()
    if save_path:
        cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=130)
    plt.show()
    return fig


# ---------------------------------------------------------------------------
# TensorBoard : matrice de confusion (validation) à la fin de chaque epoch
# ---------------------------------------------------------------------------
class ConfusionMatrixTB(tf.keras.callbacks.Callback):
    """Écrit la matrice de confusion de la validation dans TensorBoard (onglet Images, dossier 'cm')."""

    def __init__(self, ds, class_names, log_dir, every=1):
        super().__init__()
        self.ds, self.class_names, self.every = ds, list(class_names), every
        self.y_true = np.concatenate([y.numpy() for _, y in ds])   # val : ordre fixe, calculé une seule fois
        self.writer = tf.summary.create_file_writer(str(log_dir / "cm"))

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.every:
            return
        y_pred = np.argmax(self.model.predict(self.ds, verbose=0), axis=1)
        cm = confusion_matrix(self.y_true, y_pred, labels=list(range(len(self.class_names))))
        fig = plot_confusion(cm, self.class_names, title=f"Validation - epoch {epoch + 1}", show=False)
        buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=90); plt.close(fig)
        img = tf.image.decode_png(buf.getvalue(), channels=4)[tf.newaxis]
        with self.writer.as_default():
            tf.summary.image("confusion_matrix", img, step=epoch)
        self.writer.flush()


def get_callbacks(name, strategy="multi5", patience=cfg.PATIENCE, val_ds=None, class_names=None):
    cfg.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    log_dir = cfg.LOGS_DIR / strategy / name
    cbs = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.TensorBoard(log_dir=str(log_dir)),
        tf.keras.callbacks.ModelCheckpoint(str(cfg.CKPT_DIR / f"{name}.keras"),
                                           monitor="val_loss", save_best_only=True),
    ]
    if val_ds is not None and class_names is not None:
        cbs.append(ConfusionMatrixTB(val_ds, class_names, log_dir))
    return cbs


# ---------------------------------------------------------------------------
# Entraînement / évaluation
# ---------------------------------------------------------------------------
def train_model(model, train_ds, val_ds, name, strategy="multi5", class_weight=None,
                lr=cfg.LR_SCRATCH, epochs=cfg.EPOCHS, class_names=None, tb_confusion=True):
    """Compile (Adam + sparse_categorical_crossentropy), entraîne, retourne (history, infos)."""
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    t0 = time.time()
    cbs = get_callbacks(name, strategy, val_ds=val_ds if tb_confusion else None, class_names=class_names)
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                        class_weight=class_weight, callbacks=cbs, verbose=2)
    h = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    infos = {
        "lr": lr, "epochs_max": epochs, "epochs_run": len(h["loss"]),
        "best_epoch": int(np.argmin(h["val_loss"])) + 1,
        "train_time_s": round(time.time() - t0),
        "n_params": int(model.count_params()),
        "n_trainable_params": int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        "history": h,
    }
    return history, infos


def evaluate_model(model, ds, class_names, title="", save_path=None, show=True):
    """Accuracy, F1 macro/weighted, matrice de confusion, rapport par classe (sur ds fourni)."""
    y_true = np.concatenate([y.numpy() for _, y in ds])
    y_pred = np.argmax(model.predict(ds, verbose=0), axis=1)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                   output_dict=True, zero_division=0)
    print(classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                zero_division=0, digits=3))
    plot_confusion(cm, class_names, title=title, save_path=save_path, show=show)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    if "photo" in class_names:
        out["photo_vs_rest"] = photo_vs_rest(cm, class_names)
    return out


def run_experiment(model, name, arch, train_ds, val_ds, strategy="multi5", class_weight=None,
                   lr=cfg.LR_SCRATCH, epochs=cfg.EPOCHS, class_names=None, extra=None,
                   tb_confusion=True):
    """Pipeline complet d'un run : entraîne -> courbes -> évalue (VALIDATION) -> JSON results/<name>.json."""
    class_names = list(class_names or p2_data.class_names_for(strategy))
    set_seed()
    print(f"\n===== {name} | class_weight={'oui' if class_weight else 'non'} | lr={lr} =====")
    _, infos = train_model(model, train_ds, val_ds, name, strategy, class_weight, lr, epochs,
                           class_names=class_names, tb_confusion=tb_confusion)
    cfg.FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_history(infos["history"], title=name, save_path=cfg.FIG_DIR / f"{name}_curves.png")
    metrics = evaluate_model(model, val_ds, class_names, title=f"{name} (validation)",
                             save_path=cfg.FIG_DIR / f"{name}_confusion.png")
    result = {
        "name": name, "strategy": strategy, "architecture": arch,
        "class_weight": class_weight is not None,
        "class_weights": {str(k): v for k, v in (class_weight or {}).items()},
        "class_names": class_names, "eval_split": "validation",
        "batch_size": cfg.BATCH_SIZE, "img_size": cfg.IMG_SIZE, "seed": cfg.SEED,
        **infos, **metrics, **(extra or {}),
    }
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(cfg.RESULTS_DIR / f"{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"-> val_accuracy={metrics['accuracy']:.3f} | F1 macro={metrics['f1_macro']:.3f} "
          f"| meilleure epoch={infos['best_epoch']}/{infos['epochs_run']} | JSON: results/{name}.json")
    return result


# ---------------------------------------------------------------------------
# Test set : UNE seule fois, sur le modèle retenu
# ---------------------------------------------------------------------------
def load_trained(name):
    """Recharge un checkpoint. safe_mode=False : le preprocessing est une couche Lambda."""
    return tf.keras.models.load_model(str(cfg.CKPT_DIR / f"{name}.keras"), safe_mode=False)


def evaluate_on_test(name, strategy, force=False):
    """Évalue le modèle retenu sur le TEST SET et écrit results/TEST_<name>.json.

    Garde-fou : si un autre modèle a déjà été testé, refuse (sinon on choisirait le modèle
    en regardant le test, et le résultat final serait trop optimiste). force=True pour passer outre.
    """
    done = sorted(p.name for p in cfg.RESULTS_DIR.glob("TEST_*.json") if p.name != f"TEST_{name}.json")
    if done and not force:
        raise RuntimeError(f"Le test set a déjà servi pour {done}. Un seul modèle doit être testé. "
                           f"Utilisez force=True seulement si vous assumez de refaire le choix.")
    class_names = p2_data.class_names_for(strategy)
    model = load_trained(name)
    test_ds = p2_data.load_split("test", strategy)
    res = evaluate_model(model, test_ds, class_names, title=f"{name} - TEST SET",
                         save_path=cfg.FIG_DIR / f"TEST_{name}_confusion.png")
    res.update({"name": name, "strategy": strategy, "eval_split": "test", "class_names": class_names})
    with open(cfg.RESULTS_DIR / f"TEST_{name}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"TEST SET -> accuracy={res['accuracy']:.3f} | F1 macro={res['f1_macro']:.3f} "
          f"| results/TEST_{name}.json")
    return res


def show_misclassified(name, strategy, split="test", n=12, save_path=None):
    """Affiche des images mal classées (vraie classe -> classe prédite, confiance)."""
    class_names = p2_data.class_names_for(strategy)
    df = p2_data.split_frame(split, strategy)
    ds = p2_data.load_split(split, strategy)
    probs = load_trained(name).predict(ds, verbose=0)
    pred = probs.argmax(1)
    wrong = np.where(pred != df["y"].values)[0]
    print(f"{len(wrong)} erreurs sur {len(df)} images ({split})")
    if len(wrong) == 0:
        return
    rng = np.random.default_rng(cfg.SEED)
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False)
    cols = 4
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.1 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), pick):
        img = Image.open(cfg.DATA_DIR / df["path"][i]).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"vrai : {class_names[df['y'][i]]}\nprédit : {class_names[pred[i]]} "
                     f"({probs[i, pred[i]]:.0%})", fontsize=8, color="crimson")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=110)
    plt.show()
