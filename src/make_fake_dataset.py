"""Faux dataset (5 classes, déséquilibré, quelques images en gris) pour tester sans le vrai dataset.
python tools/make_fake_dataset.py data/fake_dataset"""
import sys, pathlib
import numpy as np
from PIL import Image

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "data/fake_dataset")
counts = {"painting": 60, "photo": 120, "schematics": 30, "sketch": 45, "text": 40}
rng = np.random.default_rng(0)
for cls, n in counts.items():
    (root / cls).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        h, w = rng.integers(60, 120), rng.integers(60, 120)
        if cls == "photo":      img = rng.normal(120, 60, (h, w, 3))
        elif cls == "painting": img = np.tile(rng.integers(0, 255, (1, 1, 3)), (h, w, 1)) + rng.normal(0, 15, (h, w, 3))
        elif cls == "schematics": img = np.full((h, w, 3), 255.); img[::8, :] = 0; img[:, ::8] = 0
        elif cls == "sketch":   img = np.full((h, w, 3), 235.); img[rng.integers(0, h, 80), rng.integers(0, w, 80)] = 0
        else:                   img = np.full((h, w, 3), 250.); img[10:14, :] = 0; img[24:28, : w // 2] = 0
        pil = Image.fromarray(np.clip(img, 0, 255).astype("uint8"))
        if cls in ("sketch", "text") and i % 2 == 0:
            pil = pil.convert("L")
        pil.save(root / cls / f"{cls}_{i:03d}.{'png' if i % 3 == 0 else 'jpg'}")
print("faux dataset créé :", root)
