"""One-time preparation of the PlantVillage subset (Tomato, Potato, Corn: 17 classes).

Decodes every color image, resizes it to 224x224, makes a stratified 70/15/15
train/val/test split (fixed seed), and saves everything to data/plantvillage_224.pt
so training never has to decode JPEGs.

Run once from the project root:
    .venv\\Scripts\\python.exe scripts\\prepare_plantvillage.py
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/plantvillage_repo/raw/color"
OUT = ROOT / "data/plantvillage_224.pt"
SIZE = 224
SPLIT = (0.70, 0.15, 0.15)
SEED = 0


def pretty(folder):
    crop, disease = folder.split("___")
    crop = crop.replace("Corn_(maize)", "Corn").replace("_", " ")
    disease = disease.replace("_", " ").strip()
    return f"{crop}: {disease}"


def main():
    folders = sorted(d for d in SRC.iterdir() if d.is_dir())
    classes = [pretty(d.name) for d in folders]
    rng = np.random.default_rng(SEED)
    images, labels, split = [], [], []
    for c, d in enumerate(folders):
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        order = rng.permutation(len(files))
        n_tr, n_va = int(SPLIT[0] * len(files)), int(SPLIT[1] * len(files))
        part = np.empty(len(files), dtype=np.int8)
        part[order[:n_tr]], part[order[n_tr:n_tr + n_va]], part[order[n_tr + n_va:]] = 0, 1, 2
        for p, s in zip(files, part):
            img = Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)
            images.append(torch.from_numpy(np.asarray(img)).permute(2, 0, 1))
            labels.append(c)
            split.append(int(s))
        print(f"{len(files):5d}  {classes[c]}")

    x = torch.stack(images)  # uint8 N,3,224,224
    y = torch.tensor(labels, dtype=torch.long)
    s = torch.tensor(split, dtype=torch.int8)
    torch.save({"x": x, "y": y, "split": s, "classes": classes, "size": SIZE, "seed": SEED}, OUT)
    counts = [(s == i).sum().item() for i in range(3)]
    print(f"\nSaved {OUT.name}: {len(y)} images, {len(classes)} classes, "
          f"train/val/test = {counts[0]}/{counts[1]}/{counts[2]}, {x.numel() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()
