"""PlantVillage subset loader (cache made by scripts/prepare_plantvillage.py).

Images (uint8, 224x224) stay in CPU memory (~3.4 GB, too large to keep on an 8 GB GPU
next to training); each batch is copied to the GPU by the training loop.
"""
from pathlib import Path

import torch


def load_plantvillage(path="data/plantvillage_224.pt"):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_plantvillage.py first.")
    d = torch.load(path, weights_only=False)
    out = {}
    for i, name in enumerate(("train", "val", "test")):
        m = d["split"] == i
        # Not pinned: pinning 3+ GB fails on Windows ("resource already mapped"); a 19 MB batch copy is cheap.
        out[name] = (d["x"][m], d["y"][m])
    return out, d["classes"]
