"""One-time: save class names and a few test-set leaves for the demo page (demo/app.py).

Needs data/plantvillage_224.pt and the saved predictions of both PlantVillage runs:
    .venv\\Scripts\\python.exe demo\\make_examples.py
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo/examples"
SEED = 0
BOTH_RIGHT = ["Tomato: Late blight", "Tomato: healthy", "Potato: Early blight", "Corn: Common rust"]


def main():
    d = torch.load(ROOT / "data/plantvillage_224.pt", weights_only=False, mmap=True)
    classes = list(d["classes"])
    test = torch.nonzero(d["split"] == 2).flatten().numpy()
    a, b = (np.load(ROOT / f"results/logs/{r}/test_predictions.npz") for r in ("pv_baseline_ft", "pv_vca_ft"))
    y = a["y_true"]
    assert (d["y"].numpy()[test] == y).all(), "saved predictions do not match the test split"
    ok_a, ok_b = a["y_pred"] == y, b["y_pred"] == y
    rng = np.random.default_rng(SEED)

    picks = []
    for want in BOTH_RIGHT:
        c = next(i for i, n in enumerate(classes) if n.startswith(want))
        picks.append((rng.choice(np.flatnonzero((y == c) & ok_a & ok_b)), "both models correct"))
    picks += [(i, "only DeiT-Tiny correct") for i in rng.choice(np.flatnonzero(ok_a & ~ok_b), 2, replace=False)]
    picks += [(i, "only VCA correct") for i in rng.choice(np.flatnonzero(~ok_a & ok_b), 2, replace=False)]

    OUT.mkdir(exist_ok=True)
    examples = []
    for n, (i, note) in enumerate(picks):
        name = f"leaf_{n}.png"
        Image.fromarray(d["x"][int(test[i])].permute(1, 2, 0).numpy()).save(OUT / name)
        examples.append({"file": name, "true": classes[y[i]], "note": note,
                         "pred": [classes[a["y_pred"][i]], classes[b["y_pred"][i]]]})
        print(name, "|", classes[y[i]], "|", note)
    info = {"classes": classes, "examples": examples}
    (ROOT / "demo/demo_data.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
