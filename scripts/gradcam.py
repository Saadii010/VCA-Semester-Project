"""Grad-CAM and VCA contrast-token visualizations for two trained runs.

Picks CIFAR-100 or PlantVillage test images (whichever dataset the runs were trained on) from each run's saved predictions, in three groups:
  - both models correct
  - only the first run (e.g. baseline) correct
  - only the second run (e.g. VCA) correct
and draws, per image: the input, Grad-CAM for both models, and for a VCA model the
attention maps of its positive and negative contrast tokens (last layer, Stage I).

Usage (from the project root, after both runs have finished):
    .venv\\Scripts\\python.exe scripts\\gradcam.py --runs baseline_ft vca_ft
    .venv\\Scripts\\python.exe scripts\\gradcam.py --runs baseline_scratch vca_scratch --device cpu
    .venv\\Scripts\\python.exe scripts\\gradcam.py --runs pv_baseline_ft pv_vca_ft

Output: results/figures/gradcam_<run1>_vs_<run2>.png
"""
import argparse
import textwrap
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision  # noqa: E402
from pytorch_grad_cam import GradCAM  # noqa: E402
from pytorch_grad_cam.utils.image import show_cam_on_image  # noqa: E402
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.cifar import to_model_input  # noqa: E402
from src.data.plantvillage import load_plantvillage  # noqa: E402
from src.models.vca import build_baseline, build_vca  # noqa: E402

GRID = 14  # 224 / 16 patches per side


def load_run(name, device):
    ck = torch.load(ROOT / "results/checkpoints" / name / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    m = cfg["model"]
    num_classes = ck["model"]["head.weight"].shape[0]
    if m["type"] == "baseline":
        model = build_baseline(num_classes, pretrained=False, img_size=cfg["data"]["img_size"])
    else:
        model = build_vca(num_classes, vct_num=m.get("vct_num", 49), img_size=cfg["data"]["img_size"])
    model.load_state_dict(ck["model"])
    preds = np.load(ROOT / "results/logs" / name / "test_predictions.npz")
    dataset = cfg["data"].get("dataset", "cifar100")
    return model.to(device).eval(), m["type"], preds["y_pred"], preds["y_true"], dataset


def load_test_images(dataset):
    """uint8 [N,3,H,W] test images and class names, in the order of test_predictions.npz."""
    if dataset == "plantvillage":
        splits, classes = load_plantvillage(ROOT / "data/plantvillage_224.pt")
        return splits["test"][0], list(classes), "PlantVillage"
    test = torchvision.datasets.CIFAR100(ROOT / "data", train=False, download=False)
    return torch.from_numpy(np.asarray(test.data)).permute(0, 3, 1, 2), test.classes, "CIFAR-100"


def reshape_tokens(t):
    """[B, 1+196, C] tokens -> [B, C, 14, 14] feature map (class token dropped)."""
    return t[:, 1:, :].reshape(t.size(0), GRID, GRID, t.size(2)).permute(0, 3, 1, 2)


def gradcam_map(model, x, target_class):
    with GradCAM(model=model, target_layers=[model.blocks[-1].norm1], reshape_transform=reshape_tokens) as cam:
        return cam(input_tensor=x, targets=[ClassifierOutputTarget(int(target_class))])[0]


@torch.no_grad()
def contrast_token_maps(model, x):
    """Stage-I attention of the last VCA layer: where positive / negative contrast tokens look.

    The first call of attn.softmax in VisualContrastAttention.forward is the Stage-I attention
    [B, heads, 2n, N]; rows 0..n-1 are positive tokens, n..2n-1 negative tokens.
    """
    attn = model.blocks[-1].attn
    captured = []
    handle = attn.softmax.register_forward_hook(lambda mod, inp, out: captured.append(out.detach()))
    model(x)
    handle.remove()
    stage1 = captured[0][0].mean(0)  # average over heads -> [2n, N]
    n = attn.vct_num
    # average over tokens, drop class-token column -> one 14x14 map per stream
    pos, neg = (s.mean(0)[1:].reshape(GRID, GRID) for s in (stage1[:n], stage1[n:]))
    maps = []
    for m in (pos, pos - neg):  # positive stream, and the contrast VCA actually uses
        m = F.interpolate(m[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        maps.append(m.cpu().numpy())
    return maps


def pick_images(y_true, pred_a, pred_b, per_group, seed, names=("first", "second")):
    rng = np.random.default_rng(seed)
    ok_a, ok_b = pred_a == y_true, pred_b == y_true
    groups = [("both correct", ok_a & ok_b), (f"only {names[0]} correct", ok_a & ~ok_b),
              (f"only {names[1]} correct", ~ok_a & ok_b)]
    picked = []
    for label, mask in groups:
        idx = np.flatnonzero(mask)
        for i in rng.choice(idx, size=min(per_group, len(idx)), replace=False):
            picked.append((label, int(i)))
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs=2, default=["baseline_ft", "vca_ft"])
    ap.add_argument("--per-group", type=int, default=3, help="images per group (3 groups)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = torch.device(args.device)

    (ma, ta, pa, y_true, ds_a), (mb, tb, pb, _, ds_b) = [load_run(r, device) for r in args.runs]
    if ds_a != ds_b:
        raise SystemExit(f"runs use different datasets: {ds_a} vs {ds_b}")
    images, classes, ds_name = load_test_images(ds_a)
    assert len(images) == len(y_true), "test images do not match the saved predictions"
    names = tuple("VCA" if "vca" in r else "DeiT-Tiny" for r in args.runs)
    picked = pick_images(y_true, pa, pb, args.per_group, args.seed, names)
    vca_model = mb if tb == "vca" else (ma if ta == "vca" else None)

    cols = ["Input", f"Grad-CAM: {names[0]}", f"Grad-CAM: {names[1]}"]
    if vca_model is not None:
        cols += ["VCA positive tokens", "VCA contrast (pos - neg)"]
    fig, axes = plt.subplots(len(picked), len(cols), figsize=(2.6 * len(cols), 2.8 * len(picked)))
    axes = np.atleast_2d(axes)

    for r, (group, i) in enumerate(picked):
        x = to_model_input(images[i:i + 1].to(device), 224)
        rgb = F.interpolate(images[i:i + 1].float() / 255, size=(224, 224), mode="bilinear",
                            align_corners=False)[0].permute(1, 2, 0).numpy()
        panels = [rgb]
        for model, preds in ((ma, pa), (mb, pb)):
            cam = gradcam_map(model, x, preds[i])  # explain each model's own prediction
            panels.append(show_cam_on_image(rgb.astype(np.float32), cam, use_rgb=True))
        if vca_model is not None:
            for m in contrast_token_maps(vca_model, x):
                panels.append(show_cam_on_image(rgb.astype(np.float32), m, use_rgb=True))

        for c, img in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=9)
        wrap = lambda t, w=30: "\n".join(textwrap.wrap(t, w))  # noqa: E731 (long PlantVillage names)
        axes[r, 0].set_ylabel(f"{group}\n" + wrap(f"true: {classes[y_true[i]]}", 34), fontsize=8)
        axes[r, 1].set_xlabel(wrap(f"pred: {classes[pa[i]]}"), fontsize=8,
                              color="green" if pa[i] == y_true[i] else "red")
        axes[r, 2].set_xlabel(wrap(f"pred: {classes[pb[i]]}"), fontsize=8,
                              color="green" if pb[i] == y_true[i] else "red")

    fig.suptitle(f"{ds_name} test images: {args.runs[0]} vs {args.runs[1]} (DeiT-Tiny vs VCA)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = ROOT / "results/figures" / f"gradcam_{args.runs[0]}_vs_{args.runs[1]}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out} ({len(picked)} images)")


if __name__ == "__main__":
    main()
