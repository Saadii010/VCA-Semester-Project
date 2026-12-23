"""Speed, memory and FLOPs benchmark: standard attention vs VCA at increasing resolution.

Compares three models (untrained weights; speed does not depend on weight values):
  - DeiT-Tiny with PyTorch's fused attention kernel (scaled_dot_product_attention, timm default)
  - DeiT-Tiny with plain (unfused) attention: same math as the paper's O(N^2) baseline
  - VCA-DeiT-Tiny (49 contrast tokens)
at input sizes 224 / 384 / 512 / 768 px (196 / 576 / 1024 / 2304 patches), measuring:
  - inference throughput (images/s) and peak GPU memory
  - training-step time (forward + backward + optimizer) and peak GPU memory
  - GFLOPs per image (fvcore, unfused attention so the attention matmuls are counted)

Run it when no training is using the GPU, otherwise the timings are wrong:
    .venv\\Scripts\\python.exe scripts\\benchmark.py
Quick check that it runs (CPU, tiny):
    .venv\\Scripts\\python.exe scripts\\benchmark.py --smoke

Outputs: results/benchmark.csv, results/figures/benchmark_resolution.png
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.vca import build_baseline, build_vca, count_params  # noqa: E402

VARIANTS = ["DeiT-Tiny (fused attention)", "DeiT-Tiny (standard attention)", "VCA-DeiT-Tiny"]


def make_model(variant, img_size):
    if variant.startswith("DeiT"):
        model = build_baseline(100, pretrained=False, img_size=img_size)
        fused = "fused" in variant
        for blk in model.blocks:
            blk.attn.fused_attn = fused
        return model
    return build_vca(100, vct_num=49, img_size=img_size)


def gflops(variant, img_size):
    from fvcore.nn import FlopCountAnalysis
    name = "DeiT-Tiny (standard attention)" if variant.startswith("DeiT") else variant  # fused op is not counted
    model = make_model(name, img_size).eval()
    fca = FlopCountAnalysis(model, torch.randn(1, 3, img_size, img_size))
    fca.unsupported_ops_warnings(False)
    fca.uncalled_modules_warnings(False)
    return fca.total() / 1e9


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure(model, device, img_size, batch, train, warmup, iters):
    """Returns (seconds per batch, peak memory GB). Raises torch.cuda.OutOfMemoryError if it does not fit."""
    x = torch.randn(batch, 3, img_size, img_size, device=device)
    y = torch.randint(0, 100, (batch,), device=device)
    model = model.to(device).train(train)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4) if train else None
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def step():
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(x)
        if train:
            loss = torch.nn.functional.cross_entropy(out.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for _ in range(warmup):
            step()
        sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            step()
        sync(device)
    sec = (time.perf_counter() - t0) / iters
    mem = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else float("nan")
    return sec, mem


BATCH_NOTE = 32


def mark_spill(row, gpu_gb):
    """Windows can silently spill GPU memory into system RAM: such runs report more memory than the
    GPU has and take seconds per step. They did not really fit, so record them like out-of-memory."""
    for mode, tkey in (("infer", "infer_img_per_s"), ("train", "train_step_ms")):
        mem = row.get(f"{mode}_mem_gb")
        if isinstance(mem, (int, float)) and mem > gpu_gb:
            row[tkey], row[f"{mode}_mem_gb"] = "", f"exceeds {gpu_gb:.0f} GB"
    return row


def read_csv(path):
    rows = []
    for r in csv.DictReader(open(path)):
        for k, v in r.items():
            try:
                r[k] = int(v) if k in ("img_size", "patches") else float(v)
            except ValueError:
                pass
        rows.append(r)
    return rows


def plot(rows, out_path):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    panels = [("infer_img_per_s", "Inference throughput (images/s)"),
              ("infer_mem_gb", "Inference peak memory (GB)"),
              ("train_step_ms", "Training step time (ms / batch)"),
              ("gflops", "GFLOPs per image")]
    # same colours as make_figures.py: DeiT-Tiny blue, VCA orange
    styles = {"DeiT-Tiny (fused attention)": ("#257de0", "--"),
              "DeiT-Tiny (standard attention)": ("#257de0", "-"),
              "VCA-DeiT-Tiny": ("#f47230", "-")}
    for ax, (key, title) in zip(axes, panels):
        for v in VARIANTS:
            pts = [(r["img_size"], r[key]) for r in rows
                   if r["variant"] == v and isinstance(r.get(key), (int, float))]  # skips OOM entries
            if not pts:
                continue
            color, ls = styles[v]
            ax.plot(*zip(*pts), marker="o", markersize=6, linewidth=2, color=color, linestyle=ls, label=v)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Input resolution (px)")
        ax.set_xticks(sorted({r["img_size"] for r in rows}))
        ax.grid(alpha=0.3)
    axes[0].legend(handlelength=4.5, markerscale=0.7, fontsize=8, frameon=False)
    fig.text(0.5, 0.01, f"Batch {BATCH_NOTE}, bf16, RTX 4060 Laptop GPU (8 GB). A missing point = the run "
             "does not fit in 8 GB of GPU memory.", ha="center", fontsize=9, color="#666666")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[224, 384, 512, 768])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--smoke", action="store_true", help="CPU, 224 px, batch 2, 1 iteration: checks the script runs")
    ap.add_argument("--replot", action="store_true", help="redraw the figure from results/benchmark.csv (no GPU)")
    ap.add_argument("--gpu-gb", type=float, default=8.0, help="physical GPU memory, for --replot")
    args = ap.parse_args()

    if args.replot:
        rows = [mark_spill(r, args.gpu_gb) for r in read_csv(ROOT / "results/benchmark.csv")]
        write_outputs(rows)
        return

    if args.smoke:
        device, args.sizes, args.batch, args.warmup, args.iters = torch.device("cpu"), [224], 2, 1, 1
    else:
        assert torch.cuda.is_available(), "benchmark needs the GPU (or use --smoke)"
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
        free, total = torch.cuda.mem_get_info()
        if total - free > 1.5 * 1024 ** 3:
            print(f"WARNING: {(total - free) / 1024**3:.1f} GB of GPU memory is already in use. "
                  "Another program (e.g. training) is running, so timings will be unreliable.")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    rows = []
    for size in args.sizes:
        patches = (size // 16) ** 2
        for v in VARIANTS:
            row = {"variant": v, "img_size": size, "patches": patches,
                   "params_M": round(count_params(make_model(v, size)) / 1e6, 3),
                   "gflops": round(gflops(v, size), 3)}
            for mode in ("infer", "train"):
                try:
                    sec, mem = measure(make_model(v, size), device, size, args.batch, mode == "train",
                                       args.warmup, args.iters)
                    if mode == "infer":
                        row["infer_img_per_s"] = round(args.batch / sec, 1)
                        row["infer_mem_gb"] = round(mem, 3)
                    else:
                        row["train_step_ms"] = round(sec * 1000, 1)
                        row["train_mem_gb"] = round(mem, 3)
                except torch.cuda.OutOfMemoryError:
                    print(f"  {v} @ {size}px {mode}: out of GPU memory (batch {args.batch})")
                    row.update({f"{mode}_img_per_s" if mode == "infer" else "train_step_ms": "",
                                f"{mode}_mem_gb": "OOM"})
                    torch.cuda.empty_cache()
            if device.type == "cuda":
                mark_spill(row, torch.cuda.get_device_properties(0).total_memory / 1024 ** 3)
            rows.append(row)
            print(f"{size}px ({patches} patches) | {v:32s} | {row['gflops']:6.2f} GFLOPs | "
                  f"infer {row.get('infer_img_per_s', '')} img/s, {row.get('infer_mem_gb', '')} GB | "
                  f"train {row.get('train_step_ms', '')} ms, {row.get('train_mem_gb', '')} GB")

    if args.smoke:
        print("Smoke run finished (timings on CPU are not meaningful; nothing saved).")
        return
    write_outputs(rows)


def write_outputs(rows):
    fields = ["variant", "img_size", "patches", "params_M", "gflops", "infer_img_per_s", "infer_mem_gb",
              "train_step_ms", "train_mem_gb"]
    with open(ROOT / "results/benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    plot(rows, ROOT / "results/figures/benchmark_resolution.png")
    print("Saved results/benchmark.csv and results/figures/benchmark_resolution.png")


if __name__ == "__main__":
    main()
