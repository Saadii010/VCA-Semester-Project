"""Phase 1 sanity check: GPU, model construction, parameter counts, forward/backward pass,
and pretrained-weight transfer into the VCA model.

Run from the project root:  .venv\\Scripts\\python.exe scripts\\sanity_check.py
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.vca import build_baseline, build_vca, count_params, load_deit_into_vca  # noqa: E402


def timed_step(model, device, batch=64, steps=10):
    """Average time of one AMP training step (forward + backward) on random data."""
    model = model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(batch, 3, 224, 224, device=device)
    y = torch.randint(0, 100, (batch,), device=device)
    for i in range(steps + 3):  # first 3 steps are warm-up
        if i == 3:
            torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return (time.time() - t0) / steps, loss.item()


def main():
    print(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    assert torch.cuda.is_available(), "GPU not visible to PyTorch"
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # 1) Parameter counts (ImageNet head, to compare with the paper)
    base_1k = count_params(build_baseline(num_classes=1000))
    vca_1k = count_params(build_vca(num_classes=1000))
    print(f"\nDeiT-Tiny (1000 classes): {base_1k / 1e6:.3f}M params")
    print(f"VCA-DeiT-Tiny (1000 classes): {vca_1k / 1e6:.3f}M params")
    print(f"Extra params from VCA: {(vca_1k - base_1k) / 1e6:.3f}M (paper: < 0.3M)")

    # 2) Forward + backward on GPU with AMP, CIFAR-100 head
    torch.manual_seed(0)
    for name, model in [("DeiT-Tiny", build_baseline()), ("VCA-DeiT-Tiny", build_vca())]:
        torch.cuda.reset_peak_memory_stats()
        sec, loss = timed_step(model, device)
        mem = torch.cuda.max_memory_allocated() / 1024**3
        print(f"\n{name}: {sec * 1000:.0f} ms per training step (batch 64), "
              f"peak GPU memory {mem:.2f} GB, loss {loss:.3f}")
        print(f"  -> rough epoch estimate on 50,000 images: {sec * 50000 / 64 / 60:.1f} min (GPU only)")
        del model
        torch.cuda.empty_cache()

    # 3) Pretrained DeiT -> VCA weight transfer
    vca = build_vca()
    missing, unexpected = load_deit_into_vca(vca)
    print(f"\nWeight transfer: {len(unexpected)} unexpected keys, {len(missing)} keys left random")
    vca_only = sorted({k.split(".", 3)[-1] if k.startswith("blocks.") else k for k in missing})
    print("  Left random (expected: VCA-only params + head):", ", ".join(vca_only))
    if unexpected:
        print("  UNEXPECTED (should be empty):", unexpected)

    print("\nSanity check finished.")


if __name__ == "__main__":
    main()
