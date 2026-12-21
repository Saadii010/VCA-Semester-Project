# Visual-Contrast Attention for Efficient Vision Transformers

Deep Learning semester project. Muhammad Mohsin Raza (243262), Saad (2600555).
Supervisor: Dr. Tahir Akram.

We compare standard DeiT-Tiny with VCA-DeiT-Tiny (Visual-Contrast Attention,
NeurIPS 2025) on CIFAR-100: accuracy, speed, memory and Grad-CAM visualizations.

## Setup (Windows, NVIDIA GPU)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\sanity_check.py
```

## Run experiments

Each run resumes automatically from its last checkpoint if interrupted. Add `--smoke` for a 1-minute test.

| Order | Command | Purpose | Approx. time (RTX 4060 Laptop) |
|---|---|---|---|
| 1 | `.\.venv\Scripts\python.exe scripts\train.py --config configs\baseline_ft.yaml` | Baseline, fine-tuned | ~20–30 min |
| 2 | `.\.venv\Scripts\python.exe scripts\train.py --config configs\vca_ft.yaml` | VCA, fine-tuned (main result) | ~40 min |
| 3 | `.\.venv\Scripts\python.exe scripts\train.py --config configs\baseline_scratch.yaml` | Baseline from scratch | ~45 min |
| 4 | `.\.venv\Scripts\python.exe scripts\train.py --config configs\vca_scratch.yaml` | VCA from scratch | ~1 h 45 min |
| 5 | `...train.py --config configs\vca_ft_t25.yaml` / `vca_ft_t16.yaml` | Ablation: contrast tokens | ~40 min each |
| 6 | `.\.venv\Scripts\python.exe scripts\prepare_plantvillage.py` (once), then `...train.py --config configs\pv_baseline_ft.yaml` and `pv_vca_ft.yaml` | PlantVillage extension (17 classes) | ~5 min + ~25 min |
| 7 | `.\.venv\Scripts\python.exe scripts\benchmark.py` (GPU must be idle) | Speed / memory / FLOPs vs resolution | ~10 min |
| 8 | `.\.venv\Scripts\python.exe scripts\gradcam.py --runs baseline_ft vca_ft` | Grad-CAM figure | ~1 min |
| 9 | `.\.venv\Scripts\python.exe scripts\make_figures.py` (CPU, safe during training) | Result graphs + `results/results_table.md` | ~10 s |

Results per run: `results/logs/<name>/summary.json` (test accuracy, macro F1, time, memory),
`log.csv` (per epoch), TensorBoard (`.\.venv\Scripts\tensorboard.exe --logdir results\logs`).

## Layout

| Folder | Contents |
|---|---|
| `src/models/` | `vca_deit_official.py` (authors' code, unmodified), `vca.py` (our builders + weight transfer) |
| `src/data/` | Data loading |
| `scripts/` | Sanity check, training, evaluation, benchmarks |
| `configs/` | One config file per experiment |
| `results/` | Logs, checkpoints (not in git), figures |
| `report/` | Report and slides |

## Credits

`src/models/vca_deit_official.py` is from the official repository
https://github.com/LeapLabTHU/LinearDiff (commit 3fb5ee1), kept unmodified.
Paper: *Linear Differential Vision Transformer: Learning Visual Contrasts via
Pairwise Differentials*, NeurIPS 2025, arXiv:2511.00833.
