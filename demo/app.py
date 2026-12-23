"""Demo page: upload a leaf photo and compare DeiT-Tiny with VCA-DeiT-Tiny side by side.

    .venv\\Scripts\\python.exe demo\\app.py          (or double-click run_demo.bat)

Runs only on this computer (http://127.0.0.1:7860) and works offline. Uses the trained
PlantVillage checkpoints in results/checkpoints/; falls back to the CPU without a GPU.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from pytorch_grad_cam.utils.image import show_cam_on_image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from gradcam import contrast_token_maps, gradcam_map, load_run  # noqa: E402
from src.data.cifar import to_model_input  # noqa: E402

DATA = json.loads((ROOT / "demo/demo_data.json").read_text(encoding="utf-8"))


def short(name):
    """Shorter display names for two clumsy PlantVillage labels."""
    return name.replace("Cercospora leaf spot Gray leaf spot", "Gray leaf spot").replace("Tomato: Tomato", "Tomato:")


CLASSES = [short(c) for c in DATA["classes"]]
RUNS = {"DeiT-Tiny": "pv_baseline_ft", "VCA-DeiT-Tiny": "pv_vca_ft"}
UNSURE = 0.60  # below this top confidence the page says the model is unsure
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {}


def load_models():
    for name, run in RUNS.items():
        MODELS[name] = load_run(run, DEVICE)[0]
        assert MODELS[name].head.out_features == len(CLASSES)
    analyse(Image.new("RGB", (224, 224)))  # warm-up, so the first real click is fast


def prepare(img):
    """Any photo -> 224x224 RGB: fix phone rotation, centre-crop to a square, resize as in training."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    side = min(img.size)
    return ImageOps.fit(img, (side, side)).resize((224, 224), Image.BICUBIC)


def analyse(img):
    """Return {model: (probabilities, Grad-CAM overlay)} and VCA's contrast-map overlay."""
    img = prepare(img)
    rgb = np.asarray(img)
    x = to_model_input(torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].to(DEVICE))
    base = rgb.astype(np.float32) / 255
    out = {}
    for name, model in MODELS.items():
        with torch.no_grad():
            probs = model(x).softmax(-1)[0].float().cpu().numpy()
        cam = gradcam_map(model, x, probs.argmax())
        out[name] = probs, show_cam_on_image(base, cam, use_rgb=True)
    contrast = contrast_token_maps(MODELS["VCA-DeiT-Tiny"], x)[1]
    return out, show_cam_on_image(base, contrast, use_rgb=True)


def verdict(results):
    tops = [(name, CLASSES[p.argmax()], p.max()) for name, (p, _) in results.items()]
    if tops[0][1] == tops[1][1]:
        text = f"### Both models say: {tops[0][1]}"
    else:
        text = "### The models disagree\n" + "\n".join(f"- **{n}:** {c}" for n, c, _ in tops)
    unsure = [n for n, _, p in tops if p < UNSURE]
    if unsure:
        text += f"\n\n{' and '.join(unsure)}: low confidence, so treat this answer as a guess."
    return text


def run(img, truth=None):
    if img is None:
        raise gr.Error("Please upload a leaf photo or pick an example first.")
    t = time.perf_counter()
    results, contrast = analyse(img)
    text = verdict(results)
    if truth:
        text += f"\n\nCorrect answer: **{truth}**"
    text += f"\n\n<small>Analysed in {time.perf_counter() - t:.1f} s</small>"
    outs = [text]
    for probs, cam in results.values():
        outs += [{CLASSES[i]: float(p) for i, p in enumerate(probs)}, cam]
    return outs + [contrast]


def run_example(evt: gr.SelectData):
    ex = DATA["examples"][evt.index]
    img = Image.open(ROOT / "demo/examples" / ex["file"]).convert("RGB")
    return [img] + run(img, short(ex["true"]))


def build():
    with gr.Blocks(title="Leaf disease demo: DeiT-Tiny vs VCA", analytics_enabled=False) as page:
        gr.Markdown("# Leaf disease demo: DeiT-Tiny vs VCA\n"
                    "Upload a photo of one **tomato, potato or corn** leaf. Two Vision Transformers name the "
                    "disease and show where they looked: one with standard attention (DeiT-Tiny), one with "
                    "Visual-Contrast Attention (VCA).")
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="pil", label="Leaf photo", sources=["upload", "clipboard"], height=300)
                button = gr.Button("Analyse leaf", variant="primary")
            with gr.Column(scale=1):
                gr.Markdown("**Or click an example** (test images the models never trained on)")
                gallery = gr.Gallery([str(ROOT / "demo/examples" / e["file"]) for e in DATA["examples"]],
                                     show_label=False, columns=4, height="auto", allow_preview=False,
                                     object_fit="cover", buttons=[], interactive=False)
        summary = gr.Markdown()
        outputs = [summary]
        with gr.Row():
            for name in RUNS:
                with gr.Column(min_width=250):
                    outputs.append(gr.Label(num_top_classes=3, label=f"{name}: top 3 answers"))
                    outputs.append(gr.Image(label=f"{name}: where it looked (Grad-CAM)", height=300,
                                            interactive=False, buttons=["fullscreen"]))
            with gr.Column(min_width=250):
                gr.Markdown("**How to read the heatmaps**\n\nRed areas mattered most for the answer, blue areas "
                            "least. They show where a model looked, not why it decided.\n\nThe map below is "
                            "special to VCA: red marks what its *positive* tokens look at more than its "
                            "*negative* tokens.")
                outputs.append(gr.Image(label="VCA: contrast map", height=300, interactive=False,
                                        buttons=["fullscreen"]))
        gr.Markdown(f"**Limits:** the models know only {len(CLASSES)} classes and always pick one of them, even for "
                    "a photo that is not a leaf. They were trained on lab photos with plain backgrounds, so results "
                    "on field photos are less reliable. This is a student project, not farming advice.")
        button.click(run, image, outputs)
        image.upload(run, image, outputs)
        gallery.select(run_example, None, [image] + outputs)
    return page


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = ap.parse_args()
    print(f"Loading both models on {DEVICE} ...")
    load_models()
    theme = gr.themes.Default(primary_hue="blue", font=["Segoe UI", "sans-serif"], font_mono=["Consolas", "monospace"])
    build().launch(server_name="127.0.0.1", server_port=args.port, share=False, inbrowser=args.open, theme=theme)
