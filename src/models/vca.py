"""Model builders for the VCA project.

- build_baseline():  standard DeiT-Tiny from timm (multi-head self-attention).
- build_vca():       DeiT-Tiny with Visual-Contrast Attention in all 12 layers,
                     using the authors' official implementation (vca_deit_official.py).
- load_deit_into_vca(): transfer pretrained DeiT-Tiny weights into the VCA model.

The official file is kept unmodified. Its own pretrained loader depends on old timm
internals, so models are built directly from its VisionTransformer class here.
"""
import timm
import torch

from .vca_deit_official import VisionTransformer as VCAVisionTransformer

DEIT_TINY = dict(patch_size=16, embed_dim=192, depth=12, num_heads=3)


def build_baseline(num_classes=100, pretrained=False, img_size=224, drop_path=0.0):
    return timm.create_model(
        "deit_tiny_patch16_224", pretrained=pretrained, num_classes=num_classes, img_size=img_size,
        drop_path_rate=drop_path,
    )


def build_vca(num_classes=100, vct_num=49, img_size=224, drop_path=0.0):
    """vct_num = number of contrast tokens per layer; must be a perfect square (16, 25, 49)."""
    side = int(round(vct_num ** 0.5))
    assert side * side == vct_num, "vct_num must be a perfect square"
    assert side <= img_size // DEIT_TINY["patch_size"], "more contrast tokens than patches per side"
    return VCAVisionTransformer(
        img_size=img_size, num_classes=num_classes, vct_num=[vct_num] * 4, drop_path_rate=drop_path,
        **DEIT_TINY
    )


@torch.no_grad()
def load_deit_into_vca(vca_model, num_classes=100):
    """Copy pretrained DeiT-Tiny (ImageNet-1K) weights into a VCA model.

    Shared layers (patch embedding, position embedding, norms, MLPs, output projections)
    are copied directly. DeiT's fused qkv projection is split into VCA's separate
    to_q / to_k / to_v. VCA-only parameters (contrast-token embeddings, lambda weights,
    RMSNorms, depthwise conv) and the classifier head keep their random initialization.

    Returns (missing_keys, unexpected_keys) so the caller can report what was not loaded.
    """
    deit = timm.create_model("deit_tiny_patch16_224", pretrained=True, num_classes=num_classes)
    src = deit.state_dict()
    dst = {}
    for k, v in src.items():
        if k.startswith("head."):
            continue  # new 100-class head is trained from scratch
        if ".attn.qkv." in k:
            q, kk, vv = v.chunk(3, dim=0)
            base = k.replace(".qkv.", ".to_{}.")
            dst[base.format("q")], dst[base.format("k")], dst[base.format("v")] = q, kk, vv
        else:
            dst[k] = v
    result = vca_model.load_state_dict(dst, strict=False)
    return result.missing_keys, result.unexpected_keys


def count_params(model):
    return sum(p.numel() for p in model.parameters())
