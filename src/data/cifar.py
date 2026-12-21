"""CIFAR-100 loading with all augmentation done on the GPU.

The whole dataset (50,000 x 3 x 32 x 32 uint8 = ~150 MB) is kept on the GPU. Each batch is
augmented at 32x32 (random crop + flip + RandAugment), then resized to 224x224 on the GPU.
This avoids slow CPU resizing and Windows DataLoader worker problems.

Split: 45,000 train / 5,000 validation (fixed seed) from the official train set;
the official 10,000-image test set is used only for the final evaluation.
"""
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.transforms import v2

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet stats (DeiT pretraining)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _to_tensor(ds):
    x = torch.from_numpy(np.asarray(ds.data)).permute(0, 3, 1, 2).contiguous()  # uint8 N,3,32,32
    y = torch.tensor(ds.targets, dtype=torch.long)
    return x, y


def load_cifar100(root="data", val_size=5000, split_seed=0, device="cuda"):
    """Returns dict with uint8 image tensors and labels on `device` for train / val / test."""
    train = torchvision.datasets.CIFAR100(root, train=True, download=True)
    test = torchvision.datasets.CIFAR100(root, train=False, download=True)
    x, y = _to_tensor(train)
    xt, yt = _to_tensor(test)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(split_seed))
    val_idx, tr_idx = perm[:val_size], perm[val_size:]
    out = {
        "train": (x[tr_idx], y[tr_idx]),
        "val": (x[val_idx], y[val_idx]),
        "test": (xt, yt),
    }
    return {k: (a.to(device), b.to(device)) for k, (a, b) in out.items()}


class GPUAugment:
    """Training augmentation on a uint8 GPU batch at native 32x32 resolution."""

    def __init__(self, randaugment=True, num_ops=2, magnitude=9, chunks=8, pad=4):
        self.ra = v2.RandAugment(num_ops=num_ops, magnitude=magnitude) if randaugment else None
        self.chunks = chunks  # each chunk gets its own random RandAugment ops, for variety
        self.pad = pad

    def crop_flip(self, x):
        """Random 32x32 crop from a 4-pixel zero-padded image + horizontal flip, per image."""
        b, c, h, w = x.shape
        dev = x.device
        xp = F.pad(x, (self.pad,) * 4)
        oi = torch.randint(0, 2 * self.pad + 1, (b,), device=dev)
        oj = torch.randint(0, 2 * self.pad + 1, (b,), device=dev)
        rows = (oi[:, None] + torch.arange(h, device=dev))[:, None, :, None]
        cols = (oj[:, None] + torch.arange(w, device=dev))[:, None, None, :]
        out = xp[torch.arange(b, device=dev)[:, None, None, None], torch.arange(c, device=dev)[None, :, None, None],
                 rows, cols]
        flip = torch.rand(b, device=dev) < 0.5
        return torch.where(flip[:, None, None, None], out.flip(-1), out)

    def __call__(self, x):
        x = self.crop_flip(x)
        if self.ra is None:
            return x
        return torch.cat([self.ra(part) for part in x.chunk(self.chunks)])


def to_model_input(x_uint8, img_size=224):
    """uint8 [B,3,32,32] -> normalized float [B,3,img_size,img_size] on the same device."""
    x = x_uint8.float().div_(255)
    if img_size != x.shape[-1]:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def batches(x, y, batch_size, shuffle, generator=None, drop_last=False):
    n = len(x)
    idx = torch.randperm(n, device=x.device, generator=generator) if shuffle else torch.arange(n, device=x.device)
    stop = n - (n % batch_size) if drop_last else n
    for i in range(0, stop, batch_size):
        j = idx[i:i + batch_size]
        yield x[j], y[j]
