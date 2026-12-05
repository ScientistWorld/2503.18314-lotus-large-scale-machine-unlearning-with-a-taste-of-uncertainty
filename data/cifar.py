"""CIFAR-10 loading and train-time augmentation (public, method-agnostic).

Images are kept as uint8 tensors on the compute device and converted per
batch. Train-time augmentation follows the paper's released code for CIFAR:
``RandomCrop(32, padding=4)`` with zero (black) padding, no horizontal flip,
then per-channel normalization.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_ROOT = Path("data/downloads/cifar-10")
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
NUM_CLASSES = 10


def _resolve_root(root: str | Path) -> Path:
    root = Path(root)
    if (root / "cifar-10-batches-py").is_dir():
        root = root / "cifar-10-batches-py"
    return root


def _load_batch(path: Path):
    with path.open("rb") as handle:
        batch = pickle.load(handle, encoding="latin1")
    data = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    labels = np.asarray(batch["labels"], dtype=np.int64)
    return data, labels


def load_cifar10(root: str | Path = DEFAULT_ROOT) -> dict[str, np.ndarray]:
    """Return uint8 images (N, 3, 32, 32) and int64 labels for train and test."""
    root = _resolve_root(root)
    xs, ys = [], []
    for idx in range(1, 6):
        x, y = _load_batch(root / f"data_batch_{idx}")
        xs.append(x)
        ys.append(y)
    test_x, test_y = _load_batch(root / "test_batch")
    return {
        "train_x": np.concatenate(xs, axis=0),
        "train_y": np.concatenate(ys, axis=0),
        "test_x": test_x,
        "test_y": test_y,
    }


class DeviceImages:
    """A set of CIFAR images held on a device as uint8, served as normalized batches."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, device: torch.device):
        self.device = device
        self.x = torch.from_numpy(np.ascontiguousarray(images)).to(device)
        self.y = torch.from_numpy(np.ascontiguousarray(labels)).to(device)
        self.mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return int(self.y.numel())

    def batch(self, index: torch.Tensor, augment: bool = False, generator=None):
        x = self.x[index].float().div_(255.0)
        if augment:
            x = random_crop_zero_pad(x, generator=generator)
        x = (x - self.mean) / self.std
        return x, self.y[index]


def random_crop_zero_pad(x: torch.Tensor, pad: int = 4, generator=None) -> torch.Tensor:
    """Per-sample random 32x32 crop of a zero-padded batch (torchvision RandomCrop)."""
    n, c, h, w = x.shape
    padded = F.pad(x, (pad, pad, pad, pad))
    dy = torch.randint(0, 2 * pad + 1, (n,), device=x.device, generator=generator)
    dx = torch.randint(0, 2 * pad + 1, (n,), device=x.device, generator=generator)
    rows = dy[:, None] + torch.arange(h, device=x.device)[None, :]
    cols = dx[:, None] + torch.arange(w, device=x.device)[None, :]
    n_idx = torch.arange(n, device=x.device)[:, None, None, None]
    c_idx = torch.arange(c, device=x.device)[None, :, None, None]
    return padded[n_idx, c_idx, rows[:, None, :, None], cols[:, None, None, :]]


@torch.inference_mode()
def predict_logits(model, images: DeviceImages, index: torch.Tensor | None = None,
                   batch_size: int = 1000, augment: bool = False, generator=None):
    """Logits of ``model`` (in eval mode) on a subset of ``images``."""
    model.eval()
    if index is None:
        index = torch.arange(len(images), device=images.device)
    out = []
    for start in range(0, int(index.numel()), batch_size):
        x, _ = images.batch(index[start:start + batch_size], augment=augment, generator=generator)
        out.append(model(x).float())
    return torch.cat(out)


def accuracy(model, images: DeviceImages, index: torch.Tensor, augment: bool = False,
             generator=None, batch_size: int = 1000) -> float:
    logits = predict_logits(model, images, index, batch_size=batch_size,
                            augment=augment, generator=generator)
    return (logits.argmax(1) == images.y[index]).float().mean().item()
