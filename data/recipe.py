"""The paper's supervised training recipe for CIFAR-10 ResNet18 (public).

Mirrors the released code (``train.py`` / ``retrain.py`` with
``--batch_size 512 --epochs 150 --lr 0.1 --is_lr_scheduler True``): SGD
(momentum 0.9, weight decay 5e-4), linear warm-up for 30 epochs then linear
decay to zero, and returns the final weights.

The released command also passes ``--is_early_stop True`` (patience 50 on
validation loss). Because the released code stores ``best_model =
model.state_dict()`` without copying, early stopping there returns whatever
weights the run stopped at. With the paper's ResNet18 the validation loss is
noisy while the learning rate is high, so that rule stops runs at random
mid-schedule epochs (67-111 in this gym's first attempt, learning rate still
0.03-0.07) and the retrained gold models' test accuracy then ranges from 0.77
to 0.91 across instances. The gym therefore runs the configured 150-epoch
schedule to its end (``patience=None``); ``patience`` is kept as an option.

Used by the gym to train the original model (all training images) and, in
``eval/``, the retrain-from-scratch gold models (retain images only).
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from data.cifar import DeviceImages
from data.models import ResNet18


def paper_lr_lambda(epochs: int, warmup: int):
    def fn(epoch: int) -> float:
        return min(1.0, (epoch + 1) / warmup) * (
            1.0 - max(0.0, (epoch + 1) - warmup) / (epochs - warmup)
        )
    return fn


def train_from_scratch(
    train_images: DeviceImages,
    train_index: np.ndarray,
    val_images: DeviceImages,
    val_index: np.ndarray,
    *,
    seed: int,
    epochs: int = 150,
    batch_size: int = 512,
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    warmup: int = 30,
    patience: int | None = None,
    init_state: dict | None = None,
    log=print,
):
    device = train_images.device
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    gen_cpu = torch.Generator().manual_seed(seed)
    gen_dev = torch.Generator(device=device).manual_seed(seed + 1)

    model = ResNet18(num_classes=10).to(device)
    if init_state is not None:  # start from given weights instead of a fresh init
        model.load_state_dict(init_state, strict=True)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                                weight_decay=weight_decay)
    warmup = max(1, min(warmup, epochs - 1)) if epochs > 1 else 1
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, paper_lr_lambda(epochs, warmup) if epochs > 1 else (lambda e: 1.0)
    )
    train_index_t = torch.as_tensor(train_index, dtype=torch.long, device=device)
    val_index_t = torch.as_tensor(val_index, dtype=torch.long, device=device)
    n = int(train_index_t.numel())

    best_val = math.inf
    no_improve = 0
    history = []
    start = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen_cpu).to(device)
        total, batches = 0.0, 0
        for b in range(0, n, batch_size):
            x, y = train_images.batch(train_index_t[perm[b:b + batch_size]], augment=True,
                                      generator=gen_dev)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1
        train_loss = total / max(1, batches)

        model.eval()
        val_loss, val_correct, vb = 0.0, 0, 0
        with torch.inference_mode():
            for b in range(0, int(val_index_t.numel()), batch_size):
                x, y = val_images.batch(val_index_t[b:b + batch_size])
                out = model(x)
                val_loss += F.cross_entropy(out, y).item()
                val_correct += (out.argmax(1) == y).sum().item()
                vb += 1
        val_loss /= max(1, vb)
        val_acc = val_correct / max(1, int(val_index_t.numel()))
        history.append({"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"],
                        "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})
        if epoch % 10 == 0 or epoch == epochs - 1:
            log(f"  epoch {epoch + 1}/{epochs} train_loss {train_loss:.4f} "
                f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} ({time.time() - start:.0f}s)")
        if val_loss < best_val:
            best_val = val_loss
            no_improve = 0
        else:
            no_improve += 1
            if patience is not None and no_improve == patience:
                log(f"  early stop at epoch {epoch + 1}")
                break
        scheduler.step()
    model.eval()
    return model, {"history": history, "seconds": time.time() - start,
                   "epochs_run": len(history), "best_val_loss": best_val}
