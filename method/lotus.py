"""LoTUS: Logits Tempering Unlearning Strategy (paper Sec. 3.3, Eqs. 10-12).

Follows the released implementation (``unlearning_methods/lotus_class.py``):

* teacher = frozen original model; student initialized from it;
* AdamW (lr 1e-4, weight decay 5e-4), batch 128, 10 epochs, over the forget
  set plus a 30% subset of the retain set (the gym's ``retain_allowed``), both
  with train-time augmentation;
* at the start of every epoch, ``acc_diff = Acc(student, D_f) - Acc(teacher,
  D_u)`` with accuracies rounded to two decimals (the forget-set accuracy is
  measured on the augmented forget loader, as in the released code); stop if
  ``acc_diff <= -0.01``; otherwise ``tau_d = exp(alpha * acc_diff)``;
* loss per sample: soft-label cross entropy against Gumbel-softmax teacher
  targets with temperature ``tau_d`` for forget samples and hard (one-hot)
  Gumbel-softmax samples for retain samples (Eq. 12).

Writes ``checkpoints/<method-name>/<instance>.pt`` for every instance.

    python -m method.lotus [--method-name lotus] [--instances all] [--alpha A]

``alpha`` defaults to the value picked by the paper's own search (grid
{2, 4, 8, 16}, minimum Avg Gap without test data; ``method/tune_alpha.py``
runs it on the dev instances and writes ``method/alpha_selected.json``).

Switches used for ablations / variants (defaults reproduce the paper):
``--transformer softmax`` (Softmax with temperature instead of Gumbel-Softmax,
paper Sec. 15), ``--no-smoothing`` (forget targets as hard as retain targets),
``--salun-sparsity 0.5`` (restrict updates to the most forget-salient half of
the weights, the SalUn integration of paper Sec. 7).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.cifar import DEFAULT_ROOT, DeviceImages, accuracy, load_cifar10
from data.instances import (CHECKPOINTS_ROOT, ORIGINAL_PATH, SPLIT_DIR, instance_names,
                            load_instance, load_original, save_submission)


@dataclass
class LotusConfig:
    alpha: float = 2.0
    lr: float = 1e-4
    weight_decay: float = 5e-4
    epochs: int = 10
    batch_size: int = 128
    seed: int = 0
    transformer: str = "gumbel"  # "gumbel" (paper) or "softmax" (Sec. 15 ablation)
    smoothing: bool = True
    salun_sparsity: float = 0.0


def lotus_loss(student_logits, flags, teacher_logits, temperature, cfg: LotusConfig):
    flags = flags.float().unsqueeze(1)
    if cfg.transformer == "gumbel":
        hard_t = F.gumbel_softmax(teacher_logits, hard=True, dim=-1)
        soft_t = F.gumbel_softmax(teacher_logits, tau=temperature, hard=False, dim=-1)
    else:
        hard_t = F.one_hot(teacher_logits.argmax(dim=-1), teacher_logits.shape[-1]).float()
        soft_t = F.softmax(teacher_logits / temperature, dim=-1)
    if not cfg.smoothing:
        soft_t = hard_t
    targets = flags * soft_t + (1.0 - flags) * hard_t
    return -(targets * F.log_softmax(student_logits, dim=1)).sum(dim=1).mean()


def salun_mask(model, train: DeviceImages, forget_t: torch.Tensor, sparsity: float,
               batch_size: int = 256) -> dict[str, torch.Tensor]:
    """SalUn weight saliency: keep the ``sparsity`` fraction of weights with the
    largest |gradient| of the forget-set cross entropy (global threshold)."""
    model.eval()
    grads = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    for b in range(0, int(forget_t.numel()), batch_size):
        x, y = train.batch(forget_t[b:b + batch_size])
        model.zero_grad(set_to_none=True)
        loss = -F.cross_entropy(model(x), y)
        loss.backward()
        for n, p in model.named_parameters():
            grads[n] += p.grad.detach().abs()
    model.zero_grad(set_to_none=True)
    flat = torch.cat([g.flatten() for g in grads.values()])
    k = max(1, int(round(sparsity * flat.numel())))
    threshold = torch.topk(flat, k, sorted=True).values[-1]
    return {n: (g >= threshold).float() for n, g in grads.items()}


def unlearn(original, train: DeviceImages, held: DeviceImages, inst: dict,
            cfg: LotusConfig, device: torch.device):
    run_seed = cfg.seed * 100003 + int(inst["seed"]) * 101 + int(round(inst["forget_fraction"] * 100))
    torch.manual_seed(run_seed)
    torch.cuda.manual_seed_all(run_seed)
    gen_cpu = torch.Generator().manual_seed(run_seed)
    gen_dev = torch.Generator(device=device).manual_seed(run_seed + 1)

    teacher = copy.deepcopy(original).to(device).eval()
    student = copy.deepcopy(original).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    forget_t = torch.as_tensor(inst["forget"], device=device)
    retain_t = torch.as_tensor(inst["retain_allowed"], device=device)
    val_t = torch.as_tensor(inst["val"], device=device)
    pool = torch.cat([forget_t, retain_t])
    flags_pool = torch.cat([torch.ones_like(forget_t), torch.zeros_like(retain_t)])
    mask = salun_mask(student, train, forget_t, cfg.salun_sparsity) if cfg.salun_sparsity > 0 else None

    acc_val_t = round(accuracy(teacher, held, val_t), 2)
    history = []
    start = time.time()
    for epoch in range(cfg.epochs):
        acc_forget_s = round(accuracy(student, train, forget_t, augment=True, generator=gen_dev), 2)
        acc_diff = acc_forget_s - acc_val_t
        if acc_diff <= -0.01:
            history.append({"epoch": epoch + 1, "stopped": True, "acc_forget_s": acc_forget_s,
                            "acc_val_t": acc_val_t})
            break
        temperature = float(np.exp(cfg.alpha * acc_diff))
        student.train()
        perm = torch.randperm(int(pool.numel()), generator=gen_cpu).to(device)
        total, batches = 0.0, 0
        for b in range(0, int(pool.numel()), cfg.batch_size):
            sel = perm[b:b + cfg.batch_size]
            x, _ = train.batch(pool[sel], augment=True, generator=gen_dev)
            flags = flags_pool[sel]
            with torch.no_grad():
                teacher_logits = teacher(x)
            optimizer.zero_grad(set_to_none=True)
            loss = lotus_loss(student(x), flags, teacher_logits, temperature, cfg)
            loss.backward()
            if mask is not None:
                for n, p in student.named_parameters():
                    p.grad.mul_(mask[n])
            optimizer.step()
            total += loss.item()
            batches += 1
        history.append({"epoch": epoch + 1, "temperature": temperature, "acc_forget_s": acc_forget_s,
                        "acc_val_t": acc_val_t, "loss": total / max(1, batches)})
    student.eval()
    return student, {"seconds": time.time() - start, "history": history}


def default_alpha() -> float:
    """Alpha chosen by the paper's search over {2, 4, 8, 16} (method/tune_alpha.py)."""
    path = Path(__file__).resolve().parent / "alpha_selected.json"
    if path.exists():
        return float(json.loads(path.read_text())["selected_alpha"])
    return 2.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method-name", default="lotus")
    parser.add_argument("--instances", default="all", help="all | dev | test | comma list")
    parser.add_argument("--checkpoints-root", type=Path, default=CHECKPOINTS_ROOT)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--original", type=Path, default=ORIGINAL_PATH)
    parser.add_argument("--alpha", type=float, default=default_alpha(),
                        help="default: method/alpha_selected.json (paper's alpha search), else 2")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--transformer", choices=("gumbel", "softmax"), default="gumbel")
    parser.add_argument("--no-smoothing", action="store_true")
    parser.add_argument("--salun-sparsity", type=float, default=0.0)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    cfg = LotusConfig(alpha=args.alpha, lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
                      seed=args.seed, transformer=args.transformer, smoothing=not args.no_smoothing,
                      salun_sparsity=args.salun_sparsity)

    names = (instance_names(args.instances) if args.instances in ("all", "dev", "test")
             else args.instances.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    data = load_cifar10(args.data_root)
    train = DeviceImages(data["train_x"], data["train_y"], device)
    held = DeviceImages(data["test_x"], data["test_y"], device)
    original = load_original(device, args.original)
    for name in names:
        out = args.checkpoints_root / args.method_name / f"{name}.pt"
        if args.skip_existing and out.exists():
            continue
        inst = load_instance(name, args.split_dir)
        model, info = unlearn(original, train, held, inst, cfg, device)
        save_submission(model, args.method_name, name, args.checkpoints_root)
        log = {"method": "lotus", "config": asdict(cfg), **info}
        out.with_suffix(".json").write_text(json.dumps(log, indent=2))
        epochs_run = sum(1 for h in info["history"] if not h.get("stopped"))
        print(f"{args.method_name}/{name}: {epochs_run} epochs, "
              f"last tau {info['history'][-1].get('temperature', math.nan) if info['history'] else math.nan}, "
              f"{info['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
