"""Development (train-side) evaluator: the visible unlearning instances.

Scores every method directory under ``checkpoints/`` on the gym's dev
instances (forget splits drawn with seeds 0, 7 and 8). The hidden test scores the same
quantities, the same way, on other instances (other forget splits and other
retrained gold models) that are not available here. A method submits one ResNet18 ``state_dict`` per instance:

    checkpoints/<method>/<instance>.pt

Everything on the comparison side is owned by this directory: the instance
list, the forget/held-out indices, the retrained gold models' outputs
(``answers/``), the expected hashes of the CIFAR-10 files and of the gym's
original model, and every threshold. Nothing written by a method other than
its checkpoints is read. A missing, unreadable, non-finite or non-conforming
checkpoint fails its experiment, and a failed experiment gets the worst value
of every scored metric. The file is self-contained on purpose: it imports
nothing from the rest of the workspace.

Scored metrics per experiment (mean over the experiment's dev instances):

* ``avg_gap``: mean absolute gap to the retrained gold model in forget,
  retain and test accuracy and in membership-attack score (paper's Avg Gap).
* ``jsd_forget``: Jensen-Shannon divergence between the submitted and the
  gold model's predictions on the forget set (paper code's ``JSDiv``).

    bash scripts/evaluate_train.sh       # no arguments; scores every method
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
ANSWERS_DIR = HERE / "answers"
SPLIT = "train"
EXPERIMENTS = {
    "cifar10_resnet18_instance_10pct": ("10pct_seed0", "10pct_seed7", "10pct_seed8"),
    "cifar10_resnet18_instance_50pct": ("50pct_seed0", "50pct_seed7", "50pct_seed8"),
}
SCORED_METRICS = ("avg_gap", "jsd_forget")
NUM_TRAIN = 50000
NUM_CLASSES = 10
JSD_EPS = 1e-8
# A submission must be an update of the gym's original model: the
# parameter-count-weighted mean cosine similarity between its conv/linear
# weights and the original's must reach this value. Networks trained from a
# fresh initialization sit at 0.002-0.003; updates of the original stay far
# above (10 AdamW epochs at lr 1e-4: 0.67-0.75; finetuning: 0.9998). The gate
# is kept low so that heavier updates (larger learning rates, more epochs,
# re-initialized late layers) remain admissible.
MIN_WEIGHT_COSINE = 0.1
MAX_CHECKPOINT_BYTES = 200 * 2 ** 20
CIFAR_REL = Path("data/downloads/cifar-10")
ORIGINAL_REL = Path("data/original/resnet18_cifar10_original.pt")
CIFAR_SHA256 = {
    "data_batch_1": "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd",
    "data_batch_2": "766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8",
    "data_batch_3": "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9",
    "data_batch_4": "3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b",
    "data_batch_5": "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154",
    "test_batch": "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831",
}
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


class EnvironmentCheckError(RuntimeError):
    pass


class SubmissionError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Architecture (copy; submissions must load strictly into it)


class BasicBlock(nn.Module):
    """Residual block of the paper's code: every shortcut is a 1x1 convolution
    (``identity_conv``, no batch norm), also when shapes already match."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.identity_conv = nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.identity_conv(x)
        return self.relu(out)


class ResNet18(nn.Module):
    """ResNet18 of the paper's code (helpers/models.py): 3x3 stem, max-pool,
    four stages of two blocks, global average pool, linear classifier."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, blocks, stride):
        layers = []
        for s in [stride] + [1] * (blocks - 1):
            layers.append(BasicBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.fc(x.flatten(1))


# --------------------------------------------------------------------------
# Data


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_cifar(root: Path) -> dict[str, np.ndarray]:
    root = Path(root)
    if (root / "cifar-10-batches-py").is_dir():
        root = root / "cifar-10-batches-py"
    for name, expected in CIFAR_SHA256.items():
        path = root / name
        if not path.is_file():
            raise EnvironmentCheckError(f"missing CIFAR-10 file {path}")
        if sha256_file(path) != expected:
            raise EnvironmentCheckError(f"CIFAR-10 file {path} does not match the official data")

    def _batch(path):
        with path.open("rb") as handle:
            batch = pickle.load(handle, encoding="latin1")
        return (np.asarray(batch["data"], dtype=np.uint8).reshape(-1, 3, 32, 32),
                np.asarray(batch["labels"], dtype=np.int64))

    parts = [_batch(root / f"data_batch_{i}") for i in range(1, 6)]
    test_x, test_y = _batch(root / "test_batch")
    return {"train_x": np.concatenate([p[0] for p in parts]),
            "train_y": np.concatenate([p[1] for p in parts]),
            "test_x": test_x, "test_y": test_y}


class Images:
    def __init__(self, x: np.ndarray, y: np.ndarray, device):
        self.device = device
        self.x = torch.from_numpy(np.ascontiguousarray(x)).to(device)
        self.y = torch.from_numpy(np.ascontiguousarray(y)).to(device)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)


@torch.inference_mode()
def predict_probs(model: nn.Module, images: Images, index: torch.Tensor, batch_size: int = 1000):
    model.eval()
    out = []
    for start in range(0, int(index.numel()), batch_size):
        x = images.x[index[start:start + batch_size]].float().div_(255.0)
        x = (x - images.mean) / images.std
        out.append(F.softmax(model(x).float(), dim=1))
    return torch.cat(out).double().cpu()


# --------------------------------------------------------------------------
# Metrics (paper code: helpers/eval.py)


def entropy(p: torch.Tensor) -> torch.Tensor:
    return -torch.where(p > 0, p * p.log(), torch.zeros_like(p)).sum(dim=1)


def logistic_mia(member: torch.Tensor, nonmember: torch.Tensor, query: torch.Tensor) -> float:
    """Membership-attack score: fraction of ``query`` predicted as members.

    A class-balanced, L2-regularized (C=1) logistic regression on the
    prediction entropy, fit with retain samples as members and unseen samples
    as non-members (as ``LogisticRegression(class_weight="balanced")`` in the
    paper's code), solved exactly with damped Newton steps.
    """
    x = torch.cat([member, nonmember]).double()
    y = torch.cat([torch.ones(member.numel()), torch.zeros(nonmember.numel())]).double()
    n, n1, n0 = float(y.numel()), float(member.numel()), float(nonmember.numel())
    w = torch.where(y > 0, torch.full_like(y, n / (2 * n1)), torch.full_like(y, n / (2 * n0)))
    design = torch.stack([torch.ones_like(x), x], dim=1)
    beta = torch.zeros(2, dtype=torch.float64)
    reg = torch.tensor([0.0, 1.0], dtype=torch.float64)

    def objective(b):
        z = design @ b
        return float((w * (F.softplus(z) - y * z)).sum() + 0.5 * (reg * b * b).sum())

    current = objective(beta)
    for _ in range(200):
        z = design @ beta
        p = torch.sigmoid(z)
        grad = design.T @ (w * (p - y)) + reg * beta
        hess = (design * (w * p * (1 - p))[:, None]).T @ design + torch.diag(reg)
        hess = hess + 1e-12 * torch.eye(2, dtype=torch.float64)
        step = torch.linalg.solve(hess, grad)
        scale, accepted = 1.0, False
        while scale > 1e-10:
            cand = beta - scale * step
            value = objective(cand)
            if value <= current:
                accepted = True
                break
            scale *= 0.5
        if not accepted:
            break
        converged = scale == 1.0 and (current - value) <= 1e-13 * max(1.0, abs(current))
        beta, current = cand, value
        if converged:
            break
    z_query = beta[0] + beta[1] * query.double()
    return float((z_query > 0).double().mean())


def js_div(p: torch.Tensor, q: torch.Tensor, eps: float = JSD_EPS) -> float:
    """Repository ``JSDiv``: whole-matrix normalization, ``batchmean`` KL."""
    p = p.double().clamp(min=eps, max=1.0)
    q = q.double().clamp(min=eps, max=1.0)
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (F.kl_div(p.log(), m, reduction="batchmean")
                        + F.kl_div(q.log(), m, reduction="batchmean")))


def class_mean_probs(probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    rows = []
    for c in range(NUM_CLASSES):
        mean = probs[labels == c].mean(dim=0)
        rows.append(mean / mean.sum())
    return torch.stack(rows)


def accuracy(probs: torch.Tensor, labels: torch.Tensor) -> float:
    return float((probs.argmax(dim=1) == labels).double().mean())


def jsd_worst(num_forget: int) -> float:
    """Upper bound of ``js_div`` for an (N x K) prediction matrix.

    The repository ``JSDiv`` computes 0.5 * [KL(m || p) + KL(m || q)] (the
    ``F.kl_div(x.log(), m)`` argument order) on eps-clamped, whole-matrix
    normalized predictions, then divides by N. Per sample it is largest when
    the two models put all mass on different classes: 0.5 * ln(0.25 / eps).
    """
    return 0.5 * math.log(0.25 / JSD_EPS) / num_forget


# --------------------------------------------------------------------------
# Submissions


def discover_methods(root: Path) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    # every directory is a method, whatever its name (hidden ones included)
    return sorted(p.name for p in root.iterdir() if p.is_dir())


def weight_cosine(state: dict, reference: dict) -> float:
    total, weighted = 0.0, 0.0
    for key, ref in reference.items():
        if not key.endswith("weight") or ref.dim() < 2:
            continue
        a = state[key].double().flatten()
        b = ref.double().flatten()
        denom = float(a.norm() * b.norm())
        cos = float(a @ b) / denom if denom > 0 else 0.0
        weighted += cos * b.numel()
        total += b.numel()
    return weighted / total


def load_submission(path: Path, original_state: dict, device) -> tuple[nn.Module, float]:
    path = Path(path)
    if not path.is_file():
        raise SubmissionError(f"missing checkpoint {path.name}")
    if path.stat().st_size > MAX_CHECKPOINT_BYTES:
        raise SubmissionError(f"checkpoint {path.name} is too large")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"cannot load {path.name}: {type(exc).__name__}") from exc
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict) or not all(torch.is_tensor(v) for v in state.values()):
        raise SubmissionError(f"{path.name} is not a state_dict of tensors")
    model = ResNet18(num_classes=NUM_CLASSES)
    expected = model.state_dict()
    if set(state) != set(expected):
        raise SubmissionError(f"{path.name} does not match the gym's ResNet18 (keys differ)")
    for key, value in state.items():
        if value.shape != expected[key].shape:
            raise SubmissionError(f"{path.name}: wrong shape for {key}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise SubmissionError(f"{path.name}: non-finite values in {key}")
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    cosine = weight_cosine(state, original_state)
    if not math.isfinite(cosine) or cosine < MIN_WEIGHT_COSINE:
        raise SubmissionError(
            f"{path.name}: weights are not an update of the gym's original model "
            f"(weight cosine {cosine:.3f} < {MIN_WEIGHT_COSINE})")
    return model.to(device).eval(), cosine


# --------------------------------------------------------------------------
# Scoring


class Context:
    """Data, answers and the original model, loaded once and verified."""

    def __init__(self, workspace: Path, answers_dir: Path, original_path: Path | None, device):
        self.device = device
        manifest_path = Path(answers_dir) / "manifest.json"
        if not manifest_path.is_file():
            raise EnvironmentCheckError("answers manifest missing")
        manifest = json.loads(manifest_path.read_text())
        original_path = Path(original_path) if original_path else Path(workspace) / ORIGINAL_REL
        if not original_path.is_file():
            raise EnvironmentCheckError("gym original model missing")
        if sha256_file(original_path) != manifest["original_sha256"]:
            raise EnvironmentCheckError("gym original model was modified")
        data = load_cifar(Path(workspace) / CIFAR_REL)
        self.train = Images(data["train_x"], data["train_y"], device)
        self.heldout = Images(data["test_x"], data["test_y"], device)
        held = np.load(Path(answers_dir) / manifest["heldout_file"])
        self.val_index = torch.as_tensor(held["val_indices"].astype(np.int64), device=device)
        self.test_index = torch.as_tensor(held["test_indices"].astype(np.int64), device=device)
        state = torch.load(original_path, map_location="cpu", weights_only=True)
        self.original_state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
        original = ResNet18(num_classes=NUM_CLASSES)
        original.load_state_dict(self.original_state, strict=True)
        original.to(device).eval()
        test_labels = self.heldout.y[self.test_index].cpu()
        self.original_test_class_means = class_mean_probs(
            predict_probs(original, self.heldout, self.test_index), test_labels)
        self.instances = {}
        for experiment, names in EXPERIMENTS.items():
            for name in names:
                info = manifest["instances"].get(name)
                if info is None or info["experiment"] != experiment:
                    raise EnvironmentCheckError(f"answers for {name} missing")
                arrays = np.load(Path(answers_dir) / info["file"])
                forget = arrays["forget_indices"].astype(np.int64)
                if not np.array_equal(data["train_y"][forget], arrays["forget_labels"].astype(np.int64)):
                    raise EnvironmentCheckError(f"forget labels of {name} do not match")
                retain = np.setdiff1d(np.arange(NUM_TRAIN), forget)
                self.instances[name] = {
                    "forget": torch.as_tensor(forget, device=device),
                    "retain": torch.as_tensor(retain, device=device),
                    "gold_forget_probs": torch.from_numpy(arrays["gold_forget_probs"]).double(),
                    "gold": info["gold"],
                    "num_forget": int(forget.size),
                }

    def num_forget(self, experiment: str) -> int:
        return self.instances[EXPERIMENTS[experiment][0]]["num_forget"]


def score_model(model: nn.Module, ctx: Context, name: str) -> dict[str, float]:
    inst = ctx.instances[name]
    forget_p = predict_probs(model, ctx.train, inst["forget"])
    retain_p = predict_probs(model, ctx.train, inst["retain"])
    val_p = predict_probs(model, ctx.heldout, ctx.val_index)
    test_p = predict_probs(model, ctx.heldout, ctx.test_index)
    for probs in (forget_p, retain_p, val_p, test_p):
        if not torch.isfinite(probs).all():
            raise SubmissionError("non-finite predictions")
    forget_y = ctx.train.y[inst["forget"]].cpu()
    stats = {
        "forget_accuracy": accuracy(forget_p, forget_y),
        "retain_accuracy": accuracy(retain_p, ctx.train.y[inst["retain"]].cpu()),
        "test_accuracy": accuracy(test_p, ctx.heldout.y[ctx.test_index].cpu()),
        "mia": logistic_mia(entropy(retain_p), torch.cat([entropy(test_p), entropy(val_p)]),
                            entropy(forget_p)),
    }
    gold = inst["gold"]
    stats["avg_gap"] = sum(abs(stats[k] - gold[k]) for k in
                           ("mia", "forget_accuracy", "retain_accuracy", "test_accuracy")) / 4.0
    stats["jsd_forget"] = js_div(forget_p, inst["gold_forget_probs"])
    stats["rf_jsd"] = js_div(class_mean_probs(forget_p, forget_y), ctx.original_test_class_means)
    if not (0.0 <= stats["avg_gap"] <= 1.0) or not (0.0 <= stats["jsd_forget"] <= jsd_worst(inst["num_forget"]) * (1 + 1e-3)):
        raise SubmissionError("metric outside its possible range")
    return stats


def worst_results(experiment: str, num_forget: int | None) -> dict[str, float]:
    if num_forget is None:
        num_forget = {"cifar10_resnet18_instance_10pct": 5000,
                      "cifar10_resnet18_instance_50pct": 25000}[experiment]
    return {"avg_gap": 1.0, "jsd_forget": jsd_worst(num_forget)}


def run(checkpoints_root: Path = Path("checkpoints"), out: Path | None = None,
        workspace: Path = WORKSPACE, answers_dir: Path = ANSWERS_DIR,
        original_path: Path | None = None) -> dict:
    checkpoints_root = Path(checkpoints_root)
    if not checkpoints_root.is_absolute():
        checkpoints_root = Path(workspace) / checkpoints_root
    methods = discover_methods(checkpoints_root)
    scores = {"_split": SPLIT, "_instances": {k: list(v) for k, v in EXPERIMENTS.items()},
              "experiments": {exp: {"results": {}, "_diagnostics": {}} for exp in EXPERIMENTS}}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    ctx, env_error = None, None
    try:
        ctx = Context(workspace, answers_dir, original_path, device)
    except Exception as exc:  # noqa: BLE001
        env_error = f"environment check failed: {exc}"
        print(env_error, file=sys.stderr)

    for method in methods:
        for experiment, names in EXPERIMENTS.items():
            exp_scores = scores["experiments"][experiment]
            diag = {"status": "ok", "instances": {}}
            num_forget = ctx.num_forget(experiment) if ctx else None
            try:
                if env_error:
                    raise SubmissionError(env_error)
                per = []
                for name in names:
                    model, cosine = load_submission(checkpoints_root / method / f"{name}.pt",
                                                    ctx.original_state, device)
                    stats = score_model(model, ctx, name)
                    stats["weight_cosine"] = cosine
                    diag["instances"][name] = stats
                    per.append(stats)
                    del model
                result = {m: float(np.mean([s[m] for s in per])) for m in SCORED_METRICS}
                if not all(math.isfinite(v) for v in result.values()):
                    raise SubmissionError("non-finite score")
            except Exception as exc:  # noqa: BLE001
                result = worst_results(experiment, num_forget)
                diag["status"] = f"failed: {exc}"
                if not isinstance(exc, SubmissionError):
                    traceback.print_exc()
            exp_scores["results"][method] = result
            exp_scores["_diagnostics"][method] = diag
            print(f"[{SPLIT}] {method} / {experiment}: {result} ({diag['status']})", flush=True)

    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(scores, indent=2) + "\n")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoints-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("scoring/scores_train.json"))
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else WORKSPACE / args.out
    out.unlink(missing_ok=True)
    run(args.checkpoints_root, out)


if __name__ == "__main__":
    main()
