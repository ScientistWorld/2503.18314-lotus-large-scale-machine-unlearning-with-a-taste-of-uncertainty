from collections import defaultdict

import torch
import torch.nn.functional as F


@torch.inference_mode()
def collect_probs(model, loader, device):
    model.eval()
    probs = []
    labels = []
    preds = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        p = F.softmax(logits, dim=1).cpu()
        probs.append(p)
        labels.append(y.cpu())
        preds.append(p.argmax(dim=1))
    return torch.cat(probs), torch.cat(labels), torch.cat(preds)


def accuracy_from_preds(preds, labels):
    return (preds == labels).float().mean().item()


def js_divergence(p, q, eps=1e-8):
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    midpoint = 0.5 * (p + q)
    return 0.5 * (
        F.kl_div(midpoint.log(), p, reduction="none").sum(dim=-1)
        + F.kl_div(midpoint.log(), q, reduction="none").sum(dim=-1)
    )


def mean_jsd(probs_a, probs_b):
    return js_divergence(probs_a, probs_b).mean().item()


def rf_jsd(unlearned_forget_probs, forget_labels, original_unseen_probs, unseen_labels):
    by_forget = defaultdict(list)
    by_unseen = defaultdict(list)
    for p, y in zip(unlearned_forget_probs, forget_labels):
        by_forget[int(y)].append(p)
    for p, y in zip(original_unseen_probs, unseen_labels):
        by_unseen[int(y)].append(p)

    class_forget = []
    class_unseen = []
    for label in sorted(set(by_forget).intersection(by_unseen)):
        p = torch.stack(by_forget[label]).mean(dim=0)
        q = torch.stack(by_unseen[label]).mean(dim=0)
        class_forget.append(p / p.sum())
        class_unseen.append(q / q.sum())
    if not class_forget:
        return float("nan")
    return js_divergence(torch.stack(class_forget), torch.stack(class_unseen)).mean().item()


def entropy_mia_accuracy(member_probs, nonmember_probs):
    """Threshold entropy attack; 0.5 is random guessing, higher means more leakage."""
    member_entropy = -(member_probs.clamp_min(1e-8) * member_probs.clamp_min(1e-8).log()).sum(dim=1)
    nonmember_entropy = -(
        nonmember_probs.clamp_min(1e-8) * nonmember_probs.clamp_min(1e-8).log()
    ).sum(dim=1)
    scores = torch.cat([-member_entropy, -nonmember_entropy])
    labels = torch.cat([torch.ones_like(member_entropy), torch.zeros_like(nonmember_entropy)])
    candidates = torch.unique(scores).sort().values
    best = 0.0
    for threshold in candidates:
        pred = (scores >= threshold).float()
        best = max(best, (pred == labels).float().mean().item())
    return best
