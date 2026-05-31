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
    """Repository-compatible Jensen-Shannon divergence.

    The LoTUS release normalizes the full prediction matrix, not each sample
    independently, before applying `torch.nn.functional.kl_div(...,
    reduction="batchmean")`. This preserves the paper-code scale reported as
    `JSD x 1e4` in the tables.
    """
    p = p.clamp(min=eps, max=1.0)
    q = q.clamp(min=eps, max=1.0)
    p = p / p.sum()
    q = q / q.sum()
    midpoint = 0.5 * (p + q)
    return 0.5 * (
        F.kl_div(p.log(), midpoint, reduction="batchmean")
        + F.kl_div(q.log(), midpoint, reduction="batchmean")
    )


def mean_jsd(probs_a, probs_b):
    return js_divergence(probs_a, probs_b).item()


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
    return js_divergence(torch.stack(class_forget), torch.stack(class_unseen)).item()


def entropy_mia_score(forget_probs, retain_probs, test_probs, val_probs):
    """Entropy membership attack score used in the paper's Avg Gap.

    The released LoTUS evaluator trains a one-dimensional entropy classifier
    with retain samples as members and test/validation samples as non-members,
    then reports the fraction of forget samples predicted as members. For this
    1D setting, a threshold search is equivalent to fitting the monotone
    logistic boundary without adding a scikit-learn dependency.
    """
    forget_entropy = entropy(forget_probs)
    retain_entropy = entropy(retain_probs)
    nonmember_entropy = torch.cat([entropy(test_probs), entropy(val_probs)])
    thresholds = torch.unique(torch.cat([retain_entropy, nonmember_entropy])).sort().values
    if thresholds.numel() == 0:
        return float("nan")

    best_threshold = thresholds[0]
    best_balanced_acc = -1.0
    for threshold in thresholds:
        retain_acc = (retain_entropy <= threshold).float().mean().item()
        nonmember_acc = (nonmember_entropy > threshold).float().mean().item()
        balanced_acc = 0.5 * (retain_acc + nonmember_acc)
        if balanced_acc > best_balanced_acc:
            best_balanced_acc = balanced_acc
            best_threshold = threshold
    return (forget_entropy <= best_threshold).float().mean().item()


def entropy(probs):
    probs = probs.clamp_min(1e-8)
    return -(probs * probs.log()).sum(dim=1)
