import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Subset


CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
CIFAR10_STD = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)


def _load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


class CIFAR10Array(Dataset):
    """CIFAR-10 loader for the extracted python batch files."""

    def __init__(self, root: str | Path, train: bool, augment: bool = False):
        root = Path(root)
        if (root / "cifar-10-batches-py").exists():
            root = root / "cifar-10-batches-py"
        self.root = root
        self.train = train
        self.augment = augment
        if train:
            arrays = []
            labels = []
            for idx in range(1, 6):
                batch = _load_pickle(root / f"data_batch_{idx}")
                arrays.append(batch["data"])
                labels.extend(batch["labels"])
            data = np.concatenate(arrays, axis=0)
        else:
            batch = _load_pickle(root / "test_batch")
            data = batch["data"]
            labels = batch["labels"]
        self.images = data.reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
        self.targets = np.asarray(labels, dtype=np.int64)
        meta = _load_pickle(root / "batches.meta")
        self.classes = list(meta["label_names"])
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index])
        if self.augment:
            image = _random_crop_flip(image)
        image = (image - CIFAR10_MEAN) / CIFAR10_STD
        return image, int(self.targets[index])


def _random_crop_flip(image: torch.Tensor) -> torch.Tensor:
    padded = torch.nn.functional.pad(image, (4, 4, 4, 4), mode="reflect")
    top = torch.randint(0, 9, ()).item()
    left = torch.randint(0, 9, ()).item()
    cropped = padded[:, top : top + 32, left : left + 32]
    if torch.rand(()) < 0.5:
        cropped = torch.flip(cropped, dims=(2,))
    return cropped


def stratified_val_test_split(targets, seed: int, val_fraction: float = 0.5):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    val_indices = []
    test_indices = []
    for label in np.unique(targets):
        indices = np.flatnonzero(targets == label)
        rng.shuffle(indices)
        n_val = int(round(len(indices) * val_fraction))
        val_indices.extend(indices[:n_val].tolist())
        test_indices.extend(indices[n_val:].tolist())
    return sorted(val_indices), sorted(test_indices)


def instance_forget_retain_split(targets, seed: int, forget_fraction: float):
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    forget_indices = []
    retain_indices = []
    for label in np.unique(targets):
        indices = np.flatnonzero(targets == label)
        rng.shuffle(indices)
        n_forget = max(1, int(round(len(indices) * forget_fraction)))
        forget_indices.extend(indices[:n_forget].tolist())
        retain_indices.extend(indices[n_forget:].tolist())
    return sorted(forget_indices), sorted(retain_indices)


def limit_per_class(indices, targets, max_per_class: int | None, seed: int):
    if max_per_class is None:
        return list(indices)
    rng = np.random.default_rng(seed)
    targets = np.asarray(targets)
    selected = []
    indices = np.asarray(indices)
    for label in np.unique(targets[indices]):
        class_indices = indices[targets[indices] == label].copy()
        rng.shuffle(class_indices)
        selected.extend(class_indices[:max_per_class].tolist())
    return sorted(selected)


def build_cifar10_splits(
    data_root: str | Path,
    seed: int = 0,
    forget_fraction: float = 0.1,
    max_train_per_class: int | None = None,
    max_eval_per_class: int | None = None,
):
    train_base = CIFAR10Array(data_root, train=True, augment=False)
    train_aug = CIFAR10Array(data_root, train=True, augment=True)
    held_out = CIFAR10Array(data_root, train=False, augment=False)

    train_indices = limit_per_class(
        range(len(train_base)), train_base.targets, max_train_per_class, seed
    )
    train_targets = train_base.targets[train_indices]
    local_forget, local_retain = instance_forget_retain_split(
        train_targets, seed=seed, forget_fraction=forget_fraction
    )
    forget_indices = [train_indices[i] for i in local_forget]
    retain_indices = [train_indices[i] for i in local_retain]

    val_indices, test_indices = stratified_val_test_split(held_out.targets, seed)
    val_indices = limit_per_class(val_indices, held_out.targets, max_eval_per_class, seed)
    test_indices = limit_per_class(
        test_indices, held_out.targets, max_eval_per_class, seed + 1
    )

    return {
        "train": Subset(train_aug, train_indices),
        "train_eval": Subset(train_base, train_indices),
        "forget_aug": Subset(train_aug, forget_indices),
        "forget": Subset(train_base, forget_indices),
        "retain": Subset(train_base, retain_indices),
        "retain_aug": Subset(train_aug, retain_indices),
        "val": Subset(held_out, val_indices),
        "test": Subset(held_out, test_indices),
        "num_classes": 10,
        "classes": train_base.classes,
    }
