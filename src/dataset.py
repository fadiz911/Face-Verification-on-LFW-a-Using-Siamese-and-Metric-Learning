"""LFW-a dataset utilities: pair parsing, dataset classes, batch samplers."""
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms


# ── Pair file parser ──────────────────────────────────────────────────────────

def parse_pairs_file(filepath: str, data_root: str) -> Tuple[List, List]:
    """Parse an LFW pairs file.

    Returns:
        same_pairs: list of (img1_path, img2_path, label=1)
        diff_pairs: list of (img1_path, img2_path, label=0)
    """
    with open(filepath) as f:
        lines = f.read().splitlines()

    n = int(lines[0].strip())  # number of pairs per type

    def img_path(name: str, num: int) -> str:
        return os.path.join(data_root, name, f"{name}_{num:04d}.jpg")

    same_pairs, diff_pairs = [], []

    for line in lines[1: n + 1]:
        parts = line.split("\t")
        name, n1, n2 = parts[0], int(parts[1]), int(parts[2])
        same_pairs.append((img_path(name, n1), img_path(name, n2), 1))

    for line in lines[n + 1: 2 * n + 1]:
        parts = line.split("\t")
        name1, n1, name2, n2 = parts[0], int(parts[1]), parts[2], int(parts[3])
        diff_pairs.append((img_path(name1, n1), img_path(name2, n2), 0))

    return same_pairs, diff_pairs


def build_identity_map(
    data_root: str,
    same_pairs: List,
    diff_pairs: List,
) -> Dict[str, List[str]]:
    """Build identity → list[image_path] from images seen in the pairs.

    Used for triplet sampling — ensures we only use the same underlying images
    as the BCE / contrastive experiments (fairness constraint).
    """
    identity_map: Dict[str, List[str]] = defaultdict(set)
    for path1, path2, _ in same_pairs + diff_pairs:
        for path in (path1, path2):
            name = os.path.basename(os.path.dirname(path))
            identity_map[name].add(path)
            
    # keep only identities with ≥2 images (needed for anchor+positive)
    return {k: list(v) for k, v in identity_map.items() if len(v) >= 2}


# ── Transforms ────────────────────────────────────────────────────────────────

def get_train_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),  # grayscale
    ])


def get_val_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


# ── Pair dataset (for BCE and contrastive) ────────────────────────────────────

class LFWPairDataset(Dataset):
    """Dataset that yields (img1, img2, label) pairs.

    label=1 → same person, label=0 → different person.
    """

    def __init__(
        self,
        pairs: List[Tuple[str, str, int]],
        transform: Optional[transforms.Compose] = None,
    ):
        self.pairs = pairs
        self.transform = transform
        self._img_cache: Dict[str, np.ndarray] = {}

    def _load_image(self, path: str) -> Image.Image:
        if path not in self._img_cache:
            self._img_cache[path] = np.array(Image.open(path).convert("L"))
        return Image.fromarray(self._img_cache[path], mode="L")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        path1, path2, label = self.pairs[idx]
        img1 = self._load_image(path1)
        img2 = self._load_image(path2)
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        return img1, img2, torch.tensor(label, dtype=torch.float32)


# ── PK batch sampler (for online triplet mining) ──────────────────────────────

class PKSampler(Sampler):
    """Samples P identities × K images per batch for online triplet mining.

    Args:
        identity_map: dict mapping identity → list of image indices in dataset
        P: number of identities per batch
        K: number of images per identity
        n_batches: how many batches per epoch
    """

    def __init__(
        self,
        identity_to_indices: Dict[str, List[int]],
        P: int,
        K: int,
        n_batches: int,
    ):
        self.identity_to_indices = identity_to_indices
        self.identities = [k for k, v in identity_to_indices.items() if len(v) >= K]
        self.P = P
        self.K = K
        self.n_batches = n_batches

    def __iter__(self):
        for _ in range(self.n_batches):
            selected = random.sample(self.identities, min(self.P, len(self.identities)))
            batch = []
            for identity in selected:
                indices = self.identity_to_indices[identity]
                if len(indices) >= self.K:
                    batch.extend(random.sample(indices, self.K))
                else:
                    batch.extend(random.choices(indices, k=self.K))
            yield batch

    def __len__(self) -> int:
        return self.n_batches


class LFWTripletDataset(Dataset):
    """Dataset that yields individual images with their identity label.

    Used with PKSampler; online mining is performed in the training loop.
    """

    def __init__(
        self,
        identity_map: Dict[str, List[str]],
        transform: Optional[transforms.Compose] = None,
    ):
        self.transform = transform
        self._img_cache: Dict[str, np.ndarray] = {}
        # build flat list of (image_path, identity_id)
        self.samples: List[Tuple[str, int]] = []
        self.identity_to_indices: Dict[str, List[int]] = defaultdict(list)

        for identity_id, (name, paths) in enumerate(sorted(identity_map.items())):
            for path in paths:
                idx = len(self.samples)
                self.samples.append((path, identity_id))
                self.identity_to_indices[name].append(idx)

        self.identity_names = sorted(identity_map.keys())

    def _load_image(self, path: str) -> Image.Image:
        if path not in self._img_cache:
            self._img_cache[path] = np.array(Image.open(path).convert("L"))
        return Image.fromarray(self._img_cache[path], mode="L")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, identity_id = self.samples[idx]
        img = self._load_image(path)
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(identity_id, dtype=torch.long)


# ── Dataset factory ───────────────────────────────────────────────────────────

def make_pair_loaders(
    train_pairs: List,
    val_pairs: List,
    test_pairs: List,
    img_size: int,
    batch_size: int,
    num_workers: int,
    pin_memory: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = LFWPairDataset(train_pairs, transform=get_train_transform(img_size))
    val_ds = LFWPairDataset(val_pairs, transform=get_val_transform(img_size))
    test_ds = LFWPairDataset(test_pairs, transform=get_val_transform(img_size))

    pw = num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=pw,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=pw,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=pw,
    )
    return train_loader, val_loader, test_loader


def make_triplet_loader(
    identity_map: Dict[str, List[str]],
    img_size: int,
    P: int,
    K: int,
    n_batches: int,
    num_workers: int,
    train: bool = True,
    pin_memory: bool = False,
) -> DataLoader:
    transform = get_train_transform(img_size) if train else get_val_transform(img_size)
    dataset = LFWTripletDataset(identity_map, transform=transform)
    sampler = PKSampler(dataset.identity_to_indices, P=P, K=K, n_batches=n_batches)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
