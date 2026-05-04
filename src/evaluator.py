"""Evaluation utilities: verification accuracy, ROC/AUC, N-way one-shot."""
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from .dataset import LFWPairDataset, get_val_transform
from .model import SiameseBCE, SiameseEmbedding


# ── Similarity computation ────────────────────────────────────────────────────

@torch.no_grad()
def compute_similarities(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run model over a pair dataloader, return (similarities, labels)."""
    model.eval()
    all_sims, all_labels = [], []

    for img1, img2, labels in loader:
        img1, img2 = img1.to(device), img2.to(device)

        if isinstance(model, SiameseBCE):
            sims = model(img1, img2).cpu()           # (B,) in (0,1)
        else:
            e1 = model(img1)
            e2 = model(img2)
            # cosine similarity → (0, 1) via (1 + cos) / 2
            sims = F.cosine_similarity(e1, e2).cpu()

        all_sims.append(sims.numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_sims), np.concatenate(all_labels)


# ── Verification metrics ──────────────────────────────────────────────────────

def compute_verification_metrics(
    similarities: np.ndarray,
    labels: np.ndarray,
) -> Dict:
    """Compute accuracy (at best threshold), ROC curve, and AUC."""
    fpr, tpr, thresholds = roc_curve(labels, similarities)
    auc = roc_auc_score(labels, similarities)

    # Best threshold: maximizes accuracy = (TP + TN) / N
    n = len(labels)
    accuracies = []
    for t in thresholds:
        preds = (similarities >= t).astype(float)
        acc = (preds == labels).mean()
        accuracies.append(acc)

    best_idx = int(np.argmax(accuracies))
    best_thresh = float(thresholds[best_idx])
    best_acc = float(accuracies[best_idx])

    return {
        "accuracy": best_acc,
        "threshold": best_thresh,
        "auc": float(auc),
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
    }


# ── N-way one-shot episodes ───────────────────────────────────────────────────

def generate_episodes(
    identity_map: Dict[str, List[str]],
    n_ways: List[int],
    n_episodes: int,
    seed: int = 42,
) -> Dict[int, List[Dict]]:
    """Generate fixed evaluation episodes for all N-way settings.

    Each episode:
        - query: one image path
        - support: list of N image paths (one same-person, N-1 different)
        - answer: index (always 0 after shuffle)

    Episodes are generated once and reused across all models.

    Returns:
        episodes[N] = list of episode dicts
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Filter: identities with ≥2 images (need query + one support)
    valid = {k: v for k, v in identity_map.items() if len(v) >= 2}
    identities = sorted(valid.keys())

    episodes: Dict[int, List[Dict]] = {}
    for N in n_ways:
        eps = []
        for _ in range(n_episodes):
            # Sample true identity (need ≥2 images: query + support)
            true_id = rng.choice(identities)
            imgs = valid[true_id]
            q_img, pos_img = rng.sample(imgs, 2)

            # Sample N-1 negative identities (different from true_id)
            neg_ids = rng.sample([i for i in identities if i != true_id], N - 1)
            neg_imgs = [rng.choice(valid[nid]) for nid in neg_ids]

            # Build support list, place positive at position 0, then shuffle
            support = [pos_img] + neg_imgs
            answer_idx = 0

            # Shuffle support
            perm = list(range(N))
            rng.shuffle(perm)
            support = [support[i] for i in perm]
            answer_idx = perm.index(0)

            eps.append({"query": q_img, "support": support, "answer": answer_idx})
        episodes[N] = eps

    return episodes


def save_episodes(episodes: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(episodes, path)


def load_episodes(path: str) -> Dict:
    return torch.load(path, weights_only=False)


@torch.no_grad()
def compute_nway_oneshot(
    model: torch.nn.Module,
    episodes: Dict[int, List[Dict]],
    n_ways: List[int],
    img_size: int,
    device: torch.device,
) -> Dict[int, float]:
    """Evaluate N-way one-shot accuracy for all N values.

    For each episode:
        - Embed the query and all support images
        - Predict support image most similar to query
        - Compare to ground-truth answer
    """
    model.eval()
    transform = get_val_transform(img_size)

    from PIL import Image

    def load_img(path: str) -> torch.Tensor:
        return transform(Image.open(path).convert("L")).unsqueeze(0).to(device)

    results = {}
    for N in n_ways:
        correct = 0
        for ep in episodes[N]:
            q = load_img(ep["query"])

            if isinstance(model, SiameseBCE):
                # compare query vs each support via BCE model
                sims = []
                for s_path in ep["support"]:
                    s = load_img(s_path)
                    sim = model(q, s).item()
                    sims.append(sim)
            else:
                q_emb = model(q)
                sims = []
                for s_path in ep["support"]:
                    s = load_img(s_path)
                    s_emb = model(s)
                    sim = F.cosine_similarity(q_emb, s_emb).item()
                    sims.append(sim)

            pred = int(np.argmax(sims))
            if pred == ep["answer"]:
                correct += 1

        results[N] = correct / len(episodes[N])

    return results
