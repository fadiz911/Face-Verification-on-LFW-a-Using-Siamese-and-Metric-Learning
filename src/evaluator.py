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
            # FIX: Apply sigmoid manually here because SiameseBCE now outputs raw logits
            # This ensures similarities are in the (0, 1) range for AUC and accuracy.
            logits = model(img1, img2)
            sims = torch.sigmoid(logits).cpu()
        else:
            e1 = model(img1)
            e2 = model(img2)
            # cosine similarity → (0, 1) via (1 + cos) / 2
            sims = (F.cosine_similarity(e1, e2).cpu() + 1) / 2

        all_sims.append(sims.numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_sims), np.concatenate(all_labels)


# ── Verification metrics ──────────────────────────────────────────────────────

def compute_verification_metrics(
    similarities: np.ndarray,
    labels: np.ndarray,
    threshold: float | None = None,
) -> Dict:
    """Compute accuracy, ROC curve, and AUC.

    If threshold is None, picks the threshold that maximizes accuracy on the
    provided similarities/labels. If threshold is provided, reports accuracy at
    that fixed threshold.
    """
    fpr, tpr, thresholds = roc_curve(labels, similarities)
    auc = roc_auc_score(labels, similarities)

    if threshold is None:
        threshold = select_best_threshold(similarities, labels)

    preds = (similarities >= threshold).astype(float)
    best_acc = float((preds == labels).mean())

    return {
        "accuracy": best_acc,
        "threshold": float(threshold),
        "auc": float(auc),
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
    }


def select_best_threshold(similarities: np.ndarray, labels: np.ndarray) -> float:
    """Select threshold that maximizes classification accuracy."""
    _, _, thresholds = roc_curve(labels, similarities)
    accuracies = []
    for t in thresholds:
        preds = (similarities >= t).astype(float)
        accuracies.append((preds == labels).mean())

    best_idx = int(np.argmax(accuracies))
    return float(thresholds[best_idx])


# ── N-way one-shot episodes ───────────────────────────────────────────────────

def generate_episodes(
    identity_map: Dict[str, List[str]],
    n_ways: List[int],
    n_episodes: int,
    seed: int = 42,
) -> Dict[int, List[Dict]]:
    """Generate fixed evaluation episodes for all N-way settings."""
    rng = random.Random(seed)

    # Filter: identities with ≥2 images (need query + one support)
    valid = {k: v for k, v in identity_map.items() if len(v) >= 2}
    identities = sorted(valid.keys())

    episodes: Dict[int, List[Dict]] = {}
    for N in n_ways:
        eps = []
        for _ in range(n_episodes):
            true_id = rng.choice(identities)
            imgs = valid[true_id]
            q_img, pos_img = rng.sample(imgs, 2)

            neg_ids = rng.sample([i for i in identities if i != true_id], N - 1)
            neg_imgs = [rng.choice(valid[nid]) for nid in neg_ids]

            support = [pos_img] + neg_imgs
            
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
    """Evaluate N-way one-shot accuracy for all N values."""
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
                sims = []
                for s_path in ep["support"]:
                    s = load_img(s_path)
                    # FIX: Apply sigmoid here as well for one-shot evaluation
                    logit = model(q, s).item()
                    sims.append(1 / (1 + np.exp(-logit))) # Manual sigmoid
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