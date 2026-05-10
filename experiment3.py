"""Experiment 3: Frozen ImageNet-pretrained ResNet-18 baseline.

No training.  No fine-tuning.  All parameters frozen.

The frozen model serves as a sanity floor: if a trained model from
Experiments 1 or 2 cannot beat this baseline, that is a real finding
and must be discussed honestly.

Preprocessing:
  - Grayscale LFW-a crops are replicated to 3 channels (standard practice
    for applying RGB-trained models to grayscale images).
  - Resized to 224×224 — the size ResNet-18 was designed for.
  - Normalised with ImageNet mean/std (required for pretrained features to
    be meaningful).

Embeddings:
  - 512-dim features from the avgpool layer (before the classification head).
  - L2-normalised; cosine similarity used for all comparisons.
  - No learned projection head — adding one would require training, which
    violates the "frozen" constraint.

Evaluation uses the exact same test pairs and one-shot episodes as
Experiments 1 and 2 (loaded from results/experiment1/episodes.pt).

Usage:
    python experiment3.py
"""
import json
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config
from src.dataset import LFWPairDataset, parse_pairs_file
from src.dataset import build_identity_map
from src.evaluator import (
    compute_verification_metrics,
    generate_episodes,
    load_episodes,
    save_episodes,
    select_best_threshold,
)
from src.model import count_parameters

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Input size for the pretrained model (ImageNet standard)
PRETRAINED_IMG_SIZE = 224


# ── Model ─────────────────────────────────────────────────────────────────────

class FrozenResNet18(nn.Module):
    """Frozen ImageNet-pretrained ResNet-18 feature extractor.

    - weights=IMAGENET1K_V1 (official torchvision pretrained weights)
    - Classification head removed; avgpool output used as embedding
    - All parameters frozen (requires_grad=False)
    - Outputs L2-normalised 512-dim embeddings

    Input expected: (B, 3, 224, 224), normalised with ImageNet mean/std.
    Grayscale images must be replicated to 3 channels before this model.
    """

    def __init__(self):
        super().__init__()
        resnet = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        # Remove the 1000-class classification head; keep everything up to avgpool
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        # AdaptiveAvgPool2d(1,1) is the last child → output is always (B, 512, 1, 1)

        # Freeze all parameters — this is the "no training" constraint
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)       # (B, 512, 1, 1)
        flat = feat.flatten(1)        # (B, 512)
        return F.normalize(flat, p=2, dim=1)  # L2-normalised embedding


# ── Preprocessing ─────────────────────────────────────────────────────────────

def get_pretrained_transform() -> transforms.Compose:
    """Transform for the frozen pretrained model.

    Grayscale PIL image → 3-channel tensor, 224×224, ImageNet-normalised.

    Grayscale(num_output_channels=3) replicates the single channel to all
    three channels, which is the standard approach when applying an RGB-
    trained model to grayscale images.
    """
    return transforms.Compose([
        transforms.Resize((PRETRAINED_IMG_SIZE, PRETRAINED_IMG_SIZE)),
        transforms.Grayscale(num_output_channels=3),   # L → pseudo-RGB
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def compute_similarities(
    model: FrozenResNet18,
    loader: DataLoader,
    device: torch.device,
):
    """Run the frozen model over a pair loader; return (similarities, labels)."""
    model.eval()
    all_sims, all_labels = [], []

    for img1, img2, labels in loader:
        img1, img2 = img1.to(device), img2.to(device)
        e1 = model(img1)
        e2 = model(img2)
        sims = F.cosine_similarity(e1, e2).cpu()
        all_sims.append(sims.numpy())
        all_labels.append(labels.numpy())

    return np.concatenate(all_sims), np.concatenate(all_labels)


@torch.no_grad()
def compute_nway_oneshot(
    model: FrozenResNet18,
    episodes: dict,
    n_ways: list,
    device: torch.device,
) -> dict:
    """N-way one-shot accuracy using the frozen pretrained model.

    Uses the pretrained transform (224×224, 3-channel, ImageNet normalisation)
    instead of the standard grayscale 105×105 transform used in Experiments 1/2.
    """
    model.eval()
    transform = get_pretrained_transform()

    def load_img(path: str) -> torch.Tensor:
        # Open as grayscale; transform handles replication to 3 channels
        img = Image.open(path).convert("L")
        return transform(img).unsqueeze(0).to(device)

    results = {}
    for N in n_ways:
        correct = 0
        for ep in episodes[N]:
            q_emb = model(load_img(ep["query"]))
            sims = []
            for s_path in ep["support"]:
                s_emb = model(load_img(s_path))
                sims.append(F.cosine_similarity(q_emb, s_emb).item())
            if int(np.argmax(sims)) == ep["answer"]:
                correct += 1
        results[N] = correct / len(episodes[N])

    return results


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_results(result: dict, cfg: Config) -> None:
    out = cfg.output_dir
    os.makedirs(out, exist_ok=True)

    # ROC curve
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.500)")
    ax.plot(
        result["fpr"], result["tpr"],
        color="#2ca02c",
        label=f"Frozen ResNet-18 (AUC={result['auc']:.3f})",
    )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — Experiment 3 (Frozen Pretrained Baseline)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "roc_curve.png"), dpi=150)
    plt.close()

    # Summary bar chart
    oneshot_ns = [int(k) for k in sorted(result["oneshot"], key=int)]
    metric_names = ["Verif. Acc.", "AUC"] + [f"{n}-way 1-shot" for n in oneshot_ns]
    metric_vals = [result["accuracy"], result["auc"]] + [
        result["oneshot"][str(n)] for n in oneshot_ns
    ]
    chance_vals = [None, None] + [1 / n for n in oneshot_ns]

    fig, axes = plt.subplots(1, len(metric_names), figsize=(4 * len(metric_names), 5))
    for ax, name, val, chance in zip(axes, metric_names, metric_vals, chance_vals):
        ax.bar([0], [val], color="#2ca02c", label="Frozen ResNet-18")
        if chance is not None:
            ax.axhline(chance, color="gray", linestyle="--", linewidth=1,
                       label=f"Chance ({chance:.2f})")
        ax.set_xticks([])
        ax.set_title(name, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.text(0, val + 0.02, f"{val:.3f}", ha="center", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Experiment 3 Summary — Frozen ImageNet Pretrained Baseline", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "summary.png"), dpi=150)
    plt.close()

    logger.info(f"Plots saved to {out}/")


def load_best_exp2_reference() -> dict | None:
    """Load Experiment 2 results and return the best backbone summary.

    The best backbone is chosen by mean AUC across the saved runs.
    Returns None if the Experiment 2 results file is unavailable.
    """
    results_path = os.path.join(BASE_DIR, "results", "experiment2", "results.json")
    if not os.path.exists(results_path):
        logger.warning(
            f"Experiment 2 results not found at {results_path}. "
            "Skipping comparison against the best Experiment 2 backbone."
        )
        return None

    with open(results_path) as f:
        results = json.load(f)

    summaries = {}
    for backbone, runs in results.items():
        if not runs:
            continue

        summaries[backbone] = {
            "accuracy": float(np.mean([run["accuracy"] for run in runs])),
            "auc": float(np.mean([run["auc"] for run in runs])),
            "oneshot": {
                key: float(np.mean([run["oneshot"][key] for run in runs]))
                for key in runs[0]["oneshot"]
            },
        }

    if not summaries:
        return None

    best_backbone = max(summaries, key=lambda name: summaries[name]["auc"])
    ref = summaries[best_backbone]
    ref["name"] = best_backbone

    best_run = max(results[best_backbone], key=lambda run: run["auc"])
    ref["fpr"] = best_run["fpr"]
    ref["tpr"] = best_run["tpr"]
    ref["run_seed"] = best_run.get("seed")
    ref["run_auc"] = float(best_run["auc"])
    return ref


def print_exp2_comparison(result: dict, reference: dict) -> None:
    """Print a concise comparison against the best Experiment 2 backbone."""
    print()
    print(f"  Compare vs Exp. 2 best ({reference['name']}):")
    print(
        f"    Accuracy     : {result['accuracy']:.4f} vs {reference['accuracy']:.4f} "
        f"(delta {result['accuracy'] - reference['accuracy']:+.4f})"
    )
    print(
        f"    AUC          : {result['auc']:.4f} vs {reference['auc']:.4f} "
        f"(delta {result['auc'] - reference['auc']:+.4f})"
    )
    for n, acc in sorted(result["oneshot"].items(), key=lambda x: int(x[0])):
        ref_acc = reference["oneshot"].get(str(n))
        if ref_acc is None:
            continue
        print(
            f"    {n}-way 1-shot : {float(acc):.4f} vs {ref_acc:.4f} "
            f"(delta {float(acc) - ref_acc:+.4f})"
        )
    print()


def plot_exp2_comparison(result: dict, reference: dict, cfg: Config) -> None:
    """Plot a side-by-side comparison against the best Experiment 2 backbone."""
    out = cfg.output_dir
    os.makedirs(out, exist_ok=True)

    metric_names = ["Verif. Acc.", "AUC", "2-way 1-shot", "5-way 1-shot", "20-way 1-shot"]
    exp3_vals = [
        result["accuracy"],
        result["auc"],
        result["oneshot"]["2"],
        result["oneshot"]["5"],
        result["oneshot"]["20"],
    ]
    exp2_vals = [
        reference["accuracy"],
        reference["auc"],
        reference["oneshot"]["2"],
        reference["oneshot"]["5"],
        reference["oneshot"]["20"],
    ]

    x = np.arange(len(metric_names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, exp2_vals, width, label=f"Exp. 2 best ({reference['name']})", color="#1f77b4")
    ax.bar(x + width / 2, exp3_vals, width, label="Exp. 3 frozen ResNet-18", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Experiment 3 vs Best Experiment 2 Backbone")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    for idx, (lhs, rhs) in enumerate(zip(exp2_vals, exp3_vals)):
        ax.text(idx - width / 2, lhs + 0.02, f"{lhs:.3f}", ha="center", fontsize=8)
        ax.text(idx + width / 2, rhs + 0.02, f"{rhs:.3f}", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out, "comparison_summary.png"), dpi=150)
    plt.close()

    logger.info(f"Comparison plot saved to {out}/comparison_summary.png")


def plot_roc_comparison(result: dict, reference: dict, cfg: Config) -> None:
    """Plot ROC curves for Experiment 3 and the strongest Experiment 2 run."""
    out = cfg.output_dir
    os.makedirs(out, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.500)")
    ax.plot(
        reference["fpr"],
        reference["tpr"],
        color="#1f77b4",
        label=f"Exp. 2 best {reference['name']} (AUC={reference['run_auc']:.3f})",
    )
    ax.plot(
        result["fpr"],
        result["tpr"],
        color="#2ca02c",
        label=f"Exp. 3 frozen ResNet-18 (AUC={result['auc']:.3f})",
    )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Comparison — Experiment 3 vs Best Experiment 2 Run")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "roc_comparison.png"), dpi=150)
    plt.close()

    logger.info(f"ROC comparison plot saved to {out}/roc_comparison.png")


# ── Console summary ───────────────────────────────────────────────────────────

def print_summary(result: dict) -> None:
    oneshot = result["oneshot"]
    print("\n=== Experiment 3: Frozen ImageNet Pretrained Baseline ===")
    print(f"  Parameters  : {result['n_params_total'] / 1e6:.2f}M  (frozen, not trained)")
    print(f"  Input size  : {PRETRAINED_IMG_SIZE}×{PRETRAINED_IMG_SIZE}  (ImageNet standard)")
    print(f"  Embedding   : 512-dim (raw avgpool features, L2-normalised)")
    print(f"  Normalisation: ImageNet  (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])")
    print()
    print(f"  Verif. Accuracy : {result['accuracy']:.4f}  (threshold={result['threshold']:.4f})")
    print(f"  AUC             : {result['auc']:.4f}")
    for n, acc in sorted(oneshot.items(), key=lambda x: int(x[0])):
        chance = 1 / int(n)
        print(f"  {n}-way 1-shot    : {float(acc):.4f}  (chance={chance:.3f})")
    print("=" * 56)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    cfg = Config()
    cfg.output_dir = os.path.join(BASE_DIR, "results", "experiment3")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    pin_memory = device.type == "cuda"

    logger.info(f"Device: {device}  |  No training (frozen baseline)")
    os.makedirs(cfg.output_dir, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    same_test, diff_test = parse_pairs_file(cfg.test_pairs_file, cfg.data_root)
    test_pairs = same_test + diff_test
    logger.info(f"Test pairs: {len(test_pairs)}")

    # ── Episodes — reuse the same episodes as Experiments 1 & 2 ───────────────
    if os.path.exists(cfg.episodes_file):
        logger.info(f"Loading cached episodes from {cfg.episodes_file}")
        episodes = load_episodes(cfg.episodes_file)
    else:
        # Episodes not yet generated — build from test identities.
        logger.info("Cached episodes not found — generating from test identities...")
        identity_map = build_identity_map(cfg.data_root, same_test, diff_test)
        episodes = generate_episodes(
            identity_map, cfg.oneshot_n_ways, cfg.oneshot_n_episodes, seed=cfg.seed
        )
        save_episodes(episodes, cfg.episodes_file)
        logger.info(f"Episodes saved to {cfg.episodes_file}")

    # ── Model ─────────────────────────────────────────────────────────────────
    logger.info("Loading frozen ImageNet-pretrained ResNet-18...")
    model = FrozenResNet18().to(device)
    model.eval()
    n_params = count_parameters(model)   # should be 0 since all frozen
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(
        f"  Total params : {n_total / 1e6:.2f}M  |  Trainable: {n_params}  (all frozen)"
    )

    # ── Test-pair evaluation ───────────────────────────────────────────────────
    logger.info("Evaluating on test pairs...")
    transform = get_pretrained_transform()
    test_ds = LFWPairDataset(test_pairs, transform=transform)
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )

    # Calibrate threshold on train pairs, then evaluate test pairs with fixed threshold.
    same_train, diff_train = parse_pairs_file(cfg.train_pairs_file, cfg.data_root)
    calib_pairs = same_train + diff_train
    calib_ds = LFWPairDataset(calib_pairs, transform=transform)
    calib_loader = DataLoader(
        calib_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )

    calib_sims, calib_labels = compute_similarities(model, calib_loader, device)
    threshold = select_best_threshold(calib_sims, calib_labels)

    sims, labels = compute_similarities(model, test_loader, device)
    metrics = compute_verification_metrics(sims, labels, threshold=threshold)

    # ── N-way one-shot ────────────────────────────────────────────────────────
    logger.info("Evaluating N-way one-shot...")
    oneshot = compute_nway_oneshot(model, episodes, cfg.oneshot_n_ways, device)

    logger.info(
        f"[frozen-resnet18]  acc={metrics['accuracy']:.4f}  auc={metrics['auc']:.4f}  "
        f"1-shot(2)={oneshot[2]:.3f}  5-way={oneshot[5]:.3f}  20-way={oneshot[20]:.3f}"
    )

    # ── Assemble result dict ──────────────────────────────────────────────────
    result = {
        "model": "frozen_resnet18_imagenet",
        "n_params_trainable": n_params,
        "n_params_total": n_total,
        "img_size": PRETRAINED_IMG_SIZE,
        "embedding_dim": 512,
        "normalisation": "imagenet",
        "accuracy": metrics["accuracy"],
        "threshold": metrics["threshold"],
        "auc": float(metrics["auc"]),
        "fpr": metrics["fpr"].tolist(),
        "tpr": metrics["tpr"].tolist(),
        "oneshot": {str(n): acc for n, acc in oneshot.items()},
        "similarities": sims.tolist(),
        "labels": labels.tolist(),
    }

    exp2_best = load_best_exp2_reference()
    if exp2_best is not None:
        result["comparison_vs_experiment2_best"] = {
            "name": exp2_best["name"],
            "accuracy_delta": result["accuracy"] - exp2_best["accuracy"],
            "auc_delta": result["auc"] - exp2_best["auc"],
            "oneshot_delta": {
                key: result["oneshot"][key] - exp2_best["oneshot"][key]
                for key in result["oneshot"]
                if key in exp2_best["oneshot"]
            },
        }

    # ── Print, plot, save ─────────────────────────────────────────────────────
    print_summary(result)
    if exp2_best is not None:
        print_exp2_comparison(result, exp2_best)
        plot_exp2_comparison(result, exp2_best, cfg)
        plot_roc_comparison(result, exp2_best, cfg)
    plot_results(result, cfg)

    results_path = os.path.join(cfg.output_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
