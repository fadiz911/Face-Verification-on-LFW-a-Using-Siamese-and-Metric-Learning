"""Experiment 1: Loss function comparison on fixed Koch CNN backbone.

Compares:
  1. Koch BCE       — L1 head + sigmoid + binary cross-entropy
  2. Contrastive    — Hadsell et al. (2006) with margin
    3. Triplet        — semi-hard negative mining
  4. Triplet-random — random triplet sampling (ablation)

Fairness constraints enforced:
  - Same epochs for all configurations
  - Same training images (derived from pairsDevTrain.txt)
  - Same test pairs and one-shot evaluation episodes
  - Same architecture (Koch backbone, embedding_dim, fc_hidden)

Usage:
    python experiment1.py [--epochs N] [--seeds K] [--device cuda]
"""
import argparse
import json
import logging
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Allow running from ex2/ directory
sys.path.insert(0, os.path.dirname(__file__))

from src.config import Config
from src.dataset import (
    build_identity_map,
    make_pair_loaders,
    make_triplet_loader,
    parse_pairs_file,
)
from src.evaluator import (
    compute_nway_oneshot,
    compute_similarities,
    compute_verification_metrics,
    generate_episodes,
    load_episodes,
    save_episodes,
    select_best_threshold,
)
from src.model import KochBackbone, SiameseBCE, SiameseEmbedding, count_parameters
from src.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Reproducibility ───────────────────────────────────────────────────────────

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Data preparation ──────────────────────────────────────────────────────────

def prepare_data(cfg: Config):
    """Parse pairs, split train/val, build identity map for triplet."""
    same_train, diff_train = parse_pairs_file(cfg.train_pairs_file, cfg.data_root)
    same_test, diff_test = parse_pairs_file(cfg.test_pairs_file, cfg.data_root)

    same_test_all = same_test + diff_test

    # Carve validation split by identity so no validation identity leaks into training.
    rng = random.Random(cfg.seed)
    def pair_identities(pair):
        return {
            os.path.basename(os.path.dirname(pair[0])),
            os.path.basename(os.path.dirname(pair[1])),
        }

    all_identities = sorted({
        identity
        for pair in same_train + diff_train
        for identity in pair_identities(pair)
    })
    rng.shuffle(all_identities)

    n_val_ids = max(1, int(len(all_identities) * cfg.val_split))
    val_identity_set = set(all_identities[:n_val_ids])
    train_identity_set = set(all_identities[n_val_ids:])

    train_pairs = []
    val_pairs = []
    dropped_pairs = 0

    for pair in same_train + diff_train:
        identities = pair_identities(pair)
        if identities.issubset(train_identity_set):
            train_pairs.append(pair)
        elif identities.issubset(val_identity_set):
            val_pairs.append(pair)
        else:
            dropped_pairs += 1

    test_pairs = same_test_all

    logger.info(
        f"Identity split — train identities: {len(train_identity_set)}  "
        f"val identities: {len(val_identity_set)}"
    )
    logger.info(
        f"Split — train: {len(train_pairs)} pairs  "
        f"val: {len(val_pairs)} pairs  "
        f"test: {len(test_pairs)} pairs"
    )
    if dropped_pairs:
        logger.info(f"Dropped cross-split pairs to preserve identity disjointness: {dropped_pairs}")

    # Triplet sampling identities are restricted to train_pairs only.
    identity_map = build_identity_map(cfg.data_root, train_pairs, [])
    logger.info(f"Triplet identity pool (train only): {len(identity_map)} identities")

    # One-shot episodes are sampled from held-out test identities.
    test_identity_map = build_identity_map(cfg.data_root, same_test, diff_test)

    return train_pairs, val_pairs, test_pairs, identity_map, test_identity_map


# ── Model builders ────────────────────────────────────────────────────────────

def build_model(loss_type: str, cfg: Config) -> torch.nn.Module:
    backbone = KochBackbone(embedding_dim=cfg.embedding_dim, fc_hidden=cfg.fc_hidden)
    if loss_type == "bce":
        return SiameseBCE(backbone)
    return SiameseEmbedding(backbone)


# ── Single run ────────────────────────────────────────────────────────────────

def run_one(
    loss_type: str,
    cfg: Config,
    train_pairs,
    val_pairs,
    test_pairs,
    identity_map,
    episodes,
    device: torch.device,
    seed: int,
    pin_memory: bool = False,
) -> dict:
    seed_everything(seed)
    logger.info(f"\n{'='*60}\n  {loss_type.upper()}  (seed={seed})\n{'='*60}")

    model = build_model(loss_type, cfg)
    logger.info(f"Parameters: {count_parameters(model):,}")

    trainer = Trainer(
        model=model,
        loss_type=loss_type,
        device=device,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        epochs=cfg.epochs,
        use_amp=cfg.use_amp,
        contrastive_margin=cfg.contrastive_margin,
        triplet_margin=cfg.triplet_margin,
        early_stopping_patience=cfg.early_stopping_patience,
        early_stopping_min_delta=cfg.early_stopping_min_delta,
    )

    is_triplet = loss_type in ("triplet", "triplet_random")

    if is_triplet:
        # Batches per epoch ≈ number of pair-loader steps for fair comparison
        n_pair_batches = (len(train_pairs) + cfg.batch_size - 1) // cfg.batch_size
        train_loader = make_triplet_loader(
            identity_map, cfg.img_size, cfg.triplet_P, cfg.triplet_K,
            n_batches=n_pair_batches, num_workers=cfg.num_workers, train=True,
            pin_memory=pin_memory,
            use_per_image_norm=cfg.use_per_image_norm,
            use_enhanced_preprocessing=cfg.use_enhanced_preprocessing,
            use_illumination_norm=cfg.use_illumination_norm,
        )
        val_loader = make_triplet_loader(
            identity_map, cfg.img_size, cfg.triplet_P, cfg.triplet_K,
            n_batches=max(1, n_pair_batches // 5), num_workers=cfg.num_workers, train=False,
            pin_memory=pin_memory,
            use_per_image_norm=cfg.use_per_image_norm,
            use_enhanced_preprocessing=cfg.use_enhanced_preprocessing,
            use_illumination_norm=cfg.use_illumination_norm,
        )
        _, val_pair_loader, _ = make_pair_loaders(
            train_pairs, val_pairs, test_pairs,
            cfg.img_size, cfg.batch_size, cfg.num_workers,
            pin_memory=pin_memory,
            use_quality_filter=cfg.use_quality_filter,
            use_per_image_norm=cfg.use_per_image_norm,
            use_enhanced_preprocessing=cfg.use_enhanced_preprocessing,
            use_illumination_norm=cfg.use_illumination_norm,
        )
    else:
        train_loader, val_loader, _ = make_pair_loaders(
            train_pairs, val_pairs, test_pairs,
            cfg.img_size, cfg.batch_size, cfg.num_workers,
            pin_memory=pin_memory,
            use_quality_filter=cfg.use_quality_filter,
            use_per_image_norm=cfg.use_per_image_norm,
            use_enhanced_preprocessing=cfg.use_enhanced_preprocessing,
            use_illumination_norm=cfg.use_illumination_norm,
        )
        val_pair_loader = val_loader

    history = trainer.fit(train_loader, val_loader, val_pair_loader=val_pair_loader)
    trainer.load_best()

    # ── Evaluate on test pairs ────────────────────────────────────────────────
    _, val_pair_loader, test_loader = make_pair_loaders(
        train_pairs, val_pairs, test_pairs,
        cfg.img_size, cfg.batch_size, cfg.num_workers,
        pin_memory=pin_memory,
        use_quality_filter=cfg.use_quality_filter,
        use_per_image_norm=cfg.use_per_image_norm,
        use_enhanced_preprocessing=cfg.use_enhanced_preprocessing,
        use_illumination_norm=cfg.use_illumination_norm,
    )

    # Calibrate decision threshold on validation pairs, then evaluate on test.
    val_sims, val_labels = compute_similarities(model, val_pair_loader, device)
    threshold = select_best_threshold(val_sims, val_labels)

    sims, labels = compute_similarities(model, test_loader, device)
    metrics = compute_verification_metrics(sims, labels, threshold=threshold)

    # ── N-way one-shot ────────────────────────────────────────────────────────
    oneshot = compute_nway_oneshot(model, episodes, cfg.oneshot_n_ways, cfg.img_size, device)

    result = {
        "loss_type": loss_type,
        "seed": seed,
        "n_params": count_parameters(model),
        "train_losses": history["train_losses"],
        "val_losses": history["val_losses"],
        "wall_time": history["wall_time"],
        "accuracy": metrics["accuracy"],
        "threshold": metrics["threshold"],
        "auc": metrics["auc"],
        "fpr": metrics["fpr"].tolist(),
        "tpr": metrics["tpr"].tolist(),
        "oneshot": {str(n): acc for n, acc in oneshot.items()},
        "similarities": sims.tolist(),
        "labels": labels.tolist(),
    }

    logger.info(
        f"[{loss_type}] acc={metrics['accuracy']:.4f}  "
        f"auc={metrics['auc']:.4f}  "
        f"1-shot(2)={oneshot[2]:.3f}  "
        f"5-way={oneshot[5]:.3f}  "
        f"20-way={oneshot[20]:.3f}"
    )

    # Save model checkpoint
    ckpt_path = os.path.join(cfg.output_dir, f"{loss_type}_seed{seed}.pt")
    try:
        torch.save(model.state_dict(), ckpt_path)
    except Exception as e:
        import traceback
        traceback.print_exc()
        logger.error(f"Failed to save checkpoint '%s': %s", ckpt_path, e)
        # Re-raise so calling script is aware, but we've logged details for debugging
        raise

    return result


# ── Plotting ──────────────────────────────────────────────────────────────────

COLORS = {
    "bce": "#1f77b4",
    "contrastive": "#ff7f0e",
    "triplet": "#2ca02c",
    "triplet_random": "#d62728",
}
LABELS = {
    "bce": "Koch BCE",
    "contrastive": "Contrastive",
    "triplet": "Triplet (semi-hard)",
    "triplet_random": "Triplet (random, ablation)",
}


def plot_results(all_results: dict, cfg: Config) -> None:
    """Generate loss curves, ROC curves, and summary bar chart."""
    out = cfg.output_dir
    os.makedirs(out, exist_ok=True)

    def _stack_variable_curves(curves):
        """Pad variable-length curves with NaN for robust averaging."""
        max_len = max(len(c) for c in curves)
        padded = np.full((len(curves), max_len), np.nan, dtype=float)
        for i, c in enumerate(curves):
            n = len(c)
            padded[i, :n] = np.asarray(c, dtype=float)
        return padded

    # ── Loss curves ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for loss_type, runs in all_results.items():
        # Runs can have different lengths due to early stopping.
        train_curves = _stack_variable_curves([r["train_losses"] for r in runs])
        val_curves = _stack_variable_curves([r["val_losses"] for r in runs])
        epochs = np.arange(1, train_curves.shape[1] + 1)

        color = COLORS[loss_type]
        label = LABELS[loss_type]

        if len(runs) > 1:
            train_mean = np.nanmean(train_curves, axis=0)
            train_std = np.nanstd(train_curves, axis=0)
            val_mean = np.nanmean(val_curves, axis=0)
            val_std = np.nanstd(val_curves, axis=0)

            axes[0].plot(epochs, train_mean, color=color, label=label)
            axes[0].fill_between(
                epochs,
                train_mean - train_std,
                train_mean + train_std,
                alpha=0.2, color=color,
            )
            axes[1].plot(epochs, val_mean, color=color, label=label)
            axes[1].fill_between(
                epochs,
                val_mean - val_std,
                val_mean + val_std,
                alpha=0.2, color=color,
            )
        else:
            axes[0].plot(epochs, train_curves[0], color=color, label=label)
            axes[1].plot(epochs, val_curves[0], color=color, label=label)

    for ax, title in zip(axes, ["Training Loss", "Validation Loss"]):
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out, "loss_curves.png"), dpi=150)
    plt.close()

    # ── ROC curves ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for loss_type, runs in all_results.items():
        # Use first seed for ROC (or the one closest to mean AUC)
        r = runs[0]
        ax.plot(
            r["fpr"], r["tpr"],
            color=COLORS[loss_type],
            label=f"{LABELS[loss_type]} (AUC={r['auc']:.3f})",
        )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Experiment 1")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "roc_curves.png"), dpi=150)
    plt.close()

    # ── Summary bar chart ─────────────────────────────────────────────────────
    loss_types = list(all_results.keys())
    metrics_to_plot = ["accuracy", "auc"] + [f"oneshot_{n}" for n in cfg.oneshot_n_ways]
    metric_labels = ["Verif. Acc.", "AUC"] + [f"{n}-way 1-shot" for n in cfg.oneshot_n_ways]

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(4 * len(metrics_to_plot), 5))
    x = np.arange(len(loss_types))

    for ax, met, met_label in zip(axes, metrics_to_plot, metric_labels):
        vals, errs = [], []
        for lt in loss_types:
            runs = all_results[lt]
            if met.startswith("oneshot_"):
                n = int(met.split("_")[1])
                v = [r["oneshot"][str(n)] for r in runs]
            else:
                v = [r[met] for r in runs]
            vals.append(np.mean(v))
            errs.append(np.std(v) if len(v) > 1 else 0.0)
        ax.bar(x, vals, yerr=errs, capsize=4,
               color=[COLORS[lt] for lt in loss_types])
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[lt].replace(" ", "\n") for lt in loss_types], fontsize=7)
        ax.set_title(met_label, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("Experiment 1 Summary", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "summary.png"), dpi=150)
    plt.close()
    logger.info(f"Plots saved to {out}/")


def print_summary_table(all_results: dict, cfg: Config) -> None:
    """Print a console summary table."""
    header = f"{'Model':<25} {'Acc':>6} {'AUC':>6} {'1-shot-2':>9} {'1-shot-5':>9} {'1-shot-20':>10} {'Time(s)':>9}"
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))

    for lt, runs in all_results.items():
        accs = [r["accuracy"] for r in runs]
        aucs = [r["auc"] for r in runs]
        os2 = [r["oneshot"]["2"] for r in runs]
        os5 = [r["oneshot"]["5"] for r in runs]
        os20 = [r["oneshot"]["20"] for r in runs]
        times = [r["wall_time"] for r in runs]

        def fmt(v):
            m = np.mean(v)
            s = np.std(v)
            return f"{m:.3f}±{s:.3f}" if len(v) > 1 else f"{m:.3f}"

        print(
            f"{LABELS[lt]:<25} {fmt(accs):>6} {fmt(aucs):>6} "
            f"{fmt(os2):>9} {fmt(os5):>9} {fmt(os20):>10} {fmt(times):>9}"
        )
    print("=" * len(header))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    cfg = Config()
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    pin_memory = device.type == "cuda"

    logger.info(f"Device: {device}  |  Epochs: {cfg.epochs}  |  Seeds: {cfg.num_seeds}")
    logger.info(
        "Preprocessing: per_image_norm=%s enhanced=%s illum_norm=%s quality_filter=%s",
        cfg.use_per_image_norm,
        cfg.use_enhanced_preprocessing,
        cfg.use_illumination_norm,
        cfg.use_quality_filter,
    )
    os.makedirs(cfg.output_dir, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_pairs, val_pairs, test_pairs, identity_map, test_identity_map = prepare_data(cfg)

    # ── Episodes (generated once, reused across all models) ───────────────────
    if os.path.exists(cfg.episodes_file):
        logger.info(f"Loading cached episodes from {cfg.episodes_file}")
        episodes = load_episodes(cfg.episodes_file)
    else:
        logger.info("Generating evaluation episodes...")
        episodes = generate_episodes(
            test_identity_map, cfg.oneshot_n_ways, cfg.oneshot_n_episodes, seed=cfg.seed
        )
        save_episodes(episodes, cfg.episodes_file)
        logger.info(f"Episodes saved to {cfg.episodes_file}")

    # ── Which loss types to run ────────────────────────────────────────────────
    loss_types = ["bce", "contrastive", "triplet", "triplet_random"]

    # ── Run experiments ───────────────────────────────────────────────────────
    # For the "best" model (determined after first pass), run num_seeds seeds.
    # For others, run only seed 0 (saves compute).
    # First pass: seed 0 for all configs.
    all_results = {}

    for lt in loss_types:
        all_results[lt] = []
        result = run_one(
            lt, cfg, train_pairs, val_pairs, test_pairs,
            identity_map, episodes, device, seed=cfg.seed, pin_memory=pin_memory,
        )
        all_results[lt].append(result)

    # Identify best model by AUC (seed-0 results)
    if len(loss_types) > 1:
        # Choose best loss type primarily by AUC, secondarily by accuracy
        def _score(lt):
            r = all_results[lt][0]
            return (r.get("auc", 0.0), r.get("accuracy", 0.0))

        best_lt = max(all_results, key=_score)
        best_r = all_results[best_lt][0]
        logger.info(f"\nBest loss type: {best_lt} (AUC={best_r['auc']:.4f}, ACC={best_r['accuracy']:.4f})")

        # Run additional seeds for the best model
        if cfg.num_seeds > 1:
            for s in range(1, cfg.num_seeds):
                result = run_one(
                    best_lt, cfg, train_pairs, val_pairs, test_pairs,
                    identity_map, episodes, device, seed=cfg.seed + s * 100,
                    pin_memory=pin_memory,
                )
                all_results[best_lt].append(result)

    # ── Print summary table ────────────────────────────────────────────────────
    print_summary_table(all_results, cfg)

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_results(all_results, cfg)

    # ── Save raw results ──────────────────────────────────────────────────────
    results_path = os.path.join(cfg.output_dir, "results.json")
    # Convert np arrays to lists for JSON
    def to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_serializable(v) for v in obj]
        return obj

    with open(results_path, "w") as f:
        json.dump(to_serializable(all_results), f, indent=2)
    logger.info(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
