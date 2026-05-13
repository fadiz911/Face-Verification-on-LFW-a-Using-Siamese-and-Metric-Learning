"""Experiment 2: ResNet-18 run with fixed loss from Experiment 1.

Koch is omitted here because it is already covered in Experiment 1.
This script runs only ResNet-18 with the chosen loss under the same
data split and preprocessing pipeline.

FLOPs are counted with thop (pip install thop).  We report MACs and state
FLOPs = MACs × 2 (one multiply + one accumulate per MAC).

Usage:
    python experiment2.py
"""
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
from src.model import (
    KochBackbone,
    ResNet18Backbone,
    SiameseBCE,
    SiameseEmbedding,
    count_parameters,
)
from src.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ── Constants ─────────────────────────────────────────────────────────────────

BACKBONE_NAMES = ["resnet18", "exp1_best"]
COLORS = {"resnet18": "#ff7f0e", "exp1_best": "#9467bd"}
LABELS = {"resnet18": "ResNet-18 (scratch)", "exp1_best": "Exp1 Best (Koch)"}


# ── Reproducibility ───────────────────────────────────────────────────────────

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ── Loss selection ───────────────────────────────────────────────────────────

def get_experiment2_loss() -> str:
    """Return the fixed loss choice for Experiment 2."""
    loss_type = "triplet_random"
    logger.info(f"Experiment 2 loss fixed to: {loss_type}")
    return loss_type


# ── FLOPs & parameter profiling ───────────────────────────────────────────────

def profile_backbone(backbone: torch.nn.Module, img_size: int) -> dict:
    """Count trainable parameters and MACs for a backbone.

    Uses thop (pip install thop).
    Reports MACs; FLOPs = MACs * 2 (one multiply + one accumulate per MAC).
    Gracefully degrades if thop is not installed.
    """
    n_params = count_parameters(backbone)

    # Profile on CPU to avoid MPS float64 incompatibility.
    # thop registers total_ops / total_params as float64 buffers on each module.
    # MPS does not support float64, so profiling must happen before the model is
    # moved to MPS. We also explicitly scrub those buffers afterward so they
    # don't interfere when Trainer later calls model.to(device).
    cpu_backbone = backbone.cpu()
    dummy_cpu = torch.zeros(1, 1, img_size, img_size)

    # Warmup: builds lazily-initialised layers (e.g. KochBackbone.fc) on CPU
    with torch.no_grad():
        _ = cpu_backbone(dummy_cpu)

    try:
        from thop import profile as thop_profile
        macs, _ = thop_profile(cpu_backbone, inputs=(dummy_cpu,), verbose=False)

        # Remove float64 buffers left behind by thop (total_ops, total_params).
        # If not removed, model.to(mps) will crash with a dtype error.
        for m in cpu_backbone.modules():
            for key in list(m._buffers.keys()):
                if key in ("total_ops", "total_params"):
                    del m._buffers[key]

        flops = int(macs) * 2
        logger.info(
            f"  {backbone.__class__.__name__:20s}  "
            f"params={n_params/1e6:.2f}M  "
            f"MACs={macs/1e6:.1f}M  FLOPs={flops/1e6:.1f}M"
        )
        return {"n_params": n_params, "macs": int(macs), "flops": flops, "thop": True}
    except ImportError:
        logger.warning(
            "thop not installed — FLOPs not counted.  Run: pip install thop"
        )
        logger.info(f"  {backbone.__class__.__name__:20s}  params={n_params/1e6:.2f}M")
        return {"n_params": n_params, "macs": None, "flops": None, "thop": False}


# ── Data preparation ──────────────────────────────────────────────────────────

def prepare_data(cfg: Config):
    """Identical split logic to Experiment 1 for a fair cross-experiment comparison."""
    same_train, diff_train = parse_pairs_file(cfg.train_pairs_file, cfg.data_root)
    same_test, diff_test = parse_pairs_file(cfg.test_pairs_file, cfg.data_root)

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

    test_pairs = same_test + diff_test

    logger.info(
        f"Identity split — train identities: {len(train_identity_set)}  "
        f"val identities: {len(val_identity_set)}"
    )
    logger.info(
        f"Split — train: {len(train_pairs)}  val: {len(val_pairs)}  test: {len(test_pairs)}"
    )
    if dropped_pairs:
        logger.info(f"Dropped cross-split pairs to preserve identity disjointness: {dropped_pairs}")
    identity_map = build_identity_map(cfg.data_root, train_pairs, [])
    logger.info(f"Triplet identity pool (train only): {len(identity_map)} identities")

    test_identity_map = build_identity_map(cfg.data_root, same_test, diff_test)
    return train_pairs, val_pairs, test_pairs, identity_map, test_identity_map


# ── Model builders ────────────────────────────────────────────────────────────

def build_model(
    backbone_name: str, loss_type: str, cfg: Config
) -> torch.nn.Module:
    """Construct the right Siamese wrapper for a given backbone × loss combination."""
    if backbone_name == "koch":
        backbone = KochBackbone(embedding_dim=cfg.embedding_dim, fc_hidden=cfg.fc_hidden)
    elif backbone_name == "resnet18":
        backbone = ResNet18Backbone(embedding_dim=cfg.embedding_dim)
    else:
        raise ValueError(f"Unknown backbone: {backbone_name!r}")

    if loss_type == "bce":
        return SiameseBCE(backbone)
    return SiameseEmbedding(backbone)


# ── Single run ────────────────────────────────────────────────────────────────

def run_one(
    backbone_name: str,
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
    logger.info(
        f"\n{'='*60}\n  {backbone_name.upper()} + {loss_type.upper()}  "
        f"(seed={seed})\n{'='*60}"
    )

    model = build_model(backbone_name, loss_type, cfg)

    # Profile before training (warmup + FLOPs)
    profile_info = profile_backbone(model.backbone, cfg.img_size)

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
    )

    is_triplet = loss_type in ("triplet", "triplet_random")
    if is_triplet:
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

    history = trainer.fit(train_loader, val_loader)
    trainer.load_best()

    # ── Test-set evaluation ───────────────────────────────────────────────────
    _, val_pair_loader, test_loader = make_pair_loaders(
        train_pairs, val_pairs, test_pairs,
        cfg.img_size, cfg.batch_size, cfg.num_workers,
        pin_memory=pin_memory,
        use_quality_filter=cfg.use_quality_filter,
        use_per_image_norm=cfg.use_per_image_norm,
        use_enhanced_preprocessing=cfg.use_enhanced_preprocessing,
        use_illumination_norm=cfg.use_illumination_norm,
    )
    val_sims, val_labels = compute_similarities(model, val_pair_loader, device)
    threshold = select_best_threshold(val_sims, val_labels)

    sims, labels = compute_similarities(model, test_loader, device)
    metrics = compute_verification_metrics(sims, labels, threshold=threshold)

    # ── N-way one-shot ────────────────────────────────────────────────────────
    oneshot = compute_nway_oneshot(
        model, episodes, cfg.oneshot_n_ways, cfg.img_size, device
    )

    result = {
        "backbone": backbone_name,
        "loss_type": loss_type,
        "seed": seed,
        "n_params": profile_info["n_params"],
        "profile": profile_info,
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
        f"[{backbone_name}+{loss_type}]  "
        f"acc={metrics['accuracy']:.4f}  auc={metrics['auc']:.4f}  "
        f"1-shot(2)={oneshot[2]:.3f}  5-way={oneshot[5]:.3f}  20-way={oneshot[20]:.3f}"
    )

    ckpt_path = os.path.join(cfg.output_dir, f"{backbone_name}_seed{seed}.pt")
    torch.save(model.state_dict(), ckpt_path)
    return result


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_results(all_results: dict, cfg: Config, loss_type: str) -> None:
    out = cfg.output_dir
    os.makedirs(out, exist_ok=True)

    # ── Loss curves ───────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for bn, runs in all_results.items():
        train_curves = np.array([r["train_losses"] for r in runs])
        val_curves = np.array([r["val_losses"] for r in runs])
        epochs = np.arange(1, train_curves.shape[1] + 1)
        color = COLORS[bn]
        label = LABELS[bn]

        if len(runs) > 1:
            axes[0].plot(epochs, train_curves.mean(0), color=color, label=label)
            axes[0].fill_between(
                epochs,
                train_curves.mean(0) - train_curves.std(0),
                train_curves.mean(0) + train_curves.std(0),
                alpha=0.2, color=color,
            )
            axes[1].plot(epochs, val_curves.mean(0), color=color, label=label)
            axes[1].fill_between(
                epochs,
                val_curves.mean(0) - val_curves.std(0),
                val_curves.mean(0) + val_curves.std(0),
                alpha=0.2, color=color,
            )
        else:
            axes[0].plot(epochs, train_curves[0], color=color, label=label)
            axes[1].plot(epochs, val_curves[0], color=color, label=label)

    for ax, title in zip(axes, ["Training Loss", "Validation Loss"]):
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"{title}  (loss={loss_type})")
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "loss_curves.png"), dpi=150)
    plt.close()

    # ── ROC curves ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    for bn, runs in all_results.items():
        r = runs[0]
        ax.plot(
            r["fpr"], r["tpr"],
            color=COLORS[bn],
            label=f"{LABELS[bn]} (AUC={r['auc']:.3f})",
        )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — Experiment 2  (loss={loss_type})")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "roc_curves.png"), dpi=150)
    plt.close()

    # ── Summary bar chart ─────────────────────────────────────────────────────
    metrics_to_plot = ["accuracy", "auc"] + [f"oneshot_{n}" for n in cfg.oneshot_n_ways]
    metric_labels = ["Verif. Acc.", "AUC"] + [f"{n}-way 1-shot" for n in cfg.oneshot_n_ways]

    fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(4 * len(metrics_to_plot), 5))
    x = np.arange(len(BACKBONE_NAMES))

    for ax, met, met_label in zip(axes, metrics_to_plot, metric_labels):
        vals, errs = [], []
        for bn in BACKBONE_NAMES:
            runs = all_results.get(bn, [])
            if not runs:
                vals.append(0.0)
                errs.append(0.0)
                continue
            if met.startswith("oneshot_"):
                n = int(met.split("_")[1])
                v = [r["oneshot"][str(n)] for r in runs]
            else:
                v = [r[met] for r in runs]
            vals.append(np.mean(v))
            errs.append(np.std(v) if len(v) > 1 else 0.0)

        ax.bar(x, vals, yerr=errs, capsize=4,
               color=[COLORS[bn] for bn in BACKBONE_NAMES])
        ax.set_xticks(x)
        ax.set_xticklabels(
            [LABELS[bn].replace(" ", "\n") for bn in BACKBONE_NAMES], fontsize=8
        )
        ax.set_title(met_label, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle(f"Experiment 2 Summary  (loss={loss_type})", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "summary.png"), dpi=150)
    plt.close()

    # ── Parameters & FLOPs comparison ─────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    backbone_labels = [LABELS[bn] for bn in BACKBONE_NAMES]
    params_m, macs_m = [], []

    for bn in BACKBONE_NAMES:
        runs = all_results.get(bn, [])
        if runs:
            params_m.append(runs[0]["profile"]["n_params"] / 1e6)
            macs_val = runs[0]["profile"].get("macs")
            macs_m.append(macs_val / 1e6 if macs_val else 0.0)
        else:
            params_m.append(0.0)
            macs_m.append(0.0)

    axes[0].barh(backbone_labels, params_m,
                 color=[COLORS[bn] for bn in BACKBONE_NAMES])
    axes[0].set_xlabel("Parameters (M)")
    axes[0].set_title("Parameter Count")
    axes[0].grid(axis="x", alpha=0.3)
    for i, v in enumerate(params_m):
        axes[0].text(v + 0.05, i, f"{v:.2f}M", va="center", fontsize=9)

    if any(m > 0 for m in macs_m):
        axes[1].barh(backbone_labels, macs_m,
                     color=[COLORS[bn] for bn in BACKBONE_NAMES])
        axes[1].set_xlabel("MACs (M)  [FLOPs = MACs × 2]")
        axes[1].set_title(f"Compute — {cfg.img_size}×{cfg.img_size} input")
        axes[1].grid(axis="x", alpha=0.3)
        for i, v in enumerate(macs_m):
            axes[1].text(v + 0.5, i, f"{v:.1f}M", va="center", fontsize=9)
    else:
        axes[1].text(0.5, 0.5, "thop not installed\n(pip install thop)",
                     ha="center", va="center", transform=axes[1].transAxes,
                     fontsize=10, color="gray")
        axes[1].set_title("Compute (unavailable)")

    plt.tight_layout()
    plt.savefig(os.path.join(out, "compute_comparison.png"), dpi=150)
    plt.close()

    logger.info(f"Plots saved to {out}/")


# ── Console summary table ─────────────────────────────────────────────────────

def print_summary_table(all_results: dict, cfg: Config, loss_type: str) -> None:
    header = (
        f"{'Backbone':<22} {'Params':>8} {'MACs':>8} "
        f"{'Acc':>14} {'AUC':>14} "
        f"{'1-shot-2':>14} {'1-shot-5':>14} {'1-shot-20':>14} {'Time(s)':>10}"
    )
    sep = "=" * len(header)
    print(f"\n=== Experiment 2: Backbone Comparison  (loss={loss_type}) ===")
    print(sep)
    print(header)
    print("-" * len(header))

    def fmt(v):
        m, s = np.mean(v), np.std(v)
        return f"{m:.3f}±{s:.3f}" if len(v) > 1 else f"{m:.3f}"

    for bn in BACKBONE_NAMES:
        runs = all_results.get(bn, [])
        if not runs:
            continue
        p = runs[0]["profile"]
        params_str = f"{p['n_params']/1e6:.2f}M"
        macs_str = f"{p['macs']/1e6:.1f}M" if p.get("macs") else "N/A"

        print(
            f"{LABELS[bn]:<22} {params_str:>8} {macs_str:>8} "
            f"{fmt([r['accuracy'] for r in runs]):>14} "
            f"{fmt([r['auc'] for r in runs]):>14} "
            f"{fmt([r['oneshot']['2'] for r in runs]):>14} "
            f"{fmt([r['oneshot']['5'] for r in runs]):>14} "
            f"{fmt([r['oneshot']['20'] for r in runs]):>14} "
            f"{fmt([r['wall_time'] for r in runs]):>10}"
        )
    print(sep)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    cfg = Config()
    cfg.output_dir = os.path.join(BASE_DIR, "results", "experiment2")
    cfg.num_seeds = 1  # Run exactly one seed per backbone in Experiment 2.

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    pin_memory = device.type == "cuda"

    loss_type = get_experiment2_loss()
    logger.info(
        f"Device: {device}  |  Loss: {loss_type}  |  "
        f"Epochs: {cfg.epochs}  |  Seeds: {cfg.num_seeds}"
    )
    logger.info(
        "Preprocessing: "
        f"per_image_norm={cfg.use_per_image_norm} "
        f"enhanced={cfg.use_enhanced_preprocessing} "
        f"illum_norm={cfg.use_illumination_norm} "
        f"quality_filter={cfg.use_quality_filter}"
    )
    os.makedirs(cfg.output_dir, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_pairs, val_pairs, test_pairs, identity_map, test_identity_map = prepare_data(cfg)

    # ── Episodes — reuse Exp 1 episodes for cross-experiment fairness ──────────
    if os.path.exists(cfg.episodes_file):
        logger.info(f"Loading cached episodes from {cfg.episodes_file}")
        episodes = load_episodes(cfg.episodes_file)
    else:
        logger.info("Generating evaluation episodes (Exp 1 cache not found)...")
        episodes = generate_episodes(
            test_identity_map, cfg.oneshot_n_ways, cfg.oneshot_n_episodes, seed=cfg.seed
        )
        save_episodes(episodes, cfg.episodes_file)
        logger.info(f"Episodes saved to {cfg.episodes_file}")

    # ── Run all backbones — seed 0 first ──────────────────────────────────────
    all_results: dict = {}
    for bn in BACKBONE_NAMES:
        if bn == "exp1_best":
            # Skip; will be loaded separately below
            continue
        all_results[bn] = []
        result = run_one(
            bn, loss_type, cfg, train_pairs, val_pairs, test_pairs,
            identity_map, episodes, device, seed=cfg.seed, pin_memory=pin_memory,
        )
        all_results[bn].append(result)

    # ── Attach best Experiment 1 model for direct comparison ────────────────
    exp1_results_path = os.path.join(BASE_DIR, "results", "experiment1", "results.json")
    exp1_ckpt_dir = os.path.join(BASE_DIR, "results", "experiment1")
    if os.path.exists(exp1_results_path):
        try:
            with open(exp1_results_path) as f:
                exp1_data = json.load(f)

            best_run = None
            for loss, runs in exp1_data.items():
                for run in runs:
                    if best_run is None or float(run.get("auc", 0.0)) > float(best_run.get("auc", 0.0)):
                        best_run = {"loss": loss, **run}

            if best_run is not None:
                ckpt_name = f"{best_run['loss']}_seed{best_run['seed']}.pt"
                ckpt_path = os.path.join(exp1_ckpt_dir, ckpt_name)
                if os.path.exists(ckpt_path):
                    logger.info(f"Loading best Exp1 checkpoint: {ckpt_path}")

                    # Build same model type used in Exp1 (Koch backbone)
                    koch_backbone = KochBackbone(embedding_dim=cfg.embedding_dim, fc_hidden=cfg.fc_hidden)
                    if best_run["loss"] == "bce":
                        exp1_model = SiameseBCE(koch_backbone)
                    else:
                        exp1_model = SiameseEmbedding(koch_backbone)

                    exp1_model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
                    exp1_model = exp1_model.to(device)

                    # Evaluate with identical pair loaders / preprocessing
                    _, val_pair_loader, test_loader = make_pair_loaders(
                        train_pairs, val_pairs, test_pairs,
                        cfg.img_size, cfg.batch_size, cfg.num_workers,
                        pin_memory=pin_memory,
                        use_quality_filter=cfg.use_quality_filter,
                        use_per_image_norm=cfg.use_per_image_norm,
                        use_enhanced_preprocessing=cfg.use_enhanced_preprocessing,
                        use_illumination_norm=cfg.use_illumination_norm,
                    )

                    val_sims, val_labels = compute_similarities(exp1_model, val_pair_loader, device)
                    threshold = select_best_threshold(val_sims, val_labels)
                    sims, labels = compute_similarities(exp1_model, test_loader, device)
                    metrics = compute_verification_metrics(sims, labels, threshold=threshold)
                    oneshot = compute_nway_oneshot(exp1_model, episodes, cfg.oneshot_n_ways, cfg.img_size, device)
                    profile_info = profile_backbone(exp1_model.backbone, cfg.img_size)

                    exp1_result = {
                        "backbone": "exp1_best",
                        "loss_type": best_run["loss"],
                        "seed": best_run.get("seed", 0),
                        "n_params": profile_info["n_params"],
                        "profile": profile_info,
                        "train_losses": best_run.get("train_losses", []),
                        "val_losses": best_run.get("val_losses", []),
                        "wall_time": best_run.get("wall_time", 0.0),
                        "accuracy": metrics["accuracy"],
                        "threshold": metrics["threshold"],
                        "auc": metrics["auc"],
                        "fpr": metrics["fpr"].tolist(),
                        "tpr": metrics["tpr"].tolist(),
                        "oneshot": {str(n): acc for n, acc in oneshot.items()},
                        "similarities": sims.tolist(),
                        "labels": labels.tolist(),
                    }

                    all_results["exp1_best"] = [exp1_result]
                else:
                    logger.warning(f"Exp1 checkpoint not found: {ckpt_path}")
        except Exception:
            logger.exception("Failed to load or evaluate Exp1 best model")

    # ── Identify winner (single-seed comparison) ─────────────────────────────
    best_bn = max(all_results, key=lambda bn: all_results[bn][0]["auc"])
    logger.info(f"\nBest backbone (by AUC at seed 0): {best_bn}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print_summary_table(all_results, cfg, loss_type)
    plot_results(all_results, cfg, loss_type)

    # ── Save raw results ──────────────────────────────────────────────────────
    results_path = os.path.join(cfg.output_dir, "results.json")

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
