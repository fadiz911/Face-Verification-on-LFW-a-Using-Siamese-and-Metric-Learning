import os
from dataclasses import dataclass, field
from typing import List

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    # ── Paths ────────────────────────────────────────────────────────────────
    data_root: str = os.path.join(BASE_DIR, "lfw2")
    train_pairs_file: str = os.path.join(BASE_DIR, "pairsDevTrain.txt")
    test_pairs_file: str = os.path.join(BASE_DIR, "pairsDevTest.txt")
    output_dir: str = os.path.join(BASE_DIR, "results", "experiment1")
    episodes_file: str = os.path.join(BASE_DIR, "results", "experiment1", "episodes_test.pt")

    # ── Model ────────────────────────────────────────────────────────────────
    img_size: int = 105           # keep the original model input size
    embedding_dim: int = 128      # final embedding size (fixed across all backbones)
    fc_hidden: int = 1024         # reduced Koch FC (original 4096 → 1024 for Exp 2)

    # ── Training ─────────────────────────────────────────────────────────────
    epochs: int = 70              # same for all loss configs (fairness constraint)
    batch_size: int = 64          # original batch size for 105×105 images
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    num_seeds: int = 3            # for mean±std on best model
    early_stopping_patience: int = 12
    early_stopping_min_delta: float = 0.0

    # ── Loss-specific ─────────────────────────────────────────────────────────
    contrastive_margin: float = 1.0
    triplet_margin: float = 0.10

    # ── Triplet batch sampling (PK sampler) ──────────────────────────────────
    triplet_P: int = 16           # original PK setting for 105×105
    triplet_K: int = 4            # images per identity (batch = P*K = 64)

    # ── Preprocessing ────────────────────────────────────────────────────────
    # These options are supported by src.dataset loaders and can improve
    # robustness on LFW-a (illumination/contrast variability).
    use_per_image_norm: bool = False
    use_enhanced_preprocessing: bool = False
    use_illumination_norm: bool = False
    # Enable quality filtering by default based on sweep results
    use_quality_filter: bool = True

    # ── Evaluation ────────────────────────────────────────────────────────────
    oneshot_n_ways: List[int] = field(default_factory=lambda: [2, 5, 20])
    oneshot_n_episodes: int = 1000

    # ── Compute ───────────────────────────────────────────────────────────────
    num_workers: int = 4
    use_amp: bool = True          # mixed precision when CUDA is available
    val_split: float = 0.2        # fraction of train identities held out for validation
