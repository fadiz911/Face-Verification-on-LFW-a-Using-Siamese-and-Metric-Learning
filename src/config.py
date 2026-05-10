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
    img_size: int = 105           # resize to match original Koch paper
    embedding_dim: int = 128      # final embedding size (fixed across all backbones)
    fc_hidden: int = 1024         # reduced Koch FC (original 4096 → 1024 for Exp 2)

    # ── Training ─────────────────────────────────────────────────────────────
    epochs: int = 40              # same for all loss configs (fairness constraint)
    batch_size: int = 64          # for BCE / contrastive
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 42
    num_seeds: int = 3            # for mean±std on best model

    # ── Loss-specific ─────────────────────────────────────────────────────────
    contrastive_margin: float = 1.0
    triplet_margin: float = 0.3

    # ── Triplet batch sampling (PK sampler) ──────────────────────────────────
    triplet_P: int = 16           # identities per batch
    triplet_K: int = 4            # images per identity (batch = P*K = 64)

    # ── Evaluation ────────────────────────────────────────────────────────────
    oneshot_n_ways: List[int] = field(default_factory=lambda: [2, 5, 20])
    oneshot_n_episodes: int = 1000

    # ── Compute ───────────────────────────────────────────────────────────────
    num_workers: int = 4
    use_amp: bool = True          # mixed precision when CUDA is available
    val_split: float = 0.1        # fraction of train pairs used for validation
