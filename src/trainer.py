"""Training loops for BCE, Contrastive, and Triplet (semi-hard / random)."""
import logging
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .losses import ContrastiveLoss, TripletLoss
from .model import SiameseBCE, SiameseEmbedding
from .evaluator import compute_similarities, compute_verification_metrics

logger = logging.getLogger(__name__)


# ── Generic trainer ───────────────────────────────────────────────────────────

class Trainer:
    """Unified trainer for all three loss types.

    Args:
        model: SiameseBCE or SiameseEmbedding
        loss_type: 'bce' | 'contrastive' | 'triplet' | 'triplet_random'
        device: training device
        lr, weight_decay: optimizer settings
        epochs: training budget (same for all configs)
        use_amp: mixed-precision training (CUDA only)
        contrastive_margin, triplet_margin: loss margins
    """

    def __init__(
        self,
        model: nn.Module,
        loss_type: str,
        device: torch.device,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 20,
        use_amp: bool = True,
        contrastive_margin: float = 1.0,
        triplet_margin: float = 0.3,
        early_stopping_patience: int = 0,
        early_stopping_min_delta: float = 0.0,
    ):
        assert loss_type in ("bce", "contrastive", "triplet", "triplet_random")
        self.model = model.to(device)
        self.loss_type = loss_type
        self.device = device
        self.epochs = epochs
        self.use_amp = use_amp and device.type == "cuda"
        self.early_stopping_patience = max(0, early_stopping_patience)
        self.early_stopping_min_delta = max(0.0, early_stopping_min_delta)

        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=lr * 0.01)
        self.scaler = GradScaler('cuda', enabled=self.use_amp)
        self.grad_clip = 1.0  # max gradient norm — prevents NaN weights on bad seeds

        # Loss functions
        self.bce_fn = nn.BCEWithLogitsLoss()
        self.contrastive_fn = ContrastiveLoss(margin=contrastive_margin)
        mining = "semi_hard" if loss_type == "triplet" else "random"
        self.triplet_fn = TripletLoss(margin=triplet_margin, mining=mining)

        # History
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.epoch_times: List[float] = []
        self.best_val_loss = float("inf")
        self.best_val_auc: Optional[float] = None
        self.best_epoch = 0
        self.stopped_epoch = 0
        # Initialise with the model's starting weights so load_best() always
        # has something valid even if every epoch produces a NaN loss.
        self.best_state: Optional[dict] = {
            k: v.cpu().clone() for k, v in model.state_dict().items()
        }

    # ── Step functions ────────────────────────────────────────────────────────

    def _step_bce(
        self, img1: torch.Tensor, img2: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        out = self.model(img1, img2)          # (B,)
        return self.bce_fn(out, labels)

    def _step_contrastive(
        self, img1: torch.Tensor, img2: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        e1, e2 = self.model.forward_pair(img1, img2)
        return self.contrastive_fn(e1, e2, labels)

    def _step_triplet(
        self, imgs: torch.Tensor, identity_ids: torch.Tensor
    ) -> torch.Tensor:
        embeddings = self.model(imgs)
        loss, n_valid = self.triplet_fn(embeddings, identity_ids)
        return loss

    # ── Epoch runners ─────────────────────────────────────────────────────────

    def _run_pair_epoch(self, loader: DataLoader, training: bool) -> float:
        self.model.train() if training else self.model.eval()
        total_loss, n_batches = 0.0, 0

        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for img1, img2, labels in loader:
                img1 = img1.to(self.device, non_blocking=True)
                img2 = img2.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                with autocast(self.device.type, enabled=self.use_amp):
                    if self.loss_type == "bce":
                        loss = self._step_bce(img1, img2, labels)
                    else:
                        loss = self._step_contrastive(img1, img2, labels)

                if training:
                    if not torch.isfinite(loss):
                        logger.warning("Non-finite loss, skipping batch update")
                        continue
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)  # no-op when AMP disabled
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                total_loss += loss.item()
                n_batches += 1

        return total_loss / max(n_batches, 1)

    def _run_triplet_epoch(self, loader: DataLoader, training: bool) -> float:
        self.model.train() if training else self.model.eval()
        total_loss, n_batches = 0.0, 0

        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for imgs, identity_ids in loader:
                imgs = imgs.to(self.device, non_blocking=True)
                identity_ids = identity_ids.to(self.device, non_blocking=True)

                with autocast(self.device.type, enabled=self.use_amp):
                    loss = self._step_triplet(imgs, identity_ids)

                if training and loss.requires_grad:
                    if not torch.isfinite(loss):
                        logger.warning("Non-finite loss, skipping batch update")
                        continue
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)  # no-op when AMP disabled
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                total_loss += loss.item()
                n_batches += 1

        return total_loss / max(n_batches, 1)

    # ── Main fit method ────────────────────────────────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        val_pair_loader: Optional[DataLoader] = None,  # for triplet validation
    ) -> Dict:
        """Train for self.epochs epochs.

        For triplet: train_loader is a PK-sampled loader; val_loader is also PK.
        We additionally accept val_pair_loader to compute pair-based val loss for
        a consistent comparison.
        """
        is_triplet = self.loss_type in ("triplet", "triplet_random")
        wall_start = time.time()
        epochs_without_improvement = 0

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()

            if is_triplet:
                train_loss = self._run_triplet_epoch(train_loader, training=True)
                val_loss = self._run_triplet_epoch(val_loader, training=False)
            else:
                train_loss = self._run_pair_epoch(train_loader, training=True)
                val_loss = self._run_pair_epoch(val_loader, training=False)

            self.scheduler.step()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.epoch_times.append(time.time() - t0)

            if val_loss < self.best_val_loss - self.early_stopping_min_delta:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            logger.info(
                f"[{self.loss_type}] Epoch {epoch:03d}/{self.epochs} "
                f"train={train_loss:.4f} val={val_loss:.4f} "
                f"({self.epoch_times[-1]:.1f}s)"
            )

            if self.early_stopping_patience > 0 and epochs_without_improvement >= self.early_stopping_patience:
                self.stopped_epoch = epoch
                logger.info(
                    f"[{self.loss_type}] Early stopping at epoch {epoch:03d} "
                    f"(best epoch={self.best_epoch:03d}, patience={self.early_stopping_patience})"
                )
                break

        wall_time = time.time() - wall_start
        logger.info(f"[{self.loss_type}] Total wall time: {wall_time:.1f}s")

        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "wall_time": wall_time,
            "best_val_loss": self.best_val_loss,
            "best_val_auc": self.best_val_auc,
            "best_epoch": self.best_epoch,
            "stopped_epoch": self.stopped_epoch if self.stopped_epoch else len(self.train_losses),
        }

    def load_best(self) -> None:
        """Restore the best checkpoint into the model."""
        if self.best_state is not None:
            self.model.load_state_dict(
                {k: v.to(self.device) for k, v in self.best_state.items()}
            )
