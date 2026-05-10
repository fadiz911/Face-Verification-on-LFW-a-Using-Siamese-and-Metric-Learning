"""Loss functions: BCE (Koch), Contrastive (Hadsell et al.), Triplet (batch-all / random)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Contrastive Loss (Hadsell, Chopra & LeCun, CVPR 2006) ────────────────────

class ContrastiveLoss(nn.Module):
    """Contrastive loss on L2 distance.

    L = y * d^2 / 2  +  (1 - y) * max(margin - d, 0)^2 / 2

    Args:
        margin: minimum distance expected for dissimilar pairs.
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(
        self, e1: torch.Tensor, e2: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            e1, e2: embeddings (B, D) — should be L2-normalized.
            labels: (B,) — 1.0 for same person, 0.0 for different.
        """
        d = F.pairwise_distance(e1, e2, p=2)
        loss_pos = labels * d.pow(2)
        loss_neg = (1 - labels) * F.relu(self.margin - d).pow(2)
        return 0.5 * (loss_pos + loss_neg).mean()


# ── Triplet Loss with Online Semi-Hard Negative Mining ───────────────────────

def pairwise_squared_distances(embeddings: torch.Tensor) -> torch.Tensor:
    """Compute all-pairs squared L2 distances efficiently.

    Args:
        embeddings: (N, D)
    Returns:
        dists: (N, N) — dists[i, j] = ||e_i - e_j||^2
    """
    dot = embeddings @ embeddings.T          # (N, N)
    sq_norm = dot.diagonal()                 # (N,)
    # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b
    dists = sq_norm.unsqueeze(1) + sq_norm.unsqueeze(0) - 2 * dot
    return dists.clamp(min=0.0)


class TripletLoss(nn.Module):
    """Triplet loss with semi-hard, batch-all, or random mining.

    Batch-all mining uses every valid triplet in the batch and averages only the
    margin-violating ones. This is more stable than sampling a single triplet per
    anchor and avoids the NaNs we saw with the older square-root formulation.

    Args:
        margin: triplet loss margin.
        mining: 'semi_hard' (default), 'batch_all', or 'random' (ablation).
    """

    def __init__(self, margin: float = 0.3, mining: str = "semi_hard"):
        super().__init__()
        self.margin = margin
        assert mining in ("semi_hard", "batch_all", "random"), f"Unknown mining: {mining}"
        self.mining = mining

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        """
        Args:
            embeddings: (N, D) — L2-normalized.
            labels:     (N,)   — integer identity ids.
        Returns:
            loss, n_valid_triplets
        """
        sq_dists = pairwise_squared_distances(embeddings)   # (N, N)
        N = embeddings.size(0)

        same = labels.unsqueeze(0) == labels.unsqueeze(1)   # (N, N)
        eye = torch.eye(N, dtype=torch.bool, device=labels.device)
        same = same & ~eye
        diff = ~same & ~eye

        if self.mining == "random":
            losses = []
            for a in range(N):
                pos_indices = same[a].nonzero(as_tuple=True)[0]
                neg_indices = diff[a].nonzero(as_tuple=True)[0]
                if len(pos_indices) == 0 or len(neg_indices) == 0:
                    continue

                p = pos_indices[torch.randint(len(pos_indices), (1,), device=labels.device)].item()
                n = neg_indices[torch.randint(len(neg_indices), (1,), device=labels.device)].item()
                loss_val = F.relu(sq_dists[a, p] - sq_dists[a, n] + self.margin)
                losses.append(loss_val)

            if not losses:
                return embeddings.sum() * 0.0, 0

            return torch.stack(losses).mean(), len(losses)

        if self.mining == "semi_hard":
            losses = []
            for a in range(N):
                pos_indices = same[a].nonzero(as_tuple=True)[0]
                neg_indices = diff[a].nonzero(as_tuple=True)[0]
                if len(pos_indices) == 0 or len(neg_indices) == 0:
                    continue

                neg_dists = sq_dists[a, neg_indices]
                for p in pos_indices:
                    d_ap = sq_dists[a, p]
                    semi_mask = (neg_dists > d_ap) & (neg_dists < d_ap + self.margin)
                    if not semi_mask.any():
                        continue

                    d_an = neg_dists[semi_mask].min()
                    losses.append(F.relu(d_ap - d_an + self.margin))

            if not losses:
                return embeddings.sum() * 0.0, 0

            loss_tensor = torch.stack(losses)
            return loss_tensor.mean(), int(loss_tensor.numel())

        # Batch-all triplet mining.
        ap = sq_dists.unsqueeze(2)
        an = sq_dists.unsqueeze(1)
        valid_triplets = same.unsqueeze(2) & diff.unsqueeze(1)
        triplet_losses = F.relu(ap - an + self.margin)
        triplet_losses = triplet_losses[valid_triplets]

        positive = triplet_losses > 0
        if not positive.any():
            return embeddings.sum() * 0.0, 0

        triplet_losses = triplet_losses[positive]
        return triplet_losses.mean(), int(triplet_losses.numel())
