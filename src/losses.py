"""Loss functions: BCE (Koch), Contrastive (Hadsell et al.), Triplet (semi-hard)."""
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


def _get_triplet_mask(labels: torch.Tensor) -> torch.Tensor:
    """Boolean mask of valid (a, p, n) triplets (all distinct, a≠p, a≠n, p≠n, y_a=y_p≠y_n)."""
    N = labels.size(0)
    # indices distinct
    idx = torch.arange(N, device=labels.device)
    i_ne_j = idx.unsqueeze(1) != idx.unsqueeze(0)         # (N, N)
    i_ne_k = idx.unsqueeze(1) != idx.unsqueeze(0)         # (N, N)

    same_label = labels.unsqueeze(0) == labels.unsqueeze(1)  # (N, N) y_i == y_j
    diff_label = ~same_label

    # anchor i, positive j: same label, i != j
    # negative k: diff label, k != i
    # shape: (N, N, N)
    mask = (
        same_label.unsqueeze(2)          # y_a == y_p
        & diff_label.unsqueeze(1)        # y_a != y_n
        & i_ne_j.unsqueeze(2)            # a != p
        & i_ne_k.unsqueeze(1)            # a != n (reuse i_ne_j as i_ne_k)
    )
    return mask


class TripletLoss(nn.Module):
    """Triplet loss with online semi-hard negative mining.

    Semi-hard negatives: d(a, p) < d(a, n) < d(a, p) + margin
    If no semi-hard negatives exist for an anchor, fall back to the
    hardest negative (smallest d(a, n)).

    Args:
        margin: triplet loss margin.
        mining: 'semi_hard' (default) or 'random' (ablation).
    """

    def __init__(self, margin: float = 0.3, mining: str = "semi_hard"):
        super().__init__()
        self.margin = margin
        assert mining in ("semi_hard", "random"), f"Unknown mining: {mining}"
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

        # ── Build masks ──────────────────────────────────────────────────────
        same = labels.unsqueeze(0) == labels.unsqueeze(1)   # (N, N)
        diff = ~same

        # Set diagonal to False (self-pairs)
        eye = torch.eye(N, dtype=torch.bool, device=labels.device)
        same = same & ~eye

        # anchor-positive distances: (N, N) — d_ap for each (a, p) pair
        # anchor-negative distances: (N, N) — d_an for each (a, n) pair

        losses = []
        for a in range(N):
            pos_mask = same[a]          # (N,) positions of positives for anchor a
            neg_mask = diff[a]          # (N,) positions of negatives for anchor a

            if pos_mask.sum() == 0 or neg_mask.sum() == 0:
                continue

            if self.mining == "random":
                # Random triplet sampling (ablation)
                pos_indices = pos_mask.nonzero(as_tuple=True)[0]
                neg_indices = neg_mask.nonzero(as_tuple=True)[0]
                p = pos_indices[torch.randint(len(pos_indices), (1,))].item()
                n = neg_indices[torch.randint(len(neg_indices), (1,))].item()
                # eps inside sqrt: gradient of sqrt(x) = 1/(2√x) → ∞ as x→0,
                # causing NaN on some seeds. eps=1e-8 keeps the gradient finite.
                d_ap = (sq_dists[a, p] + 1e-8).sqrt()
                d_an = (sq_dists[a, n] + 1e-8).sqrt()
                loss_val = F.relu(d_ap - d_an + self.margin)
                losses.append(loss_val)

            else:
                # Semi-hard mining: for each valid positive, find semi-hard negatives
                pos_indices = pos_mask.nonzero(as_tuple=True)[0]
                neg_sq = sq_dists[a][neg_mask]       # (n_neg,)

                for p in pos_indices:
                    d_ap = (sq_dists[a, p] + 1e-8).sqrt()

                    # semi-hard: d_ap < d_an < d_ap + margin
                    d_an_vals = (neg_sq + 1e-8).sqrt()
                    semi_hard = (d_an_vals > d_ap) & (d_an_vals < d_ap + self.margin)

                    if semi_hard.any():
                        # pick random semi-hard negative
                        sh_indices = semi_hard.nonzero(as_tuple=True)[0]
                        chosen = sh_indices[torch.randint(len(sh_indices), (1,))].item()
                        d_an = d_an_vals[chosen]
                    else:
                        # fall back to hardest negative (smallest d_an)
                        d_an = d_an_vals.min()

                    loss_val = F.relu(d_ap - d_an + self.margin)
                    losses.append(loss_val)

        if not losses:
            return embeddings.sum() * 0.0, 0

        loss = torch.stack(losses).mean()
        return loss, len(losses)
