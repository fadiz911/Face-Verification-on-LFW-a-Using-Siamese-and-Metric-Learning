"""Koch CNN backbone, ResNet-18 backbone, and Siamese wrappers for all loss types."""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


class KochBackbone(nn.Module):
    """Koch-style CNN backbone from Koch et al. (2015).

    Modifications vs. original:
    - First FC layer 9216→4096 reduced to 9216→fc_hidden (default 1024) to
      bring parameter count close to ResNet-18 for Experiment 2.
    - Final embedding projection to embedding_dim (e.g. 128 or 256) via a
      small linear head so the same metric-learning head is used across
      all backbones.
    - Supports arbitrary input image size via a dynamic flatten step.

    Original paper used 105×105 grayscale input.
    """

    def __init__(self, embedding_dim: int = 128, fc_hidden: int = 1024, in_channels: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 64, kernel_size=10),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2
            nn.Conv2d(64, 128, kernel_size=7),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3
            nn.Conv2d(128, 128, kernel_size=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 4
            nn.Conv2d(128, 256, kernel_size=4),
            nn.ReLU(inplace=True),
        )
        self._flatten_dim: Optional[int] = None
        self.fc_hidden = fc_hidden
        self.embedding_dim = embedding_dim

        # Will be built lazily on first forward pass (depends on input size)
        self.fc: Optional[nn.Sequential] = None  # built lazily on first forward

    def _build_fc(self, flatten_dim: int) -> None:
        self.fc = nn.Sequential(
            nn.Linear(flatten_dim, self.fc_hidden),
            nn.Sigmoid(),
            nn.Linear(self.fc_hidden, self.embedding_dim),
        )
        # Move to same device as conv layers
        device = next(self.conv.parameters()).device
        self.fc = self.fc.to(device)
        self._flatten_dim = flatten_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv(x)
        flat = feat.flatten(1)
        if self.fc is None:
            self._build_fc(flat.shape[1])
        return self.fc(flat)


class ResNet18Backbone(nn.Module):
    """ResNet-18 trained from scratch — no ImageNet weights.

    Used in Experiment 2 to isolate the effect of residual connections
    vs. Koch's plain conv stack.  Both backbones must be within ±20%
    of each other in parameter count before comparison.

    Parameter count (1-channel input, embedding_dim=128): ~11.76M
    Compare with KochBackbone (fc_hidden=1024, embedding_dim=128): ~10.76M
    Ratio ≈ 1.09 — well within the ±20% fairness constraint.

    Architecture changes vs. stock ResNet-18:
    - in_channels 3 → 1  (grayscale LFW-a images)
    - final FC (512 → 1000 ImageNet head) removed
    - linear projection head added: 512 → embedding_dim
    - weights=None  (trained from scratch, never pretrained)
    """

    def __init__(self, embedding_dim: int = 128, in_channels: int = 1):
        super().__init__()
        resnet = tv_models.resnet18(weights=None)

        # Replace first conv: 3-channel RGB → 1-channel grayscale.
        # All other weights are randomly initialised anyway (weights=None).
        resnet.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        # Strip the 1000-class FC head; keep everything up to and including avgpool.
        # list(resnet.children()) = [conv1, bn1, relu, maxpool,
        #                             layer1, layer2, layer3, layer4, avgpool, fc]
        # [:-1] drops the fc.
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        # AdaptiveAvgPool2d(1,1) is the last child — always outputs (B, 512, 1, 1)
        # regardless of input spatial size, so no lazy build needed.

        self.embedding_dim = embedding_dim
        self.fc = nn.Linear(512, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)   # (B, 512, 1, 1)
        flat = feat.flatten(1)    # (B, 512)
        return self.fc(flat)      # (B, embedding_dim)


class SiameseBCE(nn.Module):
    """Koch-style Siamese net: L1 distance head + sigmoid → BCE loss.

    Output: scalar in (0, 1) — probability that the two images are the same.
    """

    def __init__(self, backbone: KochBackbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embedding_dim, 1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        e1 = self.backbone(x1)
        e2 = self.backbone(x2)
        dist = torch.abs(e1 - e2)          # L1 element-wise
        return torch.sigmoid(self.head(dist)).squeeze(1)  # (B,)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class SiameseEmbedding(nn.Module):
    """Siamese net that outputs L2-normalized embeddings.

    Used for contrastive loss and triplet loss.
    """

    def __init__(self, backbone: KochBackbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x), p=2, dim=1)

    def forward_pair(
        self, x1: torch.Tensor, x2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(x1), self.forward(x2)


def build_models(embedding_dim: int, fc_hidden: int) -> dict:
    """Build one backbone per loss type (shared architecture, independent weights).

    Returns a dict: {'bce': SiameseBCE, 'contrastive': SiameseEmbedding, 'triplet': SiameseEmbedding}
    """
    models = {}
    for name in ("bce", "contrastive", "triplet", "triplet_random"):
        backbone = KochBackbone(embedding_dim=embedding_dim, fc_hidden=fc_hidden)
        if name == "bce":
            models[name] = SiameseBCE(backbone)
        else:
            models[name] = SiameseEmbedding(backbone)
    return models


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
