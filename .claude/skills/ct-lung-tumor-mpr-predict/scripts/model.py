"""
Standalone model definitions for inference only.
Supports MLP (single-modality) and EarlyFusionMLP (multi-modality early fusion).
No training logic — only forward() is needed.
"""

from typing import List
import torch
import torch.nn as nn
from torch import Tensor


class MLP(nn.Module):
    """Concat features → [Linear → LayerNorm → GELU → Dropout]* → Linear → logit."""

    def __init__(
        self,
        feat_dims: List[int],
        hidden_sizes: List[int] = (128, 64),
        dropout: float = 0.3,
    ):
        super().__init__()
        in_dim = sum(feat_dims)
        sizes = [in_dim] + list(hidden_sizes)

        layers: List[nn.Module] = [nn.LayerNorm(in_dim)]
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            layers.append(nn.LayerNorm(sizes[i + 1]))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))

        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(sizes[-1], 1)

    def forward(self, features: List[Tensor], masks: Tensor) -> Tensor:
        x = torch.cat(features, dim=1)
        x = self.backbone(x)
        return self.classifier(x).squeeze(1)


class EarlyFusionMLP(nn.Module):
    """Project each modality to embed_dim, concat, then shared MLP."""

    def __init__(
        self,
        feat_dims: List[int],
        embed_dim: int = 64,
        hidden_sizes: List[int] = (128, 64),
        dropout: float = 0.3,
    ):
        super().__init__()
        n = len(feat_dims)

        encoders = []
        for d_i in feat_dims:
            encoders.append(nn.Sequential(
                nn.Linear(d_i, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ))
        self.encoders = nn.ModuleList(encoders)

        concat_dim = n * embed_dim
        self.shared_mlp = self._build_mlp_block(concat_dim, hidden_sizes, dropout)
        self.classifier = nn.Linear(hidden_sizes[-1] if hidden_sizes else concat_dim, 1)

    @staticmethod
    def _build_mlp_block(in_dim: int, hidden_sizes: List[int], dropout: float) -> nn.Sequential:
        sizes = [in_dim] + list(hidden_sizes)
        layers: List[nn.Module] = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            layers.append(nn.LayerNorm(sizes[i + 1]))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
        return nn.Sequential(*layers)

    def forward(self, features: List[Tensor], masks: Tensor) -> Tensor:
        embs = [enc(feat) for enc, feat in zip(self.encoders, features)]
        x = torch.cat(embs, dim=1)
        x = self.shared_mlp(x)
        return self.classifier(x).squeeze(1)


def build_model(model_type: str, feat_dims: List[int], params: dict) -> nn.Module:
    if model_type == "mlp":
        return MLP(
            feat_dims=feat_dims,
            hidden_sizes=params.get("hidden_sizes", [128, 64]),
            dropout=params.get("dropout", 0.3),
        )
    elif model_type == "early_fusion":
        return EarlyFusionMLP(
            feat_dims=feat_dims,
            embed_dim=params.get("embed_dim", 64),
            hidden_sizes=params.get("hidden_sizes", [128, 64]),
            dropout=params.get("dropout", 0.3),
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
