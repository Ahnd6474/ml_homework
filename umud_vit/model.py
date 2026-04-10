from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel


class DeiTSmallRegressor(nn.Module):
    def __init__(self, model_name: str, num_targets: int, dropout: float, hidden_dim: int) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        feature_dim = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_targets),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(pixel_values=images)
        cls_token = outputs.last_hidden_state[:, 0]
        return self.head(cls_token)
