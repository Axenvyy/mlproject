"""Squeeze-Excite ResNet backend for 2-D time-frequency frontend images.

Consumes [B, C, F, T] features (e.g. the phase_mfcc frontend) and returns a
[B, embedding_dim] utterance embedding.

Design:
  * input BatchNorm over feature channels (handles very different channel scales
    such as log-mel vs. bounded phase),
  * stem conv with configurable (freq, time) stride,
  * four residual stages (two basic blocks each) with SE channel attention,
  * mean+std statistics pooling over the remaining time-frequency grid,
  * linear projection to the embedding dimension used by the loss head.

Kept deliberately small (~2.5 M parameters) so it trains from scratch quickly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepfense.models.base_model import BaseBackend
from deepfense.utils.registry import register_backend


class SqueezeExcite(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        scale = x.mean(dim=(2, 3))
        scale = F.relu(self.fc1(scale), inplace=True)
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale[:, :, None, None]


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, se_reduction=8):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeExcite(out_channels, se_reduction)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, 1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = None

    def forward(self, x):
        identity = x if self.shortcut is None else self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = out + identity
        return F.relu(out, inplace=True)


@register_backend("SE_ResNet")
class SEResNet(BaseBackend):
    def __init__(self, config):
        super().__init__(config)

        in_channels = int(config.get("in_channels", 4))
        base_channels = int(config.get("base_channels", 32))
        stage_widths = list(config.get("stage_widths", [32, 64, 128, 256]))
        blocks_per_stage = int(config.get("blocks_per_stage", 2))
        se_reduction = int(config.get("se_reduction", 8))
        embedding_dim = int(config.get("embedding_dim", 256))
        dropout = float(config.get("dropout", 0.3))
        stem_stride = tuple(config.get("stem_stride", (2, 1)))
        pool = str(config.get("pool", "stats")).lower()

        if len(stem_stride) != 2 or min(stem_stride) < 1:
            raise ValueError("stem_stride must be a pair of positive integers.")
        if pool not in ("stats", "mean"):
            raise ValueError("pool must be 'stats' or 'mean'.")

        self.pool_mode = pool
        self.input_bn = nn.BatchNorm2d(in_channels)

        layers = [
            nn.Conv2d(
                in_channels,
                base_channels,
                3,
                stride=stem_stride,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        ]

        channels = base_channels
        for stage_idx, width in enumerate(stage_widths):
            for block_idx in range(blocks_per_stage):
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                layers.append(
                    BasicBlock(channels, width, stride=stride,
                               se_reduction=se_reduction)
                )
                channels = width
        self.encoder = nn.Sequential(*layers)

        pooled_dim = channels * (2 if pool == "stats" else 1)
        self.projection = nn.Sequential(
            nn.Linear(pooled_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(dropout)
        self.output_dim = embedding_dim

    def forward(self, x, **kwargs):
        if x.ndim != 4:
            raise ValueError(
                "SE_ResNet expects features shaped [Batch, Channels, Freq, Time]; "
                f"received shape {tuple(x.shape)}."
            )
        x = self.input_bn(x)
        x = self.encoder(x)

        if self.pool_mode == "stats":
            pooled = torch.cat(
                (
                    x.mean(dim=(2, 3)),
                    x.std(dim=(2, 3), unbiased=False),
                ),
                dim=1,
            )
        else:
            pooled = x.mean(dim=(2, 3))

        return self.dropout(self.projection(pooled))
