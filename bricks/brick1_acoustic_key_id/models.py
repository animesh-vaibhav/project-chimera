from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut: nn.Module = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class KeystrokeResNet18(nn.Module):
    """Brick 1A 3-channel [L, R, cos(IPD)] ResNet classifier for 37 canonical keys."""

    def __init__(self, in_channels: int = 3, num_classes: int = 37, base_width: int = 16) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_width, kernel_size=5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(base_width),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        self.layer1 = _ResBlock2d(base_width, base_width, stride=1)
        self.layer2 = _ResBlock2d(base_width, base_width * 2, stride=2)
        self.layer3 = _ResBlock2d(base_width * 2, base_width * 4, stride=2)
        self.layer4 = _ResBlock2d(base_width * 4, base_width * 8, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(base_width * 8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.pool(h).flatten(1)
        return self.head(h)


class KeystrokeCoAtNetLite(nn.Module):
    """Brick 1A comparative depthwise-conv + self-attention hybrid 3-channel classifier."""

    def __init__(self, in_channels: int = 3, num_classes: int = 37, dim: int = 64) -> None:
        super().__init__()
        self.conv_stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=(4, 2), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
            nn.Conv2d(32, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 6)),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.1, activation="gelu", batch_first=True
        )
        self.attn = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_stem(x)  # (B, dim, 8, 6)
        b, c, h, w = feat.shape
        tokens = feat.view(b, c, h * w).transpose(1, 2)  # (B, 48, dim)
        ctx = self.attn(tokens).mean(dim=1)
        return self.head(ctx)


class ECAPATDNNEmbedder(nn.Module):
    """Brick 1B 128-D L2-normalized typist embedding (acoustic strike + optional IPI sequence)."""

    def __init__(self, in_channels: int = 3, timing_dim: int = 4, emb_dim: int = 128) -> None:
        super().__init__()
        self.acoustic_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=(4, 1), padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=(4, 2), padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, None)),  # -> (B, 64, 1, T')
        )
        # Attentive statistics pooling over time frames
        self.attn = nn.Conv1d(64, 64, kernel_size=1)
        self.acoustic_proj = nn.Linear(128, 64)

        self.timing_net = nn.GRU(input_size=timing_dim, hidden_size=32, num_layers=1, batch_first=True, bidirectional=True)
        self.fusion = nn.Sequential(
            nn.Linear(64 + 64, 128),
            nn.ReLU(),
            nn.Linear(128, emb_dim),
        )

    def forward(self, audio_3ch: torch.Tensor, timing_seq: torch.Tensor | None = None) -> torch.Tensor:
        h = self.acoustic_conv(audio_3ch).squeeze(2)  # (B, 64, T')
        weights = torch.softmax(torch.tanh(self.attn(h)), dim=-1)
        mean = torch.sum(h * weights, dim=-1)
        var = torch.clamp(torch.sum((h ** 2) * weights, dim=-1) - mean ** 2, min=1e-6)
        acoustic_64 = F.relu(self.acoustic_proj(torch.cat([mean, torch.sqrt(var)], dim=-1)))

        if timing_seq is None:
            timing_64 = torch.zeros_like(acoustic_64)
        else:
            out, _ = self.timing_net(timing_seq)
            timing_64 = out.mean(dim=1)

        emb = self.fusion(torch.cat([acoustic_64, timing_64], dim=-1))
        return F.normalize(emb, p=2, dim=-1)


def batch_hard_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.20) -> torch.Tensor:
    """Compute Batch-Hard Triplet Margin Loss using cosine distance D(u, v) = 1 - u·v."""
    sim = torch.matmul(embeddings, embeddings.transpose(0, 1))
    dist = torch.clamp(1.0 - sim, min=0.0, max=2.0)

    n = labels.shape[0]
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(n, dtype=torch.bool, device=labels.device)
    pos_mask = same & ~eye
    neg_mask = ~same

    # Hardest positive per anchor
    pos_dist = torch.where(pos_mask, dist, torch.full_like(dist, -1.0))
    hardest_pos, _ = pos_dist.max(dim=1)

    # Hardest negative per anchor
    neg_dist = torch.where(neg_mask, dist, torch.full_like(dist, 1e6))
    hardest_neg, _ = neg_dist.min(dim=1)

    valid = (pos_mask.any(dim=1)) & (neg_mask.any(dim=1))
    if not valid.any():
        return embeddings.sum() * 0.0
    losses = F.relu(hardest_pos[valid] - hardest_neg[valid] + margin)
    return losses.mean()
