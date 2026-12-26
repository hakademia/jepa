"""A minimal I-JEPA: context encoder, target encoder, predictor.

    visible patches --> context encoder --> predictor --> predicted representations
                                                                   |  loss
    whole image ------> target encoder  --> pick target patches ---+

The loss compares representations, never pixels.
"""

import copy

import torch
import torch.nn.functional as F
from torch import nn


def transformer(dim: int, depth: int, heads: int) -> nn.Module:
    layer = nn.TransformerEncoderLayer(
        dim, heads, dim_feedforward=4 * dim, dropout=0.0,
        activation="gelu", batch_first=True, norm_first=True,
    )
    return nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False)


class Encoder(nn.Module):
    """A small Vision Transformer that can be given only a subset of the patches."""

    def __init__(self, image_size: int = 8, patch: int = 2, dim: int = 64, depth: int = 3, heads: int = 4):
        super().__init__()
        self.patch = patch
        self.grid = image_size // patch
        self.embed = nn.Linear(patch * patch, dim)
        self.pos = nn.Parameter(torch.randn(1, self.grid**2, dim) * 0.02)
        self.blocks = transformer(dim, depth, heads)

    def forward(self, images: torch.Tensor, keep: list[int] | None = None) -> torch.Tensor:
        """images: (batch, height, width) -> (batch, patches, dim)."""
        p = self.patch
        patches = images.unfold(1, p, p).unfold(2, p, p).flatten(3).flatten(1, 2)
        tokens = self.embed(patches) + self.pos
        if keep is not None:
            tokens = tokens[:, keep]  # hidden patches are dropped, not zeroed
        return self.blocks(tokens)


class Predictor(nn.Module):
    """Guess the representation of target patches from the context and their positions."""

    def __init__(self, num_patches: int, dim: int = 64, hidden: int = 32, depth: int = 2, heads: int = 4):
        super().__init__()
        self.proj_in = nn.Linear(dim, hidden)
        self.pos = nn.Parameter(torch.randn(1, num_patches, hidden) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.blocks = transformer(hidden, depth, heads)
        self.proj_out = nn.Linear(hidden, dim)

    def forward(self, context: torch.Tensor, context_idx: list[int], target_idx: list[int]) -> torch.Tensor:
        seen = self.proj_in(context) + self.pos[:, context_idx]
        # A question per target patch: "what is at this position?"
        asked = (self.mask_token + self.pos[:, target_idx]).expand(len(context), -1, -1)
        out = self.blocks(torch.cat([seen, asked], dim=1))
        return self.proj_out(out[:, len(context_idx):])


class JEPA(nn.Module):
    """target_mode picks how the targets are produced.

    "ema":    slow-moving copy of the context encoder, no gradient (the real I-JEPA).
    "shared": the context encoder itself, with gradient. Nothing then prevents the
              trivial answer "every image has the same representation" (collapse).
    """

    def __init__(self, target_mode: str = "ema", **encoder_args):
        super().__init__()
        if target_mode not in ("ema", "shared"):
            raise ValueError(f"unknown target_mode: {target_mode}")
        self.target_mode = target_mode
        self.context_encoder = Encoder(**encoder_args)
        dim = self.context_encoder.pos.shape[-1]
        self.predictor = Predictor(self.context_encoder.grid**2, dim=dim)
        self.target_encoder = copy.deepcopy(self.context_encoder).requires_grad_(False)

    def targets(self, images: torch.Tensor) -> torch.Tensor:
        if self.target_mode == "shared":
            h = self.context_encoder(images)
        else:
            with torch.no_grad():
                h = self.target_encoder(images)
        return F.layer_norm(h, h.shape[-1:])

    def loss(self, images: torch.Tensor, context_idx: list[int], targets_idx: list[list[int]]) -> torch.Tensor:
        # The target encoder sees the whole image: each target representation
        # therefore carries information about its surroundings.
        wanted = self.targets(images)
        context = self.context_encoder(images, keep=context_idx)
        losses = [
            F.smooth_l1_loss(self.predictor(context, context_idx, idx), wanted[:, idx])
            for idx in targets_idx
        ]
        return torch.stack(losses).mean()

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        """target = momentum * target + (1 - momentum) * context."""
        for t, c in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            t.lerp_(c, 1.0 - momentum)

    @torch.no_grad()
    def features(self, images: torch.Tensor) -> torch.Tensor:
        """One vector per image: the mean of its patch representations."""
        encoder = self.target_encoder if self.target_mode == "ema" else self.context_encoder
        return encoder(images).mean(dim=1)
