import random

import torch

from masks import sample_masks
from model import JEPA


def test_context_never_contains_a_target():
    rng = random.Random(0)
    for _ in range(500):
        context, targets = sample_masks(4, rng)
        assert len(context) >= 5
        assert not set(context) & {i for block in targets for i in block}
        assert all(0 <= i < 16 for block in targets for i in block)


def test_context_encoder_cannot_see_hidden_patches():
    model = JEPA()
    images = torch.rand(2, 8, 8)
    changed = images.clone()
    changed[:, :2, :2] = 0.0  # patch 0
    keep = list(range(1, 16))
    a, b = model.context_encoder(images, keep), model.context_encoder(changed, keep)
    assert torch.allclose(a, b)
    assert not torch.allclose(model.targets(images), model.targets(changed))


def test_gradient_reaches_context_encoder_but_not_target_encoder():
    model = JEPA()
    model.loss(torch.rand(4, 8, 8), [0, 1, 2, 3, 4], [[10, 11], [14, 15]]).backward()
    assert model.context_encoder.embed.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.target_encoder.parameters())


def test_ema_update():
    model = JEPA()
    before = model.target_encoder.embed.weight.clone()
    with torch.no_grad():
        model.context_encoder.embed.weight.add_(1.0)
    model.update_target(0.9)
    assert torch.allclose(model.target_encoder.embed.weight, before + 0.1, atol=1e-6)
