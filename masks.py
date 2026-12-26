"""Multi-block masking: choose what JEPA sees and what it must predict.

Patches are numbered row by row on a GRID x GRID grid. One set of masks is drawn
per batch and shared by its images, which keeps every tensor rectangular.
"""

import random


def sample_block(grid: int, rng: random.Random) -> list[int]:
    """Patch indices of one random rectangle, 2 to 3 patches wide and 1 to 2 high (or the reverse)."""
    height, width = rng.choice([(1, 2), (2, 1), (2, 2), (2, 3), (3, 2)])
    top = rng.randint(0, grid - height)
    left = rng.randint(0, grid - width)
    return [r * grid + c for r in range(top, top + height) for c in range(left, left + width)]


def sample_masks(
    grid: int, rng: random.Random, num_targets: int = 3, min_context: int = 5
) -> tuple[list[int], list[list[int]]]:
    """Return (context, targets).

    The context is every patch that no target covers. That removal matters: if a
    target patch stayed visible, the prediction would be a copy.
    """
    while True:
        targets = [sample_block(grid, rng) for _ in range(num_targets)]
        hidden = {i for block in targets for i in block}
        context = [i for i in range(grid * grid) if i not in hidden]
        if len(context) >= min_context:
            return context, targets
