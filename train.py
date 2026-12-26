"""Train a tiny JEPA on 8x8 digits, without labels, then measure what it learned.

    python train.py                        # the real thing
    python train.py --target-mode shared   # remove the anti-collapse mechanism
"""

import argparse
import random

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from masks import sample_masks
from model import JEPA


def load_data(seed: int):
    """scikit-learn ships these 1,797 images: nothing to download."""
    digits = load_digits()
    images = (digits.images / 16.0).astype(np.float32)
    return train_test_split(images, digits.target, test_size=0.25, stratify=digits.target, random_state=seed)


def probe(train_x, train_y, test_x, test_y, labels_per_class: int | None, seed: int) -> float:
    """Accuracy of a linear classifier on frozen features, averaged over label draws."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(1 if labels_per_class is None else 20):
        idx = np.arange(len(train_y))
        if labels_per_class is not None:
            idx = np.concatenate([
                rng.choice(np.flatnonzero(train_y == c), labels_per_class, replace=False) for c in range(10)
            ])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        scores.append(clf.fit(train_x[idx], train_y[idx]).score(test_x, test_y))
    return float(np.mean(scores))


def spread(features: np.ndarray) -> float:
    """Variation between images relative to feature size. Near 0 means collapse."""
    return float(features.std(axis=0).mean() / np.abs(features).mean())


def train(target_mode: str = "ema", epochs: int = 200, seed: int = 0, verbose: bool = True) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    train_images, test_images, train_y, test_y = load_data(seed)
    x_train, x_test = torch.from_numpy(train_images), torch.from_numpy(test_images)

    model = JEPA(target_mode)

    def embed():
        return model.features(x_train).numpy(), model.features(x_test).numpy()

    rows = {"raw pixels": (train_images.reshape(len(train_images), -1), test_images.reshape(len(test_images), -1)),
            "untrained encoder": embed()}

    learned = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(learned, lr=1e-3, weight_decay=0.04)
    batch_size = 128
    total_steps = epochs * (len(x_train) // batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3, total_steps=total_steps)

    step = 0
    for epoch in range(epochs):
        order = torch.randperm(len(x_train))
        losses = []
        for start in range(0, len(x_train) - batch_size + 1, batch_size):
            images = x_train[order[start:start + batch_size]]
            context, targets = sample_masks(model.context_encoder.grid, rng)
            loss = model.loss(images, context, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            # As in the paper, momentum rises linearly from 0.996 to 1.
            model.update_target(0.996 + 0.004 * step / total_steps)
            losses.append(loss.item())
            step += 1
        if verbose and (epoch + 1) % max(1, epochs // 10) == 0:
            print(f"epoch {epoch + 1:4d}  loss {np.mean(losses):.4f}  spread {spread(embed()[1]):.4f}")

    rows[f"JEPA ({target_mode})"] = embed()
    results = {
        name: {
            "spread": spread(b),
            "5 labels/class": probe(a, train_y, b, test_y, 5, seed),
            "all labels": probe(a, train_y, b, test_y, None, seed),
        }
        for name, (a, b) in rows.items()
    }
    if verbose:
        print(f"\n{'features':20s} {'spread':>8s} {'5 labels/class':>15s} {'all labels':>11s}")
        for name, r in results.items():
            print(f"{name:20s} {r['spread']:8.4f} {r['5 labels/class']:15.1%} {r['all labels']:11.1%}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-mode", choices=["ema", "shared"], default="ema")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train(args.target_mode, args.epochs, args.seed)
