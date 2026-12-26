# JEPA from scratch

> A minimal Joint-Embedding Predictive Architecture in PyTorch, small enough to read in one sitting and train on a CPU.

A community project developed within **Hakademia**.

**Status: work in progress.** The code runs, but the model does not learn useful features yet (see [Results](#results)).

## The idea

Hide part of an image and ask a model to fill it in. Predicting the missing *pixels* forces it to guess unpredictable details, such as every blade of grass. JEPA predicts a *representation* of the missing part instead.

```
visible patches --> context encoder --> predictor --> predicted representations
                                                               |  loss
whole image ------> target encoder  --> pick target patches ---+
```

The target encoder is a slow-moving average of the context encoder and receives no gradient.

## Files

- `masks.py`: chooses what is visible and what must be predicted
- `model.py`: the two encoders, the predictor and the loss
- `train.py`: training without labels, then evaluation with a linear classifier
- `test_jepa.py`: tests

## Usage

```bash
pip install -r requirements.txt
python -m pytest
python train.py                        # about 5 minutes on a laptop CPU
python train.py --target-mode shared   # targets from the context encoder itself, with gradient
```

The data is the set of 1,797 8x8 digits bundled with scikit-learn, so there is nothing to download.

## Results

Accuracy of a linear classifier on frozen features (one run, seed 0):

| Features | 5 labels per class | All labels |
|---|---|---|
| Raw pixels | 82.8% | 96.9% |
| Untrained encoder | 36.8% | 84.2% |
| JEPA | 39.1% | 82.0% |

JEPA is roughly level with an untrained encoder. Finding out why is the next step.

## Reference

Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243), CVPR 2023.

## Credits

Created by [@AaronDAmin](https://github.com/AaronDAmin), with code written with the help of Claude.
