# Score

**Module:** `generative_models.models.diffusion.score`

**Source:** `generative_models/models/diffusion/score.py`

## Overview

`ScoreDiffusionModel` is a variance-exploding score model in the formulation of
score_sde (Song et al., ICLR 2021). The noise level grows geometrically,
`sigma(t) = sigma_min * (sigma_max / sigma_min) ** t` for `t` in `[0, 1]`, and
the backbone predicts the score of the noised data.

## Public Surface

### `ScoreDiffusionConfig`

The shared `DiffusionConfig` fields plus `sigma_min`, `sigma_max` and
`score_scaling`. The model requires `prediction_type="epsilon"` and
`snr_gamma=None`. With `backbone=None`, the model takes a Flax NNX backbone
passed as `backbone=`.

### `ScoreDiffusionModel`

- `score(x, t)` returns the score at noise level `sigma(t)`.
- `loss(x, *, rngs)` is denoising score matching weighted by `sigma**2`,
  `mean((sigma * score(x + sigma z, t) + z)**2)` at a uniformly drawn `t`, as
  score_sde's loss without likelihood weighting. Every noise level contributes
  a term of order one.
- `sample(n_samples, *, rngs, num_steps, return_trajectory)` integrates the
  reverse SDE `dx = -g(t)**2 score(x, t) dt + g(t) dW` from `t = 1` to `t = 0`
  with Euler-Maruyama in `num_steps` equal steps, where
  `g(t)**2 = d(sigma(t)**2)/dt`. It starts from Gaussian noise of standard
  deviation `sigma_max` and runs every step in one `jax.lax.scan`, so the
  backbone is traced once. With `return_trajectory=True` it returns an array of
  shape `(num_steps + 1, n_samples, *input_shape)`: the initial noise, then the
  state after each step.

## Related Pages

- [Model Implementations](index.md)
- [SDE integration](../core/sde.md)
- [Diffusion API Reference](../api/models/diffusion.md)
- [Diffusion Guide](../user-guide/models/diffusion-guide.md)
