# Sde

**Module:** `generative_models.core.sampling.sde`

**Source:** `generative_models/core/sampling/sde.py`

## Overview

SDE-based sampling utilities.

This module provides utilities for sampling using stochastic differential
equations (SDEs). SDE-based sampling is useful for score-based generative
models and stochastic processes like Brownian motion.

## Functions

### euler_maruyama_step

```python
def euler_maruyama_step(state, t, dt, drift_fn, diffusion_fn, *, key)
```

### milstein_step

```python
def milstein_step(state, t, dt, drift_fn, diffusion_fn, diffusion_grad_fn=None, *, key)
```

### sde_sampling

```python
def sde_sampling(drift_fn, diffusion_fn, init_state, t_span, *, key, n_steps=100, method="euler_maruyama", return_trajectory=False, diffusion_grad_fn=None)
```

`key=` is a JAX key passed by keyword. A run gives every step a key of its own,
all derived from the run's key in one split, and computes the time of step `i`
as `t_start + i * dt`.

## Module Statistics

- **Classes:** 0
- **Functions:** 3
- **Imports:** 4
