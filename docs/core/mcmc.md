# Mcmc

**Module:** `generative_models.core.sampling.mcmc`

**Source:** `generative_models/core/sampling/mcmc.py`

## Overview

Random-walk Metropolis sampling for a target given by its scalar log-density.
The chain runs BlackJAX's Gaussian random-walk kernel, starts at `init_state`
and accepts or rejects each proposal as a whole.

## Functions

### mcmc_sampling

```python
def mcmc_sampling(log_density_fn, init_state, n_samples, *, key, n_burnin=100, step_size=0.1, thinning=1)
```

`key=` is a JAX key passed by keyword. `log_density_fn` returns the scalar
log-density of one position.

## Module Statistics

- **Classes:** 0
- **Functions:** 1
- **Imports:** 5
