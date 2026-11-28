# BlackJAX Samplers

**Module:** `artifex.generative_models.core.sampling.blackjax_samplers`

**Source:** `src/artifex/generative_models/core/sampling/blackjax_samplers.py`

## Overview

Artifex keeps BlackJAX as its MCMC engine. `hmc_sampling`, `nuts_sampling` and
`mala_sampling` each build a BlackJAX sampling algorithm and run it with
BlackJAX's own `run_inference_algorithm` and `thin_algorithm`.

```python
draws = nuts_sampling(log_density, init_state, 1000, key=key, step_size=0.3)
```

## Keys

Every run takes `key=`, a JAX key passed by keyword, and has no default. A run
splits its key once into a key for the algorithm's `init`, a burn-in key and a
sampling key, and each phase derives one key per step from its own key.

The chain takes `n_burnin + n_samples * thinning` steps, and with `thinning > 1`
each returned draw is the last of its block. A run is one `lax.scan` per phase:
wrap the call in `jax.jit` when it is repeated, and map it over keys and
starting points with `jax.vmap` for several chains (the chains then advance in
lockstep, which costs NUTS the length of its longest trajectory at every step).

## Targets

A target is a callable returning the scalar log-density of one position. A
distribution whose `log_prob` returns one value per coordinate is a target as
`lambda x: dist.log_prob(x).sum()` when its coordinates are independent; the
distribution object itself is refused, and so is a target that does not return
a floating-point scalar.

## Diagnostics

`return_info=True` returns `(positions, info)`. `info` is BlackJAX's info for
every sampling step (`acceptance_rate`, `is_divergent`, `num_integration_steps`
and the rest of the kernel's fields), stacked on a leading axis of length
`n_samples` and, with `thinning > 1`, a second axis of length `thinning`, so
thinning hides no divergent step. Burn-in steps are not reported.

## Controls

- `hmc_sampling(...)`: `n_burnin`, `step_size`, `num_integration_steps`,
  `inverse_mass_matrix`, `thinning`.
- `nuts_sampling(...)`: `step_size` (required: it is not adapted), `n_burnin`,
  `inverse_mass_matrix`, `thinning`.
- `mala_sampling(...)`: `n_burnin`, `step_size`, `thinning`.

The default metric is the identity over the flattened position, whatever the
position's pytree structure.

## When To Use Direct BlackJAX

Use the BlackJAX API directly when you need step-size or mass-matrix
adaptation, another kernel, or the diagnostics of burn-in steps. Use these
functions when burn-in and thinning in one call are enough.
