# BlackJAX Integration Tests

BlackJAX is a first-class dependency in Artifex. The tests of the sampling functions built
on it are part of the normal pytest surface and run under the same contract as the rest of
the suite: no marker and no environment variable selects or skips them.

## Running The Sampling Tests

```bash
# Run the full suite, sampling tests included
uv run pytest

# Run the sampling tests only
uv run pytest tests/artifex/generative_models/core/sampling -v --no-cov
```

## What They Check

- `test_sampling_contract.py`: every sampling function takes `key=` by keyword and a target
  that returns the scalar log-density of one position.
- `test_chain_runs.py`: the run functions are BlackJAX's runner over BlackJAX's kernels, under
  `jax.jit`, `jax.vmap` and `jax.grad`, and the draws follow the target.
- `test_sde_runs.py` and `test_milstein.py`: the SDE loop, the law of an Euler-Maruyama path
  and the strong order of the Milstein step.
- `test_blackjax_samplers.py`: shapes and options of the HMC, NUTS and MALA run functions.

## Notes

- Statistical tests state their false-failure rate and are never marked `xfail`.
- CI runs these tests in the main unit leg with ordinary pytest commands.
