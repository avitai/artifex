# Sampling Tests

Tests of `artifex.generative_models.core.sampling`. BlackJAX is a first-class dependency, so
these tests belong to the normal pytest contract: no marker and no environment variable
selects or skips them.

```bash
# Run the full suite
uv run pytest

# Run this directory only
uv run pytest tests/artifex/generative_models/core/sampling -v --no-cov
```

## Test Files

1. `test_sampling_contract.py`: the keyword key and the scalar log-density target.
2. `test_chain_runs.py`: the chain runner, the transformations, and **statistical validation
   tests**: many independent chains are started from exact draws of the target, and one draw
   per chain is compared with the target's CDF at a stated false-failure rate; planted defects
   must be rejected.
3. `test_sde_runs.py`, `test_milstein.py`: the SDE loop and its two steps.
4. `test_blackjax_samplers.py`, `test_diagnostics.py`: shapes, options and the diagnostic.

Statistical tests state their false-failure rate and are never marked `xfail`.
