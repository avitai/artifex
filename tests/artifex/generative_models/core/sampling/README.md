# BlackJAX Tests

This directory contains tests for BlackJAX sampler integration. BlackJAX is a first-class
dependency in Artifex, so these tests belong to the normal pytest contract.

## Running BlackJAX Tests

```bash
# Run the full suite
uv run pytest

# Run only the BlackJAX-marked tests
uv run pytest -m blackjax --no-cov

# Run this module only
uv run pytest tests/artifex/generative_models/core/sampling/test_blackjax_samplers.py -v --no-cov
```

## Test Categories

The BlackJAX tests are organized into categories:

1. **Statistical validation tests** (`test_chain_runs.py`, `test_sde_runs.py`): many independent chains are started from exact draws of the target, and one draw per chain is compared with the target's CDF at a stated false-failure rate; planted defects must be rejected.

2. **API and initialization tests**: These tests verify proper initialization and basic API functionality.

3. **Memory-intensive tests**: Tests for NUTS sampler are memory-intensive and may fail on systems with limited memory.

## Selection

If you need a focused local run that excludes these tests, use standard pytest selection:

```bash
uv run pytest -m "not blackjax" --no-cov
```
