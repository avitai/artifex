# Timeseries Base

**Status:** `Supported family-scoped modality owner`

**Scope:** `Timeseries helper owner`

**Module:** `artifex.generative_models.modalities.timeseries.base`

**Source:** `src/artifex/generative_models/modalities/timeseries/base.py`

Typed-config base helpers for the timeseries modality package.

## Top-Level Module Exports

- `TimeseriesRepresentation`
- `DecompositionMethod`
- `TimeseriesModalityConfig`
- `TimeseriesModality`

## Class APIs

### `TimeseriesModality`

- `get_extensions()`
- `preprocess()`
- `postprocess()`
- `validate_data()`

## Models for time series

`create_model` builds the model from its config, and no adapter is needed. These settings cover
what a sequence over time usually asks of a model:

| Need | Setting |
| --- | --- |
| Order of the steps | `TransformerNetworkConfig(positional_encoding="sinusoidal")`, or `"learned"` or `"rotary"` |
| Predictions from earlier steps only | built into `TransformerAutoregressiveModel` and `WaveNet` |
| Phasing in the KL term of a VAE | `VAETrainingConfig(kl_annealing=...)` |
| Gradient clipping | the optimizer config of the training config |
