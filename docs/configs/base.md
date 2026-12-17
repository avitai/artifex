# Base Configs

The base configuration layer is exposed through `artifex.configs`.

## Core Types

- `BaseConfig`: shared frozen-dataclass foundation for named runtime configs
- `ExperimentConfig`: composite config that combines model, training, data, and optional evaluation configs
- `ExperimentTemplateConfig`: typed reference template for retained experiment YAML assets

## Shared Responsibilities

`BaseConfig` provides the shared runtime metadata used by named runtime configs:

- `name`
- `description`
- `tags`
- `metadata`

All typed configs inherit the same dataclass serialization helpers:

- `from_dict()`
- `to_dict()`
- `from_yaml()`
- `to_yaml()`

## Saved Model Configs

Every model config has a `model_type` that names its class, such as `"dcgan"` for `DCGANConfig`. It
is set by the class, not passed to it, and it is saved with the other fields. Where a config may
hold one of several classes, the loader reads this field to choose one:

```python
from artifex.generative_models.core.configuration.flow_config import CouplingNetworkConfig, IAFConfig
from artifex.generative_models.core.configuration.model_creation import (
    materialize_model_creation_config,
)

network = CouplingNetworkConfig(name="coupling", hidden_dims=(64, 64), activation="relu")
config = IAFConfig(name="iaf", coupling_network=network, input_dim=8)

saved = config.to_dict()
assert saved["model_type"] == "iaf"
assert materialize_model_creation_config(saved) == config
```

`ExperimentConfig` loads its `model_cfg` this way. A model config written by hand needs a
`model_type`, and a missing or unknown one raises a `ValueError` that lists the valid names.
Diffusion backbones use `backbone_type` and search distributions use `type` in the same way. A
config loaded through its own class, such as `VAEConfig.from_yaml(...)`, may leave the field out.

## Public Import

```python
from artifex.configs import (
    BaseConfig,
    ExperimentConfig,
    ExperimentTemplateConfig,
)
```

`ExperimentConfig` is a typed runtime object built from already-instantiated
component configs. `ExperimentTemplateConfig` is a typed retained template
document: it uses the same frozen-dataclass serialization helpers, but it is
not a `BaseConfig` and does not carry runtime `name` metadata. Those retained
experiment templates use explicit placeholder roots for output, data, and cache
paths.
