# Versioning

**Module:** `artifex.generative_models.core.configuration.management.versioning`

**Source:** `src/artifex/generative_models/core/configuration/management/versioning.py`

## Overview

A registry is a directory that holds one JSON file per configuration. A version is named
by its date and the hash of its configuration, so the name says which configuration a run
used.

```python
from artifex.configs import ConfigVersionRegistry

registry = ConfigVersionRegistry("./config_registry")
version = registry.register({"model": "vae", "latent_dim": 16}, description="baseline")

print(version.version, version.config_hash)

stored = registry.get_by_version(version.version)
print(stored.config, stored.timestamp)
```

The same registry is available as `artifex config version`, `list` and `get`. See the
[config command reference](../cli/config.md).

## ConfigVersionRegistry

| Method | Returns |
| --- | --- |
| `register(config, description="")` | the stored `ConfigVersion` |
| `get_by_version(version)` | the version with that name |
| `get_by_hash(config_hash)` | the version with that hash, which may be shortened |
| `list_versions()` | all versions, newest first |

A lookup that finds nothing raises `LookupError`. A file that is not JSON, or whose
configuration no longer has the hash it was registered under, raises `ValueError`.

## ConfigVersion

| Attribute | Content |
| --- | --- |
| `config` | the configuration, a dictionary when read from a registry |
| `description` | what the version is for |
| `timestamp` | the time of registration |
| `config_hash` | the hash of the configuration |
| `version` | the date and the hash |

## compute_config_hash

`compute_config_hash(config)` returns eight hexadecimal digits. It leaves out the fields
that say where or when a run happened: `timestamp`, `created_at`, `run_id`, `version_id`,
`config_hash`, `output_dir`, `log_dir`, `checkpoint_path` and `path`.
