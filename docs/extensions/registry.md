# Registry

**Status:** `Supported runtime extension owner`

**Module:** `artifex.generative_models.extensions.registry`

**Source:** `src/artifex/generative_models/extensions/registry.py`

Finds extensions by name, modality or capability and builds them from their configs.
`register_extension()` takes the extension's config class, and `create_extension(name)` without a
config builds one with its defaults. Further keyword arguments of `create_extension()` go to the
extension's constructor.

## Top-Level Module Exports

- `ExtensionType`
- `ExtensionsRegistry`
- `get_extensions_registry()`

## Class APIs

### `ExtensionsRegistry`

- `register_extension()`
- `get_extensions_for_modality()`
- `get_extensions_by_capability()`
- `get_extensions_by_type()`
- `create_extension()`
- `list_all_extensions()`
- `get_extension_info()`
- `validate_extension_compatibility()`
- `create_extension_pipeline()`
- `search_extensions()`
- `get_available_modalities()`
- `get_available_capabilities()`
- `get_available_extension_types()`
