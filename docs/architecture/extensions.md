# Extensions Architecture

## Overview

The extensions architecture enables modular addition of domain-specific
features. Artifex currently ships registry-backed extension families for
protein, vision, NLP, and audio processing domains alongside domain-agnostic
base constraint and potential-guidance primitives.

Protein remains the reference implementation for the typed bundle workflow, but it is not the only supported shared extension family. `artifex.generative_models.extensions` exports the base classes, and each family is imported from its own subpackage or looked up through `ExtensionsRegistry`.

## Related Documentation

- [Extensions Guide](../extensions/index.md)
- [Registry](../extensions/registry.md)
- [Config Surface](../configs/extensions.md)
