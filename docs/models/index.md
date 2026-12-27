# Model Implementations

This catalog tracks the live runtime surface shipped under
`artifex.generative_models.models`.

## Family Packages

| Family | Owner package | Representative exports |
| --- | --- | --- |
| VAE | `artifex.generative_models.models.vae` | `VAE`, `BetaVAE`, `ConditionalVAE`, `VQVAE` |
| GAN | `artifex.generative_models.models.gan` | `GAN`, `DCGAN`, `WGAN`, `LSGAN`, `ConditionalGAN`, `CycleGAN` |
| Diffusion | `artifex.generative_models.models.diffusion` | `DiffusionModel`, `DDPMModel`, `ScoreDiffusionModel`, `LDMModel`, `DiTModel`, guidance helpers |
| Flow | `artifex.generative_models.models.flow` | `NormalizingFlow`, `RealNVP`, `Glow`, `MAF`, `IAF`, `NeuralSplineFlow` |
| Energy | `artifex.generative_models.models.energy` | `EBM`, `DeepEBM`, `EnergyBasedModel`, Langevin helpers |
| Autoregressive | `artifex.generative_models.models.autoregressive` | `PixelCNN`, `WaveNet`, `TransformerAutoregressiveModel` |
| Geometric | `artifex.generative_models.models.geometric` | `GraphModel`, `MeshModel`, `PointCloudModel`, `VoxelModel`, protein geometric models |
| Audio | `artifex.generative_models.models.audio` | `WaveNetAudioModel`, `AudioDiffusionModel`, `BaseAudioModel` |

## Diffusion Surface

Use the top-level diffusion package for the supported exported family surface:

```python
from artifex.generative_models.models.diffusion import (
    DDPMModel,
    DiTModel,
    DiffusionModel,
    LDMModel,
    ScoreDiffusionModel,
)
```

Stable Diffusion currently remains a module-local owner rather than a top-level
package export:

```python
from artifex.generative_models.models.diffusion.stable_diffusion import StableDiffusionModel
```

`StableDiffusionModel` is not re-exported from `artifex.generative_models.models.diffusion`.

## Backbones

UNet and cross-attention UNet building blocks live under
`artifex.generative_models.models.backbones`.

```python
from artifex.generative_models.core.configuration import UNetBackboneConfig
import artifex.generative_models.models.backbones.unet as diffusion_unet
```

Use `UNetBackboneConfig` and [Diffusion Backbones](backbones.md)
(`artifex.generative_models.models.backbones.unet` and
`artifex.generative_models.models.backbones.unet_cross_attention`) for retained
UNet building blocks.
