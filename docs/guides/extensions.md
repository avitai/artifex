# Extensions

An extension is a small module that adds one behavior to a model or to its training: a loss term,
a constraint, an auxiliary output, a reaction to a training event. The model and the trainer stay
as they are. Each extension has a typed configuration, with a `name`, a `weight` and an `enabled`
flag, and can be registered so that a configuration asks for it by name.

[Writing an extension](custom-extensions.md) shows how to make your own. The
[reference](../extensions/index.md) lists what ships.

## Choose the kind

| The job | Subclass | Where it goes |
| --- | --- | --- |
| Add a loss term | `LossExtension` | the model, `model.extensions`, read by the family trainer |
| Keep an output inside limits | `BoxConstraintExtension`, `FlatBottomConstraintExtension` | the model, `model.extensions` |
| Add an output to the forward pass | `ModelExtension` | a geometric model, `PointCloudModel(config, extensions=...)` |
| React to epochs, batches or validation | `CallbackExtension` | `Trainer(callbacks=CallbackList([...]))` |
| Keep state that a checkpoint saves | `Extension` | `Trainer(extensions=...)` |

`VAETrainer` and `AutoregressiveTrainer` add the loss of each extension in `model.extensions`. The
diffusion, flow, energy and GAN trainers do not. `EvaluationExtension`, `ModalityExtension` and `AugmentationExtension` are
interfaces that your own code calls, and no trainer calls them.

## Add a loss term

Build the model and its extensions together. The factory assigns them to `model.extensions`, and
the family trainer reads their losses there:

```python
import jax
import optax
from flax import nnx

from artifex.generative_models.core.configuration import (
    BoxConstraintConfig,
    DecoderConfig,
    EncoderConfig,
    VAEConfig,
)
from artifex.generative_models.factory import create_model_with_extensions
from artifex.generative_models.training.trainers import VAETrainer, VAETrainingConfig

config = VAEConfig(
    name="vae",
    encoder=EncoderConfig(
        name="encoder", input_shape=(16,), latent_dim=4, hidden_dims=(32,), activation="relu"
    ),
    decoder=DecoderConfig(
        name="decoder", output_shape=(16,), latent_dim=4, hidden_dims=(32,), activation="relu"
    ),
    encoder_type="dense",
)
bounds = BoxConstraintConfig(
    name="bounds", lower=0.1, upper=0.9, value_key="reconstructed", weight=10.0
)

model, _ = create_model_with_extensions(
    config, extensions_config={"box_constraint": bounds}, rngs=nnx.Rngs(0, sample=1)
)
trainer = VAETrainer(VAETrainingConfig())
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
train_step = nnx.jit(VAETrainer.train_step)

batch = {"data": jax.random.uniform(jax.random.key(0), (8, 16))}
loss, metrics = train_step(trainer, model, optimizer, batch, 0, rng=jax.random.key(1))
metrics["box_constraint"]  # the weighted term, also part of the loss
```

The keys of `extensions_config` are registered names. Each term appears in the metrics under its
key. The compiled step takes the model as an argument, so state that an extension changes during
the step is kept with the model.

The general `Trainer` takes the same objective and adds checkpoints, validation and callbacks:

```python
import tempfile
from pathlib import Path

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.training import Trainer

training_config = TrainingConfig(
    name="run",
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-3),
    checkpoint_dir=Path(tempfile.mkdtemp()),
)
generic = Trainer(model, training_config, rng=jax.random.key(0), loss_fn=trainer.create_loss_fn())
metrics = generic.train_step(batch)
```

## Weigh the term

`weight` multiplies the value of `loss_fn`. A number is constant. A function of the training step,
such as an optax schedule, changes it during training:

```python
import dataclasses

phased = dataclasses.replace(bounds, weight=optax.linear_schedule(0.0, 10.0, 1_000))
```

The schedule runs inside the compiled step, so it uses JAX operations only. A configuration with a
schedule cannot be written to YAML.

## Terms with trained parameters

An optimizer trains the parameters of the model. A term with parameters of its own, such as a
learned weight, is therefore held by the model, and the objective reads it there.
`create_model_with_extensions` assigns every loss and model extension to `model.extensions`. For a
term built by hand, do the same before creating the optimizer:

```python
from artifex.generative_models.core.configuration import ExtensionConfig
from artifex.generative_models.extensions import LossExtension


class LearnedScale(LossExtension):
    def __init__(self, config, *, rngs=None):
        super().__init__(config, rngs=rngs)
        self.scale = nnx.Param(jax.numpy.zeros(()))

    def loss_fn(self, batch, model_outputs):
        error = jax.numpy.mean((model_outputs["reconstructed"] - batch["data"]) ** 2)
        return jax.numpy.exp(-self.scale[...]) * error + self.scale[...]


term = LearnedScale(ExtensionConfig(name="scale"))
model.extensions = nnx.Dict({**model.extensions, "scale": term})
optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
loss, metrics = train_step(trainer, model, optimizer, batch, 0, rng=jax.random.key(1))
```

Only the model holds the term, so the parameter is updated once and saved once, with the model. An
objective that holds a term with a parameter, or any Variable of the model, is refused with an
error that names it: a Variable two arguments of one transform both hold is one that Flax refuses
too.

## Terms with a fixed network

A term can use a pretrained network that stays as it is, for example to compare features. See
[hold a fixed network](custom-extensions.md#hold-a-fixed-network).

## Constraints

A constraint has a penalty and a projection. The penalty moves the model towards the limits during
training and guarantees nothing. `project()` clips an output to the limits. `validate()` measures
how far an output breaks them:

```python
constraint = model.extensions["box_constraint"]
outputs = model(batch["data"], rngs=nnx.Rngs(sample=2))
constraint.validate(outputs)["violation_rate"]
inside = constraint.project(outputs)["reconstructed"]
```

`mask_key` names a mask in the batch, zero at the entries that the loss should skip.

## React to training events

A `CallbackExtension` runs in Python, outside the compiled step:

```python
from artifex.generative_models.core.configuration import CallbackExtensionConfig
from artifex.generative_models.extensions import CallbackExtension
from artifex.generative_models.training.callbacks import CallbackList


class LossHistory(CallbackExtension):
    def on_train_begin(self, trainer):
        self.history = nnx.static([])

    def on_batch_end(self, trainer, batch, logs=None):
        if self.is_due(batch):
            self.history.append(float(logs["loss"]))


history = LossHistory(CallbackExtensionConfig(name="history", frequency=10))
generic = Trainer(
    model,
    training_config,
    rng=jax.random.key(0),
    loss_fn=trainer.create_loss_fn(),
    callbacks=CallbackList([history]),
)
```

Reading a metric with `float()` waits for the device. `frequency` keeps that rare.

## What a checkpoint holds

`Trainer` saves the state of the model, the optimizer and the random key, and, under `extensions`,
the state of everything passed to `Trainer(extensions=...)`. The extensions in `model.extensions` are
saved with the model. State that only the objective holds, such as a running average, is saved
under `extensions` too, in the entry `objective`. A restored run continues with it.

## Examples

- [Writing and registering a loss extension](../examples/generative_models/extensions/custom_loss_extension.md)
- [Keeping an output inside known bounds](../examples/generative_models/extensions/constraint_extension.md)
- [Phasing in a loss term](../examples/generative_models/extensions/scheduled_loss_extension.md)

## Related documentation

- [Extension reference](../extensions/index.md)
- [Extension configurations](../configs/extensions.md)
- [Protein extensions](protein-extensions.md)
- [Factory guide](factory.md)
