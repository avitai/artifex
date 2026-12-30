# Autoregressive Models User Guide

An autoregressive model predicts each element of a sequence from the elements before it. Artifex has three: a transformer for tokens, a PixelCNN for images and a WaveNet for signals. This guide trains a small one of each on synthetic data and generates from it. The blocks run in order as one program.

[Autoregressive Models Explained](../concepts/autoregressive-explained.md) has the theory.

## Quick Start

The data is drawn from a Markov chain with 16 tokens. Four tokens can follow each token, with probabilities 0.6, 0.2, 0.1 and 0.1. The best possible perplexity of such sequences is known, so the result can be judged:

```python
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from artifex.generative_models.core.configuration import OptimizerConfig, TrainingConfig
from artifex.generative_models.core.configuration.autoregressive_config import (
    TransformerConfig,
    TransformerNetworkConfig,
)
from artifex.generative_models.models.autoregressive import TransformerAutoregressiveModel
from artifex.generative_models.training import Trainer
from artifex.generative_models.training.trainers import AutoregressiveTrainer

VOCABULARY = 16
FOLLOWER_PROBABILITIES = np.array([0.6, 0.2, 0.1, 0.1])
FOLLOWERS = np.stack(
    [np.random.default_rng(token).permutation(VOCABULARY)[:4] for token in range(VOCABULARY)]
)


def markov_sequences(n_sequences, length, seed):
    """Draw token sequences in which each token depends on the one before."""
    generator = np.random.default_rng(seed)
    tokens = np.zeros((n_sequences, length), dtype=np.int32)
    tokens[:, 0] = generator.integers(VOCABULARY, size=n_sequences)
    for position in range(1, length):
        choice = generator.choice(4, size=n_sequences, p=FOLLOWER_PROBABILITIES)
        tokens[:, position] = FOLLOWERS[tokens[:, position - 1], choice]
    return tokens


train_data = {"input_ids": markov_sequences(512, 32, seed=100)}
val_data = {"input_ids": markov_sequences(128, 32, seed=101)}

model = TransformerAutoregressiveModel(
    TransformerConfig(
        name="small_transformer",
        vocab_size=VOCABULARY,
        sequence_length=32,
        num_layers=1,
        network=TransformerNetworkConfig(
            name="small_network",
            hidden_dims=(32,),
            activation="gelu",
            embed_dim=32,
            num_heads=2,
            mlp_ratio=2.0,
        ),
    ),
    rngs=nnx.Rngs(0),
)
training_config = TrainingConfig(
    name="transformer_training",
    batch_size=64,
    num_epochs=8,
    optimizer=OptimizerConfig(name="adam", optimizer_type="adam", learning_rate=1e-2),
)
trainer = Trainer(model, training_config, rng=jax.random.key(0), loss_fn=AutoregressiveTrainer().create_loss_fn())
metrics = trainer.train(train_data, num_epochs=8, batch_size=64)

entropy = -np.sum(FOLLOWER_PROBABILITIES * np.log(FOLLOWER_PROBABILITIES))
print(f"perplexity {np.exp(metrics['loss']):.2f}, best possible {np.exp(entropy):.2f}")

samples = model.generate(n_samples=4, max_length=32, rngs=nnx.Rngs(sample=1))
print(samples.shape)  # (4, 32)
```

Perplexity is the exponential of the loss. It is the number of equally likely tokens that would be as hard to predict. A model that knows nothing scores 16 here.

## How the Models Read a Sequence

The logits at position `t` predict the token at `t + 1`. No logits predict the first token, so it has to be given. A generated sequence begins with your prompt, or with `START_TOKEN`, which is 0.

```python
@nnx.jit
def score(model, tokens):
    """Return the logits, log-probabilities and perplexities of a batch."""
    return model(tokens)["logits"], model.log_prob(tokens), model.compute_perplexity(tokens)


tokens = jnp.asarray(val_data["input_ids"][:4])
logits, log_probs, perplexities = score(model, tokens)
print(logits.shape)  # (4, 32, 16)
print(log_probs.shape)  # one log-probability per sequence, given its first token
print(perplexities.shape)  # and one perplexity
```

Reserve token 0 as the start token when you build a vocabulary, and put it in front of every training sequence. The model then learns which tokens begin a sequence.

## Training

`AutoregressiveTrainer` supplies the loss, the average cross-entropy of the next token. Its batches have the tokens under `input_ids`. The generic `Trainer` runs the loop, and the [Training Guide](../training/training-guide.md) covers schedules, callbacks, checkpoints and gradient clipping.

### Padding

Set `pad_token_id` when the sequences have different lengths, to a token that the data does not contain. The model does not see the padding, and the loss leaves it out. Here the padding is one more token of the vocabulary:

```python
from dataclasses import replace

from artifex.generative_models.training.trainers import AutoregressiveTrainingConfig

PAD = VOCABULARY
padding_model = TransformerAutoregressiveModel(
    replace(model.config, vocab_size=VOCABULARY + 1), rngs=nnx.Rngs(0)
)

padded = jnp.where(jnp.arange(32) < 20, tokens, PAD)
objective = AutoregressiveTrainer(AutoregressiveTrainingConfig(pad_token_id=PAD)).create_loss_fn()
loss, metrics = nnx.jit(objective)(padding_model, {"input_ids": padded}, None, 0)
print(int(metrics["num_tokens"]), "tokens count in the loss")  # 4 sequences of 19
```

### Label Smoothing and Scheduled Sampling

In training the model reads the true tokens, and in generation it reads its own. Scheduled sampling replaces some of the true tokens by the model's own during training, with a probability that grows with the step. Label smoothing moves a part of the target probability to the other tokens:

```python
objective = AutoregressiveTrainer(
    AutoregressiveTrainingConfig(
        label_smoothing=0.1,
        scheduled_sampling="linear",
        sampling_warmup_steps=100,
        sampling_decay_steps=1000,
        min_teacher_forcing_prob=0.8,
    )
).create_loss_fn()
loss, metrics = nnx.jit(objective)(model, {"input_ids": tokens}, jax.random.key(0), 200)
print(f"smoothed loss {float(loss):.2f}")
```

Scheduled sampling runs the model twice per step. With label smoothing, the `perplexity` metric is the exponential of the smoothed loss and cannot be compared with a perplexity without it.

## Generation

`generate` runs a compiled loop in inference mode, so you do not have to call `model.eval()` first. The randomness comes from the `sample` stream of `rngs`. Each new token takes one pass over the whole sequence, since the models keep no cache of earlier passes.

### Sampling Options

| Option | Effect |
| --- | --- |
| `temperature` | divides the logits; below 1 favours the likely tokens, above 1 evens them out |
| `top_k` | keeps the `k` most likely tokens |
| `top_p` | keeps the smallest set of tokens whose probability reaches `p` |

The options apply in this order and can be combined. `top_k=1` is greedy decoding:

```python
def share_of_likeliest(samples):
    """How often a token is followed by its most likely follower."""
    samples = np.asarray(samples)
    return np.mean(samples[:, 1:] == FOLLOWERS[samples[:, :-1], 0])


for options in ({}, {"temperature": 0.5}, {"top_k": 2}, {"top_p": 0.7}, {"top_k": 1}):
    samples = model.generate(n_samples=32, max_length=16, rngs=nnx.Rngs(sample=2), **options)
    print(options, f"{share_of_likeliest(samples):.2f}")
```

Without options the share is close to the 0.6 of the data. A lower temperature, `top_k` and `top_p` raise it, and greedy decoding takes the likeliest token nearly always.

### From a Prompt

The output contains the prompt. A prompt with one row is repeated for every sample:

```python
prompt = jnp.array([3, 7, 1])
samples = model.generate(
    n_samples=4, prompt=prompt, max_length=32, temperature=0.8, rngs=nnx.Rngs(sample=3)
)
print(samples[:, :6])
```

`AutoregressiveTrainer.generate` also stops a sequence at an end token. Pass it as `eos_token_id`.

### Beam Search

Beam search looks for sequences with a high probability instead of drawing them. It returns the beams with their log-probabilities, the best one first:

```python
sequences, scores = model.beam_search(prompt=prompt, beam_size=4, max_length=16)
print(sequences[0], float(scores[0]))
```

It suits tasks with one right answer, such as translation. The most likely sequences of an open-ended model tend to repeat themselves.

## PixelCNN for Images

A PixelCNN draws an image value by value, row by row. It takes integer images with values from 0 to 255. These 8x8 images show a bright square:

```python
from artifex.generative_models.core.configuration.autoregressive_config import PixelCNNConfig
from artifex.generative_models.models.autoregressive import PixelCNN


def square_images(n_images, seed):
    """Images with a bright 3x3 square at a random place."""
    corners = np.random.default_rng(seed).integers(0, 6, size=(n_images, 2))
    images = np.zeros((n_images, 8, 8, 1), dtype=np.int32)
    for image, (row, column) in zip(images, corners):
        image[row : row + 3, column : column + 3] = 255
    return images


pixel_model = PixelCNN(
    PixelCNNConfig(
        name="small_pixelcnn",
        image_shape=(8, 8, 1),
        hidden_channels=24,
        num_layers=2,
        num_residual_blocks=1,
    ),
    rngs=nnx.Rngs(0),
)


def pixel_loss(model, batch, rng, step):
    """Cross-entropy of every pixel value."""
    losses = model.loss_fn(batch, model(batch["images"]))
    return losses["total_loss"], {"bits_per_dim": losses["bits_per_dim"]}


pixel_trainer = Trainer(pixel_model, training_config, rng=jax.random.key(0), loss_fn=pixel_loss)
metrics = pixel_trainer.train({"images": square_images(512, seed=0)}, num_epochs=6, batch_size=32)
print(f"{float(metrics['bits_per_dim']):.2f} bits per dimension")

images = pixel_model.generate(n_samples=4, rngs=nnx.Rngs(sample=0))
print(images.shape, images.dtype)  # (4, 8, 8, 1) int32
```

Bits per dimension is the loss in bits. It is 8 for a model that knows nothing, and here the place of the square is the only thing to learn: log2(36) bits for 64 pixels, or 0.08 per dimension.

The model draws one value per pass, so a 28x28 image takes 784 passes.

### Inpainting

`inpaint` keeps the pixels where the mask is 1 and draws the others. A drawn pixel depends only on pixels before it in reading order. Known pixels below or to its right do not influence it:

```python
image = jnp.asarray(square_images(1, seed=5)[0])
mask = jnp.zeros((8, 8)).at[:4].set(1)  # keep the upper half

completed = pixel_model.inpaint(image, mask, n_samples=4, rngs=nnx.Rngs(sample=1))
print(bool(jnp.all(completed[:, :4] == image[:4])))  # True
```

## WaveNet for Signals

A WaveNet predicts each value of a signal from a window of the values before it, through convolutions with growing gaps. It works on tokens, so the signal is rounded to a fixed number of levels first. Mu-law encoding puts more of the levels near zero, where quiet sounds are:

```python
from artifex.generative_models.core.configuration.autoregressive_config import WaveNetConfig
from artifex.generative_models.models.autoregressive import WaveNet

LEVELS = 64


def encode(signal):
    """Turn values in [-1, 1] into mu-law levels."""
    compressed = np.sign(signal) * np.log1p((LEVELS - 1) * np.abs(signal)) / np.log(LEVELS)
    return np.rint((compressed + 1) / 2 * (LEVELS - 1)).astype(np.int32)


def decode(levels):
    """Turn mu-law levels back into values in [-1, 1]."""
    compressed = 2 * np.asarray(levels) / (LEVELS - 1) - 1
    return np.sign(compressed) * (LEVELS ** np.abs(compressed) - 1) / (LEVELS - 1)


phases = np.random.default_rng(0).uniform(0, 2 * np.pi, size=(512, 1))
signals = encode(0.8 * np.sin(2 * np.pi * np.arange(32) / 16 + phases))

wave_model = WaveNet(
    WaveNetConfig(
        name="small_wavenet",
        vocab_size=LEVELS,
        sequence_length=32,
        residual_channels=16,
        skip_channels=16,
        num_blocks=1,
        layers_per_block=4,
    ),
    rngs=nnx.Rngs(0),
)
print("receptive field:", wave_model.compute_receptive_field())

wave_trainer = Trainer(
    wave_model, training_config, rng=jax.random.key(0), loss_fn=AutoregressiveTrainer().create_loss_fn()
)
wave_trainer.train({"input_ids": signals}, num_epochs=6, batch_size=32)

start = jnp.asarray(signals[0, :16])
continued = wave_model.conditional_generate(
    start, n_samples=1, max_new_tokens=16, temperature=0.5, rngs=nnx.Rngs(sample=0)
)
error = np.abs(decode(continued[0]) - decode(signals[0]))
print(f"mean error of the continued sine: {error[16:].mean():.3f}")
```

The receptive field is the number of values that a prediction can depend on. It has to cover the pattern in the data, here one period of 16 values. It doubles with each layer of a block and grows by the same amount with each block. With the default of 3 blocks of 10 layers it is 3071 values, or 0.19 seconds at 16 kHz.

## Choosing a Size

Start with a small model that trains in minutes, and scale it up once the loss falls as you expect. For the transformer, `embed_dim` sets the width and has to be a multiple of `num_heads`, `mlp_ratio` sets the width of the feed-forward layers relative to it, and `num_layers` the depth. This is the size of the smallest GPT-2:

```python
gpt2_small = TransformerConfig(
    name="gpt2_small",
    vocab_size=50257,
    sequence_length=1024,
    num_layers=12,
    dropout_rate=0.1,
    network=TransformerNetworkConfig(
        name="gpt2_small_network",
        hidden_dims=(768,),
        activation="gelu",
        embed_dim=768,
        num_heads=12,
        mlp_ratio=4.0,
        positional_encoding="learned",
    ),
)
```

`positional_encoding` is `"sinusoidal"`, `"learned"`, `"rotary"` or `"none"`.

## Troubleshooting

### The Perplexity Stays High

1. Compare it with the size of the vocabulary. A value close to it means that the model learned nothing. Check the learning rate and the data.
2. Train on one batch until the loss is near its minimum. If that fails, the batch or the model is wrong.
3. Compare the training and validation loss. If only the training loss falls, use more data, dropout or a smaller model.

### The Output Repeats Itself

Draw samples instead of greedy decoding or beam search. Raise `temperature` or `top_p` when the samples still repeat.

### The Output Makes No Sense

Lower the temperature to about 0.7, or set `top_p` to 0.9. If the samples do not improve, look at the validation perplexity first.

### Generation Is Slow

Each token takes a pass over the whole buffer, and the buffer has the length `max_length`. Ask for no more than you need. The loop is compiled for each combination of options and shapes, so keep `n_samples`, `max_length` and the length of the prompt fixed between calls.

## Further Reading

- [Autoregressive Models Explained](../concepts/autoregressive-explained.md): the theory
- [Autoregressive API Reference](../../api/models/autoregressive.md): the classes and their arguments
- [Training Guide](../training/training-guide.md): schedules, callbacks, checkpoints and custom loops
