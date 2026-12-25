# CelebA

**Module:** `benchmarks.datasets.celeba`

**Source:** `benchmarks/datasets/celeba.py`

`CelebADataset` holds face images and the binary attributes that the disentanglement metrics use
as ground-truth factors.

## Load it from the Hugging Face Hub

```python
from artifex.benchmarks.datasets.celeba_hub import load_celeba

dataset = load_celeba("valid", num_samples=1000, image_size=128, seed=0)
batch = dataset.get_batch(batch_size=32, start_idx=0)
batch["images"].shape      # (32, 128, 128, 3), values in [0, 1]
batch["attributes"].shape  # (32, 9), one column per name in dataset.attribute_names
```

`load_celeba` needs the `benchmarks` extra. It draws `num_samples` images uniformly from a split
(`"train"`, `"valid"` or `"test"`) of `flwrlabs/celeba` at a pinned revision, and the same `seed`
draws the same images. The rows of a split are grouped by person, so its first rows would show few
people. The first call downloads the files of that split, about 1.2 GB for `"valid"` or `"test"`
and 9.4 GB for `"train"`, into the Hugging Face cache.

## Use your own arrays

`CelebADataset(images, attributes, attribute_names)` takes the arrays directly.
`CelebADataset.from_columns(columns, image_size)` takes 8-bit RGB images and one column for each
attribute, resizes the images and keeps the attributes in `EVALUATED_ATTRIBUTES`.
