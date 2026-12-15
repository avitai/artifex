# Neural Spline

**Module:** `generative_models.models.flow.neural_spline`

**Source:** `generative_models/models/flow/neural_spline.py`

## Overview

Neural Spline Flows implementation.

Based on the paper:
"Neural Spline Flows" by Durkan et al. (2019)
<https://arxiv.org/abs/1906.04032>

The coupling layers transform their inputs with the monotone rational-quadratic
spline of `distrax.RationalQuadraticSpline`. Its boundary slopes are fixed at
one, so the spline joins the identity map used outside
`[-tail_bound, tail_bound]` with a continuous derivative.

`NeuralSplineFlow` stacks the coupling layers in `flow_layers`. Its `forward`,
`inverse`, `log_prob`, `sample` and `generate` methods are those of
[`NormalizingFlow`](base.md).

## Classes

### NeuralSplineFlow

```python
class NeuralSplineFlow
```

### SplineCouplingLayer

```python
class SplineCouplingLayer
```

## Functions

### **init**

```python
def __init__()
```

### **init**

```python
def __init__()
```

### forward

```python
def forward()
```

### inverse

```python
def inverse()
```

## Module Statistics

- **Classes:** 2
- **Functions:** 4
- **Imports:** 6
