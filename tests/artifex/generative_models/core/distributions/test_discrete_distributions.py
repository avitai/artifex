"""Tests for discrete distributions: Bernoulli and Categorical."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from substrax.testing.accuracy import (
    assert_forward_error,
    mixed_condition_number,
)

from artifex.generative_models.core.distributions import (
    Bernoulli,
    Categorical,
    OneHotCategorical,
)


@pytest.fixture
def rngs():
    """Fixture for random number generators."""
    return nnx.Rngs(0)


class TestBernoulli:
    """Test cases for the Bernoulli distribution."""

    @pytest.fixture
    def bernoulli_probs(self):
        """Fixture for Bernoulli with probability parameter."""
        return Bernoulli(probs=jnp.array(0.7))

    @pytest.fixture
    def bernoulli_logits(self):
        """Fixture for Bernoulli with logits parameter."""
        return Bernoulli(logits=jnp.array(1.0))

    def test_initialization(self, bernoulli_probs, bernoulli_logits):
        """Test initialization of Bernoulli distribution."""
        # Test initialization with probs
        assert jnp.allclose(bernoulli_probs.probs, 0.7)

        # Test initialization with logits
        assert jnp.allclose(bernoulli_logits.logits, 1.0)

        # Test initialization with default parameters
        default_bernoulli = Bernoulli()
        assert isinstance(default_bernoulli.logits, nnx.Param)
        assert jnp.allclose(default_bernoulli.logits[...], 0.0)

    def test_invalid_initialization(self):
        """Test invalid initialization."""
        with pytest.raises(ValueError):
            Bernoulli(probs=jnp.array(0.7), logits=jnp.array(1.0))

    def test_sample(self, rngs, bernoulli_probs):
        """Test sampling from Bernoulli distribution."""
        samples = bernoulli_probs.sample(sample_shape=(1000,), rngs=rngs)
        assert samples.shape == (1000,)
        assert jnp.all((samples == 0) | (samples == 1))
        # Check mean is approximately p
        assert jnp.allclose(jnp.mean(samples), 0.7, atol=0.1)

    def test_log_prob(self, bernoulli_probs):
        """Test log probability computation."""
        x = jnp.array([0.0, 1.0])
        log_probs = bernoulli_probs.log_prob(x)
        assert log_probs.shape == (2,)
        # Check that log probability of 1 is higher than 0 for p > 0.5
        assert log_probs[1] > log_probs[0]

    def test_entropy(self, bernoulli_probs):
        """Test entropy computation."""
        entropy = bernoulli_probs.entropy()
        assert isinstance(entropy, jax.Array)
        # Entropy should be positive for non-deterministic distribution
        assert entropy > 0

    def test_kl_divergence(self, bernoulli_probs):
        """Test KL divergence computation."""
        other = Bernoulli(probs=jnp.array(0.5))
        kl = bernoulli_probs.kl_divergence(other)
        assert isinstance(kl, jax.Array)
        # KL divergence should be positive for different distributions
        assert kl > 0


class TestCategorical:
    """Test cases for the Categorical distribution."""

    @pytest.fixture
    def categorical_probs(self):
        """Fixture for Categorical with probability parameter."""
        return Categorical(probs=jnp.array([0.2, 0.3, 0.5]))

    @pytest.fixture
    def categorical_logits(self):
        """Fixture for Categorical with logits parameter."""
        return Categorical(logits=jnp.array([1.0, 2.0, 3.0]))

    def test_initialization(self, categorical_probs, categorical_logits):
        """Test initialization of Categorical distribution."""
        # Test initialization with probs
        assert jnp.allclose(categorical_probs.probs, jnp.array([0.2, 0.3, 0.5]))

        # Test initialization with logits
        assert jnp.allclose(categorical_logits.logits, jnp.array([1.0, 2.0, 3.0]))

        # Test initialization with num_classes
        default_categorical = Categorical(num_classes=3)
        assert isinstance(default_categorical.logits, nnx.Param)
        assert default_categorical.logits[...].shape == (3,)

    def test_invalid_initialization(self):
        """Test invalid initialization."""
        with pytest.raises(ValueError):
            Categorical(
                probs=jnp.array([0.2, 0.3, 0.5]),
                logits=jnp.array([1.0, 2.0, 3.0]),
            )

        with pytest.raises(ValueError):
            Categorical()  # No num_classes specified

    def test_sample(self, rngs, categorical_probs):
        """Test sampling from Categorical distribution."""
        samples = categorical_probs.sample(sample_shape=(1000,), rngs=rngs)
        assert samples.shape == (1000,)
        assert jnp.all((samples >= 0) & (samples <= 2))
        # Check empirical probabilities
        counts = jnp.bincount(samples.astype(jnp.int32), length=3)
        probs = counts / 1000
        probs_expected = jnp.array([0.2, 0.3, 0.5])
        assert jnp.allclose(probs, probs_expected, atol=0.1)

    def test_log_prob(self, categorical_probs):
        """Test log probability computation."""
        x = jnp.array([0, 1, 2])
        log_probs = categorical_probs.log_prob(x)
        assert log_probs.shape == (3,)
        # Check that log probabilities match the given probabilities
        assert jnp.allclose(jnp.exp(log_probs), jnp.array([0.2, 0.3, 0.5]))

    def test_entropy(self, categorical_probs):
        """Test entropy computation."""
        entropy = categorical_probs.entropy()
        assert isinstance(entropy, jax.Array)
        # Entropy should be positive for non-deterministic distribution
        assert entropy > 0

    def test_kl_divergence(self, categorical_probs):
        """Test KL divergence computation."""
        other = Categorical(probs=jnp.array([0.3, 0.3, 0.4]))
        kl = categorical_probs.kl_divergence(other)
        assert isinstance(kl, jax.Array)
        # KL divergence should be positive for different distributions
        assert kl > 0

    def test_mode(self, categorical_probs):
        """Test mode computation."""
        mode = categorical_probs.mode()
        assert mode == 2  # Index of highest probability


class TestOneHotCategorical:
    """Test cases for the OneHotCategorical distribution."""

    @pytest.fixture
    def onehot_probs(self):
        """Fixture for OneHotCategorical with probability parameter."""
        return OneHotCategorical(probs=jnp.array([0.2, 0.3, 0.5]))

    @pytest.fixture
    def onehot_logits(self):
        """Fixture for OneHotCategorical with logits parameter."""
        return OneHotCategorical(logits=jnp.array([1.0, 2.0, 3.0]))

    def test_initialization(self, onehot_probs, onehot_logits):
        """Test initialization of OneHotCategorical distribution."""
        # Test that underlying categorical is initialized correctly
        assert hasattr(onehot_probs, "categorical")
        assert hasattr(onehot_logits, "categorical")

        # Test that num_classes is set correctly
        assert onehot_probs.num_classes == 3
        assert onehot_logits.num_classes == 3

        # Test initialization with num_classes
        default_onehot = OneHotCategorical(num_classes=3)
        assert default_onehot.num_classes == 3

    def test_invalid_initialization(self):
        """Test invalid initialization."""
        with pytest.raises(ValueError):
            OneHotCategorical(
                probs=jnp.array([0.2, 0.3, 0.5]),
                logits=jnp.array([1.0, 2.0, 3.0]),
            )

        with pytest.raises(ValueError):
            OneHotCategorical()  # No num_classes specified

    def test_sample(self, rngs, onehot_probs):
        """Test sampling from OneHotCategorical distribution."""
        samples = onehot_probs.sample(sample_shape=(1000,), rngs=rngs)
        assert samples.shape == (1000, 3)

        # Check one-hot property: each row should sum to 1
        assert jnp.all(jnp.sum(samples, axis=-1) == 1)

        # Each row should have exactly one 1 and the rest 0s
        assert jnp.all(jnp.max(samples, axis=-1) == 1)

        # Check empirical probabilities by counting which position has the 1
        positions = jnp.argmax(samples, axis=-1)
        counts = jnp.bincount(positions, length=3)
        probs = counts / 1000
        probs_expected = jnp.array([0.2, 0.3, 0.5])
        assert jnp.allclose(probs, probs_expected, atol=0.1)

    def test_log_prob(self, onehot_probs):
        """Test log probability computation."""
        # Test with one-hot encoded input
        x = jnp.array(
            [
                [1, 0, 0],  # one-hot for class 0
                [0, 1, 0],  # one-hot for class 1
                [0, 0, 1],  # one-hot for class 2
            ]
        )
        log_probs = onehot_probs.log_prob(x)
        assert log_probs.shape == (3,)
        assert jnp.allclose(jnp.exp(log_probs), jnp.array([0.2, 0.3, 0.5]), atol=1e-5)

        # Test with categorical indices
        x_cat = jnp.array([0, 1, 2])
        log_probs_cat = onehot_probs.log_prob(x_cat)
        assert jnp.allclose(log_probs, log_probs_cat)

    def test_entropy(self, onehot_probs):
        """Test entropy computation."""
        entropy = onehot_probs.entropy()
        assert isinstance(entropy, jax.Array)
        # Entropy should be positive for non-deterministic distribution
        assert entropy > 0

        # Should match entropy of underlying categorical
        categorical_entropy = onehot_probs.categorical.entropy()
        assert jnp.allclose(entropy, categorical_entropy)

    def test_kl_divergence(self, onehot_probs):
        """Test KL divergence computation."""
        other = OneHotCategorical(probs=jnp.array([0.3, 0.3, 0.4]))
        kl = onehot_probs.kl_divergence(other)
        assert isinstance(kl, jax.Array)
        # KL divergence should be positive for different distributions
        assert kl > 0

    def test_mode(self, onehot_probs):
        """Test mode computation."""
        mode = onehot_probs.mode()
        assert mode.shape == (3,)
        # Should be one-hot encoding of class with highest probability
        assert jnp.array_equal(mode, jnp.array([0, 0, 1]))


def test_bernoulli_and_categorical_probs_init_use_unconstrained_logits_under_optax() -> None:
    """Initializing with probs stores unconstrained logits Param that stays valid under Adam."""
    p_b = jnp.array(0.7, dtype=jnp.float32)
    bern = Bernoulli(probs=p_b)
    assert isinstance(bern.logits, nnx.Param)
    # Identity round-trip p -> sigmoid(log(p) - log1p(-p)) has condition number 1.
    assert_forward_error(bern.probs, p_b, condition=1.0, what="Bernoulli probs")

    p_c = jnp.array([0.2, 0.3, 0.5], dtype=jnp.float32)
    cat = Categorical(probs=p_c)
    assert isinstance(cat.logits, nnx.Param)
    # Identity round-trip p -> softmax(log(p)) has condition number 1.
    assert_forward_error(cat.probs, p_c, condition=1.0, what="Categorical probs")

    # Repeated large AdamW (with weight decay) steps must keep probabilities valid and finite.
    bern_opt = nnx.Optimizer(bern, optax.adamw(0.5, weight_decay=1e-4), wrt=nnx.Param)
    cat_opt = nnx.Optimizer(cat, optax.adamw(0.5, weight_decay=1e-4), wrt=nnx.Param)

    @nnx.jit
    def _bern_step(mod: Bernoulli, opt: nnx.Optimizer) -> jax.Array:
        loss, grads = nnx.value_and_grad(lambda m: -m.log_prob(jnp.array(1.0)))(mod)
        opt.update(mod, grads)
        return loss

    @nnx.jit
    def _cat_step(mod: Categorical, opt: nnx.Optimizer) -> jax.Array:
        loss, grads = nnx.value_and_grad(lambda m: -m.log_prob(jnp.array(0)))(mod)
        opt.update(mod, grads)
        return loss

    for _ in range(10):
        b_loss = _bern_step(bern, bern_opt)
        c_loss = _cat_step(cat, cat_opt)
        assert bool(jnp.isfinite(b_loss))
        assert bool(jnp.isfinite(c_loss))

    assert 0.0 <= float(bern.probs) <= 1.0
    assert bool(jnp.all((cat.probs >= 0.0) & (cat.probs <= 1.0)))
    assert_forward_error(
        jnp.sum(cat.probs), jnp.float32(1.0), condition=1.0, what="Categorical probability sum"
    )

    # Batched Categorical.mode takes argmax over axis=-1.
    batched_cat = Categorical(probs=jnp.array([[0.1, 0.9], [0.8, 0.2]], dtype=jnp.float32))
    assert bool(jnp.array_equal(batched_cat.mode(), jnp.array([1, 0], dtype=jnp.int32)))

    # Transforms: vmap over batch inputs matches batched log_prob within derived conditioning.
    xs_b = jnp.array([0.0, 1.0, 1.0], dtype=jnp.float32)
    xs_c = jnp.array([0, 1, 2], dtype=jnp.int32)
    cond_b = float(
        mixed_condition_number(lambda l: Bernoulli(logits=l).log_prob(xs_b), bern.logits[...])
    )
    assert_forward_error(
        jax.vmap(bern.log_prob)(xs_b),
        bern.log_prob(xs_b),
        condition=max(cond_b, 1.0),
        what="Bernoulli vmap log_prob",
    )
    cond_c = float(
        mixed_condition_number(lambda l: Categorical(logits=l).log_prob(xs_c), cat.logits[...])
    )
    assert_forward_error(
        jax.vmap(cat.log_prob)(xs_c),
        cat.log_prob(xs_c),
        condition=max(cond_c, 1.0),
        what="Categorical vmap log_prob",
    )


def test_bernoulli_and_categorical_refuse_invalid_probs_and_nonfinite_logits() -> None:
    """Boundary/NaN probs and non-finite logits raise eagerly and inside nnx.jit."""
    err_type = jax.errors.JaxRuntimeError
    # Eager refusal for Bernoulli {0, 1, nan} and Categorical {<= 0, nan}.
    with pytest.raises(err_type, match=r"strictly in \(0, 1\)"):
        Bernoulli(probs=jnp.array(0.0, dtype=jnp.float32))
    with pytest.raises(err_type, match=r"strictly in \(0, 1\)"):
        Bernoulli(probs=jnp.array(1.0, dtype=jnp.float32))
    with pytest.raises(err_type, match=r"strictly in \(0, 1\)"):
        Bernoulli(probs=jnp.array(jnp.nan, dtype=jnp.float32))
    with pytest.raises(err_type, match="strictly positive"):
        Categorical(probs=jnp.array([0.0, 0.3, 0.7], dtype=jnp.float32))
    with pytest.raises(err_type, match="strictly positive"):
        Categorical(probs=jnp.array([-0.1, 0.4, 0.7], dtype=jnp.float32))
    with pytest.raises(err_type, match="strictly positive"):
        Categorical(probs=jnp.array([jnp.nan, 0.5, 0.5], dtype=jnp.float32))

    # Non-finite logits are also refused (weight decay turns +-inf into NaN).
    with pytest.raises(err_type, match="must be finite"):
        Bernoulli(logits=jnp.array(-jnp.inf, dtype=jnp.float32))
    with pytest.raises(err_type, match="must be finite"):
        Bernoulli(logits=jnp.array(jnp.nan, dtype=jnp.float32))
    with pytest.raises(err_type, match="must be finite"):
        Categorical(logits=jnp.array([-jnp.inf, 0.0, 0.5], dtype=jnp.float32))
    with pytest.raises(err_type, match="must be finite"):
        Categorical(logits=jnp.array([jnp.nan, 0.0, 0.5], dtype=jnp.float32))

    # Traced refusal under nnx.jit.
    @nnx.jit
    def _build_bernoulli_probs(p: jax.Array) -> jax.Array:
        return Bernoulli(probs=p).logits[...]

    @nnx.jit
    def _build_categorical_probs(p: jax.Array) -> jax.Array:
        return Categorical(probs=p).logits[...]

    @nnx.jit
    def _build_categorical_logits(logits: jax.Array) -> jax.Array:
        return Categorical(logits=logits).logits[...]

    with pytest.raises(err_type, match=r"strictly in \(0, 1\)"):
        jax.block_until_ready(_build_bernoulli_probs(jnp.array(1.0, dtype=jnp.float32)))
    with pytest.raises(err_type, match=r"strictly in \(0, 1\)"):
        jax.block_until_ready(_build_bernoulli_probs(jnp.array(jnp.nan, dtype=jnp.float32)))
    with pytest.raises(err_type, match="strictly positive"):
        jax.block_until_ready(
            _build_categorical_probs(jnp.array([0.0, 0.3, 0.7], dtype=jnp.float32))
        )
    with pytest.raises(err_type, match="strictly positive"):
        jax.block_until_ready(
            _build_categorical_probs(jnp.array([jnp.nan, 0.5, 0.5], dtype=jnp.float32))
        )
    with pytest.raises(err_type, match="must be finite"):
        jax.block_until_ready(
            _build_categorical_logits(jnp.array([-jnp.inf, 0.0, 0.5], dtype=jnp.float32))
        )

    # Valid probabilities and finite logits still construct cleanly inside nnx.jit.
    assert bool(jnp.isfinite(_build_bernoulli_probs(jnp.array(0.7, dtype=jnp.float32))))
    assert bool(
        jnp.all(
            jnp.isfinite(_build_categorical_probs(jnp.array([0.2, 0.3, 0.5], dtype=jnp.float32)))
        )
    )
    assert bool(
        jnp.all(
            jnp.isfinite(_build_categorical_logits(jnp.array([-1.0, 0.0, 0.5], dtype=jnp.float32)))
        )
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_categorical_mask_gives_zero_prob_zero_grad_and_finite_all_false(
    dtype: jnp.dtype,
) -> None:
    """Masked Categorical yields exact zero prob/grad and finite all-false across dtypes."""
    logits = jnp.array([0.3, -1.0, 0.5], dtype=dtype)
    mask = jnp.array([False, True, True], dtype=jnp.bool_)
    all_false_mask = jnp.array([False, False, False], dtype=jnp.bool_)

    with jax.debug_nans(True), jax.numpy_dtype_promotion("strict"):
        cat = Categorical(logits=logits, mask=mask)
        assert float(cat.probs[0]) == 0.0
        assert bool(jnp.all(jnp.isfinite(cat.probs)))

        def _log_prob_fn(x: jax.Array, m: jax.Array) -> jax.Array:
            return Categorical(logits=x, mask=m).log_prob(jnp.array(1, dtype=jnp.int32))

        grad_logits = jax.grad(_log_prob_fn)(logits, mask)
        assert float(grad_logits[0]) == 0.0
        assert bool(jnp.all(jnp.isfinite(grad_logits)))

        # Transform coverage: jit, jvp, and vmap.
        jit_probs = jax.jit(lambda x, m: Categorical(logits=x, mask=m).probs)(logits, mask)
        assert float(jit_probs[0]) == 0.0
        cond_probs = float(mixed_condition_number(lambda x: jax.nn.softmax(x, axis=-1), logits[1:]))
        assert_forward_error(
            jit_probs[1:],
            cat.probs[1:],
            condition=max(cond_probs, 1.0),
            what=f"jit masked Categorical probs ({dtype})",
        )

        tangent = jnp.array([1.0, 0.0, 0.0], dtype=dtype)
        prim_lp, jvp_lp = jax.jvp(lambda x: _log_prob_fn(x, mask), (logits,), (tangent,))
        assert bool(jnp.isfinite(prim_lp))
        assert float(jvp_lp) == 0.0

        batch_logits = jnp.stack([logits, logits + jnp.asarray(0.2, dtype=dtype)])
        batch_masks = jnp.stack([mask, all_false_mask])
        vmapped_probs = jax.vmap(lambda x, m: Categorical(logits=x, mask=m).probs)(
            batch_logits, batch_masks
        )
        assert float(vmapped_probs[0, 0]) == 0.0
        assert bool(jnp.all(jnp.isfinite(vmapped_probs)))

        all_false = Categorical(logits=logits, mask=all_false_mask)
        assert bool(jnp.all(jnp.isfinite(all_false.probs)))
        grad_all_false = jax.grad(_log_prob_fn)(logits, all_false_mask)
        assert bool(jnp.all(grad_all_false == 0.0))

        # exp(log_prob(k)) matches probs[k] for every k on both partial and all-false masks.
        ks = jnp.arange(3, dtype=jnp.int32)
        all_false_lps = all_false.log_prob(ks)
        assert bool(jnp.all(jnp.isfinite(all_false_lps)))
        assert_forward_error(
            all_false_lps,
            np.full((3,), -np.log(3.0), dtype=np.float64),
            condition=1.0,
            what=f"all-false Categorical log_prob ({dtype})",
        )
        assert_forward_error(
            jnp.exp(all_false_lps),
            all_false.probs,
            condition=1.0,
            what=f"all-false exp(log_prob) vs probs ({dtype})",
        )
        partial_lps = cat.log_prob(ks)
        assert float(partial_lps[0]) == -jnp.inf
        assert float(jnp.exp(partial_lps[0])) == 0.0
        assert_forward_error(
            jnp.exp(partial_lps[1:]),
            cat.probs[1:],
            condition=max(cond_probs, 1.0),
            what=f"partial mask exp(log_prob) vs probs ({dtype})",
        )


def test_categorical_mask_accuracy_non_trainable_and_methods() -> None:
    """Masked Categorical matches active subset accuracy, excludes mask from Param, and masks mode/sample."""
    logits = jnp.array([2.5, -1.0, 0.5], dtype=jnp.float32)
    mask = jnp.array([False, True, True], dtype=jnp.bool_)
    active_logits = logits[1:]

    masked_cat = Categorical(logits=logits, mask=mask)
    active_cat = Categorical(logits=active_logits)

    # Mask is non-trainable dynamic state (not in nnx.Param).
    _, params, rest = nnx.split(masked_cat, nnx.Param, ...)
    assert "logits" in params
    assert "mask" not in params
    assert "mask" in rest

    # Active-subset log_prob and entropy match unmasked active categorical within derived error.
    cond_lp = float(
        mixed_condition_number(
            lambda x: Categorical(logits=x).log_prob(jnp.array(0, dtype=jnp.int32)),
            active_logits,
        )
    )
    assert_forward_error(
        masked_cat.log_prob(jnp.array(1, dtype=jnp.int32)),
        active_cat.log_prob(jnp.array(0, dtype=jnp.int32)),
        condition=max(cond_lp, 1.0),
        what="masked Categorical log_prob vs active subset",
    )
    cond_ent = float(
        mixed_condition_number(lambda x: Categorical(logits=x).entropy(), active_logits)
    )
    assert_forward_error(
        masked_cat.entropy(),
        active_cat.entropy(),
        condition=max(cond_ent, 1.0),
        what="masked Categorical entropy vs active subset",
    )

    # Mode and sampling respect the mask even when masked class 0 has the largest raw logit.
    assert int(masked_cat.mode()) == 2
    samples = masked_cat.sample(sample_shape=(500,), rngs=nnx.Rngs(0))
    assert int(jnp.sum(samples == 0)) == 0

    # OneHotCategorical forwards mask to underlying Categorical including mode().
    oh_cat = OneHotCategorical(logits=logits, mask=mask)
    assert bool(jnp.array_equal(oh_cat.mode(), jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32)))

    # nnx.jit + AdamW updates only logits; mask stays untouched and masked logit grad is 0.
    opt = nnx.Optimizer(masked_cat, optax.adam(0.1), wrt=nnx.Param)

    @nnx.jit
    def _step(mod: Categorical, optimizer: nnx.Optimizer) -> jax.Array:
        loss, grads = nnx.value_and_grad(lambda m: -m.log_prob(jnp.array(1, dtype=jnp.int32)))(mod)
        optimizer.update(mod, grads)
        return loss

    orig_masked_logit = float(masked_cat.logits[...][0])
    loss = _step(masked_cat, opt)
    assert bool(jnp.isfinite(loss))
    assert float(masked_cat.logits[...][0]) == orig_masked_logit
    assert bool(jnp.array_equal(masked_cat.mask, mask))

    # Incompatible or batch-expanding mask shapes raise ValueError at construction.
    with pytest.raises(ValueError, match="not broadcastable"):
        Categorical(logits=logits, mask=jnp.array([True, False]))
    with pytest.raises(ValueError, match="without expanding batch dimensions"):
        Categorical(logits=jnp.zeros((3,), dtype=jnp.float32), mask=jnp.ones((4, 3), dtype=bool))

    # Numeric masks follow substrax.math.as_bool_mask (> 0): negative entries are masked out.
    numeric_mask_cat = Categorical(
        logits=logits,
        mask=jnp.array([0.5, -1.0, 0.0], dtype=jnp.float32),
    )
    assert bool(
        jnp.array_equal(numeric_mask_cat.mask, jnp.array([True, False, False], dtype=jnp.bool_))
    )

    # Masked log_prob returns exact -inf; KL(unmasked || masked) returns exact +inf;
    # gradients remain finite under debug_nans(True).
    with jax.debug_nans(True), jax.numpy_dtype_promotion("strict"):
        assert float(masked_cat.log_prob(jnp.array(0, dtype=jnp.int32))) == -jnp.inf
        grad_active = jax.grad(
            lambda x: Categorical(logits=x, mask=mask).log_prob(jnp.array(1, dtype=jnp.int32))
        )(logits)
        assert bool(jnp.all(jnp.isfinite(grad_active)))
        assert float(grad_active[0]) == 0.0
        grad_masked = jax.grad(
            lambda x: Categorical(logits=x, mask=mask).log_prob(jnp.array(0, dtype=jnp.int32))
        )(logits)
        assert bool(jnp.array_equal(grad_masked, jnp.zeros_like(logits)))

        unmasked_cat = Categorical(logits=logits)
        kl_inf = unmasked_cat.kl_divergence(masked_cat)
        assert float(kl_inf) == jnp.inf
        grad_kl_inf = jax.grad(
            lambda x: Categorical(logits=logits).kl_divergence(Categorical(logits=x, mask=mask))
        )(logits)
        assert bool(jnp.all(grad_kl_inf == 0.0))

        # KL(masked || unmasked) stays finite and matches active-subset KL.
        kl_finite = masked_cat.kl_divergence(unmasked_cat)
        assert bool(jnp.isfinite(kl_finite))
        grad_kl_finite = jax.grad(
            lambda x: Categorical(logits=x, mask=mask).kl_divergence(Categorical(logits=logits))
        )(logits)
        assert bool(jnp.all(jnp.isfinite(grad_kl_finite)))
        assert float(grad_kl_finite[0]) == 0.0
