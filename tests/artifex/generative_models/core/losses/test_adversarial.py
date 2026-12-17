"""Tests for adversarial loss functions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from substrax.testing.accuracy import assert_forward_error

from artifex.generative_models.core.losses.adversarial import (
    discriminator_loss,
    generator_loss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    least_squares_discriminator_loss,
    least_squares_generator_loss,
    vanilla_discriminator_loss,
    vanilla_generator_loss,
    wasserstein_discriminator_loss,
    wasserstein_generator_loss,
)


@pytest.fixture
def key():
    """Fixture for JAX random key."""
    return jax.random.key(0)


@pytest.fixture
def real_scores():
    """Fixture for real sample scores."""
    return jnp.array([0.9, 0.8, 0.7, 0.6])


@pytest.fixture
def fake_scores():
    """Fixture for fake sample scores."""
    return jnp.array([0.3, 0.2, 0.1, 0.4])


@pytest.fixture
def random_scores(key):
    """Fixture for random scores."""
    return jax.random.uniform(key, (8,))


class TestVanillaGANLoss:
    """Test cases for vanilla GAN loss."""

    # A discriminator that is undecided, one that is nearly sure and one that is certain.
    _LOGITS = np.array([-80.0, -20.0, -1.5, 0.0, 1.5, 20.0, 80.0])

    def _negative_log_sigmoid(self, logits):
        """``-log(sigmoid(logits))`` in float64."""
        return np.logaddexp(0.0, -logits)

    def test_generator_loss_is_the_negative_log_probability_of_the_logits(self):
        """The generator loss is ``-log(sigmoid(D(G(z))))``."""
        logits = self._LOGITS

        loss = vanilla_generator_loss(jnp.asarray(logits, jnp.float32), reduction="none")

        # Relative error of softplus(-x) per relative error of x: |x| at most.
        assert_forward_error(
            loss,
            self._negative_log_sigmoid(logits),
            condition=max(1.0, np.abs(logits).max()),
            what="vanilla generator loss",
        )

    def test_discriminator_loss_is_the_cross_entropy_of_the_logits(self):
        """The discriminator loss is the cross-entropy with real as 1 and generated as 0."""
        real, fake = self._LOGITS, self._LOGITS[::-1]

        loss = vanilla_discriminator_loss(
            jnp.asarray(real, jnp.float32), jnp.asarray(fake, jnp.float32), reduction="none"
        )

        assert_forward_error(
            loss,
            self._negative_log_sigmoid(real) + self._negative_log_sigmoid(-fake),
            condition=max(1.0, np.abs(real).max()),
            what="vanilla discriminator loss",
        )

    @pytest.mark.parametrize("smoothing", [0.1, 0.3])
    def test_label_smoothing_lowers_the_target_of_real_samples(self, smoothing):
        """The loss of a real sample is the cross-entropy against ``1 - smoothing``."""
        real = np.array([-3.0, -0.5, 0.0, 1.0, 4.0])
        fake = np.full_like(real, -1.0)

        loss = vanilla_discriminator_loss(
            jnp.asarray(real, jnp.float32),
            jnp.asarray(fake, jnp.float32),
            label_smoothing=smoothing,
            reduction="none",
        )

        target = 1.0 - smoothing
        assert_forward_error(
            loss,
            target * self._negative_log_sigmoid(real)
            + (1.0 - target) * self._negative_log_sigmoid(-real)
            + self._negative_log_sigmoid(-fake),
            condition=np.abs(real).max(),
            what="smoothed vanilla discriminator loss",
        )

    def test_label_smoothing_stops_the_discriminator_at_the_target(self):
        """The loss of a real sample is least where its probability is ``1 - smoothing``."""
        smoothing = 0.1
        best = np.log((1.0 - smoothing) / smoothing)

        def real_loss(logit):
            return vanilla_discriminator_loss(logit, jnp.zeros(()), label_smoothing=smoothing)

        assert jax.grad(real_loss)(jnp.float32(best - 1.0)) < 0.0
        assert jax.grad(real_loss)(jnp.float32(best + 1.0)) > 0.0

    def test_a_certain_discriminator_still_teaches_the_generator(self):
        """The gradient with respect to a rejected sample's logit tends to -1, not to 0."""
        logits = jnp.array([-20.0, -80.0])

        gradients = jax.grad(lambda x: vanilla_generator_loss(x, reduction="sum"))(logits)

        assert_forward_error(
            gradients,
            -1.0 / (1.0 + np.exp([-20.0, -80.0])),
            condition=1.0,
            what="vanilla generator loss gradient",
        )

    def test_generator_loss(self, fake_scores):
        """Test generator loss computation."""
        # Compute loss
        loss = vanilla_generator_loss(fake_scores)

        # Loss should be scalar and finite
        assert loss.shape == ()
        assert jnp.isfinite(loss)

        # Higher fake scores (closer to 1) should give lower loss
        high_scores = jnp.array([0.9, 0.8, 0.7, 0.6])
        high_loss = vanilla_generator_loss(high_scores)
        assert high_loss < loss

        # Test reduction methods
        loss_none = vanilla_generator_loss(fake_scores, reduction="none")
        assert loss_none.shape == fake_scores.shape
        assert jnp.isclose(loss, jnp.mean(loss_none))

        loss_sum = vanilla_generator_loss(fake_scores, reduction="sum")
        assert jnp.isclose(loss_sum, jnp.sum(loss_none))

        # Test with weights
        weights = jnp.array([0.5, 1.0, 0.8, 0.3])
        weighted_loss = vanilla_generator_loss(fake_scores, weights=weights)
        assert jnp.isfinite(weighted_loss)

    def test_discriminator_loss(self, real_scores, fake_scores):
        """Test discriminator loss computation."""
        # Compute loss
        loss = vanilla_discriminator_loss(real_scores, fake_scores)

        # Loss should be scalar and finite
        assert loss.shape == ()
        assert jnp.isfinite(loss)

        # Better discrimination should give lower loss
        better_real_scores = jnp.array([0.99, 0.98, 0.97, 0.96])
        better_fake_scores = jnp.array([0.01, 0.02, 0.03, 0.04])
        better_loss = vanilla_discriminator_loss(better_real_scores, better_fake_scores)
        assert better_loss < loss

        # Test reduction methods
        loss_none = vanilla_discriminator_loss(real_scores, fake_scores, reduction="none")
        assert loss_none.shape == real_scores.shape
        assert jnp.isclose(loss, jnp.mean(loss_none))

        loss_sum = vanilla_discriminator_loss(real_scores, fake_scores, reduction="sum")
        assert jnp.isclose(loss_sum, jnp.sum(loss_none))

        # Test with weights
        weights = jnp.array([0.5, 1.0, 0.8, 0.3])
        weighted_loss = vanilla_discriminator_loss(real_scores, fake_scores, weights=weights)
        assert jnp.isfinite(weighted_loss)


class TestLeastSquaresGANLoss:
    """Test cases for Least Squares GAN loss."""

    def test_generator_loss(self, fake_scores):
        """Test generator loss computation."""
        # Compute loss
        loss = least_squares_generator_loss(fake_scores)

        # Loss should be scalar and finite
        assert loss.shape == ()
        assert jnp.isfinite(loss)

        # Higher fake scores (closer to 1) should give lower loss
        high_scores = jnp.array([0.9, 0.8, 0.7, 0.6])
        high_loss = least_squares_generator_loss(high_scores)
        assert high_loss < loss

        # Test reduction methods
        loss_none = least_squares_generator_loss(fake_scores, reduction="none")
        assert loss_none.shape == fake_scores.shape
        assert jnp.isclose(loss, jnp.mean(loss_none))

        loss_sum = least_squares_generator_loss(fake_scores, reduction="sum")
        assert jnp.isclose(loss_sum, jnp.sum(loss_none))

        # Test with weights
        weights = jnp.array([0.5, 1.0, 0.8, 0.3])
        weighted_loss = least_squares_generator_loss(fake_scores, weights=weights)
        assert jnp.isfinite(weighted_loss)

        # Test with different target
        target_loss = least_squares_generator_loss(fake_scores, target_real=0.9)
        assert jnp.isfinite(target_loss)

    def test_discriminator_loss(self, real_scores, fake_scores):
        """Test discriminator loss computation."""
        # Compute loss
        loss = least_squares_discriminator_loss(real_scores, fake_scores)

        # Loss should be scalar and finite
        assert loss.shape == ()
        assert jnp.isfinite(loss)

        # Better discrimination should give lower loss
        better_real_scores = jnp.array([0.99, 0.98, 0.97, 0.96])
        better_fake_scores = jnp.array([0.01, 0.02, 0.03, 0.04])
        better_loss = least_squares_discriminator_loss(better_real_scores, better_fake_scores)
        assert better_loss < loss

        # Test reduction methods
        loss_none = least_squares_discriminator_loss(real_scores, fake_scores, reduction="none")
        assert loss_none.shape == real_scores.shape
        assert jnp.isclose(loss, jnp.mean(loss_none))

        loss_sum = least_squares_discriminator_loss(real_scores, fake_scores, reduction="sum")
        assert jnp.isclose(loss_sum, jnp.sum(loss_none))

        # Test with weights
        weights = jnp.array([0.5, 1.0, 0.8, 0.3])
        weighted_loss = least_squares_discriminator_loss(real_scores, fake_scores, weights=weights)
        assert jnp.isfinite(weighted_loss)

        # Test with different targets
        target_loss = least_squares_discriminator_loss(
            real_scores, fake_scores, target_real=0.9, target_fake=0.1
        )
        assert jnp.isfinite(target_loss)


class TestWassersteinGANLoss:
    """Test cases for Wasserstein GAN loss."""

    def test_generator_loss(self, random_scores):
        """Test generator loss computation."""
        # Compute loss
        loss = wasserstein_generator_loss(random_scores)

        # Loss should be scalar and finite
        assert loss.shape == ()
        assert jnp.isfinite(loss)

        # Higher critic scores should give lower generator loss
        high_scores = random_scores + 1.0
        high_loss = wasserstein_generator_loss(high_scores)
        assert high_loss < loss

        # Test reduction methods
        loss_none = wasserstein_generator_loss(random_scores, reduction="none")
        assert loss_none.shape == random_scores.shape
        assert jnp.isclose(loss, jnp.mean(loss_none))

        loss_sum = wasserstein_generator_loss(random_scores, reduction="sum")
        assert jnp.isclose(loss_sum, jnp.sum(loss_none))

        # Test with weights
        weights = jnp.ones_like(random_scores) * 0.5
        weighted_loss = wasserstein_generator_loss(random_scores, weights=weights)
        assert jnp.isfinite(weighted_loss)

    def test_discriminator_loss(self, key):
        """Test discriminator/critic loss computation."""
        # Generate critic scores for real and fake samples
        key1, key2 = jax.random.split(key)
        real_scores = jax.random.normal(key1, (4,))
        # Make fake scores lower
        fake_scores = jax.random.normal(key2, (4,)) - 1.0

        # Compute loss
        loss = wasserstein_discriminator_loss(real_scores, fake_scores)

        # Loss should be scalar and finite
        assert loss.shape == ()
        assert jnp.isfinite(loss)

        # Higher real scores and lower fake scores should give lower loss
        better_real_scores = real_scores + 1.0
        better_fake_scores = fake_scores - 1.0
        better_loss = wasserstein_discriminator_loss(better_real_scores, better_fake_scores)
        assert better_loss < loss

        # Test reduction methods
        loss_none = wasserstein_discriminator_loss(real_scores, fake_scores, reduction="none")
        assert loss_none.shape == real_scores.shape
        assert jnp.isclose(loss, jnp.mean(loss_none))

        loss_sum = wasserstein_discriminator_loss(real_scores, fake_scores, reduction="sum")
        assert jnp.isclose(loss_sum, jnp.sum(loss_none))

        # Test with weights
        weights = jnp.array([0.5, 1.0, 0.8, 0.3])
        weighted_loss = wasserstein_discriminator_loss(real_scores, fake_scores, weights=weights)
        assert jnp.isfinite(weighted_loss)


class TestHingeGANLoss:
    """Test cases for Hinge GAN loss."""

    def test_generator_loss(self, random_scores):
        """Test generator loss computation."""
        # Compute loss
        loss = hinge_generator_loss(random_scores)

        # Loss should be scalar and finite
        assert loss.shape == ()
        assert jnp.isfinite(loss)

        # Higher scores should give lower generator loss
        high_scores = random_scores + 1.0
        high_loss = hinge_generator_loss(high_scores)
        assert high_loss < loss

        # Test reduction methods
        loss_none = hinge_generator_loss(random_scores, reduction="none")
        assert loss_none.shape == random_scores.shape
        assert jnp.isclose(loss, jnp.mean(loss_none))

        loss_sum = hinge_generator_loss(random_scores, reduction="sum")
        assert jnp.isclose(loss_sum, jnp.sum(loss_none))

        # Test with weights
        weights = jnp.ones_like(random_scores) * 0.5
        weighted_loss = hinge_generator_loss(random_scores, weights=weights)
        assert jnp.isfinite(weighted_loss)

    def test_discriminator_loss(self, key):
        """Test discriminator loss computation."""
        # Generate scores for real and fake samples
        key1, key2 = jax.random.split(key)
        real_scores = jax.random.normal(key1, (4,))
        # Make fake scores lower
        fake_scores = jax.random.normal(key2, (4,)) - 1.0

        # Compute loss
        loss = hinge_discriminator_loss(real_scores, fake_scores)

        # Loss should be scalar and finite
        assert loss.shape == ()
        assert jnp.isfinite(loss)

        # Higher real scores and lower fake scores should give lower loss
        better_real_scores = real_scores + 1.0
        better_fake_scores = fake_scores - 1.0
        better_loss = hinge_discriminator_loss(better_real_scores, better_fake_scores)
        assert better_loss < loss

        # Test reduction methods
        loss_none = hinge_discriminator_loss(real_scores, fake_scores, reduction="none")
        assert loss_none.shape == real_scores.shape
        assert jnp.isclose(loss, jnp.mean(loss_none))

        loss_sum = hinge_discriminator_loss(real_scores, fake_scores, reduction="sum")
        assert jnp.isclose(loss_sum, jnp.sum(loss_none))

        # Test with weights
        weights = jnp.array([0.5, 1.0, 0.8, 0.3])
        weighted_loss = hinge_discriminator_loss(real_scores, fake_scores, weights=weights)
        assert jnp.isfinite(weighted_loss)


class TestAdversarialJAXTransformCompatibility:
    """Adversarial losses should stay usable inside JIT-compiled train steps."""

    @pytest.mark.parametrize(
        ("name", "loss_fn"),
        [
            ("vanilla", vanilla_generator_loss),
            ("least_squares", least_squares_generator_loss),
            ("wasserstein", wasserstein_generator_loss),
            ("hinge", hinge_generator_loss),
        ],
    )
    def test_generator_losses_are_jittable_and_differentiable(self, name, loss_fn):
        scores = jnp.array([0.25, 0.45, 0.65, 0.85], dtype=jnp.float32)

        def scalar_loss(values):
            return loss_fn(values, reduction="mean")

        compiled_value = jax.jit(scalar_loss)(scores)
        gradients = jax.grad(scalar_loss)(scores)

        assert name
        assert compiled_value.shape == ()
        assert jnp.isfinite(compiled_value)
        assert gradients.shape == scores.shape
        assert jnp.all(jnp.isfinite(gradients))

    @pytest.mark.parametrize(
        ("name", "loss_fn"),
        [
            ("vanilla", vanilla_discriminator_loss),
            ("least_squares", least_squares_discriminator_loss),
            ("wasserstein", wasserstein_discriminator_loss),
            ("hinge", hinge_discriminator_loss),
        ],
    )
    def test_discriminator_losses_are_jittable_and_differentiable(self, name, loss_fn):
        real = jnp.array([0.75, 0.8, 0.85, 0.9], dtype=jnp.float32)
        fake = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32)

        def scalar_loss(real_scores, fake_scores):
            return loss_fn(real_scores, fake_scores, reduction="mean")

        compiled_value = jax.jit(scalar_loss)(real, fake)
        real_grad, fake_grad = jax.grad(scalar_loss, argnums=(0, 1))(real, fake)

        assert name
        assert compiled_value.shape == ()
        assert jnp.isfinite(compiled_value)
        assert real_grad.shape == real.shape
        assert fake_grad.shape == fake.shape
        assert jnp.all(jnp.isfinite(real_grad))
        assert jnp.all(jnp.isfinite(fake_grad))

    @pytest.mark.parametrize("loss_type", ["vanilla", "least_squares", "wasserstein", "hinge"])
    def test_loss_dispatchers_are_jittable_and_differentiable(self, loss_type):
        real = jnp.array([0.75, 0.8, 0.85, 0.9], dtype=jnp.float32)
        fake = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32)

        def generator_objective(fake_scores):
            return generator_loss(fake_scores, loss_type=loss_type)

        def discriminator_objective(real_scores, fake_scores):
            return discriminator_loss(real_scores, fake_scores, loss_type=loss_type)

        generator_value = jax.jit(generator_objective)(fake)
        discriminator_value = jax.jit(discriminator_objective)(real, fake)
        generator_grad = jax.grad(generator_objective)(fake)
        real_grad, fake_grad = jax.grad(discriminator_objective, argnums=(0, 1))(real, fake)

        assert generator_value.shape == ()
        assert discriminator_value.shape == ()
        assert jnp.isfinite(generator_value)
        assert jnp.isfinite(discriminator_value)
        assert jnp.all(jnp.isfinite(generator_grad))
        assert jnp.all(jnp.isfinite(real_grad))
        assert jnp.all(jnp.isfinite(fake_grad))
