"""Tests for the tabular modality implementation."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from calibrax.metrics.functional.divergence import kolmogorov_smirnov_distance
from datarax.core.index_words import to_words
from datarax.sources import MemorySource
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.modalities.tabular import (
    CategoricalEncoder,
    compute_feature_statistics,
    compute_tabular_metrics,
    create_simple_tabular_dataset,
    create_synthetic_tabular_dataset,
    generate_synthetic_tabular_data,
    NumericalProcessor,
    TabularEvaluationSuite,
    TabularModality,
    TabularModalityConfig,
    TabularProcessor,
)
from artifex.generative_models.modalities.tabular.base import ColumnType


@pytest.fixture
def rngs():
    """Standard fixture for rngs."""
    return nnx.Rngs(42)


@pytest.fixture
def simple_config():
    """Create a simple tabular configuration for testing."""
    return TabularModalityConfig(
        num_features=5,
        numerical_features=("age", "income"),
        categorical_features=("category",),
        ordinal_features=("education",),
        binary_features=("is_member",),
        categorical_vocab_sizes={"category": 4},
        ordinal_orders={"education": ("high_school", "bachelor", "master", "phd")},
        normalization_type="standard",
        handle_missing="impute",
        max_categorical_cardinality=10,
    )


@pytest.fixture
def sample_tabular_data():
    """Create sample tabular data for testing."""
    return {
        "age": jnp.array([25.0, 30.0, 35.0, 40.0, 45.0]),
        "income": jnp.array([50000.0, 60000.0, 70000.0, 80000.0, 90000.0]),
        "category": jnp.array([0, 1, 2, 3, 0]),
        "education": jnp.array([0, 1, 2, 3, 2]),
        "is_member": jnp.array([0, 1, 1, 0, 1]),
    }


class TestTabularModalityConfig:
    """Test TabularModalityConfig."""

    def test_config_initialization(self, simple_config):
        """Test basic configuration initialization."""
        assert simple_config.num_features == 5
        assert simple_config.numerical_features == ("age", "income")
        assert simple_config.categorical_features == ("category",)
        assert simple_config.ordinal_features == ("education",)
        assert simple_config.binary_features == ("is_member",)

    def test_config_is_frozen_and_supports_from_dict(self):
        """Tabular runtime config should use the frozen typed config standard."""
        config = TabularModalityConfig.from_dict(
            {
                "name": "tabular_runtime",
                "num_features": 2,
                "numerical_features": ["age"],
                "binary_features": ["member"],
            }
        )

        assert config.numerical_features == ("age",)
        assert config.binary_features == ("member",)

        with pytest.raises(dataclasses.FrozenInstanceError):
            config.num_features = 3

    def test_config_validation(self):
        """Test configuration validation."""
        # Valid configuration should pass
        config = TabularModalityConfig(
            num_features=3,
            numerical_features=("num1",),
            categorical_features=("cat1",),
            binary_features=("bin1",),
            categorical_vocab_sizes={"cat1": 5},
        )
        validated = config.validate_feature_consistency()
        assert validated.num_features == 3

    def test_config_validation_duplicate_features(self):
        """Test validation fails with duplicate feature names."""
        with pytest.raises(ValueError, match="Feature names must be unique"):
            config = TabularModalityConfig(
                num_features=2,
                numerical_features=("feature1",),
                categorical_features=("feature1",),  # Duplicate name
                categorical_vocab_sizes={"feature1": 5},
            )
            config.validate_feature_consistency()

    def test_config_validation_feature_count_mismatch(self):
        """Test validation fails when feature count doesn't match."""
        with pytest.raises(ValueError, match="doesn't match num_features"):
            config = TabularModalityConfig(
                num_features=5,  # Claims 5 features
                numerical_features=("num1",),
                categorical_features=("cat1",),  # Only 2 features total
                categorical_vocab_sizes={"cat1": 5},
            )
            config.validate_feature_consistency()

    def test_config_validation_missing_vocab_size(self):
        """Test validation fails when categorical vocab size is missing."""
        with pytest.raises(ValueError, match="Missing vocab size"):
            config = TabularModalityConfig(
                num_features=1,
                categorical_features=("cat1",),
                categorical_vocab_sizes={},  # Missing vocab size
            )
            config.validate_feature_consistency()

    def test_config_validation_missing_ordinal_order(self):
        """Test validation fails when ordinal order is missing."""
        with pytest.raises(ValueError, match="Missing order information"):
            config = TabularModalityConfig(
                num_features=1,
                ordinal_features=("ord1",),
                ordinal_orders={},  # Missing order
            )
            config.validate_feature_consistency()


class TestTabularModality:
    """Test TabularModality."""

    def test_modality_initialization(self, simple_config, rngs):
        """Test tabular modality initialization."""
        modality = TabularModality(config=simple_config, rngs=rngs)
        assert modality.config.num_features == 5

    def test_modality_requires_typed_config(self, rngs):
        """The retained public constructor should require TabularModalityConfig."""
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            TabularModality(
                categorical_columns=("category",),
                continuous_columns=("age",),
                rngs=rngs,
            )

    def test_get_feature_info(self, simple_config, rngs):
        """Test getting feature information."""
        modality = TabularModality(config=simple_config, rngs=rngs)
        feature_info = modality.get_feature_info()

        # Check numerical features
        assert feature_info["age"]["type"] == ColumnType.NUMERICAL
        assert feature_info["age"]["encoding_dim"] == 1

        # Check categorical features
        assert feature_info["category"]["type"] == ColumnType.CATEGORICAL
        assert feature_info["category"]["encoding_dim"] == 4  # vocab_size

        # Check ordinal features
        assert feature_info["education"]["type"] == ColumnType.ORDINAL
        assert feature_info["education"]["encoding_dim"] == 1

        # Check binary features
        assert feature_info["is_member"]["type"] == ColumnType.BINARY
        assert feature_info["is_member"]["encoding_dim"] == 1

    def test_get_total_encoding_dim(self, simple_config, rngs):
        """Test getting total encoding dimension."""
        modality = TabularModality(config=simple_config, rngs=rngs)
        total_dim = modality.get_total_encoding_dim()
        # 2 numerical + 4 categorical + 1 ordinal + 1 binary = 8
        assert total_dim == 8

    def test_validate_input_valid(self, simple_config, sample_tabular_data, rngs):
        """Test input validation with valid data."""
        modality = TabularModality(config=simple_config, rngs=rngs)
        # Should not raise an exception
        modality.validate_input(sample_tabular_data)

    def test_validate_input_missing_features(self, simple_config, rngs):
        """Test input validation with missing features."""
        modality = TabularModality(config=simple_config, rngs=rngs)
        incomplete_data = {
            "age": jnp.array([25.0, 30.0]),
            # Missing other features
        }
        with pytest.raises(ValueError, match="Feature mismatch"):
            modality.validate_input(incomplete_data)

    def test_validate_input_categorical_out_of_range(self, simple_config, rngs):
        """Test input validation with categorical values out of range."""
        modality = TabularModality(config=simple_config, rngs=rngs)
        invalid_data = {
            "age": jnp.array([25.0, 30.0]),
            "income": jnp.array([50000.0, 60000.0]),
            "category": jnp.array([5, 1]),  # 5 is out of range (vocab_size=4)
            "education": jnp.array([0, 1]),
            "is_member": jnp.array([0, 1]),
        }
        with pytest.raises(ValueError, match="values must be in"):
            modality.validate_input(invalid_data)

    def test_validate_input_binary_invalid_values(self, simple_config, rngs):
        """Test input validation with invalid binary values."""
        modality = TabularModality(config=simple_config, rngs=rngs)
        invalid_data = {
            "age": jnp.array([25.0, 30.0]),
            "income": jnp.array([50000.0, 60000.0]),
            "category": jnp.array([0, 1]),
            "education": jnp.array([0, 1]),
            "is_member": jnp.array([2, 1]),  # 2 is invalid for binary
        }
        with pytest.raises(ValueError, match="must contain only 0 and 1"):
            modality.validate_input(invalid_data)


class TestNumericalProcessor:
    """Test NumericalProcessor."""

    def test_processor_initialization(self, rngs):
        """Test numerical processor initialization."""
        processor = NumericalProcessor(
            features=["feature1", "feature2"],
            normalization_type="standard",
            rngs=rngs,
        )
        assert processor.features == ["feature1", "feature2"]
        assert processor.normalization_type == "standard"
        assert not processor._fitted

    def test_fit_and_transform_standard(self, rngs):
        """Test fit and transform with standard normalization."""
        processor = NumericalProcessor(
            features=["age", "income"],
            normalization_type="standard",
            rngs=rngs,
        )

        data = {
            "age": jnp.array([20.0, 30.0, 40.0, 50.0]),
            "income": jnp.array([40000.0, 50000.0, 60000.0, 70000.0]),
        }

        processor.fit(data)
        assert processor._fitted
        assert processor.mean is not None
        assert processor.std is not None

        transformed = processor.transform(data)
        assert transformed.shape == (4, 2)

        # Check that transformed data has approximately zero mean and unit std
        assert jnp.allclose(jnp.mean(transformed, axis=0), 0.0, atol=1e-6)
        assert jnp.allclose(jnp.std(transformed, axis=0), 1.0, atol=1e-6)

    def test_fit_and_transform_minmax(self, rngs):
        """Test fit and transform with minmax normalization."""
        processor = NumericalProcessor(
            features=["age"],
            normalization_type="minmax",
            rngs=rngs,
        )

        data = {"age": jnp.array([20.0, 30.0, 40.0, 50.0])}

        processor.fit(data)
        transformed = processor.transform(data)

        # Check that transformed data is in [0, 1] range
        assert jnp.min(transformed) >= 0.0
        assert jnp.max(transformed) <= 1.0

    def test_inverse_transform(self, rngs):
        """Test inverse transformation."""
        processor = NumericalProcessor(
            features=["age"],
            normalization_type="standard",
            rngs=rngs,
        )

        original_data = {"age": jnp.array([20.0, 30.0, 40.0, 50.0])}

        processor.fit(original_data)
        transformed = processor.transform(original_data)
        reconstructed = processor.inverse_transform(transformed)

        assert jnp.allclose(original_data["age"], reconstructed.squeeze(), atol=1e-6)

    def test_empty_features(self, rngs):
        """Test processor with no features."""
        processor = NumericalProcessor(features=[], rngs=rngs)
        data = {"other_feature": jnp.array([1.0, 2.0])}

        processor.fit(data)
        transformed = processor.transform(data)

        assert transformed.shape == (2, 0)  # Empty features


class TestCategoricalEncoder:
    """Test CategoricalEncoder."""

    def test_encoder_initialization(self, rngs):
        """Test categorical encoder initialization."""
        encoder = CategoricalEncoder(
            features=["cat1", "cat2"],
            vocab_sizes={"cat1": 3, "cat2": 4},
            rngs=rngs,
        )
        assert encoder.features == ["cat1", "cat2"]
        assert encoder.total_dim == 7  # 3 + 4

    def test_encode_and_decode(self, rngs):
        """Test categorical encoding and decoding."""
        encoder = CategoricalEncoder(
            features=["category"],
            vocab_sizes={"category": 4},
            rngs=rngs,
        )

        data = {"category": jnp.array([0, 1, 2, 3, 0])}

        encoded = encoder.encode(data)
        assert encoded.shape == (5, 4)  # 5 samples, 4 vocab size

        # Check one-hot encoding
        assert jnp.sum(encoded[0]) == 1  # Each row should sum to 1
        assert jnp.argmax(encoded[0]) == 0  # First sample should be category 0

        decoded = encoder.decode(encoded)
        assert jnp.array_equal(decoded["category"], data["category"])

    def test_empty_features(self, rngs):
        """Test encoder with no features."""
        encoder = CategoricalEncoder(features=[], vocab_sizes={}, rngs=rngs)
        data = {"other_feature": jnp.array([1, 2])}

        encoded = encoder.encode(data)
        assert encoded.shape == (2, 0)  # Empty encoding

        decoded = encoder.decode(encoded)
        assert len(decoded) == 0


class TestTabularProcessor:
    """Test TabularProcessor."""

    def test_processor_initialization(self, simple_config, rngs):
        """Test tabular processor initialization."""
        processor = TabularProcessor(config=simple_config, rngs=rngs)
        assert processor.config == simple_config
        assert isinstance(processor.numerical_processor, NumericalProcessor)
        assert isinstance(processor.categorical_encoder, CategoricalEncoder)

    def test_fit_encode_decode_cycle(self, simple_config, sample_tabular_data, rngs):
        """Test complete fit, encode, decode cycle."""
        processor = TabularProcessor(config=simple_config, rngs=rngs)

        # Fit processor
        processor.fit(sample_tabular_data)

        # Encode data
        encoded = processor.encode(sample_tabular_data)
        expected_dim = 2 + 4 + 1 + 1  # numerical + categorical + ordinal + binary
        assert encoded.shape == (5, expected_dim)

        # Decode data
        decoded = processor.decode(encoded)

        # Check that decoded data has the right structure
        assert set(decoded.keys()) == set(sample_tabular_data.keys())

        # Check numerical features (should be approximately equal due to normalization)
        for feature in simple_config.numerical_features:
            assert decoded[feature].shape == sample_tabular_data[feature].shape

        # Check categorical features (should be exactly equal)
        for feature in simple_config.categorical_features:
            assert jnp.array_equal(decoded[feature], sample_tabular_data[feature])

    def test_get_encoding_dimensions(self, simple_config, rngs):
        """Test getting encoding dimensions."""
        processor = TabularProcessor(config=simple_config, rngs=rngs)
        dimensions = processor.get_encoding_dimensions()

        assert "numerical" in dimensions
        assert "categorical" in dimensions
        assert "ordinal" in dimensions
        assert "binary" in dimensions

        # Check dimension ranges
        num_start, num_end = dimensions["numerical"]
        assert num_end - num_start == 2  # 2 numerical features

        cat_start, cat_end = dimensions["categorical"]
        assert cat_end - cat_start == 4  # 1 categorical feature with vocab_size=4


class TestSyntheticTabularDataset:
    """Test synthetic tabular data generation and MemorySource wrapping."""

    def test_pure_generation(self, simple_config):
        """Test pure data generation function."""
        data = generate_synthetic_tabular_data(
            simple_config, num_samples=100, key=jax.random.key(0)
        )
        assert set(data.keys()) == {"age", "income", "category", "education", "is_member"}
        for arr in data.values():
            assert arr.shape[0] == 100

    def test_dataset_via_factory(self, rngs):
        """Test dataset creation via factory returns MemorySource."""
        source, config = create_simple_tabular_dataset(num_samples=100, rngs=rngs)
        assert isinstance(source, MemorySource)
        assert len(source) == 100

    def test_dataset_get_item(self, rngs):
        """Test getting individual samples."""
        source, _ = create_simple_tabular_dataset(num_samples=10, rngs=rngs)
        sample = source[0]
        assert "age" in sample
        assert "income" in sample
        assert "category" in sample
        assert sample["age"].shape == ()  # Scalar

    def test_dataset_get_batch(self, rngs):
        """Test getting batches."""
        source, _ = create_simple_tabular_dataset(num_samples=100, rngs=rngs)
        batch = source.get_batch(to_words(np.arange(20)))
        assert len(batch.data) == 5  # 5 features
        for feature_data in batch.data.values():
            assert feature_data.shape[0] == 20

    def test_dataset_feature_statistics(self, simple_config):
        """Test feature statistics computation."""
        data = generate_synthetic_tabular_data(
            simple_config, num_samples=1000, key=jax.random.key(0)
        )
        stats = compute_feature_statistics(data, simple_config, num_samples=1000)

        # Check numerical feature stats
        assert "age" in stats
        assert stats["age"]["type"] == "numerical"
        assert "mean" in stats["age"]
        assert "std" in stats["age"]

        # Check categorical feature stats
        assert "category" in stats
        assert stats["category"]["type"] == "categorical"
        assert stats["category"]["vocab_size"] == 4
        assert len(stats["category"]["counts"]) == 4

        # Check binary feature stats
        assert "is_member" in stats
        assert stats["is_member"]["type"] == "binary"
        assert "positive_rate" in stats["is_member"]


class TestTabularDatasetFactories:
    """Test tabular dataset factory functions."""

    def test_create_synthetic_tabular_dataset(self, rngs):
        """Test synthetic dataset creation."""
        dataset, config = create_synthetic_tabular_dataset(
            num_features=10,
            num_samples=100,
            rngs=rngs,
        )

        assert isinstance(dataset, MemorySource)
        assert isinstance(config, TabularModalityConfig)
        assert len(dataset) == 100
        assert config.num_features == 10

    def test_create_simple_tabular_dataset(self, rngs):
        """Test simple dataset creation."""
        dataset, config = create_simple_tabular_dataset(num_samples=50, rngs=rngs)

        assert isinstance(dataset, MemorySource)
        assert len(dataset) == 50
        assert config.num_features == 5

    def test_invalid_feature_ratios(self, rngs):
        """Test that invalid feature ratios raise an error."""
        with pytest.raises(ValueError, match="must sum to 1.0"):
            create_synthetic_tabular_dataset(
                numerical_ratio=0.5,
                categorical_ratio=0.3,
                ordinal_ratio=0.1,
                binary_ratio=0.05,  # Sum = 0.95, not 1.0
                rngs=rngs,
            )


class TestTabularEvaluationSuite:
    """Test TabularEvaluationSuite."""

    def test_evaluation_suite_initialization(self, simple_config):
        """Test evaluation suite initialization."""
        suite = TabularEvaluationSuite(config=simple_config)
        assert suite.config == simple_config

    def test_evaluate_batch_requires_reference_data(self, simple_config, sample_tabular_data):
        """Reference-free evaluation has no defined fidelity value and must raise ValueError."""
        suite = TabularEvaluationSuite(config=simple_config)

        with pytest.raises(ValueError, match="reference_data"):
            suite.evaluate_batch(sample_tabular_data, reference_data=None)

    def test_evaluate_batch_rejects_non_dict_inputs(self, simple_config, sample_tabular_data):
        """Non-dict array inputs cannot map to named tabular features and must raise TypeError."""
        suite = TabularEvaluationSuite(config=simple_config)
        raw_gen = jnp.ones((4, 2), dtype=jnp.float32)
        raw_real = jnp.zeros((4, 2), dtype=jnp.float32)

        with pytest.raises(TypeError, match="dict"):
            suite.evaluate_batch(raw_gen, raw_real)

        with pytest.raises(TypeError, match="dict"):
            suite.evaluate_batch(sample_tabular_data, raw_real)

        with pytest.raises(TypeError, match="dict"):
            suite.evaluate_batch(raw_gen, sample_tabular_data)

    def test_evaluate_batch_omits_undefined_metrics_per_input_shape(self):
        """Each metric key is emitted only when its required shared features exist."""
        # 1. One numerical feature only: KS, whole-record DCR, and memorization exist;
        #    correlation requires at least two numerical features and is omitted.
        one_num_cfg = TabularModalityConfig(
            num_features=1,
            numerical_features=("a",),
            categorical_features=(),
            ordinal_features=(),
            binary_features=(),
        )
        one_num_metrics = TabularEvaluationSuite(one_num_cfg).evaluate_batch(
            {"a": jnp.array([2.0, 3.0, 4.0, 5.0])},
            {"a": jnp.array([0.0, 1.0, 2.0, 3.0])},
        )
        assert set(one_num_metrics.keys()) == {"ks_distance_a", "dcr_score", "memorization_score"}

        # 2. Discrete feature only: whole-record DCR and memorization exist; KS and correlation
        #    require numerical features and are omitted.
        disc_only_cfg = TabularModalityConfig(
            num_features=1,
            numerical_features=(),
            categorical_features=("c",),
            ordinal_features=(),
            binary_features=(),
            categorical_vocab_sizes={"c": 4},
        )
        disc_only_metrics = TabularEvaluationSuite(disc_only_cfg).evaluate_batch(
            {"c": jnp.array([0, 1, 0, 0])},
            {"c": jnp.array([0, 1, 2, 3])},
        )
        assert set(disc_only_metrics.keys()) == {"dcr_score", "memorization_score"}

        # 3. Two numerical features, no discrete features: all numerical + whole-record metrics.
        num_only_cfg = TabularModalityConfig(
            num_features=2,
            numerical_features=("a", "b"),
            categorical_features=(),
            ordinal_features=(),
            binary_features=(),
        )
        num_only_metrics = TabularEvaluationSuite(num_only_cfg).evaluate_batch(
            {"a": jnp.array([2.0, 3.0, 4.0, 5.0]), "b": jnp.array([4.0, 6.0, 8.0, 10.0])},
            {"a": jnp.array([0.0, 1.0, 2.0, 3.0]), "b": jnp.array([0.0, 2.0, 4.0, 6.0])},
        )
        assert set(num_only_metrics.keys()) == {
            "ks_distance_a",
            "ks_distance_b",
            "correlation_preservation",
            "dcr_score",
            "memorization_score",
        }

        # 4. No configured features present in inputs: empty dict, zero invented metrics.
        empty_metrics = TabularEvaluationSuite(num_only_cfg).evaluate_batch(
            {"unconfigured": jnp.array([1.0, 2.0])},
            {"unconfigured": jnp.array([1.0, 2.0])},
        )
        assert empty_metrics == {}

        # 5. Data-undefined correlation (constant column): preserve calibrax NaN verbatim.
        const_metrics = TabularEvaluationSuite(num_only_cfg).evaluate_batch(
            {"a": jnp.array([0.0, 1.0, 2.0, 3.0]), "b": jnp.array([0.0, 1.0, 2.0, 3.0])},
            {"a": jnp.array([0.0, 1.0, 2.0, 3.0]), "b": jnp.full((4,), 0.1, dtype=jnp.float32)},
        )
        assert np.isnan(const_metrics["correlation_preservation"])

    def test_evaluate_batch(self):
        """Four-row fixture verified against hand-derived exact values, not implementation calls."""
        config = TabularModalityConfig(
            num_features=3,
            numerical_features=("a", "b"),
            categorical_features=("c",),
            ordinal_features=(),
            binary_features=(),
            categorical_vocab_sizes={"c": 4},
        )
        suite = TabularEvaluationSuite(config=config)

        real_data = {
            "a": jnp.array([0.0, 1.0, 2.0, 3.0], dtype=jnp.float32),
            "b": jnp.array([0.0, 2.0, 4.0, 6.0], dtype=jnp.float32),
            "c": jnp.array([0, 1, 2, 3], dtype=jnp.int32),
        }
        generated_data = {
            "a": jnp.array([2.0, 3.0, 4.0, 5.0], dtype=jnp.float32),
            "b": jnp.array([4.0, 6.0, 8.0, 10.0], dtype=jnp.float32),
            "c": jnp.array([0, 1, 0, 0], dtype=jnp.int32),
        }

        metrics = suite.evaluate_batch(
            generated_data=generated_data,
            reference_data=real_data,
        )

        assert set(metrics.keys()) == {
            "ks_distance_a",
            "ks_distance_b",
            "correlation_preservation",
            "dcr_score",
            "memorization_score",
        }

        # KS: at x=1 (a) and x=2 (b), real ECDF = 2/4 = 0.5 and gen ECDF = 0/4 = 0.0.
        assert metrics["ks_distance_a"] == 0.5
        assert metrics["ks_distance_b"] == 0.5

        # Correlation: b = 2 * a identically in both sets -> Pearson r = 1.0 in both -> 1.0.
        assert_forward_error(
            np.asarray(metrics["correlation_preservation"], dtype=np.float32),
            np.asarray(1.0, dtype=np.float64),
            condition=1.0,
            what="correlation_preservation on colinear fixture",
        )

        # Whole-record mixed-type DCR (Gower / SDMetrics dcr_utils, scaled on real ranges
        # (3, 6) with categorical exact match on column c): closest-record distances for the
        # four generated rows (2,4,0), (3,6,1), (4,8,0), (5,10,0) against real rows
        # (0,0,0), (1,2,1), (2,4,2), (3,6,3) are 1/3, 1/3, 5/9, and 2/3 -> mean 17/36.
        expected_dcr = 17.0 / 36.0
        with jax.enable_x64(True):
            # Winning numeric pair for row 2 -> real row 3: (|4-3|/3 + |8-6|/6 + 1)/3 = 5/9;
            # rows 0 and 1 have 0 numeric diff (1/3 each), row 3 -> real row 0 has (1+1+0)/3 = 2/3.
            g2_64 = jnp.array([4.0, 8.0], dtype=jnp.float64)
            r3_64 = jnp.array([3.0, 6.0], dtype=jnp.float64)
            range64 = jnp.array([3.0, 6.0], dtype=jnp.float64)
            kappa_dcr = mixed_condition_number(
                lambda g, r, rng: (
                    (
                        (1.0 / 3.0)
                        + (1.0 / 3.0)
                        + (jnp.sum(jnp.abs(g - r) / rng) + 1.0) / 3.0
                        + (2.0 / 3.0)
                    )
                    / 4.0
                ),
                g2_64,
                r3_64,
                range64,
            )
        assert_forward_error(
            np.asarray(metrics["dcr_score"], dtype=np.float32),
            np.asarray(expected_dcr, dtype=np.float64),
            condition=kappa_dcr,
            what="dcr_score on four-row whole-record mixed-type fixture",
        )

        # Whole-record exact-match rate: no generated record equals any real record across
        # all three columns (a, b, c) -> 0.0.
        assert metrics["memorization_score"] == 0.0

        # Partial whole-record memorization: 2 of 4 full records match real rows -> 0.5.
        partial_gen = {
            "a": jnp.array([0.0, 1.0, 4.0, 5.0], dtype=jnp.float32),
            "b": jnp.array([0.0, 2.0, 8.0, 10.0], dtype=jnp.float32),
            "c": jnp.array([0, 1, 0, 0], dtype=jnp.int32),
        }
        partial_metrics = suite.evaluate_batch(
            generated_data=partial_gen,
            reference_data=real_data,
        )
        assert partial_metrics["memorization_score"] == 0.5

    def test_evaluate_batch_holdout_dcr_share(self):
        """Optional holdout_data delegates to calibrax dcr_share using training ranges only."""
        config = TabularModalityConfig(
            num_features=2,
            numerical_features=("a",),
            categorical_features=("c",),
            ordinal_features=(),
            binary_features=(),
            categorical_vocab_sizes={"c": 2},
        )
        suite = TabularEvaluationSuite(config=config)

        # Training range for column a is 2.0 ([0.0, 2.0]); holdout includes 4.0 outside train.
        train_data = {
            "a": jnp.array([0.0, 2.0], dtype=jnp.float32),
            "c": jnp.array([0, 1], dtype=jnp.int32),
        }
        holdout_data = {
            "a": jnp.array([1.0, 4.0], dtype=jnp.float32),
            "c": jnp.array([0, 1], dtype=jnp.int32),
        }
        # Hand-derived per-row winners (train range 2.0, exact match on c):
        # row 0 (0.0, 0): d_train=0.0,   d_hold=0.25 -> train (1)
        # row 1 (1.0, 0): d_train=0.25,  d_hold=0.0  -> holdout (0)
        # row 2 (0.5, 0): d_train=0.125, d_hold=0.125 -> tie (0.5)
        # row 3 (3.0, 1): d_train=0.25,  d_hold=0.25  -> tie (0.5)
        # dcr_share = (1 + 0 + 0.5 + 0.5) / 4 = 0.5.
        generated_balanced = {
            "a": jnp.array([0.0, 1.0, 0.5, 3.0], dtype=jnp.float32),
            "c": jnp.array([0, 0, 0, 1], dtype=jnp.int32),
        }

        without_holdout = suite.evaluate_batch(generated_balanced, train_data)
        assert "dcr_share" not in without_holdout

        with_holdout = suite.evaluate_batch(
            generated_balanced, train_data, holdout_data=holdout_data
        )
        assert with_holdout["dcr_share"] == 0.5

        # Asymmetric fixture: 2 closer to train, 1 closer to holdout -> exact 2/3.
        generated_overfit = {
            "a": jnp.array([0.0, 0.1, 1.0], dtype=jnp.float32),
            "c": jnp.array([0, 0, 0], dtype=jnp.int32),
        }
        overfit_metrics = compute_tabular_metrics(
            real_data=train_data,
            generated_data=generated_overfit,
            config=config,
            holdout_data=holdout_data,
        )
        assert_forward_error(
            np.asarray(overfit_metrics["dcr_share"], dtype=np.float32),
            np.asarray(2.0 / 3.0, dtype=np.float64),
            condition=1.0,
            what="dcr_share on 2-of-3 train-closer fixture",
        )

        # Partial or disjoint holdout missing configured columns raises ValueError naming them.
        with pytest.raises(ValueError, match=r"\['c'\]"):
            suite.evaluate_batch(
                generated_balanced,
                train_data,
                holdout_data={"a": holdout_data["a"]},
            )
        with pytest.raises(ValueError, match=r"\['a', 'c'\]"):
            suite.evaluate_batch(
                generated_balanced,
                train_data,
                holdout_data={"unconfigured": jnp.array([0.0, 1.0])},
            )

        # Non-dict holdout_data raises TypeError.
        with pytest.raises(TypeError, match="dict"):
            suite.evaluate_batch(
                generated_balanced,
                train_data,
                holdout_data=jnp.zeros((2, 2), dtype=jnp.float32),  # type: ignore[arg-type]
            )

    def test_holdout_unequal_split_requires_key_and_subsamples_to_calibrated_share(
        self, monkeypatch
    ):
        """Unequal splits require an explicit key and draw min(n_train, n_holdout) distinct rows."""
        import artifex.generative_models.modalities.tabular.evaluation as eval_mod

        config = TabularModalityConfig(
            name="unequal_dcr_share_config",
            num_features=2,
            numerical_features=["x0", "x1"],
            categorical_features=[],
            ordinal_features=[],
            binary_features=[],
        )
        suite = TabularEvaluationSuite(config=config)

        # Distinct rows so source membership, uniqueness (without replacement), and key sensitivity
        # are verified directly on the arguments passed to calibrax.dcr_share.
        train_ids = jnp.arange(16, dtype=jnp.float32)
        holdout_ids = jnp.arange(100, 106, dtype=jnp.float32)
        gen_few_ids = jnp.arange(200, 203, dtype=jnp.float32)
        gen_many_ids = jnp.arange(300, 310, dtype=jnp.float32)

        train_data = {"x0": train_ids, "x1": -train_ids}
        holdout_data = {"x0": holdout_ids, "x1": -holdout_ids}
        gen_few = {"x0": gen_few_ids, "x1": -gen_few_ids}
        gen_many = {"x0": gen_many_ids, "x1": -gen_many_ids}

        # Unequal split without an explicit key must refuse rather than silently bias dcr_share.
        with pytest.raises(ValueError, match="key"):
            suite.evaluate_batch(gen_few, train_data, holdout_data=holdout_data)

        recorded: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        real_dcr_share = eval_mod.dcr_share

        def _recording_dcr_share(train, holdout, generated, *, categorical=None):
            recorded.append(
                (
                    np.asarray(train, dtype=np.float32),
                    np.asarray(holdout, dtype=np.float32),
                    np.asarray(generated, dtype=np.float32),
                )
            )
            return real_dcr_share(train, holdout, generated, categorical=categorical)

        monkeypatch.setattr(eval_mod, "dcr_share", _recording_dcr_share)

        # Fewer generated rows (3) than holdout rows (6): real tables still draw min(16, 6) = 6
        # distinct rows without replacement, and all 3 generated rows are kept.
        out_few = suite.evaluate_batch(
            gen_few, train_data, holdout_data=holdout_data, key=jax.random.key(11)
        )
        assert 0.0 <= out_few["dcr_share"] <= 1.0
        tr_a, ho_a, ge_a = recorded[-1]
        assert tr_a.shape == (6, 2)
        assert ho_a.shape == (6, 2)
        assert ge_a.shape == (3, 2)
        assert len(set(tr_a[:, 0].tolist())) == 6
        assert set(tr_a[:, 0].tolist()).issubset(set(np.asarray(train_ids).tolist()))
        assert np.array_equal(tr_a[:, 1], -tr_a[:, 0])
        assert set(ho_a[:, 0].tolist()) == set(np.asarray(holdout_ids).tolist())
        assert np.array_equal(ge_a[:, 0], np.asarray(gen_few_ids))

        # Same key via compute_tabular_metrics produces identical drawn rows and dcr_share.
        out_repeat = compute_tabular_metrics(
            real_data=train_data,
            generated_data=gen_few,
            config=config,
            holdout_data=holdout_data,
            key=jax.random.key(11),
        )
        assert out_repeat["dcr_share"] == out_few["dcr_share"]
        tr_rep, ho_rep, ge_rep = recorded[-1]
        assert np.array_equal(tr_rep, tr_a)
        assert np.array_equal(ho_rep, ho_a)
        assert np.array_equal(ge_rep, ge_a)

        # Different key draws different training rows; more generated rows (10 > 6) are all kept.
        suite.evaluate_batch(
            gen_many, train_data, holdout_data=holdout_data, key=jax.random.key(29)
        )
        tr_b, ho_b, ge_b = recorded[-1]
        assert tr_b.shape == (6, 2)
        assert ho_b.shape == (6, 2)
        assert ge_b.shape == (10, 2)
        assert np.array_equal(ge_b[:, 0], np.asarray(gen_many_ids))
        assert not np.array_equal(tr_b, tr_a)

        # Swapped direction: holdout larger (16 rows) than training (6 rows). All 6 training
        # rows are kept unchanged, 6 distinct rows are drawn from holdout without replacement,
        # all generated rows are kept, and distinct keys draw distinct holdout subsets.
        small_train_ids = jnp.arange(6, dtype=jnp.float32)
        large_holdout_ids = jnp.arange(400, 416, dtype=jnp.float32)
        small_train = {"x0": small_train_ids, "x1": -small_train_ids}
        large_holdout = {"x0": large_holdout_ids, "x1": -large_holdout_ids}
        suite.evaluate_batch(
            gen_few, small_train, holdout_data=large_holdout, key=jax.random.key(11)
        )
        tr_sw1, ho_sw1, ge_sw1 = recorded[-1]
        assert tr_sw1.shape == (6, 2)
        assert ho_sw1.shape == (6, 2)
        assert np.array_equal(tr_sw1[:, 0], np.asarray(small_train_ids))
        assert np.array_equal(tr_sw1[:, 1], -tr_sw1[:, 0])
        assert len(set(ho_sw1[:, 0].tolist())) == 6
        assert set(ho_sw1[:, 0].tolist()).issubset(set(np.asarray(large_holdout_ids).tolist()))
        assert np.array_equal(ho_sw1[:, 1], -ho_sw1[:, 0])
        assert np.array_equal(ge_sw1[:, 0], np.asarray(gen_few_ids))

        suite.evaluate_batch(
            gen_few, small_train, holdout_data=large_holdout, key=jax.random.key(29)
        )
        _, ho_sw2, _ = recorded[-1]
        assert ho_sw2.shape == (6, 2)
        assert not np.array_equal(ho_sw2, ho_sw1)

    def test_evaluate_batch_stays_on_public_numerical_and_privacy_metric_set(
        self,
        simple_config,
        sample_tabular_data,
        rngs,
    ):
        """Public evaluation stays strictly on Calibrax numerical KS, correlation, and privacy."""
        suite = TabularEvaluationSuite(config=simple_config)
        generated_data = {
            "age": sample_tabular_data["age"] + jax.random.normal(rngs.evaluation(), (5,)) * 0.1,
            "income": sample_tabular_data["income"]
            + jax.random.normal(rngs.evaluation(), (5,)) * 1000,
            "category": sample_tabular_data["category"],
            "education": sample_tabular_data["education"],
            "is_member": sample_tabular_data["is_member"],
        }

        metrics = suite.evaluate_batch(
            generated_data=generated_data,
            reference_data=sample_tabular_data,
        )

        assert set(metrics.keys()) == {
            "ks_distance_age",
            "ks_distance_income",
            "correlation_preservation",
            "dcr_score",
            "memorization_score",
        }

    def test_ks_distance_computation(self, simple_config):
        """Test Kolmogorov-Smirnov distance computation."""
        TabularEvaluationSuite(config=simple_config)

        # Identical distributions should have KS distance 0
        data1 = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        data2 = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])
        ks_dist = kolmogorov_smirnov_distance(data1, data2)
        assert jnp.allclose(ks_dist, 0.0, atol=1e-6)

        # Different distributions should have KS distance > 0
        data3 = jnp.array([10.0, 20.0, 30.0, 40.0, 50.0])
        ks_dist = kolmogorov_smirnov_distance(data1, data3)
        assert ks_dist > 0.0


class TestTabularMetricsFactory:
    """Test tabular metrics factory function."""

    def test_compute_tabular_metrics(self, simple_config, sample_tabular_data, rngs):
        """Test tabular metrics computation delegates directly to Calibrax."""
        generated_data = {}
        for feature, data in sample_tabular_data.items():
            if feature in simple_config.numerical_features:
                noise = jax.random.normal(rngs.metrics(), data.shape) * 0.01
                generated_data[feature] = data + noise
            else:
                generated_data[feature] = data

        metrics = compute_tabular_metrics(
            real_data=sample_tabular_data,
            generated_data=generated_data,
            config=simple_config,
        )

        assert set(metrics.keys()) == {
            "ks_distance_age",
            "ks_distance_income",
            "correlation_preservation",
            "dcr_score",
            "memorization_score",
        }
        assert all(isinstance(v, float) and np.isfinite(v) for v in metrics.values())
        # Perturbed numerical features prevent whole-record verbatim matches -> 0.0.
        assert metrics["memorization_score"] == 0.0

        # Identical whole records produce zero distance and full memorization.
        exact_metrics = compute_tabular_metrics(
            real_data=sample_tabular_data,
            generated_data=sample_tabular_data,
            config=simple_config,
        )
        assert exact_metrics["dcr_score"] == 0.0
        assert exact_metrics["memorization_score"] == 1.0

    def test_compute_tabular_metrics_matches_the_narrow_public_metric_surface(
        self,
        simple_config,
        sample_tabular_data,
        rngs,
    ):
        """The public factory helper should stay aligned with the retained evaluator output."""
        generated_data = {}
        for feature, data in sample_tabular_data.items():
            if feature in simple_config.numerical_features:
                noise = jax.random.normal(rngs.metrics(), data.shape) * 0.01
                generated_data[feature] = data + noise
            else:
                generated_data[feature] = data

        metrics = compute_tabular_metrics(
            real_data=sample_tabular_data,
            generated_data=generated_data,
            config=simple_config,
        )

        assert set(metrics.keys()) == {
            "ks_distance_age",
            "ks_distance_income",
            "correlation_preservation",
            "dcr_score",
            "memorization_score",
        }


class TestTabularModalityIntegration:
    """Test end-to-end tabular modality integration."""

    def test_end_to_end_workflow(self, rngs):
        """Test complete end-to-end workflow."""
        # Create dataset and config
        dataset, config = create_simple_tabular_dataset(num_samples=100, rngs=rngs)

        # Create modality
        modality = TabularModality(config=config, rngs=rngs)

        # Get data batch
        data_batch = dataset.get_batch(to_words(np.arange(20))).data

        # Validate input
        modality.validate_input(data_batch)

        # Create and fit processor
        processor = TabularProcessor(config=config, rngs=rngs)
        processor.fit(data_batch)

        # Encode and decode
        encoded = processor.encode(data_batch)
        decoded = processor.decode(encoded)

        # Evaluate quality (comparing original with decoded)
        metrics = compute_tabular_metrics(
            real_data=data_batch,
            generated_data=decoded,
            config=config,
        )

        # Exact mathematical bounds for the standardize -> unstandardize float32 roundtrip:
        # 1. Each decoded row is at most its own whole-record Gower distance from its real
        #    counterpart (discrete columns round-trip identically, contributing 0).
        num_feats = list(config.numerical_features)
        disc_feats = (
            list(config.categorical_features)
            + list(config.ordinal_features)
            + list(config.binary_features)
        )
        real_num = jnp.stack([data_batch[f] for f in num_feats], axis=-1)
        dec_num = jnp.stack([decoded[f] for f in num_feats], axis=-1)
        real_ranges = jnp.max(real_num, axis=0) - jnp.min(real_num, axis=0)
        num_col_dists = jnp.minimum(jnp.abs(dec_num - real_num) / real_ranges, 1.0)
        n_total_cols = len(num_feats) + len(disc_feats)
        self_pair_bound = float(jnp.mean(jnp.sum(num_col_dists, axis=-1) / n_total_cols))
        assert metrics["dcr_score"] <= self_pair_bound + float(jnp.finfo(jnp.float32).eps)

        # 2. Correlation preservation is invariant to affine scaling; float32 roundtrip error is
        #    bounded by mixed_condition_number of the Pearson correlation matrix.
        with jax.enable_x64(True):
            real_num64 = jnp.asarray(real_num, dtype=jnp.float64)
            kappa_corr = mixed_condition_number(
                lambda x: jnp.corrcoef(x, rowvar=False),
                real_num64,
            )
        assert_forward_error(
            np.asarray(metrics["correlation_preservation"], dtype=np.float32),
            np.asarray(1.0, dtype=np.float64),
            condition=kappa_corr,
            what="correlation_preservation after TabularProcessor roundtrip",
        )

        # 3. For a 20-row affine roundtrip, at most a single tie-break step (1 / n) shifts ECDF,
        #    discrete columns round-trip identically, and whole-record memorization matches exact
        #    row equality across all columns.
        n_rows = len(data_batch[num_feats[0]])
        for feat in num_feats:
            assert int(round(metrics[f"ks_distance_{feat}"] * n_rows)) <= 1
        for feat in disc_feats:
            assert jnp.array_equal(decoded[feat], data_batch[feat])
        all_feats = num_feats + disc_feats
        real_all = jnp.stack(
            [jnp.asarray(data_batch[f], dtype=jnp.float32) for f in all_feats], axis=-1
        )
        dec_all = jnp.stack(
            [jnp.asarray(decoded[f], dtype=jnp.float32) for f in all_feats], axis=-1
        )
        expected_mem = float(
            jnp.mean(
                jnp.any(jnp.all(dec_all[:, None, :] == real_all[None, :, :], axis=-1), axis=-1)
            )
        )
        assert metrics["memorization_score"] == expected_mem
