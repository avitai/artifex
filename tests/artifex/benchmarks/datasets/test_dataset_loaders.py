"""Tests for benchmark dataset loaders."""

import os
import tempfile

import jax.numpy as jnp
import numpy as np
import pytest

from artifex.benchmarks.datasets.dataset_loaders import (
    _dataset_registry,
    BenchmarkDataset,
    BenchmarkDatasetConfig,
    get_dataset,
    list_datasets,
    load_benchmark_dataset,
    register_dataset,
)


class TestBenchmarkDatasetConfig:
    """Tests for BenchmarkDatasetConfig."""

    def test_init(self):
        """Test initialization of BenchmarkDatasetConfig."""
        config = BenchmarkDatasetConfig(
            name="test_dataset",
            description="Test dataset for benchmarks",
            data_type="continuous",
            dimensions=[28, 28],
        )

        assert config.name == "test_dataset"
        assert config.description == "Test dataset for benchmarks"
        assert config.data_type == "continuous"
        assert config.dimensions == [28, 28]


class TestBenchmarkDataset:
    """Tests for BenchmarkDataset."""

    def setup_method(self):
        """Set up test data."""
        self.config = BenchmarkDatasetConfig(
            name="test_dataset",
            description="Test dataset for benchmarks",
            data_type="continuous",
            dimensions=[10],
        )
        self.data = jnp.ones((100, 10))

    def test_init(self):
        """Test initialization of BenchmarkDataset."""
        dataset = BenchmarkDataset(config=self.config, data=self.data)

        assert dataset.config.name == "test_dataset"
        assert dataset.data.shape == (100, 10)

    def test_len(self):
        """Test __len__ method."""
        dataset = BenchmarkDataset(config=self.config, data=self.data)
        assert len(dataset) == 100

    def test_getitem(self):
        """Test __getitem__ method."""
        dataset = BenchmarkDataset(config=self.config, data=self.data)
        item = dataset[0]
        assert item.shape == (10,)
        assert jnp.all(item == jnp.ones(10))

    def test_save_and_load(self):
        """Test saving and loading a dataset."""
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "test_dataset.npz")

            # Create and save dataset
            dataset = BenchmarkDataset(config=self.config, data=self.data)
            dataset.save(dataset_path)

            # Load dataset
            loaded_dataset = BenchmarkDataset.load(dataset_path)

            # Verify loaded dataset
            assert loaded_dataset.config.name == "test_dataset"
            assert loaded_dataset.config.data_type == "continuous"
            assert jnp.array_equal(loaded_dataset.data, self.data)

    def test_load_refuses_a_file_that_needs_pickle(self, tmp_path):
        """Loading a pickled array runs code stored in the file."""
        dataset_path = tmp_path / "pickled.npz"
        np.savez(
            dataset_path,
            data=np.array([{"a": 1}], dtype=object),
            name="pickled",
            description="",
            data_type="continuous",
            dimensions=np.array([1]),
            metadata="{}",
        )

        with pytest.raises(ValueError, match="allow_pickle"):
            BenchmarkDataset.load(dataset_path)


class TestDatasetRegistry:
    """Tests for dataset registry functions."""

    def setup_method(self):
        """Set up the test environment."""
        # Reset the registry before each test
        _dataset_registry.clear()

    def test_register_and_get_dataset(self):
        """Test registering and getting a dataset."""
        # Create test dataset
        config = BenchmarkDatasetConfig(
            name="test_dataset",
            description="Test dataset for benchmarks",
            data_type="continuous",
            dimensions=[10],
        )
        data = jnp.ones((100, 10))
        dataset = BenchmarkDataset(config=config, data=data)

        # Register dataset
        register_dataset("test_dataset", dataset)

        # Get dataset
        retrieved_dataset = get_dataset("test_dataset")
        assert retrieved_dataset is dataset

    def test_list_datasets(self):
        """Test listing registered datasets."""
        # Create test datasets
        config1 = BenchmarkDatasetConfig(
            name="dataset1",
            description="Dataset 1",
            data_type="continuous",
            dimensions=[10],
        )
        config2 = BenchmarkDatasetConfig(
            name="dataset2",
            description="Dataset 2",
            data_type="discrete",
            dimensions=[5],
        )

        dataset1 = BenchmarkDataset(config=config1, data=jnp.ones((100, 10)))
        dataset2 = BenchmarkDataset(config=config2, data=jnp.zeros((50, 5)))

        # Register datasets
        register_dataset("dataset1", dataset1)
        register_dataset("dataset2", dataset2)

        # List datasets
        datasets = list_datasets()
        assert len(datasets) == 2
        assert "dataset1" in datasets
        assert "dataset2" in datasets

    def test_load_dataset(self):
        """Test loading a dataset from file or registry."""
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = os.path.join(temp_dir, "test_dataset.npz")

            # Create and save dataset
            config = BenchmarkDatasetConfig(
                name="file_dataset",
                description="Dataset from file",
                data_type="continuous",
                dimensions=[10],
            )
            data = jnp.ones((100, 10))
            dataset = BenchmarkDataset(config=config, data=data)
            dataset.save(dataset_path)

            loaded_dataset = load_benchmark_dataset(dataset_path)
            assert loaded_dataset.config.name == "file_dataset"

            # Register a dataset
            register_dataset("registry_dataset", dataset)

            assert load_benchmark_dataset("registry_dataset") is dataset

            # Non-existent dataset
            with pytest.raises(KeyError):
                get_dataset("nonexistent_dataset")
            with pytest.raises(ValueError, match="nonexistent_dataset"):
                load_benchmark_dataset("nonexistent_dataset")
