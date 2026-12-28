"""Test multi-modal modality implementation.

Following TDD principles - write tests first, then implement.
"""

import dataclasses
import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from substrax.testing.accuracy import assert_forward_error, mixed_condition_number

from artifex.generative_models.core.configuration import AudioModalityConfig, ModalityConfig
from artifex.generative_models.modalities import get_modality, list_modalities
from artifex.generative_models.modalities.image.base import ImageModalityConfig
from artifex.generative_models.modalities.multi_modal.adapters import (
    create_multi_modal_adapter,
    MultiModalAdapter,
)
from artifex.generative_models.modalities.multi_modal.base import (
    MultiModalModality,
    MultiModalModalityConfig,
    MultiModalRepresentation,
)
from artifex.generative_models.modalities.multi_modal.datasets import (
    create_synthetic_multi_modal_dataset,
)
from artifex.generative_models.modalities.multi_modal.evaluation import (
    compute_multi_modal_metrics,
    multi_modal_consistency_loss,
    MultiModalEvaluationSuite,
)
from artifex.generative_models.modalities.multi_modal.representations import (
    CrossModalProcessor,
    ModalityFusionProcessor,
    MultiModalProcessor,
)


class TestMultiModalModality:
    """Test multi-modal modality functionality."""

    @pytest.fixture
    def rngs(self):
        """Create test RNGs."""
        return nnx.Rngs(42)

    @pytest.fixture
    def config(self):
        """Create test multi-modal configuration."""
        return MultiModalModalityConfig(
            modalities=("image", "text"),
            fusion_strategy="concatenate",
            alignment_method="attention",
            shared_embedding_dim=256,
        )

    def test_multi_modal_config_validation(self):
        """Test multi-modal configuration validation."""
        # Valid config
        config = MultiModalModalityConfig(
            modalities=("image", "text", "audio"),
            fusion_strategy="attention",
            alignment_method="contrastive",
            shared_embedding_dim=512,
        )
        assert config.modalities == ("image", "text", "audio")
        assert config.fusion_strategy == "attention"

        # Test invalid modality
        with pytest.raises(ValueError, match="Unsupported multi-modal helper modality"):
            MultiModalModalityConfig(
                modalities=("image", "unknown_modality"),
                fusion_strategy="concatenate",
            )

        # Test invalid fusion strategy
        with pytest.raises(ValueError, match="Unknown fusion strategy"):
            MultiModalModalityConfig(
                modalities=("image", "text"),
                fusion_strategy="invalid_fusion",
            )

    @pytest.mark.parametrize(
        "unsupported_modality",
        ["protein", "molecular", "tabular", "timeseries"],
    )
    def test_multi_modal_config_rejects_non_helper_modalities(self, unsupported_modality):
        """The helper package should only accept its retained image/text/audio set."""
        with pytest.raises(ValueError, match="Unsupported multi-modal helper modality"):
            MultiModalModalityConfig(
                modalities=("image", unsupported_modality),
                fusion_strategy="concatenate",
            )

    def test_multi_modal_is_not_registry_backed(self, rngs):
        """The multi-modal helper surface should stay outside the shared registry."""
        assert "multi_modal" not in list_modalities()

        with pytest.raises(ValueError, match="Unknown modality 'multi_modal'"):
            get_modality("multi_modal", rngs=rngs)

    def test_multi_modal_config_is_frozen_and_supports_from_dict(self):
        """Multi-modal runtime config should be a frozen typed config document."""
        config = MultiModalModalityConfig.from_dict(
            {
                "name": "multi_modal_runtime",
                "modalities": ["image", "text"],
                "fusion_strategy": "concatenate",
            }
        )

        assert config.modalities == ("image", "text")

        with pytest.raises(dataclasses.FrozenInstanceError):
            config.modalities = ("audio", "text")

    def test_multi_modal_modality_initialization(self, config, rngs):
        """Test multi-modal modality initialization."""
        modality = MultiModalModality(config=config, rngs=rngs)

        assert modality.modalities == ("image", "text")
        assert modality.fusion_strategy == "concatenate"
        assert modality.shared_embedding_dim == 256
        assert hasattr(modality, "modality_instances")
        assert len(modality.modality_instances) == 2

    def test_multi_modal_representation(self):
        """Test multi-modal representation enum."""
        assert MultiModalRepresentation.CONCATENATED.value == "concatenated"
        assert MultiModalRepresentation.ALIGNED.value == "aligned"
        assert MultiModalRepresentation.FUSED.value == "fused"
        assert MultiModalRepresentation.HIERARCHICAL.value == "hierarchical"

    def test_multi_modal_processor(self, rngs):
        """Test basic multi-modal processor."""
        processor = MultiModalProcessor(
            modalities=["image", "text"],
            output_dim=256,
            rngs=rngs,
        )

        # Test with dummy inputs
        image_input = jnp.ones((32, 32, 3))
        text_input = jnp.ones((100,))  # Token embeddings

        inputs = {"image": image_input, "text": text_input}
        output = processor(inputs)

        assert output.shape == (256,)  # Shared embedding dimension

    def test_cross_modal_processor(self, rngs):
        """Test cross-modal alignment processor."""
        processor = CrossModalProcessor(
            source_modality="image",
            target_modality="text",
            alignment_dim=256,
            use_attention=True,
            rngs=rngs,
        )

        # Test alignment
        image_features = jnp.ones((512,))
        text_features = jnp.ones((512,))

        aligned_image, aligned_text = processor(image_features, text_features)

        assert aligned_image.shape == (256,)
        assert aligned_text.shape == (256,)

    def test_modality_fusion_processor(self, rngs):
        """Test modality fusion processor."""
        processor = ModalityFusionProcessor(
            modalities=["image", "text", "audio"],
            fusion_method="attention",
            output_dim=512,
            rngs=rngs,
        )

        # Test fusion
        inputs = {
            "image": jnp.ones((256,)),
            "text": jnp.ones((256,)),
            "audio": jnp.ones((256,)),
        }

        fused = processor(inputs)
        assert fused.shape == (512,)

    def test_multi_modal_dataset(self, rngs):
        """Test multi-modal dataset functionality."""
        dataset = create_synthetic_multi_modal_dataset(
            modalities=("image", "text"),
            num_samples=100,
            alignment_strength=0.8,
            rngs=rngs,
            image_shape=(32, 32, 3),
            text_vocab_size=1000,
            text_sequence_length=50,
        )

        # Test dataset properties
        assert len(dataset) == 100

        # Test sample generation
        sample = dataset[0]
        assert "image" in sample
        assert "text" in sample
        assert "alignment_score" in sample

        assert sample["image"].shape == (32, 32, 3)
        assert sample["text"].shape == (50,)

    def test_synthetic_multi_modal_dataset_factory(self, rngs):
        """Test synthetic multi-modal dataset factory."""
        dataset = create_synthetic_multi_modal_dataset(
            modalities=["image", "text", "audio"],
            num_samples=50,
            rngs=rngs,
        )

        assert len(dataset) == 50

        sample = dataset[0]
        assert all(mod in sample for mod in ["image", "text", "audio"])

    def test_multi_modal_evaluation_suite(self, rngs):
        """Evaluate reports real per-modality metrics with no overall_score composite."""
        suite = MultiModalEvaluationSuite(
            modalities=["image", "text"],
            metrics=["alignment", "consistency", "quality"],
            rngs=rngs,
        )

        # Constant 1.0 vs 0.9 images have exact analytical MSE = 0.01 and PSNR = 20.0 dB.
        # Disjoint non-pad token prefixes (padded with 0 to width 50) have exact analytical
        # BLEU-1/2/4 = 0.0, ROUGE-L = 0.0, distinct-1/2 = 1.0, and avg_length = 6.0.
        gen_tokens = jnp.pad(jnp.array([4, 5, 6, 7, 8, 9], dtype=jnp.int32), (0, 44))
        ref_tokens = jnp.pad(jnp.array([10, 11, 12, 13, 14, 15], dtype=jnp.int32), (0, 44))
        generated = {
            "image": jnp.ones((4, 32, 32, 3), dtype=jnp.float32),
            "text": jnp.tile(gen_tokens[None, :], (4, 1)),
        }
        reference = {
            "image": jnp.ones((4, 32, 32, 3), dtype=jnp.float32) * 0.9,
            "text": jnp.tile(ref_tokens[None, :], (4, 1)),
        }

        metrics = suite.evaluate(generated, reference)

        assert "overall_score" not in metrics
        assert set(metrics.keys()) == {"alignment_score", "consistency_score", "quality_scores"}

        quality = metrics["quality_scores"]
        assert set(quality.keys()) == {"image", "text"}
        assert "image_quality" not in quality
        assert "text_quality" not in quality

        # Image sub-evaluator returns real MSE/PSNR/SSIM/perceptual_distance, never 0.0 fallback.
        # Derive expected values and forward-error bounds from the float32-represented inputs.
        with jax.enable_x64(True):
            gen_img64 = jnp.asarray(np.asarray(generated["image"]), dtype=jnp.float64)
            ref_img64 = jnp.asarray(np.asarray(reference["image"]), dtype=jnp.float64)
            mse_fn = lambda x, y: jnp.mean((x - y) ** 2)
            psnr_fn = lambda x, y: 10.0 * jnp.log10(1.0 / jnp.mean((x - y) ** 2))
            expected_mse = mse_fn(gen_img64, ref_img64)
            expected_psnr = psnr_fn(gen_img64, ref_img64)
            cond_mse = float(mixed_condition_number(mse_fn, gen_img64, ref_img64))
            cond_psnr = float(mixed_condition_number(psnr_fn, gen_img64, ref_img64))
        image_metrics = quality["image"]
        assert_forward_error(
            jnp.asarray(image_metrics["mse"], dtype=jnp.float32),
            expected_mse,
            condition=cond_mse,
            what="multi-modal image MSE",
        )
        assert_forward_error(
            jnp.asarray(image_metrics["psnr"], dtype=jnp.float32),
            expected_psnr,
            condition=cond_psnr,
            what="multi-modal image PSNR",
        )
        assert set(image_metrics.keys()) == {"mse", "psnr", "ssim", "perceptual_distance"}

        # Differing text sequences score 0.0 on overlap metrics, never placeholder 1.0.
        f32_eps = float(np.finfo(np.float32).eps)
        text_metrics = quality["text"]
        assert "perplexity" not in text_metrics
        assert text_metrics["bleu_1"] == 0.0
        assert text_metrics["bleu_2"] == 0.0
        assert text_metrics["bleu_4"] == 0.0
        assert text_metrics["rouge_l"] == 0.0
        assert text_metrics["distinct_1"] == 1.0
        assert text_metrics["distinct_2"] == 1.0
        assert text_metrics["avg_length"] == 6.0
        assert text_metrics["vocab_coverage"] == pytest.approx(6.0 / 10000.0, rel=4 * f32_eps)
        assert text_metrics["repetition_rate"] == 0.0

        # Identical text sequences score 1.0 on BLEU/ROUGE-L.
        identical = suite.evaluate(
            {"text": generated["text"]},
            {"text": generated["text"]},
        )
        assert set(identical["quality_scores"].keys()) == {"text"}
        assert identical["quality_scores"]["text"]["bleu_1"] == 1.0
        assert identical["quality_scores"]["text"]["rouge_l"] == 1.0

    def test_multi_modal_evaluation_rejects_wrong_rank_inputs(self, rngs):
        """Quality evaluation must require explicit batched ranks rather than guessing by ndim."""
        suite = MultiModalEvaluationSuite(
            modalities=["image", "text", "audio"],
            metrics=["quality"],
            rngs=rngs,
        )

        # A (4, 32, 32) array is ambiguous (4 grayscale images vs 1 32-channel image)
        # and must fail explicitly instead of silently adding a batch axis.
        gray_batch = jnp.ones((4, 32, 32), dtype=jnp.float32)
        with pytest.raises(ValueError, match="4D"):
            suite.evaluate({"image": gray_batch}, {"image": gray_batch * 0.9})

        valid_img = jnp.ones((1, 32, 32, 3), dtype=jnp.float32)
        with pytest.raises(ValueError, match="4D"):
            suite.evaluate({"image": valid_img}, {"image": gray_batch})

        unbatched_text = jnp.array([4, 5, 6, 0, 0], dtype=jnp.int32)
        with pytest.raises(ValueError, match="2D"):
            suite.evaluate({"text": unbatched_text}, {"text": unbatched_text})

        unbatched_audio = jnp.ones((16000,), dtype=jnp.float32)
        with pytest.raises(ValueError, match="2D"):
            suite.evaluate({"audio": unbatched_audio}, {"audio": unbatched_audio * 0.9})

    def test_multi_modal_evaluate_signature_has_no_unused_kwargs(self):
        """MultiModalEvaluationSuite.evaluate should accept only (generated, reference)."""
        params = list(inspect.signature(MultiModalEvaluationSuite.evaluate).parameters.values())
        assert [p.name for p in params] == ["self", "generated", "reference"]
        assert all(p.kind is not inspect.Parameter.VAR_KEYWORD for p in params)

    def test_projection_without_a_projector_follows_the_suite_key(self):
        """Audio has no projector: its random projection is set by the key the suite is given."""
        audio = jax.random.normal(jax.random.key(1), (4, 6))

        def project(seed: int) -> jax.Array:
            suite = MultiModalEvaluationSuite(
                modalities=["text", "audio"], alignment_dim=8, rngs=nnx.Rngs(seed)
            )
            first = suite._project("audio", audio)
            assert jnp.array_equal(first, suite._project("audio", audio))
            return first

        assert project(0).shape == (4, 8)
        assert jnp.array_equal(project(0), project(0))
        assert not jnp.array_equal(project(0), project(1))

    def test_multi_modal_text_evaluator_uses_full_text_token_defaults(self, rngs):
        """Text evaluator config should reuse the standard special-token defaults."""
        suite = MultiModalEvaluationSuite(modalities=["text"], rngs=rngs)

        text_params = suite.modality_evaluators["text"].text_params
        assert text_params["vocab_size"] == 10000
        assert text_params["max_length"] == 128
        assert text_params["pad_token_id"] == 0
        assert text_params["unk_token_id"] == 1
        assert text_params["bos_token_id"] == 2
        assert text_params["eos_token_id"] == 3
        assert text_params["handle_oov"] == "unk"

    def test_multi_modal_audio_path_is_supported_end_to_end(self, rngs):
        """The retained helper surface should support image/audio jointly."""
        modality = MultiModalModality(
            config=MultiModalModalityConfig(modalities=("image", "audio")),
            rngs=rngs,
        )

        sample = {
            "image": jnp.ones((32, 32, 3), dtype=jnp.float32),
            "audio": jnp.ones((16000,), dtype=jnp.float32),
        }
        processed = modality.process(sample)

        assert processed["fused_representation"].ndim == 1
        assert set(processed["individual_representations"]) == {"image", "audio"}

        suite = MultiModalEvaluationSuite(modalities=["image", "audio"], rngs=rngs)
        metrics = suite.evaluate(
            {"image": sample["image"][None, ...], "audio": sample["audio"][None, ...]},
            {
                "image": sample["image"][None, ...] * 0.9,
                "audio": sample["audio"][None, ...] * 0.9,
            },
        )

        with jax.enable_x64(True):
            gen_img64 = jnp.asarray(np.asarray(sample["image"][None, ...]), dtype=jnp.float64)
            ref_img64 = jnp.asarray(np.asarray(sample["image"][None, ...] * 0.9), dtype=jnp.float64)
            mse_fn = lambda x, y: jnp.mean((x - y) ** 2)
            expected_mse = mse_fn(gen_img64, ref_img64)
            cond_mse = float(mixed_condition_number(mse_fn, gen_img64, ref_img64))
            gen_aud64 = jnp.asarray(np.asarray(sample["audio"]), dtype=jnp.float64)
            ref_aud64 = jnp.asarray(np.asarray(sample["audio"] * 0.9), dtype=jnp.float64)
            sc_fn = lambda x, y: (
                jnp.linalg.norm(jnp.abs(jnp.fft.fft(y)) - jnp.abs(jnp.fft.fft(x)))
                / jnp.linalg.norm(jnp.abs(jnp.fft.fft(y)))
            )
            expected_sc = sc_fn(gen_aud64, ref_aud64)
            cond_sc = float(mixed_condition_number(sc_fn, gen_aud64, ref_aud64))
        assert "overall_score" not in metrics
        assert set(metrics["quality_scores"].keys()) == {"image", "audio"}
        assert_forward_error(
            jnp.asarray(metrics["quality_scores"]["image"]["mse"], dtype=jnp.float32),
            expected_mse,
            condition=cond_mse,
            what="image/audio image MSE",
        )
        # Constant 1.0 vs 0.9 audio waveforms have spectral convergence |1 - 0.9| / 0.9.
        audio_metrics = metrics["quality_scores"]["audio"]
        assert "audio_quality_index" not in audio_metrics
        assert set(audio_metrics.keys()) == {
            "temporal_coherence",
            "harmonic_quality",
            "spectral_convergence",
            "log_spectral_distance",
        }
        assert_forward_error(
            jnp.asarray(audio_metrics["spectral_convergence"], dtype=jnp.float32),
            expected_sc,
            condition=cond_sc,
            what="image/audio spectral convergence",
        )

    def test_each_evaluator_gets_the_config_it_declares(self, rngs):
        """The evaluation suite builds every evaluator with its own config type."""
        suite = MultiModalEvaluationSuite(modalities=["image", "text", "audio"], rngs=rngs)

        config_types = {name: type(e.config) for name, e in suite.modality_evaluators.items()}
        assert config_types == {
            "image": ImageModalityConfig,
            "text": ModalityConfig,
            "audio": AudioModalityConfig,
        }

    def test_multi_modal_evaluation_rejects_unsupported_modalities(self, rngs):
        """Evaluation should fail explicitly on unsupported helper modalities."""
        with pytest.raises(ValueError, match="Unsupported multi-modal helper modality"):
            MultiModalEvaluationSuite(modalities=["image", "protein"], rngs=rngs)

    def test_compute_multi_modal_metrics(self):
        """Test multi-modal metrics computation function."""
        generated = {
            "image": jnp.ones((5, 28, 28, 1)),
            "text": jnp.ones((5, 20)),
        }
        reference = {
            "image": jnp.ones((5, 28, 28, 1)) * 0.8,
            "text": jnp.ones((5, 20)) * 0.8,
        }

        metrics = compute_multi_modal_metrics(
            generated,
            reference,
            modalities=["image", "text"],
            metric_names=["mse", "alignment"],
        )

        assert "image_mse" in metrics
        assert "text_mse" in metrics
        assert "cross_modal_alignment" in metrics

    def test_multi_modal_adapter(self, rngs):
        """Test multi-modal model adapter."""
        from artifex.generative_models.modalities.multi_modal.adapters import (
            MultiModalAdapterConfig,
        )

        adapter_config = MultiModalAdapterConfig(
            name="test_adapter",
            modalities=("image", "text"),
            model_type="vae",
            shared_latent_dim=128,
        )
        adapter = MultiModalAdapter(config=adapter_config, rngs=rngs)

        # Test adaptation
        inputs = {
            "image": jnp.ones((32, 32, 3)),
            "text": jnp.ones((50,)),
        }

        outputs = adapter.encode(inputs)
        assert "latent" in outputs
        assert outputs["latent"].shape[-1] == 128

        # Test decode
        decoded = adapter.decode(outputs["latent"])
        assert "image" in decoded
        assert "text" in decoded

    def test_create_multi_modal_adapter_factory(self, rngs):
        """Test multi-modal adapter factory function."""
        from artifex.generative_models.modalities.multi_modal.adapters import (
            MultiModalAdapterConfig,
        )

        adapter_config = MultiModalAdapterConfig(
            name="multi_modal_adapter",
            modalities=("image", "audio"),
            model_type="diffusion",
            shared_latent_dim=128,
        )

        adapter = create_multi_modal_adapter(
            config=adapter_config,
            rngs=rngs,
        )

        assert adapter.model_type == "diffusion"
        assert set(adapter.modalities) == {"image", "audio"}

    def test_multi_modal_end_to_end_workflow(self, config, rngs):
        """Test complete multi-modal workflow."""
        from artifex.generative_models.modalities.multi_modal.adapters import (
            MultiModalAdapterConfig,
        )

        # Create modality
        modality = MultiModalModality(config=config, rngs=rngs)

        # Create dataset
        dataset = create_synthetic_multi_modal_dataset(
            modalities=config.modalities,
            num_samples=10,
            rngs=rngs,
        )

        # Process samples
        sample = dataset[0]
        processed = modality.process(sample)

        assert processed is not None
        assert "fused_representation" in processed

        # Create adapter using config dataclass
        adapter_config = MultiModalAdapterConfig(
            name="end_to_end_adapter",
            modalities=tuple(config.modalities),
            model_type="vae",
            shared_latent_dim=100,
        )
        adapter = create_multi_modal_adapter(
            config=adapter_config,
            rngs=rngs,
        )

        # Encode and decode
        encoded = adapter.encode(processed)
        decoded = adapter.decode(encoded["latent"])

        # Evaluate with explicitly batched reference matching decoded batch shape
        suite = MultiModalEvaluationSuite(
            modalities=config.modalities,
            rngs=rngs,
        )
        batched_reference = {
            "image": sample["image"][None, ...],
            "text": sample["text"][None, ...],
        }

        metrics = suite.evaluate(decoded, batched_reference)
        assert "overall_score" not in metrics
        assert set(metrics["quality_scores"].keys()) == {"image", "text"}

        # Independently verify image MSE and PSNR in float64 using derived condition bounds.
        with jax.enable_x64(True):
            gen_img64 = jnp.asarray(np.asarray(decoded["image"]), dtype=jnp.float64)
            ref_img64 = jnp.asarray(np.asarray(batched_reference["image"]), dtype=jnp.float64)
            mse_fn = lambda x, y: jnp.mean((x - y) ** 2)
            psnr_fn = lambda x, y: 10.0 * jnp.log10(1.0 / jnp.mean((x - y) ** 2))
            expected_mse = mse_fn(gen_img64, ref_img64)
            expected_psnr = psnr_fn(gen_img64, ref_img64)
            cond_mse = float(mixed_condition_number(mse_fn, gen_img64, ref_img64))
            cond_psnr = float(mixed_condition_number(psnr_fn, gen_img64, ref_img64))
        image_metrics = metrics["quality_scores"]["image"]
        assert_forward_error(
            jnp.asarray(image_metrics["mse"], dtype=jnp.float32),
            expected_mse,
            condition=cond_mse,
            what="end-to-end image MSE",
        )
        assert_forward_error(
            jnp.asarray(image_metrics["psnr"], dtype=jnp.float32),
            expected_psnr,
            condition=cond_psnr,
            what="end-to-end image PSNR",
        )

        # Independently verify text avg_length and vocab_coverage from non-pad tokens (pad=0).
        f32_eps = float(np.finfo(np.float32).eps)
        gen_tokens = np.asarray(decoded["text"])
        pad_id = 0
        seq = gen_tokens[0]
        pad_positions = np.flatnonzero(seq == pad_id)
        expected_len = float(pad_positions[0]) if pad_positions.size > 0 else float(seq.shape[0])
        non_pad_unique = np.unique(gen_tokens[gen_tokens != pad_id])
        text_metrics = metrics["quality_scores"]["text"]
        assert "perplexity" not in text_metrics
        assert text_metrics["avg_length"] == expected_len
        assert text_metrics["vocab_coverage"] == pytest.approx(
            float(non_pad_unique.size) / 10000.0, rel=4 * f32_eps, abs=0.0
        )

    def test_cross_modal_attention(self, rngs):
        """Test cross-modal attention mechanism."""
        from artifex.generative_models.modalities.multi_modal.representations import (
            CrossModalAttention,
        )

        attention = CrossModalAttention(
            query_dim=256,
            key_dim=256,
            value_dim=256,
            num_heads=8,
            rngs=rngs,
        )

        # Test attention between image and text
        image_features = jnp.ones((10, 256))  # 10 patches
        text_features = jnp.ones((20, 256))  # 20 tokens

        attended = attention(
            query=image_features,
            key=text_features,
            value=text_features,
        )

        assert attended.shape == (10, 256)

    def test_multi_modal_consistency_loss(self):
        """Test multi-modal consistency loss computation."""
        representations = {
            "image": jnp.ones((32, 256)),
            "text": jnp.ones((32, 256)) * 0.9,
            "audio": jnp.ones((32, 256)) * 0.8,
        }

        loss = multi_modal_consistency_loss(representations)
        assert loss > 0.0

    def test_modality_dropout(self, rngs):
        """Test modality dropout for robustness."""
        from artifex.generative_models.modalities.multi_modal.representations import (
            ModalityDropout,
        )

        dropout = ModalityDropout(
            modalities=["image", "text", "audio"],
            dropout_rate=0.5,
            rngs=rngs,
        )

        inputs = {
            "image": jnp.ones((256,)),
            "text": jnp.ones((256,)),
            "audio": jnp.ones((256,)),
        }

        # Test dropout
        outputs_train = dropout(inputs, rngs=rngs)
        assert len(outputs_train) <= len(inputs)  # Some modalities dropped

        # Test deterministic mode
        dropout.eval()
        outputs_eval = dropout(inputs)
        assert len(outputs_eval) == len(inputs)  # All modalities preserved

    def test_hierarchical_fusion(self, rngs):
        """Test hierarchical modality fusion."""
        from artifex.generative_models.modalities.multi_modal.representations import (
            HierarchicalFusion,
        )

        # NNX requires eager initialization - provide modality dimensions upfront
        modality_dims = {
            "image": 256,
            "text": 256,
            "audio": 128,
        }

        fusion = HierarchicalFusion(
            modality_groups=[["image", "text"], ["audio"]],
            group_fusion_dims=[512, 256],
            final_fusion_dim=768,
            modality_dims=modality_dims,
            rngs=rngs,
        )

        inputs = {
            "image": jnp.ones((256,)),
            "text": jnp.ones((256,)),
            "audio": jnp.ones((128,)),
        }

        fused = fusion(inputs)
        assert fused.shape == (768,)


class TestCrossModalAttentionDimensions:
    """CrossModalAttention must honour the key dimension it advertises.

    `key_dim` was accepted and silently dropped: every projection was built from
    `query_dim`, so attending from one modality to another of a different width
    failed inside the attention kernel instead of at construction.
    """

    @staticmethod
    def _attention(query_dim: int, key_dim: int, value_dim: int):
        from artifex.generative_models.modalities.multi_modal.representations import (
            CrossModalAttention,
        )

        return CrossModalAttention(
            query_dim=query_dim,
            key_dim=key_dim,
            value_dim=value_dim,
            num_heads=2,
            rngs=nnx.Rngs(0),
        )

    def test_attends_across_modalities_of_different_widths(self):
        """A 16-wide query must attend over an 8-wide context."""
        attention = self._attention(query_dim=16, key_dim=8, value_dim=8)

        attention.eval()
        attended = attention(
            query=jnp.ones((4, 16)),
            key=jnp.ones((6, 8)),
            value=jnp.ones((6, 8)),
        )

        assert attended.shape == (4, 16)

    def test_equal_widths_still_supported(self):
        """The common case where all three widths agree keeps working."""
        attention = self._attention(query_dim=16, key_dim=16, value_dim=16)

        attention.eval()
        attended = attention(
            query=jnp.ones((4, 16)),
            key=jnp.ones((6, 16)),
            value=jnp.ones((6, 16)),
        )

        assert attended.shape == (4, 16)

    def test_mismatched_key_and_value_widths_are_rejected(self):
        """Key and value project from one shared width, so a mismatch must fail."""
        with pytest.raises(ValueError, match="key_dim"):
            self._attention(query_dim=16, key_dim=8, value_dim=12)

    def test_preserves_batch_of_one_3d_shape(self):
        """A 3D batch-of-1 input keeps its leading batch axis."""
        attention = self._attention(query_dim=16, key_dim=8, value_dim=8)
        attention.eval()
        attended = attention(
            query=jnp.ones((1, 4, 16)),
            key=jnp.ones((1, 6, 8)),
            value=jnp.ones((1, 6, 8)),
        )
        assert attended.shape == (1, 4, 16)

    def test_mask_excludes_masked_keys_under_jit_and_grad(self):
        """Boolean attention masks exclude masked keys in 2D, 3D, and 4D forms."""
        attention = self._attention(query_dim=16, key_dim=8, value_dim=8)
        attention.eval()
        k1, k2, k3 = jax.random.split(jax.random.key(7), 3)
        q = jax.random.normal(k1, (1, 4, 16))
        k = jax.random.normal(k2, (1, 6, 8))
        v = jax.random.normal(k3, (1, 6, 8))
        k_mut = k.at[:, 4:, :].set(100.0)
        v_mut = v.at[:, 4:, :].set(-100.0)
        mask_3d = jnp.broadcast_to(
            jnp.array([True, True, True, True, False, False])[None, None, :],
            (1, 4, 6),
        )

        @nnx.jit
        def run(mod, q_in, k_in, v_in, m_in):
            return mod(q_in, k_in, v_in, mask=m_in)

        out_a = run(attention, q, k, v, mask_3d)
        out_b = run(attention, q, k_mut, v_mut, mask_3d)
        out_4d = run(attention, q, k, v, mask_3d[:, None, :, :])
        assert out_a.shape == (1, 4, 16)
        assert jnp.allclose(out_a, out_b, atol=1e-5)
        assert jnp.allclose(out_a, out_4d, atol=1e-5)

        out_2d_a = run(attention, q[0], k[0], v[0], mask_3d[0])
        out_2d_b = run(attention, q[0], k_mut[0], v_mut[0], mask_3d[0])
        assert out_2d_a.shape == (4, 16)
        assert jnp.allclose(out_2d_a, out_2d_b, atol=1e-5)
        assert jnp.allclose(out_2d_a, out_a[0], atol=1e-5)

        grad_q = jax.grad(lambda q_in: jnp.sum(attention(q_in, k, v, mask=mask_3d)))(q)
        assert jnp.all(jnp.isfinite(grad_q))

    def test_1d_mask_is_rejected(self):
        """A mask with fewer than 2 dimensions fails fast."""
        attention = self._attention(query_dim=16, key_dim=8, value_dim=8)
        attention.eval()
        with pytest.raises(ValueError, match="mask"):
            attention(
                query=jnp.ones((4, 16)),
                key=jnp.ones((6, 8)),
                value=jnp.ones((6, 8)),
                mask=jnp.ones((6,), dtype=bool),
            )


def test_modality_dropout_trains_under_jit() -> None:
    """A training-mode ``ModalityDropout`` call compiles and keeps static keys."""
    from artifex.generative_models.modalities.multi_modal.representations import ModalityDropout

    dropout = ModalityDropout(["image", "text"], rngs=nnx.Rngs(0))
    inputs = {"image": jnp.ones((2, 4)), "text": jnp.ones((2, 4))}

    @nnx.jit
    def forward(
        module: ModalityDropout, features: dict[str, jax.Array], rngs: nnx.Rngs
    ) -> dict[str, jax.Array]:
        return module(features, rngs=rngs)

    outputs = forward(dropout, inputs, nnx.Rngs(dropout=jax.random.key(0)))

    assert set(outputs.keys()) == {"image", "text"}
    assert any(bool(jnp.any(v != 0)) for v in outputs.values())
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in outputs.values())

    # Default-stream nnx.Rngs(seed) must advance/vary across seeds (never freeze to key(0)).
    many_mods = [f"m{i}" for i in range(16)]
    many_inputs = {m: jnp.ones((2, 4)) for m in many_mods}
    drop_default = ModalityDropout(many_mods, dropout_rate=0.5, rngs=nnx.Rngs(1))
    out_seed_a = forward(drop_default, many_inputs, nnx.Rngs(1))
    out_seed_b = forward(drop_default, many_inputs, nnx.Rngs(2))
    assert any(not bool(jnp.array_equal(out_seed_a[m], out_seed_b[m])) for m in many_mods)

    # Full dropout_rate=1.0 still keeps the first modality unscaled without dividing by zero,
    # and works under strict dtype promotion + debug_nans + debug_infs.
    with (
        jax.enable_x64(True),
        jax.numpy_dtype_promotion("strict"),
        jax.debug_nans(True),
        jax.debug_infs(True),
    ):
        all_drop = ModalityDropout(["image", "text"], dropout_rate=1.0, rngs=nnx.Rngs(1))
        for dt in (jnp.bfloat16, jnp.float32, jnp.float64):
            typed_in = {"image": jnp.ones((2, 4), dtype=dt), "text": jnp.ones((2, 4), dtype=dt)}
            out_all = forward(all_drop, typed_in, nnx.Rngs(dropout=jax.random.key(2)))
            assert out_all["image"].dtype == dt
            assert out_all["text"].dtype == dt
            assert bool(jnp.array_equal(out_all["image"], typed_in["image"]))
            assert bool(jnp.array_equal(out_all["text"], jnp.zeros_like(typed_in["text"])))
