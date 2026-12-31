# Changelog

All notable changes to artifex are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `artifex.generative_models.modalities.tabular.evaluation`: added optional `holdout_data` and
  `key` keyword parameters to `TabularEvaluationSuite.evaluate_batch` and
  `compute_tabular_metrics`, delegating to `calibrax.metrics.functional.generative.dcr_share` over
  every configured column shared by `reference_data` and `generated_data` (raising `ValueError`
  when `holdout_data` is missing any of those columns, and requiring an explicit PRNG `key` to
  draw equal-size subsets of `min(n_train, n_holdout)` rows without replacement from the real
  splits while keeping all generated rows when `reference_data` and `holdout_data` have unequal
  row counts) (#218).
- `artifex.generative_models.core.layers.flash_attention`: added an optional
  `chunk_size: int | None = None` batch-subbatching parameter to `flash_dot_product_attention`,
  `chunked_dot_product_attention`, and `FlashMultiHeadAttention`, validated with
  `substrax.control_flow.check_batch_size` and mapped directly with
  `substrax.control_flow.map_in_chunks` over per-batch inputs while keeping batch-1 `bias` and
  `mask` inputs whole (promoting narrow-float shared batch-1 bias above the chunk loop so its
  gradient accumulates in `float32`), avoiding `O(B * H * T * S)` temporary allocations on cuDNN
  leaves when a batch-1 bias meets a per-batch mask (#186).
- `artifex.generative_models.models.autoregressive.{transformer,wavenet}`,
  `artifex.generative_models.core.layers.{positional,transformers}`, and
  `artifex.generative_models.core.sampling.tokens`: implemented incremental cached autoregressive
  decoding with one-pass parallel prompt prefill in `TransformerAutoregressiveModel.generate_with_cache`
  (backed by `flax.nnx.MultiHeadAttention` KV caches via `init_cache`/`prefill_cache`/`decode_step`,
  bounds-checked position-offset sinusoidal and learned positional encodings, and pre-cache RoPE
  rotation via `rotate_heads` and `precompute_rope_freqs(..., positions=...)`) and
  `WaveNet.generate_fast` (one-pass causal-conv prefill plus queue-based circular buffers per
  dilated causal convolution, Paine et al. 2016, arXiv:1611.09482), projecting only the final
  prompt position's logits and sharing `decode_tokens_cached` over `jax.lax.scan` inside
  `run_in_inference_mode` (#202).
- `docs/user-guide/inference/sampling.md`, `docs/api/sampling.md`, `README.md`, `mkdocs.yml`,
  `examples/generative_models/diffusion/{compare_diffusion_samplers,cfg_inference_wrapper,caller_owned_sampling_loop}.{py,ipynb}`,
  and `docs/examples/generative_models/diffusion/*.md`: documented `DiffusionSampler`,
  `SamplerStep`, `VESDEStep`, `make_cfg_inference_fn`, and `make_scaled_sigma_inference_fn`, and
  added three runnable examples with rendered documentation pages covering fixed-NFE stepper
  swapping, classifier-free guidance as an inference wrapper, and a caller-owned
  `initialize`/`update`/`finalize` scan loop (#71).
- `artifex.generative_models.core.sampling.diffusion`, `artifex.generative_models.core.sampling.guidance`,
  and `artifex.generative_models.core.noise_schedule`: added a model-independent reverse-diffusion
  sampling architecture (`DiffusionSampler`, `DiffusionSamplerWithEarlyStopping`, `StepInfo`,
  `DiffusionStep`, `TimeSchedule`, `SamplerStep`, `sample_batch_normal`, `discrete_timesteps`,
  `DiscreteTimeSchedule`, `KarrasTimeSchedule`, `ContinuousTimeSchedule`,
  `convert_discrete_prediction`, `convert_sigma_prediction`, `scale_sigma_model_input`,
  `make_cfg_inference_fn`, `make_scaled_sigma_inference_fn`, `DDPMStep`, `DDIMStep`,
  `EDMEulerStep`, `EDMHeunStep`, `EulerAncestralStep`, `DPMSolver2MStep`, `FlowEulerStep`,
  `VESDEStep`, and `build_diffusion_sampler`) running inside a single `jax.lax.scan` (or
  `jax.lax.while_loop` with per-sample freezing) with wide `jax.random.split` PRNG trees,
  stepper-agnostic `initialize`/`update`/`finalize` transitions (including two-substage Heun,
  EDM stochastic churn per Karras et al. 2022 Algorithm 2, exact `alpha_s0 -> 0` double-where
  limits in `DPMSolver2MStep`, variance-preserving `v`-prediction conversion, and single-pass
  doubled-batch `ClassifierFreeGuidance.double_call`), `NoiseSchedule.convert_predictions`,
  Dekker-compensated `(hi, lo)` `log_alphas_cumprod` tables for float32 posterior-variance
  stability, `rescale_zero_terminal_snr` and `NoiseScheduleConfig.rescale_betas_zero_snr` (Lin
  et al., WACV 2024, Algorithm 1), and pinned `diffusers` / `k-diffusion` reference parity tests
  (#71).
- `tests/artifex/generative_models/core/layers/test_variance_mode.py` and `deploy/bench_variance.py`:
  added derived-condition regression tests (via `substrax.testing.accuracy.mixed_condition_number`)
  separating two-pass (`use_fast_variance=False`) from naive one-pass (`use_fast_variance=True`)
  across `LayerNorm`, `BatchNorm`, and `GroupNorm` under `nnx.jit`, `nnx.grad`, and `jax.vmap`
  (plus `bfloat16` dtype and transform checks), and checked in the reproducible GPU variance-mode
  benchmark script covering `two_pass`, `one_pass_naive`, `one_pass_shifted`, and
  `one_pass_chan_reduce` across the DiT-B/2, UNet, and ResNet-50 workloads (#149).
- `artifex.generative_models.core.distributions.discrete`: added an optional non-trainable
  boolean `mask: jax.Array | None = None` parameter (normalized via `substrax.math.as_bool_mask`
  and checked to broadcast to `logits.shape` without expanding batch dimensions) to `Categorical`
  and `OneHotCategorical`. Applies `jnp.where(mask, logits, jnp.finfo(logits.dtype).min)` at use
  time so trainable `logits` stay finite while masked classes receive exact zero probability and
  zero gradient, all-false masks remain finite across `float32`, `bfloat16`, and `float16`,
  `Categorical.log_prob` returns `-inf` for masked classes, and `Categorical.kl_divergence`
  returns `+inf` when `other` masks a class active in `self` (#161).

### Fixed

- `tests/artifex/generative_models/models/autoregressive/test_transformer.py`: replaced picked
  `atol=1e-6` logit checks in `test_model_reproducibility` and `test_deterministic_mode` with
  bitwise `nnx.Param` equality (plus a distinct-seed negative control) and `float64`-referenced
  `substrax.testing.accuracy.assert_forward_error` under `mixed_condition_number` (#205).

### Breaking

- `artifex.benchmarks.metrics.image.LPIPSMetric` and `create_lpips_metric`: delegated directly
  to `calibrax.metrics.plugins.image.LPIPSMetric.compute_from_images` (requiring
  `calibrax[vision]>=0.1.42,<0.1.43`), removed `_demo_perceptual_distance`,
  `_demo_perceptual_distances`, and `mock_implementation`, and updated `MultiBetaVAEBenchmark`
  and its tests and docs to use the reference Calibrax LPIPS backend (#222).
- `artifex.generative_models.modalities.image.evaluation`: removed the hand-made Sobel/intensity/variance
  `PerceptualDistanceMetric` stand-in and dropped `"perceptual_distance"` from
  `ImageEvaluationSuite`'s default metric set (now `["mse", "psnr", "ssim"]`); learned perceptual
  similarity is provided by `calibrax.metrics.plugins.image.LPIPSMetric` (#217).
- `artifex.generative_models.modalities.tabular.evaluation` and
  `artifex.generative_models.modalities.base`: `TabularEvaluationSuite.evaluate_batch` now raises
  `ValueError` when `reference_data is None` instead of returning hardcoded placeholder scores
  (`quality_score=0.8`, `diversity_score=0.7`), raises `TypeError` for non-dict inputs instead of
  wrapping arrays under a synthetic `"feature"` key, reports Calibrax metrics only
  (`ks_distance_<feature>`, `correlation_preservation`, and whole-record mixed-type `dcr_score`
  and `memorization_score` passing all configured columns with the discrete `categorical` mask,
  omitting keys whose required shared features are absent and removing the ad-hoc `overall_quality`
  composite), raises sibling ranges to `calibrax>=0.1.42,<0.1.43` and `datarax>=0.1.31,<0.1.32`,
  and deletes its uncalled private helpers (`_chi2_statistic`, `_compute_overall_quality`,
  `_compute_correlation_score`, `_compute_distribution_score`, `_compute_privacy_score`,
  `_compute_distribution_metrics`, `_compute_feature_metrics`, `_compute_feature_coverage`,
  `_compute_range_preservation`); deleted the uncalled placeholder
  `BaseEvaluationSuite.compute_diversity_metrics` (#212).
- `artifex.generative_models.modalities.{multi_modal,text,audio}.evaluation`:
  `MultiModalEvaluationSuite.evaluate` now requires explicitly batched inputs per modality (4D
  images, 2D text token batches, 2D audio waveform batches), drops the unused `**kwargs` parameter,
  and reports each modality's real sub-evaluator metrics under `results["quality_scores"][modality]`
  (omitting `None` fields generically), removing the hardcoded `text_quality = 1.0` placeholder, the
  `overall_score -> 0.0` defaults, the dead `1 / (1 + mse)` fallback, and the unweighted
  `_compute_overall_score` / `results["overall_score"]` composite. In the modality sub-evaluators,
  `TextMetrics` fields `bleu_1`, `bleu_2`, `bleu_4`, `rouge_l`, and `perplexity` are now
  `float | None` and return `None` when not computed (instead of `0.0`), and
  `AudioEvaluationSuite.evaluate_generation_quality` (and `compute_audio_metrics`) no longer returns
  the unweighted `audio_quality_index` composite (#214).
- `artifex.generative_models.models.gan.stylegan3`,
  `artifex.generative_models.core.configuration.network_configs`,
  `artifex.benchmarks.suites.stylegan3_suite`, `artifex.benchmarks.metrics.style_metrics`, and
  `artifex.benchmarks.datasets.ffhq`: removed the StyleGAN3 model module (`MappingNetwork`,
  `StyleModulatedConv`, `SynthesisBlock`, `SynthesisNetwork`, `StyleGAN3Generator`,
  `StyleGAN3Discriminator`), its configuration classes (`StyleGAN3GeneratorConfig`,
  `StyleGAN3DiscriminatorConfig`), its benchmark suite (`StyleGAN3BenchmarkConfig`,
  `StyleGAN3Benchmark`, `StyleGAN3Suite`, `create_stylegan3_demo`), its style metrics module
  (`InceptionV3Feature`, `StyleMixingMetric`, `FewShotAdaptationMetric`, `EquivarianceMetric`,
  `StyleGANMetrics`), and the mock FFHQ dataset module (`FFHQDataset` and the duplicate mock
  `CelebADataset`; the real `CelebADataset` in `artifex.benchmarks.datasets.celeba` and
  `artifex.benchmarks.datasets.celeba_hub` is retained). The removed model scaled inputs instead of
  modulating and demodulating convolution weights, used bilinear resampling and plain `leaky_relu`
  without filtered resampling, started from a learned constant instead of Fourier features, did not
  track `w_avg` for truncation, and used a plain `Conv`/`Linear` discriminator; its benchmark
  returned hardcoded training constants and zero-valued metrics (#208).
- `artifex.generative_models.core.layers.{attention_backend,flash_attention}`: defaulted
  `select_attention_backend`, `flash_dot_product_attention`, and
  `FlashMultiHeadAttention` to `AttentionBackend.XLA` (`score_matrix_budget_bytes=None`, matching
  `jax.nn.dot_product_attention(implementation=None)` in `jax 0.12.1` and Flax
  `MultiHeadAttention`), switching eligible half-precision GPU calls to `AttentionBackend.CUDNN`
  only when the caller supplies a non-`None` `score_matrix_budget_bytes` strictly below one
  forward score matrix at the traced shape (`xla_score_matrix_bytes`, per-example under
  `jax.vmap`; pass `0` to opt into cuDNN for any positive eligible shape) (#200).
- `artifex.generative_models.training.trainer`: removed `Trainer.validate_step` (which mutated
  `Trainer.rng` via `jax.random.split` during validation) and the write-only `Trainer.val_metrics`
  list; use `Trainer.evaluate(data, batch_size)`, which folds `"evaluate"` and each batch index
  into `self.rng` without advancing training randomness (#183).
- `artifex.benchmarks`: deleted the compatibility re-export module
  `artifex.benchmarks.protein_model_adapters` and its documentation page
  `docs/benchmarks/protein_model_adapters.md`; import `ProteinPointCloudAdapter` directly from
  `artifex.benchmarks.model_adapters.protein_adapters` (#198).
- `artifex.generative_models.models.diffusion`, `artifex.generative_models.core.noise_schedule`,
  `artifex.generative_models.core.configuration.inference_config`, and
  `artifex.generative_models.factory.builders.diffusion`: deleted the duplicate `DDPMScheduler`
  class from `stable_diffusion_pipeline.py` (switching its RNG lookup to `SAMPLE_STREAM`) and
  routed `DiffusionModel`, `DDPMModel`, `DDIMModel`, `LDMModel` (now stochastic by default with
  `scheduler`/`steps`/`eta` support), `DiTModel` (defaulting `sample(num_steps)` to
  `noise_schedule.num_timesteps` instead of `1000`, running `learn_sigma` CFG in a single doubled
  `2B` pass via `ClassifierFreeGuidance.double_call`, and deleting unjittable `DiTModel.sample_step`),
  `ScoreDiffusionModel` (via `VESDEStep` and `SAMPLE_STREAM` instead of a separate `"noise"`
  stream), and `StableDiffusionPipeline` through the shared `DiffusionSampler` and `NoiseSchedule`
  (`jax.lax.scan`, removing unrolled Python sampling loops and inline linear beta recomputation in
  `DiTModel`); consolidated discrete prediction conversion onto `NoiseSchedule.convert_predictions`
  and deleted `_predictions_from_model_output`, `_sampling_predictions`, `_ddim_step_from_key`, and
  `_ddim_levels`; switched DDIM `"linspace"` levels from truncating `linspace` to `np.round`;
  deleted unread `guidance_scale`, `intermediate_step_interval`, and fixed-seed `seed` fields from
  `DiffusionInferenceConfig`; moved `karras_sigmas` from `models.diffusion.consistency` (and
  `models.diffusion`) to `core.noise_schedule`; added `DiTConfig.model_type = "dit"` and
  most-specific-first `DiffusionBuilder` dispatch across all seven diffusion config types
  (`StableDiffusionConfig`, `LatentDiffusionConfig`, `DDIMConfig`, `DiTConfig`, `DDPMConfig`,
  `ScoreDiffusionConfig`, `DiffusionConfig`); honored explicit `steps` in
  `DDPMModel.sample(scheduler="ddpm", steps=...)`; and switched model sampling initial noise to
  batch-size-independent `sample_batch_normal` (per-sample `jax.random.fold_in`) (#71).
- `artifex.benchmarks`, `artifex.data.protein`, `artifex.generative_models.core.layers.kan`,
  `artifex.generative_models.extensions.protein`, `artifex.generative_models.modalities`,
  `artifex.generative_models.models`, and `artifex.generative_models.training`: removed all
  runtime fixed-seed `jax.random.key(0)` / `PRNGKey(0)` / `nnx.Rngs(0)` / `nnx.Rngs(42)` /
  `nnx.Rngs()` fallbacks and integer seed defaults across `create_gaussian_mixture`,
  `create_image_dataset`, `load_celeba`, `create_synthetic_protein_dataset`,
  `PrecisionRecallBenchmark`, `measure_inference_latency`, `LatencyBenchmark`,
  `OptimizationBenchmark`, `TrainingConvergenceBenchmark`, `OptimizerComparisonBenchmark`,
  `ProteinStructureBenchmark`, `ProteinBenchmarkSuite`, `SineKANLayer.update_grid`,
  `ProteinMixinExtension`, `MultiModalEvaluationSuite`, `ProteinModality.get_extensions`,
  `generate_synthetic_tabular_data`, `create_synthetic_tabular_dataset`,
  `create_simple_tabular_dataset`, `generate_synthetic_timeseries`,
  `create_synthetic_timeseries_dataset`, `create_simple_timeseries_dataset`, `AutoregressiveModel`,
  `PixelCNN`, `GraphModel`, `MeshModel`, `PointCloudModel`, `VoxelModel`, `create_data_pipeline`,
  and `Trainer` (which now require explicit `rngs`, `rng`, `key`, `seed`, or `random_seed`
  arguments); geometric model sampling and `x is None` generation paths now draw from
  `self.rng_collection` (`substrax.rng.SAMPLE_STREAM`) instead of `params`, `Trainer.evaluate`
  derives evaluation keys via `substrax.rng.fold_in_name` without mutating `self.rng`, and unused
  `rngs` parameters were removed from deterministic `BaseEvaluationSuite`,
  `TabularEvaluationSuite`, `TimeseriesEvaluationSuite`, `TextEvaluationSuite`, and
  `compute_text_metrics` (#168).
- `artifex.benchmarks` and `artifex.generative_models.core.protocols.metrics`: removed stored
  `self.rngs` state from `MetricBase`, `BenchmarkBase`, `ShapeNetDataset`,
  `SyntheticProteinDataset`, `FIDMetric`, `ISMetric`, `MockInceptionModel`,
  `PointCloudGenerationBenchmark`, `GeometricBenchmarkSuite`, and `MultiBetaVAEBenchmark`.
  `MetricBase.__init__` and `GeometricBenchmarkSuite.__init__` no longer accept `rngs`;
  `BenchmarkBase._setup_benchmark_components(*, rngs)`, `ShapeNetDataset.get_batch`,
  `SyntheticProteinDataset.get_batch`, `PointCloudGenerationBenchmark` (`run`, `run_training`,
  `run_evaluation`), `GeometricBenchmarkSuite.run_all_benchmarks`, and `MultiBetaVAEBenchmark.run`
  now require explicit call-time `rngs` (#168).
- `artifex.generative_models.models.flow`: removed unused `rngs` parameters from deterministic
  normalizing-flow methods (`forward`, `inverse`, `log_prob`, `loss_fn`, `__call__`, and
  `_scale_and_translate`) across `FlowLayer`, `NormalizingFlow`, `RealNVP`, `CouplingLayer`,
  `ConditionalCouplingLayer`, `ConditionalNormalizingFlow`, `Glow`, `GlowBlock`, `ActNormLayer`,
  `InvertibleConv1x1`, `AffineCouplingLayer`, `MAF`, `MAFLayer`, `IAF`, `IAFLayer`,
  `NeuralSplineFlow`, and `SplineCouplingLayer`; removed fixed-seed runtime fallbacks from
  `ActNormLayer`, `InvertibleConv1x1`, `AffineCouplingLayer`, `GlowBlock`, `Glow`, `MAF`, `IAF`,
  and `create_made` so initialization and stochastic sampling require explicit `nnx.Rngs` (#168).
- `artifex.generative_models.core.configuration.geometric_config.MeshConfig` and
  `artifex.generative_models.models.geometric.mesh.MeshModel`: replaced the zero-padded
  latitude-longitude sphere placeholder and `num_vertices` config field with a closed,
  unit-norm subdivided icosphere template parameterized by `subdivision_level: int = 3`
  (`10 * 4**level + 2` vertices and `20 * 4**level` outward-oriented triangular faces,
  matching `pytorch3d.utils.ico_sphere` and `trimesh.creation.icosphere`) built in NumPy at
  construction, with read-only derived `num_vertices`. Default vertex count changes from
  `2048` (dataclass default) and `512` (`mesh.yaml`) to `642`, changing the deformation
  head output size `num_vertices * 3` and invalidating existing `MeshModel` checkpoints
  (#145).
- `artifex.generative_models.core.configuration.validation`: `validate_positive_int` and
  `validate_non_negative_int` now reject `bool` and non-`int` values (such as `float` or
  `numpy.integer`, e.g. `2.5` or `np.int64(3)`) with `TypeError` across all configuration
  and model call sites (#145).
- `artifex.generative_models`: removed stored `self.rngs` attributes from `GenerativeModel`,
  all model families (`VAE`, `ConditionalVAE`, `VQVAE`, `DiffusionModel`, `DDPMModel`, `DDIMModel`,
  `DiTModel`, `LDMModel`, `ScoreDiffusionModel`, `StableDiffusionModel`,
  `StableDiffusionPipeline`, `EBM`, `DeepEBM`, `NormalizingFlow`, `Glow`, `RealNVP`,
  `ConditionalNormalizingFlow`, `GAN`, `ConditionalGAN`, `DCGAN`, `WGAN`, `AutoregressiveModel`,
  `PixelCNN`, `TransformerAutoregressiveModel`, `WaveNet`, `BaseAudioModel`, `WaveNetAudioModel`,
  `AudioDiffusionModel`, `GraphModel`, `ProteinGraphModel`, `ProteinPointCloudModel`), and
  modality representations and evaluation suites (`ImageModality`, `AugmentationProcessor`,
  `ModalityDropout`, `MultiModalModality`, `TabularModality`, `TextModality`, `BaseModality`).
  Drawing classes declare `rng_collection` (`SAMPLE_STREAM` or `DROPOUT_STREAM`) and draw via
  `substrax.rng.stream_key`; drawing methods (`sample`, `generate`, `reparameterize`,
  `forward_diffusion`, `p_sample`, `loss_fn`, `train_step`, `sample_from_buffer`,
  `generator_objective`, `discriminator_objective`, `sample_with_conditioning`,
  `conditional_generate`, `protein_sample`) require a keyword-only `rngs: nnx.Rngs` argument and
  raise `TypeError` for missing or non-`nnx.Rngs` values. `VAE`, `ConditionalVAE`, and `LDMModel`
  implement `set_view(deterministic=...)`, branch only on `self.deterministic` (`deterministic` in
  `reconstruct`), and raise `TypeError` when called in training mode without `rngs`.
  `VAETrainer.train_step` and `VAEObjective.__call__` require a JAX PRNG key validated with
  `substrax.rng.require_key` so training evaluates the sampled ELBO estimator. Removed swallowed
  `**kwargs` from `VAE.generate`, `ConditionalVAE.{sample,generate}`,
  `NormalizingFlow.{sample,generate}`, `Glow.{sample,generate}`, `RealNVP.generate`,
  `ConditionalNormalizingFlow.generate`, `BaseAudioModel.generate`, and
  `WaveNetAudioModel.generate`. `DiffusionModel.q_sample` and
  `StableDiffusionModel.forward_diffusion` now require an explicit `noise` array (matching
  diffusers `DDPMScheduler.add_noise`) instead of drawing noise internally; `DDPMModel._ddim_step`
  and `DiTModel.sample_step` validate call-time `rngs` explicitly without `cast`. Updated all NNX
  conformance cases, tests, docs, and examples.
- `artifex.generative_models.core.layers`: deleted duplicate attention-mask helpers
  `create_causal_mask`, `create_attention_mask`, and `apply_causal_mask` from
  `core.layers.causal` and `core.layers.__init__`, deleted `create_attention_mask` from
  `core.layers.transformers`, and deleted `TextProcessor.create_causal_mask` from
  `modalities.text.representations` in favor of Flax NNX's boolean mask builders
  (`nnx.make_causal_mask`, `nnx.make_attention_mask`, and `nnx.combine_masks` with
  `dtype=jnp.bool_`) (#170). Moved `TransformerEncoderBlock`, `TransformerDecoderBlock`, and
  `TransformerAutoregressiveModel` onto Flax NNX boolean masks.
- `artifex.generative_models.core.distributions.{discrete,mixture}`: parameterized `Bernoulli`
  and `Categorical` exclusively on unconstrained finite `logits = nnx.Param(...)` (replacing
  raw `probs = nnx.Param(...)` so optimizer updates stay on the probability simplex and
  changing the NNX parameter path from `probs` to `logits`), exposed `probs` as a computed
  property (`jax.nn.sigmoid` / `jax.nn.softmax`), refused boundary or non-finite probabilities
  (outside `(0, 1)` for `Bernoulli`, not strictly positive and finite for `Categorical` and
  `MixtureOfGaussians` weights) and non-finite `logits` both eagerly and under `nnx.jit` via
  `substrax.control_flow.errors.error_if` (since `+-inf` logits produce `NaN` under weight
  decay such as `optax.adamw` and on Bernoulli entropy/KL gradients), and fixed batched
  `Categorical.mode` to take `argmax` along `axis=-1` (#144).
- `artifex.generative_models.models.flow.glow`: initialized `ActNormLayer` parameters eagerly at
  full `(1, 1, 1, C)` rank (previously `(1, 1, C)`, breaking earlier checkpoints), replaced
  `AffineCouplingLayer`'s lazy dense subnetwork with an eagerly built convolutional subnetwork
  whose output convolution is zero-initialized per Kingma & Dhariwal (2018, section 3.3)
  (breaking earlier checkpoints), removed `ActNormLayer.initialized` and implicit first-call
  initialization in favor of explicit pre-training `initialize_from_data(x)` on `ActNormLayer`,
  `GlowBlock`, and `Glow`, rejected single-channel `GlowConfig.image_shape` at validation, and
  turned all 12 Glow NNX conformance xfails into passing checks (#141).
- `artifex.generative_models.training` and `artifex.generative_models.extensions.base.constraints`:
  deleted `training.rl.utils.masked_mean` (and its re-exports from `training` and `training.rl`)
  and `extensions.base.constraints._masked_mean`, switching all callers onto
  `substrax.math.masked_mean` so inactive masked positions holding non-finite values are excluded
  via `jnp.where` and empty masks return `0.0` with exact `0.0` gradient under `jax.debug_nans`.
  Because `substrax.math.masked_mean` treats masks as boolean (`mask > 0`, matching
  `numpy.mean(where=...)`) rather than scalar weights, fractional mask entries now count as fully
  active (unweighted) in `masked_normalize`, `compute_masked_policy_entropy`,
  `compute_masked_kl_divergence`, `compute_masked_clipped_surrogate_loss`, and
  `_IntervalConstraint.loss_fn` (`BoxConstraintExtension` / `FlatBottomConstraintExtension` with
  `mask_key`).
- `artifex.generative_models.core.configuration.validation`: deleted local
  `validate_positive_int` and `validate_non_negative_int` and migrated all 24 configuration,
  modality, backbone, energy, and callback call sites onto
  `substrax.validation.{validate_positive_int,validate_non_negative_int}`, storing the returned
  Python `int` at every site. Callers now accept PEP 357 `__index__` integers (such as
  `numpy.integer` and concrete scalar integer JAX arrays) normalized to plain `int`, reject
  `bool`, `float`, non-scalar arrays, and traced JAX values with `TypeError`, and raise the shared
  `ValueError` messages (`must be a positive integer >= 1` / `must be a non-negative integer >= 0`).
- `artifex.generative_models.extensions.protein.constraints` and
  `artifex.generative_models.modalities.protein.losses`: computed peptide bond lengths
  (`distances["C-N"]`) and peptide bond angles (`bond_angles["CA-C-N"]`) over residues `[:-1]`
  with shape `[..., n - 1]` (removing the placeholder zero at the final residue), validated
  `atom_mask` rank/shape in one shared `_validate_atom_mask` helper raising `ValueError` for
  incompatible masks (pass residue masks as `mask[..., None]`), switched all masked protein
  geometry metrics and losses (`create_rmsd_loss`, `create_backbone_loss`, `create_dihedral_loss`)
  onto `substrax.math.masked_mean` (so fractional `atom_mask` entries now follow boolean
  `mask > 0` unweighted semantics instead of scalar-weighted `_mean_over_valid`), and replaced
  `jnp.sqrt` with `substrax.math.safe_sqrt` in `create_rmsd_loss` so gradients at
  `pred == target` are exact zero instead of `NaN` (#109).

### Added

- `artifex.generative_models.core.layers.flash_attention` and `tests/artifex/generative_models/core/layers/test_flash_attention.py`: documented per-path eager `jax.debug_nans(True)` behavior on masked non-finite biases in `flash_dot_product_attention`, `chunked_dot_product_attention`, and `_run_strict_narrow_attention_leaf`, pinned 15 explicit caller-parameterized CPU rows across `float32`, `bfloat16`, and `float16` under `standard` and `strict` promotion, and pinned the GPU cuDNN quiet path in `TestFusedBackendOnGpu`.
- `tests/artifex/generative_models/core/layers/test_flash_attention.py`: added cross-path masked non-finite bias contract tests comparing masked `NaN` biases against random finite biases for outputs, Q/K/V gradients, live bias-gradient entries, and exact `0.0` masked bias gradients under `jax.jit`, `jax.grad`, `jax.vmap`, and `jit` `jax.debug_nans(True)` (extending #151).
- `tests/artifex/generative_models/models/flow/test_coupling_gradients.py`: added `float64`
  first- and second-order `jax.test_util.check_grads` (`modes=("fwd", "rev")`) and transform
  (`jit`, `vmap`, `jacfwd`, `jacrev`, `nnx.jit`, `slogdet`) verification across `CouplingLayer`,
  `ConditionalCouplingLayer`, and `SplineCouplingLayer` for both checkerboard and channel-wise
  masks.

### Changed

- `README.md`, `docs/index.md`, `docs/getting-started/quickstart.{md,py,ipynb}`, and
  `tests/artifex/repo_contracts/test_onboarding_documentation_contracts.py`: refreshed onboarding
  metadata, badges (`Python 3.12+`, `JAX 0.12.1+`), BibTeX version entries, and live feature
  summaries (`PatchGANDiscriminator`, `ConsistencyModel`, `FlowMatchingModel`, `ViTEncoder`,
  `Perceiver`, `PerceiverResampler`, `Trainer.train_step`/`Trainer.evaluate`, RL trainers, tabular
  privacy evaluation, and `substrax.rng` stream constants); converted all 28 repo-relative links in
  `README.md` to absolute GitHub URLs for PyPI rendering; aligned `quickstart.md` with the 60-epoch
  MLP VAE recipe in `quickstart.py` and `quickstart.ipynb` using `substrax.rng.SAMPLE_STREAM`,
  `kl_warmup_steps=num_samples // BATCH_SIZE`, and Datarax ArrayRecord preparation / `MemorySource`
  usage; and strengthened `test_onboarding_documentation_contracts.py` with exact comparisons
  against `pyproject.toml`, live exports, `datarax.sources`, and absolute README link targets
  (#94).
- `artifex.generative_models.core.distributions.base`: deleted uncalled
  `Distribution._memory_efficient_vmap` (which duplicated `substrax.control_flow.map_in_chunks`
  and dropped keyword arguments on its chunked branch).
- `artifex.generative_models.models.{diffusion,energy}`: replaced all 9 string-literal
  `stream_key(rngs, "noise"|"timestep")` draws (`diffusion/{base,ddpm,latent,score,stable_diffusion}.py`
  and `energy/ebm.py`) with `substrax.rng.NOISE_STREAM` and `substrax.rng.TIMESTEP_STREAM`.
- Dependencies and `.github/workflows/publish.yml`: raised sibling dependency ranges to
  `substrax>=0.1.55,<0.1.56` (core and `test` extra), `calibrax>=0.1.41,<0.1.42`, and
  `datarax>=0.1.29,<0.1.30`; capped `jax>=0.12.1,<0.12.2` and `jaxlib>=0.12.1,<0.12.2`
  (core and `cuda12` extra) until a Flax release ships commit `b3243f77` for
  `google/flax#5709` (tracked in `avitai/substrax#186`); relocked `uv.lock`; and added the
  `verify-fresh-install` unlocked wheel import gate before upload in `publish.yml`.
- `tests`: audited all 92 `assert not hasattr(...)` sites, 11 `pytest.raises(ModuleNotFoundError)`
  removed-module import tests, and removed-name absence checks (`inspect.signature`, `find_spec`,
  deleted-file `.exists()`, removed-command `--help`, and unknown-kwarg `TypeError` tests) across
  `tests/`, replacing retained checks with positive equality assertions (exact signatures, `__all__`
  exports, CLI groups, script flags, `nnx.Param` paths, and `__slots__` tuples), pruning stale
  `.test_durations` entries, and adding an AST guard with positive controls in
  `tests/artifex/repo_contracts/test_no_removed_symbol_absence_contracts.py` (#184).
- `scripts/README.md`, `docs/api/{core/base,models/diffusion,models/vae,models/ebm,sampling}.md`,
  `src/artifex/generative_models/{core,models/energy}/base.py`, and `tests/artifex/repo_contracts`:
  documented all retained scripts under `scripts/`, migrated five hand-written API pages onto
  `mkdocstrings` `:::` directives and runnable `test_page_code_blocks.py` checks (annotating
  `**kwargs: Any` on `GenerativeModel` and `EnergyBasedModel.loss_fn` for strict `griffe` docs
  builds), extended global doc import and config checks to cover all `examples/**/*.py` scripts,
  and replaced removed-name doc ban lists, exists-only file checks, and negative export/file/field
  absence assertions with exact inventory, environment-variable, `__all__`, signature, and
  dataclass-field contracts (#197).
- `docs/api/training/trainer.md`, `docs/training/{checkpoint,logging,profiling,flow_trainer,gan_trainer,energy_trainer,dpo,grpo,ppo,reinforce}.md`, `docs/user-guide/training/rl-training.md`, and `tests/artifex/repo_contracts/test_{training,rl}_surface_contracts.py`, `test_page_code_blocks.py`: migrated hand-written training and RL API reference pages onto `mkdocstrings` `:::` directives validated by `mkdocs build --strict`, replaced the 11 `forbidden_tokens` string lists with live `mkdocstrings` directive contracts, made the training and RL markdown Python blocks self-contained and runnable, and added all 9 pages to `test_page_code_blocks.py` running in isolated `tmp_path` working directories (#193).
- `tests/artifex/generative_models/core/layers/test_flash_attention.py`: split the retained
  non-jaxpr checks from
  `test_unit_and_nested_outer_batches_avoid_cubic_bias_broadcast_across_all_backends` into three
  standalone tests (`test_strict_bfloat16_keeps_operands_narrow_and_accumulates_in_float32`,
  `test_cudnn_dispatch_passes_one_bias_slice_per_outer_batch`, and
  `test_unit_and_nested_outer_batches_match_float64_reference_with_gradients`) without changing
  any assertion or bound.
- `artifex.generative_models.core.layers.flash_attention._chunked_kv_step`: removed the redundant pre-addition `jnp.where(active_mask, b_qk, zero)` bias guard with no behavior change (the post-addition masking `where` already discards masked logits and zeroes bias, Q, and K cotangents, verified by `test_masked_nonfinite_bias_matches_clean_bias_under_jit_grad_and_vmap`).
- `scripts/check_ruff_baseline.py`: fail whenever any recorded `(path, rule)` baseline entry has
  `found != allowed` (catching stale inflated ceilings `0 < found < allowed` as well as regressions
  `found > allowed`, following Betterer's exact-match CI baseline pattern) and instruct callers to
  run `python scripts/check_ruff_baseline.py --write-baseline`; tightened the two existing stale
  entries in `quality/ruff_baseline.json` (#174).
- Updated sibling dependency pins to `substrax>=0.1.54,<0.1.55` (including
  `substrax[notebooks,testing]`), `calibrax>=0.1.40,<0.1.41`, and `datarax>=0.1.28,<0.1.29`.
- `artifex.generative_models`: switched all five `error_if` imports (`core.distributions.discrete`,
  `core.distributions.mixture`, `training.rl.adapters`, `training.rl.flow_rollout`,
  `training.trainers.flow_trainer`) and docs from private `substrax.control_flow.errors.error_if`
  to public `substrax.control_flow.error_if`.
- `docs/user-guide/models`: moved the six-model KL weight and posterior collapse study from
  `vae-guide.md` to a standalone runnable companion page `vae-kl-regularization.md`, keeping all
  14-epoch training runs and outputs intact while bringing each page's fresh-interpreter runtime
  comfortably inside the 60 s CI child-process budget.
- `artifex.generative_models.training.trainers.vae_trainer`: store `VAETrainer` scalar schedule
  hyperparameters (`beta`, `kl_warmup_steps`, `cyclical_period`) as plain `jax.Array` attributes
  so multi-run sweeps across `beta` or annealing durations lower to identical XLA HLO and hit
  JAX's persistent compilation cache (stored under `extensions["objective"]` in checkpoints,
  following `optax.inject_hyperparams`); enable a scoped persistent compilation cache around the
  four-run `beta` sweep in `docs/user-guide/models/vae-kl-regularization.md` (#171).

### Fixed

- `artifex.generative_models.training.{objective,trainer}`: switched `evaluate_objective` onto
  `core.sampling.inference.inference_view` over its cloned `(model, objective)` pair so evaluation
  disables dropout and uses stored running statistics for normalization layers without mutating
  model, objective, or RNG state, compiled `Trainer.evaluate` once per batch shape through a lazy
  per-trainer `@nnx.jit` step, transferred per-batch metrics once via `jax.device_get` followed by
  host `np.stack` and float64 `np.average` (following Flax's `get_metrics` pattern without
  per-batch-count `jit(stack)` recompiles), and removed the stale
  `test_trainer_jax_compliance.py` source-regex test (#191).
- `examples/generative_models/geometric/geometric_benchmark_demo.{py,ipynb}`: ported the
  geometric benchmark demo from removed `trainer.train_step_fn`, `trainer.validate_step_fn`, and
  `trainer.state` attributes onto `Trainer.train_step`, `Trainer.evaluate`,
  `Trainer.save_checkpoint`, `nnx.state(trainer.model, nnx.Param)`, typed `EvaluationConfig`, and
  the non-interactive `Agg` matplotlib backend; switched validation and final test evaluation to
  score the full splits without replacement and omit `val_loss` when no validation split exists
  (#192).
- `artifex.generative_models.models.diffusion.stable_diffusion` and
  `artifex.generative_models.models.backbones.unet`: replaced `StableDiffusionModel`'s inline
  `float32` schedule arithmetic with `create_noise_schedule(config.noise_schedule)` and
  `self.noise_schedule.q_sample` so `sqrt_one_minus_alphas_cumprod` preserves full
  `float64`-derived accuracy at early timesteps (eliminating the `1.39e3 u` cancellation at
  `t = 0`), and computed `TimeEmbedding` sinusoidal frequencies and trig values in `float32`
  before casting once to the dense parameter dtype so `bfloat16` parameters keep all 1000
  distinct timesteps and `StableDiffusionModel.train_step` runs under
  `jax.numpy_dtype_promotion("strict")` (#169).
- `artifex.generative_models`: replaced hardcoded `-1e9` and `-1e30` mask floors with
  `jnp.finfo(dtype).min` in `core.layers.causal` (`create_attention_mask`, `apply_causal_mask`),
  `extensions.nlp.embeddings.TextEmbeddings` (max pooling via `jnp.where`), and
  `training.trainers.flow_trainer.FlowTrainer` (Sinkhorn OT categorical logits), preventing
  `-inf` overflow and `NaN` gradients in `float16`; fixed `CLIPTextEncoder` to pass a boolean
  keep-mask to `TransformerEncoder` (`nnx.MultiHeadAttention` applies `jnp.finfo(dtype).min`
  internally) instead of an inverted additive `-1e9` bias.
- `artifex.generative_models.core.layers.flash_attention`: zero masked bias entries before invoking the cuDNN FlashAttention kernel so `NaN` or `inf` values at masked key positions cannot poison outputs or gradients (#151).
- `artifex.generative_models.core.sampling.effective_sample_size`: cast input chains via `substrax.math.working_float_dtype(..., min_dtype=jnp.float64)` before BlackJAX RFFT evaluation so `bfloat16`/`float16` chains and strict `x64` runs succeed cleanly, and mark any parameter containing non-finite draws (`NaN` or `±inf`) as `NaN` rather than `0.0` (#152).
- `artifex.generative_models.extensions.base.constraints.PotentialGuidanceExtension.clip`: switched from `safe_norm` to `substrax.math.scaled_norm` so gradients with norms above `1.8e19` in `float32` scale cleanly instead of overflowing to `inf` and zeroing out (#153).
- `artifex.generative_models.models.flow.base.create_coupling_mask`: built `"checkerboard"`
  masks spatially as `(sum(spatial_coords) + layer_index + parity) % 2` for 2D `(H, W)` grids
  and broadcast across all channels `C` for 3D `(H, W, C)` and rank-4+ `(*spatial, C)` inputs
  (Dinh et al., ICLR 2017, Section 3.6) instead of flat-index parity, and added an explicit
  keyword-only `parity` parameter (adopted by `NeuralSplineFlow` in place of shifting
  `layer_index`) (#150).

### Removed

- `docs/roadmap/`: removed `docs/roadmap/planned-examples.md` and trimmed and renamed
  `docs/roadmap/planned-modules.md` to `docs/development/module-status.md` (`Module Status`),
  keeping only the shipped, experimental, and moved runtime module tables and updating `mkdocs.yml`,
  `README.md`, `docs/papers/artifex_arxiv_preprint.md`, and incoming links (#210).
- `docs/` and `mkdocs.yml`: removed 74 unshipped placeholder documentation pages across
  `docs/inference/` (34 pages), `docs/utils/` (25 pages), `docs/training/` (10 pages),
  `docs/models/` (`conditioning.md`, `stylegan.md`, `unet.md`), `docs/core/migrate_configs.md`,
  and `docs/user-guide/integrations/huggingface.md`; removed unshipped placeholder sections from
  `docs/fine_tuning/index.md`, `docs/inference/index.md`, `docs/training/index.md`,
  `docs/utils/index.md`, and `docs/models/index.md`; added mkdocstrings API reference
  `docs/models/backbones.md` for
  `artifex.generative_models.models.backbones.{unet,unet_cross_attention}`; and added
  `tests/artifex/repo_contracts/test_docs_live_surface_contracts.py` to enforce that published
  Markdown files contain no placeholder markers and reference only importable `artifex.*` modules
  and imported names (#210).
- `tests/artifex/generative_models/core/layers/test_flash_attention.py`: removed the jaxpr
  `broadcast_in_dim` count check (parts 1 and 2 and `_find_bias_expansions`) from
  `test_unit_and_nested_outer_batches_avoid_cubic_bias_broadcast_across_all_backends`, which
  passed on `2df2f5e5^` while compiled cuDNN temporary memory was already 432 MiB at `N=384`
  `bfloat16` and failed on `main` on GPU hosts; real compiled-memory testing and `chunk_size`
  subbatching are tracked in #186.
- `docs/inference/ancestral.md`: removed the stale "Coming soon" placeholder for the non-existent
  `artifex.generative_models.inference.ancestral` module, updated `README.md`,
  `docs/core/architecture.md`, `docs/api/sampling.md`, and `mkdocs.yml` to document the shipped
  sampling surface (`core.sampling.tokens` and family-owned ancestral generation) accurately, and
  added contract and distributional calibration tests (#72).
- `scripts/check_conformance_ratchet.py`: removed the dead legacy `known_failures.py` fallback
  branch, dynamic `importlib` loading, and import-time `sys.path` mutation; invoke with
  `PYTHONPATH=.` so `tests/artifex/nnx_conformance/cases.py` is imported directly (#148).

## [0.1.27] - 2026-12-23

### Breaking

- `artifex.generative_models.core.losses.divergence`: `kl_divergence`, `reverse_kl_divergence`,
  and `js_divergence` now default to `reduction="mean"` over the batch instead of summing, and
  `kl_divergence` with `eps=None` returns `inf` where `p > 0` and `q == 0` via exact
  `jax.scipy.special.rel_entr`. `wasserstein_distance` is now computed per row across batched
  inputs instead of flattening.
- `artifex.generative_models.core.layers._utils.create_norm_layer`: `"batch"` now initializes
  `nnx.BatchNorm(use_running_average=False)` (training mode by default).
- `artifex.generative_models.core.layers.resnet`: `ResNetBlock` and `BottleneckBlock` now
  default to `deterministic=None`, deferring to the module's `.train()` / `.eval()` mode so
  fresh blocks update `batch_stats` during training calls.
- `artifex.generative_models.core.layers.clifford.CliffordBatchNorm`: removed the legacy
  `deterministic` call-time keyword alias in favor of `use_running_average` and `.train()` /
  `.eval()` / `nnx.view`.
- `artifex.generative_models.core.layers.positional.RotaryPositionalEncoding`: removed in favor
  of `flax.nnx.RoPE` (retaining `rotary_dot_product_attention`; downstream `DiffBio` pins
  `avitai-artifex==0.1.20` and migration is tracked in `avitai/DiffBio#72`).
- `artifex.generative_models.core.layers.positional.PositionalEncoding`,
  `artifex.generative_models.models.flow.base.FlowLayer`, `audio.representations`, and
  `geometric.base`: abstract interface methods now carry `@abstractmethod` and cannot be
  instantiated directly without subclassing.
- `artifex.generative_models.core.protocols.metrics.MetricBase` and modality evaluation suites:
  no longer inherit from `nnx.Module`.
- `artifex.generative_models.core.distributions.MixtureOfGaussians`: stores unconstrained
  `self.logits = nnx.Param(...)` instead of raw simplex `self.weights` parameters (exposing
  normalized `weights` as a softmax property).
- `artifex.generative_models.models.flow`: coupling layers, `MADE`, `MAFLayer`, and `IAFLayer`
  require concrete host-side binary masks (`0` / `1`) and permutation orderings (`0..D-1`),
  rejecting traced masks/orders and non-binary or non-permutation inputs; `MADE.order` is now
  a `tuple[int, ...]` rather than a `jax.Array` and `MADE.inverse_order` was added;
  `RealNVP._create_mask`, `ConditionalNormalizingFlow._create_mask`, and
  `NeuralSplineFlow`'s inline alternating mask are unified in
  `artifex.generative_models.models.flow.base.create_coupling_mask`.
- `artifex.generative_models.core.noise_schedule.NoiseSchedule`: `_compute_betas` now returns a
  concrete float64 `numpy.ndarray`, and `_compute_derived_values(betas)` requires the float64
  array directly so derived float32 schedule tables stay within half a ULP.
- `PotentialGuidanceExtension(config, *, potential, scale=1.0, step_scale=None)`: the potential
  takes the timestep and must return one value per sample; the weight is the `scale` array, a
  scalar or a `(num_timesteps,)` table, in place of `guidance_scale`. The size of the final
  ascent step is the scalar `step_scale` array, in place of `PotentialGuidanceConfig.step_scale`,
  so a new size compiles nothing; `None` takes no step. `potential_grad` is split into
  `gradient` and `clip`. `modify_score`, `SamplingExtension.modify_score` and
  `SamplingExtensionConfig.guidance_scale` are removed; no sampler called them.
- `ClassifierGuidance`, `GuidedDiffusionModel`, `ConditionalDiffusionMixin`,
  `linear_guidance_schedule` and `cosine_guidance_schedule` are removed, with
  `ConditionalDiffusionConfig`, whose only reader was the mixin. Classifier guidance is a
  `ClassifierPotential` passed as `potential_guidance`, and a schedule is a weight table.
- `CleanEstimateProjector` is called as `projector(x0, *, t, alpha, sigma)`: every sampler now
  passes the signal scale `alpha` of `x_t = alpha * x0 + sigma * eps` beside `sigma`, each read
  from its own table (`sqrt_alphas_cumprod[t]` on the DDPM and DDIM samplers and the Stable
  Diffusion scheduler, `1` on the variance-exploding score and consistency samplers, `t` in
  flow matching), so a projector never recomputes it as `sqrt(1 - sigma**2)`, which cancels as
  `alpha` goes to 0. A callable projector must accept `alpha`. `sde_sampling` takes `alpha_fn`
  beside `sigma_fn`.
- `SamplingExtensionConfig.temperature`, `ConstrainedSamplingConfig` and
  `DiffusionInferenceConfig.sample_with_classifier_guidance` are removed; no code read them.
  Whether a draw is guided is whether `guidance` or `potential_guidance` is passed.
- `SamplingExtension.filter_samples` and `PotentialGuidanceExtension.filter_samples` return a
  boolean mask of shape `(batch,)` and no longer the samples. A compiled draw cannot change the
  batch's size, so the returned samples were the input unchanged; the caller selects with the
  mask. The mask was a float array before, in the default dtype for the base class and in the
  samples' dtype for `PotentialGuidanceExtension`.

### Added

- `artifex.generative_models.core.layers`: re-exported `StrictLayerNorm` and
  `call_strict_layer_norm` at the package level.
- `scripts/check_conformance_ratchet.py` and `.github/workflows/ci.yml`: added a PR-diff
  monotonic conformance ratchet enforcing that NNX conformance expected failures, inapplicable
  skips, and exemptions never grow relative to the base branch.
- `DiffusionModel.prediction` and `sample`, and both samplers of `DDPMModel` and `DDIMModel`,
  take `potential_guidance`, a `PotentialGuidanceExtension`. The epsilon prediction moves by
  `-sigma_t * w_t * g`, and x0 and v predictions by the amount that gives the same epsilon.
  `PotentialGuidanceConfig.evaluated_at` selects `"state"` (the gradient of the potential at the
  noisy state) or `"clean_estimate"` (the gradient in the state of the potential at the clean
  estimate, one vector-Jacobian product through the denoiser per step). The weight table
  `zeta * sqrt(alpha_t) / beta_t` gives the diffusion posterior sampling step. Weights, tables
  and the arrays a potential module holds are traced: new values compile nothing, and the
  samplers run under `nnx.vmap` and `jax.grad`.
- `ClassifierPotential(classifier, labels)`, classifier guidance as a potential, and the
  `Potential` protocol `potential(z, *, t)`.

### Changed

- Updated sibling dependency pins to `substrax>=0.1.53,<0.1.54`, `calibrax>=0.1.39,<0.1.40`, and
  `datarax>=0.1.27,<0.1.28`, and upgraded locked `sqlparse` (`0.6.0 -> 0.6.1`).
- `artifex.generative_models.core.layers.conditioning.StrictLayerNorm`: replaced the
  dtype-promotion mode toggle with a pure-strict two-pass normalization path defaulting to
  `use_fast_variance=False`.
- `artifex.generative_models.core.losses.divergence`: delegated all array paths of
  `kl_divergence`, `reverse_kl_divergence`, `js_divergence`, `wasserstein_distance`, and
  `energy_distance` to `calibrax` `0.1.39` (`eps=None` by default, using exact
  `jax.scipy.special.rel_entr` boundary semantics unless `eps` is explicitly specified).
- `artifex.generative_models.core.losses.regularization`: simplified state flattening and
  parameter counting to `jax.tree.leaves` / `nnx.to_flat_state`.
- `artifex.benchmarks.metrics.image.LPIPSMetric`: vectorized per-sample demo-mode perceptual
  distance calculation while keeping non-demo construction explicitly guarded until `calibrax`
  implements the reference Zhang et al. (2018) formula (`avitai/calibrax#140`).
- `artifex.generative_models.core.protocols.metrics.MetricBase` and
  `artifex.generative_models.modalities.{base,image.evaluation,multi_modal.evaluation,text.evaluation}`:
  removed `nnx.Module` inheritance from host-side evaluation metrics and suites that hold no
  JAX parameters.
- `artifex.generative_models.core.layers.positional`, `audio.representations`, `flow.base`, and
  `geometric.base`: marked abstract interface methods with `@abstractmethod`.
- `artifex.generative_models.core.layers.{conditioning,flash_attention}`,
  `models.autoregressive.transformer`, `models.backbones.perceiver`, and
  `training.rl.flow_rollout`: replaced raw boolean mask casts with `substrax.math.as_bool_mask`
  so `NaN` and negative numeric mask entries evaluate to `False`.
- `pyproject.toml` and `tests/artifex/nnx_conformance/`: enabled `xfail_strict = true`, removed
  stale optional-dependency skips, and replaced `known_failures.py` with co-located
  `CaseExpectations` validated by `substrax.testing.conformance_registry` (reducing expected
  failures from 334 to 82 and exemptions from 36 to 24).
- Adopted `substrax.math` strict-promotion helpers (`promote_dtype`, `promote_dtypes`,
  `working_float_dtype`) in `flash_attention`, `conditioning` (`modulate`,
  `AdaptiveLayerNormModulation`, `AdaLN`, `SwiGLU`), and `sampling.tokens`, with a single
  shared strict-safe `LayerNorm` helper (`call_strict_layer_norm` / `StrictLayerNorm` adapter,
  wrapping `query_ln` and `key_ln` as `query_ln.norm` / `key_ln.norm` when
  `FlashMultiHeadAttention(normalize_qk=True)` is enabled so Q/K/V/output projections and
  attention stay under strict promotion).
- `artifex.generative_models.modalities.multi_modal.representations.ModalityDropout`: contract
  change — dropped modalities are now returned as zeros with static dictionary keys so training
  calls compile under `nnx.jit`, `dropout_rate=1.0` keeps the first present modality unscaled
  without dividing by zero, and RNG keys are drawn via `stream.dropout()` (raising when neither
  `"dropout"` nor `"default"` exists instead of falling back to a constant key).
- `artifex.generative_models.core.layers.residual.Conv2DResidualBlock`: added optional
  keyword-only `dropout_rate: float = 0.0` applied inside the residual branch between `conv1`
  and `conv2` (leaving the skip connection intact), accepting keyword-only `rngs` in `__call__`.

### Removed

- `artifex.generative_models.core.layers.positional.RotaryPositionalEncoding`: retired the
  redundant wrapper in favor of `flax.nnx.RoPE` while retaining
  `rotary_dot_product_attention`.
- `artifex.generative_models.core.losses.regularization`: removed the no-op
  `DropoutRegularization` and unused `SpectralNormRegularization` classes.
- `artifex.generative_models.core.distributions`: removed host-cached `use_cache` keyword
  arguments on `Distribution.entropy` and `Distribution.kl_divergence`.

### Fixed

- Disabled fast-variance normalization (`use_fast_variance=False`) across `LayerNorm`,
  `GroupNorm`, and `BatchNorm` layers to prevent `float32` variance cancellation.
- `artifex.generative_models.models.flow`: fixed `MADE._create_masks` inequalities (`<=` for
  hidden layers, `<` for the output layer) so no hidden unit starts disconnected, and fixed
  `MAFLayer.inverse` and `IAFLayer.inverse` to iterate in ascending `made.order` rather than
  raw index order (eliminating reversed-order invertibility errors).
- `artifex.generative_models.core.layers.clifford`, `resnet`, `models.backbones.dit`, and
  `core.losses.perceptual`: honored NNX `.train()`/`.eval()` mode views, fixed
  `CliffordGroupNorm` per-sample normalization, and fixed `PerceptualLoss` default layer
  weights when `layer_weights` is omitted.
- `artifex.generative_models.core.distributions`: removed host-cached distribution state and
  exposed `MixtureOfGaussians` parameters (`locs`, `scales`, unconstrained `logits`) as
  `nnx.Param`.
- `artifex.generative_models.models.autoregressive`, `energy`, `geometric`, `extensions`, and
  `modalities`: removed duplicate `nnx.Rngs` storage, per-batch coordinate coupling in
  `GraphModel`, lazy `aa_proj` construction in `ProteinPointCloudModel`, unbatched template
  faces in `MeshModel`, non-JAX string keys in protein extension outputs, and batch-of-one rank
  drops in `ImageModality`, `TextModality`, `WaveformProcessor`, and
  `TrendDecompositionProcessor`.
- `artifex.generative_models.models.diffusion.consistency` and macOS numerical tests: fixed
  strict dtype promotion in consistency scheduling, replaced bitwise array equality in
  `test_decoding.py` with `assert_forward_error(..., condition=1.0)`, and switched
  `test_temporal.py` fixtures to rhythmic signals.
- `artifex.generative_models.core.layers.flash_attention`: unified unit leading batch axis
  squeezing (`B=(1,)`, `B=(1, 2)`, `(1, 1)`) and factored-batch peeling (`jax.vmap` on XLA,
  explicit-weights, and chunked paths; `jax.lax.map` on cuDNN) across all stateless attention
  backends, avoiding $O(B_0 B_1 H T S)$ bias broadcast materialization (e.g., $O(B H N^3)$ for
  triangle-attention shapes `(B, N, N, H, D)` with `(B, 1, H, N, N)` bias), and keeping narrow
  operands (`bfloat16`/`float16`) in their input dtype with `working_float_dtype` accumulation via
  `preferred_element_type` under `jax.numpy_dtype_promotion("strict")`.
- `artifex.generative_models.models.gan.CycleGANGenerator`: wired `dropout_rate` into each
  residual block's branch (`Conv2DResidualBlock`), accepted keyword-only `rngs` in `__call__`,
  and forwarded `rngs` from `CycleGAN` losses and objectives.
- `artifex.generative_models.core.layers.flash_attention.flash_dot_product_attention`: an
  explicit `precision` now reaches every matmul. Calls with one take flax's weights path,
  because `jax.nn.dot_product_attention` has no `precision` argument and flax's fast path drops
  it, so float32 attention had run at the default matmul precision (TF32 on GPUs from Ampere
  on). Calls without `precision` compile to the same program as before (#142).
- `artifex.generative_models.core.layers.flash_attention.flash_dot_product_attention`: a
  `dropout_rate` outside `[0, 1)`, or live dropout without `dropout_rng`, now raises
  `ValueError` on every backend, with flax's checks and messages. The fused cuDNN and chunked
  paths had accepted them (#142).
- The ancestral and DDIM samplers of `DiffusionModel`, `DDPMModel` and `DDIMModel` call
  `potential_guidance.post_process_sample` once on the samples their loop returns, inside the
  compiled draw, so a `step_scale` takes effect. No sampler called it before.
- Classifier guidance differentiates `log softmax(classifier(x_t, t))` at each sample's label,
  the log-probability of Dhariwal and Nichol (2021, Algorithm 2), and gives the classifier the
  timestep. `ClassifierGuidance` differentiated the raw logit, rescaled the input by
  `(x + 1) / 2` and gave the classifier no timestep.
- `run_in_inference_mode`: trace the array leaves of the keyword options and keep every other
  leaf static. An option holding parameters, such as an `nnx.Module` projector, a registered
  dataclass or a `jax.tree_util.Partial` with bound arrays, now reads its current values on every
  call instead of being compiled in as a constant, compiles nothing new for new values, and runs
  under `jax.grad` and `jax.vmap`; before, an array-holding option was refused as unhashable. A
  module passed as an option runs in inference mode, as the model does. Python numbers, strings,
  plain functions and the option structure stay compile-time values.

## [0.1.26] - 2026-12-21

### Added

- `artifex.generative_models.models.flow.flow_matching`: added optional
  `x0_projection: CleanEstimateProjection | CleanEstimateProjector | None = None` support to
  `FlowMatchingModel.integrate` (and forwarded from `FlowMatchingModel.sample`), projecting
  clean-endpoint estimates under `jax.numpy_dtype_promotion("strict")` and `jax.debug_nans(True)`.
- `artifex.generative_models.core.sampling.sde`: added optional
  `state_projection: CleanEstimateProjection | CleanEstimateProjector | None = None` (with
  optional `sigma_fn`) to `sde_sampling` for per-step SDE state projection under strict dtype
  promotion and `jax.debug_nans(True)`.

### Fixed

- `artifex.generative_models.core.layers.flash_attention` and
  `artifex.generative_models.core.sampling.tokens`: scope `float32+` accumulation promotion and
  explicit scalar casts so `flash_dot_product_attention`, `chunked_dot_product_attention`,
  `sample_token`, and `decode_tokens` execute cleanly under `jax.numpy_dtype_promotion("strict")`
  for `bfloat16`, `float32`, and `float64`; peel factored leading batch axes (`vmap` on
  chunked/XLA paths, `lax.map` on cuDNN) so `(B, 1, H, N, N)` pair biases avoid $O(B H N^3)$
  broadcast materialization.
- `DDPMModel._ddim_step_from_key`: eliminate pure-`float32` catastrophic cancellation in the DDIM
  direction coefficient `(1 - alpha_t_prev) - sigma_t^2` via exact algebraic factorization and
  complementary `alpha_t_prev - alpha_t` switching across high-noise timesteps (`t -> T - 1`,
  `eta = 1.0`).

### Changed

- Updated sibling dependency pins to closed ranges `substrax>=0.1.50,<0.1.51`,
  `calibrax>=0.1.37,<0.1.38`, and `datarax>=0.1.25,<0.1.26`, and upgraded locked `docutils`
  `0.22.4 -> 0.23.1` (`CVE-2026-144963`, `CVE-2026-144966`).
- Enabled CPU execution of `TestUNet2DConditionJITCompatibility.test_jit_gradient_computation`
  (restricting the `--xla_gpu_deterministic_ops` guard to GPU backends) and replaced the skipped
  2-GPU toy `pmap` test with a 2-device emulated-CPU `jax.make_mesh` + `NamedSharding` `UNet`
  SPMD test.
- `.github/actions/setup-artifex/action.yml`, `.github/workflows/build-verification.yml`,
  `.github/workflows/upstream-compat.yml`, `.github/workflows/{ci,codspeed,examples-nightly}.yml`,
  `deploy/modal_app.py`, `pyproject.toml`: bump pinned `uv` to `0.13.4` (including pinned
  reusable workflow SHAs and the Modal image), constrain PR wheel verification to exported
  `uv.lock` constraints (`-c`), add weekly unpinned fresh-PyPI wheel verification and
  `--exclude-newer false` in `upstream-compat.yml`, and configure a 7-day external
  `[tool.uv] exclude-newer` cooldown (exempting internal Avitai packages) with
  `required-version = ">=0.13.4"`.

## [0.1.25] - 2026-12-21

### Added

- Added the runtime-checkable `CleanEstimateProjector` protocol (`__call__(x0, *, t=None, sigma=None)`)
  and threaded optional call-time `x0_projection` overrides through `project_clean_estimate`,
  `DiffusionModel`, `DDPMModel`, `DDIMModel`, `ScoreDiffusionModel`, `ConsistencyModel`,
  `DDPMScheduler`, and `StableDiffusionPipeline`.
- Forwarded Flax NNX's `normalize_qk: bool = False` option on `PerceiverCrossAttentionConfig`,
  `PerceiverResamplerConfig`, `PerceiverConfig`, `DiTBlock`, and `DiffusionTransformer`.

### Breaking

- `Trainer.checkpoint_state` now omits the `"extensions"` item (and stateless extensions with zero
  pytree leaves) when no trainer extension or objective holds state, aligning with Orbax V1's
  non-empty checkpointable contract in `substrax>=0.1.47`. `Trainer.apply_checkpoint_state`
  validates required keys (including `"extensions"` and its entries whenever stateful extensions
  or a stateful objective are registered) before updating live state.
- Removed unused `Distribution._safe_log` and `Distribution._safe_div` wrappers from
  `artifex.generative_models.core.distributions.base` in favor of `substrax.math.safe_log` and
  `substrax.math.safe_divide`.

### Changed

- Updated Avitai sibling dependencies to closed patch ranges (`substrax>=0.1.47,<0.1.48`,
  `calibrax>=0.1.35,<0.1.36`, `datarax>=0.1.23,<0.1.24`) and aligned minimum runtime floors with
  the `jax>=0.12.1`, `optax>=0.2.9`, `orbax-checkpoint>=0.12.13` stack.
- Migrated `maximum_mean_discrepancy` in `artifex.generative_models.core.losses.divergence` to
  delegate all kernels (`rbf`, `linear`, `polynomial`) to `calibrax.metrics.functional.divergence.mmd`
  with `calibrax.metrics.kernels.GaussianKernel` and `PolynomialKernel`.
- Made `BaseConfig` and its pure-dataclass subclasses hashable by excluding non-functional
  `metadata` from hashing and equality (`hash=False, compare=False`) while preserving
  serialization (`to_dict`/`from_dict`/`to_yaml`/`from_yaml`).
- Moved stored `self.rngs` from `GenerativeModule` down to `GenerativeModel`, kept
  `GenerativeModule.precision` static, and stored `CNN` structural hyperparameters
  (`hidden_dims`, `dropout_rate`, `use_transpose`, `use_batch_norm`, `use_depthwise_separable`,
  `groups`) as static Python attributes instead of `nnx.Variable`/`nnx.Cache`.
- Updated `AutoregressiveModel._get_rng_key` to validate explicit JAX PRNG keys via
  `substrax.rng.require_key` alongside explicit `nnx.Rngs` stream lookup.

### Fixed

- Reformulated `CosineNoiseSchedule._compute_betas` with a cancellation-free pure-`float32`
  trigonometric identity (`sin(theta_t + theta_{t-1}) * sin(dtheta) / cos^2(theta_{t-1})` with
  complementary-angle quadrant folding) and aligned beta clipping with Nichol & Dhariwal (2021,
  Eq. 17) (`<= 0.999`), eliminating `float32` cancellation near `t = 0` without requiring
  `float64` hardware.
- Updated `DDPMModel._ddim_step_from_key` and `DDIMModel._ddim_reverse_step` to read precomputed
  `one_minus_alphas_cumprod`, `sqrt_alphas_cumprod`, and `sqrt_one_minus_alphas_cumprod` instead
  of recomputing `1.0 - alpha_t` in `float32`.
- `artifex.generative_models.core.sampling.sde` and `ode`: preserved input `dtype` across
  noise draws, time grids, and PyTree Runge-Kutta coefficients under
  `jax.numpy_dtype_promotion("strict")`, and migrated `ode_sampling` from a Python loop to
  `jax.lax.scan`.
- `artifex.generative_models.core.layers.flash_attention` and `attention_backend`: preserved
  size-1 broadcast axes when tiling `bias` and `mask` in `chunked_dot_product_attention`
  (avoiding `O(B * H * Q * S)` expansion for broadcast biases/masks), added an inner
  pre-addition `double-where` guard so masked `NaN`/`-inf` bias entries yield exact zero
  gradients, and routed explicit chunked-attention and explicit-`precision` calls to the
  portable XLA path instead of cuDNN.
- `artifex.generative_models.models.backbones.perceiver`, `dit`, and
  `core.layers.transformers`: added pre-norm and pre-`context_proj` masking in
  `PerceiverCrossAttentionBlock` and `PerceiverResampler` to prevent masked `NaN`/`Inf`
  gradient leakage, and set `use_fast_variance=False` across transformer, DiT, and Perceiver
  `nnx.LayerNorm` layers for numerical stability on large-offset inputs.

## [0.1.24] - 2026-12-20

### Changed

- Updated sibling dependency pins to `substrax==0.1.46`, `calibrax==0.1.34`, and
  `datarax==0.1.22`.
- Lifted the exact `jax[cuda12]==0.11.1` and `jaxlib==0.11.1` pins in the `cuda12` extra to
  `>=0.11.1` and promoted the locked `jax`/`jaxlib` pair from `0.11.1` to `0.12.1` (with `flax`
  `0.12.12`).

### Fixed

- Annotated `dtype` parameters in `precompute_rope_freqs`, `TransformerDecoderLayer.init_cache`,
  `TransformerDecoder.init_cache`, and `create_sinusoidal_positions` as `jax.typing.DTypeLike`,
  and converted the scalar timestep element in `StableDiffusionPipeline.__call__` with `int(t)`,
  so `artifex` type-checks cleanly on JAX 0.12 as well as 0.11.

## [0.1.23] - 2026-12-19

### Added

- Add optional keyword-only `mask` parameter to `CrossModalAttention.__call__` (normalizing 2D and
  3D boolean masks to `[batch..., heads_or_1, q_len, kv_len]`).
- Add `clip_mode: Literal["per_element", "global"] = "per_element"` to `PotentialGuidanceConfig`
  and `PotentialGuidanceExtension.potential_grad` for global flattened L2 gradient clipping.
- Add `chunked_dot_product_attention` (memory-bounded online-softmax XLA attention,
  Milakov & Gimelshein 2018; Rabe & Staats 2021) and pair-biased cuDNN preparation guards
  (arbitrary batch-dimension flattening, `(T, S)` bias/mask broadcasting, and automatic
  even-length padding/masking for odd sequence lengths with bias) in
  `artifex.generative_models.core.layers.flash_attention`.
- Add reusable adaptive conditioning and gated feed-forward layers (`modulate`,
  `AdaptiveLayerNormModulation`, `AdaLN`, `SwiGLU`) in
  `artifex.generative_models.core.layers.conditioning` and refactor `DiTBlock` and
  `FinalLayer` in `artifex.generative_models.models.backbones.dit` onto them.
- Add optional `dtype`, `param_dtype`, and `precision` fields to `TabularResNetBlockConfig` and
  `ResidualMLPConfig` in `artifex.generative_models.core.layers.mlp`, forwarding them to
  underlying `nnx.Linear` and normalization layers.
- Add `simpo_gamma: float = 0.0` (validated non-negative target reward margin for
  `reference_free=True`, Meng et al., NeurIPS 2024) to `DPOConfig` and `DPOTrainer`.
- `core.sampling.sample_token` draws a token with temperature, top-k and top-p filtering, and
  `decode_tokens` fills a batch of sequences with it, stopping each at its end token. Both
  compile and map.
- `core.sampling.run_in_inference_mode` compiles a sampling loop over a model in inference mode.
  The loop is given the model and may call any of its methods. A later call with the same options
  and shapes reuses the program, with the current weights.
- `TransformerEncoderBlock` takes the `activation`, `layer_norm_epsilon` and `attention_fn`, and
  `core.layers.positional.rotary_dot_product_attention` is an `attention_fn` with rotary
  positions.
- PixelCNN `generate` and `inpaint` take `top_k` and `top_p`.
- `artifex.benchmarks.datasets.celeba_hub.load_celeba` draws a seeded uniform sample of a CelebA
  split at a pinned revision, and downloads only the files of that split.
- `ShapeNetDataset` with `data_source="modelnet"` downloads the ModelNet40 archive from its
  publisher, checks its SHA-256 and stores the categories asked for.
- `register_extension` takes the extension's `config_class`, which `create_extension(name)` builds
  with its defaults, and `create_extension` passes further keyword arguments to the constructor.
- The registry ships `box_constraint` and `flat_bottom_constraint`.
- `TextEmbeddingConfig.dropout_rate`, 0 by default. A `padding_idx` outside the vocabulary raises.
- `CallbackExtension.is_due(step)` says whether a hook that works every `frequency` steps runs.
- `core.sampling.inference_view(model)` returns a view of a model with dropout off and batch
  normalisation on its running statistics. The model keeps its own mode.
- `AudioModalityConfig.time_steps` and `AudioModalityConfig.sample_shape` give the length and the
  shape of a clip of a given duration.
- `modalities.text.base.resolve_text_params(config)` returns every text setting of a
  `ModalityConfig`, with the default for each one left out, as a typed `TextParams`.
- The `weight` of an extension may be a schedule of the training step, such as an `optax` one.
  `Extension.get_weight(step)` evaluates it, and `to_yaml` refuses a configuration that holds one.
- `extensions.base.extension_losses` returns the weighted loss of each enabled extension, and
  `add_extension_losses` adds them to an objective's loss and metrics. `model_extensions(model)`
  returns the extensions a model holds in `model.extensions`, where an objective reads them. The
  loss functions of the geometric models take the `step` that a scheduled weight needs.
- `VAETrainer` adds the weighted loss of each extension in `model.extensions` to the ELBO loss
  and reports it under the extension's name.
- An objective may be an `nnx.Module` that holds state. `Trainer`, `train_epoch_staged` and
  `train_epoch_streaming` update it in the compiled step, and a `Trainer` checkpoint stores what
  the model does not hold as `extensions["objective"]`.
- `AutoregressiveTrainer` adds the weighted loss of each extension in `model.extensions` to the
  cross-entropy and reports it under the extension's name.
- `core.sampling.ClassifierFreeGuidance(unconditional_conditioning, scale)` guides a prediction
  towards its conditioning. It runs the prediction once, on the batch doubled with the
  unconditional input, and returns `u + scale * (c - u)` for every output leaf. Both fields are
  traced, so a new scale or unconditional input reuses the compiled sampler. The scale is one
  number or one per sample.

### Breaking

- Sibling repositories whose artifex imports these changes reach, read from each one's main
  branch. Each pins an earlier release, and its re-pin to 0.1.23 carries the change.
  - pertrax: `OptimizerConfig` and `TrainingConfig` ask for the settings they cannot do without,
    `TrainingConfig` loses `gradient_clip_norm`, `log_frequency`, `use_wandb` and
    `wandb_project`, and `Trainer` takes no `val_data_loader`.
  - cellifex: the same, and `DDPMConfig`, `EncoderConfig`, `DecoderConfig`, `VAEConfig`,
    `UNet1DBackboneConfig`, `CouplingNetworkConfig` and `RealNVPConfig` ask for their settings;
    `DDPMConfig` has no `clip_denoised`.
  - opifex: `ConditionalFlowConfig` and `CouplingNetworkConfig` ask for their settings.
  - DiffAV and fluctifex: `FlowMatchingConfig` requires `input_shape`.
  - DiffBio: `loss_fn` of `BondAngleExtension` and `BondLengthExtension` takes no `**kwargs`, and
    the tables of `SinusoidalPositionalEncoding` and `RotaryPositionalEncoding` are
    `nnx.Variable`s.
  - DiffBio and cellifex also import `MLP` from `core.base`, which 0.1.21 moved to `core.layers`.
  - boltzifex, pharmacofex, receptifex and state-nnx import nothing that changed.
- `DiffusionConfig.x0_projection` replaces `DDPMConfig.clip_denoised` and the `clip_denoised`
  argument of `generate`, `p_sample`, `p_mean_variance`, `denoise_step` and
  `AudioDiffusionModel.generate`. It defaults to `None`, which leaves the clean-signal estimate
  as predicted; `clip_denoised` defaulted to clipping it to [-1, 1]. A pixel model trained on
  [-1, 1] sets `x0_projection=StaticThresholdConfig(min_value=-1.0, max_value=1.0)`.
  `DynamicThresholdConfig(percentile=...)` applies dynamic thresholding (Saharia et al., 2022).
  `core.sampling.project_clean_estimate(x0, projection)` applies either one in a sampling loop
  written outside the models.
  At each sampling step the noise estimate is recomputed from the projected estimate, as in
  improved-diffusion and guided-diffusion; before, DDIM paired the clipped estimate with the
  unclipped noise. DDIM no longer clamps its final output, `LDMModel` sampling and the Stable
  Diffusion `DDPMScheduler` no longer clip latents unless a projection is set, and
  `ConsistencyConfig` and `ScoreDiffusionModel` honour the field (the score sampler projects
  the Tweedie estimate `x + sigma**2 score`). Classifier guidance converts the raw prediction
  and the step projects after guidance. `AudioDiffusionModel.generate` no longer accepts
  `**kwargs`.
- `ScoreDiffusionModel.sample(..., return_trajectory=True)` returns one array of shape
  `(num_steps + 1, n_samples, *input_shape)`, the initial noise first, instead of a list of the
  `num_steps` later states.
- `generate` of `GAN`, `DCGAN`, `WGAN` and `ConditionalGAN` requires `rngs` and draws from it.
  `CycleGAN.generate` requires it when it draws the images it translates. `GAN` and `DCGAN`
  ignored the `rngs` they were given, and without them every GAN drew from the model's own
  stream. The `batch_size` option is removed: the count is `n_samples`.
- Removed `RationalQuadraticSplineTransform`. `SplineCouplingLayer` builds
  `distrax.RationalQuadraticSpline` from its conditioning network, with distrax's minimum bin size
  and knot slope.
- `NeuralSplineFlow` holds its layers in `flow_layers`, as every other flow does, and uses the
  base class's `forward`, `inverse`, `log_prob`, `sample` and `generate`. `sample` draws from the
  `sample` stream.
- Fixed tables are `nnx.Variable`s: the tables of `SinusoidalPositionalEncoding`,
  `RotaryPositionalEncoding`, `FourierProcessor` and `DiffusionTransformer`.
  `nnx.state(module, nnx.Param)` does not contain them.
- `precompute_rope_freqs` and `apply_rope` are in `core.layers.positional`, next to
  `RotaryPositionalEncoding`, which uses them too. `extensions.nlp.embeddings` had its own copy
  and no longer defines them.
- An autoregressive sample begins with `AutoregressiveModel.START_TOKEN` (token 0) or with the
  prompt, and the first drawn token is the next one. `beam_search` takes no `rngs`.
  `generate` refuses a `temperature` that is not positive, a `top_k` below 1 and a `top_p` outside
  (0, 1].
- `TransformerAutoregressiveModel` requires `rngs`, like the other models, and has no
  `use_positional_encoding` attribute; `pos_encoding` is `None` when nothing is added to the
  embeddings.
- `WaveNet.__call__` takes no `training` argument, which it never read. `eval()` and `train()`
  set the mode.
- `TransformerAutoregressiveModel.__call__` takes the tokens alone by position. It ignored any
  further positional argument.
- `PixelCNNResidualBlock` has no `mask_type`, since only type "B" is a residual block, and
  `MaskedConv2D` takes `image_channels`.
- PixelCNN `generate` and `inpaint` return integer images, as the model reads them, and draw with
  one key per value, so a seed gives other images than before. `sample_with_conditioning` raises
  `NotImplementedError` and names `inpaint`; a token prefix has no meaning for an image. The
  forward pass takes no `training` argument, which it never read.
- `CelebADataset` holds arrays: it takes `images`, `attributes` and `attribute_names`, or is built
  with `from_columns`. `load_celeba` replaces its download. `MultiBetaVAEBenchmarkSuite` and
  `create_benchmark_suite("multi_beta_vae", ...)` take a `dataset` in place of `dataset_config`,
  and evaluate all of it unless `num_samples` is given.
- `ShapeNetDataset` takes the `data_source` values `"shapenet"`, `"synthetic"` and `"modelnet"`,
  and refuses any other value and any unknown synset. The last two need `demo_mode`. The batch no
  longer has a `categories` column, which repeated `labels`.
- The `geometric` extra needs trimesh 4.6.0, and the `benchmarks` extra no longer installs
  `huggingface-hub` by name.
- `SpectrogramProcessor`, `WaveformProcessor` and `create_audio_processor` no longer take `rngs`,
  which nothing read. `from_representation` takes it, and draws the starting phase of the
  Griffin-Lim estimate from its `sample` stream. The phase starts at zero without it.
- `SpectralAnalysis` takes an `AudioSpectralConfig` and `TemporalAnalysis` an `AudioTemporalConfig`.
  They asked for an `ExtensionConfig` and looked for sizes in an `extensions` field it does not
  have, so every instance ran at the defaults.
- The audio extensions return features only. The `extension_type` and `error` entries are gone, and
  outputs without a waveform raise `KeyError`.
- `TemporalAnalysis.detect_beats` returns one boolean per frame, and `estimate_tempo` raises for a
  signal too short to hold a period in its range, where it answered 120 BPM. The call returns
  `active_frames` in place of `energy_segments`; `segment_by_energy` still lists the segments.
- `SpectralMetric` reports `higher_is_better=False`: the spectral convergence is zero for equal
  magnitudes. Comparisons that read the old direction ranked the worse model first.
- The `AdvancedTokenization` extension is now the plain class
  `artifex.generative_models.modalities.text.TextTokenizer`. It takes `vocab_size`, `max_length` and
  `special_tokens`, which the extension read from a config field that does not exist, and
  `apply_masking` takes a `key`. The registry no longer lists `advanced_tokenization`.
- `ExtensionsRegistry.register_extension` takes `Extension` classes only, not any `nnx.Module`.
- `TextEmbeddings` takes a `TextEmbeddingConfig` and refuses any other. The sizes come from its
  fields, and the `embedding_dim`, `vocab_size`, `max_position_embeddings`, `dropout_rate` and
  `use_position_embeddings` attributes are gone. The module's mode decides dropout: call `.eval()`
  in place of passing `deterministic=True`. Its output has no `extension_type` entry.
- `AugmentationExtension` follows the module's mode, so `.eval()` and `nnx.view` turn it off, and
  takes its random keys per call: `extension(images, rngs=rngs)`. The `key` and `deterministic`
  arguments of the call and of `augment` are gone. `AdvancedImageAugmentation` raises without
  `rngs` in training mode, and its flip and cutout methods take `rngs`.
- A geometric model holds its extensions in `extensions`, an `nnx.Dict`, whatever mapping it was
  given. `extension_modules` is gone, and so are the `backbone_constraint` and
  `dihedral_constraint` attributes of the protein models: read `model.extensions["backbone"]`.
  Each of them was a second reference to the same module. Only `ModelExtension`s run in the
  forward pass.
- `PointCloudModel` passes its output dictionary (`positions`, `embeddings`, and `atom_positions`
  when present) to every extension in the forward pass, matching the dictionary passed to
  `get_loss_fn`. Projecting `atom_positions` directly raises `ValueError`; projections target
  `positions`, and `atom_positions` is rebuilt from it after each projecting extension.
- A `CallbackExtension` is a `substrax.callbacks.BaseCallback` and runs from the trainer's
  callback list, `Trainer(callbacks=CallbackList([extension]))`, which calls all eight hooks and
  honours `should_stop`. `Trainer(extensions=...)` called four of them and now refuses one.
  `CallbackExtensionConfig` has no `on_train` and `on_eval`, which nothing read.
- `BoxConstraintExtension` and `FlatBottomConstraintExtension` read their mask from the batch,
  under `config.mask_key`, which the box constraint gains. They take no `mask=` argument.
- `PotentialGuidanceExtension.modify_score` raises `KeyError` when its context has no `sample`.
  It evaluated the potential at the score instead.
- `register_protein_modality` and the `MODALITY_REGISTRY` alias are gone. The modality registry
  already holds the shipped modalities; `register_modality` adds one and `list_modalities` reads
  them.
- `get_default_backbone` is gone from `core.base`. It read a `parameters` field that no typed
  configuration has; `create_backbone` builds a backbone from its configuration.
- `create_backbone` and `get_backbone_config_type` live in
  `generative_models.models.backbones.builder`, and `create_energy_function` in
  `generative_models.models.energy.builder`. They were in `factory.builders`, a package
  that builds whole models and that the models should not import.
- `EnergyBasedModel.generate` passes its other keywords to `langevin_dynamics`. It ignored
  `temperature` and `grad_clip`; a keyword the sampler does not take now raises `TypeError`.
- `MCMCConfig.clip_value` limits the gradient in the training chains of `EBM` and `DeepEBM`, which
  ignored it and always used 0.03. Its default is now 0.03 instead of 1.0, so a model with the
  default trains as before, and a model that sets a value now gets that value.
  `persistent_contrastive_divergence` takes the limit as `grad_clip`.
- The hidden layers of every energy network are `EnergyBlock`s, built by `dense_block` and
  `conv_block` from an `EnergyBlockOptions` in `models.energy.blocks`. `EnergyBlock` took channel
  counts before, and `DeepCNNEnergyFunction` takes `rngs` at call time in place of `deterministic`.
  `CNNEnergyFunction` names its head `output_layer`.
- A residual energy network adds its input at every hidden layer, through a projection where the
  shapes differ. `DeepCNNEnergyFunction` skipped the layers that change the resolution or the
  number of channels, so a network with `use_residual=True` gains parameters.
- A convolutional energy network with a `dropout_rate` above 0 needs dropout keys in training,
  passed as `rngs` to the call or to `train_step`, like the MLP. It ignored the rate before.
- `EnergyBasedModel.generate` runs the chain of the model's `MCMCConfig`, 60 steps by default, where
  it ran 100 steps with fixed settings. The configuration is the model's `mcmc` attribute, which
  replaces `mcmc_steps`, `mcmc_step_size`, `mcmc_noise_scale`, `mcmc_clip_value` and
  `mcmc_temperature`, and `get_config` returns the configuration without copies of its values.
- `create_mnist_ebm`, `create_cifar_ebm` and `create_simple_ebm` raise `TypeError` for a setting
  they do not have, where they ignored it. All three take the settings of `EnergyModelSettings`.
- `create_simple_ebm` has no dropout by default, where it had a rate of 0.1 and `train_step` raised
  unless the caller passed dropout keys.
- `langevin_dynamics`, `langevin_dynamics_with_trajectory`, `improved_langevin_dynamics`,
  `persistent_contrastive_divergence` and `SampleBuffer.sample_initial` take their random key as the
  required keyword `key`, in place of `rng_key`.
- `EnergyFunction`, `EnergyBasedModel`, `MLPEnergyFunction` and `CNNEnergyFunction` require `rngs`.
- `NoiseScheduleProtocol` requires `predict_v` and `snr`; every `NoiseSchedule` has both.
- `DiffusionTrainingConfig` uses the prediction types of `DiffusionConfig`: `"x0"` in place of
  `"x_start"` and `"v"` in place of `"v_prediction"`. It refuses unknown options, and
  `DiffusionTrainer` refuses a model configured with another prediction type.
- The helpers that models and trainers share moved from `training.utils` to `core`:
  `expand_dims_to_match` to `core.broadcasting`, `extract_model_prediction` and
  `FLOW_PREDICTION_KEYS` to `core.model_outputs`, and `reduce_masked_per_sample_loss` to
  `core.losses`. `expand_dims_to_match` refuses an array with more axes than the target, and
  replaces `reshape_for_broadcast` and `ScoreDiffusionModel._expand_sigma`.
- `extract_model_prediction` raises `KeyError` for an output dictionary with none of the requested
  keys. It returned the dictionary's first value, whatever that was.
- `AudioModalityConfig` and `AudioRepresentation` are in `core.configuration`.
  `modalities.audio` no longer exports them.
- `EvaluationConfig.metric_params` holds only the settings of each metric, keyed by its name. A
  setting given outside its metric raises a `TypeError`; only a few names were read there before,
  and any other was ignored. The StyleGAN metrics read `demo_mode` from `metadata`.
- A saved model config needs a `model_type` where its class has to be chosen, as in the `model_cfg`
  of an `ExperimentConfig`. Every model config sets and saves it, for example `model_type: dcgan`.
  A search distribution without a `type` is refused as well. The `model_type`, `backbone_type` and
  `type` fields name the class and are not constructor arguments.
- `WGANConfig`, `LSGANConfig`, `DCGANConfig`, `ConditionalGANConfig` and `CycleGANConfig` accept
  only the generator and discriminator configs their models build. `CycleGANConfig` took plain
  network configs that `CycleGAN` then refused. Leaving a network out raises a `TypeError`.
- Loading a config from a dictionary with an unknown field or a value of the wrong type raises a
  dacite error for every config class. Some classes raised a `TypeError` or accepted the value.
- A config field without which a config cannot be built has no default. Leaving it out raises
  `TypeError` naming the field, where a placeholder such as `0`, `""` or `None` used to reach the
  validation and raise `ValueError`. `DiffusionConfig` and its subclasses ask for `backbone`:
  pass `backbone=None` when the model is given its backbone as a module.
- `DeepEBMConfig` does not take `input_dim`, which it computes from `input_shape`.
- `StableDiffusionConfig.text_embedding_dim` is 768 by default, the width that the default
  `UNet2DConditionBackboneConfig` expects. At 512 the two defaults did not fit together.
- `GlowConfig.image_shape` has to hold three positive sizes, and `ExperimentConfig` and
  `TrainingConfig` refuse nested configs of another type.
- Removed `validate_positive_int_tuple`, a second name for `validate_positive_tuple`.
- **Checkpoint policies have JAX's names.** `apply_remat(policy=...)` and
  `resolve_checkpoint_policy` accept `dots_saveable`, `dots_with_no_batch_dims_saveable`,
  `everything_saveable` and `nothing_saveable`. `dots_saveable` used to select
  `dots_with_no_batch_dims_saveable`; it now also keeps batched matrix products, which
  takes more memory. `checkpoint_dots` and `checkpoint_dots_no_batch` are removed.
- **Packages that hold subpackages define no names.** `artifex`, `artifex.data`,
  `generative_models`, `generative_models.core` and `generative_models.models` no longer load a
  subpackage on attribute access: import it, as in `from artifex.generative_models import core`.
  `apply_remat`, `resolve_checkpoint_policy` and `CHECKPOINT_POLICIES` come from
  `artifex.generative_models.core.gradient_checkpointing`.
- **The config command functions live in `artifex.cli.config_commands`.** They were in
  `artifex.generative_models.core.cli`, which is gone. `app` and `main` are imported from
  `artifex.cli.__main__`, no longer from `artifex.cli`.
- **`ConfigVersionRegistry` stores version files only.** It wrote an `index.json` that a broken
  file or a second open registry could empty, which lost versions. It does not read a registry
  that an earlier release wrote. `ConfigVersion` has `version` and `config_hash`, no longer
  `version_id` and `hash`, takes its arguments by keyword, and has no `save` or `to_dict`. A
  version or hash that is not stored raises `LookupError`, and a file that cannot be read or has
  changed raises `ValueError`. `DateTimeEncoder` is gone.
- **`artifex.generative_models.extensions` exports the base classes only.** Import
  `ExtensionsRegistry`, `ExtensionType` and `get_extensions_registry` from
  `extensions.registry`, and the classes of a family from its subpackage. `Extension`,
  `LossExtension`, `CallbackExtension`, `EvaluationExtension`, `AugmentationExtension` and
  `ModalityExtension` are now exported too.
- **`artifex.generative_models.zoo` is removed.** It held no models and only raised an error.
  Build models with `create_model` and a typed config.
- **Second names for classes are removed.** Use `Glow` for `GlowFlow`, `NormalizingFlow` for
  `Flow`, `Conv2DResidualBlock` for `core.layers.ResidualBlock`, `Conv1DResidualBlock` for
  `WaveNetResidualBlock`, `BaseModalityConfig` for `modalities.ModalityConfig`, and
  `ModelCreationConfig` for `factory.core.DataclassConfig`. `GenerativeModelType`, which was
  `Any`, and `RealNVP.params`, which was always empty, are removed too.
- **`SequenceAugmentationProcessor` takes `rngs` at each call, not in its constructor.** It
  follows `train()` and `eval()`; the `deterministic` arguments are gone. Each shuffle window
  now has its own order, the last short window is shuffled too, the shuffle works under `jit`,
  and a substitute is never a special token.
- **An extension's `loss_fn(batch, model_outputs)` returns its loss without the weight**, which
  `extension_losses` applies. `LossExtension` has that `loss_fn` in place of `compute_loss` and
  `get_weight_at_step`, and is the base class of `ModelExtension`. `LossExtensionConfig` is gone:
  an `ExtensionConfig` with a schedule as its `weight` replaces `weight_schedule` and
  `warmup_steps`. The loss functions of the geometric models take no other keyword than `step`.
- `ExtensionDict` is gone: `nnx.Dict` holds the extensions. Its `in` returns `False` for a missing
  key in every Flax release that artifex supports.
- **`VAETrainer` is an `nnx.Module`.** Compile its step as
  `nnx.jit(VAETrainer.train_step)(trainer, model, optimizer, batch)`. `create_loss_fn` returns a
  `VAEObjective` module, and `VAETrainingConfig` is frozen.
- **`Trainer(extensions=...)` takes only extensions that hold state.** It refuses one that takes
  part in the loss or the forward pass, which goes to `model.extensions`. The name `objective` is
  taken.
- **An objective holds only state that the model does not.** One that holds a Variable of the
  model, or an extension with a parameter, which the optimizer would not train, is refused. A loss
  term is assigned to the model, as `model.extensions = nnx.Dict({...})`, before the optimizer is
  built, and the objective reads it through the model it is called with.
- **`AutoregressiveTrainer` calls the model as `model(tokens, mask=mask, rngs=rngs)`** and reads
  `logits` from the returned dict, as the transformer and WaveNet work. `mask` is the padding mask,
  or `None` without a `pad_token_id`. The setting `use_causal_mask` and the trainers' functions
  `create_causal_mask` and `create_combined_mask` are removed: a model applies the causal rule
  itself.
- The `"exponential"` and `"inverse_sigmoid"` schedules of `AutoregressiveTrainingConfig` need a
  `sampling_decay_rate`, which has no default. The config is frozen and refuses options that do not
  describe one schedule, and tokens drawn from the model need a `key`.
- **`AutoregressiveTrainer` is an `nnx.Module`.** Compile its step as
  `nnx.jit(AutoregressiveTrainer.train_step)(trainer, model, optimizer, batch, key=key)`.
  `create_loss_fn` returns an `AutoregressiveObjective` module.
- **`create_model_with_extensions` assigns the loss and model extensions to `model.extensions`**, so
  an optimizer built afterwards trains their parameters and a checkpoint of the model holds their
  state, and a family objective reads their losses there. A name the model already uses is
  refused. It returns the extensions too, typed `dict[str, Extension]`.
- `SampleBuffer` is an `nnx.Module` that takes the shape of one sample first, as in
  `SampleBuffer((2,), capacity=8192)`. `sample_initial` no longer takes a `sample_shape`, the
  `buffer` list is replaced by the `samples` array and its `count` and `write_index`, and
  `num_samples` is an array. The buffer is part of the state of `EBM` and `DeepEBM`, so a checkpoint
  of an earlier energy model does not load.
- `TrainingConfig` has no `gradient_clip_norm`, `log_frequency`, `use_wandb` and `wandb_project`,
  and `Trainer` takes no `val_data_loader`. Nothing read them. Clipping is
  `OptimizerConfig.gradient_clip_norm`, logging is set up with callbacks, and validation data goes
  to `Trainer.train(val_data=...)` or `Trainer.evaluate`.
- `SchedulerConfig` refuses `warmup_steps` on the `cyclic` and `one_cycle` schedules, which start at
  their lowest rate and rise, and a warmup that reaches `total_steps`, the cosine schedule's
  `cycle_length` or a milestone. Such a warmup was ignored or failed in optax.
- `MetricBase.__call__` takes `real_data` and `generated_data` and raises the `ValueError` of
  `validate_inputs` for inputs that the metric does not accept.
- `MetricsLogger.compute_metrics` raises the error of a failing metric, with the metric's name as
  a note, instead of logging it and returning the other results.
- `TensorBoardLoggerCallback` and `TensorBoardLoggerConfig` are in
  `artifex.generative_models.training.callbacks.tensorboard`, which needs the `logging` extra.
- The callback configurations are frozen and take keyword arguments only, `WandbLoggerConfig.tags`
  is a tuple, and the intervals must be positive. The trainer's `step` is not recorded as a metric.
- A logging callback that records epochs needs a trainer with an integer `step`. The
  `CheckpointingTrainer` protocol is `SteppedTrainer`.
- `DiffusionTrainingConfig` has no `ema_decay` and `ema_update_every`, and `DiffusionTrainer` no
  `update_ema` and `get_ema_params`. Average the parameters with
  `nnx.EMA(model, decay, only=nnx.Param)`, and update it in the compiled training step.
- `VQVAE.sample` and `VQVAE.generate` take the number of samples and nothing else. The temperature
  had no effect.
- `LDMModel.sample`, `ScoreDiffusionModel.sample` and `StyleGAN3Generator.sample` name the count
  `n_samples`, as the other models do. `StyleGAN3Generator.sample` takes `truncation_psi` and
  `truncation_cutoff` and refuses any other option. It passed every other option on to the
  generator's forward pass, so `sample(n_samples=3)` raised `TypeError` there.
- Diffusion models draw samples through `sample` alone. `DiffusionModel.generate`,
  `DDIMModel.generate`, `GuidedDiffusionModel.generate`, `DiTModel.generate` and
  `AudioDiffusionModel.generate` are now `sample`. `DDPMModel.sample` and `DDIMModel.sample` take
  `sample(n_samples=1, *, rngs=None, shape=None, scheduler=..., steps=None)`: `DDPMModel.sample`
  no longer takes a full shape as its first argument, and `scheduler` and `steps` are keyword-only.
  `AudioDiffusionModel.sample` takes `rngs`.
- `DiffusionModel.prediction(x, timesteps, *, conditioning=None, guidance=None)` returns the
  network's prediction in its `prediction_type` space, guided when `guidance` is a
  `core.sampling.ClassifierFreeGuidance`. `sample` of `DiffusionModel`, `DDPMModel` and
  `DDIMModel` takes `conditioning` and `guidance`, and every sampler step goes through
  `prediction`. `DDPMModel.sample` and `DDIMModel.sample` take `eta`.
- `DDIMModel.ddim_sample` is removed: `sample` draws with DDIM. DDIM draws any `shape`, where
  `sample(scheduler="ddim", shape=...)` refused every shape but the configured one.
- `models.diffusion.ClassifierFreeGuidance`, `apply_guidance` and `ClassifierFreeGuidanceConfig`
  are removed. `GuidedDiffusionModel` takes `guidance_method="classifier"` or `None` and refuses
  any other. Classifier-free guidance is `sample(..., conditioning=..., guidance=...)` on any
  diffusion model.
- `FlowMatchingModel.velocity`, `integrate` and `sample` take
  `guidance=ClassifierFreeGuidance(...)` in place of `unconditional_conditioning` and
  `guidance_scale`, and `FlowConfig.guidance_scale` is removed.
- `ConsistencyModel.sample` takes the count first, as every other model's `sample` does:
  `sample(n_samples=1, *, shape, key, ...)`, where `shape` is the shape of one sample, in place of
  a full shape with the batch first. A caller-supplied `noise` has shape `(n_samples, *shape)`.
- `VQVAEConfig` requires `embedding_dim` and refuses one that does not divide the latent dimension.
  Such a model failed at most batch sizes, and at the others a code could span two inputs. The
  default of 64 was valid only for some encoders.
- `generate` of the GAN models refuses an option it does not have. It took any option and ignored
  it.
- **`Discriminator` and `DCGANDiscriminator` return logits.** They returned probabilities. Apply
  `nnx.sigmoid` to the score to get one.
- **`vanilla_generator_loss` and `vanilla_discriminator_loss` take logits**, and
  `ns_vanilla_generator_loss` and `ns_vanilla_discriminator_loss`, which did the same under another
  name, are gone.

### Changed

- The audio extensions run under `jit`, `grad` and `vmap` and take a batch in every method but
  `segment_by_energy`. `AudioSpectralConfig` gained `window_type`.
- **`core.configuration`, `artifex.configs` and `factory` import their exports.** A type
  checker now sees the real types instead of `Any`. The exported names are unchanged, and the
  two configuration packages still load no JAX.
- The model factory imports its builders and the model classes when it is imported. They used
  to load on the first call.

### Fixed

- `GuidedDiffusionModel.guided_sample_step` without a guidance method passes `conditioning` to
  the network. It dropped it.
- Diffusion sampling compiles its loop once. A second draw, or a draw from another model of the
  same structure, with the same number of samples and steps, reuses the program: DDPM's
  ancestral and DDIM samplers, `DDIMModel.sample`, `ddim_reverse` and
  `ScoreDiffusionModel.sample`. Every draw used to compile the loop again.
- `ConsistencyModel.sample` compiles the whole draw, the first denoising step included, once per
  number of samples, shape, dtype and number of noise levels. It samples with dropout off and batch
  normalisation on its running statistics, and leaves the model's own mode as it was. A model in
  training mode with dropout used to raise `ValueError` for want of a dropout stream.
- `FlowMatchingModel.integrate`, `sample` and `log_prob` compile their integration once per
  shape, number of steps, solver and direction; another model of the same
  structure reuses the program and reads its own weights. Every call used to compile the
  integration again.
- `EnergyBasedModel.generate` compiles its Langevin chain once per number of samples, shape and
  number of steps. The step size, noise scale, temperature and gradient clip are values of the
  program, so changing them compiles nothing, and another model of the same structure reuses it.
  Every call used to compile the chain again.
- `ScoreDiffusionModel.loss` weights denoising score matching by `sigma**2`,
  `mean((sigma * score + z)**2)`, as score_sde's loss without likelihood weighting. The
  unweighted loss scaled each noise level's term by `1 / sigma**2`, so the smallest noise levels
  dominated it: with a zero score it averaged about 590 over noise from 0.01 to 50,
  where every level of the weighted loss contributes about 1.
- `ScoreDiffusionModel.sample` integrates the variance-exploding reverse SDE,
  `dx = -g**2 score dt + g dW` with `g**2 = d(sigma**2)/dt`, as score_sde's `VESDE` with
  Euler-Maruyama. Its drift was `-0.5 dsigma/dt score` and its noise `sqrt(2 sigma)`, so samples
  missed the target: with the exact score of a point mass and noise from 0.01 to 50, the final
  standard deviation was 0.0055 where the reverse process ends at 0.01. The steps run in one
  `jax.lax.scan` through `sde_sampling` instead of an unrolled Python loop.
- `DDIMModel.sample(scheduler="ddpm")` ran DDIM. It now runs the ancestral sampler.
- `AudioDiffusionModel` dropped the `rngs` passed to its sampler and drew from its stored streams, so
  the same `rngs` gave different audio. `sample` draws from the `rngs` it is given.
- Preserve the leading batch axis on 3D batch-of-1 inputs in `CrossModalAttention.__call__`
  (squeezing only when the input query was unbatched 2D), resolving its `rows_independent`
  NNX conformance failure.
- `NeuralSplineFlow` and `SplineCouplingLayer` return the log-determinant of their Jacobian. The
  spline derivative was divided by the bin width twice, so every `log_prob` and every training
  loss was off by the sum of the log bin widths.
- `SplineCouplingLayer` joins its identity tails with slope one at `-tail_bound` and `tail_bound`,
  and all-zero parameters give the identity map. The boundary slopes were free parameters, which
  left the density discontinuous at both bounds.
- `NeuralSplineFlow.log_prob` scores the base distribution set by `base_distribution_params`. It
  scored a standard normal whatever the configuration said.
- Gradients of `SplineCouplingLayer.inverse` are finite inside, outside and at the bounds of the
  spline range.
- `NeuralSplineFlow` splits under `nnx.split(model, graph=False)`: its layers no longer share the
  model's `nnx.Rngs`.
- Capture `weakref.ref(loss_fn)` inside the compiled closures of `train_epoch_streaming` and
  `train_epoch_staged` (and move `staged._epoch_runner_cache` to a `WeakKeyDictionary`),
  preventing cached JIT wrappers from strongly pinning ephemeral `loss_fn` closures and
  leaking compiled executables.
- A transformer block without dropout accepts an `nnx.Rngs` that has no `dropout` stream.
  `TransformerEncoderBlock`, `TransformerDecoderBlock`, `DiTBlock`, `PerceiverCrossAttentionBlock`
  and `CrossModalAttention` passed every key to `nnx.MultiHeadAttention`, which reads the
  `dropout` stream at rate zero too, so sampling with `nnx.Rngs(sample=...)` raised
  `AttributeError`.
- Training no longer changes the fixed position and frequency tables of
  `SinusoidalPositionalEncoding`, `RotaryPositionalEncoding`, `FourierProcessor` and
  `DiffusionTransformer`. They were `nnx.Param(..., trainable=False)`, and an optimizer over
  `nnx.Param` updates those too.
- The autoregressive, PixelCNN, flow and diffusion losses raise a `ValueError` that lists the
  batch's keys and the keys they read when a batch has none of them. They used the whole dict as
  the data and failed later with an unrelated error. The WaveNet loss reads the same keys as the
  other autoregressive models.
- The transformer and WaveNet draw token `t` from the prediction at `t - 1`, which is what their
  loss trains. `generate`, `sample_with_conditioning`, `conditional_generate` and `beam_search`
  read the logits at `t`, where the model sees the empty slot it is about to fill.
- `top_p` keeps the token that reaches the probability, as published. It kept only the tokens
  below it.
- `beam_search` starts from one beam, so it no longer returns copies of one sequence.
- Autoregressive decoding runs the model with dropout off and compiles one loop, which later
  calls reuse. It recompiled the transformer at every length.
- `TransformerAutoregressiveModel` reads `positional_encoding`, `attention_dropout_rate`,
  `use_bias`, `activation` and `layer_norm_eps` from its network config. It used the sinusoidal
  encoding for `"learned"` and `"rotary"`, and the defaults of the other four.
- WaveNet applies its config's `dropout_rate`, to the input of each residual block. It read the
  rate and dropped nothing.
- The WaveNet `receptive_field` counts the initial convolution, so it is the number of inputs
  that a prediction depends on. It was `kernel_size - 1` too small.
- `CausalConv1D` applies its `dilation`. It padded for the dilation and convolved without it, so
  the output was too long. The models use it with a dilation of 1.
- The transformer and WaveNet use the `mask` of a padded batch: no position attends to padding,
  and WaveNet reads a padded position as an empty one. Both accepted the argument and ignored it.
- PixelCNN orders the channels of a pixel, as published: green reads red, and blue reads red and
  green. Every channel was predicted without the others, though generation fills them one by one.
- PixelCNN `generate` and `inpaint` run the model in inference mode and compile one loop, so they
  can be called inside `nnx.jit` and `nnx.vmap`, with a traced `inpaint` mask.
- PixelCNN reads `kernel_size` and `dropout_rate` from its config. Its hidden layers were always
  3 by 3 and dropped nothing. Dropout sits between the two convolutions of a residual block, as
  in PixelCNN++.
- The CelebA loader asks for the splits the dataset has (`valid`, where it asked for `validation`)
  and refuses a missing attribute, where it recorded 0 for every image. It took the first rows of
  a split, which is grouped by person, at whatever revision was current.
- The multi-beta VAE benchmark reads the LPIPS result under its name, `lpips_distance`. Its summary
  looked for `lpips_score`, so it never judged the target.
- `ShapeNetDataset` gives a category the same label in every split. Each split numbered its own
  categories, so a split that missed one shifted the labels of the others.
- `ShapeNetDataset` draws its points from the caller's `rngs`, where it used NumPy's global state,
  and names a shape by its directory, where every shape of the ShapeNet layout was called after its
  mesh file.
- `ShapeNetDataset` raises when a category has no mesh or a mesh cannot be read. It logged a warning
  and went on without the shapes, and a failed ModelNet40 download became box models.
- `SpectrogramProcessor` inverts its own transform. The overlap-add skipped the division by the
  summed squared window, so a Hann window with three quarters overlap returned 1.5 times the
  amplitude. The mel inverse no longer passes negative magnitudes on.
- `SpectralAnalysis` places its mel band edges at their exact frequencies and reads `f_min` and
  `f_max`. The edges were rounded down to an FFT bin, so the mel spectra and MFCCs change.
- `MelCepstralMetric` compares mel cepstra over every frame, at coefficients 1 to 13. It spaced its
  filters evenly in hertz, read the first 10 frames only, and included coefficient 0, the loudness.
  `SpectralMetric` uses the shared transform, whose frames cover both ends of the signal. Values of
  both metrics change.
- The word-level tokenizer puts the end-of-sequence token before the padding and keeps it when the
  text is too long. It truncates a pair from the longer sequence first, so the result never exceeds
  the limit, where a long excess could leave more.
- Word ids of `simple_tokenize`, `TextModality.preprocess_text` and the text datasets are the same
  in every process. They came from Python's `hash`, which is salted per process, so saved tokens and
  models did not match after a restart. A text that is too long keeps its end token, and sizes with
  no room for words or markers raise. Ids change. The multi-modal alignment score takes its random
  projections from the `rngs` the suite is built with, not from a salted hash.
- `create_extension("spectral_analysis")` and `create_extension("temporal_analysis")` build without
  a config. The registry imports the shipped extensions when it is imported, so an error in one is
  raised instead of leaving that extension out.
- Every field of `TextEmbeddingConfig` is read. `TextEmbeddings` looked for its sizes in a config
  field that does not exist, so it always built 50,000 tokens by 512 features. The padding token's
  embedding is zero and is not trained, and an even `context_window` keeps the sequence length.
- `AdvancedImageAugmentation` applies rotation and colour jitter to the configured share of the
  images, not to all of them. It rotates about the centre of the pixel grid, and its blur is a
  Gaussian that keeps a constant image constant up to the border.
- `PointCloudModel` and `ProteinPointCloudModel` leave the mapping they are called with unchanged.
  They added `positions`, `mask` and `features` to it.
- `ProteinPointCloudModel.__call__` applies `aatype` embeddings and populates 4D `atom_positions`
  before running extensions even when `atom_positions` is omitted from the input, preserving the
  input batch size and feeding valid residue/atom coordinates to protein extensions.
- `GeometricModel.apply_extensions` passes a shallow copy of dict outputs to `extension.project`
  and merges dict projection returns back into the previous output dict, preserving untouched keys
  such as `embeddings` for downstream extensions and returned outputs across geometric models.
- Energy models keep their mode: `score()` switched a model in evaluation back to training, and
  `generate()` left a model in training without dropout. `EBM.train_step` computes its loss in the
  mode of the model.
- `EnergyBasedModel.generate(rngs=...)` draws from the given keys, which it ignored.
- `persistent_contrastive_divergence` draws the start points and the noise of its chains from
  different keys, and `SampleBuffer.sample_initial` uses one key for each of its draws. They
  shared keys, so the first noise of a chain followed its start point.
- Energy networks read every setting of `EnergyNetworkConfig`. `batch_norm` and `use_residual` did
  nothing in the MLP and the CNN, `dropout_rate` did nothing in the CNN, and `DeepEBM` ignored
  `activation`, `use_bias`, `dropout_rate` and `batch_norm`.
- `DeepEBM` with an `mlp` network flattens its images. Building one raised an error.
- `EBM.generate` and `DeepEBM.generate` use the configured number of steps, step size, noise scale,
  gradient limit and temperature. They applied only to training.
- The Langevin chains no longer fall back to one fixed random key when none is passed, which gave
  every such call the same noise.
- The framework features example calls the VAE with the arguments it has, where a broad `except`
  hid two errors and skipped the forward pass and generation. Its loss compares two different
  arrays, where one random key made them equal and the loss zero, and each section runs once.
- The training overview and the models index page ask a VAE for samples with `n_samples`.
- `DiffusionTrainer` takes the velocity target and the signal-to-noise ratio from the noise
  schedule, which stores `1 - alphas_cumprod`. Subtracting it from one in float32 cost hundreds of
  rounding errors at the first timesteps. The diffusion trainer guide builds its schedules with
  `create_noise_schedule`.
- `DiffusionTrainer` converts its `"snr"`, `"min_snr"` and `"edm"` weights to the prediction type;
  every type got the same weight before. `"edm"` is the weight of Karras et al. (2022) with a
  `sigma_data` setting. `"snr"` is one for a noise prediction, as in Hang et al. (2023).
- `AudioModalityConfig` and `ImageModalityConfig` refuse sizes that are not positive. Zero mel
  channels gave an empty spectrogram, and a zero hop length failed inside the transform.
- `ImageModalityConfig.resize_method` is used. `MultiScaleProcessor` always interpolated linearly,
  and skipped pixels when it shrank an image; it now averages them. An unknown method is refused.
- `MultiScaleProcessor.combine_scales` pads a scale that is an odd number of pixels smaller than the
  largest one. It failed on the mismatched shapes.
- `generate(duration=...)` sets the length of the clips in `BaseAudioModel`, and in `AudioModality`
  for spectrograms. Both used the configured duration. A duration that is not positive raises
  `ValueError`, where 0 used to mean the configured duration.
- `TextProcessor.truncate_sequences` and `pad_sequences` accept `max_length=0`, and
  `EnergyTrainer.run_mcmc_chain` and `generate_samples` accept `num_steps=0`. Zero used to mean the
  configured value; only `None` does now.
- `compute_semantic_similarity` and `compute_diversity_metrics` work with a text `ModalityConfig`.
  They read the padding token and vocabulary size from attributes the config does not have.
- `TextEvaluationSuite` measures vocabulary coverage against the default vocabulary of 10,000 tokens
  when the config gives none, as the other text modules do. It used 1,000.
- Configs that the library builds give tuples where the fields are declared as tuples, so a saved
  and reloaded config equals the original. The metric factories, the benchmark suites and the text
  and tabular defaults passed lists.
- `MultiModalEvaluationSuite` builds its image evaluator with an `ImageModalityConfig`. It passed a
  generic `ModalityConfig` without any image setting.
- A saved experiment reloads with the model config class it was saved with. The loader took the
  first class that accepted the fields, so a DCGAN came back as a WGAN and an IAF as a MAF, and
  conditional GAN and CycleGAN configs could not be loaded.
- A config that holds an enum can be saved to YAML and loaded again, which failed for
  `DistributedConfig`, `HyperparamSearchConfig` and `AudioModalityConfig`. `to_yaml` refuses a value
  that YAML cannot hold and leaves an existing file as it was.
- `ConfigVersionRegistry` stores configs that hold an enum or a path, such as `DataConfig`.
- **The diffusion and flow MNIST examples train for every epoch.** They trained for one
  epoch, because a finished `Pipeline` serves nothing until `reset()`. The documentation
  now also names the `datarax[tfds]` extra that the MNIST examples need.
- `artifex config validate` and `artifex config show` read the file they are given. A file that
  shares its name with a shipped config, such as `default.yaml`, was ignored and the shipped one
  shown. They also report what is wrong with a model config, which was called an arbitrary YAML
  mapping, read a file against the class its keys belong to, and find the shipped geometric model
  configs by name.
- `BenchmarkDataset.load` refuses a file with pickled objects. It used to unpickle them, which
  runs code stored in the file.
- The weight of an extension is applied once. The trainer weighted the loss of the interval,
  bond and backbone constraints a second time, and the geometric models added the dihedral
  constraint without its weight.
- The state of an extension, such as a running average or a random stream, changes with each
  training step. The compiled step used to capture it. `Trainer.validate_step` and
  `Trainer.evaluate` leave the state of the model and of the objective as it was.
- Extension losses are computed from the outputs of the step's own forward pass. `Trainer` ran the
  model a second time for them, and passed no outputs when the batch had no `input` key.
- `Trainer` compiles its step once for a model with a parameter made from a Python number. Such a
  parameter is weakly typed, and the second step used to compile again.
- `AutoregressiveTrainer` trains the transformer and WaveNet of artifex. It could not
  call them before.
- Scheduled sampling replaces a token by the one the model draws for that position from the tokens
  before it. It used the most likely token of the next position. The schedules follow Bengio et
  al. (2015), and `use_teacher_forcing=False` draws every input token after the first.
- An ignored label outside the vocabulary no longer makes the autoregressive loss NaN.
- `AutoregressiveTrainer.generate` runs the model in inference mode and compiles once per shape. It
  used to run the model on a new shape for every token.
- The energy models' `SampleBuffer` keeps its samples in arrays of fixed size. Before, a compiled
  training step lost the stored samples, and a step that was not compiled made JAX compile again
  for each new number of fresh starts and each new fill of the buffer.
  `persistent_contrastive_divergence` returns samples that carry no gradient, and
  `EBM.sample_from_buffer` returns stored samples only, without a share of fresh noise.
- `create_scheduler`: the `cyclic` schedule runs in a compiled step, where it raised an error; the
  `step` schedule keeps dropping after 19 drops; `warmup_steps` applies to the `constant`,
  `exponential`, `polynomial`, `step` and `multistep` schedules, and `min_lr_ratio` to
  `exponential`, `step` and `multistep`, which ignored them. `SchedulerConfig.power` sets the
  exponent of the `polynomial` schedule, which was always linear.
- Metrics: calling a metric runs its `validate_inputs` first, which nothing called before.
  `FIDMetric` accepts sets of different sizes, `FIDMetric` and `ISMetric` any number of channels
  that the feature network takes, and `SSIMMetric` images of any number of channels.
- The logging callbacks record epoch and validation metrics at the trainer's global step, with the
  epoch as a value. They used the epoch number as the step, so Weights & Biases dropped those rows
  and TensorBoard put them on another axis than the batch metrics.
- `ProgressBarCallback` reads metrics when the bar is drawn and not at every step, and keeps the
  epoch's label after the first step. `rich` is a declared dependency.
- The logging callbacks read metrics from the device in one transfer, and only for the steps they
  record. A metric that is not a scalar raises a `ValueError` that names it.
- The average of a diffusion model's parameters starts at the initial parameters. The trainer's
  first average was the model's live parameters. The MNIST example samples from the average.
- `sample`, `generate`, `reconstruct`, `interpolate` and `latent_traversal` of the VAE models run
  the networks in inference mode. With batch normalisation, `interpolate` gave the same output at
  every step, and each call changed the running statistics.
- `VQVAE.decode` uses the codebook entries nearest to its argument. `reconstruct` added noise and,
  like `interpolate` and `latent_traversal`, decoded vectors that are not in the codebook.
- `VQVAE.sample` draws all codes of a latent vector. It failed when `embedding_dim` was smaller
  than the latent dimension.
- A forward pass of `VQVAE` no longer changes the module, so `nnx.jit` compiles it once and
  `nnx.vmap` accepts it.
- `NNXGenerativeModelAdapter.sample` passes the count to the model's `sample` or `generate` by
  position. It passed `batch_size=`, which the model families do not take: they name the count
  `n_samples`.
- `generate` of the GAN models, and `sample` and `generate` of `VoxelModel`, run the networks in
  inference mode. With batch normalisation each call changed the running statistics, and a sample
  depended on the others in its batch. In training mode a generator with dropout raised an error.
- `ConditionalGAN.generate` draws the random labels with a key of their own. Labels and latents
  shared one key.
- **A GAN generator learns from a discriminator that is certain.** The vanilla loss clipped the
  probability, so the gradient of a sample it was sure to reject was zero. `GANTrainer` applied a
  second sigmoid to the scores of `GAN` and `DCGAN`, their hinge, Wasserstein and least-squares
  losses worked on a score bounded to [0, 1], and `CycleGAN` with the vanilla loss took the
  logarithm of a logit.
- **Label smoothing lowers the target of real samples.** `vanilla_discriminator_loss` scaled the
  score instead, so the discriminator was still pushed towards certainty. `GANTrainingConfig`
  refuses `label_smoothing` for the losses that have no labels, where it had no effect, an unknown
  `loss_type`, and negative weights. It is frozen now.

### Removed

- `ProteinBackboneConstraint`'s internal bond and angle metric helpers no longer return scalar
  summaries. Four of them (`c_o_length_mean`, `c_n_next_length_mean`, `ca_c_o_angle_mean`,
  `ca_c_o_angle_std`) were constant `0.0` and never measured; the others duplicated values that
  `validate` and `__call__` compute from the per-bond arrays. Neither public result changes.
- Placeholder chemistry modules: `SE3MolecularFlow`, `SE3CouplingLayer` and `SE3EquivariantLayer`
  (`models.flow.se3_molecular`); `CrossDockedDataset` and `QM9Dataset`; `MolecularFlowsMetrics`,
  `BindingAffinityMetric`, `MolecularValidityMetric` and `DrugLikenessMetric`; and the
  `ProteinLigandBenchmarkSuite`, `ProteinLigandCoDesignBenchmark`, `SE3MolecularFlowsSuite` and
  `SE3MolecularFlowsBenchmark` suites, with their tests, documentation pages and example.
  `create_benchmark_suite("protein_ligand")` now raises `ValueError`. artifex keeps
  domain-agnostic generative models; the datasets generated mock complexes and molecules.
- `ModelAdapter.create` and the image and protein implementations. `create_model` builds the
  model and the adapter's `adapt` changes it; nothing called `create`.
- `modalities.timeseries.adapters` and `TimeseriesModality.get_adapter`. With its default settings
  the `create` of each adapter imported a model or extension module that does not exist, and
  `adapt` returned the model unchanged. `docs/modalities/base.md` lists the model and training
  settings that do what they promised.
- `models.geometric.point_cloud.TransformerBlock`, which nothing built. `PointCloudModel` uses
  `core.layers.transformers.TransformerEncoderBlock`.

## [0.1.22] - 2026-12-14

### Changed

- Updated sibling dependency pins to `calibrax==0.1.33` and `datarax==0.1.21`.

### Fixed

- Cache the `@nnx.jit`-compiled train step per `loss_fn` in `train_epoch_streaming` via a
  `WeakKeyDictionary` so repeated epochs reuse the compiled XLA executable instead of
  retracing on every epoch.
- Evaluate `DPOTrainer`'s `reference_model` through a non-mutating deterministic `nnx.view`
  (`deterministic=True, use_running_average=True`) matching `GRPOTrainer`.

## [0.1.21] - 2026-12-14

### Changed

- Updated sibling dependency pins to `calibrax==0.1.32` and `datarax==0.1.20`.

### Added

- Tree-Mode (`graph=False`, call-time `rngs`, static Python hyperparameters) config-driven
  `MLPConfig`/`MLP`, `TabularResNetBlockConfig`/`TabularResNetBlock` (Gorishniy et al.,
  *NeurIPS* 2021 pre-normalization residual block), and `ResidualMLPConfig`/`ResidualMLP` in
  `artifex.generative_models.core.layers.mlp` (re-exported from
  `artifex.generative_models.core.layers`).

### Breaking

- Relocated `MLP` and `get_activation_function` from `artifex.generative_models.core.base` to
  `artifex.generative_models.core.layers` (`MLP` takes `MLPConfig` + keyword-only `rngs`,
  storing structural hyperparameters as plain static Python values instead of
  `nnx.Cache`/`nnx.Variable` and removing `reset_dropout` so all state leaves are JAX arrays).
  Clears inherited `state_holds_arrays` conformance failures across `MLP`, `MLPEncoder`,
  `ConditionalEncoder`, `MLPDecoder`, `ConditionalDecoder`, `VAE`, `BetaVAE`,
  `BetaVAEWithCapacity`, `ConditionalVAE`, `VQVAE`, and `LDMModel`.

## [0.1.20] - 2026-12-14

### Changed

- Updated sibling dependency pins to `calibrax==0.1.31` and `datarax==0.1.19`.

### CI

- Increased `UNIT_TEST_SHARDS` from `6` to `12` in `.github/workflows/ci.yml` and
  `.github/workflows/upstream-compat.yml` (matching the 12-shard matrix used in `opifex`) to cut
  unit-test wall-clock latency per Python leg.

## [0.1.19] - 2026-12-09

### Added

- Standalone 2D/3D `PatchEmbedding` and `ViTEncoder` (`ViTConfig`) with antialiased spatial-grid
  positional-embedding interpolation (2D bicubic, 3D trilinear) in
  `artifex.generative_models.models.backbones.vit`, reused by `DiffusionTransformer`.
- Generic `Perceiver`, `PerceiverResampler` (with optional `attend_to_latents`), and
  `PerceiverCrossAttentionBlock` (using `flash_dot_product_attention`, `keep_rngs=False`,
  `.train()`/`.eval()` mode handling, and all-False `context_mask` NaN guards) in
  `artifex.generative_models.models.backbones.perceiver`.
- Backbone-injected `ConsistencyModel` (`ConsistencyConfig`, `consistency_scalings`,
  `consistency_preconditioning`, `karras_sigmas`) with EDM input/noise preconditioning, exact
  boundary conditioning (`f(x, sigma_min) == x`), integer-safe noise-level promotion, unreduced/mean
  iCT Pseudo-Huber and L2 losses with optional `1 / (sigma_next - sigma_curr)` weighting and cloned
  `rngs` dropout-mask replay, x64-safe pinned Karras schedules, and 1-step/multistep sampling
  accepting optional custom base `noise` while skipping redundant terminal `sigma_min` evaluations
  in `artifex.generative_models.models.diffusion.consistency`.
- Optional `backbone: nnx.Module | None = None` injection across `DiffusionModel`,
  `DDPMModel`, `DDIMModel`, `ScoreDiffusionModel`, and `GuidedDiffusionModel` with
  `DiffusionConfig.backbone: BackboneConfig | None = None`.
- `prediction_type: Literal["epsilon", "x0", "v"]` (Salimans & Ho, ICLR 2022)
  and `snr_gamma: float | None` Min-SNR-$\gamma$ loss weighting (Hang et al.,
  ICCV 2023) on `DiffusionConfig` and `NoiseSchedule` (including
  `LatentDiffusionConfig` and `LDMModel.loss`), supporting `mse`, `l1`,
  and `huber` objectives (while `ScoreDiffusionConfig`/`ScoreDiffusionModel`
  and `StableDiffusionConfig`/`StableDiffusionModel` explicitly refuse
  non-default `prediction_type` or `snr_gamma`).
- PyTree-polymorphic Runge-Kutta and open-interval collocation steppers in
  `artifex.generative_models.core.sampling.ode` (`euler_step`, `midpoint_step`,
  `ralston3_step`, `rk4_step`, `gauss_legendre2_step`, `ode_sampling`).
- Continuous-time `FlowMatchingModel`, `FlowMatchingConfig`, and
  `FlowLogProbConfig` with open-interval boundary integration for `"x_start"`
  and `"noise"` parameterizations (including custom `ode_stepper` callables),
  `2B`-batched classifier-free guidance, deterministic `nnx.view` eval-mode
  sampling/integration, and exact or Rademacher-Hutchinson log-density evaluation
  via pure-state `jax.lax.scan` (Lipman et al., ICLR 2023; Grathwohl et al.,
  ICLR 2019).
- Mean-cost-normalized, thresholded minibatch Sinkhorn optimal transport coupling
  (`coupling="sinkhorn"`, `sinkhorn_threshold=1e-4`, public
  `FlowTrainer.couple_source_noise`; Tong et al., TMLR 2024; Pooladian et al.,
  ICML 2023; Cuturi, NeurIPS 2013) with zero-marginal `loss_mask` isolation and
  validated `("velocity", "x_start", "noise")` targets in `FlowTrainer`.
- Unbiased `Dr.GRPO` group advantage estimation (`advantage_estimator="drgrpo"`
  with optional `GRPOConfig.max_horizon` fixed-horizon sequence normalization;
  Liu et al., arXiv:2503.20783), zero-variance group masking, dimension-invariant
  closed-form Gaussian KL via `IterativePolicyAdapter.transition_mean_std`,
  refusal of non-zero `entropy_coeff` or sequence-only `max_horizon` on
  iterative rollouts, and explicit `(model, batch, reference_model=None)`
  support on `GRPOTrainer.create_loss_fn()`.
- Flow-GRPO windowed ODE/SDE rollout utilities (`FlowSDERolloutConfig`,
  `rollout_flow_grpo_window`, `validate_flow_sde_window`,
  `flow_sde_step_mean_std`, `gaussian_transition_kl`), window-sliced
  `FlowGRPOPolicyAdapter` evaluating active stochastic window steps via
  unconditional pure-state `jax.lax.scan` without per-step parameter copies
  (Liu et al., arXiv:2505.05470), and
  `examples/generative_models/flow/flow_matching_ot_grpo_example.py`.

### Changed

- **Breaking:** `artifex.generative_models.training.rl.IterativePolicyAdapter`
  now requires `transition_mean_std(batch) -> tuple[jax.Array, jax.Array]`
  alongside `transition_log_probs(batch)` so `GRPOTrainer` computes
  dimension-invariant closed-form Gaussian transition KL (`0` external call
  sites across sibling repositories `cellifex`, `DiffAV`, `DiffBio`, `DiffChem`,
  `fluctifex`, `opifex`, `receptifex`, and `simulacrax`).
- `DiffusionTransformer` now delegates patch tokenization to `PatchEmbedding`, moving its
  patch-projection parameter paths from `patch_embed/{kernel,bias}` to
  `patch_embed/proj/{kernel,bias}` and raising `ValueError` on spatial dimensions not divisible by
  `patch_size` instead of silently cropping inputs.
- Pinned Avitai sibling dependencies to `calibrax==0.1.30`, `datarax==0.1.18`, and
  `substrax==0.1.45` (`substrax[notebooks,testing]==0.1.45`), delegating `FlowTrainer`
  minibatch entropic OT coupling to `calibrax.metrics.functional.sinkhorn_plan` (with
  `stop_gradient`-detached cost/regularization, pure-JAX independent-coupling fallback by
  default via `sinkhorn_on_nonconvergence="fallback"` for `shard_map`/SPMD/`jax.export`
  compatibility, opt-in `"error"` fail-fast mode, and `ot_converged`/`ot_marginal_error`
  metrics), migrating `Trainer`,
  `create_data_pipeline(..., shuffle=False)`, `train_epoch_streaming`, `ProteinDataset`
  (`record_identity = RecordIdentity.INDEXED`, `IndexedHostRead` host batches,
  `element_spec()`), and the modality dataset factories (removing source-level `shuffle`
  from `create_*_dataset` in favor of `Pipeline(..., shuffle=True)`; `0` external callers
  across sibling repositories) to the `datarax 0.1.18` pipeline and `Batch` APIs.

### Fixed

- `ClassifierGuidance.__call__` converts raw model predictions to noise space,
  applies the Dhariwal & Nichol (NeurIPS 2021) $\sqrt{1 - \bar{\alpha}_t}$-scaled
  per-sample gradient shift without $1/B$ batch-size attenuation, and converts
  back into `model.prediction_type` (`"epsilon"`, `"x0"`, or `"v"`).
- `DiffusionModel.generate`, `DDPMModel._sample_ddim`, `DDIMModel.ddim_sample`,
  `DDIMModel.ddim_reverse`, and `GuidedDiffusionModel.generate` evaluate in
  deterministic eval mode via `nnx.view` + pure-state `jax.lax.scan` (composing
  across `nnx.jit` and `jax.jit`/`jax.vmap`/`jax.grad` while preserving
  `BatchNorm` running statistics on train-mode backbones), honor
  `DDPMConfig.clip_denoised` instead of unconditionally clamping samples to
  `[-1, 1]`, and update `docs/user-guide/inference/optimization.md` to use
  `@nnx.jit` over explicit module arguments.

## [0.1.18] - 2026-12-03

### Added

- Domain-agnostic constraint and potential-guidance primitives in
  `artifex.generative_models.extensions.base.constraints` (`flat_bottom_excess`,
  `flat_bottom_penalty`, `box_project`, `BoxConstraintExtension`,
  `FlatBottomConstraintExtension`, and `PotentialGuidanceExtension`) with frozen
  configs (`BoxConstraintConfig`, `FlatBottomConstraintConfig`,
  `PotentialGuidanceConfig`) exported from `artifex.configs` and
  `artifex.generative_models.extensions`. All three modules pass NNX Tree Mode,
  `nnx.jit`, `nnx.view`, and gradient checks without storing RNG state.
- A `CodSpeed` workflow times the model benchmarks under
  `tests/artifex/benchmarks/performance/` on CodSpeed's bare-metal runner, in walltime mode, for
  every pull request from this repository and every push to `main`. The job is substrax's
  reusable `codspeed.yml` (0.1.41), called pinned by commit, so the stack keeps one copy. On
  `ubuntu-latest` the same benchmarks read up to 2.25 times apart between runs of unchanged
  benchmark code (nine pushes to `main`, 2026-11-25 to 30), since the runner assigns different
  CPUs, so no baseline kept there detects a smaller change. The new `performance` extra holds
  `pytest-codspeed`. Until the repository is enabled in CodSpeed (`CODSPEED_TOKEN`, or the
  repository variable `CODSPEED_OIDC_ENABLED=true`) the job runs the benchmarks as tests and
  skips the upload.

- A ban on reading a clock in tests, as ruff's `banned-api` rule (TID251) applied to `tests/`
  alone: `time.perf_counter`, `time.time`, `time.monotonic`, `time.process_time`, their `_ns`
  forms, `timeit`, and calibrax's `time_calls` and `compare_calls`. It keeps the time limits
  removed below from coming back; library code reads the clock as before. A read that belongs
  in a test carries `# noqa: TID251` and its reason, as the two lines of the duration reporter
  in `tests/utils/pytest_hooks.py` do.

### Removed

- Placeholder `artifex.generative_models.extensions.chemical` (`ChemicalConstraints`,
  `MolecularFeatures`), `artifex.generative_models.modalities.molecular`
  (`MolecularModality`, `PharmacophoreExtension`), and `ChemicalConstraintConfig`
  from the core domain-agnostic generative modeling library.
- Every pass or fail limit on elapsed time in the tests, and the `Performance Tests` job of
  `ci.yml`. A limit in seconds, or a ratio of two timings, measures the machine as well as the
  code: `test_ddpm_performance` failed on a macOS runner at 3.45 s against 2.0 s while the same
  construction measured 39 ms on Linux at v0.1.15, v0.1.16 and `main` alike, and one callback
  limit had been raised from 1.5 to 2.5 microseconds after a 1.527 reading. What each limit
  stood for is now held by a count that is the same on any machine, or measured by CodSpeed:
  - an idle `ModelCheckpoint`, `JAXProfiler` or `MemoryProfiler` step starts its own hooks and
    nothing else (function starts counted with `substrax.testing.counted_calls`), each with a
    control showing a save or a collection is counted;
  - a second UNet call at the same shapes compiles nothing (`expect_compiles`), with a control
    at a new shape;
  - the VAE training step and the UNet forward pass and training step are CodSpeed benchmarks
    beside the five existing ones.
  Removed without a replacement: the three tests that timed `CallbackList` dispatch, which is
  substrax's code; the compile-time limits (a repeated ahead-of-time compile is served from
  JAX's cache, 23 ms then 0.1 ms measured, so rounds of it time the cache); the batched-versus-
  per-row timing ratio, whose property `test_batched_encoding_is_one_vectorized_computation`
  holds by counting compiled kernels; and the unused timing helpers
  (`ModelTestRunner.timing_test`, `timing_utils`, the `timing_context` fixture,
  `run_performance_tests`).
- The performance leg's benchmark upload and the `[tool.pytest-benchmark]` table. The upload
  step read `benchmark-results/` while pytest-benchmark saved under `.benchmarks/`, so each of
  27 performance jobs on `main` (2026-10-10 to 11-30) logged "No files were found with the
  provided path" and no benchmark data was ever kept; nothing read it. pytest-benchmark reads
  no such table: those jobs ran with `disable_gc=False` and `warmup=False` against the table's
  `true` for both. CodSpeed keeps the benchmark history now.

### Changed

- `Extension` and its base subclasses accept optional `rngs: nnx.Rngs | None = None`
  and no longer store an unused `self._rngs` attribute, resolving `nnx.view` and
  Tree-Mode `RngCount` duplication failures on `SamplingExtension` and
  `AdvancedImageAugmentation`.
- Protein dihedral angle computation in `extensions.protein.constraints` and
  `visualization.protein_viz` now shares a single Blondel-Karplus implementation
  backed by `substrax.math.safe_norm` and `substrax.math.safe_atan2`.
- Updated Avitai sibling pins to `substrax==0.1.44` and `calibrax==0.1.29`, and
  aligned `RELEASING.md` to keep `.github/workflows/macos.yml` nightly and on
  demand rather than release-blocking.
- The unit selection of `ci.yml` runs in six shards per Python version, balanced by the
  durations recorded in `.test_durations`. A run waits for its slowest unit shard (run
  46512079815: 45.5 minutes, with shards of 22.5 to 38.8), and split by test count the slowest
  of four shards took 1.24 times the average (median of 38 shard sets, 2026-11-20 to 11-30).
  Setting up a shard takes seconds, so six cost the tests' own time and no more. Refresh
  `.test_durations` with pytest-split's `--store-durations` when the suite changes shape.
  `macos.yml` keeps four shards: it runs two jobs at a time, so more would not shorten it.
- The integration and end-to-end jobs of `ci.yml` start with the unit tests. They ran after them,
  one after the other, and added about four and a half minutes to the end of every run (run
  46512079815: integration at +40.8 minutes, end-to-end at +42.8); neither reads anything the
  unit tests produce.
- The weekly Upstream Compatibility job runs the unit selection in shards, as `ci.yml`
  does. One job ran all of it until the suite outgrew the job's 90-minute limit: 47, 55 and
  72 minutes over three weeks, then cancelled at the limit 98% of the way through 8,764 tests,
  the longest of which took 154 s. Each shard has 60 minutes, a limit set when the selection ran
  in four shards split by count: over 152 such shard jobs in `ci.yml` (19 runs, with coverage)
  a shard took 15.5 to 43.5 minutes.
- No push or pull request runs on macOS any more. Pushes to `main` added eight macOS unit-test
  shards and a macOS build, about 250 runner-minutes a push (three runs, 2026-11-29 and 30), on
  runners that queue for hours. A new `macos.yml` runs the same unit selection and the build on
  `macos-15` nightly when `main` has moved since the last green night, and on demand, two runners
  at a time. `RELEASING.md` runs it on the release commit before the tag.
  `build-verification.yml` takes its runner from the caller, and a merge of a tree its pull
  request already tested now skips the unit tests instead of narrowing them to macOS.

## [0.1.17] - 2026-11-30

### Added

- `RELEASING.md` gains two steps before the changelog is cut: the `griffe` API diff against the
  previous tag, and a downstream import check that parses every sibling checkout declaring
  `avitai-artifex` and executes each `artifex` import against the tree being released.

### Changed

- **Breaking:** a layer's mode comes from `.train()`, `.eval()` or `nnx.view`, and no longer
  from a call argument. The `deterministic` argument is removed from `__call__` on
  `FeedForwardNetwork`, `TransformerEncoderBlock`, `TransformerDecoderBlock`,
  `TransformerEncoder`, `TransformerDecoder`, `PositionalEncoding` and its sinusoidal, learned
  and rotary subclasses, `EGNNBlock`, `EGNNLayer`, the multi-modal `MultiModalProcessor`,
  `CrossModalProcessor`, `ModalityFusionProcessor`, `CrossModalAttention`, `HierarchicalFusion`
  and `ModalityDropout` and the adapter's `encode`, `decode` and `forward`, and the geometric
  models `GeometricModel`, `GraphModel`, `MeshModel`, `PointCloudModel` and its
  `TransformerBlock`, `ProteinGraphModel`, `ProteinPointCloudModel` and `VoxelModel`.
  `TransformerAutoregressiveModel.__call__` and `encode` lose `training`. Passing either
  argument to a layer raises `TypeError`. A freshly built layer trains, as `nnx.Dropout` does:
  it applies dropout and needs the caller's `rngs`; after `.eval()` a call takes no `rngs` and
  repeats exactly. `ModalityDropout` keeps its mode as `deterministic` and defines `set_view`.
  `sample` and `generate` on these models follow the module's mode where they used to force
  dropout off, so call `.eval()` before sampling; `VoxelModel` would otherwise update its batch
  statistics while sampling. Sibling call sites that pass the flag: DiffBio
  `operators/epigenomics/contextual.py` and `operators/foundation_models/transformer_encoder.py`
  (`TransformerEncoder`); DiffAV `data/encoders/agent.py`, `fusion.py`, `lidar.py`
  (`TransformerEncoderBlock`) and `models/factorized_backbone.py` (`FeedForwardNetwork`).
- **Breaking:** the mode arguments no call ever read are removed: `deterministic` on
  `CliffordConv`, `CliffordLinear` and `CliffordSpectralConv` layers, and `training` on the
  `IAF`, `MAF`, `RealNVP` and `ConditionalNormalizingFlow` forward calls and `IAF.log_prob`.

### Fixed

- `.eval()` now turns off the attention dropout of the transformer blocks and the dropout of
  the positional encodings, the EGNN layers and the multi-modal attention. Their
  `deterministic=False` default was forwarded to `nnx.MultiHeadAttention` and `nnx.Dropout`,
  where a call argument takes precedence over the mode, so an evaluated model still drew
  dropout masks and two evaluation calls disagreed.

## [0.1.16] - 2026-11-29

### Added

- `tests/artifex/nnx_conformance/` runs substrax's NNX conformance checks over every NNX module
  class in the package, one case module per family under `cases/`: the core layers and base
  networks, the backbones, losses and distributions, the VAE, flow, GAN, diffusion,
  autoregressive, energy, geometric and audio models, the extensions, the modalities and the
  benchmark metrics, 2,143 checks over 243 classes. Each class is
  built with the capabilities it claims (dropout, batch statistics, independent rows), and a
  model with two directions runs both: a flow's forward and inverse, a GAN's discriminator and
  its generator on given latents, a denoiser with the x0 estimate and posterior its reverse step
  uses. A distribution has a second case that draws samples with the key the check chooses, which
  owes `output_follows_key` in place of `eval_deterministic`. A module whose tests call it one
  sample at a time is called per row. 37 classes are
  exempt with a written reason (base classes, private parts run through their owner, modules
  that take strings or need a trained generator), and a test fails for any concrete module with
  neither a case nor an exemption. The 498 checks 157 classes fail today are strict expected
  failures, each naming its
  defect and its row in the audit register, and each must fail with `ConformanceError` rather
  than crash: `.eval()` overridden by a `deterministic=False` default (transformers, positional
  encodings, EGNN, the DiT blocks, the CLIP text encoder), BatchNorm statistics that never update
  in `.train()` (ResNet blocks) or update in `.eval()` (`CliffordBatchNorm`), `CliffordGroupNorm`
  pooling over the batch, hyperparameters held in Variables (`MLP`, `CNN` and every encoder and
  decoder built on them), sampling keys drawn from a stored `Rngs` in a forward pass (VAE,
  latent diffusion), a stored `Rngs` shared with a child module, which tree mode refuses (the UNet
  blocks, the diffusion models built on UNet1D, Stable Diffusion, the neural spline flow), a
  stored `Rngs` that `nnx.view` draws a key from, because its `default` stream answers the
  `set_view` probe (66 classes: the UNet blocks and backbones, and every model, extension,
  modality and metric that keeps `self.rngs`), state created on the
  first call (Glow, VQ-VAE), MADE hidden units with no input (MAF, IAF), and an `nnx.jit`
  decorator on `SE3MolecularFlow.log_prob` that breaks an outer gradient, outputs that are host
  values rather than arrays (metric and evaluation-suite floats, an extension's
  `extension_type` string), outputs without a batch axis (`MeshModel`'s template faces, results
  squeezed for a batch of one), a distribution's Python-int hash cached in `nnx.Cache`, and rows
  coupled through batch-wide statistics. One cause is a flax
  defect rather than an artifex one, named as such: `nnx.Embed` fixes its dtype when built, where
  linen's `Embed` resolves it at call time, so a float64 copy looks up in float32 (`LabelEmbedder`,
  the CLIP token embedding, the SE(3) atom embedding). `cases.NOT_APPLICABLE` holds the two checks
  a module does not owe by design: VQ-VAE's straight-through gradient, and the finite-difference
  check of a Beta draw, whose gradient is the implicit reparameterization gradient of its Gamma
  draws rather than the derivative of the sampler at a fixed key. A fix deletes its entries; an
  entry whose check passes fails the suite.
- Strict expected failures guard two defects no conformance check reaches: `SE3EquivariantLayer`
  with `in_features != out_features` raises, and a CycleGAN generator configured with dropout
  never applies it.

### Fixed

- `GraphModel` and `PointCloudModel` draw their parameters from the caller's `rngs`. Given an
  `nnx.Rngs` with a `params` stream and no `dropout` stream, each replaced it with a new one
  built from a single `params` draw and a derived dropout key that nothing reads, since dropout
  takes its key at call time. The parameters such a caller gets change; with a `default` or a
  `dropout` stream present they are unchanged. `PointCloudModel` also built two layers with
  `rngs or nnx.Rngs()`, a fallback its required `rngs` never reached.
- The custom-layer and attention examples in the architectures guide build `nnx.Dropout(rate)`
  and pass `rngs` at call time, in place of a dropout layer holding its own stream and a
  `deterministic` flag.
- `hmc_sampling`, `nuts_sampling`, `mala_sampling` and `mcmc_sampling` take
  `return_info=True` to return `(positions, info)`, where `info` is blackjax's own step
  information for every sampling step (`acceptance_rate`, and `is_divergent` for HMC and NUTS),
  stacked on a leading axis of length `n_samples` and, with thinning, a second axis of length
  `thinning`. The removed wrapper classes were the only way to see an acceptance rate or a
  divergence through this package, and the run functions discarded both. Burn-in steps are not
  reported.
- The sampling run functions run on blackjax's own loop. `hmc_sampling`, `nuts_sampling`,
  `mala_sampling` and `mcmc_sampling` split their key once into a burn-in key and a sampling
  key and run each phase with `blackjax.util.run_inference_algorithm`, which gives every step a
  key derived from the phase's key in one split; the three copies of a hand-written loop that
  threaded a key through its carry are gone. **The draws for a given key change.** Thinning is
  `blackjax.util.thin_algorithm` and keeps the last draw of each block, where the first was kept
  and the steps after the last returned draw were computed and discarded. `mcmc_sampling` runs
  blackjax's Gaussian random-walk kernel in a scan and starts at `init_state`: it added
  undocumented `N(0, 0.01^2)` noise to the start, and its Python loop over a compiled step could
  not be compiled as a whole (50 steps took 13.6 s to trace and compile on one CPU, 100 steps
  exceeded 6 GiB). `sde_sampling` is one scan with a key per step from one split and the time
  of step `i` computed as `t_start + i * dt`; it accumulated time by repeated addition. A
  scalar start runs under `jax.jit` (it called `.item()` on a traced value), and a tuple or
  nested-dict start gets an identity metric of its flattened size (a tuple got size 1, a nested
  dict raised). The law of the draws is tested the way TensorFlow Probability tests its kernels:
  chains started from exact draws of the target, compared with the target's CDF across 20,000
  independent chains at a false-failure rate of 1e-6, with planted defects that must be
  rejected; the two statistical tests marked `xfail(strict=False)` and the two that started the
  chain at the target mean are replaced.
- `milstein_step` computes its correction with the exact derivative of the diffusion. With no
  `diffusion_grad_fn` it took a forward difference with a step of 1e-6, which float32 cannot
  resolve: for `g(x) = 0.5 x` the derivative came out as 0.477 at `x = 1` and `x = 10` and as 0
  at `x = 100`, so the correction was wrong or absent and the scheme converged at the
  Euler-Maruyama rate (measured strong order 0.51 on geometric Brownian motion from
  `x0 = 100`, 2,000 paths, 16 to 256 steps). The product `g * dg/dx` is now a Jacobian-vector
  product of the diffusion with its own value (`jax.jvp`), as diffrax's `ItoMilstein` takes
  it, and the same measurement gives 1.01. The step is the Ito form for diagonal noise, which
  its docstring now states.
- Float64 attention computed its softmax in float32. flax's `dot_product_attention` hands
  attention with no dropout and no sown weights to `jax.nn.dot_product_attention`, which casts
  the logits to float32 before the softmax for every input dtype, so float64 attention agreed
  with a float64 reference only to about 2e-7. `flash_dot_product_attention` now applies the
  rule float64-preserving implementations follow, a softmax in `promote_types(dtype, float32)`
  (AlphaFold 3's `xla_attention.py`, equinox's `nn/_attention.py`): a compute dtype wider than
  float32 takes flax's own `dot_product_attention_weights` path, whose softmax runs in the input
  dtype. It now agrees with a NumPy float64 reference within the rounding bound derived from the
  dot-product error analysis, about 1e-13 here. The float32, bfloat16 and float16 paths are
  unchanged.
- Every `nnx.MultiHeadAttention` in the package passes `attention_fn=flash_dot_product_attention`:
  the transformer encoder and decoder blocks, the multi-modal fusion and cross-modal attention,
  the DiT block, the UNet cross-attention block and the point-cloud attention. In float32 each
  traces to the same program as flax's default, so the change costs nothing there; float64 gets
  the fix above, and on a GPU bfloat16 and float16 attention can use the fused cuDNN kernel.
  `CrossAttentionBlock` now passes the float64 gradient conformance check.
- `test_batch_processing_efficiency` ran its wall-clock speedup ratio in the unit leg, where the
  result depends on the machine's load. It is marked `slow`, so it runs in the performance leg
  one test at a time without coverage. It timed eager encoder calls with `time.time()` and
  never waited for them, so it compared dispatch costs; it now times the compiled encoder with
  calibrax's `time_calls`, which warms each form up at its own shape, waits for each call's
  whole result and reports the median. Alone on CPU, three runs each, the batched call measured
  3.90-4.05x the per-row loop at a batch of 4, 7.73-8.12x at 8, 15.73-21.40x at 16 and
  22.26-32.91x at 32, against the unchanged floors of 2, 4, 8 and 16. The unit leg checks the
  property the ratio rests on with
  `test_batched_encoding_is_one_vectorized_computation`: calibrax's `CompilationProfiler` counts
  the same 101 compiled kernels for a batch of `n` as of `2n` (from 2 to 64), against 121 to
  2,107 for a control encoder that loops over rows, and its rows pass substrax's
  `check_rows_independent`. The timing test's own `atol=1e-6` equality
  held only for identical rows; batched and single-row float32 matmuls differ by up to
  17.5 eps on varied rows.
- The theory pages' code blocks (`docs/user-guide/concepts/*-explained.md`) run, joined in page
  order in a fresh interpreter, which a contract test now checks; all six pages failed it. Where
  the code contradicted the page's mathematics, the code follows the page: autoregressive decoding
  fills token t from the logits at t - 1, top-p keeps the token that crosses p, the EBM
  regulariser is alpha times the mean squared energy, the Langevin step matches artifex's, and the
  VAE loop draws a fresh key each step.
- The five model benchmarks in `tests/artifex/benchmarks/performance/test_model_performance.py`
  (VAE encode and sample, DDPM noise prediction, DCGAN generator, RealNVP forward) called eager
  models and returned without waiting. JAX dispatches asynchronously, so each round timed the
  dispatch of the operations, not their run. Each now times one `nnx.jit` program, compiled at
  the timed shape before the first round, and a round returns only once the whole result is
  ready (`jax.block_until_ready`). `test_every_benchmark_waits_for_its_result` fails when a
  benchmark in the file is called without that wait. The sampling benchmark had warmed up at 2
  samples and timed 8; it now warms at 8.
- `test_vae_training_step_performance` timed one eager forward pass and loss, with no gradient,
  no update and no wait. It now times `VAETrainer.train_step` under `nnx.jit`, gradient and
  optimizer update included, with calibrax's `time_calls`, against the same 1 s budget.
  `test_model_compilation_time` timed model construction plus one eager call, which compiled no
  whole program. It now builds the model first and times only `lower(...).compile()` of the
  jitted encoder, which XLA compiles once and the next call reuses, against the same 10 s budget.

### Changed

- **Breaking:** every module with dropout takes its dropout keys at call time,
  `rngs: nnx.Rngs | None = None`, and passes them to each dropout layer it reaches, as flax's
  `nnx.Dropout` and `nnx.MultiHeadAttention` take them (the explicit style flax's randomness guide
  recommends). Before, several modules accepted `rngs` and ignored it, and the transformer,
  point-cloud, graph, DiT, GAN, energy, multi-modal, CLIP and text-embedding paths drew from the
  dropout layers' own streams whatever the caller passed. A caller that closes over an `nnx.Rngs` inside `nnx.grad`, `nnx.value_and_grad` or `nnx.jit` and
  passes it to a model now gets flax's `TraceContextError`, because the model draws from it inside
  the trace: pass it as an argument of the transformed function instead, as flax's examples do,
  and not the `Rngs` the model was built with, which flax refuses as inconsistent aliasing. A
  composite calling children of different kinds (a GAN's generator and discriminator, an energy
  model's energy function) passes `rngs` only to a child whose signature accepts it, the rule
  `nnx.Sequential` applies (`core.keyword_routing.call_with_accepted_keywords`), so a network
  without dropout keeps a signature without `rngs`. `PatchGANDiscriminator.__call__` now runs the
  shared `_call_without_conversion` after converting its input, instead of a second copy of it.
- **Breaking:** no dropout or attention layer holds a key of its own. The 23 `nnx.Dropout`
  layers are built `nnx.Dropout(rate)`, as flax's own examples build them, and the eight
  `nnx.MultiHeadAttention` sites pass `keep_rngs=False`; `FlashMultiHeadAttention` defaults
  `keep_rngs` to `False`. A call that applies dropout passes its keys as `rngs`, and without them
  flax raises rather than drawing from a stream the caller cannot see; `.eval()` turns dropout
  off, so an evaluation call needs none. A constructor's `rngs` now only initialises parameters
  (and, until a model's draws move to call time, its `sample` stream), so `nnx.Rngs(params=...)`
  is enough to build any dropout-bearing module. `CycleGANGenerator` and `CycleGANDiscriminator`
  configured with dropout now build (assigning `self.dropout = None` first had made the
  attribute static), and the discriminator's forward pass and CycleGAN's `generator_objective`
  and `discriminator_objective` take `rngs`; the generator still never applies its dropout.
  Code that trains these modules without passing keys now raises, including in the sibling
  packages that import `MLP`, `CNN`, the transformer blocks and the attention layers, once they
  pin this release.
- **Breaking:** a distribution takes its sampling key at call time and holds none. The
  constructors of `Normal`, `Beta`, `Bernoulli`, `Categorical`, `OneHotCategorical`, `Mixture`,
  `MixtureOfGaussians`, `AffineTransform` and `TransformedDistribution` no longer take `rngs`
  (they build their parameters from values), and `sample(sample_shape, *, rngs)` requires an
  `nnx.Rngs`. The draw uses the stream the instance names in the new keyword
  `rng_collection` (`"sample"` by default, as flax's `nnx.Dropout(rng_collection=...)` names its
  stream), falling back to `default`; anything but an `nnx.Rngs` raises `TypeError`, and an
  `nnx.Rngs` with neither stream raises flax's `KeyError` (`substrax.rng.stream_key`).
  `Distribution.__call__` is removed: call `log_prob(x)` or `sample(rngs=...)`. `Mixture.sample`
  keeps its key scheme, one key split into the choice and one per component, and now traces
  under `nnx.jit` (its sizes were read from traced values). The private `_get_rng_key`,
  `_split_rng_key` and `_create_parallel_rngs` helpers are removed. With no stored `Rngs`, the
  distributions split in tree mode and `nnx.view` no longer draws a key from them. opifex builds
  `Normal(..., rngs=...)` in three tests and one documentation example, which break when it pins
  this release.
- **Breaking:** the sampling functions take their key by keyword and their target as a scalar
  log-density. `hmc_sampling`, `nuts_sampling`, `mala_sampling` and `mcmc_sampling` are called
  `f(log_density_fn, init_state, n_samples, *, key, ...)`, `sde_sampling` takes `*, key` after
  `t_span`, and `euler_maruyama_step` and `milstein_step` take `*, key` last; every option is a
  keyword. They are pure JAX functions, so the key is one JAX key with no default, checked
  first by `substrax.rng.require_key`: an `nnx.Rngs` (which was accepted, and from which
  `sde_sampling` drew its `params` stream), `None`, a batch of keys and anything else that is
  not one key raise one `TypeError` naming what was passed. `nuts_sampling` requires `step_size`: it does not adapt it, and its default
  was `1e-3`. A target is a callable returning the scalar log-density of one position, as
  blackjax's `logdensity_fn` is, and the parameter is named `log_density_fn`: a target returning
  one value per coordinate was summed silently and is now refused with a message naming the
  contract, as are a `Distribution` object passed as the target, an integer or complex position
  and an integer- or complex-valued target (a complex parameter is two real coordinates). For a distribution with independent coordinates pass
  `lambda x: dist.log_prob(x).sum()`; a `log_prob` that already reduces over its event
  dimensions is a target as it is. Removed: the stateful wrappers `BlackJAXHMC`, `BlackJAXNUTS`,
  `BlackJAXMALA` and `BlackJAXSamplerState`, which threaded a key through their state (blackjax's
  own `SamplingAlgorithm` is the stepping interface); `metropolis_step`; the `SamplingAlgorithm`
  base class (`core.sampling.base`); `ancestral_sampling` (`core.sampling.ancestral`), which drew
  from one distribution and was no ancestral sampler; and `DiffusionSampler`
  (`core.sampling.diffusion`), whose `step` failed on a real model. What should replace the last
  two is tracked in issues 71 and 72; the assertions their tests held about the shared noise
  schedule moved to the schedule's own tests first. opifex's BlackJAX inference backend imports
  the four wrapper names and the base class, re-exports them, and passes the key and the target
  in the old form (the key third and positionally, the target as `log_prob_fn`), so it breaks
  when it pins this release; two of its test files build `BlackJAXSamplerState`, and two
  docstrings and one documentation page name it. It always passes `step_size`.
- The `blackjax` pytest marker is removed. No test carried it, so `-m blackjax` selected
  nothing and the `not blackjax` filter in the unit leg and the upstream-compatibility job
  deselected nothing; both now run `-m "not slow"`. The sampling tests are run by directory,
  and the two near-identical READMEs beside them are one.
- The Avitai siblings are pinned exactly at their latest releases: `calibrax==0.1.24`,
  `datarax==0.1.17` and substrax (next entry), so the latest versions always install together
  and each sibling release is followed by an artifex release that only moves the pins. The lock
  moves calibrax from 0.1.20 to 0.1.24.
- `substrax==0.1.40`, the test extra's `substrax[notebooks,testing]` included. From 0.1.32 its gradient
  checks take their float64 finite differences with a step of 1e-6 instead of `check_grads`'
  1e-4, and two correct gradients the old step failed now pass their conformance check,
  `SE3EquivariantLayer`'s (truncation error) and `StyleGAN3Generator`'s (a step across a
  `leaky_relu` kink). 0.1.33 adds the conformance check `view_matches_modes`, which runs
  `nnx.view(..., deterministic=..., use_running_average=...)` against `.eval()` and `.train()`.
  0.1.34 adds `Case.rng_streams`, so a module that takes its randomness at call time (`rngs=`)
  is checked with keys the check chooses. 0.1.35 makes the checks report what they used to crash
  on or pass vacuously: a Variable holding a Python value, a call returning anything but arrays
  (strings, host floats, nothing), integer outputs, outputs of different structure, and an output
  without a batch axis. 0.1.36 runs `train_dropout_varies`'s same-key comparison with every PRNG
  key the module holds changed, so a dropout layer the call-time key does not reach, or noise
  from a stored stream, fails it. 0.1.37 adds `[tool.substrax.examples] pending`, which holds an
  example back with a stated reason until the fix it waits on lands. 0.1.38 adds
  `substrax.rng.stream_key` and the stream-name constants, and a conformance case kind for calls
  that draw (`Case(draws=True)`), checked by `output_follows_key`. 0.1.39 adds
  `substrax.rng.require_key`, the guard a pure function puts on its key, which the sampling
  functions call. 0.1.40 adds `substrax.testing.accuracy`, assertions that accept a result by
  its error in units of its dtype's rounding (LAPACK's test ratios, threshold 30), which the
  sampling and noise-schedule tests use against float64 references in place of bounds that
  counted the tested code's operations; it requires `chex`, which the lock already held. The
  lock moves substrax from 0.1.31 and nothing else.
- **Breaking:** `ModelTypeRegistry` is built on calibrax's `Registry`, so registering a model
  type twice raises calibrax's `DuplicateRegistrationError` (a `ValueError`, exported from
  `calibrax.core`) and keeps the builder registered first. `DuplicateBuilderError` is removed, and
  `list_builders()` is replaced by the inherited `list_names()`; `get_builder` still raises
  `BuilderNotFoundError` naming the available types.
- **Breaking:** `artifex.benchmarks` and `artifex.benchmarks.registry` no longer re-export
  calibrax's `BenchmarkRegistry`, `get_benchmark` or `list_benchmarks`; import them from
  `calibrax.core`. `register_benchmark` stays, since it also builds a benchmark from a decorated
  `Benchmark` class, and registers into that singleton, which from calibrax 0.1.21 refuses a name
  it already holds.
- Requires `flax>=0.12.11`; the lock moves flax from 0.12.9 to 0.12.12. Before 0.12.11,
  `nnx.MultiHeadAttention` forwarded `is_causal` during decode, so each causal decode step after
  the first attended to cached position 0 alone (flax c3721a25). `FlashMultiHeadAttention`
  already resolved causality for decode itself; any causal decoder on plain
  `nnx.MultiHeadAttention` now decodes from the whole cache.
- The test extra requires `substrax[testing]>=0.1.31`: 0.1.29 added the NNX conformance checks;
  0.1.30 fails a check with `ConformanceError` when a transform refuses the module, where 0.1.29
  let flax's and JAX's own errors through; and 0.1.31 takes the float64 gradient along a unit
  direction, so a module with thousands of parameters is not failed on truncation error, and
  keeps integer inputs (class labels) integer. The lock moves substrax from 0.1.28 to 0.1.31 and
  nothing else; the runtime dependency stays `substrax>=0.1.28`.
- Requires `substrax>=0.1.28`, `calibrax>=0.1.20` and `datarax>=0.1.17`, the releases datarax
  itself now builds against. The relock moves substrax from 0.1.25, calibrax from 0.1.17 and
  datarax from 0.1.16, and nothing else. No name these releases removed or renamed is imported
  here: substrax's `testing.run_example`, `ExampleRun`, `ExampleTimeoutError`,
  `unavailable_reason`, `source_scans.is_main_guard` and `examples.ExamplePathError`, and
  calibrax's `metrics.plugins.scientific`.
- The macOS jobs that pushes to `main` add to CI and the package build run on `macos-15`.
  GitHub retires the `macos-14` image on 2026-11-02 (actions/runner-images#13518), and its
  scheduled brownouts already cancel jobs that ask for it.
- Examples follow substrax's [example guide](https://substrax.readthedocs.io/en/latest/guides/writing-examples/)
  and its `substrax-notebooks` tooling: the script is the one file written by hand, and
  `convert` and `page` write its notebook and its page under `docs/examples/`. The hand-written
  example pages moved to `docs/tutorials/`, since `docs/examples/` holds generated pages only.
  The `example-conformance` hook checks each changed example, CI runs the examples a change
  reaches and every example nightly, and examples pass ruff and pyright with only the guide's four
  exemptions. 25 examples whose features carry defects the NNX audit proved are listed under
  `[tool.substrax.examples] pending`, each with the register rows and fix branch it waits on, and
  are skipped with that reason until rebuilt; `advanced_training_example` is rebuilt, showing
  `create_scheduler` and `create_optimizer` from typed configs, call-time dropout keys and
  evaluation in eval mode. Removed: the seven examples that showed no artifex (`advanced_gan`,
  `protein_diffusion_example`, `protein_diffusion_tech_validation` and the standalone audio,
  diffusion, multimodal and text examples), `protein_model_extension` (its subject joins the
  protein-extensions example when that is rebuilt), the checker scripts `run_all_examples.sh` and
  `verify_examples.py`, `sampling/test_blackjax_integration.py`, `utils/demo_utils.py`, the
  example templates and design guide, and seven empty example packages.
- The `docs` extra drops `mkdocs-ipynb` and `mkdocs-jupyter`, which no plugin in `mkdocs.yml`
  uses: the `ipynb` plugin left the site configuration earlier, and notebooks are excluded from
  the build. The lock removes those two packages and nothing else.

## [0.1.15] - 2026-09-25

### Fixed

- `Trainer.evaluate`, and `Trainer.train` with `val_data`, raised `KeyError('valid_mask')` on a
  fresh install of 0.1.14: its `datarax>=0.1.14` floor resolves datarax 0.1.16, which pads no
  batch and so carries no mask. Evaluation now serves every record once, the last batch holding
  the records left, and weights each batch's metrics by its rows (`datarax.core.spec.batch_length`),
  so the result is still the per-record average.
- `ProteinDataset` implements datarax's `get_records(indices)` in place of `get_batch_at`, which
  datarax 0.1.16 no longer calls; its `supports_indexed_access` override goes, since datarax now
  infers indexed access from `get_records`.
- A training curve recorded with array scalars (a trainer's `jnp.float32` loss) reads back as
  numbers: `TrainingCurvePoint.from_record` reads its values with calibrax's `read_metadata`.
  The plots read the curve through `TrainingCurvePoint` too, so they accept what the benchmark
  wrote and refuse the same malformed records it would.

### Changed

- Requires `datarax>=0.1.16` and `calibrax>=0.1.14`. The relock moves datarax from 0.1.14 and
  calibrax from 0.1.9 (datarax 0.1.16 requires calibrax 0.1.11 or later), and adds lazy-loader;
  every artifex module imports under them.
- A training split smaller than one batch is refused by datarax when the pipeline is built
  (`drop_last needs batch_size <= len(source)`); `Trainer.train`'s own check, which could no
  longer fire, is gone.
- `ProductionOptimizer`, `ProductionPipeline` and `create_production_optimizer` take a calibrax
  `HardwareSpec` (calibrax 0.1.10 made specs records, not dictionaries). Without one, the
  optimizer takes `calibrax.profiling.resolve_hardware_spec(dtype=float32)`: the published spec
  of a chip calibrax lists, else the device's measured ceilings. It used
  `detect_hardware_specs()`, which calibrax 0.1.10 made return `None` for an unlisted device such
  as a CPU, so its roofline analysis was refused there. The spec table's names are calibrax's
  (`a100_sxm4_80gb`, `h100_sxm`, ...); `examples/verify_examples.py` follows.
- `TrainingCurvePoint` is a frozen, keyword-only record that owns its metadata format:
  `to_record()` writes a point into `BenchmarkResult.metadata["training_curve"]` and
  `from_record()` reads one back. `training_curve_from_metadata(metadata)` reads a whole curve.
- `plot_training_curve`, `plot_optimizer_comparison` and `plot_convergence_speed` read their
  metadata through that layer and calibrax's `read_metadata`, and save through the figure they
  drew (`fig.savefig`) rather than matplotlib's current figure. A malformed optimizer result or
  config is refused with its path (`optimizer_configs[1].name`). Saving no longer wraps
  matplotlib's error in an `OSError`, and the `isinstance` checks on the annotated `result`
  argument are gone.
- `adapt_model` returns an `NNXGenerativeModelAdapter`: the registry is calibrax 0.1.14's
  `AdapterRegistry[NNXGenerativeModelAdapter]`, and `register_adapter` takes an adapter class of
  that family (`AdapterClass[TargetT, NNXGenerativeModelAdapter]`). `can_adapt` is a
  `TypeGuard`; `ProteinPointCloudAdapter.can_adapt` returns `TypeGuard[nnx.Module]`.

## [0.1.14] - 2026-09-22

### Added

- `artifex.generative_models.core.sampling.effective_sample_size(samples, *, chain_axis=None,
  sample_axis=0)`: the draws the chains are worth per parameter, from
  `blackjax.diagnostics.effective_sample_size`, with the parameter shape kept where BlackJAX
  squeezes a length-one axis. An antithetic chain reads as worth more than its length, bounded
  by the `draws * log10(draws)` guard on the estimator that Vehtari et al. (2021, Bayesian
  Analysis 16(2), 667, section 3.2) describe. A component whose draws never move reads 0.0 and
  one holding a NaN reads NaN, where BlackJAX 1.6.2 reports the guard value for both: 6602 for
  2000 constant draws. BlackJAX repairs that on main; this answers the two components until it
  is released. Consumers read chain diagnostics here instead of importing BlackJAX.

### Changed

- Requires `blackjax>=1.6.2`; the lock moves it from 1.3 and drops the twelve dependencies
  1.3 pulled in and 1.6.2 does not need (`jaxopt`, `python-fasthtml`, `fastlite`, `apsw` and
  the rest). The sampler wrappers pass unchanged against it.

## [0.1.13] - 2026-09-21

### Changed

- Requires `substrax>=0.1.16`, for what artifex writes rather than what it calls: its checkpoint
  imports are unchanged, but an older substrax stamps a format number the ecosystem no longer
  reads. The lock moves substrax from 0.1.11 and nothing else.

- Requires `datarax>=0.1.14` and `calibrax>=0.1.9`, the latest releases; the lock moves
  datarax from 0.1.13 and calibrax from 0.1.8 and nothing else. Both releases raise their
  substrax floor to 0.1.11, which artifex already requires, and change no API artifex uses.

### Removed

- `TRAINER_FORMAT2`, and reading a checkpoint root written by artifex 0.1.10 or earlier.
  substrax reads one checkpoint format, so the layout that split the older trainer payload into
  items has nothing to describe and `Trainer.load_checkpoint` reads the checkpoint as written.
  With it go the fixture generator, the pinned environment that installed an old substrax to
  write one, the CI step that ran that before three jobs, and the tests and contracts over them.

### Security

- The lock moves anyio from 4.12.1 to 4.14.2 for CVE-2026-63374 and CVE-2026-64847; nothing else moves. 4.14.2 is the first fixed release; 4.15.1 needs typing-extensions 4.16.0, which a single-package upgrade does not allow to move.

## [0.1.12] - 2026-09-18

### Changed

- Requires `substrax>=0.1.11`; the lock moves it from 0.1.10. 0.1.11 caps jax below 0.11.2,
  whose renamed `jax.experimental.hijax.HiPrimitive` flax 0.12.9 imports at module load; a
  resolver given `substrax>=0.1.10` keeps jax 0.11.2 and picks 0.1.10 instead, so a fresh
  install of artifex resolved the failing pair until the floor moved.
- `Trainer.checkpoint_state` returns substrax's format-3 items `model`, `optimizer`, `rng`
  and `extensions` (the optimizer state was under `opt_state`); `save_checkpoint` writes them
  through the store with artifex as the record's producer and returns the checkpoint's
  directory as a `Path`; `load_checkpoint` restores onto the items as templates, reads a root
  written by artifex 0.1.10 or earlier through `TRAINER_FORMAT2` (which
  `substrax.checkpoint.upgrade_checkpoints` also takes to rewrite such a root), and raises
  `substrax.checkpoint.CheckpointNotFoundError`, a `FileNotFoundError`, for a step the
  directory does not hold. A checkpoint written before 0.1.9 restores into no current
  trainer: 0.1.9 moved the optimizer onto substrax's transformation and the optimizer state
  tree changed with it, which that release did not state.
- The configuration owns checkpointing. `TrainingConfig.checkpoint_dir` is `Path | None`:
  `None` puts the checkpoints under `workdir/checkpoints` when the trainer has a workdir,
  through `substrax.checkpoint.resolve_checkpoint_dir`, and nothing creates the directory
  before the first save; a trainer with neither checkpoints nowhere (`train` saves nothing;
  `save_checkpoint` and `load_checkpoint` raise `ValueError`), so it never writes into the
  working directory on its own, where a second run of the same script used to collide with
  the first one's steps. `save_frequency` is the cadence of both `train` and `train_epoch`;
  `max_checkpoints` is how many steps the store keeps. The trainer used to ignore
  `checkpoint_dir` and `max_checkpoints`, keep every checkpoint, and save on a
  `save_interval` of its own in `train`.
- `ModelCheckpoint` saves the model as the `model` item at the trainer's global step, with
  the monitored metric in the record's `metrics` and the epoch in its `epoch`, and picks
  `best_step(monitor, mode=...)`; the trainer it drives exposes `step`
  (`CheckpointingTrainer`), the callback creates no directory before its first save, and
  `CheckpointConfig.dirpath` is required (it defaulted to `checkpoints` under the working
  directory).
- Requires `substrax>=0.1.10` and `datarax>=0.1.13`; the lock moves substrax from 0.1.9 and
  datarax from 0.1.12.

### Removed

- `Trainer(checkpoint_dir=..., save_interval=...)`; `TrainingConfig.checkpoint_dir` and
  `save_frequency` are the one owner of both.

### Security

- The lock moves cryptography from 49.0.0 to 50.0.1 for GHSA-g6cj-pr64-35w5 and PYSEC-2026-3552.
  mlflow 3.15.2 required cryptography below 50, so mlflow (the `logging` extra, with its skinny
  and tracing wheels) moves to 3.16.1, which also leaves the affected range of PYSEC-2026-3865
  (affected through 3.15.2). Both reviewed ignores come out of the security policy; nothing
  under `src/` imports either package.
- The lock moves jupyter-server (the `dev` extra's `jupyter`) from 2.20.0 to 2.21.1 for
  CVE-2026-86049. mlflow 3.15.2's PYSEC-2026-3865, a flaw in the tracking server's gateway
  handler that has no fixed release, is a reviewed ignore in the security policy: nothing
  under `src/` imports mlflow, which the `logging` extra carries for a tracking client.

## [0.1.11] - 2026-09-17

### Changed

- `Trainer.train` drops the epoch's ragged final batch (`drop_last=True`, PyTorch's rule),
  so no padded row reaches a gradient step; `trainer.steps_per_epoch` is the batches the
  data holds (`None` before training) rather than a guessed 100, and a schedule whose
  horizon is not configured (`total_steps` for linear, polynomial and one-cycle schedules,
  `cycle_length` for cosine) spans the run, `num_epochs` times that count; such a trainer
  builds its optimizer when `train` runs, and a `train_step` or `checkpoint_state` before
  that raises naming the missing field. `trainer.schedule` and `trainer.schedule_horizon`
  expose the schedule in use. Training data with fewer records than one batch is refused.
- `Trainer.evaluate` cuts the padded rows of the last batch before the objective sees it
  and weighs each batch's metrics by its records, so the result is the average over the
  data alone.
- `Trainer.train_epoch(steps=None)` runs until `train_data_loader`'s iterator is exhausted,
  or for `steps` batches; it used to take a fixed 100 batches.
- `create_data_pipeline(..., drop_last=False)` exposes datarax's final-batch policy; every
  batch a pipeline serves carries a `valid_mask` leaf.
- Requires `datarax>=0.1.12`; the lock moves it from 0.1.11.

### Removed

- `DataConfig.drop_remainder`, which nothing read; the final-batch policy is the
  pipeline's `drop_last`.

## [0.1.10] - 2026-09-17

### Changed

- Every loss reduces through calibrax's `calibrax.metrics.reduce_values`, so `weights`,
  `reduction` and `axis` mean the same thing in every artifex and calibrax loss. A weighted
  mean is now the weighted mean `sum(w * x) / sum(w)`; it used to be `mean(w * x)`, so a
  weighted loss whose weights do not average to one changes value by that factor.
- `mse_loss`, `mae_loss` and `huber_loss` are calibrax's `mse`, `mae` and `huber_loss` with
  artifex's positional `reduction`, on every path rather than only the default one, and
  `psnr_loss` takes its per-axis MSE from calibrax.
- `measure_inference_latency` times its runs through `calibrax.profiling.time_calls`, so each
  timed call waits for its result and the latency is the compute rather than the dispatch.
- Requires `calibrax>=0.1.8` and `substrax>=0.1.9`; the lock moves both.

### Removed

- `artifex.generative_models.core.losses.base` and its `reduce_loss`; reduce a loss of your
  own with `calibrax.metrics.reduce_values`.
- `charbonnier_loss`; it is `calibrax.metrics.functional.charbonnier_loss`, with the same
  `epsilon` and `alpha` and the shared `mask`, `weights`, `reduction` and `axis` keywords.

## [0.1.9] - 2026-09-17

### Changed

- The optimizer factory builds through `substrax.optim`: `create_optimizer(model, config,
  schedule=None)` maps `OptimizerConfig` onto substrax's specification and returns the
  transformation `substrax.optim.create_transformation` builds for the model, with the
  schedule as the optimizer's learning rate. The model is a new first argument. `nadam` is
  optax's Adam with Nesterov momentum (the previous chain applied plain Adam); `rmsprop` uses
  optax's decay and initial scale (the previous factory passed `beta2` as the decay); a
  `weight_decay` on an optimizer without decoupled decay (`adam`, `sgd`, ...) is refused where
  it was silently ignored; `momentum` reaches `sgd` and `rmsprop` only, and zero means none.
- Every key drawn at a sampling entry point comes through `substrax.rng.key_from`. The
  autoregressive models' `_get_rng_key` takes no default seed: without an owner it raises,
  and a stream the `nnx.Rngs` lacks falls through to its `sample` and `params` streams.
- Requires `substrax>=0.1.8`, the release that carries `substrax.rng` and `substrax.optim`,
  and `datarax>=0.1.11`, the release that takes its own streams through `substrax.rng`; the
  lock moves both.

### Removed

- `artifex.generative_models.core.rng` and `extract_rng_key`; use `substrax.rng.key_from`,
  which takes the same streams and context and raises `MissingRngStreamError`.
- `OptimizerConfig.nesterov` and `OptimizerConfig.initial_accumulator_value`, which substrax's
  specification does not carry; Nesterov momentum is the `nadam` optimizer.

## [0.1.8] - 2026-09-16

### Changed

- Requires `datarax>=0.1.10`; the lock moves datarax from 0.1.8 to 0.1.10 and, through it,
  substrax from 0.1.6 to 0.1.7. artifex reads datarax's sources, pipeline and data-source
  contract, none of which the release changes; its operator contract (the record's key in
  `apply`) reaches no artifex code.
- numpy 2.5 is admitted: the ceiling moves from 2.4 to 2.6, the bound substrax 0.1.7 declares,
  and the lock moves numpy from 2.3.5 to 2.5.3.
- The test suite chooses its JAX backend itself, before JAX is imported: tests run on the CPU
  with eight emulated devices unless `ARTIFEX_TEST_JAX_PLATFORMS` names an accelerator, and
  `ARTIFEX_TEST_DEVICE_COUNT` sets the device count (`0` turns emulation off). An exported
  `JAX_PLATFORMS` no longer moves tests onto a GPU; run
  `ARTIFEX_TEST_JAX_PLATFORMS=cuda uv run pytest` to test on one. See `TESTING.md`.
- GPU-only tests use the substrax pytest plugin's markers:
  `@pytest.mark.accelerator(kind="gpu")` skips unless the run uses a GPU backend, and
  `@pytest.mark.devices(count)` skips below `count` visible devices. The `gpu`, `requires_gpu`,
  `cuda` and `cpu` markers, the `gpu_test_fixture` fixture and `tests/utils/gpu_test_utils.py`
  are removed. Run the GPU tests with `ARTIFEX_TEST_JAX_PLATFORMS=cuda uv run pytest -m accelerator`.
- `ProteinVisualizer.export_to_pdb`, `plot_ramachandran` and `visualize_protein_structure`,
  `plot_optimizer_comparison`, `plot_convergence_speed` and
  `ProteinBenchmarkSuite.visualize_results` write to the path they are given. A relative path is
  no longer moved under `benchmark_results/` or `test_results/`.
- Examples write their figures and files under `$AVITAI_OUTPUT_DIR/<example name>`, or in a
  fresh temporary directory whose path they log, instead of `examples_output/` in the working
  directory. They configure logging only when run as a script or notebook, so importing an
  example leaves logging alone.
- Requires `substrax>=0.1.6`, and the `test` extra installs `substrax[testing]`.
- The generated `.artifex.env`, the pytest environment and the Modal runner set
  `XLA_CLIENT_MEM_FRACTION`, the name jaxlib reads, instead of the deprecated
  `XLA_PYTHON_CLIENT_MEM_FRACTION`. jax refuses a process that sets both; re-running
  `source ./activate.sh` drops the old name from a shell activated before. The pytest
  environment now leaves an exported `XLA_PYTHON_CLIENT_PREALLOCATE` as it is.

### Removed

- `artifex.generative_models.core.jax_config` (`configure_jax`, `auto_configure` and
  `MatmulPrecision`), which was also exported as `artifex.generative_models.jax_config`. Configure
  a JAX process with `substrax.runtime`: build a `JaxRuntime` and pass it to `apply_runtime`, or
  give a process `runtime_environment(...)` before it imports JAX.
- The `ARTIFEX_AUTO_CONFIGURE`, `ARTIFEX_MATMUL_PRECISION` and `ARTIFEX_DETERMINISTIC` environment
  variables. For deterministic GPU runs, set `XLA_FLAGS=--xla_gpu_deterministic_ops=true`; the
  `TF_CUDNN_DETERMINISTIC` and `TF_DETERMINISTIC_OPS` variables the test configuration also set
  are not read by JAX.
- `artifex.utils.file_utils` (`ensure_valid_output_path` and `get_valid_output_dir`), which chose
  an output directory by inspecting the calling function's name. Use
  `substrax.artifacts.resolve_output_dir(name)`, which returns an explicit path,
  `$AVITAI_OUTPUT_DIR/<name>`, or a fresh temporary directory.

### Fixed

- The parallelism guide entered its device meshes with `with mesh:`, which jax deprecates; its
  examples now use `with jax.set_mesh(mesh):`.

## [0.1.7] - 2026-09-11

### Added

- `Trainer.checkpoint_state()` returns the checkpoint pytree (model, optimizer, RNG and
  extension state) that `save_checkpoint` writes, and
  `Trainer.apply_checkpoint_state(payload, step=...)` applies a restored one, so an
  application can store trainer state nested beside its own state in one
  `OrbaxCheckpointStore` checkpoint and validate that checkpoint's metadata before the live
  trainer changes. `load_checkpoint` is now built from the two; the on-disk layout is the
  same. The model and extension entries are live `nnx.State` views, not copies.

### Fixed

- The Trainer API reference documented a pickle checkpoint taking a `path`; it now describes
  the Orbax store keyed by `step` that `save_checkpoint` and `load_checkpoint` use.

## [0.1.6] - 2026-09-09

### Fixed

- `Trainer.train` builds one datarax pipeline per call and starts every later epoch
  with `Pipeline.reset()` (datarax 0.1.8), so each epoch is a permutation of the data in
  a fresh order. It used to build a new `MemorySource` and pipeline every epoch, which
  retraced the pipeline's compiled session each time (about 55 ms per batch on a small
  dataset) and, through the datarax defect fixed in 0.1.8, served overlapping batches.
- `Trainer.train_step` runs its gradient step (base loss, enabled extension losses,
  `nnx.value_and_grad`, the optax update) through one `nnx.jit`-compiled function, traced
  once per batch shape; callbacks, logging and the metric history stay in Python. The
  eager step cost 27 ms for a 2x32x32x1 MLP on CPU against 0.7 ms compiled. For objective
  authors: `loss_fn(model, batch, rng, step)` now runs under `nnx.jit`, so `step` is a
  traced int32 scalar (`jnp` arithmetic, not `int()`), and Python side effects inside the
  objective run at trace time only. `AutoregressiveTrainer.get_teacher_forcing_prob` is
  traceable in `step` and returns a float32 scalar.

## [0.1.5] - 2026-09-09

### Added

- Documentation pages for the two backbone families no artifex model uses yet, the
  Kolmogorov-Arnold Network layers and the Clifford-algebra layers, listing every export
  with its input layout; the layers package docstring states the backbone rule that keeps
  them here.
- `scripts/derive_status.py` measures the model-family surface (each family package, its
  documented exports, and whether it ships a trainer, default configs, tests and examples)
  and fails the quality gate when `docs/models/index.md` names a package or export the
  tree does not have, or omits a family package. Its first run found the audio family
  missing from the table.
- A weekly `upstream-compat.yml` workflow runs the unit test subset against the newest
  jax, flax, optax and orbax-checkpoint releases ahead of the lock. It gates nothing; it
  is where a change like flax 0.12.9 forwarding `is_causal` surfaces first.

### Fixed

- Every value is defined on every path in the source tree: the spectral-norm power
  iteration requires at least one round and says so (`ValueError`) instead of failing on
  an unbound name, an unknown timeseries aggregation or decomposition method raises
  `ValueError` instead of leaving a component undefined, and the ODE and SDE samplers,
  the DiT sampler, the neural spline flow, the graph model, the EGNN layer, the KAN
  initialiser, the benchmark trainer and the file logger no longer read names that
  exist on only one branch.

### Changed

- artifex depends on `substrax` (device identity, meshes, SPMD helpers, the checkpoint
  store, callbacks and trackers shared across the Avitai libraries) and raises its floors
  to `calibrax>=0.1.3`, `jax>=0.11.1` and `orbax-checkpoint>=0.11.33`, the versions every
  sibling tests and the lock already resolved; the substrax floor is 0.1.4, the release whose
  W&B logger forwards init options, whose store keeps every checkpoint on request, and whose
  device meshes default to `Auto` axis types (jax 0.11 made `jax.make_mesh` explicit, which
  broke the backward pass of any data-parallel step).
- The datarax floor is 0.1.6, the release whose distributed and checkpoint code is substrax's.
- The calibrax floor is 0.1.5, the release carrying the Fréchet, inception-score, correlation,
  autocorrelation, skewness, RMSD and masked-perplexity functions the evaluations now call.
- `typer`, `trimesh` and `graphviz` leave the runtime dependencies for the `cli`,
  `geometric` and `analysis` extras (`benchmarks` includes the first two, `dev` the
  last, and `test` all three). Importing `artifex.cli`, `artifex.benchmarks` or
  `artifex.generative_models.utils.code_analysis` without the package raises an
  `ImportError` that names the extra; `artifex` and `artifex.generative_models` never
  needed them.
- Pyright runs in `standard` mode and blocks through the pre-commit hook CI runs;
  the policy table, the contracts and the README say so. The hook set gains
  import-linter (a second contract: `core.layers` never imports `models`), pydoclint
  against a checked-in baseline that can only shrink, and validate-pyproject; the
  ruff hook runs the locked ruff. `hypothesis` joins the test extra.
- Ruff selects the rule set shared with datarax (`ANN`, `ARG`, `B`, `C90`, `PLR`, `PTH`,
  `RET`, `TRY`, with the same five documented exemptions and mccabe at 10). The 850
  file-rule pairs `src/` carried at adoption are recorded in `quality/ruff_baseline.json`
  and rendered into the per-file-ignores table; `scripts/check_ruff_baseline.py` fails when
  a pair grows, when a cleared pair is still listed, or when the table drifts from the
  baseline. Tests, examples, scripts, docs, deployment probes and notebooks keep the
  correctness rules only.
- CI runs every pre-commit hook and checks that `uv.lock` is current in the quality
  gate, runs the unit tests and the package build on Python 3.13 as well as 3.12, and
  checks distributions with `twine check --strict`.
- Publishing uses PyPI trusted publishing (OIDC) instead of an API token, with a
  `github-release` dispatch target that creates the GitHub Release for an existing
  tag and then uploads; `RELEASING.md` records the checklist.

### Removed

- artifex's own `BenchmarkResult` and the bridge module `benchmarks.core.result_model`
  (`to_calibrax_result`, `from_calibrax_result`, `sanitize_jax_value`, `config_to_dict`).
  `artifex.benchmarks.core.BenchmarkResult` is `calibrax.core.BenchmarkResult`: the
  benchmark name is `name`, the model name is `tags["model_name"]`, `metrics` maps to
  calibrax `Metric` objects, and `save`/`load` use calibrax's JSON layout. Benchmarks build
  results with `Benchmark.result(model_name, metrics, metadata=...)`, which names the result
  after the config and records the config on it, or `benchmark_result(name, model_name,
  metrics, ...)`; `metric_values(result)` reads the `name -> float` view. `timed_run`
  returns a new result carrying `runtime` (results are frozen).
- `artifex.generative_models.core.evaluation` (`FrechetInceptionDistance`, `InceptionScore`,
  `PrecisionRecall`, `DensityPrecisionRecall`, `Perplexity`, `EvaluationPipeline`, the
  `FeatureBasedMetric`/`DistributionMetric`/`SequenceMetric` helpers) with its five docs
  pages and the `core` lazy export. `artifex.benchmarks.metrics` is the one metric class
  layer: `FIDMetric`, `ISMetric`, `PrecisionRecallMetric` (new, with `density_weighted`)
  and `PerplexityMetric` compute through calibrax and register `fid_from_backbone`,
  `inception_score_from_backbone`, `precision_from_backbone`, `recall_from_backbone` and
  `perplexity_from_model` as `frozen_backbone` entries of `calibrax.metrics.MetricRegistry`.
  `ISMetric` reports `inception_score_std` and raises when `splits` exceeds the sample
  count instead of shrinking it; `PerplexityMetric` takes a caller-supplied `model` returning
  token log-probabilities (and a `mask`) in supported mode, and its idle `model_name` is
  gone. The k-means precision-recall heuristic (`KMeansModule`, `compute_precision_recall`,
  the cluster-separation and distance-based scorers) is replaced by the k-NN manifold
  estimator of Kynkäänniemi et al. through calibrax; `PrecisionRecallBenchmark` takes `k`
  instead of `num_clusters`, raises on empty or too-small sample sets, and no longer
  returns fixed scores for a model named `mock_model`. `FIDMetric.compute_statistics`,
  `compute_fid` and the unused `_resize_images` are gone (`compute` is the API); the demo
  Inception mock draws one key so the same images map to the same features. Requires
  calibrax 0.1.5 (masked perplexity).
- The evaluation helper modules `core.evaluation.metrics.{metric_ops,statistical,distance,
  quality,information}` with their pages. Their computations are calibrax's:
  `kolmogorov_smirnov_distance`, `correlation_preservation`, `distance_to_closest_record`,
  `memorization_rate`, `autocorrelation`, `skewness`, `frechet_distance`,
  `frechet_feature_distance`, `pairwise_rmsd`; the tabular, timeseries, image, text and
  molecular evaluations call them directly (the tabular chi-square statistic stays with the
  tabular suite, and the edge-weighted MSE that stood in for LPIPS is now the demo-mode
  stand-in inside `benchmarks.metrics.image`, named as such). The tabular guards changed:
  correlation preservation is 1.0 below two shared numerical features (was a constant
  0.85 with none), and the memorization rate is 0.0 with no discrete feature (was 1.0,
  every record matching vacuously). Requires calibrax 0.1.4.
- `core.checkpointing` (`setup_checkpoint_manager`, `save_checkpoint`, `load_checkpoint`,
  `save_checkpoint_with_optimizer`, `load_checkpoint_with_optimizer`, `validate_checkpoint`,
  `recover_from_corruption`) with its tests, its page and the `core` lazy exports.
  Checkpoints go through substrax's `OrbaxCheckpointStore`: `ModelCheckpoint` saves into a
  store whose newest `save_top_k` checkpoints are the best because it saves only on
  improvement, and `Trainer.save_checkpoint(step=None)` / `load_checkpoint(step=None)`
  persist the model, optimizer, RNG and extension state as one step-addressed Orbax
  payload instead of a pickle file (`load_checkpoint` raises `FileNotFoundError` when the
  step is absent). The guides teach the store; validation is a restore-and-compare, and
  recovery a loop from the newest readable step.
- `core.performance` (`HardwareSpecs`, `RooflineMetrics`, `HardwareDetector`,
  `PerformanceEstimator`) with its tests and page. Hardware specs, FLOP counting and
  roofline analysis are calibrax's `calibrax.profiling`; `ProductionOptimizer`,
  `ProductionPipeline` and `create_production_optimizer` take a calibrax specification
  dict (`peak_flops`, `memory_bandwidth`, `critical_intensity`) and detect one through
  `detect_hardware_specs()` by default. `PerformanceEstimator` had no consumer.
- `core.device_manager` and `core.device_testing` (`DeviceManager`, `DeviceCapabilities`,
  `DeviceType`, `get_device_manager`, `get_default_device`, `has_gpu`, `print_device_info`,
  `run_device_tests`, `print_test_results`, `TestSuite`, `TestResult`, `TestSeverity`), with
  their three docs pages and the `core` lazy exports. Device identity and placement are
  substrax's `substrax.devices`; `utils.jax.device` keeps one helper,
  `get_recommended_batch_size(model_params, base_batch_size=None)`, which scales substrax's
  hardware batch size by model size (`verify_device_setup` is gone). The runtime diagnostics
  are developer tooling: `scripts/gpu_utils.py --test` and `--test-critical`.
- `utils.logging.logger`, `utils.logging.wandb`, `utils.logging.mlflow` and `core.logging`,
  with their four docs pages. `Logger`, `ConsoleLogger`, `FileLogger`, `WandbLogger`,
  `MLFlowLogger` and `create_logger` are substrax's `substrax.tracking`, re-exported by
  `artifex.generative_models.utils.logging`; `MetricsLogger` stays and takes one of them.
  The substrax loggers take no `**kwargs`, `create_logger` has no `log_to_console`,
  `WandbLogger` has no `anonymous` or `console_log`, `MLFlowLogger` has no `console_log` or
  `log_model`, and `log_dir` attributes are `Path`s. `WandbLoggerCallback` is a
  `LoggerCallback` over `WandbLogger` (its config extends `LoggerCallbackConfig`, so it
  gains `prefix`; the run name defaults to the project name).
- `training.callbacks.base` and `training.callbacks.early_stopping`, with their two docs
  pages. `BaseCallback`, `CallbackList`, `TrainerLike`, `TrainingCallback`,
  `EarlyStoppingConfig` and the early-stopping callback are substrax's and are re-exported
  by `artifex.generative_models.training.callbacks`; the callback is now named
  `EarlyStoppingCallback` (substrax's `EarlyStopping` is the best-metric tracker it is
  built on).
- `artifex.generative_models.scaling` (`mesh_utils`, `sharding`: `ShardingConfig`,
  `ParallelismConfig`, `ShardingStrategy`, `DataParallelStrategy`, `FSDPStrategy`,
  `TensorParallelStrategy`, `PipelineParallelStrategy`, `MultiDimensionalStrategy`) and
  `artifex.generative_models.training.distributed` (`DeviceMeshManager`, `DataParallel`,
  `DevicePlacement`, `HardwareType`, `BatchSizeRecommendation`, `place_on_device`,
  `distribute_batch`, `get_batch_size_recommendation`, `DistributedMetrics`), with their
  tests and nine docs pages. The same code, moved with its tests, is `substrax.mesh`,
  `substrax.spmd` and `substrax.devices`; `ProductionOptimizer` reads `ParallelismConfig`
  from `substrax.mesh`, and the distributed training guide teaches the substrax surface.
- `GradientAccumulator`, `GradientAccumulatorConfig`, `DynamicLossScaler` and
  `DynamicLossScalerConfig`, with the `training.gradient_accumulation` module and its
  two docs pages. Both duplicated upstream-owned tools: wrap the optimizer in
  `optax.MultiSteps(tx, every_k_schedule=k)` for accumulation and differentiate through
  `flax.training.dynamic_scale.DynamicScale` for loss scaling. The Advanced Features
  guide shows both, and tests pin that `k` microbatches through `MultiSteps` equal one
  step on the mean gradient and that `DynamicScale` returns unscaled gradients.

## [0.1.4] - 2026-08-29

Releases up to 0.1.4 predate this file; their notes are the
[GitHub Releases](https://github.com/avitai/artifex/releases).
