//! Fail-loud [`Engine`] construction (`L164.D.2`).
//!
//! The execution policy, the streaming options it implies, the prefill chunk size and the
//! generation config are each derived exactly once, and every derivation failure is returned to
//! the caller. Nothing here substitutes a hardcoded `AllResident` policy, a default
//! [`StreamOptions`], a default [`PrefillChunkSize`] or a default [`GenerationConfig`] for a
//! value that failed to derive or parse.

use std::{path::Path, sync::Arc};

use flm_common::{GenerationConfig, Result};
use flm_tokenizer::Tokenizer;

use crate::{
    ComputeDevice, Engine, Model, ModelConfig, PrefillChunkSize, ResidencyManager, StreamOptions,
    load_memory_config_from_dir, memory_pressure, prefill, stream_init,
};

/// Generation defaults file shipped next to a checkpoint's `config.json`.
const FILE_GENERATION_CONFIG_JSON: &str = "generation_config.json";

/// The single authoritative memory plan an [`Engine`] is built from.
struct EnginePlan {
    /// Execution policy derived from the model, device profile and `[memory]` configuration.
    policy: flm_common::policy::ExecutionPolicy,
}

impl EnginePlan {
    /// Derive the plan under normal memory pressure for `memory_config`.
    ///
    /// # Errors
    /// Returns [`flm_common::Error::ConfigError`] if the `[memory]` configuration cannot be planned
    /// on this device (e.g. a configured limit exceeds the measured capacity).
    fn derive(model: &Model, memory_config: &flm_common::policy::MemoryConfig) -> Result<Self> {
        let policy = stream_init::derive_policy_for_model(
            model,
            flm_common::policy::MemoryPressure::Normal,
            memory_config,
        )?;
        Ok(Self { policy })
    }

    /// Derive the plan from the `[memory]` configuration found in the model's directory, if any.
    ///
    /// A model without a directory (built in memory) has no configuration file to read, so the
    /// planner runs on [`flm_common::policy::MemoryConfig::default`], which leaves every limit to
    /// the measured device profile.
    ///
    /// # Errors
    /// See [`Self::derive`].
    fn for_model(model: &Model) -> Result<Self> {
        let memory_config = model.model_dir().map_or_else(
            flm_common::policy::MemoryConfig::default,
            load_memory_config_from_dir,
        );
        Self::derive(model, &memory_config)
    }
}

impl Engine {
    /// Create an engine whose streaming options are derived from the model's execution policy
    /// ([`flm_common::policy::plan_with_config`]).
    ///
    /// # Errors
    /// Returns [`flm_common::Error::ConfigError`] if the execution policy cannot be derived, or
    /// [`flm_common::Error::Config`] if the derived memory budget yields no valid prefill chunk.
    pub fn new(
        model: Arc<Model>,
        tokenizer: Arc<dyn Tokenizer>,
        default_gen_config: GenerationConfig,
    ) -> Result<Self> {
        let plan = EnginePlan::for_model(&model)?;
        let stream_options = stream_init::stream_options_from_policy(&model, &plan.policy);
        Self::from_plan(model, tokenizer, default_gen_config, stream_options, plan)
    }

    /// Construct an engine with caller-provided streaming options.
    ///
    /// # Errors
    /// Same as [`Engine::new`].
    pub fn with_stream_options(
        model: Arc<Model>,
        tokenizer: Arc<dyn Tokenizer>,
        default_gen_config: GenerationConfig,
        stream_options: StreamOptions,
    ) -> Result<Self> {
        let plan = EnginePlan::for_model(&model)?;
        Self::from_plan(model, tokenizer, default_gen_config, stream_options, plan)
    }

    fn from_plan(
        mut model: Arc<Model>,
        tokenizer: Arc<dyn Tokenizer>,
        default_gen_config: GenerationConfig,
        stream_options: StreamOptions,
        plan: EnginePlan,
    ) -> Result<Self> {
        const BYTES_PER_MIB: usize = 1_048_576;
        let EnginePlan { mut policy } = plan;
        let prefill_chunk_size = PrefillChunkSize::from_budget(&policy.memory_budget)?;
        let init = stream_init::init_streaming_resources(&model, stream_options, &policy);
        if !prefill::guards::is_cpu_device(&model)
            && let Some(model_mut) = Arc::get_mut(&mut model)
        {
            let freed_bytes = model_mut.trim_gpu_uploaded_repacked_host_copies();
            if freed_bytes > 0 {
                tracing::info!(
                    freed_mb = freed_bytes.div_euclid(BYTES_PER_MIB),
                    "Reclaimed duplicate host RepackedTiles copies after GPU GraphWeights upload"
                );
            }
        }
        if let Some(ref slot_pool) = init.slot_pool {
            crate::state::seed_cached_model_streaming_resources(
                &model,
                crate::state::CachedModelStreamingResources {
                    slot_pool: Arc::clone(slot_pool),
                    residency_template: init.residency_template.clone(),
                    io_pool: init.io_pool.clone(),
                },
            );
        }
        let total_routed_experts = model.spec().total_routed_experts();
        if let Some(ref pool) = init.slot_pool
            && total_routed_experts > 0
            && (pool.num_slots() < total_routed_experts || !init.is_fully_resident)
        {
            let realized_slots = pool.num_slots();
            let active_depth = init
                .stream_options
                .prefetch_depth
                .max(flm_common::policy::MIN_ACTIVE_PREFETCH_DEPTH);
            policy.slots = flm_common::policy::SlotCapacity::Auto(realized_slots);
            match policy.residency {
                flm_common::ResidencyPolicy::StreamedExperts(ref mut core_opts) => {
                    core_opts.slots = realized_slots;
                    core_opts.prefetch_depth = active_depth;
                }
                flm_common::ResidencyPolicy::Resident => {
                    let mut core_opts = flm_common::StreamOptions::with_slots(realized_slots);
                    core_opts.io_threads = init.stream_options.io_threads;
                    core_opts.prefetch_depth = active_depth;
                    core_opts.prefill_whole_layer = init.stream_options.prefill_whole_layer;
                    core_opts.prefill_layers = init.stream_options.prefill_layers;
                    core_opts.warm_on_start = init.stream_options.warm_on_start;
                    core_opts.pin_predicted = init.stream_options.pin_predicted;
                    core_opts.history_slots = init.stream_options.history_slots;
                    policy.residency = flm_common::ResidencyPolicy::StreamedExperts(core_opts);
                }
            }
        }
        let mut base_res = init.residency_template.clone().or_else(|| {
            init.slot_pool.as_ref().map(|p| {
                ResidencyManager::new_with_topology(
                    p.num_slots(),
                    &stream_init::model_layer_expert_counts(&model),
                )
            })
        });
        if let Some(ref mut res) = base_res {
            res.sync_pread_cache_stats(init.io_pool.as_deref());
        }
        let shared_residency = base_res.clone().map(std::sync::RwLock::new).map(Arc::new);
        let live_residency = std::sync::Mutex::new(base_res);
        let oracle =
            if init.is_fully_resident && init.slot_pool.is_none() && model.expert_store.is_some() {
                None
            } else {
                stream_init::build_default_oracle_for_model(&model)
            };
        let force_cpu = prefill::guards::is_cpu_device(&model);
        let initial_prefill_mode = prefill::StreamedPrefillMode::from_ondemand_flag(
            !init.stream_options.prefill_whole_layer,
        );
        prefill::ondemand::register_engine_streamed_prefill_mode(
            &model,
            init.slot_pool.as_ref(),
            initial_prefill_mode,
        );
        Ok(Self {
            model,
            tokenizer,
            default_gen_config,
            stream_options: init.stream_options,
            slot_pool: init.slot_pool,
            io_pool: init.io_pool,
            residency_template: init.residency_template,
            shared_residency,
            live_residency,
            is_fully_resident: init.is_fully_resident,
            oracle,
            force_cpu,
            prefill_chunk_size,
            memory_controller: std::sync::Mutex::new(
                memory_pressure::EngineMemoryPressureController::new(),
            ),
            policy,
        })
    }

    /// Load the model, tokenizer and generation config of a checkpoint directory.
    ///
    /// A missing `generation_config.json` means the checkpoint ships no generation defaults, so
    /// [`GenerationConfig::default`] applies; a present but unreadable or malformed one is an
    /// error.
    fn load_parts_with_mask(
        context: Arc<dyn ComputeDevice>,
        dir: &Path,
        arch: Option<&str>,
        layer_mask: flm_model::loader::ActiveLayerMask,
    ) -> Result<(Arc<Model>, Arc<dyn Tokenizer>, GenerationConfig)> {
        flm_tokenizer::preload_template_sources_at_mount(dir);
        let gen_config = if dir.is_dir() {
            let gen_config_path = dir.join(FILE_GENERATION_CONFIG_JSON);
            if gen_config_path.try_exists()? {
                GenerationConfig::from_file(&gen_config_path)?
            } else {
                GenerationConfig::default()
            }
        } else {
            GenerationConfig::default()
        };
        let tokenizer: Arc<dyn Tokenizer> = flm_tokenizer::load_tokenizer_from_dir(dir)?;
        let model = Arc::new(
            flm_model::loader::load_model_from_dir_with_arch_and_layer_mask(
                context, dir, arch, layer_mask,
            )?,
        );
        Ok((model, tokenizer, gen_config))
    }

    fn load_parts(
        context: Arc<dyn ComputeDevice>,
        dir: &Path,
        arch: Option<&str>,
    ) -> Result<(Arc<Model>, Arc<dyn Tokenizer>, GenerationConfig)> {
        Self::load_parts_with_mask(context, dir, arch, flm_model::loader::ActiveLayerMask::All)
    }

    /// Load an engine mounting only the layers/stages enabled by `layer_mask` (enabling mobile
    /// and desktop worker nodes to mount a partial-disk layer shard without loading the full model).
    ///
    /// # Errors
    /// Returns an error if model, tokenizer, generation config, or execution policy loading fails.
    pub fn load_with_layer_mask(
        context: Arc<dyn ComputeDevice>,
        dir: impl AsRef<Path>,
        layer_mask: flm_model::loader::ActiveLayerMask,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let _bulk_load = flm_safetensors::BulkLoadPageCacheBypass::begin();
        let (model, tokenizer, gen_config) =
            Self::load_parts_with_mask(context, dir, None, layer_mask)?;
        let plan = EnginePlan::derive(&model, &load_memory_config_from_dir(dir))?;
        let stream_options = stream_init::stream_options_from_policy(&model, &plan.policy);
        Self::from_plan(model, tokenizer, gen_config, stream_options, plan)
    }

    /// Load an engine from a model directory containing `config.json`, weights, and `tokenizer.json`.
    ///
    /// # Errors
    /// Returns an error if model, tokenizer, generation config, or execution policy loading fails.
    pub fn load_with_arch(
        context: Arc<dyn ComputeDevice>,
        dir: impl AsRef<Path>,
        arch: Option<&str>,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        // Weight loading and the expert slot preload copy bytes into process-owned memory once;
        // keep those copies out of the OS page cache (no-op off Apple `F_NOCACHE` targets).
        let _bulk_load = flm_safetensors::BulkLoadPageCacheBypass::begin();
        let (model, tokenizer, gen_config) = Self::load_parts(context, dir, arch)?;
        let plan = EnginePlan::derive(&model, &load_memory_config_from_dir(dir))?;
        let stream_options = stream_init::stream_options_from_policy(&model, &plan.policy);
        Self::from_plan(model, tokenizer, gen_config, stream_options, plan)
    }

    /// Load an engine from a model directory with explicit architecture and custom streaming options.
    ///
    /// # Errors
    /// Returns an error if model, tokenizer, generation config, or execution policy loading fails.
    pub fn load_with_arch_and_options(
        context: Arc<dyn ComputeDevice>,
        dir: impl AsRef<Path>,
        arch: Option<&str>,
        stream_options: StreamOptions,
    ) -> Result<Self> {
        let _bulk_load = flm_safetensors::BulkLoadPageCacheBypass::begin();
        let (model, tokenizer, gen_config) = Self::load_parts(context, dir.as_ref(), arch)?;
        Self::with_stream_options(model, tokenizer, gen_config, stream_options)
    }

    /// Load an engine from a model checkpoint directory (`L83.F.3`).
    ///
    /// # Errors
    /// Returns an error if model, tokenizer, or streaming configuration loading fails.
    pub fn from_checkpoint(context: Arc<dyn ComputeDevice>, dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_arch(context, dir, None)
    }

    /// Load an engine from a model directory containing `config.json`, weights, and `tokenizer.json`.
    ///
    /// # Errors
    /// Returns an error if model, tokenizer, or streaming configuration loading fails.
    pub fn load(context: Arc<dyn ComputeDevice>, dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_with_arch(context, dir, None)
    }

    /// Default deterministic seed used by [`Engine::with_dummy`] and [`Engine::with_dummy_and_stream_options`] (`L164.E.5`).
    pub const DEFAULT_DUMMY_MODEL_SEED: u64 = 0x5EED_D00D_F14E_0164;

    /// Construct an engine backed by a deterministic seeded non-zero dummy model for testing (`L164.E.5`).
    ///
    /// # Errors
    /// Returns an error if engine construction fails (see [`Engine::new`]).
    pub fn with_dummy(
        context: Arc<dyn ComputeDevice>,
        config: &ModelConfig,
        tokenizer: Arc<dyn Tokenizer>,
    ) -> Result<Self> {
        Self::with_dummy_seeded(context, config, tokenizer, Self::DEFAULT_DUMMY_MODEL_SEED)
    }

    /// Construct an engine backed by a deterministic seeded non-zero dummy model with an explicit `seed` (`L164.E.5`).
    ///
    /// # Errors
    /// Returns an error if engine construction fails (see [`Engine::new`]).
    pub fn with_dummy_seeded(
        context: Arc<dyn ComputeDevice>,
        config: &ModelConfig,
        tokenizer: Arc<dyn Tokenizer>,
        seed: u64,
    ) -> Result<Self> {
        let model = Arc::new(crate::state_machine::drivers::build_seeded_random_model(
            context, config, seed,
        ));
        Self::new(model, tokenizer, GenerationConfig::default())
    }

    /// Construct an engine backed by a deterministic seeded non-zero dummy model and custom streaming options (`L164.E.5`).
    ///
    /// # Errors
    /// Returns an error if engine construction fails (see [`Engine::with_stream_options`]).
    pub fn with_dummy_and_stream_options(
        context: Arc<dyn ComputeDevice>,
        config: &ModelConfig,
        tokenizer: Arc<dyn Tokenizer>,
        stream_options: StreamOptions,
    ) -> Result<Self> {
        let model = Arc::new(crate::state_machine::drivers::build_seeded_random_model(
            context,
            config,
            Self::DEFAULT_DUMMY_MODEL_SEED,
        ));
        Self::with_stream_options(
            model,
            tokenizer,
            GenerationConfig::default(),
            stream_options,
        )
    }
}
