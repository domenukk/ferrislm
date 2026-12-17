//! Text generation command with token streaming.

mod flags;
mod sampling;
mod streaming;

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

pub use flags::{
    CONTROL_VECTOR_FLAG, CONTROL_VECTOR_LAYER_RANGE_FLAG, CONTROL_VECTOR_SCALED_FLAG,
    CliControlVectorFlags, CliSpeculativeDraftFlags, active_control_vector_overrides,
    apply_control_vector_cli_overrides, apply_speculative_cli_overrides,
    detect_control_vector_flags, detect_cpu_threads_flags, detect_mlock_flag,
    detect_speculative_draft_flags, parse_control_vector_flags_from_slice,
    parse_speculative_draft_flags_from_slice, set_cli_control_vector_overrides,
};
use flm_common::Result;
use sampling::render_chat_prompt;
pub use sampling::{
    ResolvedRunSampling, resolve_run_sampling, resolve_run_sampling_config,
    resolve_run_sampling_params,
};
use serde::Serialize;
use streaming::{
    MultiDevicePlacementRun, RunFinishReason, RunStreamOutcome, SingleDeviceStreamRun,
    build_run_reasoning_governor, run_multi_device_placement_loop, run_multimodal_plan_generation,
    split_run_thinking_and_text, stream_speculative_or_constrained_run,
};

use crate::backend::BackendKind;

static RUN_INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Signals cooperative cancellation of an active `flm run` token generation loop (`CLI-3`).
pub fn request_run_interrupt() {
    RUN_INTERRUPTED.store(true, Ordering::Release);
}

/// Clears any pending cooperative `flm run` interrupt flag (`CLI-3`).
pub fn clear_run_interrupt() {
    RUN_INTERRUPTED.store(false, Ordering::Release);
}

/// Returns `true` if `flm run` generation has been interrupted by Ctrl-C (`CLI-3`).
#[must_use]
pub fn is_run_interrupted() -> bool {
    RUN_INTERRUPTED.load(Ordering::Acquire)
}

fn ensure_run_ctrl_c_listener() {
    static LISTENER_INIT: OnceLock<()> = OnceLock::new();
    let () = *LISTENER_INIT.get_or_init(|| {
        if let Err(err) = std::thread::Builder::new()
            .name("flm-run-sigint".to_owned())
            .spawn(|| match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                Ok(rt) => rt.block_on(async {
                    loop {
                        match tokio::signal::ctrl_c().await {
                            Ok(()) => request_run_interrupt(),
                            Err(err) => {
                                tracing::debug!(error = %err, "ctrl_c listener stopped in flm run");
                                break;
                            }
                        }
                    }
                }),
                Err(err) => tracing::debug!(error = %err, "Failed building SIGINT runtime for flm run"),
            })
        {
            tracing::debug!(error = %err, "Failed spawning SIGINT listener thread for flm run");
        }
    });
}

/// Options for the `run` generation command.
#[derive(Debug, Clone, Copy)]
pub struct RunArgs<'a> {
    /// Path to model directory.
    pub model_dir: &'a Path,
    /// Optional architecture override.
    pub arch: Option<&'a str>,
    /// Input prompt text.
    pub prompt: &'a str,
    /// Maximum tokens to generate.
    pub max_tokens: usize,
    /// Temperature for sampling.
    pub temp: Option<f32>,
    /// Nucleus sampling probability threshold (top-p).
    pub top_p: Option<f32>,
    /// Top-K sampling cutoff.
    pub top_k: Option<usize>,
    /// Minimum probability threshold for sampling (min-p).
    pub min_p: Option<f32>,
    /// Repetition penalty factor.
    pub repeat_penalty: Option<f32>,
    /// Stop sequences that halt generation when encountered.
    pub stop: &'a [String],
    /// Random number generator seed.
    pub seed: Option<u64>,
    /// Use greedy sampling.
    pub greedy: bool,
    /// Force reasoning/thinking mode on.
    pub thinking: bool,
    /// Force reasoning/thinking mode off.
    pub no_thinking: bool,
    /// Optional explicit reasoning token budget before force-closing `</think>`.
    pub reasoning_budget: Option<usize>,
    /// Execution backend to use for compute.
    pub backend: BackendKind,
    /// Disable speculative lookahead prerouter.
    pub no_prerouter: bool,
    /// Optional expert LRU slot capacity override.
    pub slots: Option<usize>,
    /// Optional cross-layer speculative MoE expert prefetch strategy override (`L103.H.3`).
    pub moe_prefetch: Option<flm_stream::MoePrefetchStrategy>,
    /// Optional path to a GBNF grammar file constraining output (`L143.C.1`).
    pub grammar_file: Option<&'a Path>,
    /// Number of CPU threads for inference (`L141.A.2`).
    pub threads: Option<usize>,
    /// Number of CPU threads for prompt processing / batch evaluation (`L141.A.2`).
    pub threads_batch: Option<usize>,
    /// Lock mapped weight regions into RAM to prevent page swapping (`L141.C.2`).
    pub mlock: bool,
    /// Skip eager whole-layer expert preload and load experts on demand (`--prefill-ondemand`, `PR #111/#112`).
    pub prefill_ondemand: bool,
}

impl<'a> RunArgs<'a> {
    /// Construct minimal `RunArgs` for a model directory and prompt.
    #[must_use]
    pub const fn new(model_dir: &'a Path, prompt: &'a str) -> Self {
        Self {
            model_dir,
            arch: None,
            prompt,
            max_tokens: 128,
            temp: None,
            top_p: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            stop: &[],
            seed: None,
            greedy: false,
            thinking: false,
            no_thinking: false,
            reasoning_budget: None,
            backend: BackendKind::Cpu,
            no_prerouter: false,
            slots: None,
            moe_prefetch: None,
            grammar_file: None,
            threads: None,
            threads_batch: None,
            mlock: false,
            prefill_ondemand: false,
        }
    }
}

/// Multimodal media attachments (`--image`, `--audio`, `--video`) and Strata loop overrides
/// (`--loop-adapter`, `--loop-depth`) for `flm run` (`L208.B`).
#[derive(Debug, Clone, Default)]
pub struct CliRunMultimodalAndLoopFlags {
    /// Image file paths passed via repeatable `--image <PATH>`.
    pub images: Vec<PathBuf>,
    /// Audio file paths passed via repeatable `--audio <PATH>`.
    pub audios: Vec<PathBuf>,
    /// Video file paths passed via repeatable `--video <PATH>`.
    pub videos: Vec<PathBuf>,
    /// Optional Strata loop adapter path (`--loop-adapter <PATH>`).
    pub loop_adapter: Option<PathBuf>,
    /// Optional Strata loop recurrence depth (`--loop-depth <N>`).
    pub loop_depth: Option<usize>,
}

impl CliRunMultimodalAndLoopFlags {
    /// Returns `true` when at least one `--image`, `--audio`, or `--video` attachment was passed.
    #[must_use]
    pub const fn has_media(&self) -> bool {
        !self.images.is_empty() || !self.audios.is_empty() || !self.videos.is_empty()
    }
}

fn load_cli_media_attachments(
    extra: &CliRunMultimodalAndLoopFlags,
) -> Result<Vec<flm_serve::api::multimodal_plan::PendingMediaAttachment>> {
    let mut attachments =
        Vec::with_capacity(extra.images.len() + extra.audios.len() + extra.videos.len());
    let mut push_files =
        |paths: &[PathBuf], kind: flm_tokenizer::MediaKind, flag: &str| -> Result<()> {
            for path in paths {
                let bytes = std::fs::read(path).map_err(|err| {
                    flm_common::Error::Config(format!(
                        "Failed reading {flag} file '{}': {err}",
                        path.display()
                    ))
                })?;
                if bytes.is_empty() {
                    return Err(flm_common::Error::Config(format!(
                        "{flag} file '{}' is empty",
                        path.display()
                    )));
                }
                let media_ref = flm_tokenizer::MediaRef::from_validated_bytes(&bytes)
                    .map_err(|err| flm_common::Error::Config(err.to_string()))?;
                attachments.push(flm_serve::api::multimodal_plan::PendingMediaAttachment {
                    kind,
                    media_ref,
                    inline_bytes: Some(bytes),
                });
            }
            Ok(())
        };
    push_files(&extra.images, flm_tokenizer::MediaKind::Image, "--image")?;
    push_files(&extra.audios, flm_tokenizer::MediaKind::Audio, "--audio")?;
    push_files(&extra.videos, flm_tokenizer::MediaKind::Video, "--video")?;
    Ok(attachments)
}

/// Execute text or multimodal generation on a prompt with optional `--image`/`--audio`/`--video`
/// attachments and Strata `--loop-adapter`/`--loop-depth` overrides (`L208.B`).
///
/// # Errors
/// Returns an error if media files are missing/empty, the model lacks required vision/audio
/// encoders, weights cannot be loaded, or generation fails.
pub fn run_generation_with_multimodal_options(
    args: &RunArgs<'_>,
    extra: &CliRunMultimodalAndLoopFlags,
) -> Result<()> {
    run_generation_with_cpu_and_extra_options(args, args.threads, args.threads_batch, extra)
}

/// Execute text generation on a prompt with token streaming to stdout and optional CPU thread overrides (`L141.A.2`).
///
/// # Errors
/// Returns an error if the model configuration or weights cannot be loaded, or generation fails.
pub fn run_generation_with_cpu_options(
    args: &RunArgs<'_>,
    threads: Option<usize>,
    threads_batch: Option<usize>,
) -> Result<()> {
    run_generation_with_cpu_and_extra_options(
        args,
        threads,
        threads_batch,
        &CliRunMultimodalAndLoopFlags::default(),
    )
}

fn run_generation_with_cpu_and_extra_options(
    args: &RunArgs<'_>,
    threads: Option<usize>,
    threads_batch: Option<usize>,
    extra: &CliRunMultimodalAndLoopFlags,
) -> Result<()> {
    let (_workdir, mut loaded) = crate::cmd::chat::resolve_cli_workdir_and_config(None, None)?;

    let (cli_threads, cli_threads_batch) = detect_cpu_threads_flags();
    let effective_threads = args.threads.or(threads).or(cli_threads);
    let effective_threads_batch = args.threads_batch.or(threads_batch).or(cli_threads_batch);
    if effective_threads.is_some() || effective_threads_batch.is_some() {
        flm_config::loader::apply_cpu_cli_overrides(
            &mut loaded.config,
            &mut loaded.provenance,
            effective_threads,
            effective_threads_batch,
        );
    }
    if args.mlock || detect_mlock_flag() {
        loaded.config.cpu.mlock = true;
    }
    super::cpu::apply_cpu_affinity_and_priority(&loaded.config.cpu)?;

    let draft_flags = detect_speculative_draft_flags();
    apply_speculative_cli_overrides(&mut loaded.config.speculative, &draft_flags);
    if let Some(ref draft_m) = loaded.config.speculative.draft_model {
        let mut cur = crate::backend::active_fit_overrides();
        cur.draft_model = Some(PathBuf::from(draft_m));
        crate::backend::set_cli_fit_overrides(Some(cur));
    }

    let cv_flags = active_control_vector_overrides()?;
    apply_control_vector_cli_overrides(&mut loaded.config.adapters, &cv_flags);
    loaded
        .config
        .adapters
        .validate()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;

    let placement_flags = crate::backend::args::active_placement_overrides()?;
    crate::backend::args::apply_placement_cli_overrides(
        &mut loaded.config.engine.placement,
        &placement_flags,
    );
    if loaded.config.engine.placement.split_mode != crate::backend::args::SplitMode::None
        && loaded.config.engine.placement.devices.is_empty()
    {
        loaded.config.engine.placement.devices = vec![0, 1];
    }
    loaded
        .config
        .engine
        .placement
        .validate()
        .map_err(|e| flm_common::Error::Config(e.to_string()))?;
    crate::backend::validate_placement_devices(
        args.backend,
        &loaded.config.engine.placement.devices,
    )?;

    run_generation_inner(args, &loaded.config, extra)
}

/// Execute text generation on a prompt with token streaming to stdout.
///
/// # Errors
/// Returns an error if the model configuration or weights cannot be loaded, or generation fails.
pub fn run_generation(args: &RunArgs<'_>) -> Result<()> {
    run_generation_with_cpu_options(args, args.threads, args.threads_batch)
}

fn load_and_prepare_run_engines(
    resolved_model_dir: &Path,
    args: &RunArgs<'_>,
    config: &flm_config::FlmConfig,
) -> Result<(flm_engine::Engine, Option<flm_engine::Engine>)> {
    let mut engine = crate::backend::load_engine_with_slots_and_ondemand(
        resolved_model_dir,
        args.arch,
        args.backend,
        args.no_prerouter,
        args.slots,
        args.prefill_ondemand,
    )?;
    if let Some(strategy) = args.moe_prefetch {
        engine.set_moe_prefetch_strategy(strategy);
    } else if args.no_prerouter {
        engine.set_moe_prefetch_strategy(flm_stream::MoePrefetchStrategy::Disabled);
    }
    let loaded_control_vectors = engine.apply_adapters_config(&config.adapters)?;
    tracing::debug!(
        force_cpu = engine.force_cpu,
        slots = engine.stream_options.slots,
        has_oracle = engine.oracle.is_some(),
        has_control_vectors = loaded_control_vectors.is_some(),
        "Engine loaded successfully"
    );

    let draft_engine = match config.speculative.draft_model {
        Some(ref draft_m) => {
            let resolved_draft = crate::backend::resolve_model_dir(Path::new(draft_m));
            let d_engine = crate::backend::load_engine_with_slots(
                &resolved_draft,
                None,
                args.backend,
                args.no_prerouter,
                None,
            )?;
            let (target_vocab, draft_vocab) = (
                engine.model.config.vocab_size,
                d_engine.model.config.vocab_size,
            );
            if target_vocab != draft_vocab {
                return Err(flm_common::Error::Config(format!(
                    "Draft model vocabulary size ({draft_vocab}) does not match target model vocabulary size ({target_vocab})"
                )));
            }
            let (target_tok_vocab, draft_tok_vocab) = (
                engine.tokenizer.vocab_size(),
                d_engine.tokenizer.vocab_size(),
            );
            if target_tok_vocab != draft_tok_vocab {
                return Err(flm_common::Error::Config(format!(
                    "Draft model tokenizer vocabulary size ({draft_tok_vocab}) does not match target model tokenizer vocabulary size ({target_tok_vocab})"
                )));
            }
            Some(d_engine)
        }
        None => None,
    };

    if config.cpu.mlock || args.mlock {
        let locked_bytes = flm_model::loader::mmap::lock_model_mapped_weights(&engine.model)?;
        tracing::info!(locked_bytes, "[cpu] mlock: locked model weights into RAM");
        if let Some(ref draft) = draft_engine {
            let draft_locked = flm_model::loader::mmap::lock_model_mapped_weights(&draft.model)?;
            tracing::info!(draft_locked, "[cpu] mlock: locked draft weights into RAM");
        }
    }
    Ok((engine, draft_engine))
}

fn build_run_draft_cfg(
    config: &flm_config::FlmConfig,
) -> flm_engine::speculative::ExternalDraftConfig {
    flm_engine::speculative::ExternalDraftConfig {
        draft_k: config
            .speculative
            .draft_max
            .unwrap_or(flm_engine::speculative::DEFAULT_EXTERNAL_DRAFT_K),
        draft_min: config
            .speculative
            .draft_min
            .unwrap_or(flm_engine::speculative::DEFAULT_EXTERNAL_DRAFT_MIN),
        draft_p_min: config.speculative.draft_p_min.map_or(
            flm_engine::speculative::DEFAULT_EXTERNAL_DRAFT_P_MIN,
            flm_config::sampling::FiniteF64::as_f32,
        ),
    }
}

fn load_run_grammar_constraint(
    args: &RunArgs<'_>,
    tokenizer: &dyn flm_tokenizer::Tokenizer,
) -> Result<Option<flm_engine::constrained::SchemaConstraint>> {
    let Some(gf) = args.grammar_file else {
        return Ok(None);
    };
    let grammar_src = std::fs::read_to_string(gf).map_err(|e| {
        flm_common::Error::Config(format!(
            "failed to read grammar file `{}`: {e}",
            gf.display()
        ))
    })?;
    Ok(Some(
        flm_engine::constrained::SchemaConstraint::from_gbnf_str(&grammar_src, tokenizer)?,
    ))
}

#[derive(Debug, Serialize)]
struct RunGenerationJsonOutput<'a> {
    model: String,
    prompt: &'a str,
    thinking: Option<String>,
    text: String,
    finish_reason: RunFinishReason,
    truncated_in_thinking: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_budget: Option<usize>,
    max_tokens: usize,
    greedy: bool,
    execution_plan: &'a str,
    context_len: Option<usize>,
    acceptance_count: u64,
    draft_accepted_tokens: u64,
    device_hops: usize,
}

fn emit_run_generation_output(
    resolved_model_dir: &Path,
    args: &RunArgs<'_>,
    plan_banner: &str,
    outcome: RunStreamOutcome,
) {
    if crate::output::is_json() {
        let payload = RunGenerationJsonOutput {
            model: resolved_model_dir.display().to_string(),
            prompt: args.prompt,
            thinking: outcome.thinking,
            text: outcome.text,
            finish_reason: outcome.finish_reason,
            truncated_in_thinking: outcome.truncated_in_thinking,
            reasoning_budget: args.reasoning_budget,
            max_tokens: args.max_tokens,
            greedy: args.greedy,
            execution_plan: plan_banner,
            context_len: crate::backend::last_load_context_len(),
            acceptance_count: outcome.acceptance_count,
            draft_accepted_tokens: outcome.acceptance_count,
            device_hops: outcome.device_hops,
        };
        crate::out_json!(&payload);
    } else {
        crate::out_println!();
    }
}

fn run_generation_inner(
    args: &RunArgs<'_>,
    config: &flm_config::FlmConfig,
    extra: &CliRunMultimodalAndLoopFlags,
) -> Result<()> {
    clear_run_interrupt();
    ensure_run_ctrl_c_listener();
    let resolved_model_dir = crate::backend::resolve_model_dir(args.model_dir);
    if super::strata_cmd::is_strata_pack(&resolved_model_dir) {
        return super::strata_cmd::run_strata_generation_with_loop(
            args,
            extra.loop_adapter.as_deref(),
            extra.loop_depth,
        );
    }
    if extra.loop_adapter.is_some() || extra.loop_depth.is_some() {
        return Err(flm_common::Error::Config(format!(
            "--loop-adapter and --loop-depth are only supported for Strata packs; '{}' is not a Strata pack",
            resolved_model_dir.display()
        )));
    }
    if super::inkling_cmd::is_inkling_model(&resolved_model_dir) {
        return super::inkling_cmd::run_inkling_generation(args);
    }
    let attachments = if extra.has_media() {
        load_cli_media_attachments(extra)?
    } else {
        Vec::new()
    };
    let (engine, draft_engine) = load_and_prepare_run_engines(&resolved_model_dir, args, config)?;
    if !attachments.is_empty() {
        let needs_vision = attachments.iter().any(|a| {
            matches!(
                a.kind,
                flm_tokenizer::MediaKind::Image | flm_tokenizer::MediaKind::Video
            )
        });
        let needs_audio = attachments
            .iter()
            .any(|a| a.kind == flm_tokenizer::MediaKind::Audio);
        if needs_vision && !engine.model.has_vision() {
            return Err(flm_common::Error::Config(format!(
                "Model '{}' does not have a loaded vision encoder/mmproj required for --image/--video",
                resolved_model_dir.display()
            )));
        }
        if needs_audio && !engine.model.has_audio() {
            return Err(flm_common::Error::Config(format!(
                "Model '{}' does not have a loaded audio encoder required for --audio",
                resolved_model_dir.display()
            )));
        }
    }
    let static_ngram_cache = flm_engine::speculative::StaticNgramCache::load_from_config(
        config,
        engine.tokenizer.as_ref(),
    )?;
    let draft_cfg = build_run_draft_cfg(config);

    let exec_plan = crate::backend::derive_execution_plan_for_engine(&engine, args.slots)?;
    let plan_banner = exec_plan.banner_summary();
    tracing::debug!("{plan_banner}");
    if let Some(fit_summary) = crate::backend::last_load_fit_plan_summary() {
        tracing::debug!("{fit_summary}");
    }

    let (cfg, sampling_options) = resolve_run_sampling_config(&engine.default_gen_config, args);
    let rendered = render_chat_prompt(
        &resolved_model_dir,
        &engine,
        args.prompt,
        args.thinking,
        args.no_thinking,
    )?;
    let prompt_to_run = rendered.prompt.as_deref().unwrap_or(args.prompt);
    let is_harmony = rendered.style == Some(flm_tokenizer::ChatTemplateStyle::Harmony);
    let opened_think_pair = if is_harmony {
        None
    } else {
        flm_engine::think_pair_opened_by_prompt_tail(prompt_to_run)
    };
    if !is_harmony
        && let Some(pair_idx) = opened_think_pair
        && let Some(pair) = flm_engine::THINK_MARKER_PAIRS.get(pair_idx)
        && rendered.prompt.is_some()
    {
        crate::out_print!("{}\n", pair.open);
        io::stdout().flush()?;
    }

    let constraint = load_run_grammar_constraint(args, engine.tokenizer.as_ref())?;
    if !attachments.is_empty() {
        let thinking_opt = if args.thinking && !args.no_thinking {
            flm_tokenizer::chat_template::ThinkingOption::On
        } else {
            flm_tokenizer::chat_template::ThinkingOption::Off
        };
        let prompt_plan = flm_serve::api::multimodal_plan::build_cli_multimodal_prompt_plan(
            &resolved_model_dir,
            engine.tokenizer.as_ref(),
            rendered.style,
            thinking_opt,
            args.prompt,
            &attachments,
        )?;
        let outcome = run_multimodal_plan_generation(
            &engine,
            args,
            &prompt_plan,
            &sampling_options,
            constraint.as_ref(),
            rendered.style,
            opened_think_pair,
        )?;
        emit_run_generation_output(&resolved_model_dir, args, &plan_banner, outcome);
        return Ok(());
    }
    let prompt_tokens = engine.tokenizer.encode(prompt_to_run, true)?;
    let governor =
        build_run_reasoning_governor(args, engine.tokenizer.as_ref(), &prompt_tokens, is_harmony);
    let spec_options = flm_engine::SpeculativeOptions {
        cfg_override: Some(&cfg),
        max_tokens: Some(args.max_tokens),
        seed: args.seed,
        greedy: args.greedy,
    };
    let placement_plan = crate::backend::build_placement_plan(
        engine.model.config.num_hidden_layers,
        &config.engine.placement,
    )?;
    let maybe_spec_gen = if constraint.is_none()
        && governor.is_none()
        && !prompt_tokens.is_empty()
        && placement_plan.split_mode == flm_engine::device::SplitMode::None
    {
        flm_engine::speculative::select_speculative_generator(
            &engine,
            &prompt_tokens,
            draft_engine.as_ref(),
            static_ngram_cache,
            draft_cfg,
            spec_options,
        )?
    } else {
        None
    };

    let outcome = if placement_plan.split_mode != flm_engine::device::SplitMode::None
        && config.engine.placement.devices.len() > 1
    {
        run_multi_device_placement_loop(&MultiDevicePlacementRun {
            engine: &engine,
            args,
            config,
            placement_plan: &placement_plan,
            prompt_tokens: &prompt_tokens,
            sampling_options: &sampling_options,
            constraint: constraint.as_ref(),
            style: rendered.style,
            governor,
            opened_think_pair,
        })?
    } else {
        stream_speculative_or_constrained_run(SingleDeviceStreamRun {
            engine: &engine,
            args,
            prompt_to_run,
            cfg: &cfg,
            constraint,
            maybe_spec_gen,
            style: rendered.style,
            governor,
            opened_think_pair,
        })?
    };

    emit_run_generation_output(&resolved_model_dir, args, &plan_banner, outcome);
    Ok(())
}

/// Pure helper splitting raw generated text into `(thinking, visible_text, truncated_in_thinking)`
/// for `flm run --json` testing and inspection.
#[must_use]
pub fn split_run_output_channels(
    raw_generated: &str,
    opened_think_pair: Option<usize>,
) -> (Option<String>, String, bool) {
    let split = split_run_thinking_and_text(raw_generated, opened_think_pair);
    (split.thinking, split.text, split.truncated_in_thinking)
}
