//! Strata Latent Sparse MoE (`Edge0-145B` / `Edge0-120B`) CLI command handlers (`L189.B`, `L208.B`).
//!
//! Wires `StrataFitPlan`, `StrataEngine`, `StrataLoopAdapter`, and `flm_serve::StrataBackend`
//! cleanly into `flm inspect --plan`, `flm run`, `flm bench`, `flm chat`, `flm agent`, and
//! `flm serve` across Desktop (`ResidentFast`) and Android (`LowRamStream`).

#![forbid(unsafe_code)]

mod inspect;

use std::{
    io::{self, Write as _},
    path::Path,
    sync::Arc,
};

use flm_common::{
    Error, Result,
    memory_budget::{ResolvedStrataResidency, StrataDuChoice, StrataResidencyMode},
};
use flm_model::strata::{
    MAX_LOOP_ADAPTER_PASSES, MIN_LOOP_ADAPTER_PASSES, StrataChatMessage, StrataGpuPolicy,
    StrataLoopAdapter, StrataReasoningEffort,
    session::{
        StrataEngine, StrataGenerateRequest, StrataLoadOptions, StrataProcessMemory,
        StrataSamplingParams, StrataStreamKind, probe_strata_device_profile, sample_process_memory,
    },
};
use flm_serve::StrataBackend;
use serde::Serialize;

pub use self::inspect::run_strata_inspect;
use crate::{
    backend::BackendKind,
    cmd::{BenchOptions, RunArgs},
};

pub(super) const FILE_MODEL_JSON: &str = "model.json";
pub(super) const FILE_SKELETON_GGUF: &str = "model-skeleton.gguf";
pub(super) const FILE_NATIVE_EXPERTS: &str = "native_experts.txt";
pub(super) const FILE_DU_Q8: &str = "latent_dense_q8.bin";
pub(super) const FILE_DU_Q4: &str = "latent_dense_q4.bin";
pub(super) const FILE_PLE_GGUF: &str = "ple-fp8.gguf";
pub(super) const BYTES_PER_MIB: f64 = 1_048_576.0;
pub(super) const BYTES_PER_GIB: f64 = 1_073_741_824.0;
const U32_MODULUS_F64: f64 = 4_294_967_296.0;
const BENCHMARK_DEFAULT_PROMPT: &str = "In distributed systems engineering, low-latency memory hierarchies combine register tiling, cache-aware blocking, vectorized dot products, and asynchronous storage prefetching to sustain high throughput across heterogeneous processors.";
pub(super) const HEADER_DIVIDER: &str =
    "============================================================";

#[inline]
pub(super) fn usize_to_u64(v: usize) -> u64 {
    match u64::try_from(v) {
        Ok(n) => n,
        Err(err) => {
            tracing::warn!(error = %err, raw = v, "usize exceeded u64 in strata_cmd");
            u64::MAX
        }
    }
}

#[inline]
pub(super) fn u64_to_f64(v: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
    let low = u32::from_le_bytes([b0, b1, b2, b3]);
    let high = u32::from_le_bytes([b4, b5, b6, b7]);
    f64::from(high).mul_add(U32_MODULUS_F64, f64::from(low))
}

/// Returns `true` when `model_dir` resolves to a local Strata pack directory or an HTTP(S) Strata URL.
#[must_use]
pub fn is_strata_pack(model_dir: &Path) -> bool {
    if super::strata_remote::is_http_pack_url(model_dir) {
        return true;
    }
    let resolved = crate::backend::resolve_model_dir(model_dir);
    StrataEngine::is_strata_pack_dir(&resolved)
}

fn load_loop_adapter_from_path(adapter_path: &Path) -> Result<StrataLoopAdapter> {
    if adapter_path.is_dir() {
        if let Some(found) = StrataLoopAdapter::discover_in_pack_dir(adapter_path)? {
            return Ok(found);
        }
        return Err(Error::Config(format!(
            "No loop adapter manifest/safetensors pair found inside directory '{}'",
            adapter_path.display()
        )));
    }
    let ext = adapter_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    if ext.eq_ignore_ascii_case("json") {
        let weights_path = adapter_path.with_extension("safetensors");
        return StrataLoopAdapter::load_from_files(adapter_path, &weights_path);
    }
    if ext.eq_ignore_ascii_case("safetensors") {
        let manifest_path = adapter_path.with_extension("json");
        return StrataLoopAdapter::load_from_files(&manifest_path, adapter_path);
    }
    Err(Error::Config(format!(
        "Unsupported --loop-adapter path '{}' (expected directory, .json manifest, or .safetensors weights)",
        adapter_path.display()
    )))
}

/// Apply optional CLI `--loop-adapter <PATH>` and `--loop-depth <N>` overrides onto `engine` (`L208.B`).
///
/// # Errors
/// Returns [`Error::Config`] if the adapter path cannot be loaded, `--loop-depth` is out of range,
/// or `--loop-depth` is passed without any mounted loop adapter.
pub fn apply_strata_loop_overrides(
    engine: &StrataEngine,
    loop_adapter_path: Option<&Path>,
    loop_depth: Option<usize>,
) -> Result<()> {
    if let Some(depth) = loop_depth
        && !(MIN_LOOP_ADAPTER_PASSES..=MAX_LOOP_ADAPTER_PASSES).contains(&depth)
    {
        return Err(Error::Config(format!(
            "--loop-depth {depth} out of valid range {MIN_LOOP_ADAPTER_PASSES}..={MAX_LOOP_ADAPTER_PASSES}"
        )));
    }
    let mut adapter_opt = match loop_adapter_path {
        Some(path) => Some(load_loop_adapter_from_path(path)?),
        None => None,
    };
    if let Some(depth) = loop_depth {
        if adapter_opt.is_none() {
            if let Some(existing) = engine.model().loop_adapter() {
                adapter_opt = Some((*existing).clone());
            } else {
                return Err(Error::Config(format!(
                    "--loop-depth {depth} requires a mounted Strata loop adapter (pass --loop-adapter <PATH>)"
                )));
            }
        }
        if let Some(ref mut adapter) = adapter_opt {
            adapter.manifest.num_passes = depth;
            adapter.manifest.validate()?;
        }
    }
    if let Some(adapter) = adapter_opt {
        let passes = adapter.manifest.num_passes;
        engine.model().attach_loop_adapter(adapter)?;
        tracing::info!(
            loop_passes = passes,
            "Mounted StrataLoopAdapter on StrataEngine"
        );
    }
    Ok(())
}

fn apply_fit_overrides_to_strata_opts(
    mut opts: StrataLoadOptions,
    fit_overrides: &crate::backend::CliFitOverrides,
) -> Result<StrataLoadOptions> {
    let canonical = fit_overrides
        .resolve_canonical(&flm_config::FlmConfig::default())
        .map_err(|e| Error::Config(e.to_string()))?;

    if let Some(ctx) = fit_overrides.explicit_context.or(canonical.max_context) {
        opts.max_context_len = ctx;
    }
    if fit_overrides.memory_mode == Some(flm_config::MemoryCoexistenceMode::CoexistFriendly) {
        opts.residency_mode = StrataResidencyMode::LowRamStream;
    }

    let max_cap = canonical
        .max_total_bytes
        .map(flm_config::ByteSize::as_bytes);
    let reserve_opt = canonical
        .host_reserve_bytes
        .map(flm_config::ByteSize::as_bytes);
    let has_mem_override =
        max_cap.is_some() || reserve_opt.is_some() || fit_overrides.memory_mode.is_some();

    if has_mem_override {
        let mut profile = probe_strata_device_profile(opts.gpu_device.as_deref());
        let reserve = reserve_opt.unwrap_or(0);
        let mut effective = if let Some(mode) = fit_overrides.memory_mode {
            let breakdown = flm_common::sys_mem::ReclaimableMemoryBreakdown::from_memory_profile(
                &profile.memory,
            );
            breakdown.compute_usable_pool(mode, reserve, max_cap)
        } else {
            profile.memory.available_budget_bytes
        };
        if let Some(res_bytes) = reserve_opt {
            effective = effective.min(profile.memory.total_ram_bytes.saturating_sub(res_bytes));
        }
        if let Some(cap) = max_cap {
            effective = effective.min(cap);
        }
        profile.memory.available_budget_bytes = effective;
        opts.memory_budget_bytes = Some(effective);
        opts.device_profile = Some(profile);
    }

    Ok(opts)
}

pub(crate) fn build_strata_load_options(backend: BackendKind) -> Result<StrataLoadOptions> {
    let want_gpu = backend != BackendKind::Cpu;
    let (gpu_device, gpu_policy) = if want_gpu {
        match crate::backend::init_context(backend) {
            Ok(dev) if dev.caps().kind_hint != gpu_compute::device::DeviceKindHint::Cpu => {
                (Some(dev), StrataGpuPolicy::Auto)
            }
            Ok(_) => (None, StrataGpuPolicy::Disabled),
            Err(err) => {
                tracing::debug!(
                    ?backend,
                    error = %err,
                    "GPU backend unavailable for StrataEngine; using CPU SIMD"
                );
                (None, StrataGpuPolicy::Disabled)
            }
        }
    } else {
        (None, StrataGpuPolicy::Disabled)
    };
    let base = StrataLoadOptions {
        residency_mode: StrataResidencyMode::Auto,
        du_choice: StrataDuChoice::Auto,
        max_context_len: 0,
        memory_budget_bytes: None,
        device_profile: None,
        gpu_device,
        gpu_policy,
    };
    let fit_overrides = crate::backend::active_fit_overrides();
    apply_fit_overrides_to_strata_opts(base, &fit_overrides)
}

/// Load a [`StrataBackend`] for `flm serve`, `flm chat`, or `flm agent` (`L189.B`).
///
/// # Errors
/// Returns an error if the strata pack is invalid or fails memory-budget validation.
pub fn load_strata_backend(model_dir: &Path, backend: BackendKind) -> Result<Arc<StrataBackend>> {
    let opts = build_strata_load_options(backend)?;
    if super::strata_remote::is_http_pack_url(model_dir) {
        let raw_url = model_dir.to_string_lossy();
        return super::strata_remote::load_remote_strata_backend(&raw_url, opts);
    }
    let resolved = crate::backend::resolve_model_dir(model_dir);
    let strata = StrataBackend::load(&resolved, opts)?;
    Ok(Arc::new(strata))
}

#[derive(Debug, Serialize)]
struct StrataRunJson<'a> {
    model: String,
    prompt: &'a str,
    thinking: String,
    text: String,
    residency: String,
    du_format: &'static str,
    prompt_tokens: usize,
    generated_tokens: usize,
    ttft_ms: f64,
    decode_ms: f64,
    pp_tok_s: f64,
    tg_tok_s: f64,
    gpu_dispatches: u64,
    gpu_vram_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    remote_http_range_requests: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    remote_http_bytes_fetched: Option<u64>,
    peak_memory: StrataProcessMemory,
}

/// Execute `flm run` natively on a Strata latent-MoE pack (`L189.B`).
///
/// # Errors
/// Propagates pack load, tokenization, or inference errors.
pub fn run_strata_generation(args: &RunArgs<'_>) -> Result<()> {
    run_strata_generation_with_loop(args, None, None)
}

/// Execute `flm run` natively on a Strata latent-MoE pack with optional `--loop-adapter` and
/// `--loop-depth` overrides (`L208.B`).
///
/// # Errors
/// Propagates pack load, loop adapter attachment, tokenization, or inference errors.
pub fn run_strata_generation_with_loop(
    args: &RunArgs<'_>,
    loop_adapter: Option<&Path>,
    loop_depth: Option<usize>,
) -> Result<()> {
    let opts = build_strata_load_options(args.backend)?;
    let (resolved_label, engine, remote_handles) =
        if super::strata_remote::is_http_pack_url(args.model_dir) {
            let raw_url = args.model_dir.to_string_lossy().into_owned();
            let (eng, handles) = super::strata_remote::load_remote_strata_engine(&raw_url, opts)?;
            (raw_url, eng, Some(handles))
        } else {
            let resolved = crate::backend::resolve_model_dir(args.model_dir);
            let eng = StrataEngine::load(&resolved, opts)?;
            (resolved.display().to_string(), eng, None)
        };
    apply_strata_loop_overrides(&engine, loop_adapter, loop_depth)?;
    let mut sess = engine.new_session()?;

    let enable_thinking = args.thinking && !args.no_thinking;
    let geom = engine.geometry();
    let sampling = if args.greedy || args.temp.is_some_and(|t| t <= 0.0) {
        StrataSamplingParams::greedy()
    } else {
        StrataSamplingParams {
            temperature: args.temp.unwrap_or(geom.default_temp),
            top_p: args.top_p.unwrap_or(geom.default_top_p),
            top_k: args.top_k.unwrap_or(geom.default_top_k),
            min_p: args.min_p.unwrap_or(0.0),
            repetition_penalty: args.repeat_penalty.unwrap_or(1.0),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: args.seed.unwrap_or(1),
        }
    };

    let msgs = vec![StrataChatMessage::user(args.prompt)];
    let req = StrataGenerateRequest {
        max_new_tokens: args.max_tokens.max(1),
        sampling,
        starts_in_thinking: enable_thinking,
        collect_stage_profile: false,
    };

    let json_mode = crate::output::is_json();
    let mut prev_kind: Option<StrataStreamKind> = None;
    let out = sess.generate_chat(
        &msgs,
        enable_thinking,
        StrataReasoningEffort::Medium,
        req,
        |kind, piece| {
            if super::run::is_run_interrupted() {
                return false;
            }
            if !json_mode {
                if prev_kind != Some(kind) {
                    if kind == StrataStreamKind::Thinking {
                        crate::out_print!("<think>\n");
                    } else if prev_kind == Some(StrataStreamKind::Thinking) {
                        crate::out_print!("\n</think>\n\n");
                    }
                    prev_kind = Some(kind);
                }
                crate::out_print!("{piece}");
                if let Err(err) = io::stdout().flush() {
                    tracing::trace!(error = %err, "stdout flush ignored in strata run");
                }
            }
            true
        },
    )?;

    let plan = engine.fit_plan();
    let du_label = if plan.use_q4_latent_dense {
        "Q4_0"
    } else {
        "Q8_0"
    };
    if json_mode {
        let (remote_reqs, remote_bytes) = match remote_handles {
            Some(ref h) => {
                let (reqs, bytes, _hits) = h.aggregate_stats();
                (Some(reqs), Some(bytes))
            }
            None => (None, None),
        };
        crate::out_json!(&StrataRunJson {
            model: resolved_label,
            prompt: args.prompt,
            thinking: out.thinking_text,
            text: out.content_text,
            residency: format!("{:?}", plan.residency),
            du_format: du_label,
            prompt_tokens: out.prompt_tokens,
            generated_tokens: out.generated_tokens,
            ttft_ms: out.ttft_ms,
            decode_ms: out.decode_ms,
            pp_tok_s: out.pp_tok_s,
            tg_tok_s: out.tg_tok_s,
            gpu_dispatches: engine.gpu_dispatch_count(),
            gpu_vram_bytes: engine
                .model()
                .gpu()
                .map_or(0, flm_model::strata::StrataGpuAccel::vram_bytes_used),
            remote_http_range_requests: remote_reqs,
            remote_http_bytes_fetched: remote_bytes,
            peak_memory: out.peak_memory,
        });
    } else {
        crate::out_println!();
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct StrataBenchReportJson {
    model_name: String,
    model_dir: String,
    residency: String,
    du_format: &'static str,
    expert_format: String,
    latent_dim: usize,
    context_len: usize,
    cpu_threads: usize,
    load_ms: f64,
    prompt_tokens: usize,
    generated_tokens: usize,
    ttft_ms: f64,
    decode_ms: f64,
    pp_tok_s: f64,
    tg_tok_s: f64,
    ple_cache_hit_rate: f64,
    gpu_dispatches: u64,
    gpu_vram_bytes: u64,
    vm_rss_bytes: u64,
    rss_anon_bytes: u64,
    rss_file_bytes: u64,
    vm_swap_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefill_profile: Option<flm_model::strata::StrataStageProfile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_profile: Option<flm_model::strata::StrataStageProfile>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResolvedStrataBenchSweep {
    n_pp: Option<usize>,
    n_tg: usize,
    output_json: bool,
}

fn resolve_strata_bench_sweep(
    llama_bench: &super::bench::LlamaBenchFlags,
    default_tg: usize,
) -> Result<ResolvedStrataBenchSweep> {
    let mut n_pp: Option<usize> = None;
    let mut n_tg: Option<usize> = None;
    if let Some(raw_pg) = llama_bench.pg.as_deref() {
        let pairs = super::bench::parse_pg_pairs(raw_pg)?;
        if let Some(first) = pairs.first() {
            if first.n_prompt == 0 || first.n_gen == 0 {
                return Err(Error::Config(
                    "--pg prompt and generation counts must be >= 1 for Strata benchmark"
                        .to_owned(),
                ));
            }
            n_pp = Some(first.n_prompt);
            n_tg = Some(first.n_gen);
        }
    }
    if let Some(raw_pp) = llama_bench.pp.as_deref() {
        let pps = super::bench::parse_usize_csv(raw_pp, "--pp")?;
        let Some(&first_pp) = pps.first() else {
            return Err(Error::Config("--pp list cannot be empty".to_owned()));
        };
        if first_pp == 0 {
            return Err(Error::Config(
                "--pp must be >= 1 for Strata benchmark".to_owned(),
            ));
        }
        n_pp = Some(first_pp);
    }
    if let Some(raw_tg) = llama_bench.tg.as_deref() {
        let tgs = super::bench::parse_usize_csv(raw_tg, "--tg")?;
        let Some(&first_tg) = tgs.first() else {
            return Err(Error::Config("--tg list cannot be empty".to_owned()));
        };
        if first_tg == 0 {
            return Err(Error::Config(
                "--tg must be >= 1 for Strata benchmark".to_owned(),
            ));
        }
        n_tg = Some(first_tg);
    }
    let output_json = match llama_bench.output.as_deref() {
        Some(fmt) if fmt.eq_ignore_ascii_case("json") || fmt.eq_ignore_ascii_case("jsonl") => true,
        Some(fmt)
            if fmt.eq_ignore_ascii_case("md")
                || fmt.eq_ignore_ascii_case("markdown")
                || fmt.eq_ignore_ascii_case("text") =>
        {
            false
        }
        Some(other) => {
            return Err(Error::Config(format!(
                "unsupported --output format '{other}' for Strata benchmark (expected 'json' or 'md')"
            )));
        }
        None => false,
    };
    Ok(ResolvedStrataBenchSweep {
        n_pp,
        n_tg: n_tg.unwrap_or_else(|| default_tg.max(1)),
        output_json,
    })
}

fn build_strata_bench_prompt_ids(
    base_ids: &[u32],
    target_pp: Option<usize>,
    n_vocab: usize,
) -> Result<Vec<u32>> {
    if n_vocab == 0 {
        return Err(Error::Config(
            "Strata pack has empty vocabulary (n_vocab == 0)".to_owned(),
        ));
    }
    let mut seed_ids: Vec<u32> = base_ids
        .iter()
        .copied()
        .filter(|&tok| (tok as usize) < n_vocab)
        .collect();
    if seed_ids.is_empty() {
        for fallback_tok in 0u8..8u8 {
            if usize::from(fallback_tok) < n_vocab {
                seed_ids.push(u32::from(fallback_tok));
            }
        }
    }
    match target_pp {
        Some(n_pp) => Ok(seed_ids.iter().copied().cycle().take(n_pp).collect()),
        None => Ok(seed_ids),
    }
}

/// Execute `flm bench` natively on a Strata latent-MoE pack (`L189.B`).
///
/// # Errors
/// Propagates pack load or inference errors.
pub fn run_strata_bench(opts: &BenchOptions<'_>) -> Result<()> {
    run_strata_bench_with_sweep(opts, &super::bench::LlamaBenchFlags::default())
}

/// Execute `flm bench [<strata_dir>] [--pp <N>] [--tg <M>] [--pg <N,M>] [--output json]` on a
/// Strata latent-MoE pack without routing through GGUF `llama_bench` (`L195.C`).
///
/// # Errors
/// Propagates flag parse errors, pack load errors, or inference errors.
pub fn run_strata_bench_with_sweep(
    opts: &BenchOptions<'_>,
    llama_bench: &super::bench::LlamaBenchFlags,
) -> Result<()> {
    let sweep = resolve_strata_bench_sweep(llama_bench, opts.tokens)?;
    let report = execute_strata_bench_report(opts, sweep)?;
    if opts.json_output || sweep.output_json || crate::output::is_json() {
        crate::out_json!(&report);
    } else {
        print_strata_bench_human(&report);
    }
    Ok(())
}

fn execute_strata_bench_report(
    opts: &BenchOptions<'_>,
    sweep: ResolvedStrataBenchSweep,
) -> Result<StrataBenchReportJson> {
    let load_opts = build_strata_load_options(opts.backend)?;
    let (resolved_label, engine) = if super::strata_remote::is_http_pack_url(opts.model_dir) {
        let raw_url = opts.model_dir.to_string_lossy().into_owned();
        let (eng, _handles) = super::strata_remote::load_remote_strata_engine(&raw_url, load_opts)?;
        (raw_url, eng)
    } else {
        let resolved = crate::backend::resolve_model_dir(opts.model_dir);
        let eng = StrataEngine::load(&resolved, load_opts)?;
        (resolved.display().to_string(), eng)
    };
    let mut sess = engine.new_session()?;

    let prompt_text = opts.prompt.unwrap_or(BENCHMARK_DEFAULT_PROMPT);
    let raw_prompt_ids = engine.tokenizer().encode(prompt_text)?;
    let n_vocab = engine.model().geometry().n_vocab;
    let prompt_ids = build_strata_bench_prompt_ids(&raw_prompt_ids, sweep.n_pp, n_vocab)?;
    if opts.warmup_tokens > 0 {
        let warmup_req = StrataGenerateRequest {
            max_new_tokens: opts.warmup_tokens,
            sampling: StrataSamplingParams::greedy(),
            starts_in_thinking: false,
            collect_stage_profile: false,
        };
        let _warmup_out = sess.generate_tokens(&prompt_ids, &warmup_req, |_k, _s| true)?;
        sess.reset();
    }
    let req = StrataGenerateRequest {
        max_new_tokens: sweep.n_tg,
        sampling: StrataSamplingParams::greedy(),
        starts_in_thinking: false,
        collect_stage_profile: opts.profile_tokens > 0,
    };
    let out = sess.generate_tokens(&prompt_ids, &req, |_k, _s| true)?;
    let mem = sample_process_memory();
    let peak_rss = out.peak_memory.vm_rss_bytes.max(mem.vm_rss_bytes);
    let peak_anon = out.peak_memory.rss_anon_bytes.max(mem.rss_anon_bytes);
    let peak_file = out.peak_memory.rss_file_bytes.max(mem.rss_file_bytes);
    let peak_swap = out.peak_memory.vm_swap_bytes.max(mem.vm_swap_bytes);

    let plan = engine.fit_plan();
    let du_label = if plan.use_q4_latent_dense {
        "Q4_0"
    } else {
        "Q8_0"
    };
    let threads = flm_common::parallelism::CpuThreadPool::global_num_threads();
    Ok(StrataBenchReportJson {
        model_name: engine.model().model_json().model_name.clone(),
        model_dir: resolved_label,
        residency: format!("{:?}", plan.residency),
        du_format: du_label,
        expert_format: format!("{:?}", engine.expert_format()),
        latent_dim: engine.model().latent_dim(),
        context_len: plan.context_len,
        cpu_threads: threads,
        load_ms: engine.load_elapsed_ms(),
        prompt_tokens: out.prompt_tokens,
        generated_tokens: out.generated_tokens,
        ttft_ms: out.ttft_ms,
        decode_ms: out.decode_ms,
        pp_tok_s: out.pp_tok_s,
        tg_tok_s: out.tg_tok_s,
        ple_cache_hit_rate: out.ple_cache_hit_rate,
        gpu_dispatches: engine.gpu_dispatch_count(),
        gpu_vram_bytes: engine
            .model()
            .gpu()
            .map_or(0, flm_model::strata::StrataGpuAccel::vram_bytes_used),
        vm_rss_bytes: peak_rss,
        rss_anon_bytes: peak_anon,
        rss_file_bytes: peak_file,
        vm_swap_bytes: peak_swap,
        prefill_profile: out.prefill_profile,
        decode_profile: out.decode_profile,
    })
}

fn print_strata_bench_human(report: &StrataBenchReportJson) {
    crate::out_println!("{HEADER_DIVIDER}");
    crate::out_println!(
        "Flm Strata Benchmark: {} ({}, D/U={}, experts={})",
        report.model_name,
        report.residency,
        report.du_format,
        report.expert_format
    );
    crate::out_println!("{HEADER_DIVIDER}");
    crate::out_println!("  CPU Threads:    {}", report.cpu_threads);
    crate::out_println!("  Load Latency:   {:.1} ms", report.load_ms);
    crate::out_println!(
        "  Prompt Prefill: {} tok in {:.1} ms ({:.2} tok/s)",
        report.prompt_tokens,
        report.ttft_ms,
        report.pp_tok_s
    );
    crate::out_println!(
        "  Token Decode:   {} tok in {:.1} ms ({:.2} tok/s)",
        report.generated_tokens,
        report.decode_ms,
        report.tg_tok_s
    );
    crate::out_println!(
        "  PLE Cache Hit:  {:.1}%",
        report.ple_cache_hit_rate * 100.0
    );
    crate::out_println!(
        "  Peak Memory:    VmRSS={:.2} GiB (RssAnon={:.2} GiB, RssFile={:.2} GiB, Swap={:.2} GiB)",
        u64_to_f64(report.vm_rss_bytes) / BYTES_PER_GIB,
        u64_to_f64(report.rss_anon_bytes) / BYTES_PER_GIB,
        u64_to_f64(report.rss_file_bytes) / BYTES_PER_GIB,
        u64_to_f64(report.vm_swap_bytes) / BYTES_PER_GIB
    );
    crate::out_println!("{HEADER_DIVIDER}");
}

/// Format a concise startup banner string for a loaded [`StrataBackend`] (`flm chat`/`agent`/`serve`).
#[must_use]
pub fn format_strata_banner(backend: &StrataBackend) -> String {
    let eng = backend.engine();
    let plan = eng.fit_plan();
    let mode_label = match plan.residency {
        ResolvedStrataResidency::ResidentFast => "ResidentFast",
        ResolvedStrataResidency::LowRamStream => "LowRamStream",
    };
    let du_label = if plan.use_q4_latent_dense {
        "Q4_0"
    } else {
        "Q8_0"
    };
    format!(
        "Strata qwen4exp | residency={mode_label} | du={du_label} | experts={:?} (ELL={}) | ctx={} | threads={}",
        eng.expert_format(),
        eng.model().latent_dim(),
        plan.context_len,
        flm_common::parallelism::CpuThreadPool::global_num_threads(),
    )
}

#[cfg(test)]
mod tests {
    use flm_model::strata::StrataExpertFormat;

    use super::*;
    use crate::cmd::InspectArgs;

    #[test]
    fn strata_cli_handlers_inspect_run_bench_and_banner_on_synthetic_pack() {
        let dir = tempfile::tempdir().expect("tempdir");
        flm_model::strata::write_synthetic_strata_pack(
            dir.path(),
            flm_model::strata::SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 7,
                nvfp4_ple: false,
            },
        )
        .expect("write synthetic strata pack");

        assert!(is_strata_pack(dir.path()));

        let inspect_args = InspectArgs {
            model_dir: dir.path(),
            arch_override: None,
            explain_arch: false,
            trace: false,
            plan: true,
            backend: BackendKind::Cpu,
        };
        run_strata_inspect(&inspect_args).expect("run_strata_inspect --plan");

        let mut run_args = RunArgs::new(dir.path(), "hello");
        run_args.max_tokens = 3;
        run_args.greedy = true;
        run_args.no_thinking = true;
        run_strata_generation(&run_args).expect("run_strata_generation");

        let bench_opts = BenchOptions {
            model_dir: dir.path(),
            arch: None,
            tokens: 2,
            warmup_tokens: 0,
            profile_tokens: 0,
            drop_page_cache: false,
            prompt: Some("hello"),
            json_output: true,
            baseline_path: None,
            output_markdown: None,
            generate_baseline: None,
            community_json: None,
            backend: BackendKind::Cpu,
            no_prerouter: false,
            slots: None,
            cold_cache: false,
            stream_mode: None,
            prefill_ondemand: false,
        };
        run_strata_bench(&bench_opts).expect("run_strata_bench");

        let backend = load_strata_backend(dir.path(), BackendKind::Cpu).expect("load backend");
        let banner = format_strata_banner(&backend);
        assert!(banner.contains("Strata qwen4exp"));
        assert!(banner.contains("ELL="));
    }

    #[test]
    fn test_build_strata_load_options_honors_backend_kind_wgpu_and_cpu() {
        let cpu_opts = build_strata_load_options(BackendKind::Cpu).expect("cpu load opts");
        assert!(cpu_opts.gpu_device.is_none());
        assert_eq!(cpu_opts.gpu_policy, StrataGpuPolicy::Disabled);

        let wgpu_opts = build_strata_load_options(BackendKind::Wgpu).expect("wgpu load opts");
        if let Some(ref dev) = wgpu_opts.gpu_device {
            assert!(
                !dev.supports_spirv(),
                "BackendKind::Wgpu must initialize WgpuDevice rather than hardcoding Vulkan"
            );
            let wgpu_dev = dev
                .as_any()
                .downcast_ref::<gpu_compute::wgpu::WgpuDevice>()
                .expect("BackendKind::Wgpu must return a WgpuDevice");
            assert_eq!(
                wgpu_dev.shader_bounds_policy(),
                crate::backend::active_wgpu_shader_bounds_policy()
            );
            assert_eq!(wgpu_opts.gpu_policy, StrataGpuPolicy::Auto);
        }
    }

    #[test]
    fn test_strata_load_options_honors_memory_mode_max_ram_and_leave_free_ram() {
        let base = StrataLoadOptions {
            residency_mode: StrataResidencyMode::Auto,
            du_choice: StrataDuChoice::Auto,
            max_context_len: 0,
            memory_budget_bytes: None,
            device_profile: None,
            gpu_device: None,
            gpu_policy: StrataGpuPolicy::Disabled,
        };
        let overrides = crate::backend::CliFitOverrides {
            explicit_context: Some(2048),
            explicit_batch: None,
            memory_ceiling: Some("3GiB".to_owned()),
            leave_free_ram: Some("1GiB".to_owned()),
            memory_mode: Some(flm_config::MemoryCoexistenceMode::CoexistFriendly),
            draft_model: None,
            remote_layers: 0,
        };
        let applied = apply_fit_overrides_to_strata_opts(base.clone(), &overrides)
            .expect("apply_fit_overrides_to_strata_opts");
        assert_eq!(applied.residency_mode, StrataResidencyMode::LowRamStream);
        assert_eq!(applied.max_context_len, 2048);
        let cap_3gib = 3 * 1_073_741_824u64;
        assert!(
            applied
                .memory_budget_bytes
                .is_some_and(|b| b <= cap_3gib && b > 0)
        );
        let prof = applied
            .device_profile
            .expect("device_profile must be populated");
        assert_eq!(
            Some(prof.memory.available_budget_bytes),
            applied.memory_budget_bytes
        );

        let bad_overrides = crate::backend::CliFitOverrides {
            memory_ceiling: Some("not_a_byte_size".to_owned()),
            ..crate::backend::CliFitOverrides::default()
        };
        match apply_fit_overrides_to_strata_opts(base, &bad_overrides) {
            Ok(unexpected) => panic!(
                "expected invalid byte size error, got {:?}",
                unexpected.memory_budget_bytes
            ),
            Err(err) => {
                let msg = err.to_string();
                assert!(
                    msg.contains("not_a_byte_size"),
                    "expected error mentioning invalid byte size input, got: {msg}"
                );
            }
        }
    }

    #[test]
    fn test_strata_bench_pp_tg_sweep_runs_without_gguf_qwen4exp_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        flm_model::strata::write_synthetic_strata_pack(
            dir.path(),
            flm_model::strata::SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 19,
                nvfp4_ple: false,
            },
        )
        .expect("write synthetic strata pack");
        assert!(is_strata_pack(dir.path()));

        let llama_bench = super::super::bench::LlamaBenchFlags {
            pp: Some("12".to_owned()),
            tg: Some("3".to_owned()),
            output: Some("json".to_owned()),
            ..super::super::bench::LlamaBenchFlags::default()
        };
        let sweep = resolve_strata_bench_sweep(&llama_bench, 16).expect("resolve --pp 12 --tg 3");
        assert_eq!(sweep.n_pp, Some(12));
        assert_eq!(sweep.n_tg, 3);
        assert!(sweep.output_json);

        let bench_opts = BenchOptions {
            model_dir: dir.path(),
            arch: None,
            tokens: 16,
            warmup_tokens: 0,
            profile_tokens: 0,
            drop_page_cache: false,
            prompt: Some("hello"),
            json_output: false,
            baseline_path: None,
            output_markdown: None,
            generate_baseline: None,
            community_json: None,
            backend: BackendKind::Cpu,
            no_prerouter: false,
            slots: None,
            cold_cache: false,
            stream_mode: None,
            prefill_ondemand: false,
        };
        let report = execute_strata_bench_report(&bench_opts, sweep).expect("strata pp/tg report");
        assert_eq!(report.prompt_tokens, 12);
        assert_eq!(report.generated_tokens, 3);
        assert!(report.pp_tok_s > 0.0);
        assert!(report.tg_tok_s > 0.0);
        run_strata_bench_with_sweep(&bench_opts, &llama_bench)
            .expect("run_strata_bench_with_sweep");
    }
}
