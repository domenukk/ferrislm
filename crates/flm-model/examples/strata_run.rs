//! Standalone `StrataEngine` live inference, low-RAM mobile streaming verification, per-stage
//! profiler, and `pp`/`tg` throughput benchmark runner (`Edge0-145B`, `Edge0-120B`, `L189.A`).
//!
//! Usage examples:
//! ```text
//! cargo run --release -p flm-engine --example strata_run -- \
//!   --model models/edge0-145b --prompt "What is the capital of France? Answer in one sentence." \
//!   --no-thinking --greedy --max-tokens 64 --profile
//!
//! cargo run --release -p flm-engine --example strata_run -- \
//!   --model models/edge0-145b --suite --json-out /tmp/edge0_145b_bench/desktop_results.json
//!
//! cargo run --release -p flm-engine --example strata_run -- \
//!   --model models/edge0-145b --mode low-ram --budget-mib 3584 --du q4 \
//!   --prompt "What is the capital of France? Answer in one sentence." --no-thinking --greedy
//! ```

use std::{
    io::Write as _,
    path::{Path, PathBuf},
    sync::Arc,
};

use flm_common::{
    Error, Result,
    memory_budget::{MIB_BYTES, StrataDuChoice, StrataResidencyMode},
};
use flm_model::strata::{
    StrataChatMessage, StrataGpuPolicy, StrataReasoningEffort, StrataStageProfile,
    session::{
        StrataEngine, StrataGenerateOutput, StrataGenerateRequest, StrataLoadOptions,
        StrataProcessMemory, StrataSamplingParams, StrataStreamKind, sample_process_memory,
    },
};
use gpu_compute::device::ComputeDevice;
use serde::Serialize;

const NS_PER_MS: f64 = 1_000_000.0;
const BYTES_PER_MIB: f64 = 1_048_576.0;
const BYTES_PER_GIB: f64 = 1_073_741_824.0;
const BENCH_PP_LENGTHS: [usize; 3] = [32, 128, 512];
const BENCH_TG_LENGTHS: [usize; 2] = [32, 64];

fn u64_to_f64(val: u64) -> f64 {
    const TWO_POW_32: f64 = 4_294_967_296.0;
    let b = val.to_le_bytes();
    let lo = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let hi = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    f64::from(hi).mul_add(TWO_POW_32, f64::from(lo))
}

#[derive(Debug, Clone)]
struct CliArgs {
    model_dir: PathBuf,
    prompt: Option<String>,
    system: Option<String>,
    enable_thinking: bool,
    effort: StrataReasoningEffort,
    sampling: StrataSamplingParams,
    max_tokens: usize,
    max_context: usize,
    mode: StrataResidencyMode,
    du: StrataDuChoice,
    budget_mib: Option<u64>,
    gpu_mode: GpuArgMode,
    threads: Option<usize>,
    stage_profile: bool,
    run_suite: bool,
    run_bench_only: bool,
    json_out: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuArgMode {
    Auto,
    On,
    Off,
}

#[derive(Debug, Serialize)]
struct PromptRunRecord {
    label: String,
    enable_thinking: bool,
    prompt: String,
    thinking_text: String,
    content_text: String,
    stop_reason: String,
    prompt_tokens: usize,
    generated_tokens: usize,
    ttft_ms: f64,
    decode_ms: f64,
    pp_tok_s: f64,
    tg_tok_s: f64,
    ple_cache_hit_rate: f64,
    peak_memory: StrataProcessMemory,
    decode_profile: Option<StrataStageProfile>,
}

#[derive(Debug, Serialize)]
struct BenchRecord {
    pp_target: usize,
    pp_actual: usize,
    tg_target: usize,
    tg_actual: usize,
    ttft_ms: f64,
    decode_ms: f64,
    pp_tok_s: f64,
    tg_tok_s: f64,
    peak_vm_rss_mib: f64,
    rss_anon_mib: f64,
    rss_file_mib: f64,
}

#[derive(Debug, Serialize)]
struct SuiteReport {
    model_name: String,
    residency: String,
    du_format: String,
    expert_format: String,
    latent_dim: usize,
    context_len: usize,
    gpu_device: Option<String>,
    gpu_lm_head: bool,
    cpu_threads: usize,
    load_ms: f64,
    post_load_memory: StrataProcessMemory,
    prompts: Vec<PromptRunRecord>,
    benchmarks: Vec<BenchRecord>,
    peak_vm_rss_bytes: u64,
    peak_vm_hwm_bytes: u64,
    peak_rss_anon_bytes: u64,
    peak_rss_file_bytes: u64,
    peak_vm_swap_bytes: u64,
}

fn parse_args() -> Result<CliArgs> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = CliArgs {
        model_dir: PathBuf::from("models/edge0-145b"),
        prompt: None,
        system: None,
        enable_thinking: false,
        effort: StrataReasoningEffort::Medium,
        sampling: StrataSamplingParams::greedy(),
        max_tokens: 96,
        max_context: 0,
        mode: StrataResidencyMode::Auto,
        du: StrataDuChoice::Auto,
        budget_mib: None,
        gpu_mode: GpuArgMode::Auto,
        threads: None,
        stage_profile: false,
        run_suite: false,
        run_bench_only: false,
        json_out: None,
    };

    let mut i = 0usize;
    while let Some(arg_owned) = raw.get(i) {
        let arg = arg_owned.as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            raw.get(*idx)
                .cloned()
                .ok_or_else(|| Error::Config(format!("missing value for {flag}")))
        };
        match arg {
            "--model" => cfg.model_dir = PathBuf::from(next_val(&mut i, arg)?),
            "--prompt" => cfg.prompt = Some(next_val(&mut i, arg)?),
            "--system" => cfg.system = Some(next_val(&mut i, arg)?),
            "--thinking" => cfg.enable_thinking = true,
            "--no-thinking" => cfg.enable_thinking = false,
            "--effort" => {
                let v = next_val(&mut i, arg)?;
                cfg.effort = match v.as_str() {
                    "xhigh" => StrataReasoningEffort::XHigh,
                    "medium" => StrataReasoningEffort::Medium,
                    "low" => StrataReasoningEffort::Low,
                    _ => return Err(Error::Config(format!("unknown --effort '{v}'"))),
                };
            }
            "--greedy" => cfg.sampling = StrataSamplingParams::greedy(),
            "--temp" => {
                cfg.sampling.temperature = next_val(&mut i, arg)?
                    .parse::<f32>()
                    .map_err(|e| Error::Config(format!("bad --temp: {e}")))?;
                if cfg.sampling.temperature > 0.0 && cfg.sampling.top_k == 1 {
                    cfg.sampling.top_k = 20;
                    cfg.sampling.top_p = 0.95;
                }
            }
            "--top-k" => {
                cfg.sampling.top_k = next_val(&mut i, arg)?
                    .parse::<usize>()
                    .map_err(|e| Error::Config(format!("bad --top-k: {e}")))?;
            }
            "--top-p" => {
                cfg.sampling.top_p = next_val(&mut i, arg)?
                    .parse::<f32>()
                    .map_err(|e| Error::Config(format!("bad --top-p: {e}")))?;
            }
            "--presence-penalty" => {
                cfg.sampling.presence_penalty = next_val(&mut i, arg)?
                    .parse::<f32>()
                    .map_err(|e| Error::Config(format!("bad --presence-penalty: {e}")))?;
            }
            "--seed" => {
                cfg.sampling.seed = next_val(&mut i, arg)?
                    .parse::<u64>()
                    .map_err(|e| Error::Config(format!("bad --seed: {e}")))?;
            }
            "--max-tokens" => {
                cfg.max_tokens = next_val(&mut i, arg)?
                    .parse::<usize>()
                    .map_err(|e| Error::Config(format!("bad --max-tokens: {e}")))?;
            }
            "--context" => {
                cfg.max_context = next_val(&mut i, arg)?
                    .parse::<usize>()
                    .map_err(|e| Error::Config(format!("bad --context: {e}")))?;
            }
            "--mode" => {
                let v = next_val(&mut i, arg)?;
                cfg.mode = match v.as_str() {
                    "auto" => StrataResidencyMode::Auto,
                    "resident" => StrataResidencyMode::ResidentFast,
                    "low-ram" | "lowram" | "stream" => StrataResidencyMode::LowRamStream,
                    _ => return Err(Error::Config(format!("unknown --mode '{v}'"))),
                };
            }
            "--du" => {
                let v = next_val(&mut i, arg)?;
                cfg.du = match v.as_str() {
                    "auto" => StrataDuChoice::Auto,
                    "q8" | "8" => StrataDuChoice::Q8,
                    "q4" | "4" => StrataDuChoice::Q4,
                    _ => return Err(Error::Config(format!("unknown --du '{v}'"))),
                };
            }
            "--budget-mib" => {
                cfg.budget_mib = Some(
                    next_val(&mut i, arg)?
                        .parse::<u64>()
                        .map_err(|e| Error::Config(format!("bad --budget-mib: {e}")))?,
                );
            }
            "--gpu" => {
                let v = next_val(&mut i, arg)?;
                cfg.gpu_mode = match v.as_str() {
                    "auto" => GpuArgMode::Auto,
                    "on" | "force" => GpuArgMode::On,
                    "off" | "cpu" => GpuArgMode::Off,
                    _ => return Err(Error::Config(format!("unknown --gpu '{v}'"))),
                };
            }
            "--threads" => {
                cfg.threads = Some(
                    next_val(&mut i, arg)?
                        .parse::<usize>()
                        .map_err(|e| Error::Config(format!("bad --threads: {e}")))?,
                );
            }
            "--profile" => cfg.stage_profile = true,
            "--suite" => cfg.run_suite = true,
            "--bench-only" => cfg.run_bench_only = true,
            "--json-out" => cfg.json_out = Some(PathBuf::from(next_val(&mut i, arg)?)),
            other => return Err(Error::Config(format!("unknown flag '{other}'"))),
        }
        i += 1;
    }
    Ok(cfg)
}

fn try_open_vulkan_gpu(
    mode: GpuArgMode,
) -> Result<(Option<Arc<dyn ComputeDevice>>, StrataGpuPolicy)> {
    if mode == GpuArgMode::Off {
        return Ok((None, StrataGpuPolicy::Disabled));
    }
    #[cfg(feature = "vulkan")]
    {
        match gpu_compute::vulkan::Context::new() {
            Ok(ctx) => {
                let dev: Arc<dyn ComputeDevice> = Arc::new(ctx);
                let policy = if mode == GpuArgMode::On {
                    StrataGpuPolicy::ForceLmHead
                } else {
                    StrataGpuPolicy::Auto
                };
                return Ok((Some(dev), policy));
            }
            Err(err) if mode == GpuArgMode::On => {
                return Err(Error::Compute(format!(
                    "--gpu on requested but Vulkan hardware open failed: {err}"
                )));
            }
            Err(err) => {
                writeln!(
                    std::io::stderr(),
                    "[strata] Vulkan hardware GPU unavailable ({err}); using parallel CPU SIMD"
                )
                .map_err(Error::Io)?;
            }
        }
    }
    Ok((None, StrataGpuPolicy::Disabled))
}

fn print_stage_profile(label: &str, p: &StrataStageProfile) -> Result<()> {
    if p.tokens == 0 {
        return Ok(());
    }
    let inv = 1.0 / (u64_to_f64(p.tokens) * NS_PER_MS);
    let stages = [
        ("embed", p.embed_ns),
        ("ple_gather", p.ple_gather_ns),
        ("ple_block", p.ple_block_ns),
        ("hc_read_write", p.hc_ns),
        ("gdn_36L", p.gdn_ns),
        ("qsa_12L", p.qsa_ns),
        ("moe_router", p.router_ns),
        ("latent_D", p.latent_d_ns),
        ("latent_A_exp", p.latent_a_ns),
        ("latent_U", p.latent_u_ns),
        ("shared_exp", p.shared_exp_ns),
        ("lm_head", p.lm_head_ns),
    ];
    let sum_ns: u64 = stages.iter().map(|&(_, v)| v).sum();
    let per_tok_ms = u64_to_f64(sum_ns) * inv;
    let mut err_out = std::io::stderr();
    writeln!(
        err_out,
        "[strata] {label} profile ({} tokens, {per_tok_ms:.2} ms/tok):",
        p.tokens
    )
    .map_err(Error::Io)?;
    for (name, ns) in stages {
        let ms = u64_to_f64(ns) * inv;
        let pct = if sum_ns > 0 {
            100.0 * u64_to_f64(ns) / u64_to_f64(sum_ns)
        } else {
            0.0
        };
        writeln!(err_out, "  {name:<15} {ms:8.2} ms/tok  ({pct:5.1}%)").map_err(Error::Io)?;
    }
    Ok(())
}

fn run_chat_case(
    engine: &StrataEngine,
    label: &str,
    system: Option<&str>,
    prompt: &str,
    enable_thinking: bool,
    effort: StrataReasoningEffort,
    req: StrataGenerateRequest,
) -> Result<PromptRunRecord> {
    let mut sess = engine.new_session()?;
    let mut msgs = Vec::new();
    if let Some(sys) = system {
        msgs.push(StrataChatMessage::system(sys));
    }
    msgs.push(StrataChatMessage::user(prompt));

    let mut err_out = std::io::stderr();
    writeln!(
        err_out,
        "\n=== [{label}] thinking={enable_thinking} effort={effort:?} max_tokens={} ===",
        req.max_new_tokens
    )
    .map_err(Error::Io)?;
    writeln!(err_out, "Prompt: {prompt}").map_err(Error::Io)?;
    let mut prev_kind: Option<StrataStreamKind> = None;
    let mut stream_io_err: Option<std::io::Error> = None;
    let out: StrataGenerateOutput =
        sess.generate_chat(&msgs, enable_thinking, effort, req, |kind, piece| {
            let step_res: std::io::Result<()> = (|| {
                if prev_kind != Some(kind) {
                    match kind {
                        StrataStreamKind::Thinking => write!(std::io::stderr(), "[thinking] ")?,
                        StrataStreamKind::Content => {
                            if prev_kind == Some(StrataStreamKind::Thinking) {
                                writeln!(std::io::stderr(), "\n[/thinking]")?;
                            }
                        }
                    }
                    prev_kind = Some(kind);
                }
                match kind {
                    StrataStreamKind::Thinking => {
                        let mut stderr = std::io::stderr();
                        write!(stderr, "{piece}")?;
                        stderr.flush()?;
                    }
                    StrataStreamKind::Content => {
                        let mut stdout = std::io::stdout();
                        write!(stdout, "{piece}")?;
                        stdout.flush()?;
                    }
                }
                Ok(())
            })();
            if let Err(io_err) = step_res {
                stream_io_err = Some(io_err);
                return false;
            }
            true
        })?;
    if let Some(io_err) = stream_io_err {
        return Err(Error::Io(io_err));
    }
    writeln!(std::io::stdout()).map_err(Error::Io)?;
    writeln!(
        std::io::stderr(),
        "[stats] prompt={} tok, gen={} tok, stop={:?}, TTFT={:.1} ms ({:.2} pp tok/s), decode={:.1} ms ({:.2} tg tok/s), PLE hit={:.1}%, VmRSS={:.2} GiB (HWM={:.2} GiB, Anon={:.2} GiB, File={:.2} GiB, Swap={:.2} GiB)",
        out.prompt_tokens,
        out.generated_tokens,
        out.stop_reason,
        out.ttft_ms,
        out.pp_tok_s,
        out.decode_ms,
        out.tg_tok_s,
        out.ple_cache_hit_rate * 100.0,
        u64_to_f64(out.peak_memory.vm_rss_bytes) / BYTES_PER_GIB,
        u64_to_f64(out.peak_memory.vm_hwm_bytes) / BYTES_PER_GIB,
        u64_to_f64(out.peak_memory.rss_anon_bytes) / BYTES_PER_GIB,
        u64_to_f64(out.peak_memory.rss_file_bytes) / BYTES_PER_GIB,
        u64_to_f64(out.peak_memory.vm_swap_bytes) / BYTES_PER_GIB,
    )
    .map_err(Error::Io)?;
    if let Some(ref pp) = out.prefill_profile {
        print_stage_profile("prefill", pp)?;
    }
    if let Some(ref dp) = out.decode_profile {
        print_stage_profile("decode", dp)?;
    }
    Ok(PromptRunRecord {
        label: label.to_owned(),
        enable_thinking,
        prompt: prompt.to_owned(),
        thinking_text: out.thinking_text,
        content_text: out.content_text,
        stop_reason: format!("{:?}", out.stop_reason),
        prompt_tokens: out.prompt_tokens,
        generated_tokens: out.generated_tokens,
        ttft_ms: out.ttft_ms,
        decode_ms: out.decode_ms,
        pp_tok_s: out.pp_tok_s,
        tg_tok_s: out.tg_tok_s,
        ple_cache_hit_rate: out.ple_cache_hit_rate,
        peak_memory: out.peak_memory,
        decode_profile: out.decode_profile,
    })
}

fn build_exact_length_prompt(engine: &StrataEngine, target_len: usize) -> Result<Vec<u32>> {
    let seed_text = "In distributed systems engineering, low-latency memory hierarchies combine register tiling, cache-aware blocking, vectorized dot products, and asynchronous storage prefetching to sustain high throughput across heterogeneous processors. ";
    let mut text = String::new();
    while text.len() < target_len * 8 {
        text.push_str(seed_text);
    }
    let mut ids = engine.tokenizer().encode(&text)?;
    while ids.len() < target_len {
        let extra = ids.clone();
        ids.extend_from_slice(&extra);
    }
    ids.truncate(target_len);
    Ok(ids)
}

fn run_bench_matrix(engine: &StrataEngine, stage_profile: bool) -> Result<Vec<BenchRecord>> {
    let mut records = Vec::new();
    for &pp in &BENCH_PP_LENGTHS {
        let prompt_ids = build_exact_length_prompt(engine, pp)?;
        let tg = if pp == 32 {
            BENCH_TG_LENGTHS[0]
        } else if pp == 128 {
            BENCH_TG_LENGTHS[1]
        } else {
            BENCH_TG_LENGTHS[0]
        };
        let mut sess = engine.new_session()?;
        let req = StrataGenerateRequest {
            max_new_tokens: tg,
            sampling: StrataSamplingParams::greedy(),
            starts_in_thinking: false,
            collect_stage_profile: stage_profile && pp == 32,
        };
        let out = sess.generate_tokens(&prompt_ids, &req, |_k, _s| true)?;
        writeln!(
            std::io::stderr(),
            "[bench] pp={:4} tg={:3} | TTFT={:8.1} ms | pp={:7.2} tok/s | tg={:6.2} tok/s | VmRSS={:7.1} MiB (Anon={:6.1} MiB, File={:7.1} MiB)",
            out.prompt_tokens,
            out.generated_tokens,
            out.ttft_ms,
            out.pp_tok_s,
            out.tg_tok_s,
            u64_to_f64(out.peak_memory.vm_rss_bytes) / BYTES_PER_MIB,
            u64_to_f64(out.peak_memory.rss_anon_bytes) / BYTES_PER_MIB,
            u64_to_f64(out.peak_memory.rss_file_bytes) / BYTES_PER_MIB,
        )
        .map_err(Error::Io)?;
        if let Some(ref dp) = out.decode_profile {
            print_stage_profile("bench_decode", dp)?;
        }
        records.push(BenchRecord {
            pp_target: pp,
            pp_actual: out.prompt_tokens,
            tg_target: tg,
            tg_actual: out.generated_tokens,
            ttft_ms: out.ttft_ms,
            decode_ms: out.decode_ms,
            pp_tok_s: out.pp_tok_s,
            tg_tok_s: out.tg_tok_s,
            peak_vm_rss_mib: u64_to_f64(out.peak_memory.vm_rss_bytes) / BYTES_PER_MIB,
            rss_anon_mib: u64_to_f64(out.peak_memory.rss_anon_bytes) / BYTES_PER_MIB,
            rss_file_mib: u64_to_f64(out.peak_memory.rss_file_bytes) / BYTES_PER_MIB,
        });
    }
    Ok(records)
}

fn write_json_report(path: &Path, report: &SuiteReport) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(Error::Io)?;
    }
    let bytes = serde_json::to_vec_pretty(report)
        .map_err(|e| Error::Config(format!("failed serializing report JSON: {e}")))?;
    std::fs::write(path, bytes).map_err(Error::Io)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    if let Some(n_threads) = args.threads {
        let _pool = flm_common::reconfigure_global_cpu_thread_pool(n_threads);
    }
    let cpu_threads = flm_common::parallelism::CpuThreadPool::global_num_threads();

    let (gpu_device, gpu_policy) = try_open_vulkan_gpu(args.gpu_mode)?;
    let gpu_name = gpu_device.as_ref().map(|d| d.name().to_owned());

    let engine = StrataEngine::load(
        &args.model_dir,
        StrataLoadOptions {
            residency_mode: args.mode,
            du_choice: args.du,
            max_context_len: args.max_context,
            memory_budget_bytes: args.budget_mib.map(|m| m * MIB_BYTES),
            device_profile: None,
            gpu_device,
            gpu_policy,
        },
    )?;

    let post_load_mem = sample_process_memory();
    let plan = engine.fit_plan();
    let gpu_lm_head = engine
        .model()
        .gpu()
        .is_some_and(flm_model::strata::StrataGpuAccel::has_gpu_lm_head);
    writeln!(
        std::io::stderr(),
        "[strata] loaded '{}' in {:.1} ms | residency={:?} | du={} | experts={:?} (ELL={}) | ctx={} | threads={} | gpu={:?} (lm_head_vram={}) | VmRSS={:.2} GiB (Anon={:.2} GiB)",
        engine.model().model_json().model_name,
        engine.load_elapsed_ms(),
        plan.residency,
        if plan.use_q4_latent_dense {
            "Q4_0"
        } else {
            "Q8_0"
        },
        engine.expert_format(),
        engine.model().latent_dim(),
        plan.context_len,
        cpu_threads,
        gpu_name,
        gpu_lm_head,
        u64_to_f64(post_load_mem.vm_rss_bytes) / BYTES_PER_GIB,
        u64_to_f64(post_load_mem.rss_anon_bytes) / BYTES_PER_GIB,
    )
    .map_err(Error::Io)?;

    let mut prompt_records = Vec::new();
    let mut bench_records = Vec::new();

    if args.run_suite {
        prompt_records.push(run_chat_case(
            &engine,
            "factual_no_thinking",
            None,
            "What is the capital of France? Answer in one sentence.",
            false,
            StrataReasoningEffort::Medium,
            StrataGenerateRequest {
                max_new_tokens: 64,
                sampling: StrataSamplingParams::greedy(),
                starts_in_thinking: false,
                collect_stage_profile: args.stage_profile,
            },
        )?);
        prompt_records.push(run_chat_case(
            &engine,
            "math_thinking",
            None,
            "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?",
            true,
            StrataReasoningEffort::Low,
            StrataGenerateRequest {
                max_new_tokens: 320,
                sampling: StrataSamplingParams::greedy(),
                starts_in_thinking: true,
                collect_stage_profile: false,
            },
        )?);
        prompt_records.push(run_chat_case(
            &engine,
            "coding_rust",
            None,
            "Write a concise, idiomatic Rust function binary_search(slice: &[i32], target: i32) -> Option<usize>. Return only the code block.",
            false,
            StrataReasoningEffort::Medium,
            StrataGenerateRequest {
                max_new_tokens: 256,
                sampling: StrataSamplingParams::greedy(),
                starts_in_thinking: false,
                collect_stage_profile: false,
            },
        )?);
        bench_records = run_bench_matrix(&engine, args.stage_profile)?;
    } else if args.run_bench_only {
        bench_records = run_bench_matrix(&engine, args.stage_profile)?;
    } else {
        let prompt = args
            .prompt
            .as_deref()
            .unwrap_or("What is the capital of France? Answer in one sentence.");
        prompt_records.push(run_chat_case(
            &engine,
            "single_prompt",
            args.system.as_deref(),
            prompt,
            args.enable_thinking,
            args.effort,
            StrataGenerateRequest {
                max_new_tokens: args.max_tokens,
                sampling: args.sampling,
                starts_in_thinking: args.enable_thinking,
                collect_stage_profile: args.stage_profile,
            },
        )?);
    }

    let final_mem = sample_process_memory();
    let mut max_rss = post_load_mem.vm_rss_bytes.max(final_mem.vm_rss_bytes);
    let mut max_hwm = post_load_mem.vm_hwm_bytes.max(final_mem.vm_hwm_bytes);
    let mut max_anon = post_load_mem.rss_anon_bytes.max(final_mem.rss_anon_bytes);
    let mut max_file = post_load_mem.rss_file_bytes.max(final_mem.rss_file_bytes);
    let mut max_swap = post_load_mem.vm_swap_bytes.max(final_mem.vm_swap_bytes);
    for r in &prompt_records {
        max_rss = max_rss.max(r.peak_memory.vm_rss_bytes);
        max_hwm = max_hwm.max(r.peak_memory.vm_hwm_bytes);
        max_anon = max_anon.max(r.peak_memory.rss_anon_bytes);
        max_file = max_file.max(r.peak_memory.rss_file_bytes);
        max_swap = max_swap.max(r.peak_memory.vm_swap_bytes);
    }

    let report = SuiteReport {
        model_name: engine.model().model_json().model_name.clone(),
        residency: format!("{:?}", plan.residency),
        du_format: if plan.use_q4_latent_dense {
            "Q4_0".to_owned()
        } else {
            "Q8_0".to_owned()
        },
        expert_format: format!("{:?}", engine.expert_format()),
        latent_dim: engine.model().latent_dim(),
        context_len: plan.context_len,
        gpu_device: gpu_name,
        gpu_lm_head,
        cpu_threads,
        load_ms: engine.load_elapsed_ms(),
        post_load_memory: post_load_mem,
        prompts: prompt_records,
        benchmarks: bench_records,
        peak_vm_rss_bytes: max_rss,
        peak_vm_hwm_bytes: max_hwm,
        peak_rss_anon_bytes: max_anon,
        peak_rss_file_bytes: max_file,
        peak_vm_swap_bytes: max_swap,
    };

    if let Some(ref out_path) = args.json_out {
        write_json_report(out_path, &report)?;
        writeln!(
            std::io::stderr(),
            "[strata] wrote JSON report to {}",
            out_path.display()
        )
        .map_err(Error::Io)?;
    }
    Ok(())
}
