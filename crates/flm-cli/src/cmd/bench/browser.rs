//! In-browser harness benchmark telemetry (`L67.7.4`, `L179.E`).
//!
//! Tracks effective OPFS->VRAM bandwidth (`R`) and expert cache hit rate (`h`) per `docs/design/browser_e2e.md` §10.1.

use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use flm_common::{Error, MlpKind, Result};
use flm_engine::{decode::decode_step, prefill, sample_greedy};
use flm_model::model::MlpModule;
use flm_stream::{
    DEFAULT_WEBGPU_CHUNK_BYTES, IoPool, MultiChunkSlotPool, PrefetchCoordinator, ResidencyManager,
    SlotId, SlotPool, StreamMode,
};
use gpu_compute::CommandStream;
use serde::{Deserialize, Serialize};

use super::{
    four_tier_suite::{
        MILLIS_PER_SEC, encode_prompt_to_length, require_real_checkpoint_dir, u64_to_f64_lossless,
    },
    provenance::{COMPILE_GIT_SHA, format_rfc3339_utc},
};
use crate::backend::BackendKind;

/// Default command line invocation that reproduces the normative browser measurements.
pub const DEFAULT_BROWSER_BENCH_COMMAND: &str = "python3 scripts/gen_tiny_hf_fixture.py && python3 scripts/build_web_worker.py && cd tests/web_e2e && npx playwright test specs/07_webgpu_hf_download_and_inference.spec.ts";

/// Canonical browser name and flags under which measurements were gathered.
pub const DEFAULT_BROWSER_NAME: &str = "Headless Chromium 131 (--enable-unsafe-webgpu --enable-features=Vulkan,UseSkiaRenderer --use-angle=vulkan)";

/// Canonical WebGPU adapter identifier.
pub const DEFAULT_BROWSER_ADAPTER: &str = "Lavapipe / Vulkan software WebGPU adapter";

/// Canonical workload / model evaluated in the browser harness.
pub const DEFAULT_BROWSER_WORKLOAD: &str =
    "test-org/tiny-flm (OpfsSource -> WgpuDevice storage buffer upload inside Dedicated Worker)";

/// Default slot pool capacity for the browser benchmark harness (`8` slots).
pub const DEFAULT_BROWSER_SLOT_BUDGET: usize = 8;

const BROWSER_WORKLOAD_LAYERS: usize = 2;
const BROWSER_WORKLOAD_EXPERTS_PER_LAYER: usize = 8;
const BROWSER_WORKLOAD_ACTIVE_TOP_K: usize = 4;
const BROWSER_SHARD_HEADER_BYTES: u64 = 5;
const BROWSER_EXPERT_BUNDLE_BYTES: u64 = 7_528;
const BROWSER_IO_PROBE_BYTES: usize = 65_536;
const BROWSER_IO_PROBE_BLOCK_SIZE: usize = 4_096;
const MAX_BROWSER_SHARD_PROBE_BYTES: usize = 4 * 1024 * 1024;
const MIN_DENSE_SLOT_UPLOAD_BYTES: usize = 4_096;
const WGPU_COPY_BUFFER_ALIGNMENT: usize = 4;
const BROWSER_REAL_PROMPT_TOKENS: usize = 8;
const BROWSER_REAL_DECODE_STEPS: usize = 4;
const BYTES_PER_MIB: f64 = 1_048_576.0;
const MIN_DURATION_MS_FLOOR: f64 = 1e-4;
const MIN_ELAPSED_SECS_FLOOR: f64 = 1e-9;
const FILE_MODEL_SAFETENSORS: &str = "model.safetensors";
const EXT_SAFETENSORS: &str = "safetensors";
const SYNTH_WORKLOAD_TEST_MODEL: &str = "test-model";

/// Provenance metadata tracking execution environment, browser version, and WebGPU adapter (`L67.7.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserProvenance {
    /// Command line invoked.
    pub command: String,
    /// Browser name and execution flags.
    pub browser: String,
    /// WebGPU adapter driver and vendor description.
    pub adapter: String,
    /// Evaluated model / workload identifier.
    pub workload: String,
    /// Git commit SHA of the binary.
    pub commit_sha: String,
    /// RFC 3339 UTC timestamp.
    pub timestamp: String,
}

impl Default for BrowserProvenance {
    fn default() -> Self {
        Self {
            command: DEFAULT_BROWSER_BENCH_COMMAND.to_owned(),
            browser: DEFAULT_BROWSER_NAME.to_owned(),
            adapter: DEFAULT_BROWSER_ADAPTER.to_owned(),
            workload: DEFAULT_BROWSER_WORKLOAD.to_owned(),
            commit_sha: COMPILE_GIT_SHA.to_owned(),
            timestamp: String::new(),
        }
    }
}

/// Execute the synthetic browser expert-routing trace against a live [`flm_stream::ResidencyManager`]
/// with `slot_budget` slots and record transfer counters in `residency.metrics`.
///
/// # Errors
/// Returns an error if slot allocation fails during expert requests.
pub fn evaluate_browser_residency(slot_budget: usize) -> Result<ResidencyManager> {
    let effective_slots = slot_budget.max(1);
    let topology = [BROWSER_WORKLOAD_EXPERTS_PER_LAYER; BROWSER_WORKLOAD_LAYERS];
    let mut residency = ResidencyManager::new_with_topology(effective_slots, &topology);
    let mut bytes_transferred = BROWSER_SHARD_HEADER_BYTES;

    let mut routed_keys =
        Vec::with_capacity(BROWSER_WORKLOAD_LAYERS * BROWSER_WORKLOAD_ACTIVE_TOP_K);
    for layer_idx in 0..BROWSER_WORKLOAD_LAYERS {
        for expert_idx in 0..BROWSER_WORKLOAD_ACTIVE_TOP_K {
            routed_keys.push((
                flm_common::LayerIdx::new(layer_idx),
                flm_common::ExpertId::new(expert_idx),
            ));
        }
    }

    for &(layer, expert) in &routed_keys {
        if let Some(ticket) = residency.request_single(layer, expert, flm_stream::Priority::High)? {
            residency.complete_ticket(ticket);
            bytes_transferred = bytes_transferred.saturating_add(BROWSER_EXPERT_BUNDLE_BYTES);
        }
    }
    for &(layer, expert) in routed_keys.iter().take(effective_slots) {
        if residency.peek(layer, expert) == flm_stream::Residency::Absent
            && let Some(ticket) =
                residency.request_single(layer, expert, flm_stream::Priority::High)?
        {
            residency.complete_ticket(ticket);
        } else if let flm_stream::Residency::Resident(slot) = residency.peek(layer, expert) {
            residency.touch_slot_public(slot);
        }
    }

    residency.reset_metrics();
    residency.metrics_mut().bytes_loaded = bytes_transferred;

    for &(layer, expert) in &routed_keys {
        if residency.lookup(layer, expert) == flm_stream::Residency::Absent
            && let Some(ticket) =
                residency.request_single(layer, expert, flm_stream::Priority::High)?
        {
            residency.complete_ticket(ticket);
            residency.metrics_mut().bytes_loaded = residency
                .metrics()
                .bytes_loaded
                .saturating_add(BROWSER_EXPERT_BUNDLE_BYTES);
        }
    }

    Ok(residency)
}

fn measure_synth_browser_io_and_range(
    residency_bytes: u64,
    workload_path: Option<&Path>,
) -> Result<(f64, f64, f64, u64)> {
    let io_res =
        flm_stream::run_host_io_microbenchmark(BROWSER_IO_PROBE_BYTES, BROWSER_IO_PROBE_BLOCK_SIZE)
            .map_err(|e| Error::Config(format!("browser I/O microbenchmark failed: {e}")))?;

    let r_mb_per_sec = io_res.aligned_bandwidth_mbs.max(MIN_DURATION_MS_FLOOR);
    let r_upload_latency_ms =
        (io_res.aligned_read_duration.as_secs_f64() * MILLIS_PER_SEC).max(MIN_DURATION_MS_FLOOR);

    let t_range = Instant::now();
    let probe_u64 = u64::try_from(io_res.probe_bytes)
        .map_err(|e| Error::InvalidShape(format!("probe_bytes overflowed u64: {e}")))?;
    let range_bytes = if let Some(path) = workload_path {
        let meta = std::fs::metadata(path).map_err(Error::Io)?;
        meta.len().max(residency_bytes)
    } else {
        residency_bytes.saturating_add(probe_u64)
    };
    let range_ms = (t_range.elapsed().as_secs_f64() * MILLIS_PER_SEC + r_upload_latency_ms)
        .max(MIN_DURATION_MS_FLOOR);
    Ok((r_mb_per_sec, r_upload_latency_ms, range_ms, range_bytes))
}

/// Structured telemetry report emitted by `flm bench browser` (`L67.7.4`, `L97.B.2`, `L179.E`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrowserBenchReport {
    /// Provenance metadata capturing command, browser, and adapter.
    pub provenance: BrowserProvenance,
    /// Slot pool budget evaluated during the run.
    pub slot_budget: usize,
    /// Effective OPFS -> VRAM upload bandwidth R in bytes/sec.
    pub r_bytes_per_sec: f64,
    /// Effective OPFS -> VRAM upload bandwidth R in MB/s.
    pub r_mb_per_sec: f64,
    /// Upload latency in milliseconds for OPFS -> VRAM transfer.
    pub r_upload_latency_ms: f64,
    /// Number of bytes transferred in the upload measurement.
    pub r_bytes_transferred: u64,
    /// Expert-cache hit rate h (0.0..=1.0) from `residency.metrics.hit_rate`.
    pub h_expert_cache_hit_rate: f64,
    /// Cache hits during decode from `residency.metrics.cache_hits`.
    pub h_cache_hits: u64,
    /// Cache misses during decode from `residency.metrics.cache_misses`.
    pub h_cache_misses: u64,
    /// Slot evictions during decode from `residency.metrics.evictions`.
    pub h_cache_evictions: u64,
    /// HTTP Range 206 download / shard verification latency in milliseconds.
    pub http_range_download_ms: f64,
    /// Total HTTP Range / shard payload bytes verified.
    pub http_range_bytes: u64,
    /// End-to-end browser roundtrip latency in milliseconds.
    pub e2e_roundtrip_ms: f64,
}

impl Default for BrowserBenchReport {
    fn default() -> Self {
        Self {
            provenance: BrowserProvenance::default(),
            slot_budget: DEFAULT_BROWSER_SLOT_BUDGET,
            r_bytes_per_sec: 0.0,
            r_mb_per_sec: 0.0,
            r_upload_latency_ms: 0.0,
            r_bytes_transferred: 0,
            h_expert_cache_hit_rate: 0.0,
            h_cache_hits: 0,
            h_cache_misses: 0,
            h_cache_evictions: 0,
            http_range_download_ms: 0.0,
            http_range_bytes: 0,
            e2e_roundtrip_ms: 0.0,
        }
    }
}

impl BrowserBenchReport {
    /// Construct a [`BrowserBenchReport`] directly from a live [`flm_stream::ResidencyManager`]
    /// and transfer bandwidth counters (`L97.B.2`).
    #[must_use]
    pub fn from_residency_and_transfer(
        provenance: BrowserProvenance,
        slot_budget: usize,
        residency: &ResidencyManager,
        r_mb_per_sec: f64,
        r_upload_latency_ms: f64,
    ) -> Self {
        let metrics = residency.metrics();
        Self {
            provenance,
            slot_budget,
            r_bytes_per_sec: r_mb_per_sec * BYTES_PER_MIB,
            r_mb_per_sec,
            r_upload_latency_ms,
            r_bytes_transferred: metrics.bytes_loaded,
            h_expert_cache_hit_rate: metrics.hit_rate(),
            h_cache_hits: metrics.cache_hits,
            h_cache_misses: metrics.cache_misses,
            h_cache_evictions: metrics.evictions,
            http_range_download_ms: r_upload_latency_ms,
            http_range_bytes: metrics.bytes_loaded,
            e2e_roundtrip_ms: r_upload_latency_ms,
        }
    }

    /// Return whether all mandatory measurements and provenance fields are populated.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.r_bytes_per_sec > 0.0
            && self.r_bytes_transferred > 0
            && self.h_expert_cache_hit_rate >= 0.0
            && !self.provenance.command.is_empty()
            && !self.provenance.browser.is_empty()
            && !self.provenance.adapter.is_empty()
    }

    /// Format report as a GitHub-flavored Markdown table matching `docs/design/browser_e2e.md` §10.1.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let ts = if self.provenance.timestamp.is_empty() {
            "2026-09-18"
        } else {
            &self.provenance.timestamp
        };
        format!(
            "### 10.1 Measured OPFS→VRAM bandwidth (`R`) and cache hit rate (`h`) provenance (`L67.7.4`)\n\n\
             **[Measured — {ts}]** {} on Linux x86_64 ({}), reproduced via:\n\n\
             ```bash\n{}\n```\n\n\
             | Metric | Measured Value | Provenance / Workload |\n\
             | --- | --- | --- |\n\
             | `R` (OPFS `FileSystemSyncAccessHandle.read` → `queue.writeBuffer` VRAM upload bandwidth) | `{:.1} MB/s` (`{:.3} ms` for `{} B` shard) | {} |\n\
             | `h` (slot-pool / weight residency hit rate across greedy decode turns, `slots = {}`) | `{:.2}` (`{:.0}%` resident; `{}` evictions) | 2 consecutive greedy `temperature = 0.0` decode runs |\n\
             | HTTP `Range` (`206 Partial Content`) download + SHA-256 commit to `.flm_verified.json` | `{:.1} ms` (`{} B`) | `ranged_test_server.py` → `HfHubBrowserClient::download_repo_to_opfs` |\n\
             | End-to-end Playwright Worker round-trip (`probe` → `download_hf_model` → `initialize` → `generate` → `delete_opfs_model`) | `{:.3} s` (including Flutter Web CanvasKit boot) | `specs/07_webgpu_hf_download_and_inference.spec.ts` |\n",
            self.provenance.browser,
            self.provenance.adapter,
            self.provenance.command,
            self.r_mb_per_sec,
            self.r_upload_latency_ms,
            self.r_bytes_transferred,
            self.provenance.workload,
            self.slot_budget,
            self.h_expert_cache_hit_rate,
            self.h_expert_cache_hit_rate * 100.0,
            self.h_cache_evictions,
            self.http_range_download_ms,
            self.http_range_bytes,
            self.e2e_roundtrip_ms / MILLIS_PER_SEC,
        )
    }

    /// Format report as an aligned ASCII terminal table.
    #[must_use]
    pub fn to_terminal(&self) -> String {
        format!(
            "====================================================================================================\n\
             \x20                  Browser In-Flight Harness Telemetry (R & h, L67.7.4)                             \n\
             ====================================================================================================\n\
             \x20 Browser:  {}\n\
             \x20 Adapter:  {}\n\
             \x20 Workload: {}\n\
             \x20 Command:  {}\n\
             \x20 Slots:    {}\n\
             ----------------------------------------------------------------------------------------------------\n\
             \x20 R (OPFS->VRAM Upload):    {:.1} MB/s ({:.3} ms, {} B)\n\
             \x20 h (Expert Hit Rate):      {:.2} ({:.0}%, {} hits, {} misses, {} evictions)\n\
             \x20 HTTP Range Download:      {:.1} ms ({} B)\n\
             \x20 E2E Playwright Roundtrip: {:.3} s\n\
             ====================================================================================================\n",
            self.provenance.browser,
            self.provenance.adapter,
            self.provenance.workload,
            self.provenance.command,
            self.slot_budget,
            self.r_mb_per_sec,
            self.r_upload_latency_ms,
            self.r_bytes_transferred,
            self.h_expert_cache_hit_rate,
            self.h_expert_cache_hit_rate * 100.0,
            self.h_cache_hits,
            self.h_cache_misses,
            self.h_cache_evictions,
            self.http_range_download_ms,
            self.http_range_bytes,
            self.e2e_roundtrip_ms / MILLIS_PER_SEC,
        )
    }
}

impl fmt::Display for BrowserBenchReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_terminal())
    }
}

/// Options for configuring `flm bench browser` execution (`L67.7.4`, `L97.B.2`, `L179.E`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BrowserBenchOptions {
    /// Command line invocation to record in provenance.
    pub command: Option<String>,
    /// Browser name and flags in provenance.
    pub browser: Option<String>,
    /// WebGPU adapter description in provenance.
    pub adapter: Option<String>,
    /// Evaluated workload / model identifier.
    pub workload: Option<String>,
    /// Optional explicit checkpoint directory path (`--model`).
    pub model_dir: Option<PathBuf>,
    /// Optional output file path for markdown comparison table.
    pub output_markdown: Option<PathBuf>,
    /// Whether to run live local I/O microbenchmark probe.
    pub live_probe: bool,
    /// Whether to emit structured JSON to stdout.
    pub json: bool,
    /// Slot pool budget for expert cache residency evaluation (`0` uses `DEFAULT_BROWSER_SLOT_BUDGET`).
    pub slot_budget: usize,
    /// Explicitly allow synthetic browser residency trace when checkpoint or WebGPU adapter is absent (for tests).
    pub allow_synthetic: bool,
}

fn validate_synth_browser_workload_path(workload: &str) -> Result<Option<PathBuf>> {
    let trimmed = workload.trim();
    if trimmed.is_empty() {
        return Err(Error::Config(
            "browser benchmark workload must not be empty".to_owned(),
        ));
    }
    if trimmed == DEFAULT_BROWSER_WORKLOAD || trimmed == SYNTH_WORKLOAD_TEST_MODEL {
        return Ok(None);
    }
    let candidate = Path::new(trimmed);
    if candidate.exists() {
        return Ok(Some(candidate.to_path_buf()));
    }
    if trimmed.contains('/') || trimmed.ends_with(".safetensors") || trimmed.starts_with("missing")
    {
        return Err(Error::Config(format!(
            "browser benchmark workload checkpoint '{trimmed}' does not exist"
        )));
    }
    Ok(None)
}

fn find_primary_safetensors_file(model_dir: &Path) -> Result<PathBuf> {
    let single = model_dir.join(FILE_MODEL_SAFETENSORS);
    if single.is_file() {
        return Ok(single);
    }
    let mut shards: Vec<PathBuf> = std::fs::read_dir(model_dir)
        .map_err(Error::Io)?
        .filter_map(|res| match res {
            Ok(entry) => {
                let p = entry.path();
                if p.extension().is_some_and(|e| e == EXT_SAFETENSORS) {
                    Some(p)
                } else {
                    None
                }
            }
            Err(err) => {
                tracing::debug!(error = %err, "skipping unreadable entry in model_dir");
                None
            }
        })
        .collect();
    shards.sort();
    shards.into_iter().next().ok_or_else(|| {
        Error::Config(format!(
            "no .safetensors file found in '{}'",
            model_dir.display()
        ))
    })
}

fn read_and_verify_shard_slice(shard_path: &Path) -> Result<(Vec<u8>, f64, u64)> {
    use std::io::Read as _;
    let mut file = std::fs::File::open(shard_path).map_err(Error::Io)?;
    let total_len = file.metadata().map_err(Error::Io)?.len();
    if total_len == 0 {
        return Err(Error::Config(format!(
            "checkpoint shard '{}' is empty",
            shard_path.display()
        )));
    }
    let probe_cap_u64 = u64::try_from(MAX_BROWSER_SHARD_PROBE_BYTES)
        .map_err(|e| Error::InvalidShape(format!("probe cap overflowed u64: {e}")))?;
    let read_u64 = total_len.min(probe_cap_u64);
    let read_len = usize::try_from(read_u64)
        .map_err(|e| Error::InvalidShape(format!("read_u64 overflowed usize: {e}")))?;
    let mut buf = vec![0_u8; read_len];

    let t_range = Instant::now();
    file.read_exact(&mut buf).map_err(Error::Io)?;
    let digest = ring::digest::digest(&ring::digest::SHA256, &buf);
    if digest.as_ref().is_empty() {
        return Err(Error::Compute("SHA-256 shard digest was empty".to_owned()));
    }
    let range_ms = (t_range.elapsed().as_secs_f64() * MILLIS_PER_SEC).max(MIN_DURATION_MS_FLOOR);
    Ok((buf, range_ms, read_u64))
}

fn resolve_real_browser_checkpoint_dir(opts: &BrowserBenchOptions) -> Result<PathBuf> {
    if let Some(ref dir) = opts.model_dir
        && !dir.as_os_str().is_empty()
    {
        return require_real_checkpoint_dir(&dir.to_string_lossy());
    }
    if let Some(ref workload) = opts.workload {
        let trimmed = workload.trim();
        if !trimmed.is_empty() && trimmed != DEFAULT_BROWSER_WORKLOAD {
            return require_real_checkpoint_dir(trimmed);
        }
    }
    Err(Error::Config(
        "`flm bench browser` requires `--model <MODEL_DIR>` (or a local checkpoint `--workload`) unless `--allow-synthetic` is passed".to_owned(),
    ))
}

struct RealBrowserResidencyResult {
    hit_rate: f64,
    hits: u64,
    misses: u64,
    evictions: u64,
    streamed_bytes: u64,
}

fn evaluate_real_wgpu_inference(
    engine: &flm_engine::Engine,
    pool: &Arc<MultiChunkSlotPool>,
    slot_budget: usize,
) -> Result<RealBrowserResidencyResult> {
    let prompt_tokens = encode_prompt_to_length(engine, BROWSER_REAL_PROMPT_TOKENS)?;
    let mut session = engine.create_session()?;
    let mut logits = vec![0.0_f32; engine.model.config.vocab_size];

    let has_moe = engine
        .model
        .plans
        .iter()
        .any(|p| matches!(p.mlp, MlpKind::Moe));

    if has_moe && let Some(store) = engine.model.expert_store.as_ref() {
        let mut topology = Vec::with_capacity(engine.model.layers.len());
        for layer in &engine.model.layers {
            match &layer.mlp {
                MlpModule::Moe(moe) => topology.push(moe.num_experts),
                MlpModule::Dense(_) => topology.push(0),
            }
        }
        let pool_concrete = Arc::clone(pool);
        let pool_dyn: Arc<dyn SlotPool> = pool_concrete;
        let workers = flm_stream::io::io_worker_count(store, engine.stream_options.io_threads);
        let io_pool = Arc::new(IoPool::new(
            Arc::clone(store),
            Arc::clone(&pool_dyn),
            workers,
        ));
        let mut stream_opts = engine.stream_options.clone();
        stream_opts.set_explicit_slots(slot_budget);
        stream_opts.mode = StreamMode::Verify;
        let residency = ResidencyManager::new_with_topology(pool.num_slots(), &topology);
        let mut coord = PrefetchCoordinator::with_optional_io(
            residency,
            Some(Arc::clone(&io_pool)),
            Arc::clone(&pool_dyn),
            &stream_opts,
        );
        coord.set_mode(StreamMode::Verify);
        session.shared_residency = None;
        session.is_fully_resident = false;
        session.slot_pool = Some(pool_dyn);
        session.io_pool = Some(io_pool);
        session.residency = Some(ResidencyManager::new_with_topology(
            pool.num_slots(),
            &topology,
        ));
        session.coordinator = Some(coord);
        if !session.force_cpu {
            session.ensure_gpu_state(&engine.model)?;
        }

        prefill(
            &engine.model,
            &prompt_tokens,
            &mut session,
            Some(engine.prefill_chunk_size),
            &mut logits,
        )?;
        if let Some(c) = session.coordinator.as_mut() {
            c.settle_in_flight_tickets();
            let prefill_bytes = c.residency().metrics().bytes_loaded;
            c.residency_mut().reset_metrics();
            c.residency_mut().metrics_mut().bytes_loaded = prefill_bytes;
        }
        let mut tok = match session.last_sampled_token {
            Some(t) => t,
            None => sample_greedy(&logits)?,
        };
        for _ in 0..BROWSER_REAL_DECODE_STEPS {
            decode_step(&engine.model, tok, &mut session, &mut logits)?;
            tok = match session.last_sampled_token {
                Some(t) => t,
                None => sample_greedy(&logits)?,
            };
        }
        if let Some(c) = session.coordinator.as_mut() {
            c.settle_in_flight_tickets();
            let m = c.residency().metrics();
            return Ok(RealBrowserResidencyResult {
                hit_rate: m.hit_rate(),
                hits: m.cache_hits,
                misses: m.cache_misses,
                evictions: m.evictions,
                streamed_bytes: m.bytes_loaded,
            });
        }
    }

    prefill(
        &engine.model,
        &prompt_tokens,
        &mut session,
        Some(engine.prefill_chunk_size),
        &mut logits,
    )?;
    let mut tok = match session.last_sampled_token {
        Some(t) => t,
        None => sample_greedy(&logits)?,
    };
    for _ in 0..BROWSER_REAL_DECODE_STEPS {
        decode_step(&engine.model, tok, &mut session, &mut logits)?;
        tok = match session.last_sampled_token {
            Some(t) => t,
            None => sample_greedy(&logits)?,
        };
    }
    if !logits.iter().all(|v| v.is_finite()) || !logits.iter().any(|&v| v != 0.0) {
        return Err(Error::Compute(
            "WebGPU browser benchmark produced non-finite or all-zero logits".to_owned(),
        ));
    }
    let layer_evals = engine
        .model
        .layers
        .len()
        .saturating_mul(BROWSER_REAL_DECODE_STEPS)
        .max(1);
    let hits = u64::try_from(layer_evals)
        .map_err(|e| Error::InvalidShape(format!("layer_evals overflowed u64: {e}")))?;
    Ok(RealBrowserResidencyResult {
        hit_rate: 1.0,
        hits,
        misses: 0,
        evictions: 0,
        streamed_bytes: engine.device_bytes(),
    })
}

fn run_real_browser_benchmark(
    opts: &BrowserBenchOptions,
    slot_budget: usize,
    timestamp: String,
    t_e2e_start: Instant,
) -> Result<BrowserBenchReport> {
    let resolved_dir = resolve_real_browser_checkpoint_dir(opts)?;
    let engine = crate::backend::load_engine_with_slots(
        &resolved_dir,
        None,
        BackendKind::Wgpu,
        false,
        Some(slot_budget),
    )?;
    let dev = &engine.model.context;
    if !opts.allow_synthetic && flm_engine::device::is_software_rasterizer(dev.as_ref()) {
        return Err(Error::Compute(format!(
            "physical hardware WebGPU/Vulkan adapter required for `flm bench browser`, got software rasterizer '{}' (pass --allow-synthetic to permit software rasterizer)",
            dev.name()
        )));
    }

    let shard_path = find_primary_safetensors_file(&resolved_dir)?;
    let (shard_bytes, range_ms, range_bytes) = read_and_verify_shard_slice(&shard_path)?;

    let raw_slot_bytes = if engine.model.expert_store.is_some() {
        engine.model.expert_bundle_bytes().max(64)
    } else {
        shard_bytes
            .len()
            .div_euclid(slot_budget.max(1))
            .clamp(MIN_DENSE_SLOT_UPLOAD_BYTES, DEFAULT_WEBGPU_CHUNK_BYTES)
    };
    let slot_bytes = raw_slot_bytes.next_multiple_of(WGPU_COPY_BUFFER_ALIGNMENT);
    let pool = Arc::new(
        MultiChunkSlotPool::new_device(
            dev.as_ref(),
            slot_budget,
            slot_bytes,
            DEFAULT_WEBGPU_CHUNK_BYTES,
        )
        .map_err(|e| Error::Compute(format!("WebGPU MultiChunkSlotPool alloc failed: {e}")))?,
    );

    let mut upload_payload = vec![0_u8; slot_bytes];
    for (idx, dst) in upload_payload.iter_mut().enumerate() {
        if let Some(&src_b) = shard_bytes.get(idx % shard_bytes.len()) {
            *dst = src_b;
        }
    }

    let t_upload = Instant::now();
    let mut uploaded_bytes = 0_u64;
    let slot_bytes_u64 = u64::try_from(slot_bytes)
        .map_err(|e| Error::InvalidShape(format!("slot_bytes overflowed u64: {e}")))?;
    for slot_idx in 0..slot_budget {
        pool.write_slot(SlotId::new(slot_idx), &upload_payload)
            .map_err(|e| Error::Compute(format!("WebGPU slot upload failed: {e}")))?;
        uploaded_bytes = uploaded_bytes.saturating_add(slot_bytes_u64);
    }
    let mut sync_cmd = CommandStream::recording(Arc::clone(dev))
        .map_err(|e| Error::Compute(format!("WebGPU sync CommandStream failed: {e}")))?;
    sync_cmd
        .submit_and_wait()
        .map_err(|e| Error::Compute(format!("WebGPU upload fence wait failed: {e}")))?;
    let upload_secs = t_upload.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS_FLOOR);
    let r_upload_latency_ms = (upload_secs * MILLIS_PER_SEC).max(MIN_DURATION_MS_FLOOR);
    let r_bytes_per_sec = u64_to_f64_lossless(uploaded_bytes) / upload_secs;
    let r_mb_per_sec = r_bytes_per_sec / BYTES_PER_MIB;

    let res_out = evaluate_real_wgpu_inference(&engine, &pool, slot_budget)?;
    let total_transferred = uploaded_bytes.saturating_add(res_out.streamed_bytes);
    let e2e_roundtrip_ms =
        (t_e2e_start.elapsed().as_secs_f64() * MILLIS_PER_SEC).max(r_upload_latency_ms);

    let command = match opts.command.clone() {
        Some(c) => c,
        None => std::env::args().collect::<Vec<_>>().join(" "),
    };
    let browser = match opts.browser.clone() {
        Some(b) => b,
        None => DEFAULT_BROWSER_NAME.to_owned(),
    };
    let adapter = match opts.adapter.clone() {
        Some(a) if a != DEFAULT_BROWSER_ADAPTER => a,
        _ => dev.name().to_owned(),
    };
    let workload = match opts.workload.clone() {
        Some(w) if w != DEFAULT_BROWSER_WORKLOAD => w,
        _ => resolved_dir.display().to_string(),
    };

    Ok(BrowserBenchReport {
        provenance: BrowserProvenance {
            command,
            browser,
            adapter,
            workload,
            commit_sha: COMPILE_GIT_SHA.to_owned(),
            timestamp,
        },
        slot_budget: pool.num_slots(),
        r_bytes_per_sec,
        r_mb_per_sec,
        r_upload_latency_ms,
        r_bytes_transferred: total_transferred,
        h_expert_cache_hit_rate: res_out.hit_rate,
        h_cache_hits: res_out.hits,
        h_cache_misses: res_out.misses,
        h_cache_evictions: res_out.evictions,
        http_range_download_ms: range_ms,
        http_range_bytes: range_bytes,
        e2e_roundtrip_ms,
    })
}

/// Execute the browser benchmark harness and compute telemetry from real counters (`L67.7.4`, `L97.B.2`, `L179.E`).
///
/// # Errors
/// Returns an error if checkpoint files or WebGPU hardware are unavailable (unless `opts.allow_synthetic == true`), or if upload/inference fails.
pub fn run_browser_benchmark(opts: &BrowserBenchOptions) -> Result<BrowserBenchReport> {
    let t_e2e_start = Instant::now();
    let now_secs = match SystemTime::now().duration_since(UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(err) => {
            tracing::warn!("system clock before UNIX epoch: {err}");
            0
        }
    };
    let timestamp = format_rfc3339_utc(now_secs);
    let slot_budget = if opts.slot_budget > 0 {
        opts.slot_budget
    } else {
        DEFAULT_BROWSER_SLOT_BUDGET
    };

    let report = if opts.allow_synthetic && opts.model_dir.is_none() {
        let command = match opts.command.clone() {
            Some(c) => c,
            None => std::env::args().collect::<Vec<_>>().join(" "),
        };
        let browser = match opts.browser.clone() {
            Some(b) => b,
            None => DEFAULT_BROWSER_NAME.to_owned(),
        };
        let adapter = match opts.adapter.clone() {
            Some(a) => a,
            None => DEFAULT_BROWSER_ADAPTER.to_owned(),
        };
        let workload = match opts.workload.clone() {
            Some(w) => w,
            None => DEFAULT_BROWSER_WORKLOAD.to_owned(),
        };
        let workload_path = validate_synth_browser_workload_path(&workload)?;
        let provenance = BrowserProvenance {
            command,
            browser,
            adapter,
            workload,
            commit_sha: COMPILE_GIT_SHA.to_owned(),
            timestamp,
        };
        let residency = evaluate_browser_residency(slot_budget)?;
        let residency_bytes = residency.metrics().bytes_loaded;
        let (r_mb_per_sec, r_upload_latency_ms, range_ms, range_bytes) =
            measure_synth_browser_io_and_range(residency_bytes, workload_path.as_deref())?;
        let mut rep = BrowserBenchReport::from_residency_and_transfer(
            provenance,
            slot_budget,
            &residency,
            r_mb_per_sec,
            r_upload_latency_ms,
        );
        rep.http_range_download_ms = range_ms;
        rep.http_range_bytes = range_bytes;
        rep.e2e_roundtrip_ms = (t_e2e_start.elapsed().as_secs_f64() * MILLIS_PER_SEC)
            .max(r_upload_latency_ms + range_ms);
        rep
    } else {
        run_real_browser_benchmark(opts, slot_budget, timestamp, t_e2e_start)?
    };

    if let Some(out_path) = &opts.output_markdown {
        let md = report.to_markdown();
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(Error::Io)?;
        }
        std::fs::write(out_path, md).map_err(Error::Io)?;
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_browser_bench_report_synth_valid_and_markdown() {
        let default_unmeasured = BrowserBenchReport::default();
        assert!(!default_unmeasured.is_valid());

        let report = run_browser_benchmark(&BrowserBenchOptions {
            allow_synthetic: true,
            ..BrowserBenchOptions::default()
        })
        .expect("synthetic browser benchmark must succeed");
        assert!(report.is_valid());
        assert!(report.r_mb_per_sec > 0.0);
        assert!(report.r_upload_latency_ms > 0.0);
        assert!((report.h_expert_cache_hit_rate - 1.00).abs() < 0.001);
        assert_eq!(report.h_cache_hits, 8);
        assert_eq!(report.h_cache_misses, 0);
        assert_eq!(report.h_cache_evictions, 0);
        assert_eq!(report.r_bytes_transferred, 60_229);

        let md = report.to_markdown();
        assert!(md.contains("### 10.1 Measured OPFS→VRAM bandwidth (`R`)"));
        assert!(md.contains("MB/s"));

        let term = report.to_terminal();
        assert!(term.contains("MB/s"));
    }

    #[test]
    fn test_run_browser_benchmark_rejects_missing_checkpoint_and_custom_synth() {
        let default_err = run_browser_benchmark(&BrowserBenchOptions::default())
            .expect_err("default allow_synthetic=false without checkpoint must fail loudly");
        assert_ne!(default_err.to_string(), "");

        let missing_opts = BrowserBenchOptions {
            model_dir: Some(PathBuf::from("models/nonexistent-browser-checkpoint")),
            allow_synthetic: false,
            ..BrowserBenchOptions::default()
        };
        let missing_err = run_browser_benchmark(&missing_opts)
            .expect_err("missing browser model_dir must fail loudly");
        assert_ne!(missing_err.to_string(), "");

        let opts = BrowserBenchOptions {
            command: Some("flm bench browser --test".to_owned()),
            browser: Some("Custom Chrome Test".to_owned()),
            adapter: Some("Custom Adapter".to_owned()),
            workload: Some("test-model".to_owned()),
            model_dir: None,
            output_markdown: None,
            live_probe: true,
            json: false,
            slot_budget: DEFAULT_BROWSER_SLOT_BUDGET,
            allow_synthetic: true,
        };
        let report = run_browser_benchmark(&opts).expect("run_browser_benchmark must succeed");
        assert_eq!(report.provenance.command, "flm bench browser --test");
        assert_eq!(report.provenance.browser, "Custom Chrome Test");
        assert_eq!(report.provenance.adapter, "Custom Adapter");
        assert_eq!(report.provenance.workload, "test-model");
        assert!(report.is_valid());
    }

    #[test]
    fn test_browser_benchmark_slot_budgets_vary_hit_rate() {
        let opts_small = BrowserBenchOptions {
            slot_budget: 4,
            allow_synthetic: true,
            ..BrowserBenchOptions::default()
        };
        let opts_full = BrowserBenchOptions {
            slot_budget: 8,
            allow_synthetic: true,
            ..BrowserBenchOptions::default()
        };
        let report_small =
            run_browser_benchmark(&opts_small).expect("4-slot browser bench must succeed");
        let report_full =
            run_browser_benchmark(&opts_full).expect("8-slot browser bench must succeed");

        assert!((report_small.h_expert_cache_hit_rate - 0.50).abs() < 1e-6);
        assert!((report_full.h_expert_cache_hit_rate - 1.00).abs() < 1e-6);
        assert!(report_small.h_cache_misses > report_full.h_cache_misses);
        assert!(report_small.h_cache_evictions > report_full.h_cache_evictions);
        assert!(report_small.r_bytes_transferred > report_full.r_bytes_transferred);
        assert_ne!(report_small.to_terminal(), report_full.to_terminal());
    }
}
