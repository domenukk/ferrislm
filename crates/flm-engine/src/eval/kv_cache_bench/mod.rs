//! Cross-platform `WHT-KV4` + `WHT-2bit` sparse KV cache benchmark harness (`Track L197.B-2`).
//!
//! Shared across native `flm bench kv-cache` (Desktop Vulkan/wgpu/CPU, Android) and
//! `wasm32-unknown-unknown` browser WebGPU + OPFS (`WorkerRequest::BenchKvCache`).

#![forbid(unsafe_code)]

mod quality;
mod runner;

use std::sync::Arc;

use flm_common::{
    KvPrecision, Result, mla_wht_kv4_bytes_per_token, wht_kv4_bytes_for_elements,
    wht_sketch_2bit_bytes_for_elements,
};
use flm_quant::wht_kv::centroid_bf16_words;
use gpu_compute::ComputeDevice;
pub use quality::{
    ColdAndCartridgeReport, KvQualityReport, SampleCartridgeBundle, build_sample_cartridge_bundle,
};
pub use runner::{run_kv_cache_benchmark, run_kv_cache_benchmark_async};
use serde::{Deserialize, Serialize};

/// Default sequence lengths swept by [`KvCacheBenchConfig`].
pub const DEFAULT_BENCH_SEQ_LENS: [usize; 5] = [4_096, 16_384, 32_768, 65_536, 131_072];

/// Default timed repetitions per kernel point.
pub const DEFAULT_BENCH_REPS: usize = 8;

/// Default warmup iterations per kernel point.
pub const DEFAULT_BENCH_WARMUP: usize = 2;

/// Default sparse page size in tokens for decode sweeps (`64`).
pub const BENCH_SPARSE_PAGE_TOKENS: usize = 64;

/// Default Top-K far pages selected in sparse decode sweeps (`128` = `8,192` sharp far tokens).
pub const BENCH_SPARSE_TOP_K_PAGES: usize = 128;

/// Default dense recent window tokens in sparse decode sweeps (`1,024`).
pub const BENCH_SPARSE_RECENT_WINDOW: usize = 1_024;

/// Default pinned prefix anchor tokens in sparse decode sweeps (`128`).
pub const BENCH_SPARSE_ANCHOR_TOKENS: usize = 128;

const FOOTPRINT_SEQ_4K: usize = 4_096;
const FOOTPRINT_SEQ_32K: usize = 32_768;
const FOOTPRINT_SEQ_128K: usize = 131_072;
const FOOTPRINT_SEQ_256K: usize = 262_144;
const FOOTPRINT_SEQ_1M: usize = 1_048_576;
const BYTES_PER_MIB_F64: f64 = 1_048_576.0;
const BYTES_PER_MIB_U64: u64 = 1_048_576;
/// Markdown `note` cell for sweep points where no kernel was skipped.
const NO_SKIP_NOTE: &str = "";
const U32_BYTES: usize = size_of::<u32>();
const PAGE_TOKENS_SHORT: usize = 64;
const PAGE_TOKENS_LONG: usize = 128;

/// Strongly-typed configuration for [`run_kv_cache_benchmark`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheBenchConfig {
    /// Sequence lengths to sweep across GQA and MLA decode kernels.
    pub seq_lens: Vec<usize>,
    /// Timed decode repetitions averaged per point (`>= 1`).
    pub reps: usize,
    /// Untimed warmup dispatches run before timing each kernel.
    pub warmup: usize,
    /// Optional host directory path for real file (`O_DIRECT`) cold-page benchmarking (native only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cold_dir: Option<String>,
}

impl Default for KvCacheBenchConfig {
    fn default() -> Self {
        Self {
            seq_lens: DEFAULT_BENCH_SEQ_LENS.to_vec(),
            reps: DEFAULT_BENCH_REPS,
            warmup: DEFAULT_BENCH_WARMUP,
            cold_dir: None,
        }
    }
}

/// Exact KV footprint row across standard context lengths for one `(model, format)` pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvFootprintRow {
    /// Model geometry label (e.g. `"edge0-35b_gqa_10x2x256"`).
    pub model: String,
    /// Storage format label (`"f32"`, `"bf16"`, `"fp8_e4m3"`, `"q4_0"`, `"wht_kv4"`, `"wht_kv4_sketch_centroids"`).
    pub format: String,
    /// Exact steady-state bytes per token across all global attention layers (at `page_tokens = 64`).
    pub bytes_per_token: f64,
    /// Footprint in MiB at `4,096` tokens.
    pub mib_4k: f64,
    /// Footprint in MiB at `32,768` tokens.
    pub mib_32k: f64,
    /// Footprint in MiB at `131,072` tokens.
    pub mib_128k: f64,
    /// Footprint in MiB at `262,144` tokens.
    pub mib_256k: f64,
    /// Footprint in MiB at `1,048,576` tokens (`page_tokens = 128` for sparse centroids).
    pub mib_1m: f64,
}

/// Single `seq_len` timing point for GQA decode (`num_heads = 16, num_kv_heads = 2, head_dim = 256`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GqaDecodeSweepPoint {
    /// Active sequence length in tokens.
    pub seq_len: usize,
    /// Mean dense `Bf16` GQA decode latency in microseconds (`None` if buffer exceeds device limits).
    pub dense_bf16_us: Option<f64>,
    /// Mean dense `Fp8E4m3` GQA decode latency in microseconds.
    pub dense_fp8_us: Option<f64>,
    /// Mean dense `Q4_0` GQA decode latency in microseconds.
    pub dense_q4_0_us: Option<f64>,
    /// Mean dense `WHT-KV4` GQA decode latency in microseconds.
    pub dense_wht_kv4_us: Option<f64>,
    /// Mean sparse paged `WHT-KV4` end-to-end (`page_score` + `topk` + `gqa_decode_wht_kv4`) latency in microseconds.
    pub sparse_wht_kv4_us: Option<f64>,
    /// Mean sparse paged `WHT-KV4` with `+ ln(page_len)` `bf16` centroids latency in microseconds.
    pub sparse_wht_kv4_centroids_us: Option<f64>,
    /// Isolated `ID_WHT_PAGE_SCORE` latency in microseconds.
    pub wht_page_score_us: Option<f64>,
    /// Isolated `ID_WHT_PAGE_TOPK` latency in microseconds.
    pub wht_page_topk_us: Option<f64>,
    /// Non-`None` when one or more variants were skipped due to device buffer/binding limits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
}

/// Single `seq_len` timing point for split-precision MLA decode (`16` heads, `512` latent, `64` RoPE, `Q4` `kv_b_proj`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlaDecodeSweepPoint {
    /// Active sequence length in tokens.
    pub seq_len: usize,
    /// Mean dense `Bf16` MLA decode latency in microseconds.
    pub dense_bf16_us: Option<f64>,
    /// Mean dense `WHT-KV4` absorbed MLA decode (`Q4` `kv_b_proj`) latency in microseconds.
    pub dense_wht_kv4_us: Option<f64>,
    /// Mean sparse paged `WHT-KV4` MLA decode (`page_score` + `topk` + `mla_decode_wht_kv4`) latency in microseconds.
    pub sparse_wht_kv4_us: Option<f64>,
    /// Isolated `ID_WHT_PAGE_SCORE` latency in microseconds.
    pub wht_page_score_us: Option<f64>,
    /// Isolated `ID_WHT_PAGE_TOPK` latency in microseconds.
    pub wht_page_topk_us: Option<f64>,
    /// Non-`None` when one or more variants were skipped due to device buffer/binding limits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped_reason: Option<String>,
}

/// Fused `ID_WHT_KV_PACK` (`WHT-KV4` + `WHT-2bit` sketch) throughput measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PackThroughputReport {
    /// Number of tokens packed per dispatch.
    pub num_tokens: usize,
    /// Scalar `f32` row width per token.
    pub row_dim: usize,
    /// Mean total dispatch latency in microseconds.
    pub total_us: f64,
    /// Mean latency per token in microseconds.
    pub us_per_token: f64,
    /// Effective tokens packed per second.
    pub tokens_per_sec: f64,
    /// Effective read+write bandwidth in GB/s (`10^9 B/s`).
    pub bandwidth_gb_s: f64,
}

/// Complete cross-platform `WHT-KV4` & sparse KV cache benchmark report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvCacheBenchReport {
    /// Active compute device display name.
    pub device_name: String,
    /// Backend kind label (`"vulkan"`, `"wgpu"`, `"cpu"`, etc.).
    pub backend_kind: String,
    /// Reported `max_storage_buffer_range` limit in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Reported `max_buffer_size` limit in bytes.
    pub max_buffer_size: u64,
    /// Effective configuration used for this run.
    pub config: KvCacheBenchConfig,
    /// Exact analytical memory footprints across target architectures and formats.
    pub footprints: Vec<KvFootprintRow>,
    /// GQA decode latency sweep across `config.seq_lens`.
    pub gqa_decode_sweep: Vec<GqaDecodeSweepPoint>,
    /// Split-precision MLA decode latency sweep across `config.seq_lens`.
    pub mla_decode_sweep: Vec<MlaDecodeSweepPoint>,
    /// Fused `WHT-KV4` + `WHT-2bit` sketch packing throughput.
    pub pack_throughput: PackThroughputReport,
    /// Heavy-tailed + DC-biased quality metrics and 1,024-page needle retrieval ranks.
    pub quality: KvQualityReport,
    /// Cold-page tiering & `FLMIKV1` cartridge round-trip telemetry.
    pub cold_and_cartridge: ColdAndCartridgeReport,
}

/// Converts `usize` to `f64` without lossy silent casts using exact `u32` upper/lower splitting.
#[must_use]
pub(crate) fn usize_to_f64(value: usize) -> f64 {
    let v = value as u64;
    u64_to_f64(v)
}

/// Converts `u64` to `f64` via exact `u32` upper/lower halves (`2^32` scale).
#[must_use]
pub(crate) fn u64_to_f64(value: u64) -> f64 {
    const TWO_POW_32: f64 = 4_294_967_296.0;
    let hi = (value >> 32) as u32;
    let lo = (value & 0xFFFF_FFFF) as u32;
    f64::from(hi) * TWO_POW_32 + f64::from(lo)
}

#[derive(Clone, Copy)]
enum ArchFootprintKind {
    Gqa {
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
    },
    Mla {
        layers: usize,
        kv_lora_rank: usize,
        qk_rope_dim: usize,
    },
}

impl ArchFootprintKind {
    fn total_bytes(self, format: &str, seq_len: usize) -> u64 {
        let page_tokens = if seq_len <= FOOTPRINT_SEQ_256K {
            PAGE_TOKENS_SHORT
        } else {
            PAGE_TOKENS_LONG
        };
        let seq_u64 = seq_len as u64;
        let pages = seq_len.div_ceil(page_tokens) as u64;
        match self {
            Self::Gqa {
                layers,
                kv_heads,
                head_dim,
            } => {
                let kv_dim = kv_heads.saturating_mul(head_dim);
                let base_per_tok = match format {
                    "f32" => KvPrecision::F32
                        .bytes_for_elements(kv_dim)
                        .saturating_mul(2),
                    "bf16" => KvPrecision::Bf16
                        .bytes_for_elements(kv_dim)
                        .saturating_mul(2),
                    "fp8_e4m3" => KvPrecision::Fp8E4m3
                        .bytes_for_elements(kv_dim)
                        .saturating_mul(2),
                    "q4_0" | "wht_kv4" | "wht_kv4_sketch_centroids" => {
                        wht_kv4_bytes_for_elements(kv_dim).saturating_mul(2)
                    }
                    _ => 0,
                } as u64;
                let layers_u64 = layers as u64;
                let mut total = layers_u64
                    .saturating_mul(seq_u64)
                    .saturating_mul(base_per_tok);
                if format == "wht_kv4_sketch_centroids" {
                    let sketch_per_tok = kv_heads
                        .saturating_mul(wht_sketch_2bit_bytes_for_elements(head_dim))
                        as u64;
                    let centroid_per_page = kv_heads
                        .saturating_mul(centroid_bf16_words(head_dim))
                        .saturating_mul(2)
                        .saturating_mul(U32_BYTES)
                        as u64;
                    let extra = layers_u64.saturating_mul(
                        seq_u64
                            .saturating_mul(sketch_per_tok)
                            .saturating_add(pages.saturating_mul(centroid_per_page)),
                    );
                    total = total.saturating_add(extra);
                }
                total
            }
            Self::Mla {
                layers,
                kv_lora_rank,
                qk_rope_dim,
            } => {
                let total_dim = kv_lora_rank.saturating_add(qk_rope_dim);
                let base_per_tok = match format {
                    "f32" => KvPrecision::F32.bytes_for_elements(total_dim),
                    "bf16" => KvPrecision::Bf16.bytes_for_elements(total_dim),
                    "fp8_e4m3" => KvPrecision::Fp8E4m3
                        .bytes_for_elements(kv_lora_rank)
                        .saturating_add(KvPrecision::Bf16.bytes_for_elements(qk_rope_dim)),
                    "q4_0" | "wht_kv4" | "wht_kv4_sketch_centroids" => {
                        mla_wht_kv4_bytes_per_token(kv_lora_rank, qk_rope_dim)
                    }
                    _ => 0,
                } as u64;
                let layers_u64 = layers as u64;
                let mut total = layers_u64
                    .saturating_mul(seq_u64)
                    .saturating_mul(base_per_tok);
                if format == "wht_kv4_sketch_centroids" {
                    let sketch_per_tok = wht_sketch_2bit_bytes_for_elements(kv_lora_rank) as u64;
                    let centroid_per_page = centroid_bf16_words(kv_lora_rank)
                        .saturating_mul(2)
                        .saturating_mul(U32_BYTES)
                        as u64;
                    let extra = layers_u64.saturating_mul(
                        seq_u64
                            .saturating_mul(sketch_per_tok)
                            .saturating_add(pages.saturating_mul(centroid_per_page)),
                    );
                    total = total.saturating_add(extra);
                }
                total
            }
        }
    }
}

/// Computes exact analytical KV footprints across `edge0-35b` GQA, `qwen3.5` GQA, and `edge0-8b` MLA.
#[must_use]
pub fn compute_kv_footprints() -> Vec<KvFootprintRow> {
    let models = [
        (
            "edge0-35b_gqa_10x2x256",
            ArchFootprintKind::Gqa {
                layers: 10,
                kv_heads: 2,
                head_dim: 256,
            },
        ),
        (
            "qwen3.5_gqa_16x4x128",
            ArchFootprintKind::Gqa {
                layers: 16,
                kv_heads: 4,
                head_dim: 128,
            },
        ),
        (
            "edge0-8b_mla_6x512_64",
            ArchFootprintKind::Mla {
                layers: 6,
                kv_lora_rank: 512,
                qk_rope_dim: 64,
            },
        ),
    ];
    let formats = [
        "f32",
        "bf16",
        "fp8_e4m3",
        "q4_0",
        "wht_kv4",
        "wht_kv4_sketch_centroids",
    ];
    let mut rows = Vec::with_capacity(models.len() * formats.len());
    for (model_name, arch) in models {
        for format in formats {
            let total_bytes = |seq_len: usize| u64_to_f64(arch.total_bytes(format, seq_len));
            rows.push(KvFootprintRow {
                model: model_name.to_owned(),
                format: format.to_owned(),
                bytes_per_token: total_bytes(FOOTPRINT_SEQ_4K) / usize_to_f64(FOOTPRINT_SEQ_4K),
                mib_4k: total_bytes(FOOTPRINT_SEQ_4K) / BYTES_PER_MIB_F64,
                mib_32k: total_bytes(FOOTPRINT_SEQ_32K) / BYTES_PER_MIB_F64,
                mib_128k: total_bytes(FOOTPRINT_SEQ_128K) / BYTES_PER_MIB_F64,
                mib_256k: total_bytes(FOOTPRINT_SEQ_256K) / BYTES_PER_MIB_F64,
                mib_1m: total_bytes(FOOTPRINT_SEQ_1M) / BYTES_PER_MIB_F64,
            });
        }
    }
    rows
}

fn fmt_opt_us(val: Option<f64>) -> String {
    match val {
        Some(us) => format!("{us:.1}"),
        None => "-".to_owned(),
    }
}

fn push_line(out: &mut String, line: &str) {
    out.push_str(line);
    out.push('\n');
}

/// Formats a [`KvCacheBenchReport`] as a concise Markdown summary table.
#[must_use]
pub fn format_kv_cache_bench_markdown(report: &KvCacheBenchReport) -> String {
    let mut out = String::new();
    push_line(
        &mut out,
        &format!(
            "### KV Cache Benchmark (`{}` / `{}`)\n",
            report.device_name, report.backend_kind
        ),
    );
    push_line(
        &mut out,
        &format!(
            "- `max_storage_buffer_range`: {} MiB | `max_buffer_size`: {} MiB | reps={} warmup={}\n",
            report
                .max_storage_buffer_binding_size
                .div_euclid(BYTES_PER_MIB_U64),
            report.max_buffer_size.div_euclid(BYTES_PER_MIB_U64),
            report.config.reps,
            report.config.warmup
        ),
    );
    push_line(&mut out, "#### Footprints (MiB)\n");
    push_line(
        &mut out,
        "| Model | Format | B/tok | 4k | 32k | 128k | 256k | 1M |\n| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    );
    for row in &report.footprints {
        push_line(
            &mut out,
            &format!(
                "| {} | {} | {:.1} | {:.2} | {:.1} | {:.1} | {:.1} | {:.1} |",
                row.model,
                row.format,
                row.bytes_per_token,
                row.mib_4k,
                row.mib_32k,
                row.mib_128k,
                row.mib_256k,
                row.mib_1m
            ),
        );
    }
    push_line(
        &mut out,
        "\n#### GQA Decode Sweep (`16` Q / `2` KV / `d=256`, µs)\n",
    );
    push_line(
        &mut out,
        "| seq_len | bf16 | fp8 | q4_0 | wht_kv4 | sparse_wht | sparse+cent | score | topk | note |\n| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    );
    for pt in &report.gqa_decode_sweep {
        let note = pt.skipped_reason.as_deref().unwrap_or(NO_SKIP_NOTE);
        push_line(
            &mut out,
            &format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                pt.seq_len,
                fmt_opt_us(pt.dense_bf16_us),
                fmt_opt_us(pt.dense_fp8_us),
                fmt_opt_us(pt.dense_q4_0_us),
                fmt_opt_us(pt.dense_wht_kv4_us),
                fmt_opt_us(pt.sparse_wht_kv4_us),
                fmt_opt_us(pt.sparse_wht_kv4_centroids_us),
                fmt_opt_us(pt.wht_page_score_us),
                fmt_opt_us(pt.wht_page_topk_us),
                note
            ),
        );
    }
    push_line(
        &mut out,
        "\n#### MLA Decode Sweep (`16` H / `512+64` / `Q4 kv_b`, µs)\n",
    );
    push_line(
        &mut out,
        "| seq_len | bf16 | wht_kv4 | sparse_wht | score | topk | note |\n| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    );
    for pt in &report.mla_decode_sweep {
        let note = pt.skipped_reason.as_deref().unwrap_or(NO_SKIP_NOTE);
        push_line(
            &mut out,
            &format!(
                "| {} | {} | {} | {} | {} | {} | {} |",
                pt.seq_len,
                fmt_opt_us(pt.dense_bf16_us),
                fmt_opt_us(pt.dense_wht_kv4_us),
                fmt_opt_us(pt.sparse_wht_kv4_us),
                fmt_opt_us(pt.wht_page_score_us),
                fmt_opt_us(pt.wht_page_topk_us),
                note
            ),
        );
    }
    push_line(
        &mut out,
        &format!(
            "\n#### Pack, Quality & Cold/Cartridge\n\n- Pack (`{}x{}`): `{:.2} µs/tok` (`{:.0} tok/s`, `{:.2} GB/s`)",
            report.pack_throughput.num_tokens,
            report.pack_throughput.row_dim,
            report.pack_throughput.us_per_token,
            report.pack_throughput.tokens_per_sec,
            report.pack_throughput.bandwidth_gb_s
        ),
    );
    push_line(
        &mut out,
        &format!(
            "- Quality: `KL(Q4_0)={:.5}`, `KL(WHT no-DC)={:.5}`, `KL(WHT DC+LSQ)={:.5}` (`{:.2}x` ratio), `MSE ratio={:.2}x`, `KL(K3/V2 double-quant)={:.5}`, needle ranks `{:?}`",
            report.quality.kl_q4_0,
            report.quality.kl_wht_no_dc,
            report.quality.kl_wht_dc_lsq,
            report.quality.kl_ratio_q4_over_wht_dc,
            report.quality.mse_ratio_q4_over_wht_dc,
            report.quality.kl_k3v2_double_quant,
            report.quality.needle_ranks
        ),
    );
    push_line(
        &mut out,
        &format!(
            "- Cold/Cartridge: `direct_io={}`, write `{:.1} MB/s`, read `{:.1} MB/s`, cold_fetches={}, spilled={} B, cartridge={} B, bit_exact={}, kda_rejected={}",
            report.cold_and_cartridge.direct_io_active,
            report.cold_and_cartridge.write_mb_s,
            report.cold_and_cartridge.read_mb_s,
            report.cold_and_cartridge.cold_fetches,
            report.cold_and_cartridge.cold_spilled_bytes,
            report.cold_and_cartridge.cartridge_bytes,
            report.cold_and_cartridge.bit_exact_mount,
            report.cold_and_cartridge.kda_rejected_loudly
        ),
    );
    out
}

/// Resolves the backend display label for `device`.
pub(crate) fn device_backend_label(device: &Arc<dyn ComputeDevice>) -> String {
    format!("{:?}", crate::device::backend_kind_of(device.as_ref())).to_ascii_lowercase()
}

/// Validates and runs [`run_kv_cache_benchmark`] with default config.
///
/// # Errors
///
/// Returns [`flm_common::Error`] on device dispatch, allocation, or verification failures.
pub fn run_default_kv_cache_benchmark(
    device: &Arc<dyn ComputeDevice>,
) -> Result<KvCacheBenchReport> {
    run_kv_cache_benchmark(device, &KvCacheBenchConfig::default())
}
