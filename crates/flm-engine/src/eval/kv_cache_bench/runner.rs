//! GPU/CPU kernel sweep runner for [`super::run_kv_cache_benchmark`].

#![forbid(unsafe_code)]

use std::{mem::size_of, sync::Arc};

use flm_common::{
    Error, Instant, KvPrecision, Result, mla_wht_kv4_bytes_per_token, wht_kv4_words_for_elements,
    wht_sketch_2bit_words_for_elements,
};
use flm_ops::{
    kernels::{
        kv_precision::{GqaKvQuantParams, MlaKvQuantParams},
        wht_kv::{
            GqaWhtKv4Params, GqaWhtKv4Spec, MlaWhtKv4Params, MlaWhtKv4Spec,
            WHT_ATTN_FLAG_USE_Q4_KVB, WHT_GPU_BLOCK_128, WhtKvPackParams, WhtKvPackSpec,
            WhtPageScoreParams, WhtPageScoreSpec, WhtPageTopkParams, WhtPageTopkSpec,
            centroid_record_words, get_or_compile_gqa_wht_kv4_kernel,
            get_or_compile_mla_wht_kv4_kernel, get_or_compile_wht_kv_pack_kernel,
            get_or_compile_wht_page_score_kernel, get_or_compile_wht_page_topk_kernel,
            mla_wht_kv4_token_words,
        },
    },
    registry::KernelRegistry,
};
use gpu_compute::{
    Binding, CommandStream, ComputeDevice, ComputeKernel, DeviceAlloc, Dispatch, TypedBuffer,
};

use super::{
    BENCH_SPARSE_ANCHOR_TOKENS, BENCH_SPARSE_PAGE_TOKENS, BENCH_SPARSE_RECENT_WINDOW,
    BENCH_SPARSE_TOP_K_PAGES, GqaDecodeSweepPoint, KvCacheBenchConfig, KvCacheBenchReport,
    MlaDecodeSweepPoint, PackThroughputReport, compute_kv_footprints, device_backend_label,
    quality::{run_cold_and_cartridge_suite, run_quality_suite},
    usize_to_f64,
};

const GQA_NUM_HEADS: usize = 16;
const GQA_NUM_KV_HEADS: usize = 2;
const GQA_HEAD_DIM: usize = 256;
const GQA_KV_DIM: usize = GQA_NUM_KV_HEADS * GQA_HEAD_DIM;

const MLA_NUM_HEADS: usize = 16;
const MLA_KV_LORA_RANK: usize = 512;
const MLA_QK_ROPE_DIM: usize = 64;
const MLA_QK_NOPE_DIM: usize = 128;
const MLA_V_HEAD_DIM: usize = 128;
const MLA_Q4_GROUP_SIZE: usize = 64;
const MLA_Q4_WORDS_PER_GROUP: usize = 8;

const PACK_BENCH_TOKENS: usize = 1_024;
const PACK_BENCH_ROW_DIM: usize = 512;
const STAGING_CHUNK_WORDS: usize = 65_536;
const U32_BYTES: usize = size_of::<u32>();
const MICROS_PER_SEC_F64: f64 = 1_000_000.0;
const BYTES_PER_GB_F64: f64 = 1_000_000_000.0;

/// Period of the deterministic `f32` staging pattern.
const PATTERN_PERIOD: u8 = 17;
/// Centre subtracted from each pattern phase so staged values are zero-mean.
const PATTERN_CENTER: f32 = 8.0;

/// Converts device results into [`flm_common::Result`] with the concrete device error text.
trait DeviceResultExt<T> {
    /// Maps a [`gpu_compute::DeviceError`] into [`Error::Compute`].
    fn compute(self) -> Result<T>;
}

impl<T> DeviceResultExt<T> for core::result::Result<T, gpu_compute::DeviceError> {
    fn compute(self) -> Result<T> {
        self.map_err(|err| Error::Compute(err.to_string()))
    }
}

fn to_u32(val: usize, label: &str) -> Result<u32> {
    u32::try_from(val).map_err(|err| Error::InvalidShape(format!("{label} overflow: {err}")))
}

/// `1 / sqrt(dim)` attention scale for a benchmark head dimension.
fn inv_sqrt_dim(dim: usize, label: &str) -> Result<f32> {
    let narrow = u16::try_from(dim)
        .map_err(|err| Error::InvalidShape(format!("{label} overflow: {err}")))?;
    Ok(f32::from(narrow).sqrt().recip())
}

fn fits_device_limits(device: &dyn ComputeDevice, byte_len: usize) -> bool {
    let caps = device.caps();
    let len_u64 = byte_len as u64;
    len_u64 <= caps.max_storage_buffer_range && len_u64 <= caps.max_buffer_size
}

fn alloc_pattern_u32(
    device: &Arc<dyn ComputeDevice>,
    word_count: usize,
    seed_word: u32,
) -> Result<TypedBuffer<u32>> {
    let len = word_count.max(1);
    let buf = device.storage::<u32>(len).compute()?;
    let chunk_len = len.min(STAGING_CHUNK_WORDS);
    let mut chunk = vec![0_u32; chunk_len];
    for (idx, slot) in (0_u32..).zip(chunk.iter_mut()) {
        *slot = seed_word.wrapping_add(idx.wrapping_mul(0x0101_0001));
    }
    let mut offset = 0usize;
    while offset < len {
        let take = (len - offset).min(chunk_len);
        let slice = chunk
            .get(..take)
            .ok_or_else(|| Error::InvalidShape("staging chunk slice OOB".to_owned()))?;
        buf.write_at(offset, slice).compute()?;
        offset += take;
    }
    Ok(buf)
}

fn alloc_pattern_f32(
    device: &Arc<dyn ComputeDevice>,
    elem_count: usize,
    scale: f32,
) -> Result<TypedBuffer<f32>> {
    let len = elem_count.max(1);
    let buf = device.storage::<f32>(len).compute()?;
    let chunk_len = len.min(STAGING_CHUNK_WORDS);
    let mut chunk = vec![0.0_f32; chunk_len];
    for (phase, slot) in (0..PATTERN_PERIOD).cycle().zip(chunk.iter_mut()) {
        *slot = (f32::from(phase) - PATTERN_CENTER) * scale;
    }
    let mut offset = 0usize;
    while offset < len {
        let take = (len - offset).min(chunk_len);
        let slice = chunk
            .get(..take)
            .ok_or_else(|| Error::InvalidShape("f32 staging chunk OOB".to_owned()))?;
        buf.write_at(offset, slice).compute()?;
        offset += take;
    }
    Ok(buf)
}

#[cfg(all(target_arch = "wasm32", feature = "wgpu"))]
async fn submit_and_await_stream(
    cmd: &mut CommandStream,
    fence_buf: &TypedBuffer<u32>,
) -> Result<()> {
    cmd.submit_async().compute()?;
    let wgpu_buf = fence_buf
        .buffer()
        .as_any()
        .downcast_ref::<gpu_compute::wgpu::WgpuBuffer>()
        .ok_or_else(|| {
            Error::Compute("wasm32 WebGPU fence buffer is not a WgpuBuffer".to_owned())
        })?;
    let bytes = wgpu_buf
        .read_bytes_async(0, U32_BYTES as u64)
        .await
        .compute()?;
    if bytes.len() != U32_BYTES {
        return Err(Error::Compute(format!(
            "wasm32 WebGPU fence readback truncated: got {} bytes, expected {U32_BYTES}",
            bytes.len()
        )));
    }
    Ok(())
}

/// Native hosts block on the queue fence, so the returned future is already resolved.
#[cfg(not(all(target_arch = "wasm32", feature = "wgpu")))]
fn submit_and_await_stream(
    cmd: &mut CommandStream,
    _fence_buf: &TypedBuffer<u32>,
) -> core::future::Ready<Result<()>> {
    core::future::ready(cmd.submit_and_wait().compute())
}

async fn time_command_stream(
    device: &Arc<dyn ComputeDevice>,
    warmup: usize,
    reps: usize,
    mut record_fn: impl FnMut(&mut CommandStream) -> Result<()>,
) -> Result<f64> {
    let effective_reps = reps.max(1);
    let fence_buf = device.storage::<u32>(1).compute()?;
    for _ in 0..warmup {
        let mut cmd = CommandStream::new(Arc::clone(device));
        cmd.begin().compute()?;
        record_fn(&mut cmd)?;
        submit_and_await_stream(&mut cmd, &fence_buf).await?;
    }
    let t0 = Instant::now();
    for _ in 0..effective_reps {
        let mut cmd = CommandStream::new(Arc::clone(device));
        cmd.begin().compute()?;
        record_fn(&mut cmd)?;
        submit_and_await_stream(&mut cmd, &fence_buf).await?;
    }
    let elapsed_us = t0.elapsed().as_secs_f64() * MICROS_PER_SEC_F64;
    Ok(elapsed_us / usize_to_f64(effective_reps))
}

/// One kernel dispatch recorded into a timed command stream.
#[derive(Clone, Copy)]
struct Stage<'a> {
    kernel: &'a dyn ComputeKernel,
    grid: Dispatch,
    bindings: &'a [Buf<'a>],
    params: &'a [u8],
}

/// Typed storage buffer bound to a [`Stage`] (kept `Sync` so timed futures stay `Send`).
#[derive(Clone, Copy)]
enum Buf<'a> {
    F32(&'a TypedBuffer<f32>),
    U32(&'a TypedBuffer<u32>),
}

impl<'a> Buf<'a> {
    fn binding(self) -> &'a dyn Binding {
        match self {
            Self::F32(buf) => buf,
            Self::U32(buf) => buf,
        }
    }
}

/// Maximum number of buffers bound by any benchmarked kernel stage.
const MAX_STAGE_BINDINGS: usize = 8;

impl Stage<'_> {
    /// Records this dispatch into `cmd`.
    fn record(&self, cmd: &mut CommandStream) -> Result<()> {
        let first = self
            .bindings
            .first()
            .ok_or_else(|| Error::InvalidShape("benchmark stage has no bindings".to_owned()))?;
        let mut slots: [&dyn Binding; MAX_STAGE_BINDINGS] = [first.binding(); MAX_STAGE_BINDINGS];
        if self.bindings.len() > MAX_STAGE_BINDINGS {
            return Err(Error::InvalidShape(format!(
                "benchmark stage binds {} buffers (max {MAX_STAGE_BINDINGS})",
                self.bindings.len()
            )));
        }
        for (slot, buf) in slots.iter_mut().zip(self.bindings) {
            *slot = buf.binding();
        }
        let used = slots
            .get(..self.bindings.len())
            .ok_or_else(|| Error::InvalidShape("benchmark stage binding slice OOB".to_owned()))?;
        cmd.dispatch_with(self.kernel, self.grid, used, self.params)
            .compute()
    }
}

/// Device and repetition counts shared by every timed measurement of a sweep point.
#[derive(Clone, Copy)]
struct SweepTimer<'a> {
    device: &'a Arc<dyn ComputeDevice>,
    warmup: usize,
    reps: usize,
}

impl SweepTimer<'_> {
    /// Mean microseconds per repetition of `stages`, recorded in order with a compute barrier
    /// between consecutive stages.
    async fn time(&self, stages: &[Stage<'_>]) -> Result<f64> {
        time_command_stream(self.device, self.warmup, self.reps, |cmd| {
            for (idx, stage) in stages.iter().enumerate() {
                if idx > 0 {
                    cmd.barrier_compute().compute()?;
                }
                stage.record(cmd)?;
            }
            Ok(())
        })
        .await
    }
}

/// `u32` views of the sparse sweep geometry constants.
#[derive(Clone, Copy)]
struct SparseGeom {
    anchor_tokens: u32,
    recent_window: u32,
    page_tokens: u32,
    top_k_pages: u32,
}

impl SparseGeom {
    fn new() -> Result<Self> {
        Ok(Self {
            anchor_tokens: to_u32(BENCH_SPARSE_ANCHOR_TOKENS, "sparse anchor_tokens")?,
            recent_window: to_u32(BENCH_SPARSE_RECENT_WINDOW, "sparse recent_window")?,
            page_tokens: to_u32(BENCH_SPARSE_PAGE_TOKENS, "sparse page_tokens")?,
            top_k_pages: to_u32(BENCH_SPARSE_TOP_K_PAGES, "sparse top_k_pages")?,
        })
    }

    /// Page Top-K parameters for `seq_len` tokens across `num_kv_groups` groups.
    const fn topk_params(
        self,
        seq_len: u32,
        num_kv_groups: u32,
        score_stride: u32,
    ) -> WhtPageTopkParams {
        WhtPageTopkParams {
            seq_len,
            num_kv_groups,
            top_k: self.top_k_pages,
            score_stride,
            out_stride: self.top_k_pages,
            anchor_tokens: self.anchor_tokens,
            recent_window: self.recent_window,
            page_tokens: self.page_tokens,
        }
    }
}

/// Number of far pages outside the anchor prefix and the dense recent window (at least one).
fn far_page_count(seq_len: usize) -> usize {
    seq_len
        .saturating_sub(BENCH_SPARSE_RECENT_WINDOW)
        .saturating_sub(BENCH_SPARSE_ANCHOR_TOKENS)
        .div_ceil(BENCH_SPARSE_PAGE_TOKENS)
        .max(1)
}

async fn benchmark_pack_throughput(
    device: &Arc<dyn ComputeDevice>,
    warmup: usize,
    reps: usize,
) -> Result<PackThroughputReport> {
    let kernel = get_or_compile_wht_kv_pack_kernel(
        device,
        WhtKvPackSpec {
            wht_block: WHT_GPU_BLOCK_128,
            use_dc_mean: false,
            emit_sketch: true,
            indirect_pos: false,
        },
    )?;
    let kv4_words_per_tok = wht_kv4_words_for_elements(PACK_BENCH_ROW_DIM);
    let sketch_words_per_tok = wht_sketch_2bit_words_for_elements(PACK_BENCH_ROW_DIM);
    let in_f32 = alloc_pattern_f32(device, PACK_BENCH_TOKENS * PACK_BENCH_ROW_DIM, 0.05)?;
    let out_kv4 = device
        .storage::<u32>(PACK_BENCH_TOKENS * kv4_words_per_tok)
        .compute()?;
    let out_sketch = device
        .storage::<u32>(PACK_BENCH_TOKENS * sketch_words_per_tok)
        .compute()?;
    let params = WhtKvPackParams {
        num_tokens: to_u32(PACK_BENCH_TOKENS, "pack num_tokens")?,
        row_dim: to_u32(PACK_BENCH_ROW_DIM, "pack row_dim")?,
        kv4_base_word_offset: 0,
        kv4_words_per_token: to_u32(kv4_words_per_tok, "kv4_words_per_tok")?,
        sketch_base_word_offset: 0,
        sketch_words_per_token: to_u32(sketch_words_per_tok, "sketch_words_per_tok")?,
        cap_tokens: 0,
        dc_mean_dim: 0,
    };
    let timer = SweepTimer {
        device,
        warmup,
        reps,
    };
    let total_us = timer
        .time(&[Stage {
            kernel: kernel.as_ref(),
            grid: Dispatch::xy(
                params.row_dim.div_euclid(WHT_GPU_BLOCK_128),
                params.num_tokens,
            ),
            bindings: &[Buf::F32(&in_f32), Buf::U32(&out_kv4), Buf::U32(&out_sketch)],
            params: bytemuck::bytes_of(&params),
        }])
        .await?;
    let total_secs = (total_us / MICROS_PER_SEC_F64).max(1.0e-12);
    let us_per_token = total_us / usize_to_f64(PACK_BENCH_TOKENS);
    let tokens_per_sec = usize_to_f64(PACK_BENCH_TOKENS) / total_secs;
    let total_bytes = PACK_BENCH_TOKENS
        * (PACK_BENCH_ROW_DIM * size_of::<f32>()
            + (kv4_words_per_tok + sketch_words_per_tok) * U32_BYTES);
    let bandwidth_gb_s = (usize_to_f64(total_bytes) / BYTES_PER_GB_F64) / total_secs;
    Ok(PackThroughputReport {
        num_tokens: PACK_BENCH_TOKENS,
        row_dim: PACK_BENCH_ROW_DIM,
        total_us,
        us_per_token,
        tokens_per_sec,
        bandwidth_gb_s,
    })
}

struct WhtBenchKernels {
    gqa_dense: Arc<dyn ComputeKernel>,
    gqa_sparse: Arc<dyn ComputeKernel>,
    gqa_sparse_cent: Arc<dyn ComputeKernel>,
    mla_dense_q4: Arc<dyn ComputeKernel>,
    mla_sparse_q4: Arc<dyn ComputeKernel>,
    page_score: Arc<dyn ComputeKernel>,
    page_topk: Arc<dyn ComputeKernel>,
}

impl WhtBenchKernels {
    fn compile(device: &Arc<dyn ComputeDevice>) -> Result<Self> {
        let kv_lora_rank = to_u32(MLA_KV_LORA_RANK, "mla kv_lora_rank")?;
        let qk_rope_dim = to_u32(MLA_QK_ROPE_DIM, "mla qk_rope_dim")?;
        Ok(Self {
            gqa_dense: get_or_compile_gqa_wht_kv4_kernel(
                device,
                GqaWhtKv4Spec {
                    wht_block: WHT_GPU_BLOCK_128,
                    sparse_paged: false,
                    use_centroids: false,
                    indirect_pos: false,
                },
            )?,
            gqa_sparse: get_or_compile_gqa_wht_kv4_kernel(
                device,
                GqaWhtKv4Spec {
                    wht_block: WHT_GPU_BLOCK_128,
                    sparse_paged: true,
                    use_centroids: false,
                    indirect_pos: false,
                },
            )?,
            gqa_sparse_cent: get_or_compile_gqa_wht_kv4_kernel(
                device,
                GqaWhtKv4Spec {
                    wht_block: WHT_GPU_BLOCK_128,
                    sparse_paged: true,
                    use_centroids: true,
                    indirect_pos: false,
                },
            )?,
            mla_dense_q4: get_or_compile_mla_wht_kv4_kernel(
                device,
                MlaWhtKv4Spec {
                    kv_lora_rank,
                    qk_rope_dim,
                    wht_block: WHT_GPU_BLOCK_128,
                    sparse_paged: false,
                    use_q4_kvb: true,
                    indirect_pos: false,
                },
            )?,
            mla_sparse_q4: get_or_compile_mla_wht_kv4_kernel(
                device,
                MlaWhtKv4Spec {
                    kv_lora_rank,
                    qk_rope_dim,
                    wht_block: WHT_GPU_BLOCK_128,
                    sparse_paged: true,
                    use_q4_kvb: true,
                    indirect_pos: false,
                },
            )?,
            page_score: get_or_compile_wht_page_score_kernel(
                device,
                WhtPageScoreSpec {
                    wht_block: WHT_GPU_BLOCK_128,
                    indirect_pos: false,
                },
            )?,
            page_topk: get_or_compile_wht_page_topk_kernel(
                device,
                WhtPageTopkSpec {
                    indirect_pos: false,
                },
            )?,
        })
    }
}

/// Mean microseconds of each sparse paged `WHT-KV4` GQA measurement at one sweep point.
struct GqaSparseTimings {
    score: f64,
    topk: f64,
    sparse: f64,
    sparse_cent: f64,
}

/// Timings of every kernel sharing the `WHT-KV4`-sized GQA K/V buffers at one sweep point.
struct GqaWhtTimings {
    q4_us: f64,
    dense_us: f64,
    sparse: GqaSparseTimings,
}

/// Shared buffers and converted dimensions of one GQA sweep point.
struct GqaPoint<'a> {
    timer: SweepTimer<'a>,
    registry: &'a KernelRegistry,
    wht: &'a WhtBenchKernels,
    seq_len: usize,
    q_buf: TypedBuffer<f32>,
    dc_mean: TypedBuffer<f32>,
    out_buf: TypedBuffer<f32>,
    /// Dense quantized-KV parameters with every `pad*` mode word zeroed.
    quant_params: GqaKvQuantParams,
}

impl<'a> GqaPoint<'a> {
    fn new(
        timer: SweepTimer<'a>,
        registry: &'a KernelRegistry,
        wht: &'a WhtBenchKernels,
        seq_len: usize,
    ) -> Result<Self> {
        let device = timer.device;
        Ok(Self {
            timer,
            registry,
            wht,
            seq_len,
            q_buf: alloc_pattern_f32(device, GQA_NUM_HEADS * GQA_HEAD_DIM, 0.04)?,
            dc_mean: alloc_pattern_f32(device, GQA_KV_DIM, 0.0)?,
            out_buf: device
                .storage::<f32>(GQA_NUM_HEADS * GQA_HEAD_DIM)
                .compute()?,
            quant_params: GqaKvQuantParams {
                seq_len: to_u32(seq_len, "gqa seq_len")?,
                num_heads: to_u32(GQA_NUM_HEADS, "gqa num_heads")?,
                num_kv_heads: to_u32(GQA_NUM_KV_HEADS, "gqa num_kv_heads")?,
                head_dim: to_u32(GQA_HEAD_DIM, "gqa head_dim")?,
                scale: inv_sqrt_dim(GQA_HEAD_DIM, "gqa head_dim")?,
                softcap: 0.0,
                sliding_window: 0,
                k_scale: 1.0,
                v_scale: 1.0,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            },
        })
    }

    /// Times one dense quantized-KV decode `kernel` over freshly staged `words`-sized K/V buffers.
    async fn time_dense_quant(
        &self,
        kernel: &dyn ComputeKernel,
        words: usize,
        (k_seed, v_seed): (u32, u32),
        params: GqaKvQuantParams,
    ) -> Result<f64> {
        let k_words = alloc_pattern_u32(self.timer.device, words, k_seed)?;
        let v_words = alloc_pattern_u32(self.timer.device, words, v_seed)?;
        self.timer
            .time(&[Stage {
                kernel,
                grid: Dispatch::x(params.num_heads),
                bindings: &[
                    Buf::F32(&self.q_buf),
                    Buf::U32(&k_words),
                    Buf::U32(&v_words),
                    Buf::F32(&self.out_buf),
                ],
                params: bytemuck::bytes_of(&params),
            }])
            .await
    }

    /// Times `Q4_0`, dense `WHT-KV4`, and the sparse paged pipeline over shared K/V buffers.
    async fn time_wht(&self, kv4_words: usize) -> Result<GqaWhtTimings> {
        let base = self.quant_params;
        let k_kv4 = alloc_pattern_u32(self.timer.device, kv4_words, 0x3C00_3C00)?;
        let v_kv4 = alloc_pattern_u32(self.timer.device, kv4_words, 0x3B00_3B00)?;
        let q4_params = GqaKvQuantParams { pad0: 2, ..base };
        let q4_us = self
            .timer
            .time(&[Stage {
                kernel: self.registry.gqa_decode_fp8_e4m3.as_ref(),
                grid: Dispatch::x(base.num_heads),
                bindings: &[
                    Buf::F32(&self.q_buf),
                    Buf::U32(&k_kv4),
                    Buf::U32(&v_kv4),
                    Buf::F32(&self.out_buf),
                ],
                params: bytemuck::bytes_of(&q4_params),
            }])
            .await?;
        let dense_params = GqaWhtKv4Params {
            seq_len: base.seq_len,
            num_heads: base.num_heads,
            num_kv_heads: base.num_kv_heads,
            head_dim: base.head_dim,
            scale: base.scale,
            softcap: 0.0,
            sliding_window: 0,
            flags: 0,
            sink_logit: 0.0,
            cap_tokens: 0,
            anchor_tokens: 0,
            recent_window: 0,
            page_tokens: 0,
            num_selected_pages: 0,
            selected_pages_stride: 0,
            num_far_pages: 0,
        };
        let dense_us = self
            .timer
            .time(&[Stage {
                kernel: self.wht.gqa_dense.as_ref(),
                grid: Dispatch::linear(base.num_heads),
                bindings: &[
                    Buf::F32(&self.q_buf),
                    Buf::U32(&k_kv4),
                    Buf::U32(&v_kv4),
                    Buf::F32(&self.dc_mean),
                    Buf::F32(&self.out_buf),
                ],
                params: bytemuck::bytes_of(&dense_params),
            }])
            .await?;
        let sparse = self.time_wht_sparse(&k_kv4, &v_kv4, dense_params).await?;
        Ok(GqaWhtTimings {
            q4_us,
            dense_us,
            sparse,
        })
    }

    /// Times page scoring, page Top-K, and both sparse attention variants (with/without centroids).
    async fn time_wht_sparse(
        &self,
        k_kv4: &TypedBuffer<u32>,
        v_kv4: &TypedBuffer<u32>,
        dense_params: GqaWhtKv4Params,
    ) -> Result<GqaSparseTimings> {
        let device = self.timer.device;
        let geom = SparseGeom::new()?;
        let far_pages = far_page_count(self.seq_len);
        let sketch_words_group = wht_sketch_2bit_words_for_elements(GQA_HEAD_DIM);
        let sketch_words_tok = GQA_NUM_KV_HEADS * sketch_words_group;
        let sketch_buf = alloc_pattern_u32(device, self.seq_len * sketch_words_tok, 0x3C00_3C00)?;
        let scores_buf = device
            .storage::<f32>(GQA_NUM_KV_HEADS * far_pages)
            .compute()?;
        let selected_buf = device
            .storage::<u32>(GQA_NUM_KV_HEADS * BENCH_SPARSE_TOP_K_PAGES)
            .compute()?;
        let cent_buf = alloc_pattern_u32(
            device,
            GQA_NUM_KV_HEADS * far_pages * centroid_record_words(GQA_HEAD_DIM),
            geom.page_tokens,
        )?;
        let score_params = WhtPageScoreParams {
            seq_len: dense_params.seq_len,
            num_heads: dense_params.num_heads,
            num_kv_groups: dense_params.num_kv_heads,
            head_dim: dense_params.head_dim,
            anchor_tokens: geom.anchor_tokens,
            recent_window: geom.recent_window,
            page_tokens: geom.page_tokens,
            score_stride: to_u32(far_pages, "gqa far_pages")?,
            cap_tokens: 0,
            sketch_words_per_token: to_u32(sketch_words_tok, "gqa sketch_words_tok")?,
            sketch_words_per_group: to_u32(sketch_words_group, "gqa sketch_words_group")?,
            flags: 0,
        };
        let topk_params = geom.topk_params(
            dense_params.seq_len,
            dense_params.num_kv_heads,
            score_params.score_stride,
        );
        let sparse_params = GqaWhtKv4Params {
            anchor_tokens: geom.anchor_tokens,
            recent_window: geom.recent_window,
            page_tokens: geom.page_tokens,
            num_selected_pages: geom.top_k_pages,
            selected_pages_stride: geom.top_k_pages,
            num_far_pages: 0,
            ..dense_params
        };
        let sparse_cent_params = GqaWhtKv4Params {
            num_far_pages: score_params.score_stride,
            ..sparse_params
        };
        let score = Stage {
            kernel: self.wht.page_score.as_ref(),
            grid: Dispatch::xy(score_params.score_stride, dense_params.num_kv_heads),
            bindings: &[
                Buf::F32(&self.q_buf),
                Buf::U32(&sketch_buf),
                Buf::F32(&scores_buf),
            ],
            params: bytemuck::bytes_of(&score_params),
        };
        let topk = Stage {
            kernel: self.wht.page_topk.as_ref(),
            grid: Dispatch::linear(dense_params.num_kv_heads),
            bindings: &[Buf::F32(&scores_buf), Buf::U32(&selected_buf)],
            params: bytemuck::bytes_of(&topk_params),
        };
        let attn_grid = Dispatch::linear(dense_params.num_heads);
        let sparse_attn = Stage {
            kernel: self.wht.gqa_sparse.as_ref(),
            grid: attn_grid,
            bindings: &[
                Buf::F32(&self.q_buf),
                Buf::U32(k_kv4),
                Buf::U32(v_kv4),
                Buf::F32(&self.dc_mean),
                Buf::F32(&self.out_buf),
                Buf::U32(&selected_buf),
            ],
            params: bytemuck::bytes_of(&sparse_params),
        };
        let cent_attn = Stage {
            kernel: self.wht.gqa_sparse_cent.as_ref(),
            grid: attn_grid,
            bindings: &[
                Buf::F32(&self.q_buf),
                Buf::U32(k_kv4),
                Buf::U32(v_kv4),
                Buf::F32(&self.dc_mean),
                Buf::F32(&self.out_buf),
                Buf::U32(&selected_buf),
                Buf::U32(&cent_buf),
            ],
            params: bytemuck::bytes_of(&sparse_cent_params),
        };
        Ok(GqaSparseTimings {
            score: self.timer.time(&[score]).await?,
            topk: self.timer.time(&[topk]).await?,
            sparse: self.timer.time(&[score, topk, sparse_attn]).await?,
            sparse_cent: self.timer.time(&[score, topk, cent_attn]).await?,
        })
    }
}

async fn benchmark_gqa_point(
    timer: SweepTimer<'_>,
    registry: &KernelRegistry,
    wht: &WhtBenchKernels,
    seq_len: usize,
) -> Result<GqaDecodeSweepPoint> {
    let device = timer.device;
    let point = GqaPoint::new(timer, registry, wht, seq_len)?;
    let mut skipped = Vec::new();

    let bf16_words = seq_len.saturating_mul(KvPrecision::Bf16.words_for_elements(GQA_KV_DIM));
    let dense_bf16_us = if fits_device_limits(device.as_ref(), bf16_words * U32_BYTES) {
        Some(
            point
                .time_dense_quant(
                    registry.gqa_decode_bf16.as_ref(),
                    bf16_words,
                    (0x3C00_3C00, 0x3B00_3B00),
                    point.quant_params,
                )
                .await?,
        )
    } else {
        skipped.push("bf16>limit");
        None
    };

    let fp8_words = seq_len.saturating_mul(KvPrecision::Fp8E4m3.words_for_elements(GQA_KV_DIM));
    let dense_fp8_us = if fits_device_limits(device.as_ref(), fp8_words * U32_BYTES) {
        Some(
            point
                .time_dense_quant(
                    registry.gqa_decode_fp8_e4m3.as_ref(),
                    fp8_words,
                    (0x3838_3838, 0x3030_3030),
                    GqaKvQuantParams {
                        pad1: 1,
                        ..point.quant_params
                    },
                )
                .await?,
        )
    } else {
        skipped.push("fp8>limit");
        None
    };

    let kv4_words = seq_len.saturating_mul(wht_kv4_words_for_elements(GQA_KV_DIM));
    let wht_timings = if fits_device_limits(device.as_ref(), kv4_words * U32_BYTES) {
        Some(point.time_wht(kv4_words).await?)
    } else {
        skipped.push("kv4>limit");
        None
    };

    Ok(GqaDecodeSweepPoint {
        seq_len,
        dense_bf16_us,
        dense_fp8_us,
        dense_q4_0_us: wht_timings.as_ref().map(|t| t.q4_us),
        dense_wht_kv4_us: wht_timings.as_ref().map(|t| t.dense_us),
        sparse_wht_kv4_us: wht_timings.as_ref().map(|t| t.sparse.sparse),
        sparse_wht_kv4_centroids_us: wht_timings.as_ref().map(|t| t.sparse.sparse_cent),
        wht_page_score_us: wht_timings.as_ref().map(|t| t.sparse.score),
        wht_page_topk_us: wht_timings.as_ref().map(|t| t.sparse.topk),
        skipped_reason: (!skipped.is_empty()).then(|| skipped.join(", ")),
    })
}

/// Mean microseconds of the dense and sparse paged `WHT-KV4` MLA measurements at one sweep point.
struct MlaWhtTimings {
    dense: f64,
    sparse: f64,
    score: f64,
    topk: f64,
}

/// Shared buffers and converted dimensions of one MLA sweep point.
struct MlaPoint<'a> {
    timer: SweepTimer<'a>,
    registry: &'a KernelRegistry,
    wht: &'a WhtBenchKernels,
    seq_len: usize,
    q_buf: TypedBuffer<f32>,
    q_latent_buf: TypedBuffer<f32>,
    dc_mean: TypedBuffer<f32>,
    out_buf: TypedBuffer<f32>,
    kv_b_wq: TypedBuffer<u32>,
    kv_b_sb: TypedBuffer<u32>,
    /// Dense absorbed-KV parameters (`kv_scale = 1`).
    quant_params: MlaKvQuantParams,
}

/// Rows of the absorbed `kv_b` projection (`num_heads * (qk_nope + v_head)`).
const MLA_KV_B_ROWS: usize = MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM);
/// Per-head query width (`qk_nope + qk_rope`).
const MLA_Q_HEAD_DIM: usize = MLA_QK_NOPE_DIM + MLA_QK_ROPE_DIM;

impl<'a> MlaPoint<'a> {
    fn new(
        timer: SweepTimer<'a>,
        registry: &'a KernelRegistry,
        wht: &'a WhtBenchKernels,
        seq_len: usize,
    ) -> Result<Self> {
        let device = timer.device;
        let kv_b_groups = MLA_KV_LORA_RANK.div_euclid(MLA_Q4_GROUP_SIZE);
        Ok(Self {
            timer,
            registry,
            wht,
            seq_len,
            q_buf: alloc_pattern_f32(device, MLA_NUM_HEADS * MLA_Q_HEAD_DIM, 0.03)?,
            q_latent_buf: alloc_pattern_f32(device, MLA_NUM_HEADS * MLA_KV_LORA_RANK, 0.02)?,
            dc_mean: alloc_pattern_f32(device, MLA_KV_LORA_RANK, 0.0)?,
            out_buf: device
                .storage::<f32>(MLA_NUM_HEADS * MLA_V_HEAD_DIM)
                .compute()?,
            kv_b_wq: alloc_pattern_u32(
                device,
                MLA_KV_B_ROWS * kv_b_groups * MLA_Q4_WORDS_PER_GROUP,
                0x7777_7777,
            )?,
            kv_b_sb: alloc_pattern_u32(device, MLA_KV_B_ROWS * kv_b_groups, 0x0000_3B80)?,
            quant_params: MlaKvQuantParams {
                seq_len: to_u32(seq_len, "mla seq_len")?,
                num_heads: to_u32(MLA_NUM_HEADS, "mla num_heads")?,
                kv_lora_rank: to_u32(MLA_KV_LORA_RANK, "mla kv_lora_rank")?,
                qk_nope_dim: to_u32(MLA_QK_NOPE_DIM, "mla qk_nope_dim")?,
                qk_rope_dim: to_u32(MLA_QK_ROPE_DIM, "mla qk_rope_dim")?,
                v_head_dim: to_u32(MLA_V_HEAD_DIM, "mla v_head_dim")?,
                scale: inv_sqrt_dim(MLA_Q_HEAD_DIM, "mla q head dim")?,
                kv_scale: 1.0,
            },
        })
    }

    /// Times the host reference absorbed `Bf16` decode on the CPU device.
    fn time_dense_bf16_cpu(&self) -> f64 {
        let q_host = vec![0.03_f32; MLA_NUM_HEADS * MLA_Q_HEAD_DIM];
        let kv_host = vec![0.02_f32; self.seq_len * (MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM)];
        let kv_b_host = vec![0.01_f32; MLA_KV_B_ROWS * MLA_KV_LORA_RANK];
        let mut out_host = vec![0.0_f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
        let geom = flm_ops::kernels::kv_precision::MlaKvGeom {
            num_heads: MLA_NUM_HEADS,
            kv_lora_rank: MLA_KV_LORA_RANK,
            qk_nope_dim: MLA_QK_NOPE_DIM,
            qk_rope_dim: MLA_QK_ROPE_DIM,
            v_head_dim: MLA_V_HEAD_DIM,
        };
        let effective_reps = self.timer.reps.max(1);
        let mut decode_once = || {
            flm_ops::kernels::kv_precision::mla_decode_absorbed_kv_cpu(
                &q_host,
                &kv_host,
                &kv_b_host,
                self.seq_len,
                geom,
                KvPrecision::Bf16,
                &mut out_host,
            );
        };
        for _ in 0..self.timer.warmup {
            decode_once();
        }
        let t0 = Instant::now();
        for _ in 0..effective_reps {
            decode_once();
        }
        (t0.elapsed().as_secs_f64() * MICROS_PER_SEC_F64) / usize_to_f64(effective_reps)
    }

    /// Times the GPU absorbed `Bf16` decode kernel against an `f32` `kv_b` projection.
    async fn time_dense_bf16_gpu(&self, bf16_words: usize) -> Result<f64> {
        let device = self.timer.device;
        let kv_bf16 = alloc_pattern_u32(device, bf16_words, 0x3C00_3C00)?;
        let kv_b_f32 = alloc_pattern_f32(device, MLA_KV_B_ROWS * MLA_KV_LORA_RANK, 0.01)?;
        self.timer
            .time(&[Stage {
                kernel: self.registry.mla_decode_absorbed_bf16.as_ref(),
                grid: Dispatch::linear(self.quant_params.num_heads),
                bindings: &[
                    Buf::F32(&self.q_buf),
                    Buf::U32(&kv_bf16),
                    Buf::F32(&kv_b_f32),
                    Buf::F32(&self.out_buf),
                ],
                params: bytemuck::bytes_of(&self.quant_params),
            }])
            .await
    }

    /// Times dense `WHT-KV4`, page scoring, page Top-K, and the sparse paged pipeline.
    async fn time_wht(&self, mla_wht_words: usize) -> Result<MlaWhtTimings> {
        let device = self.timer.device;
        let base = self.quant_params;
        let geom = SparseGeom::new()?;
        let kv_wht = alloc_pattern_u32(device, mla_wht_words, 0x3C00_3C00)?;
        let dense_params = MlaWhtKv4Params {
            seq_len: base.seq_len,
            num_heads: base.num_heads,
            qk_nope_dim: base.qk_nope_dim,
            v_head_dim: base.v_head_dim,
            scale: base.scale,
            softcap: 0.0,
            sliding_window: 0,
            flags: WHT_ATTN_FLAG_USE_Q4_KVB,
            sink_logit: 0.0,
            cap_tokens: 0,
            anchor_tokens: 0,
            recent_window: 0,
            page_tokens: 0,
            num_selected_pages: 0,
            selected_pages_stride: 0,
            pad0: 0,
        };
        let attn_grid = Dispatch::linear(base.num_heads);
        let dense_us = self
            .timer
            .time(&[Stage {
                kernel: self.wht.mla_dense_q4.as_ref(),
                grid: attn_grid,
                bindings: &[
                    Buf::F32(&self.q_buf),
                    Buf::U32(&kv_wht),
                    Buf::F32(&self.dc_mean),
                    Buf::U32(&self.kv_b_wq),
                    Buf::U32(&self.kv_b_sb),
                    Buf::F32(&self.out_buf),
                ],
                params: bytemuck::bytes_of(&dense_params),
            }])
            .await?;

        let far_pages = far_page_count(self.seq_len);
        let sketch_words = wht_sketch_2bit_words_for_elements(MLA_KV_LORA_RANK);
        let sketch_buf = alloc_pattern_u32(device, self.seq_len * sketch_words, 0x3C00_3C00)?;
        let scores_buf = device.storage::<f32>(far_pages).compute()?;
        let selected_buf = device.storage::<u32>(BENCH_SPARSE_TOP_K_PAGES).compute()?;
        let score_params = WhtPageScoreParams {
            seq_len: base.seq_len,
            num_heads: base.num_heads,
            num_kv_groups: 1,
            head_dim: base.kv_lora_rank,
            anchor_tokens: geom.anchor_tokens,
            recent_window: geom.recent_window,
            page_tokens: geom.page_tokens,
            score_stride: to_u32(far_pages, "mla far_pages")?,
            cap_tokens: 0,
            sketch_words_per_token: to_u32(sketch_words, "mla sketch_words")?,
            sketch_words_per_group: to_u32(sketch_words, "mla sketch_words_group")?,
            flags: 0,
        };
        let topk_params = geom.topk_params(base.seq_len, 1, score_params.score_stride);
        let sparse_params = MlaWhtKv4Params {
            anchor_tokens: geom.anchor_tokens,
            recent_window: geom.recent_window,
            page_tokens: geom.page_tokens,
            num_selected_pages: geom.top_k_pages,
            selected_pages_stride: geom.top_k_pages,
            ..dense_params
        };
        let score = Stage {
            kernel: self.wht.page_score.as_ref(),
            grid: Dispatch::xy(score_params.score_stride, 1),
            bindings: &[
                Buf::F32(&self.q_latent_buf),
                Buf::U32(&sketch_buf),
                Buf::F32(&scores_buf),
            ],
            params: bytemuck::bytes_of(&score_params),
        };
        let topk = Stage {
            kernel: self.wht.page_topk.as_ref(),
            grid: Dispatch::linear(1),
            bindings: &[Buf::F32(&scores_buf), Buf::U32(&selected_buf)],
            params: bytemuck::bytes_of(&topk_params),
        };
        let sparse_attn = Stage {
            kernel: self.wht.mla_sparse_q4.as_ref(),
            grid: attn_grid,
            bindings: &[
                Buf::F32(&self.q_buf),
                Buf::U32(&kv_wht),
                Buf::F32(&self.dc_mean),
                Buf::U32(&self.kv_b_wq),
                Buf::U32(&self.kv_b_sb),
                Buf::F32(&self.out_buf),
                Buf::U32(&selected_buf),
            ],
            params: bytemuck::bytes_of(&sparse_params),
        };
        Ok(MlaWhtTimings {
            dense: dense_us,
            score: self.timer.time(&[score]).await?,
            topk: self.timer.time(&[topk]).await?,
            sparse: self.timer.time(&[score, topk, sparse_attn]).await?,
        })
    }
}

async fn benchmark_mla_point(
    timer: SweepTimer<'_>,
    registry: &KernelRegistry,
    wht: &WhtBenchKernels,
    seq_len: usize,
) -> Result<MlaDecodeSweepPoint> {
    let device = timer.device;
    let point = MlaPoint::new(timer, registry, wht, seq_len)?;
    let mut skipped = Vec::new();

    let is_cpu = device.as_any().is::<flm_ops::device::cpu::CpuDevice>();
    let bf16_words = seq_len
        .saturating_mul(KvPrecision::Bf16.words_for_elements(MLA_KV_LORA_RANK + MLA_QK_ROPE_DIM));
    let kv_b_f32_bytes = MLA_KV_B_ROWS * MLA_KV_LORA_RANK * size_of::<f32>();
    let dense_bf16_us = if is_cpu {
        Some(point.time_dense_bf16_cpu())
    } else if fits_device_limits(device.as_ref(), bf16_words * U32_BYTES)
        && fits_device_limits(device.as_ref(), kv_b_f32_bytes)
    {
        Some(point.time_dense_bf16_gpu(bf16_words).await?)
    } else {
        skipped.push("bf16>limit");
        None
    };

    let mla_wht_bytes = seq_len.saturating_mul(mla_wht_kv4_bytes_per_token(
        MLA_KV_LORA_RANK,
        MLA_QK_ROPE_DIM,
    ));
    let mla_wht_words =
        seq_len.saturating_mul(mla_wht_kv4_token_words(MLA_KV_LORA_RANK, MLA_QK_ROPE_DIM));
    let wht_timings = if fits_device_limits(device.as_ref(), mla_wht_bytes) {
        Some(point.time_wht(mla_wht_words).await?)
    } else {
        skipped.push("wht_kv4>limit");
        None
    };

    Ok(MlaDecodeSweepPoint {
        seq_len,
        dense_bf16_us,
        dense_wht_kv4_us: wht_timings.as_ref().map(|t| t.dense),
        sparse_wht_kv4_us: wht_timings.as_ref().map(|t| t.sparse),
        wht_page_score_us: wht_timings.as_ref().map(|t| t.score),
        wht_page_topk_us: wht_timings.as_ref().map(|t| t.topk),
        skipped_reason: (!skipped.is_empty()).then(|| skipped.join(", ")),
    })
}

/// Runs the complete `WHT-KV4` & `WHT-2bit` sparse KV cache benchmark suite on `device`.
///
/// # Errors
///
/// Returns [`Error`] if configuration is invalid (`reps == 0`), kernel compilation fails, or
/// any compute/cold-store/cartridge step fails.
pub fn run_kv_cache_benchmark(
    device: &Arc<dyn ComputeDevice>,
    cfg: &KvCacheBenchConfig,
) -> Result<KvCacheBenchReport> {
    #[cfg(all(target_arch = "wasm32", feature = "wgpu"))]
    {
        tracing::trace!(
            device = device.name(),
            reps = cfg.reps,
            "synchronous run_kv_cache_benchmark unavailable on wasm32"
        );
        Err(Error::Compute(
            "synchronous run_kv_cache_benchmark is unsupported on wasm32; call run_kv_cache_benchmark_async"
                .to_owned(),
        ))
    }
    #[cfg(not(all(target_arch = "wasm32", feature = "wgpu")))]
    {
        use std::{
            future::Future as _,
            pin::pin,
            task::{Context, Poll, Waker},
        };
        let mut fut = pin!(run_kv_cache_benchmark_async(device, cfg));
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(result) => result,
            Poll::Pending => Err(Error::Compute(
                "run_kv_cache_benchmark future unexpectedly yielded Pending on native host"
                    .to_owned(),
            )),
        }
    }
}

/// Async entry point executing the full `WHT-KV4` & `WHT-2bit` sparse KV benchmark suite,
/// awaiting WebGPU queue fences cleanly on `wasm32` (`Track L197.B-2`).
///
/// # Errors
///
/// Returns [`Error`] if configuration validation, shader compilation, dispatch, or I/O fails.
pub async fn run_kv_cache_benchmark_async(
    device: &Arc<dyn ComputeDevice>,
    cfg: &KvCacheBenchConfig,
) -> Result<KvCacheBenchReport> {
    if cfg.reps == 0 {
        return Err(Error::InvalidArgument(
            "KvCacheBenchConfig.reps must be >= 1".to_owned(),
        ));
    }
    let caps = device.caps();
    let registry = KernelRegistry::new(Arc::clone(device))?;
    let wht_kernels = WhtBenchKernels::compile(device)?;

    let timer = SweepTimer {
        device,
        warmup: cfg.warmup,
        reps: cfg.reps,
    };
    let footprints = compute_kv_footprints();
    let mut gqa_decode_sweep = Vec::with_capacity(cfg.seq_lens.len());
    let mut mla_decode_sweep = Vec::with_capacity(cfg.seq_lens.len());
    for &seq_len in &cfg.seq_lens {
        if seq_len == 0 {
            return Err(Error::InvalidArgument(
                "KvCacheBenchConfig.seq_lens entries must be >= 1".to_owned(),
            ));
        }
        gqa_decode_sweep.push(benchmark_gqa_point(timer, &registry, &wht_kernels, seq_len).await?);
        mla_decode_sweep.push(benchmark_mla_point(timer, &registry, &wht_kernels, seq_len).await?);
    }

    let pack_throughput = benchmark_pack_throughput(device, cfg.warmup, cfg.reps).await?;
    let quality = run_quality_suite()?;
    let cold_and_cartridge = run_cold_and_cartridge_suite(cfg.cold_dir.as_deref())?;

    Ok(KvCacheBenchReport {
        device_name: device.name().to_owned(),
        backend_kind: device_backend_label(device),
        max_storage_buffer_binding_size: caps.max_storage_buffer_range,
        max_buffer_size: caps.max_buffer_size,
        config: cfg.clone(),
        footprints,
        gqa_decode_sweep,
        mla_decode_sweep,
        pack_throughput,
        quality,
        cold_and_cartridge,
    })
}
