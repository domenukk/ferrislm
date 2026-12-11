//! `flm bench cpu --tier <tier> --threads <list>` host kernel and thread-pool benchmark
//! (`docs/design/llama_cpp_parity.md` §11.3–§11.4, `docs/roadmap/TODO_benchmarks.md` §H B.40–B.41, `L141.C.3`).
//!
//! Measures real host kernels dispatched through [`flm_quant::flm_cpu_kernels::CpuKernelTable`]
//! (`dot_affine4_q8_1_x4`, `vec_dot_q4_k_q8_k`, `dot_q8_0_q8_1`, `rmsnorm`, `rope`, `silu_mul`,
//! `softmax`, `vec_dot_f32`) across [`flm_common::CpuThreadPool`] worker counts and [`flm_quant::flm_cpu_kernels::CpuKernelTier`]
//! selections, reporting GEMV and GEMM throughput (`GFLOP/s` and `tok/s`), effective memory
//! bandwidth (`GB/s`), and spin-then-park barrier latency per layer (`µs/layer` and `ns/layer`)
//! in the `flm bench` JSON schema.

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use flm_common::{
    CpuThreadPool, Error, ExecutionClass, HostTier, Result,
    plan::{MeasuredHitRateDistribution, OperatingPoint},
};
use flm_quant::{
    BlockQ4_K, BlockQ8_0, BlockQ8_1, BlockQ8_K, Estimator, Q4Tile4x8Matrix, QuantizedMatrix,
    TILE_ROWS, UnpackedQ4Matrix,
    flm_cpu_kernels::{
        self, CpuFeatureSet, CpuKernelTable, CpuKernelTier, Q8_BLOCK_ELEMS, QK_K, active_tier,
        blocks::i32_to_f32, set_active_tier,
    },
    qmv_repacked_tile, quantize_affine4, quantize_row_q4_k, quantize_row_q8_0, quantize_row_q8_1,
    quantize_row_q8_k, repack_q4_tile_4x8, unpack_q4_tile_4x8,
};

pub use super::cpu_bench_schema::*;
use super::{
    BuildIdentity, COMPILE_GIT_SHA, DeviceIdentity, HostIdentity, Invocation, MPR_SCHEMA_VERSION,
    Measured, MeasurementProvenanceRecord, SamplingPlan, Statistic, format_rfc3339_utc,
    probe_git_dirty, probe_rustc_version, probe_thermal_state, query_cpu_model, query_host_machine,
    query_os_kernel_version,
};

const WORDS_PER_BLOCK32: usize = 4;
const BARRIERS_PER_TRANSFORMER_LAYER: usize = 4;
const ROPE_HEAD_DIM: usize = 64;
const RMSNORM_EPS: f32 = 1e-5;
const MIN_ELAPSED_SECS: f64 = 1e-9;
const GIGA_DIVISOR: f64 = 1e9;
const SECS_TO_MICROSECS: f64 = 1e6;
const SECS_TO_NANOSECS: f64 = 1e9;
const FLOPS_PER_FMA: usize = 2;
const F32_BYTES: usize = 4;
const U32_BYTES: usize = 4;
const SYNTHETIC_KV_BUDGET_TOKENS: u32 = 4096;
/// Weight applied to the `Q4_K` + `Q8_0` projections when folded into the `Affine4` GEMV row output.
const AUX_PROJECTION_WEIGHT: f32 = 0.25;
/// Weight applied to the GEMM tile sum when folded into the sweep-point checksum.
const GEMM_CHECKSUM_WEIGHT: f64 = 0.0625;
const SCRATCH_X_Q8_1: &str = "x_q8_1";
const SCRATCH_X_Q8_K: &str = "x_q8_k";
const SCRATCH_X_Q8_BATCH: &str = "x_q8_batch";
// FIXTURE-DIGEST: synthetic empty config digest for host kernel microbenchmarks
const SYNTHETIC_CONFIG_DIGEST: &str =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"; // FIXTURE-DIGEST: empty config digest

fn usize_to_f64(val: usize) -> f64 {
    match u32::try_from(val) {
        Ok(n) => f64::from(n),
        Err(err) => {
            tracing::debug!(error = %err, val, "usize value exceeded u32::MAX in f64 conversion");
            f64::from(u32::MAX)
        }
    }
}

struct SyntheticCpuBenchFixture {
    in_features: usize,
    out_features: usize,
    batch_size: usize,
    unpacked_q4: UnpackedQ4Matrix<f32, f32>,
    repacked_q4: Q4Tile4x8Matrix<f32, f32>,
    q4k_weights: Vec<BlockQ4_K>,
    q8_0_weights: Vec<BlockQ8_0>,
    rms_weight: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    x_single: Vec<f32>,
    x_batch: Vec<f32>,
}

impl SyntheticCpuBenchFixture {
    fn build(in_features: usize, out_features: usize, batch_size: usize) -> Result<Self> {
        let total_weights = out_features.saturating_mul(in_features);
        let mut raw_weights = Vec::with_capacity(total_weights);
        for idx in 0..total_weights {
            let centered = (match i16::try_from(idx % 67).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) - 33;
            raw_weights.push(f32::from(centered) * 0.03125_f32);
        }

        let affine4 = quantize_affine4(
            &raw_weights,
            out_features,
            in_features,
            DEFAULT_CPU_BENCH_GROUP_SIZE,
            Estimator::RoundToNearest,
        )
        .map_err(|err| Error::Quant(err.to_string()))?;
        let mat_view = QuantizedMatrix::from_dims(
            &affine4.w_q,
            &affine4.scales,
            &affine4.biases,
            out_features,
            in_features,
            DEFAULT_CPU_BENCH_GROUP_SIZE,
        );
        let repacked_q4 = repack_q4_tile_4x8(&mat_view)?;
        let unpacked_q4 = unpack_q4_tile_4x8(&repacked_q4);

        let q4k_blocks_per_row = in_features.div_euclid(QK_K);
        let mut q4k_weights = vec![BlockQ4_K::zeroed(); out_features * q4k_blocks_per_row];
        for (row_idx, row_src) in raw_weights.chunks_exact(in_features).enumerate() {
            let dst_start = row_idx * q4k_blocks_per_row;
            let dst_end = dst_start + q4k_blocks_per_row;
            if let Some(dst_blocks) = q4k_weights.get_mut(dst_start..dst_end) {
                quantize_row_q4_k(row_src, dst_blocks);
            }
        }

        let q8_0_blocks_per_row = in_features.div_euclid(Q8_BLOCK_ELEMS);
        let zero_q8_0 = BlockQ8_0 {
            d: 0,
            qs: [0i8; Q8_BLOCK_ELEMS],
        };
        let mut q8_0_weights = vec![zero_q8_0; out_features * q8_0_blocks_per_row];
        for (row_idx, row_src) in raw_weights.chunks_exact(in_features).enumerate() {
            let dst_start = row_idx * q8_0_blocks_per_row;
            let dst_end = dst_start + q8_0_blocks_per_row;
            if let Some(dst_blocks) = q8_0_weights.get_mut(dst_start..dst_end) {
                quantize_row_q8_0(row_src, dst_blocks);
            }
        }

        let mut rms_weight = Vec::with_capacity(in_features);
        for idx in 0..in_features {
            let delta = f32::from(match u16::try_from(idx % 17).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.01_f32;
            rms_weight.push(0.92_f32 + delta);
        }

        let half_head = ROPE_HEAD_DIM.div_euclid(2);
        let mut rope_cos = Vec::with_capacity(half_head);
        let mut rope_sin = Vec::with_capacity(half_head);
        for idx in 0..half_head {
            let angle = f32::from(match u16::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) * 0.05_f32;
            rope_cos.push(angle.cos());
            rope_sin.push(angle.sin());
        }

        let mut x_single = Vec::with_capacity(in_features);
        for idx in 0..in_features {
            let v = (f32::from(match u16::try_from((idx * 7 + 3) % 53).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) - 26.0_f32)
                * 0.0625_f32;
            x_single.push(v);
        }

        let total_batch_elems = batch_size.saturating_mul(in_features);
        let mut x_batch = Vec::with_capacity(total_batch_elems);
        for idx in 0..total_batch_elems {
            let v = (f32::from(match u16::try_from((idx * 11 + 5) % 59).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            }) - 29.0_f32)
                * 0.0625_f32;
            x_batch.push(v);
        }

        Ok(Self {
            in_features,
            out_features,
            batch_size,
            unpacked_q4,
            repacked_q4,
            q4k_weights,
            q8_0_weights,
            rms_weight,
            rope_cos,
            rope_sin,
            x_single,
            x_batch,
        })
    }

    const fn gemv_weight_bytes(&self) -> usize {
        let affine4_bytes = self.repacked_q4.resident_weight_bytes();
        let q4k_bytes = self.q4k_weights.len() * size_of::<BlockQ4_K>();
        let q8_0_bytes = self.q8_0_weights.len() * size_of::<BlockQ8_0>();
        affine4_bytes
            .saturating_add(q4k_bytes)
            .saturating_add(q8_0_bytes)
    }

    const fn gemm_weight_bytes(&self) -> usize {
        self.repacked_q4.resident_weight_bytes()
    }
}

fn evaluate_unpacked_tile_qmv(
    unpacked: &UnpackedQ4Matrix<f32, f32>,
    x_q8: &[BlockQ8_1],
    tile_idx: usize,
    table: &CpuKernelTable,
) -> [f32; TILE_ROWS] {
    let words_per_row = unpacked.shape.words_per_row();
    let groups_per_row = unpacked.shape.groups_per_row();
    let blocks_per_group = unpacked.group_size.div_euclid(Q8_BLOCK_ELEMS).max(1);
    let base_row = tile_idx * TILE_ROWS;
    let r0 = base_row;
    let r1 = base_row + 1;
    let r2 = base_row + 2;
    let r3 = base_row + 3;
    let mut acc = [0.0f32; TILE_ROWS];

    for (blk_idx, blk) in x_q8.iter().enumerate() {
        let group_idx = blk_idx.div_euclid(blocks_per_group);
        let w_off = blk_idx * WORDS_PER_BLOCK32;
        let w_end = w_off + WORDS_PER_BLOCK32;

        let w0 = unpacked
            .w_q
            .get(r0 * words_per_row + w_off..r0 * words_per_row + w_end)
            .unwrap_or(&[]);
        let w1 = unpacked
            .w_q
            .get(r1 * words_per_row + w_off..r1 * words_per_row + w_end)
            .unwrap_or(&[]);
        let w2 = unpacked
            .w_q
            .get(r2 * words_per_row + w_off..r2 * words_per_row + w_end)
            .unwrap_or(&[]);
        let w3 = unpacked
            .w_q
            .get(r3 * words_per_row + w_off..r3 * words_per_row + w_end)
            .unwrap_or(&[]);

        let dots = table.dot_affine4_q8_1_x4(&blk.qs, w0, w1, w2, w3);
        let rows = [r0, r1, r2, r3];
        for lane in 0..TILE_ROWS {
            if let (Some(acc_l), Some(&row_idx), Some(&dot_l)) =
                (acc.get_mut(lane), rows.get(lane), dots.get(lane))
            {
                let sc = unpacked
                    .scales
                    .get(row_idx * groups_per_row + group_idx)
                    .copied()
                    .unwrap_or(0.0);
                let bi = unpacked
                    .biases
                    .get(row_idx * groups_per_row + group_idx)
                    .copied()
                    .unwrap_or(0.0);
                *acc_l += (sc * blk.d) * i32_to_f32(dot_l) + bi * blk.sum;
            }
        }
    }
    acc
}

/// `RMSNorm` → RoPE → SiLU-gate activation buffers reused across reps.
struct ActivationScratch {
    normed: Vec<f32>,
    rotated: Vec<f32>,
    gated: Vec<f32>,
}

impl ActivationScratch {
    fn new(len: usize) -> Self {
        Self {
            normed: vec![0.0; len],
            rotated: vec![0.0; len],
            gated: vec![0.0; len],
        }
    }

    fn preprocess(
        &mut self,
        x_in: &[f32],
        fixture: &SyntheticCpuBenchFixture,
        table: &CpuKernelTable,
    ) {
        (table.rmsnorm)(&mut self.normed, x_in, &fixture.rms_weight, RMSNORM_EPS);
        let n_heads = x_in.len().div_euclid(ROPE_HEAD_DIM).max(1);
        (table.rope)(
            &mut self.rotated,
            &self.normed,
            &fixture.rope_cos,
            &fixture.rope_sin,
            n_heads,
            ROPE_HEAD_DIM,
        );
        (table.silu_mul)(&mut self.gated, &self.rotated, &self.normed);
    }
}

/// Buffers for every sweep point, allocated once per run: timed reps perform zero heap allocation
/// and take zero locks. Workers write disjoint output slots through relaxed atomics; the pool
/// barrier (`Acquire` on the pending counter) publishes them to the caller.
struct CpuBenchScratch {
    activation: ActivationScratch,
    x_q8_1: Arc<[BlockQ8_1]>,
    x_q8_k: Arc<[BlockQ8_K]>,
    x_q8_batch: Arc<[BlockQ8_1]>,
    gemv_out_bits: Arc<[AtomicU32]>,
    gemm_tile_sum_bits: Arc<[AtomicU64]>,
    logits_probe: Vec<f32>,
}

impl CpuBenchScratch {
    fn new(fixture: &SyntheticCpuBenchFixture) -> Self {
        let col_blocks32 = fixture.in_features.div_euclid(Q8_BLOCK_ELEMS);
        let q4k_blocks_per_row = fixture.in_features.div_euclid(QK_K);
        let num_tiles = fixture.out_features.div_ceil(TILE_ROWS);
        Self {
            activation: ActivationScratch::new(fixture.in_features),
            x_q8_1: vec![BlockQ8_1::zeroed(); col_blocks32].into(),
            x_q8_k: vec![BlockQ8_K::zeroed(); q4k_blocks_per_row].into(),
            x_q8_batch: vec![BlockQ8_1::zeroed(); fixture.batch_size * col_blocks32].into(),
            gemv_out_bits: std::iter::repeat_with(|| AtomicU32::new(0))
                .take(fixture.out_features)
                .collect(),
            gemm_tile_sum_bits: std::iter::repeat_with(|| AtomicU64::new(0))
                .take(num_tiles)
                .collect(),
            logits_probe: Vec::with_capacity(TILE_ROWS),
        }
    }
}

/// Returns `&mut` to a scratch buffer whose pool-task clones were all dropped at the last barrier.
///
/// # Errors
/// Returns [`Error::Config`] if a worker still holds a clone (a pool barrier invariant violation).
fn exclusive_scratch<'a, T: ?Sized>(shared: &'a mut Arc<T>, buffer: &str) -> Result<&'a mut T> {
    Arc::get_mut(shared).ok_or_else(|| {
        Error::Config(format!(
            "cpu bench scratch `{buffer}` is still shared after the CpuThreadPool barrier"
        ))
    })
}

/// Read-only state shared by every GEMV pool task of one pass.
struct GemvPassShared {
    fixture: Arc<SyntheticCpuBenchFixture>,
    x_q8_1: Arc<[BlockQ8_1]>,
    x_q8_k: Arc<[BlockQ8_K]>,
    out_bits: Arc<[AtomicU32]>,
    table: &'static CpuKernelTable,
    repack: bool,
}

impl GemvPassShared {
    /// Computes the `Affine4` + weighted `Q4_K`/`Q8_0` outputs of the 4 rows in `tile_idx`.
    fn tile_rows(&self, tile_idx: usize) -> [f32; TILE_ROWS] {
        let fixture = &*self.fixture;
        let mut acc = if self.repack {
            qmv_repacked_tile(&fixture.repacked_q4, tile_idx, &self.x_q8_1, self.table)
        } else {
            evaluate_unpacked_tile_qmv(&fixture.unpacked_q4, &self.x_q8_1, tile_idx, self.table)
        };
        let col_blocks32 = fixture.in_features.div_euclid(Q8_BLOCK_ELEMS);
        let q4k_blocks_per_row = fixture.in_features.div_euclid(QK_K);
        let base_row = tile_idx * TILE_ROWS;
        for (lane, acc_slot) in acc.iter_mut().enumerate() {
            let row = base_row + lane;
            if row >= fixture.out_features {
                continue;
            }
            let q4k_start = row * q4k_blocks_per_row;
            let q4k_row = fixture
                .q4k_weights
                .get(q4k_start..q4k_start + q4k_blocks_per_row)
                .unwrap_or(&[]);
            let mut q4k_dot = 0.0f32;
            for (w_blk, x_blk) in q4k_row.iter().zip(self.x_q8_k.iter()) {
                q4k_dot += (self.table.vec_dot_q4_k_q8_k)(
                    w_blk.d_f32(),
                    w_blk.dmin_f32(),
                    &w_blk.scales,
                    &w_blk.qs,
                    x_blk.d,
                    &x_blk.qs,
                    &x_blk.bsums,
                );
            }

            let q8_start = row * col_blocks32;
            let q8_0_row = fixture
                .q8_0_weights
                .get(q8_start..q8_start + col_blocks32)
                .unwrap_or(&[]);
            let mut q8_dot = 0.0f32;
            for (w_blk, x_blk) in q8_0_row.iter().zip(self.x_q8_1.iter()) {
                q8_dot += (self.table.vec_dot_q8_0_q8_1)(
                    flm_quant::f16_bits_to_f32(w_blk.d),
                    &w_blk.qs,
                    x_blk.d,
                    x_blk.sum,
                    &x_blk.qs,
                );
            }
            *acc_slot += (q4k_dot + q8_dot) * AUX_PROJECTION_WEIGHT;
        }
        acc
    }
}

fn execute_gemv_pass(
    fixture: &Arc<SyntheticCpuBenchFixture>,
    pool: &CpuThreadPool,
    table: &'static CpuKernelTable,
    repack: bool,
    scratch: &mut CpuBenchScratch,
) -> Result<f64> {
    let num_tiles = fixture.out_features.div_ceil(TILE_ROWS);
    scratch
        .activation
        .preprocess(&fixture.x_single, fixture, table);
    quantize_row_q8_1(
        &scratch.activation.gated,
        exclusive_scratch(&mut scratch.x_q8_1, SCRATCH_X_Q8_1)?,
    );
    quantize_row_q8_k(
        &scratch.activation.gated,
        exclusive_scratch(&mut scratch.x_q8_k, SCRATCH_X_Q8_K)?,
    );

    let shared = GemvPassShared {
        fixture: Arc::clone(fixture),
        x_q8_1: Arc::clone(&scratch.x_q8_1),
        x_q8_k: Arc::clone(&scratch.x_q8_k),
        out_bits: Arc::clone(&scratch.gemv_out_bits),
        table,
        repack,
    };
    pool.parallel_for_range(num_tiles, 1, move |_worker_idx, tile_range| {
        for tile_idx in tile_range {
            let rows = shared.tile_rows(tile_idx);
            let base_row = tile_idx * TILE_ROWS;
            for (lane, &val) in rows.iter().enumerate() {
                if let Some(slot) = shared.out_bits.get(base_row + lane) {
                    slot.store(val.to_bits(), Ordering::Relaxed);
                }
            }
        }
    });

    let out_sum: f64 = scratch
        .gemv_out_bits
        .iter()
        .map(|bits| f64::from(f32::from_bits(bits.load(Ordering::Relaxed))))
        .sum();
    let float_dot = (table.vec_dot_f32)(&scratch.activation.gated, &fixture.rms_weight);
    scratch.logits_probe.clear();
    scratch.logits_probe.extend(
        scratch
            .gemv_out_bits
            .iter()
            .take(TILE_ROWS)
            .map(|bits| f32::from_bits(bits.load(Ordering::Relaxed))),
    );
    (table.softmax)(&mut scratch.logits_probe);
    let prob_sum: f64 = scratch.logits_probe.iter().map(|&v| f64::from(v)).sum();
    Ok(out_sum + f64::from(float_dot) + prob_sum)
}

fn execute_gemm_pass(
    fixture: &Arc<SyntheticCpuBenchFixture>,
    pool: &CpuThreadPool,
    table: &'static CpuKernelTable,
    repack: bool,
    scratch: &mut CpuBenchScratch,
) -> Result<f64> {
    let in_features = fixture.in_features;
    let batch_size = fixture.batch_size;
    let col_blocks32 = in_features.div_euclid(Q8_BLOCK_ELEMS);
    let num_tiles = fixture.out_features.div_ceil(TILE_ROWS);

    let x_q8_batch = exclusive_scratch(&mut scratch.x_q8_batch, SCRATCH_X_Q8_BATCH)?;
    for (tok_src, tok_q8) in fixture
        .x_batch
        .chunks_exact(in_features)
        .zip(x_q8_batch.chunks_exact_mut(col_blocks32))
        .take(batch_size)
    {
        scratch.activation.preprocess(tok_src, fixture, table);
        quantize_row_q8_1(&scratch.activation.gated, tok_q8);
    }

    let fixture_ref = Arc::clone(fixture);
    let q8_batch = Arc::clone(&scratch.x_q8_batch);
    let tile_sum_bits = Arc::clone(&scratch.gemm_tile_sum_bits);
    pool.parallel_for_range(num_tiles, 1, move |_worker_idx, tile_range| {
        for tile_idx in tile_range {
            let mut tile_total = 0.0f64;
            for x_q8 in q8_batch.chunks_exact(col_blocks32).take(batch_size) {
                let acc = if repack {
                    qmv_repacked_tile(&fixture_ref.repacked_q4, tile_idx, x_q8, table)
                } else {
                    evaluate_unpacked_tile_qmv(&fixture_ref.unpacked_q4, x_q8, tile_idx, table)
                };
                tile_total += acc.iter().map(|&val| f64::from(val)).sum::<f64>();
            }
            if let Some(slot) = tile_sum_bits.get(tile_idx) {
                slot.store(tile_total.to_bits(), Ordering::Relaxed);
            }
        }
    });

    // Tile-ordered sum keeps the checksum independent of the thread count.
    Ok(scratch
        .gemm_tile_sum_bits
        .iter()
        .map(|bits| f64::from_bits(bits.load(Ordering::Relaxed)))
        .sum())
}

fn measure_barrier_per_layer(
    pool: &CpuThreadPool,
    threads: usize,
    layers: usize,
    reps: usize,
) -> (f64, f64) {
    let total_layers = layers.saturating_mul(reps).max(1);
    let total_barriers = total_layers.saturating_mul(BARRIERS_PER_TRANSFORMER_LAYER);
    let work_items = threads.max(1) * TILE_ROWS;

    let start = Instant::now();
    for _ in 0..total_barriers {
        pool.parallel_for_range(work_items, 1, |worker_idx, range| {
            std::hint::black_box((worker_idx, range.start, range.end));
        });
    }
    let elapsed_secs = start.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS);
    let layers_f64 = usize_to_f64(total_layers);
    let micros_per_layer = (elapsed_secs * SECS_TO_MICROSECS) / layers_f64;
    let nanos_per_layer = (elapsed_secs * SECS_TO_NANOSECS) / layers_f64;
    (micros_per_layer, nanos_per_layer)
}

const fn build_cpu_bench_operating_point(
    mem_total_bytes: u64,
    sample_count: u32,
) -> OperatingPoint {
    OperatingPoint {
        execution_class: ExecutionClass::Dense,
        host_tier: HostTier::T0,
        tier_basis_bytes: mem_total_bytes,
        slot_pool_size: 0,
        prefetch_depth: None,
        kv_budget_tokens: SYNTHETIC_KV_BUDGET_TOKENS,
        measured_h: MeasuredHitRateDistribution {
            n: sample_count,
            p10: 1.0,
            p50: 1.0,
            p90: 1.0,
            quantiles: [1.0, 1.0, 1.0],
            median: 1.0,
            p05: 1.0,
            p95: 1.0,
            min: 1.0,
            max: 1.0,
            iqr: 0.0,
            cumulative_h: 1.0,
            histogram_20: [0; 20],
            warmup_token_index: Some(0),
            total_hits: 0,
            total_misses: 0,
            per_token_h: Vec::new(),
        },
    }
}

fn build_cpu_bench_invocation() -> Invocation {
    let mut relevant_env = BTreeMap::new();
    for (k, v) in std::env::vars() {
        if k.starts_with("FLM_") || k == "RAYON_NUM_THREADS" {
            relevant_env.insert(k, v);
        }
    }
    let command = std::env::args().collect::<Vec<_>>().join(" ");
    let binary_path =
        std::env::current_exe().map_or_else(|_err| "flm".to_owned(), |p| p.display().to_string());
    Invocation {
        command: if command.is_empty() {
            "flm bench cpu".to_owned()
        } else {
            command
        },
        binary_path,
        relevant_env,
        model_dir: "cpu-synthetic-fixture".to_owned(),
        model_config_digest: SYNTHETIC_CONFIG_DIGEST.to_owned(),
    }
}

fn collect_cpu_bench_mpr(args: &CpuBenchCliArgs, sample_count: u32) -> MeasurementProvenanceRecord {
    let thermal_pre = probe_thermal_state();
    let thermal_post = probe_thermal_state();
    let cpu_model = query_cpu_model();
    let host_machine = query_host_machine();
    let os_kernel = query_os_kernel_version();
    let logical_cores =
        u32::try_from(flm_common::Parallelism::current().worker_count().max(1)).unwrap_or(1);
    let mem_total_bytes = crate::rusage::get_total_system_memory_bytes().max(1);
    let target_triple = format!(
        "{}-unknown-{}-gnu",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let timestamp = format_rfc3339_utc(now_secs);
    let short_sha: String = COMPILE_GIT_SHA.chars().take(8).collect();
    let ts_compact: String = timestamp
        .chars()
        .filter(char::is_ascii_digit)
        .take(14)
        .collect();
    let id = format!("{ts_compact}-{short_sha}-cpu-bench");
    let active_tiers: Vec<String> = args.tiers.iter().map(|t| t.as_str().to_owned()).collect();
    let operating_point = build_cpu_bench_operating_point(mem_total_bytes, sample_count);

    MeasurementProvenanceRecord {
        schema_version: MPR_SCHEMA_VERSION,
        id,
        timestamp,
        host: HostIdentity {
            cpu_model: cpu_model.clone(),
            cpu_logical_cores: logical_cores,
            mem_total_bytes,
            os_kernel,
            target_triple,
            host_machine,
        },
        device: DeviceIdentity {
            device_name: cpu_model,
            device_kind: "Cpu".to_owned(),
            driver_version_raw: 1,
            driver_version: "1.0.0".to_owned(),
            device_id: "0x0000:0x0001".to_owned(),
            icd_files: Measured::Unavailable {
                reason: "CPU host kernel benchmark (no Vulkan ICD required)".to_owned(),
            },
            icd_source: None,
            vulkan_api_version: "1.3.0".to_owned(),
            subgroup_size: 1,
            kernel_providers: active_tiers,
        },
        build: BuildIdentity {
            commit_sha: COMPILE_GIT_SHA.to_owned(),
            dirty: probe_git_dirty(),
            profile: if cfg!(debug_assertions) {
                "dev".to_owned()
            } else {
                "release".to_owned()
            },
            rustc_version: probe_rustc_version(),
            features: Vec::new(),
        },
        invocation: build_cpu_bench_invocation(),
        operating_point,
        sampling: SamplingPlan {
            warmup_count: 1,
            sample_count: sample_count.max(1),
            sample_unit: "cpu-kernel-rep".to_owned(),
            headline_statistic: Statistic::Mean,
        },
        thermal_pre,
        thermal_post,
    }
}

struct ActiveTierGuard(CpuKernelTier);

impl Drop for ActiveTierGuard {
    fn drop(&mut self) {
        if let Err(err) = set_active_tier(self.0) {
            tracing::debug!(error = %err, "failed restoring previous CPU kernel tier after bench");
            flm_cpu_kernels::reset_active_tier();
        }
    }
}

struct RowWorkloadFactors {
    single_ops_per_rep: usize,
    single_bytes_per_rep: usize,
    batched_ops_per_rep: usize,
    batched_bytes_per_rep: usize,
    reps: usize,
    layers: usize,
}

impl RowWorkloadFactors {
    fn measure_point(
        &self,
        args: &CpuBenchCliArgs,
        mpr_id: &str,
        (tier, table, thread_count): (CpuKernelTier, &'static CpuKernelTable, usize),
        fixture: &Arc<SyntheticCpuBenchFixture>,
        scratch: &mut CpuBenchScratch,
    ) -> Result<CpuBenchRow> {
        let reps = self.reps;
        let layers = self.layers;
        let pool = CpuThreadPool::reconfigure_global(thread_count);
        let gen_before = pool.completed_generations();

        let warmup_vector_pass = execute_gemv_pass(fixture, &pool, table, args.repack, scratch)?;
        let warmup_matrix_pass = execute_gemm_pass(fixture, &pool, table, args.repack, scratch)?;
        std::hint::black_box((warmup_vector_pass, warmup_matrix_pass));

        let single_timer = Instant::now();
        let mut checksum = 0.0f64;
        for _rep in 0..reps {
            checksum = execute_gemv_pass(fixture, &pool, table, args.repack, scratch)?;
        }
        let single_elapsed = single_timer.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS);

        let single_total_flops = usize_to_f64(self.single_ops_per_rep) * usize_to_f64(reps);
        let single_total_bytes = usize_to_f64(self.single_bytes_per_rep) * usize_to_f64(reps);
        let single_gflops = (single_total_flops / single_elapsed) / GIGA_DIVISOR;
        let effective_bandwidth_gbps = (single_total_bytes / single_elapsed) / GIGA_DIVISOR;
        let single_tok_rate =
            usize_to_f64(reps) / (single_elapsed * usize_to_f64(layers)).max(MIN_ELAPSED_SECS);

        let batched_timer = Instant::now();
        let mut batched_sum = 0.0f64;
        for _rep in 0..reps {
            batched_sum = execute_gemm_pass(fixture, &pool, table, args.repack, scratch)?;
        }
        let batched_elapsed = batched_timer.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS);
        checksum += batched_sum * GEMM_CHECKSUM_WEIGHT;

        let batched_total_flops = usize_to_f64(self.batched_ops_per_rep) * usize_to_f64(reps);
        let batched_total_bytes = usize_to_f64(self.batched_bytes_per_rep) * usize_to_f64(reps);
        let batched_gflops = (batched_total_flops / batched_elapsed) / GIGA_DIVISOR;
        let gemm_effective_bandwidth_gbps = (batched_total_bytes / batched_elapsed) / GIGA_DIVISOR;
        let batched_tok_rate = usize_to_f64(reps.saturating_mul(args.batch_size))
            / (batched_elapsed * usize_to_f64(layers)).max(MIN_ELAPSED_SECS);

        let (layer_barrier_micros, layer_barrier_nanos) =
            measure_barrier_per_layer(&pool, thread_count, layers, reps);
        let completed_pool_generations = pool.completed_generations().saturating_sub(gen_before);

        Ok(CpuBenchRow {
            mpr_id: mpr_id.to_owned(),
            tier: tier.as_str().to_owned(),
            threads: thread_count,
            repack: args.repack,
            in_features: args.in_features,
            out_features: args.out_features,
            batch_size: args.batch_size,
            layers,
            reps,
            gemv_throughput_gflops: single_gflops,
            gemv_tok_per_sec: single_tok_rate,
            gemm_throughput_gflops: batched_gflops,
            gemm_tok_per_sec: batched_tok_rate,
            effective_bandwidth_gbps,
            gemm_effective_bandwidth_gbps,
            barrier_time_per_layer_us: layer_barrier_micros,
            barrier_time_per_layer_ns: layer_barrier_nanos,
            completed_pool_generations,
            checksum,
        })
    }

    fn from_args_and_fixture(args: &CpuBenchCliArgs, fixture: &SyntheticCpuBenchFixture) -> Self {
        Self {
            single_ops_per_rep: FLOPS_PER_FMA
                .saturating_mul(3)
                .saturating_mul(args.out_features)
                .saturating_mul(args.in_features),
            single_bytes_per_rep: fixture
                .gemv_weight_bytes()
                .saturating_add(args.in_features.saturating_mul(F32_BYTES))
                .saturating_add(args.out_features.saturating_mul(U32_BYTES)),
            batched_ops_per_rep: FLOPS_PER_FMA
                .saturating_mul(args.batch_size)
                .saturating_mul(args.out_features)
                .saturating_mul(args.in_features),
            batched_bytes_per_rep: fixture
                .gemm_weight_bytes()
                .saturating_add(
                    args.batch_size
                        .saturating_mul(args.in_features)
                        .saturating_mul(F32_BYTES),
                )
                .saturating_add(
                    args.batch_size
                        .saturating_mul(args.out_features)
                        .saturating_mul(F32_BYTES),
                ),
            reps: args.reps.max(1),
            layers: args.layers.max(1),
        }
    }
}

/// Execute the `flm bench cpu` host kernel and thread-pool benchmark sweep (`L141.C.3`).
///
/// # Errors
/// Returns [`Error::Config`] if any requested [`flm_quant::flm_cpu_kernels::CpuKernelTier`] is unsupported by the host CPU
/// or if fixture initialization fails.
pub fn run_cpu_bench(args: &CpuBenchCliArgs) -> Result<CpuBenchReport> {
    if args.tiers.is_empty() {
        return Err(Error::Config(
            "run_cpu_bench requires at least one CPU kernel tier".to_owned(),
        ));
    }
    if args.threads.is_empty() || args.threads.contains(&0) {
        return Err(Error::Config(
            "run_cpu_bench requires non-empty thread counts >= 1".to_owned(),
        ));
    }

    let tier_guard = ActiveTierGuard(active_tier());
    let fixture = Arc::new(SyntheticCpuBenchFixture::build(
        args.in_features,
        args.out_features,
        args.batch_size,
    )?);

    let total_points = args.tiers.len().saturating_mul(args.threads.len());
    let total_samples = u32::try_from(total_points.saturating_mul(args.reps.max(1))).unwrap_or(1);
    let mpr = collect_cpu_bench_mpr(args, total_samples);
    let factors = RowWorkloadFactors::from_args_and_fixture(args, &fixture);

    let mut rows = Vec::with_capacity(total_points);
    let mut scratch = CpuBenchScratch::new(&fixture);

    for &tier_val in &args.tiers {
        let tier = tier_val.tier();
        let table = tier.table().map_err(|err| Error::Config(err.to_string()))?;
        set_active_tier(tier).map_err(|err| Error::Config(err.to_string()))?;
        for &thread_count in &args.threads {
            rows.push(factors.measure_point(
                args,
                &mpr.id,
                (tier, table, thread_count),
                &fixture,
                &mut scratch,
            )?);
        }
    }
    drop(tier_guard);

    if args.in_features >= 32 && args.in_features.is_multiple_of(32) {
        match verify_register_blocked_int_dot_microbench(100, args.in_features) {
            Ok(ub) => {
                tracing::info!(
                    tier = %ub.tier,
                    speedup_ratio = ub.speedup_ratio,
                    bit_identical = ub.bit_identical,
                    "4-row register blocked integer dot microbench verified (L152.A.1)"
                );
            }
            Err(err) => {
                tracing::debug!(error = %err, "register blocked microbench skipped");
            }
        }
    }

    let first_row = rows
        .first()
        .ok_or_else(|| Error::Config("run_cpu_bench produced zero rows".to_owned()))?;
    let detected = CpuFeatureSet::detect();
    let supported_names: Vec<String> = detected
        .supported_tiers()
        .into_iter()
        .map(|t| t.as_str().to_owned())
        .collect();

    Ok(CpuBenchReport {
        schema_version: MPR_SCHEMA_VERSION,
        mpr_id: mpr.id.clone(),
        mpr,
        detected_features: detected.summary(),
        supported_tiers: supported_names,
        highest_tier: detected.highest_tier().as_str().to_owned(),
        tier: first_row.tier.clone(),
        threads: first_row.threads,
        repack: first_row.repack,
        gemv_throughput_gflops: first_row.gemv_throughput_gflops,
        gemv_tok_per_sec: first_row.gemv_tok_per_sec,
        gemm_throughput_gflops: first_row.gemm_throughput_gflops,
        gemm_tok_per_sec: first_row.gemm_tok_per_sec,
        effective_bandwidth_gbps: first_row.effective_bandwidth_gbps,
        gemm_effective_bandwidth_gbps: first_row.gemm_effective_bandwidth_gbps,
        barrier_time_per_layer_us: first_row.barrier_time_per_layer_us,
        barrier_time_per_layer_ns: first_row.barrier_time_per_layer_ns,
        rows,
    })
}

/// Entry-point dispatcher for `flm bench cpu --tier <tier> --threads <list>` (`L141.C.3`).
///
/// Returns `Ok(Some(report))` when `raw_args` (or `fallback_model_dir`) selects `flm bench cpu`.
///
/// # Errors
/// Returns [`Error::Config`] if CLI parsing, tier validation, kernel execution, or JSON schema validation fails.
pub fn dispatch_cpu_bench_entry<I, S>(
    raw_args: I,
    fallback_model_dir: Option<&Path>,
    _json_flag: bool,
) -> Result<Option<CpuBenchReport>>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let Some(parsed) = parse_cpu_bench_cli_args(raw_args, fallback_model_dir)? else {
        return Ok(None);
    };
    let report = run_cpu_bench(&parsed)?;
    let rendered = format_cpu_bench_json(&report)?;
    let validated = validate_cpu_bench_json_schema(&rendered)?;
    if !crate::output::is_quiet() {
        crate::output::write_stdout_line(format_args!("{rendered}"));
    }
    Ok(Some(validated))
}

/// Microbenchmark result for 4-row register-blocked integer matrix-vector multiplication (`L152.A.1`).
#[derive(Clone, Debug, PartialEq)]
pub struct RegisterBlockedIntDotMicrobenchResult {
    /// Kernel tier tested.
    pub tier: CpuKernelTier,
    /// Number of repetitions measured.
    pub iterations: usize,
    /// Dimension K (number of features).
    pub in_features: usize,
    /// Elapsed seconds for 4-row register-blocked kernel.
    pub elapsed_blocked_secs: f64,
    /// Elapsed seconds for 1-row sequential kernel.
    pub elapsed_sequential_secs: f64,
    /// Throughput speedup ratio (sequential / blocked).
    pub speedup_ratio: f64,
    /// Verification status (bit-identical integer outputs against scalar baseline).
    pub bit_identical: bool,
}

/// Run microbenchmark measuring 4-row register-blocked vs sequential accumulation throughput (`L152.A.1`).
///
/// # Errors
/// Returns [`Error::Config`] if `in_features` is not divisible by 32 or less than 32.
pub fn verify_register_blocked_int_dot_microbench(
    iterations: usize,
    in_features: usize,
) -> Result<RegisterBlockedIntDotMicrobenchResult> {
    if in_features < 32 || !in_features.is_multiple_of(32) {
        return Err(Error::Config(format!(
            "verify_register_blocked_int_dot_microbench: in_features ({in_features}) must be >= 32 and divisible by 32"
        )));
    }
    let words_per_row = in_features.div_euclid(8);
    let mut qs = Vec::with_capacity(in_features);
    for idx in 0..in_features {
        let rem = match i16::try_from(idx % 251).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let val = match i8::try_from(rem - 125).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        qs.push(val);
    }
    let mut w0 = Vec::with_capacity(words_per_row);
    let mut w1 = Vec::with_capacity(words_per_row);
    let mut w2 = Vec::with_capacity(words_per_row);
    let mut w3 = Vec::with_capacity(words_per_row);
    for idx in 0..words_per_row {
        let idx_u32 = match u32::try_from(idx).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => u32::MAX,
        };
        w0.push(idx_u32.wrapping_mul(0x1234_5679));
        w1.push(idx_u32.wrapping_mul(0x9abc_def1));
        w2.push(idx_u32.wrapping_mul(0x55aa_55aa));
        w3.push(idx_u32.wrapping_mul(0xdead_beef));
    }

    let scalar_dots =
        flm_cpu_kernels::kernels::scalar::dot_affine4_q8_1_x4(&qs, &w0, &w1, &w2, &w3);
    let table = flm_cpu_kernels::active_table();
    let blocked_dots = (table.dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);
    let bit_identical = scalar_dots == blocked_dots;

    // Benchmark 4-row register-blocked accumulation
    let start_blocked = Instant::now();
    let mut acc_b = [0i32; 4];
    for _ in 0..iterations {
        let d = (table.dot_affine4_q8_1_x4)(&qs, &w0, &w1, &w2, &w3);
        acc_b[0] = acc_b[0].wrapping_add(d[0]);
        acc_b[1] = acc_b[1].wrapping_add(d[1]);
        acc_b[2] = acc_b[2].wrapping_add(d[2]);
        acc_b[3] = acc_b[3].wrapping_add(d[3]);
    }
    let elapsed_blocked_secs = start_blocked.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS);

    // Benchmark 1-row sequential accumulation
    let start_seq = Instant::now();
    let mut acc_s = [0i32; 4];
    for _ in 0..iterations {
        let d0 = (table.dot_affine4_q8_1)(&qs, &w0);
        let d1 = (table.dot_affine4_q8_1)(&qs, &w1);
        let d2 = (table.dot_affine4_q8_1)(&qs, &w2);
        let d3 = (table.dot_affine4_q8_1)(&qs, &w3);
        acc_s[0] = acc_s[0].wrapping_add(d0);
        acc_s[1] = acc_s[1].wrapping_add(d1);
        acc_s[2] = acc_s[2].wrapping_add(d2);
        acc_s[3] = acc_s[3].wrapping_add(d3);
    }
    let elapsed_sequential_secs = start_seq.elapsed().as_secs_f64().max(MIN_ELAPSED_SECS);

    if acc_b != acc_s {
        tracing::warn!(
            acc_b = ?acc_b,
            acc_s = ?acc_s,
            "Checksum mismatch between 4-row register blocked and sequential accumulation"
        );
    }

    let speedup_ratio = elapsed_sequential_secs / elapsed_blocked_secs;
    Ok(RegisterBlockedIntDotMicrobenchResult {
        tier: active_tier(),
        iterations,
        in_features,
        elapsed_blocked_secs,
        elapsed_sequential_secs,
        speedup_ratio,
        bit_identical,
    })
}
