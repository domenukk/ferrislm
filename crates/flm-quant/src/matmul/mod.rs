//! Quantized matrix-vector and matrix-matrix multiplication routines (transpose = true: y = x @
//! W^T).

use flm_common::{Error, ExpertId, Result};

pub use crate::shape::{
    MAX_STACK_GROUPS, QuantParam, QuantizedShape, ScaleBiasParam, StackedQuantizedWeights,
    TileParam, compute_full_group_dot, compute_tail_group_dot, compute_x_group_sums,
    dot_product_nibbles_chunk, dot_product_nibbles_partial,
};

/// Borrowed view of a single row in a quantized weight matrix.
#[derive(Clone, Copy, Debug)]
pub struct QuantizedRow<'a, S = f32, B = f32> {
    /// Packed 4-bit weight words for this row.
    pub w_row: &'a [u32],
    /// Per-group scales for this row.
    pub s_row: &'a [S],
    /// Per-group biases for this row.
    pub b_row: &'a [B],
}

impl<S: ScaleBiasParam, B: ScaleBiasParam> QuantizedRow<'_, S, B> {
    /// Compute output scalar `y = dot(row, x)` given precomputed `x_group_sums`.
    ///
    /// # Panics
    /// Panics if slice lengths are smaller than required by `full_groups`.
    #[must_use]
    pub fn dot_x(&self, x: &[f32], shape: QuantizedShape, x_group_sums: &[f32]) -> f32 {
        let (full_groups, words_per_group) = (shape.full_groups(), shape.words_per_group());
        assert!(
            self.s_row.len() >= full_groups
                && self.b_row.len() >= full_groups
                && x_group_sums.len() >= full_groups
                && self.w_row.len() >= full_groups * words_per_group
                && x.len() >= full_groups * shape.group_size,
            "QuantizedRow::dot_x input slice length mismatch with full_groups"
        );
        let s_full = self.s_row.get(..full_groups).unwrap_or(&[]);
        let b_full = self.b_row.get(..full_groups).unwrap_or(&[]);
        let x_sums_full = x_group_sums.get(..full_groups).unwrap_or(&[]);
        let w_full_slice = self
            .w_row
            .get(..full_groups * words_per_group)
            .unwrap_or(&[]);
        let x_full_slice = x.get(..full_groups * shape.group_size).unwrap_or(&[]);

        let (s_chunks, s_rem) = s_full.as_chunks::<4>();
        let (b_chunks, b_rem) = b_full.as_chunks::<4>();
        let (xs_chunks, xs_rem) = x_sums_full.as_chunks::<4>();
        let mut w_chunks4 = w_full_slice.chunks_exact(words_per_group * 4);
        let mut x_chunks4 = x_full_slice.chunks_exact(shape.group_size * 4);
        let mut acc_s = [0.0f32; 4];
        let mut acc_b = [0.0f32; 4];

        for ((((sc, bc), xsc), wg4), xg4) in s_chunks
            .iter()
            .zip(b_chunks)
            .zip(xs_chunks)
            .zip(w_chunks4.by_ref())
            .zip(x_chunks4.by_ref())
        {
            for (lane, (wg, xg)) in wg4
                .chunks_exact(words_per_group)
                .zip(xg4.chunks_exact(shape.group_size))
                .enumerate()
            {
                if let (Some(sa), Some(ba), Some(s), Some(b), Some(&xs)) = (
                    acc_s.get_mut(lane),
                    acc_b.get_mut(lane),
                    sc.get(lane),
                    bc.get(lane),
                    xsc.get(lane),
                ) {
                    *sa += s.to_f32() * compute_full_group_dot(xg, wg);
                    *ba += b.to_f32() * xs;
                }
            }
        }

        for (((s, b), &xs), (wg, xg)) in s_rem.iter().zip(b_rem).zip(xs_rem).zip(
            w_chunks4
                .remainder()
                .chunks_exact(words_per_group)
                .zip(x_chunks4.remainder().chunks_exact(shape.group_size)),
        ) {
            acc_s[0] += s.to_f32() * compute_full_group_dot(xg, wg);
            acc_b[0] += b.to_f32() * xs;
        }

        let mut row_acc = ((acc_s[0] + acc_s[1]) + (acc_s[2] + acc_s[3]))
            + ((acc_b[0] + acc_b[1]) + (acc_b[2] + acc_b[3]));
        for g in full_groups..shape.groups_per_row() {
            let scale = self.s_row.get(g).map_or(0.0f32, |s| s.to_f32());
            let bias = self.b_row.get(g).map_or(0.0f32, |b| b.to_f32());
            let q_dot_x = compute_tail_group_dot(x, self.w_row, shape, g);
            let x_sum = match x_group_sums.get(g) {
                Some(&val) => val,
                None => 0.0f32,
            };
            row_acc += scale * q_dot_x + bias * x_sum;
        }
        row_acc
    }
}

/// Compute output scalar for a single quantized row and input vector: `y = dot(row, x)`.
#[inline]
#[must_use]
pub fn quant_row_dot<S: ScaleBiasParam, B: ScaleBiasParam>(
    row: &QuantizedRow<'_, S, B>,
    x: &[f32],
    shape: QuantizedShape,
    x_group_sums: &[f32],
) -> f32 {
    row.dot_x(x, shape, x_group_sums)
}

/// Borrowed view of a quantized weight matrix in 4-bit affine layout.
#[derive(Clone, Copy, Debug)]
pub struct QuantizedMatrix<'a, S = f32, B = f32> {
    /// Packed 4-bit weights of shape `[out_features, words_per_row]`.
    pub w_q: &'a [u32],
    /// Per-group scales of shape `[out_features, groups_per_row]`.
    pub scales: &'a [S],
    /// Per-group biases of shape `[out_features, groups_per_row]`.
    pub biases: &'a [B],
    /// Matrix dimensions and quantization grouping.
    pub shape: QuantizedShape,
}

impl<'a, S, B> QuantizedMatrix<'a, S, B> {
    /// Create a new quantized matrix view with explicit shape parameters.
    #[inline]
    #[must_use]
    pub const fn new(
        w_q: &'a [u32],
        scales: &'a [S],
        biases: &'a [B],
        shape: QuantizedShape,
    ) -> Self {
        Self {
            w_q,
            scales,
            biases,
            shape,
        }
    }

    /// Create a new quantized matrix view from dimensions.
    #[inline]
    #[must_use]
    pub const fn from_dims(
        w_q: &'a [u32],
        scales: &'a [S],
        biases: &'a [B],
        out_features: usize,
        in_features: usize,
        group_size: usize,
    ) -> Self {
        Self {
            w_q,
            scales,
            biases,
            shape: QuantizedShape::new(out_features, in_features, group_size),
        }
    }

    /// Output feature dimension (rows of W).
    #[inline]
    #[must_use]
    pub const fn out_features(&self) -> usize {
        self.shape.out_features
    }

    /// Input feature dimension (cols of W).
    #[inline]
    #[must_use]
    pub const fn in_features(&self) -> usize {
        self.shape.in_features
    }

    /// Quantization group size.
    #[inline]
    #[must_use]
    pub const fn group_size(&self) -> usize {
        self.shape.group_size
    }

    /// Validate that weight, scale, and bias buffers are large enough for `shape`.
    /// # Errors
    /// Returns [`Error::Quant`] if `group_size == 0` or any buffer is too small.
    pub fn validate(&self) -> Result<()> {
        if self.shape.group_size == 0 {
            return Err(Error::Quant(
                "Quantized matrix group_size cannot be 0".to_owned(),
            ));
        }
        let (req_words, req_groups) = (self.shape.total_words(), self.shape.total_groups());
        if self.w_q.len() < req_words {
            return Err(Error::Quant(format!(
                "Weights buffer too small for qmv: have {}, need {req_words}",
                self.w_q.len()
            )));
        }
        if self.scales.len() < req_groups {
            return Err(Error::Quant(format!(
                "Scales buffer too small for qmv: have {}, need {req_groups}",
                self.scales.len()
            )));
        }
        if self.biases.len() < req_groups {
            return Err(Error::Quant(format!(
                "Biases buffer too small for qmv: have {}, need {req_groups}",
                self.biases.len()
            )));
        }
        Ok(())
    }

    /// Validate input and output vector dimensions against `shape`.
    /// # Errors
    /// Returns [`Error::Quant`] if `x` or `y` is shorter than `in_features` / `out_features`.
    pub fn validate_vector_lengths(&self, x: &[f32], y: &[f32]) -> Result<()> {
        if x.len() < self.shape.in_features {
            return Err(Error::Quant(format!(
                "Input x len {} < in_features {}",
                x.len(),
                self.shape.in_features
            )));
        }
        if y.len() < self.shape.out_features {
            return Err(Error::Quant(format!(
                "Output y len {} < out_features {}",
                y.len(),
                self.shape.out_features
            )));
        }
        Ok(())
    }

    /// Iterator over the rows of this quantized matrix.
    pub fn rows(&self) -> impl Iterator<Item = QuantizedRow<'a, S, B>> {
        let (words_per_row, groups_per_row) =
            (self.shape.words_per_row(), self.shape.groups_per_row());
        self.w_q
            .chunks_exact(words_per_row)
            .zip(self.scales.chunks_exact(groups_per_row))
            .zip(self.biases.chunks_exact(groups_per_row))
            .take(self.shape.out_features)
            .map(|((w_row, s_row), b_row)| QuantizedRow {
                w_row,
                s_row,
                b_row,
            })
    }
}

impl<S: ScaleBiasParam, B: ScaleBiasParam> QuantizedMatrix<'_, S, B> {
    /// Compute matrix-vector multiplication: `y = x @ W^T`.
    /// # Errors
    /// Returns [`Error::Quant`] if matrix or vector dimensions fail validation.
    pub fn qmv(&self, x: &[f32], y: &mut [f32]) -> Result<()> {
        qmv_generic(x, self, None, y)
    }

    /// Compute matrix-vector multiplication with optional scratch buffer: `y = x @ W^T`.
    /// # Errors
    /// Returns [`Error::Quant`] if matrix or vector dimensions fail validation.
    pub fn qmv_scratch(&self, x: &[f32], scratch: Option<&mut [f32]>, y: &mut [f32]) -> Result<()> {
        qmv_generic(x, self, scratch, y)
    }

    /// Compute matrix-vector multiplication using precomputed group sums: `y = x @ W^T`.
    #[inline]
    pub fn qmv_with_group_sums(&self, x: &[f32], x_group_sums: &[f32], y: &mut [f32]) {
        compute_qmv_rows(x, self, x_group_sums, y);
    }
}

impl QuantizedMatrix<'_, f32, f32> {
    /// Compute batched matrix-matrix multiplication: `y = x @ W^T`.
    /// # Errors
    /// Returns [`Error::Quant`] if matrix or buffer dimensions fail validation.
    pub fn qmm(&self, x: &[f32], num_tokens: usize, y: &mut [f32]) -> Result<()> {
        qmm(x, self, num_tokens, y)
    }

    /// Dequantize the matrix into an allocated `Vec<f32>`.
    /// # Errors
    /// Returns [`Error::Quant`] if matrix dimensions or buffers are invalid.
    pub fn dequant(&self) -> Result<Vec<f32>> {
        crate::dequant::dequant(
            self.w_q,
            self.scales,
            self.biases,
            self.shape.out_features,
            self.shape.in_features,
            self.shape.group_size,
        )
    }

    /// Dequantize the matrix into a preallocated `out` slice.
    /// # Errors
    /// Returns [`Error::Quant`] if matrix or `out` buffer dimensions are invalid.
    pub fn dequant_into(&self, out: &mut [f32]) -> Result<()> {
        crate::dequant::dequant_into(
            self.w_q,
            self.scales,
            self.biases,
            self.shape.out_features,
            self.shape.in_features,
            self.shape.group_size,
            out,
        )
    }
}

const DEFAULT_TLS_SUMS_CAPACITY: usize = 16_384;
const DEFAULT_TLS_STAGED_CAPACITY: usize = 65_536;

struct QmmThreadLocalScratch {
    all_sums: Vec<f32>,
    staged: Vec<f32>,
}

impl QmmThreadLocalScratch {
    fn new() -> Self {
        Self {
            all_sums: vec![0.0f32; DEFAULT_TLS_SUMS_CAPACITY],
            staged: vec![0.0f32; DEFAULT_TLS_STAGED_CAPACITY],
        }
    }

    fn ensure_capacity(&mut self, sums_len: usize, staged_len: usize) {
        if self.all_sums.len() < sums_len {
            self.all_sums.resize(sums_len, 0.0f32);
        }
        if self.staged.len() < staged_len {
            self.staged.resize(staged_len, 0.0f32);
        }
    }

    fn acquire_slices(&mut self, sums_len: usize, staged_len: usize) -> (&mut [f32], &mut [f32]) {
        self.ensure_capacity(sums_len, staged_len);
        let sums = self.all_sums.get_mut(..sums_len).map_or(&mut [][..], |s| s);
        let staged = self.staged.get_mut(..staged_len).map_or(&mut [][..], |s| s);
        (sums, staged)
    }
}

std::thread_local! {
    static QMM_TLS_SCRATCH: std::cell::RefCell<QmmThreadLocalScratch> =
        std::cell::RefCell::new(QmmThreadLocalScratch::new());
}

/// Pre-warms thread-local scratch buffers and parallel scope state on the calling thread so
/// subsequent `qmm` / `qmv` calls up to `(max_sums_len, max_staged_len)` perform `0` heap
/// allocations (`L83.A.2`).
pub fn warm_qmm_thread_local_scratch(max_sums_len: usize, max_staged_len: usize) {
    QMM_TLS_SCRATCH.with_borrow_mut(|scratch| {
        scratch.ensure_capacity(max_sums_len, max_staged_len);
    });
    crate::q8_act::warm_q8_1_thread_local_scratch(max_sums_len.saturating_mul(4));
    drop(enter_outer_parallel_scope());
}

pub(crate) fn with_qmm_tls_scratch<R>(
    sums_len: usize,
    staged_len: usize,
    f: impl FnOnce(&mut [f32], &mut [f32]) -> R,
) -> R {
    QMM_TLS_SCRATCH.with_borrow_mut(|scratch| {
        let (sums, staged) = scratch.acquire_slices(sums_len, staged_len);
        f(sums, staged)
    })
}

static ACTIVE_MATMUL_WORKERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static PEAK_MATMUL_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static QMM_INVOCATION_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static QMV_INVOCATION_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of batched quantized matrix-matrix multiplications (`qmm`) invoked.
#[must_use]
pub fn qmm_invocations() -> u64 {
    QMM_INVOCATION_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

/// Number of single-token quantized matrix-vector multiplications (`qmv`) invoked.
#[must_use]
pub fn qmv_invocations() -> u64 {
    QMV_INVOCATION_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

/// Records `count` logical single-token quantized matrix-vector (`qmv`) invocations (`L83.A.5`).
#[inline]
pub fn record_qmv_invocations(count: u64) {
    QMV_INVOCATION_COUNT.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
}

/// Records `count` logical batched quantized matrix-matrix (`qmm`) invocations (`L83.A.5`).
#[inline]
pub fn record_qmm_invocations(count: u64) {
    QMM_INVOCATION_COUNT.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
}

/// Reset matmul invocation counters for testing.
pub fn reset_matmul_telemetry() {
    QMM_INVOCATION_COUNT.store(0, std::sync::atomic::Ordering::Release);
    QMV_INVOCATION_COUNT.store(0, std::sync::atomic::Ordering::Release);
    crate::q8_act::reset_q8_act_telemetry();
    crate::repack::reset_repacked_qmv_invocations();
}

pub use flm_common::parallelism::{
    ParallelScopeGuard, active_parallel_scopes, enter_outer_parallel_scope,
    try_enter_parallel_scope as try_enter_parallel_matmul_scope,
};

pub use crate::q8_act::{CpuQuantWeights, Q8_ACT_MIN_K, qmv_cpu};

/// RAII guard tracking active inner `qmm`/`qmv` worker threads (`L83.A.2`).
#[derive(Debug)]
pub struct MatmulWorkerGuard;

impl Drop for MatmulWorkerGuard {
    fn drop(&mut self) {
        ACTIVE_MATMUL_WORKERS.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

/// Registers an active CPU matmul worker thread and updates peak worker concurrency (`L83.A.2`).
#[must_use]
pub fn enter_matmul_worker() -> MatmulWorkerGuard {
    let active = ACTIVE_MATMUL_WORKERS.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
    PEAK_MATMUL_WORKERS.fetch_max(active, std::sync::atomic::Ordering::AcqRel);
    MatmulWorkerGuard
}

/// Returns the current number of active inner `qmm` / `qmv` worker threads (`L83.A.2`).
#[must_use]
pub fn active_matmul_workers() -> usize {
    ACTIVE_MATMUL_WORKERS.load(std::sync::atomic::Ordering::Acquire)
}

/// Returns the peak number of concurrent inner `qmm` / `qmv` worker threads observed since reset (`L83.A.2`).
#[must_use]
pub fn peak_matmul_workers() -> usize {
    PEAK_MATMUL_WORKERS.load(std::sync::atomic::Ordering::Acquire)
}

/// Resets the peak concurrent inner `qmm` / `qmv` worker thread counter (`L83.A.2`).
pub fn reset_peak_matmul_workers() {
    let cur = ACTIVE_MATMUL_WORKERS.load(std::sync::atomic::Ordering::Acquire);
    PEAK_MATMUL_WORKERS.store(cur, std::sync::atomic::Ordering::Release);
}

fn run_with_group_sums<R>(
    groups_per_row: usize,
    scratch: Option<&mut [f32]>,
    f: impl FnOnce(&mut [f32]) -> R,
) -> R {
    if let Some(scratch_buf) = scratch
        && let Some(sums) = scratch_buf.get_mut(..groups_per_row)
    {
        return f(sums);
    }
    if groups_per_row <= MAX_STACK_GROUPS {
        let mut stack_sums = [0.0f32; MAX_STACK_GROUPS];
        if let Some(sums) = stack_sums.get_mut(..groups_per_row) {
            return f(sums);
        }
    }
    with_qmm_tls_scratch(groups_per_row, 0, |sums, _staged| f(sums))
}

/// Minimum packed words required to dispatch multicore row parallelism (~128 KiB).
pub const MIN_PARALLEL_WORDS: usize = 32_768;

#[cfg(not(target_arch = "wasm32"))]
fn cpu_matmul_threads() -> usize {
    flm_common::parallelism::CpuThreadPool::global_num_threads()
}

/// Computes four 4-bit row dot products simultaneously (`y[0..4]`).
#[must_use]
pub fn quant_row_dot_x4<S: ScaleBiasParam, B: ScaleBiasParam>(
    rows: &[QuantizedRow<'_, S, B>; 4],
    x: &[f32],
    shape: QuantizedShape,
    x_group_sums: &[f32],
) -> [f32; 4] {
    let full_groups = shape.full_groups();
    let words_per_group = shape.words_per_group();
    let mut sa = [[0.0f32; 4]; 4];
    let mut ba = [[0.0f32; 4]; 4];

    for g in 0..full_groups {
        let lane = g & 3;
        let slot = if g >= (full_groups & !3) { 0 } else { lane };
        let x_start = g * shape.group_size;
        let w_start = g * words_per_group;
        let xs = match x_group_sums.get(g) {
            Some(&val) => val,
            None => 0.0f32,
        };
        if let (Some(xg), Some(w0), Some(w1), Some(w2), Some(w3)) = (
            x.get(x_start..x_start + shape.group_size),
            rows[0].w_row.get(w_start..w_start + words_per_group),
            rows[1].w_row.get(w_start..w_start + words_per_group),
            rows[2].w_row.get(w_start..w_start + words_per_group),
            rows[3].w_row.get(w_start..w_start + words_per_group),
        ) {
            let dots = flm_simd::group_dot_u4_x4(xg, w0, w1, w2, w3);
            for (((row, &dot_val), sa_row), ba_row) in rows
                .iter()
                .zip(dots.iter())
                .zip(sa.iter_mut())
                .zip(ba.iter_mut())
            {
                let s = row.s_row.get(g).map_or(0.0f32, |v| v.to_f32());
                let b = row.b_row.get(g).map_or(0.0f32, |v| v.to_f32());
                if let Some(sa_slot) = sa_row.get_mut(slot) {
                    *sa_slot += s * dot_val;
                }
                if let Some(ba_slot) = ba_row.get_mut(slot) {
                    *ba_slot += b * xs;
                }
            }
        }
    }

    let mut out = [0.0f32; 4];
    for (((out_slot, row), &[sa0, sa1, sa2, sa3]), &[ba0, ba1, ba2, ba3]) in out
        .iter_mut()
        .zip(rows.iter())
        .zip(sa.iter())
        .zip(ba.iter())
    {
        let mut row_acc = ((sa0 + sa1) + (sa2 + sa3)) + ((ba0 + ba1) + (ba2 + ba3));
        for g in full_groups..shape.groups_per_row() {
            let scale = row.s_row.get(g).map_or(0.0f32, |s| s.to_f32());
            let bias = row.b_row.get(g).map_or(0.0f32, |b| b.to_f32());
            let q_dot_x = compute_tail_group_dot(x, row.w_row, shape, g);
            let x_sum = match x_group_sums.get(g) {
                Some(&val) => val,
                None => 0.0f32,
            };
            row_acc += scale * q_dot_x + bias * x_sum;
        }
        *out_slot = row_acc;
    }
    out
}

#[inline]
fn row_at<'a, S, B>(
    weights: &QuantizedMatrix<'a, S, B>,
    r: usize,
) -> Option<QuantizedRow<'a, S, B>> {
    let w_len = weights.shape.words_per_row();
    let g_len = weights.shape.groups_per_row();
    Some(QuantizedRow {
        w_row: weights.w_q.get(r * w_len..(r + 1) * w_len)?,
        s_row: weights.scales.get(r * g_len..(r + 1) * g_len)?,
        b_row: weights.biases.get(r * g_len..(r + 1) * g_len)?,
    })
}

/// Computes output rows `row_offset..row_offset + y_slice.len()` for a quantized matrix and vector
/// using precomputed `x_group_sums` without spawning nested workers (`L170.B.1`).
pub fn compute_qmv_rows_slice<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    x_group_sums: &[f32],
    row_offset: usize,
    y_slice: &mut [f32],
) {
    let (y_chunks4, y_rem4) = y_slice.as_chunks_mut::<4>();
    let mut chunk_idx = 0;
    for y_chunk in y_chunks4 {
        let base_r = row_offset + chunk_idx * 4;
        if let [Some(r0), Some(r1), Some(r2), Some(r3)] =
            std::array::from_fn(|i| row_at(weights, base_r + i))
        {
            *y_chunk = quant_row_dot_x4(&[r0, r1, r2, r3], x, weights.shape, x_group_sums);
        }
        chunk_idx += 1;
    }
    let rem_base = row_offset + chunk_idx * 4;
    for (idx, y_out) in y_rem4.iter_mut().enumerate() {
        if let Some(row) = row_at(weights, rem_base + idx) {
            *y_out = quant_row_dot(&row, x, weights.shape, x_group_sums);
        }
    }
}

#[inline]
fn can_dispatch_q8_1_shape(shape: QuantizedShape) -> bool {
    crate::q8_act::should_dispatch_q8_act(shape)
}

#[cfg(not(target_arch = "wasm32"))]
fn should_parallelize_rows(shape: QuantizedShape) -> bool {
    shape.total_words() >= MIN_PARALLEL_WORDS
        && shape.out_features >= 64
        && active_parallel_scopes() == 0
        && cpu_matmul_threads() > 1
}

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_qgemm_q8_1_parallel<S: ScaleBiasParam, B: ScaleBiasParam>(
    weights: &QuantizedMatrix<'_, S, B>,
    x: &[f32],
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    let num_threads = cpu_matmul_threads();
    let aligned_rows = weights
        .shape
        .out_features
        .div_ceil(num_threads)
        .next_multiple_of(4)
        * num_threads;
    with_qmm_tls_scratch(0, aligned_rows * num_tokens, |_sums, staged| {
        crate::q8_act::qgemm_q8_1_parallel(weights, x, num_tokens, num_threads, staged, y)
    })
}

/// Evaluates `out = W * x` using a pre-repacked [`crate::repack::Q4Tile4x8Matrix`] when available,
/// falling back to `qmv_q8_1_tls` or `compute_qmv_rows_slice` (`L110.A.3`, `L141.C.1`).
///
/// # Errors
/// Returns [`Error`] if `compute_qmv_repacked_4x8` fails dimension validation.
pub fn compute_qmv_rows_with_optional_repacked_4x8<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    repacked_tile_4x8: Option<&crate::repack::Q4Tile4x8Matrix<S, B>>,
    x_group_sums: &[f32],
    y: &mut [f32],
) -> Result<()> {
    if let Some(repacked) = repacked_tile_4x8 {
        return crate::repack::compute_qmv_repacked_4x8(repacked, x, y);
    }
    if x_group_sums.is_empty() && can_dispatch_q8_1_shape(weights.shape) {
        return crate::q8_act::qmv_q8_1_tls(weights, x, y);
    }
    compute_qmv_rows_slice(x, weights, x_group_sums, 0, y);
    Ok(())
}

/// Evaluates single-token `y = x @ W^T` routing through [`compute_qmv_rows_with_optional_repacked_4x8`]
/// and `CpuKernelTable` when `repacked_tile_4x8` is present (`L141.C.1`).
///
/// # Errors
/// Returns [`Error`] if dimensions are mismatched.
pub fn qmv_with_optional_repacked_4x8<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    repacked_tile_4x8: Option<&crate::repack::Q4Tile4x8Matrix<S, B>>,
    y: &mut [f32],
) -> Result<()> {
    if let Some(repacked) = repacked_tile_4x8 {
        let (Some(xs), Some(ys)) = (
            x.get(..repacked.in_features),
            y.get_mut(..repacked.out_features),
        ) else {
            return Err(Error::Quant(
                "qmv_with_optional_repacked_4x8: x or y buffer too small".to_owned(),
            ));
        };
        QMV_INVOCATION_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return compute_qmv_rows_with_optional_repacked_4x8(xs, weights, Some(repacked), &[], ys);
    }
    weights.validate()?;
    weights.validate_vector_lengths(x, y)?;
    QMV_INVOCATION_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if can_dispatch_q8_1_shape(weights.shape) {
        return compute_qmv_rows_with_optional_repacked_4x8(x, weights, None, &[], y);
    }
    run_with_group_sums(weights.shape.groups_per_row(), None, |sums| {
        compute_x_group_sums(x, weights.shape.in_features, weights.shape.group_size, sums);
        compute_qmv_rows_with_optional_repacked_4x8(x, weights, None, sums, y)
    })
}

/// Evaluates batched `Y = X @ W^T` routing through [`crate::repack::compute_qmm_repacked_4x8`]
/// when `repacked_tile_4x8` is present (`L141.C.1`).
///
/// # Errors
/// Returns [`Error`] if dimensions are mismatched.
pub fn qmm_with_optional_repacked_4x8<S: ScaleBiasParam + 'static, B: ScaleBiasParam + 'static>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    repacked_tile_4x8: Option<&crate::repack::Q4Tile4x8Matrix<S, B>>,
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    if num_tokens == 0 {
        return Ok(());
    }
    if num_tokens == 1 {
        return qmv_with_optional_repacked_4x8(x, weights, repacked_tile_4x8, y);
    }
    if let Some(repacked) = repacked_tile_4x8 {
        QMM_INVOCATION_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return crate::repack::compute_qmm_repacked_4x8(repacked, x, num_tokens, y);
    }
    weights.validate()?;
    if can_dispatch_q8_1_shape(weights.shape) {
        QMM_INVOCATION_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(target_arch = "wasm32"))]
        if should_parallelize_rows(weights.shape) {
            return dispatch_qgemm_q8_1_parallel(weights, x, num_tokens, y);
        }
        return crate::q8_act::qgemm_q8_1(weights, x, num_tokens, y);
    }
    qmm(x, weights, num_tokens, y)
}

/// Computes output rows for a quantized matrix and vector using precomputed group sums.
pub fn compute_qmv_rows<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    x_group_sums: &[f32],
    y: &mut [f32],
) {
    let Some(y_active) = y.get_mut(..y.len().min(weights.shape.out_features)) else {
        return;
    };
    #[cfg(not(target_arch = "wasm32"))]
    if should_parallelize_rows(weights.shape) {
        let num_threads = cpu_matmul_threads();
        let chunk_size = y_active
            .len()
            .div_ceil(num_threads.max(1))
            .next_multiple_of(4);
        if chunk_size > 0 && y_active.len() > chunk_size {
            let x_slice = x.get(..weights.shape.in_features).unwrap_or(x);
            let sums_slice = x_group_sums
                .get(..weights.shape.groups_per_row())
                .unwrap_or(x_group_sums);
            flm_common::parallel_scoped::scoped_chunks_mut(
                y_active,
                chunk_size,
                |chunk_idx, y_chunk| {
                    let _worker_guard = enter_matmul_worker();
                    compute_qmv_rows_slice(
                        x_slice,
                        weights,
                        sums_slice,
                        chunk_idx * chunk_size,
                        y_chunk,
                    );
                },
            );
            return;
        }
    }
    compute_qmv_rows_slice(x, weights, x_group_sums, 0, y_active);
}

/// Generic quantized matrix-vector multiplication parameterized over scale and bias representations.
///
/// # Errors
/// Returns `Error::Quant` if any buffer dimensions are mismatched.
pub fn qmv_generic<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    scratch: Option<&mut [f32]>,
    y: &mut [f32],
) -> Result<()> {
    weights.validate()?;
    weights.validate_vector_lengths(x, y)?;
    QMV_INVOCATION_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if crate::q8_act::should_dispatch_q8_act(weights.shape) {
        #[cfg(not(target_arch = "wasm32"))]
        if should_parallelize_rows(weights.shape) {
            return dispatch_qgemm_q8_1_parallel(weights, x, 1, y);
        }
        return crate::q8_act::qmv_q8_1_tls(weights, x, y);
    }
    let groups_per_row = weights.shape.groups_per_row();
    run_with_group_sums(groups_per_row, scratch, |sums| {
        compute_x_group_sums(x, weights.shape.in_features, weights.shape.group_size, sums);
        compute_qmv_rows(x, weights, sums, y);
    });
    Ok(())
}

/// Quantized matrix-vector multiplication (`y = x @ W^T`).
///
/// # Errors
/// Returns [`Error::Quant`] on shape mismatch.
pub fn qmv(x: &[f32], weights: &QuantizedMatrix<'_>, y: &mut [f32]) -> Result<()> {
    qmv_generic(x, weights, None, y)
}

/// Quantized matrix-vector multiplication with an optional scratch buffer.
///
/// # Errors
/// Returns [`Error::Quant`] on shape mismatch.
pub fn qmv_scratch(
    x: &[f32],
    weights: &QuantizedMatrix<'_>,
    scratch: Option<&mut [f32]>,
    y: &mut [f32],
) -> Result<()> {
    qmv_generic(x, weights, scratch, y)
}

/// Quantized matrix-vector multiplication with 4-bit weights and BF16 scales/biases.
///
/// # Errors
/// Returns [`Error::Quant`] on shape mismatch.
pub fn qmv_4bit_cpu(
    x: &[f32],
    weights: &QuantizedMatrix<'_, half::bf16, half::bf16>,
    y: &mut [f32],
) -> Result<()> {
    qmv_generic(x, weights, None, y)
}

/// Quantized matrix-vector multiplication with 4-bit weights and F16 scales/biases.
///
/// # Errors
/// Returns [`Error::Quant`] on shape mismatch.
pub fn qmv_4bit_f16_cpu(
    x: &[f32],
    weights: &QuantizedMatrix<'_, half::f16, half::f16>,
    y: &mut [f32],
) -> Result<()> {
    qmv_generic(x, weights, None, y)
}

/// Computes staged `[num_tokens, rows_in_chunk]` output rows using precomputed `all_group_sums`
/// without spawning nested workers (`L170.B.1`).
pub fn compute_qmm_rows_staged<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    num_tokens: usize,
    all_group_sums: &[f32],
    row_offset: usize,
    rows_in_chunk: usize,
    staged_out: &mut [f32],
) {
    let (in_features, groups_per_row) = (weights.shape.in_features, weights.shape.groups_per_row());
    let mut k = 0;
    while k + 4 <= rows_in_chunk {
        let base_r = row_offset + k;
        if let [Some(r0), Some(r1), Some(r2), Some(r3)] =
            std::array::from_fn(|i| row_at(weights, base_r + i))
        {
            let rows = [r0, r1, r2, r3];
            for tok_idx in 0..num_tokens {
                if let (Some(x_tok), Some(sums_tok), Some(dst)) = (
                    x.get(tok_idx * in_features..(tok_idx + 1) * in_features),
                    all_group_sums.get(tok_idx * groups_per_row..(tok_idx + 1) * groups_per_row),
                    staged_out
                        .get_mut(tok_idx * rows_in_chunk + k..tok_idx * rows_in_chunk + k + 4),
                ) {
                    dst.copy_from_slice(&quant_row_dot_x4(&rows, x_tok, weights.shape, sums_tok));
                }
            }
        }
        k += 4;
    }
    while k < rows_in_chunk {
        if let Some(row) = row_at(weights, row_offset + k) {
            for tok_idx in 0..num_tokens {
                if let (Some(x_tok), Some(sums_tok), Some(dst)) = (
                    x.get(tok_idx * in_features..(tok_idx + 1) * in_features),
                    all_group_sums.get(tok_idx * groups_per_row..(tok_idx + 1) * groups_per_row),
                    staged_out.get_mut(tok_idx * rows_in_chunk + k),
                ) {
                    *dst = quant_row_dot(&row, x_tok, weights.shape, sums_tok);
                }
            }
        }
        k += 1;
    }
}

fn validate_qmm_io(
    shape: QuantizedShape,
    num_tokens: usize,
    x: &[f32],
    y: &[f32],
) -> Result<(usize, usize)> {
    let (in_features, out_features) = (shape.in_features, shape.out_features);
    if x.len() < num_tokens.saturating_mul(in_features) {
        return Err(Error::Quant("Input x buffer too small for qmm".to_owned()));
    }
    if y.len() < num_tokens.saturating_mul(out_features) {
        return Err(Error::Quant("Output y buffer too small for qmm".to_owned()));
    }
    Ok((in_features, out_features))
}

/// Single-threaded batched quantized matrix-matrix multiplication (`y = x @ W^T`).
/// # Errors
/// Returns [`Error::Quant`] if matrix or buffer dimensions fail validation.
pub fn qmm_single_thread<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    weights.validate()?;
    let (in_features, out_features) = validate_qmm_io(weights.shape, num_tokens, x, y)?;
    if num_tokens == 0 || out_features == 0 {
        return Ok(());
    }
    if crate::q8_act::should_dispatch_q8_act(weights.shape) {
        return crate::q8_act::qgemm_q8_1(weights, x, num_tokens, y);
    }
    let groups_per_row = weights.shape.groups_per_row();
    if num_tokens == 1 {
        return run_with_group_sums(groups_per_row, None, |sums| {
            compute_x_group_sums(x, in_features, weights.shape.group_size, sums);
            let y_slice = y
                .get_mut(..out_features)
                .ok_or_else(|| Error::Quant("Output y buffer too small for qmv".to_owned()))?;
            compute_qmv_rows_slice(x, weights, sums, 0, y_slice);
            Ok(())
        });
    }
    let (sums_len, total_out) = (
        num_tokens.saturating_mul(groups_per_row),
        num_tokens.saturating_mul(out_features),
    );
    let y_slice = y
        .get_mut(..total_out)
        .ok_or_else(|| Error::Quant("Output y buffer too small for qmm".to_owned()))?;
    with_qmm_tls_scratch(sums_len, 0, |all_sums, _staged| {
        for (x_tok, sums_tok) in x
            .chunks_exact(in_features)
            .zip(all_sums.chunks_exact_mut(groups_per_row))
            .take(num_tokens)
        {
            compute_x_group_sums(x_tok, in_features, weights.shape.group_size, sums_tok);
        }
        compute_qmm_rows_staged(x, weights, num_tokens, all_sums, 0, out_features, y_slice);
    });
    Ok(())
}

fn qmm_impl<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    weights.validate()?;
    let (in_features, out_features) = validate_qmm_io(weights.shape, num_tokens, x, y)?;
    if num_tokens == 0 || out_features == 0 {
        return Ok(());
    }
    if num_tokens == 1 {
        return qmv_generic(x, weights, None, y);
    }
    QMM_INVOCATION_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if active_parallel_scopes() > 0 {
        return qmm_single_thread(x, weights, num_tokens, y);
    }
    let (groups_per_row, sums_len, total_out) = (
        weights.shape.groups_per_row(),
        num_tokens.saturating_mul(weights.shape.groups_per_row()),
        num_tokens.saturating_mul(out_features),
    );
    if crate::q8_act::should_dispatch_q8_act(weights.shape) {
        #[cfg(not(target_arch = "wasm32"))]
        if should_parallelize_rows(weights.shape) {
            return dispatch_qgemm_q8_1_parallel(weights, x, num_tokens, y);
        }
        return crate::q8_act::qgemm_q8_1(weights, x, num_tokens, y);
    }

    with_qmm_tls_scratch(sums_len, total_out, |all_sums, staged| -> Result<()> {
        for (x_tok, sums_tok) in x
            .chunks_exact(in_features)
            .zip(all_sums.chunks_exact_mut(groups_per_row))
            .take(num_tokens)
        {
            compute_x_group_sums(x_tok, in_features, weights.shape.group_size, sums_tok);
        }
        #[cfg(target_arch = "wasm32")]
        core::hint::black_box(&staged);
        #[cfg(not(target_arch = "wasm32"))]
        if should_parallelize_rows(weights.shape)
            && qmm_parallel_staged(x, weights, num_tokens, all_sums, staged, y)
        {
            return Ok(());
        }
        let y_slice = y
            .get_mut(..total_out)
            .ok_or_else(|| Error::Quant("Output y buffer too small for qmm".to_owned()))?;
        compute_qmm_rows_staged(x, weights, num_tokens, all_sums, 0, out_features, y_slice);
        Ok(())
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn qmm_parallel_staged<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    num_tokens: usize,
    all_sums: &[f32],
    staged: &mut [f32],
    y: &mut [f32],
) -> bool {
    let (in_features, out_features) = (weights.shape.in_features, weights.shape.out_features);
    let num_threads = cpu_matmul_threads();
    let chunk_rows = out_features.div_ceil(num_threads).next_multiple_of(4);
    let chunk_elems = chunk_rows * num_tokens;
    if num_threads <= 1 || chunk_rows == 0 || chunk_elems == 0 {
        return false;
    }
    let x_slice = x.get(..num_tokens * in_features).unwrap_or(x);
    flm_common::parallel_scoped::scoped_chunks_mut(
        staged,
        chunk_elems,
        |chunk_idx, staged_chunk| {
            let row_offset = chunk_idx * chunk_rows;
            if row_offset >= out_features {
                return;
            }
            let rows_in_chunk = (out_features - row_offset).min(chunk_rows);
            let _worker_guard = enter_matmul_worker();
            compute_qmm_rows_staged(
                x_slice,
                weights,
                num_tokens,
                all_sums,
                row_offset,
                rows_in_chunk,
                staged_chunk,
            );
        },
    );
    for (chunk_idx, staged_chunk) in staged.chunks(chunk_elems).enumerate() {
        let row_offset = chunk_idx * chunk_rows;
        if row_offset >= out_features {
            break;
        }
        let rows_in_chunk = (out_features - row_offset).min(chunk_rows);
        for tok_idx in 0..num_tokens {
            let dst_base = tok_idx * out_features + row_offset;
            if let (Some(src), Some(dst)) = (
                staged_chunk.get(tok_idx * rows_in_chunk..(tok_idx + 1) * rows_in_chunk),
                y.get_mut(dst_base..dst_base + rows_in_chunk),
            ) {
                dst.copy_from_slice(src);
            }
        }
    }
    true
}

/// Multi-token quantized matrix multiplication (`Y = X @ W^T`, `L137.B.1`).
/// # Errors
/// Returns [`Error::Quant`] if matrix or buffer dimensions fail validation.
pub fn qgemm<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    qmm_impl(x, weights, num_tokens, y)
}

/// Multi-token quantized matrix multiplication (`Y = X @ W^T`).
/// # Errors
/// Returns [`Error::Quant`] if matrix or buffer dimensions fail validation.
#[inline]
pub fn qmm<S: ScaleBiasParam, B: ScaleBiasParam>(
    x: &[f32],
    weights: &QuantizedMatrix<'_, S, B>,
    num_tokens: usize,
    y: &mut [f32],
) -> Result<()> {
    qgemm(x, weights, num_tokens, y)
}

/// Single-token expert-gathered matrix-vector multiplication: `y = x @ W_{expert}^T`.
///
/// # Errors
/// Returns [`Error::Quant`] if `expert` is out of bounds or dimensions fail validation.
pub fn gather_qmv(
    x: &[f32],
    weights: &StackedQuantizedWeights<'_>,
    expert: impl Into<ExpertId>,
    y: &mut [f32],
) -> Result<()> {
    qmv(x, &weights.expert_matrix(expert)?, y)
}

#[cfg(test)]
mod tests;
