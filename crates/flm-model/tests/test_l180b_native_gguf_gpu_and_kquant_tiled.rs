// verification-level: V5
//! End-to-end V5 verification for `L180.B`:
//! 1. Zero-heap parallel streaming CPU `kquant_matmul_cpu` (`CountingAlloc` = `0` allocs/bytes) and
//!    4-row SIMD tiled `GgufTile4x8Matrix` (`Q5_K`, `Q3_K`, `Q2_K`, `IQ4_XS`, `Q4_K`, `Q6_K`,
//!    `Q8_0`, `IQ4_NL`) + `Q4_0x8Matrix` + compact lossless `deinterleave_heads_2`.
//! 2. Zero-copy `SliceSource` page/shared adoption and zero-copy `KquantWords::Mapped` (`0` host
//!    `Vec` copies over aligned `GgufMappedStore`).
//! 3. Native zero-bloat GGUF GPU weights (`device_bytes == raw_gguf_block_bytes` with zero `Affine8`
//!    2x expansion and zero lossy RTN `Affine4`) + `qmv_kquant_gpu` (`M = 1`), `mmq_kquant_gpu`
//!    (`M = 16`), and full GGUF `Model` GPU-vs-CPU logit parity on physical Vulkan hardware.
//! 4. Topology-aware `Parallelism` (`CpuTopology` physical-core & L3/CCD GEMV worker caps).
#![cfg(test)]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Instant,
};

use flm_common::{Error, LayerIdx, Result, WeightScheme};
use flm_model::{
    Model, QuantLinear,
    modules::linear::{
        RepackedTiles, lossy_affine4_requant_call_count, reset_lossy_affine4_requant_call_count,
    },
};
use flm_ops::{kernels::qmv_kquant::kquant_matmul_cpu, registry::MatmulPlan};
use flm_quant::{
    BLOCK_IQ4_NL_BYTES, BLOCK_IQ4_XS_BYTES, BLOCK_Q2_K_BYTES, BLOCK_Q3_K_BYTES, BLOCK_Q4_0_BYTES,
    BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, BlockIQ4_NL,
    BlockIQ4_XS, BlockQ2_K, BlockQ3_K, BlockQ4_K, BlockQ5_K, BlockQ6_K, Q4_0x8Matrix,
    Q8_BLOCK_ELEMS, QK_K, dequant_gguf_tensor, encode_gguf_wire_blocks, quantize_block_q8_0,
    repack_gguf_bytes_tile_4x8, unpack_gguf_bytes_tile_4x8,
};
use flm_safetensors::{
    AlignedPage, ByteSource, GgufMappedStore, GgufMetadataValue, GgufTensorType, PAGE_SIZE,
    SliceSource, build_gguf_v3_bytes, current_peak_rss_bytes,
};
use gpu_compute::ComputeDevice;

const MAX_RSS_BYTES: u64 = 1024 * 1024 * 1024;
const GGUF_ALIGN_BYTES: usize = 32;
const KQUANT_BENCH_OUT: usize = 512;
const KQUANT_BENCH_IN: usize = 1024;
const BATCH_M8: usize = 8;
const BATCH_M16: usize = 16;
const BATCH_M32: usize = 32;
const GPU_MAT_DIM: usize = 256;
const GPU_MAT_DIM_U32: u32 = 256;
const GPU_MAT_DIM_U64: u64 = 256;
const NON256_OUT_F: usize = 64;
const NON256_OUT_F_U32: u32 = 64;
const NON256_OUT_F_U64: u64 = 64;
const NON256_IN_F: usize = 320;
const NON256_IN_F_U32: u32 = 320;
const NON256_IN_F_U64: u64 = 320;
const NON256_FFN_DIM: usize = 576;
const NON256_FFN_DIM_U32: u32 = 576;
const NON256_FFN_DIM_U64: u64 = 576;
const NON256_HEAD_COUNT_U32: u32 = 5;
const ZERO_COPY_VEC_TEST_PAGES: usize = 2;
const MAX_SLICE_ADOPT_OVERHEAD_BYTES: usize = 128;
const MAX_GGUF_META_PARSE_PAGES: usize = 4;
const Q4_BENCH_DIM: usize = 2048;
const Q4K_BENCH_DIM: usize = 1024;
const BENCH_ITERS_20: u32 = 20;
const BENCH_ITERS_50: u32 = 50;
const MICROSECONDS_PER_SEC: f64 = 1_000_000.0;
const HEAD_COUNT_TEST: usize = 4;
const HEAD_DIM_TEST: usize = 2;
const DEINT_OUT_ROWS: usize = HEAD_COUNT_TEST * HEAD_DIM_TEST * 2;
const STREAM_CPU_EXACT_TOL: f32 = 1.0e-4;
const TILED_Q8_REL_L2_TOL: f64 = 2.5e-2;
const GPU_MMQ_REL_L2_TOL: f64 = 2.5e-2;
const MODEL_GPU_EXACT_TOL: f32 = 5.0e-5;
const MODEL_GPU_TILED_CPU_REL_L2_TOL: f64 = 2.5e-2;
const MODEL_XAVIER_WEIGHT_SCALE: f32 = 0.04;
const PROMPT_TOKEN_ID: u32 = 5;

const META_ARCH_KEY: &str = "general.architecture";
const ARCH_LLAMA: &str = "llama";
const META_BLOCK_COUNT: &str = "llama.block_count";
const META_EMB_LEN: &str = "llama.embedding_length";
const META_FFN_LEN: &str = "llama.feed_forward_length";
const META_HEAD_COUNT: &str = "llama.attention.head_count";
const META_HEAD_COUNT_KV: &str = "llama.attention.head_count_kv";
const META_CTX_LEN: &str = "llama.context_length";
const META_VOCAB_SIZE: &str = "llama.vocab_size";

const TENSOR_TOKEN_EMBD: &str = "token_embd.weight";
const TENSOR_OUTPUT_NORM: &str = "output_norm.weight";
const TENSOR_OUTPUT: &str = "output.weight";
const TENSOR_ATTN_NORM: &str = "blk.0.attn_norm.weight";
const TENSOR_FFN_NORM: &str = "blk.0.ffn_norm.weight";
const TENSOR_ATTN_Q: &str = "blk.0.attn_q.weight";
const TENSOR_ATTN_K: &str = "blk.0.attn_k.weight";
const TENSOR_ATTN_V: &str = "blk.0.attn_v.weight";
const TENSOR_ATTN_OUT: &str = "blk.0.attn_output.weight";
const TENSOR_FFN_GATE: &str = "blk.0.ffn_gate.weight";
const TENSOR_FFN_UP: &str = "blk.0.ffn_up.weight";
const TENSOR_FFN_DOWN: &str = "blk.0.ffn_down.weight";

struct CountingAlloc;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIAL_LOCK: Mutex<()> = Mutex::new(());

fn lock_test_serial() -> MutexGuard<'static, ()> {
    TEST_SERIAL_LOCK
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: Delegates directly to `std::alloc::System` while incrementing relaxed atomic counters.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Forwarded to `System::alloc` with identical `layout`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Forwarded to `System::alloc_zeroed` with identical `layout`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: Forwarded to `System::realloc` with identical `ptr`, `layout`, and `new_size`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarded to `System::dealloc` with identical `ptr` and `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOC_CALLS.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNT_ACTIVE.store(true, Ordering::SeqCst);
    let out = f();
    COUNT_ACTIVE.store(false, Ordering::SeqCst);
    (
        out,
        ALLOC_CALLS.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

fn terr(msg: impl std::fmt::Display) -> Error {
    Error::Tensor(msg.to_string())
}

fn gerr(msg: impl std::fmt::Display) -> Error {
    Error::Compute(msg.to_string())
}

fn make_signal(len: usize, seed: usize, scale: f32) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let phase_u16 = u16::try_from((idx * 13 + seed * 7) % 997).map_err(terr)?;
        let phase = f32::from(phase_u16);
        out.push(scale * (0.63 * (phase * 0.137).sin() - 0.37 * (phase * 0.071).cos()));
    }
    Ok(out)
}

fn encode_gguf_payload(gt: GgufTensorType, dense: &[f32]) -> Result<Vec<u8>> {
    match gt {
        GgufTensorType::Q4_0 => {
            let num_blocks = dense.len().div_euclid(Q8_BLOCK_ELEMS);
            let mut out = Vec::with_capacity(num_blocks * BLOCK_Q4_0_BYTES);
            for chunk in dense.as_chunks::<Q8_BLOCK_ELEMS>().0 {
                let max_abs = chunk.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                let d_bits = flm_quant::f32_to_f16_bits(max_abs / 7.5_f32);
                let eff_d = flm_quant::f16_bits_to_f32(d_bits);
                let mut qs = [0x88_u8; 16];
                if eff_d > 0.0 {
                    for h in 0..16 {
                        let lo = ((chunk[h] / eff_d).round() + 8.0).clamp(0.0, 15.0);
                        let hi = ((chunk[h + 16] / eff_d).round() + 8.0).clamp(0.0, 15.0);
                        let mut lo_n = 0_u8;
                        let mut hi_n = 0_u8;
                        for cand in 0_u8..=15_u8 {
                            if f32::from(cand) <= lo {
                                lo_n = cand;
                            }
                            if f32::from(cand) <= hi {
                                hi_n = cand;
                            }
                        }
                        qs[h] = lo_n | (hi_n << 4);
                    }
                }
                out.extend_from_slice(&d_bits.to_le_bytes());
                out.extend_from_slice(&qs);
            }
            Ok(out)
        }
        GgufTensorType::Iq4Nl => {
            let blocks: Vec<BlockIQ4_NL> = dense
                .as_chunks::<Q8_BLOCK_ELEMS>()
                .0
                .iter()
                .map(|c| {
                    let mut arr = [0.0_f32; Q8_BLOCK_ELEMS];
                    arr.copy_from_slice(c);
                    BlockIQ4_NL::quantize_block_with_imatrix(&arr, None)
                })
                .collect();
            Ok(encode_gguf_wire_blocks(&blocks))
        }
        GgufTensorType::Q8_0 => {
            let blocks: Vec<_> = dense
                .as_chunks::<Q8_BLOCK_ELEMS>()
                .0
                .iter()
                .map(|c| {
                    let mut arr = [0.0_f32; Q8_BLOCK_ELEMS];
                    arr.copy_from_slice(c);
                    quantize_block_q8_0(&arr)
                })
                .collect();
            Ok(encode_gguf_wire_blocks(&blocks))
        }
        GgufTensorType::Q4K
        | GgufTensorType::Q5K
        | GgufTensorType::Q6K
        | GgufTensorType::Q3K
        | GgufTensorType::Q2K
        | GgufTensorType::Iq4Xs => encode_superblock_payload(gt, dense),
        other => Err(terr(format!("unsupported test GGUF type {other:?}"))),
    }
}

fn wire_super<const BYTES: usize, B: flm_quant::GgufWireBlock<QK_K, BYTES>>(
    supers: &[[f32; QK_K]],
    q: fn(&[f32; QK_K]) -> B,
) -> Vec<u8> {
    encode_gguf_wire_blocks(&supers.iter().map(q).collect::<Vec<_>>())
}

fn encode_superblock_payload(gt: GgufTensorType, dense: &[f32]) -> Result<Vec<u8>> {
    let supers: Vec<[f32; QK_K]> = dense
        .as_chunks::<QK_K>()
        .0
        .iter()
        .map(|c| {
            let mut arr = [0.0_f32; QK_K];
            arr.copy_from_slice(c);
            arr
        })
        .collect();
    match gt {
        GgufTensorType::Q4K => Ok(wire_super(&supers, BlockQ4_K::quantize_superblock)),
        GgufTensorType::Q5K => Ok(wire_super(&supers, BlockQ5_K::quantize_superblock)),
        GgufTensorType::Q6K => Ok(wire_super(&supers, BlockQ6_K::quantize_superblock)),
        GgufTensorType::Q3K => Ok(wire_super(&supers, BlockQ3_K::quantize_superblock)),
        GgufTensorType::Q2K => Ok(wire_super(&supers, BlockQ2_K::quantize_superblock)),
        GgufTensorType::Iq4Xs => Ok(wire_super(&supers, BlockIQ4_XS::quantize_superblock)),
        other => Err(terr(format!("expected super-block format, got {other:?}"))),
    }
}

fn exact_f32_matmul(
    gt: GgufTensorType,
    raw: &[u8],
    x: &[f32],
    (m, out_f, in_f): (usize, usize, usize),
) -> Result<Vec<f32>> {
    let mut w_f32 = vec![0.0_f32; out_f * in_f];
    dequant_gguf_tensor(gt, raw, &mut w_f32)?;
    let mut out = vec![0.0_f32; m * out_f];
    for tok in 0..m {
        let x_row = x
            .get(tok * in_f..(tok + 1) * in_f)
            .ok_or_else(|| terr("x slice out of bounds"))?;
        for (n, w_row) in w_f32.chunks_exact(in_f).enumerate() {
            let slot = out
                .get_mut(tok * out_f + n)
                .ok_or_else(|| terr("out slice out of bounds"))?;
            *slot = w_row.iter().zip(x_row).map(|(&w, &xv)| w * xv).sum();
        }
    }
    Ok(out)
}

fn max_abs_diff(lhs: &[f32], rhs: &[f32]) -> f32 {
    lhs.iter()
        .zip(rhs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
}

const NINE_FORMATS: [(GgufTensorType, WeightScheme, usize, usize); 9] = [
    (
        GgufTensorType::Q4_0,
        WeightScheme::Affine4 {
            group: Q8_BLOCK_ELEMS,
        },
        Q8_BLOCK_ELEMS,
        BLOCK_Q4_0_BYTES,
    ),
    (
        GgufTensorType::Iq4Nl,
        WeightScheme::Iq4Nl,
        Q8_BLOCK_ELEMS,
        BLOCK_IQ4_NL_BYTES,
    ),
    (
        GgufTensorType::Q8_0,
        WeightScheme::Affine8 {
            group: Q8_BLOCK_ELEMS,
        },
        Q8_BLOCK_ELEMS,
        BLOCK_Q8_0_BYTES,
    ),
    (
        GgufTensorType::Q4K,
        WeightScheme::Q4K,
        QK_K,
        BLOCK_Q4_K_BYTES,
    ),
    (
        GgufTensorType::Q5K,
        WeightScheme::Q5K,
        QK_K,
        BLOCK_Q5_K_BYTES,
    ),
    (
        GgufTensorType::Q6K,
        WeightScheme::Q6K,
        QK_K,
        BLOCK_Q6_K_BYTES,
    ),
    (
        GgufTensorType::Q3K,
        WeightScheme::Q3K,
        QK_K,
        BLOCK_Q3_K_BYTES,
    ),
    (
        GgufTensorType::Q2K,
        WeightScheme::Q2K,
        QK_K,
        BLOCK_Q2_K_BYTES,
    ),
    (
        GgufTensorType::Iq4Xs,
        WeightScheme::Iq4Xs,
        QK_K,
        BLOCK_IQ4_XS_BYTES,
    ),
];

#[test]
fn test_l180b_zero_heap_parallel_kquant_cpu_and_tiled_4x8_all_formats() -> Result<()> {
    let _serial_guard = lock_test_serial();
    let par = flm_common::Parallelism::current();
    let topo = flm_common::Parallelism::topology();
    assert!(topo.physical_cores.get() >= 1 && topo.logical_cpus >= topo.physical_cores);
    assert!(topo.gemv_worker_cap() >= 1 && topo.gemv_worker_cap() <= topo.compute_worker_cap());
    assert!(par.gemv_worker_count() <= par.worker_count());

    let out_f = DEINT_OUT_ROWS;
    let in_f = QK_K * 2;
    let dense_w = make_signal(out_f * in_f, 11, 0.45)?;
    let x_m1 = make_signal(in_f, 23, 0.8)?;
    let x_m8 = make_signal(BATCH_M8 * in_f, 37, 0.8)?;

    for &(gt, scheme, blk_elems, blk_bytes) in &NINE_FORMATS {
        let raw = encode_gguf_payload(gt, &dense_w)?;
        let expected_bytes = (out_f * in_f).div_euclid(blk_elems) * blk_bytes;
        assert_eq!(raw.len(), expected_bytes, "{gt:?} byte size");

        let ref_m1 = exact_f32_matmul(gt, &raw, &x_m1, (1, out_f, in_f))?;
        let ref_m8 = exact_f32_matmul(gt, &raw, &x_m8, (BATCH_M8, out_f, in_f))?;
        let mut out_m1 = vec![0.0_f32; out_f];
        let mut out_m8 = vec![0.0_f32; BATCH_M8 * out_f];

        // Warmup thread pool once before steady-state zero-heap measurement.
        kquant_matmul_cpu(scheme, &raw, &x_m1, &mut out_m1, (1, out_f, in_f))?;
        let (status_m1, calls_m1, bytes_m1) = measure_allocs(|| {
            kquant_matmul_cpu(scheme, &raw, &x_m1, &mut out_m1, (1, out_f, in_f))
        });
        status_m1?;
        assert_eq!(
            (calls_m1, bytes_m1),
            (0, 0),
            "{gt:?} M=1 must allocate 0 heap bytes"
        );
        assert!(max_abs_diff(&out_m1, &ref_m1) < STREAM_CPU_EXACT_TOL);

        kquant_matmul_cpu(scheme, &raw, &x_m8, &mut out_m8, (BATCH_M8, out_f, in_f))?;
        let (status_m8, calls_m8, bytes_m8) = measure_allocs(|| {
            kquant_matmul_cpu(scheme, &raw, &x_m8, &mut out_m8, (BATCH_M8, out_f, in_f))
        });
        status_m8?;
        assert_eq!(
            (calls_m8, bytes_m8),
            (0, 0),
            "{gt:?} M=8 must allocate 0 heap bytes"
        );
        assert!(max_abs_diff(&out_m8, &ref_m8) < STREAM_CPU_EXACT_TOL);

        verify_cpu_tiled_format(gt, &raw, (&x_m1, &x_m8), (&ref_m1, &ref_m8), (out_f, in_f))?;
    }
    assert!(current_peak_rss_bytes() < MAX_RSS_BYTES);
    Ok(())
}

fn verify_cpu_tiled_format(
    gt: GgufTensorType,
    raw: &[u8],
    (x_m1, x_m8): (&[f32], &[f32]),
    (ref_m1, ref_m8): (&[f32], &[f32]),
    (out_f, in_f): (usize, usize),
) -> Result<()> {
    if gt == GgufTensorType::Q4_0 {
        let q4_mat = Q4_0x8Matrix::from_gguf_bytes(raw, out_f, in_f)?;
        let mut y_q4_m1 = vec![0.0_f32; out_f];
        let mut y_q4_m8 = vec![0.0_f32; BATCH_M8 * out_f];
        q4_mat.qmv(x_m1, &mut y_q4_m1)?;
        let (rq1, cq1, bq1) = measure_allocs(|| q4_mat.qmv(x_m1, &mut y_q4_m1));
        rq1?;
        assert_eq!((cq1, bq1), (0, 0), "Q4_0x8Matrix qmv 0 heap allocs");
        flm_testkit::tolerance::assert_rel_l2(&y_q4_m1, ref_m1, TILED_Q8_REL_L2_TOL);
        q4_mat.qmm(x_m8, BATCH_M8, &mut y_q4_m8)?;
        let (rq8, cq8, bq8) = measure_allocs(|| q4_mat.qmm(x_m8, BATCH_M8, &mut y_q4_m8));
        rq8?;
        assert_eq!((cq8, bq8), (0, 0), "Q4_0x8Matrix qmm 0 heap allocs");
        flm_testkit::tolerance::assert_rel_l2(&y_q4_m8, ref_m8, TILED_Q8_REL_L2_TOL);
        let lin = QuantLinear::from_repacked_tiles(RepackedTiles::Q4_0(q4_mat));
        let deint = lin.deinterleave_heads_2(HEAD_COUNT_TEST, HEAD_DIM_TEST)?;
        assert!(matches!(
            deint.repacked_tile_4x8(),
            Some(RepackedTiles::Q4_0(_))
        ));
        return Ok(());
    }

    let tile = repack_gguf_bytes_tile_4x8(gt, raw, out_f, in_f)?
        .ok_or_else(|| terr(format!("expected 4x8 tile support for {gt:?}")))?;
    assert_eq!(
        unpack_gguf_bytes_tile_4x8(&tile),
        raw,
        "{gt:?} unpack round-trip"
    );

    let mut y_m1 = vec![0.0_f32; out_f];
    let mut y_m8 = vec![0.0_f32; BATCH_M8 * out_f];
    tile.compute_qmv(x_m1, &mut y_m1)?;
    let (r1, c1, b1) = measure_allocs(|| tile.compute_qmv(x_m1, &mut y_m1));
    r1?;
    assert_eq!((c1, b1), (0, 0), "{gt:?} tiled compute_qmv 0 heap allocs");
    flm_testkit::tolerance::assert_rel_l2(&y_m1, ref_m1, TILED_Q8_REL_L2_TOL);

    tile.compute_qmm(x_m8, BATCH_M8, &mut y_m8)?;
    let (r8, c8, b8) = measure_allocs(|| tile.compute_qmm(x_m8, BATCH_M8, &mut y_m8));
    r8?;
    assert_eq!((c8, b8), (0, 0), "{gt:?} tiled compute_qmm 0 heap allocs");
    flm_testkit::tolerance::assert_rel_l2(&y_m8, ref_m8, TILED_Q8_REL_L2_TOL);

    // Verify lossless compact head deinterleaving stays RepackedTiles::Gguf (no 2x Affine8 bloat).
    let lin = QuantLinear::from_repacked_tiles(RepackedTiles::Gguf(tile));
    assert_eq!(lin.resident_weight_bytes(), raw.len());
    let deint = lin.deinterleave_heads_2(HEAD_COUNT_TEST, HEAD_DIM_TEST)?;
    assert!(
        matches!(deint.repacked_tile_4x8(), Some(RepackedTiles::Gguf(_))),
        "{gt:?} deinterleave_heads_2 must stay compact RepackedTiles::Gguf"
    );
    assert_eq!(deint.resident_weight_bytes(), raw.len());
    Ok(())
}

#[test]
fn test_l180b_slice_source_and_kquant_raw_mat_zero_copy() -> Result<()> {
    let _serial_guard = lock_test_serial();
    let mut aligned_pages = vec![AlignedPage([0_u8; PAGE_SIZE]); ZERO_COPY_VEC_TEST_PAGES];
    let page_bytes: &mut [u8] = bytemuck::cast_slice_mut(aligned_pages.as_mut_slice());
    for (i, b) in page_bytes.iter_mut().enumerate() {
        *b = u8::try_from(i % 251).map_err(terr)?;
    }
    let page_ptr = page_bytes.as_ptr();
    let page_len = page_bytes.len();
    let src_from_pages = SliceSource::from_aligned_pages(aligned_pages, page_len);
    let full = src_from_pages.slice_u64(0..u64::try_from(page_len).map_err(terr)?)?;
    assert!(
        std::ptr::eq(full.as_ptr(), page_ptr),
        "from_aligned_pages must be zero-copy"
    );
    let cloned_src = src_from_pages.clone();
    let cloned_full = cloned_src.slice_u64(0..u64::try_from(page_len).map_err(terr)?)?;
    assert!(
        std::ptr::eq(cloned_full.as_ptr(), page_ptr),
        "SliceSource::clone must share Arc"
    );

    let shared: Arc<[u8]> = Arc::from(vec![0x3C_u8; 512]);
    let shared_ptr = shared.as_ptr();
    let shared_src = SliceSource::from_shared_bytes(Arc::clone(&shared));
    assert!(std::ptr::eq(
        shared_src.slice_u64(0..512)?.as_ptr(),
        shared_ptr
    ));

    let heap_vec = vec![0xA5_u8; PAGE_SIZE * ZERO_COPY_VEC_TEST_PAGES];
    let heap_vec_ptr = heap_vec.as_ptr();
    let heap_vec_len = heap_vec.len();
    let (vec_src, _vec_calls, vec_alloc_bytes) = measure_allocs(|| SliceSource::new(heap_vec));
    assert!(vec_src.is_zero_copy_backed());
    assert!(
        vec_alloc_bytes <= MAX_SLICE_ADOPT_OVERHEAD_BYTES,
        "SliceSource::new on standard Vec<u8> must allocate 0 AlignedPage copy bytes (got {vec_alloc_bytes})"
    );
    assert!(std::ptr::eq(
        vec_src
            .slice_u64(0..u64::try_from(heap_vec_len).map_err(terr)?)?
            .as_ptr(),
        heap_vec_ptr
    ));

    let dense = make_signal(GPU_MAT_DIM * GPU_MAT_DIM, 5, 0.3)?;
    let q6k_raw = encode_gguf_payload(GgufTensorType::Q6K, &dense)?;
    let dims = [GPU_MAT_DIM_U64, GPU_MAT_DIM_U64];
    let norm_dims = [GPU_MAT_DIM_U64];
    let ones_bytes: Vec<u8> = bytemuck::cast_slice(&vec![1.0_f32; GPU_MAT_DIM]).to_vec();
    let gguf_bytes = build_gguf_v3_bytes(
        &llama_1layer_metadata(),
        &llama_1layer_tensors(&dims, &norm_dims, &ones_bytes, &q6k_raw, &q6k_raw, &q6k_raw),
        GGUF_ALIGN_BYTES,
    )?;
    let orig_gguf_addr = gguf_bytes.as_ptr().addr();
    let orig_gguf_len = gguf_bytes.len();
    assert!(orig_gguf_len > PAGE_SIZE * MAX_GGUF_META_PARSE_PAGES);
    let (store_res, _fv_calls, fv_alloc_bytes) =
        measure_allocs(|| GgufMappedStore::from_vec(gguf_bytes));
    let store = Arc::new(store_res?);
    assert!(
        fv_alloc_bytes < PAGE_SIZE * MAX_GGUF_META_PARSE_PAGES,
        "GgufMappedStore::from_vec must allocate 0 duplicate backing pages (allocated {fv_alloc_bytes} B for {orig_gguf_len} B GGUF)"
    );
    let out_desc = store
        .tensors()
        .get(TENSOR_OUTPUT)
        .ok_or_else(|| terr("missing output.weight descriptor"))?;
    assert_eq!(
        store.tensor_bytes(TENSOR_OUTPUT)?.as_ptr().addr(),
        orig_gguf_addr + out_desc.abs_offset,
        "GgufMappedStore::from_vec must borrow directly from the original Vec<u8> allocation"
    );
    let cpu_model = Model::from_gguf_store(Arc::new(flm_ops::CpuDevice::new()), &store, None)?;
    assert!(matches!(
        cpu_model.lm_head.repacked_tile_4x8(),
        Some(RepackedTiles::Gguf(_))
    ));

    #[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
    {
        let vk: Arc<dyn ComputeDevice> =
            Arc::new(gpu_compute::vulkan::Context::new().map_err(gerr)?);
        let gpu_model = Model::from_gguf_store(vk, &store, None)?;
        let Some(RepackedTiles::Kquant(kq_mat)) = gpu_model.lm_head.repacked_tile_4x8() else {
            return Err(terr("expected RepackedTiles::Kquant on GPU lm_head"));
        };
        assert!(
            kq_mat.is_zero_copy_mapped(),
            "KquantRawMat must borrow aligned GgufMappedStore bytes with 0 host copies"
        );
        let mapped_slice = store.tensor_bytes(TENSOR_OUTPUT)?;
        assert!(std::ptr::eq(
            kq_mat.raw_bytes().as_ptr(),
            mapped_slice.as_ptr()
        ));
        assert_eq!(kq_mat.raw_byte_len, q6k_raw.len());
    }
    Ok(())
}

fn llama_1layer_metadata_for(
    (emb, ffn, heads, vocab): (u32, u32, u32, u32),
) -> [(&'static str, GgufMetadataValue); 8] {
    [
        (
            META_ARCH_KEY,
            GgufMetadataValue::String(ARCH_LLAMA.to_owned()),
        ),
        (META_BLOCK_COUNT, GgufMetadataValue::U32(1)),
        (META_EMB_LEN, GgufMetadataValue::U32(emb)),
        (META_FFN_LEN, GgufMetadataValue::U32(ffn)),
        (META_HEAD_COUNT, GgufMetadataValue::U32(heads)),
        (META_HEAD_COUNT_KV, GgufMetadataValue::U32(heads)),
        (META_CTX_LEN, GgufMetadataValue::U32(512)),
        (META_VOCAB_SIZE, GgufMetadataValue::U32(vocab)),
    ]
}

fn llama_1layer_metadata() -> [(&'static str, GgufMetadataValue); 8] {
    llama_1layer_metadata_for((GPU_MAT_DIM_U32, GPU_MAT_DIM_U32, 4, GPU_MAT_DIM_U32))
}

fn llama_1layer_uniform_tensors<'a>(
    [head_dims, attn_dims, ffn_up_dims, ffn_down_dims, norm_dims]: [&'a [u64]; 5],
    gt: GgufTensorType,
    norm_bytes: &'a [u8],
    [head_raw, attn_raw, ffn_raw]: [&'a [u8]; 3],
) -> [(&'static str, &'a [u64], GgufTensorType, &'a [u8]); 12] {
    [
        (TENSOR_TOKEN_EMBD, head_dims, gt, head_raw),
        (
            TENSOR_OUTPUT_NORM,
            norm_dims,
            GgufTensorType::F32,
            norm_bytes,
        ),
        (TENSOR_OUTPUT, head_dims, gt, head_raw),
        (TENSOR_ATTN_NORM, norm_dims, GgufTensorType::F32, norm_bytes),
        (TENSOR_FFN_NORM, norm_dims, GgufTensorType::F32, norm_bytes),
        (TENSOR_ATTN_Q, attn_dims, gt, attn_raw),
        (TENSOR_ATTN_K, attn_dims, gt, attn_raw),
        (TENSOR_ATTN_V, attn_dims, gt, attn_raw),
        (TENSOR_ATTN_OUT, attn_dims, gt, attn_raw),
        (TENSOR_FFN_GATE, ffn_up_dims, gt, ffn_raw),
        (TENSOR_FFN_UP, ffn_up_dims, gt, ffn_raw),
        (TENSOR_FFN_DOWN, ffn_down_dims, gt, ffn_raw),
    ]
}

fn llama_1layer_tensors<'a>(
    dims: &'a [u64],
    norm_dims: &'a [u64],
    ones_bytes: &'a [u8],
    q4_0_or_a: &'a [u8],
    q8_0_or_b: &'a [u8],
    iq4_or_c: &'a [u8],
) -> [(&'static str, &'a [u64], GgufTensorType, &'a [u8]); 12] {
    let is_q6 = q4_0_or_a.len() == GPU_MAT_DIM * BLOCK_Q6_K_BYTES;
    let (gt_a, gt_b, gt_c) = if is_q6 {
        (
            GgufTensorType::Q6K,
            GgufTensorType::Q6K,
            GgufTensorType::Q6K,
        )
    } else {
        (
            GgufTensorType::Q4_0,
            GgufTensorType::Q8_0,
            GgufTensorType::Iq4Nl,
        )
    };
    [
        (TENSOR_TOKEN_EMBD, dims, gt_a, q4_0_or_a),
        (
            TENSOR_OUTPUT_NORM,
            norm_dims,
            GgufTensorType::F32,
            ones_bytes,
        ),
        (TENSOR_OUTPUT, dims, gt_b, q8_0_or_b),
        (TENSOR_ATTN_NORM, norm_dims, GgufTensorType::F32, ones_bytes),
        (TENSOR_FFN_NORM, norm_dims, GgufTensorType::F32, ones_bytes),
        (TENSOR_ATTN_Q, dims, gt_a, q4_0_or_a),
        (TENSOR_ATTN_K, dims, gt_b, q8_0_or_b),
        (TENSOR_ATTN_V, dims, gt_c, iq4_or_c),
        (TENSOR_ATTN_OUT, dims, gt_a, q4_0_or_a),
        (TENSOR_FFN_GATE, dims, gt_a, q4_0_or_a),
        (TENSOR_FFN_UP, dims, gt_b, q8_0_or_b),
        (TENSOR_FFN_DOWN, dims, gt_c, iq4_or_c),
    ]
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_l180b_native_gguf_gpu_zero_bloat_vram_and_logit_parity() -> Result<()> {
    let _serial_guard = lock_test_serial();
    reset_lossy_affine4_requant_call_count();
    let vk: Arc<dyn ComputeDevice> = Arc::new(gpu_compute::vulkan::Context::new().map_err(gerr)?);
    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(flm_ops::CpuDevice::new());
    let reg = flm_ops::KernelRegistry::new(Arc::clone(&vk))?;

    let dense_mat = make_signal(GPU_MAT_DIM * GPU_MAT_DIM, 19, 0.35)?;
    let x_m1 = make_signal(GPU_MAT_DIM, 41, 0.75)?;
    let x_m16 = make_signal(BATCH_M16 * GPU_MAT_DIM, 53, 0.75)?;
    let dims = [GPU_MAT_DIM_U64, GPU_MAT_DIM_U64];
    let norm_dims = [GPU_MAT_DIM_U64];
    let ones_bytes: Vec<u8> = bytemuck::cast_slice(&vec![1.0_f32; GPU_MAT_DIM]).to_vec();

    // 1. Verify all 9 native GGUF block formats upload with exact raw byte footprint & tight M=1 / M=16 parity.
    for &(gt, expected_scheme, _, _) in &NINE_FORMATS {
        let raw = encode_gguf_payload(gt, &dense_mat)?;
        let store = Arc::new(GgufMappedStore::from_vec(build_gguf_v3_bytes(
            &llama_1layer_metadata(),
            &llama_1layer_uniform_tensors(
                [&dims, &dims, &dims, &dims, &norm_dims],
                gt,
                &ones_bytes,
                [&raw, &raw, &raw],
            ),
            GGUF_ALIGN_BYTES,
        )?)?);
        // Verify Q2K via direct KquantRawMat + QuantLinear::forward_gpu, and all other 8 formats via full Model.
        if gt == GgufTensorType::Q2K {
            let kq_mat = flm_model::modules::linear::KquantRawMat {
                ggml_type: gt,
                scheme: expected_scheme,
                raw_byte_len: raw.len(),
                w_q: flm_model::modules::linear::KquantWords::Mapped {
                    store: Arc::clone(&store),
                    tensor_name: Arc::from(TENSOR_OUTPUT),
                    byte_len: raw.len(),
                },
                out_features: GPU_MAT_DIM,
                in_features: GPU_MAT_DIM,
            };
            assert!(kq_mat.is_zero_copy_mapped());
            let w_buf = Arc::new(
                gpu_compute::TypedBuffer::<u32>::storage_from(vk.as_ref(), &kq_mat.w_q)
                    .map_err(gerr)?,
            );
            assert_eq!(
                usize::try_from(w_buf.size_bytes()).map_err(terr)?,
                raw.len()
            );
            let lin = QuantLinear::from_repacked_tiles_with_device(
                RepackedTiles::Kquant(kq_mat),
                &vk,
                w_buf,
            );
            let mut gpu_out_m1 = vec![0.0_f32; GPU_MAT_DIM];
            let mut gpu_out_m16 = vec![0.0_f32; BATCH_M16 * GPU_MAT_DIM];
            let p1 = lin.forward_gpu(&reg, &x_m1, 1, &mut gpu_out_m1)?;
            let p16 = lin.forward_gpu(&reg, &x_m16, BATCH_M16, &mut gpu_out_m16)?;
            assert_eq!(p1, MatmulPlan::Mmv);
            assert_eq!(
                p16,
                MatmulPlan::resolve(BATCH_M16, expected_scheme, vk.caps())
            );
            assert_ne!(p16, MatmulPlan::Mmv);
            let ref_m1 = exact_f32_matmul(gt, &raw, &x_m1, (1, GPU_MAT_DIM, GPU_MAT_DIM))?;
            let ref_m16 =
                exact_f32_matmul(gt, &raw, &x_m16, (BATCH_M16, GPU_MAT_DIM, GPU_MAT_DIM))?;
            flm_testkit::tolerance::assert_rel_l2(
                &gpu_out_m1,
                &ref_m1,
                flm_testkit::tolerance::TOL_CPU_GPU_F32,
            );
            flm_testkit::tolerance::assert_rel_l2(&gpu_out_m16, &ref_m16, GPU_MMQ_REL_L2_TOL);
        } else {
            let gpu_model = Model::from_gguf_store(Arc::clone(&vk), &store, None)?;
            let gw = gpu_model.ensure_graph_weights()?;
            assert_eq!(gw.lm_head().kquant_scheme(), Some(expected_scheme));
            assert_eq!(
                usize::try_from(gw.lm_head().w_q.size_bytes()).map_err(terr)?,
                raw.len(),
                "{gt:?} GPU VkBuffer size must equal exact raw GGUF block bytes without Affine8 bloat"
            );
            let mut gpu_out_m1 = vec![0.0_f32; GPU_MAT_DIM];
            let mut gpu_out_m16 = vec![0.0_f32; BATCH_M16 * GPU_MAT_DIM];
            let p1 = gpu_model
                .lm_head
                .forward_gpu(&reg, &x_m1, 1, &mut gpu_out_m1)?;
            let p16 = gpu_model
                .lm_head
                .forward_gpu(&reg, &x_m16, BATCH_M16, &mut gpu_out_m16)?;
            assert_eq!(p1, MatmulPlan::Mmv);
            assert_eq!(
                p16,
                MatmulPlan::resolve(BATCH_M16, expected_scheme, vk.caps())
            );
            assert_ne!(p16, MatmulPlan::Mmv);
            let ref_m1 = exact_f32_matmul(gt, &raw, &x_m1, (1, GPU_MAT_DIM, GPU_MAT_DIM))?;
            let ref_m16 =
                exact_f32_matmul(gt, &raw, &x_m16, (BATCH_M16, GPU_MAT_DIM, GPU_MAT_DIM))?;
            flm_testkit::tolerance::assert_rel_l2(
                &gpu_out_m1,
                &ref_m1,
                flm_testkit::tolerance::TOL_CPU_GPU_F32,
            );
            flm_testkit::tolerance::assert_rel_l2(&gpu_out_m16, &ref_m16, GPU_MMQ_REL_L2_TOL);
        }
    }

    // 2. Non-256 32-element aligned [64, 320] & [320, 576] GGUF GPU zero-bloat VRAM + CPU parity.
    verify_non256_32block_gpu_and_cpu_parity(&vk, &cpu_dev, &reg)?;

    // 3. Full 1-layer GGUF model mixing Q4_0, Q8_0, and IQ4_NL: verify exact VRAM bytes + full forward parity.
    verify_mixed_32block_model_on_gpu(&vk, &cpu_dev, &reg, &ones_bytes)?;
    assert_eq!(
        lossy_affine4_requant_call_count(),
        0,
        "Native GGUF GPU path must execute zero lossy Affine4 re-quantizations"
    );
    assert!(current_peak_rss_bytes() < MAX_RSS_BYTES);
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn verify_mixed_32block_model_on_gpu(
    vk: &Arc<dyn ComputeDevice>,
    cpu_dev: &Arc<dyn ComputeDevice>,
    reg: &flm_ops::KernelRegistry,
    ones_bytes: &[u8],
) -> Result<()> {
    let n_elem = GPU_MAT_DIM * GPU_MAT_DIM;
    let q4_0_raw = encode_gguf_payload(
        GgufTensorType::Q4_0,
        &make_signal(n_elem, 19, MODEL_XAVIER_WEIGHT_SCALE)?,
    )?;
    let q8_0_raw = encode_gguf_payload(
        GgufTensorType::Q8_0,
        &make_signal(n_elem, 29, MODEL_XAVIER_WEIGHT_SCALE)?,
    )?;
    let iq4_raw = encode_gguf_payload(
        GgufTensorType::Iq4Nl,
        &make_signal(n_elem, 31, MODEL_XAVIER_WEIGHT_SCALE)?,
    )?;
    let dims = [GPU_MAT_DIM_U64, GPU_MAT_DIM_U64];
    let norm_dims = [GPU_MAT_DIM_U64];
    let store = Arc::new(GgufMappedStore::from_vec(build_gguf_v3_bytes(
        &llama_1layer_metadata(),
        &llama_1layer_tensors(
            &dims, &norm_dims, ones_bytes, &q4_0_raw, &q8_0_raw, &iq4_raw,
        ),
        GGUF_ALIGN_BYTES,
    )?)?);

    let gpu_model = Model::from_gguf_store(Arc::clone(vk), &store, None)?;
    let cpu_model = Model::from_gguf_store(Arc::clone(cpu_dev), &store, None)?;
    let gw = gpu_model.ensure_graph_weights()?;
    let l0 = gw.layer(LayerIdx::new(0))?;
    let flm_model::model::graph_weights::AttentionWeights::Gqa(gqa) = &l0.attention else {
        return Err(terr("expected GQA weights"));
    };
    assert_eq!(
        usize::try_from(gqa.q.w_q.size_bytes()).map_err(terr)?,
        q4_0_raw.len()
    );
    assert_eq!(
        usize::try_from(gqa.k.w_q.size_bytes()).map_err(terr)?,
        q8_0_raw.len()
    );
    assert_eq!(
        usize::try_from(gqa.v.w_q.size_bytes()).map_err(terr)?,
        iq4_raw.len()
    );

    let mut exact_state = gpu_model.create_state();
    let mut exact_logits = vec![0.0_f32; GPU_MAT_DIM];
    gpu_model.forward(&[PROMPT_TOKEN_ID], &mut exact_state, &mut exact_logits)?;

    let mut cpu_exact_state = cpu_model.create_state();
    let mut cpu_exact_logits = vec![0.0_f32; GPU_MAT_DIM];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        cpu_model.forward(
            &[PROMPT_TOKEN_ID],
            &mut cpu_exact_state,
            &mut cpu_exact_logits,
        )
    })?;

    let mut cpu_state = cpu_model.create_state();
    let mut cpu_logits = vec![0.0_f32; GPU_MAT_DIM];
    cpu_model.forward(&[PROMPT_TOKEN_ID], &mut cpu_state, &mut cpu_logits)?;

    let mut state = gpu_model.create_state();
    state
        .ensure_device_capacity(vk.as_ref(), 16, 0, 128)
        .map_err(gerr)?;
    let mut h_init = vec![0.0_f32; GPU_MAT_DIM];
    gpu_model
        .word_embeddings
        .embed_gather(&[PROMPT_TOKEN_ID], None, &mut h_init)?;
    let h_buf =
        gpu_compute::TypedBuffer::<f32>::storage_from(vk.as_ref(), &h_init).map_err(gerr)?;
    let out_logits =
        gpu_compute::TypedBuffer::<f32>::storage(vk.as_ref(), GPU_MAT_DIM).map_err(gerr)?;
    let arena = gpu_compute::TypedBuffer::<u32>::storage(vk.as_ref(), 64 * 1024).map_err(gerr)?;
    let pool = flm_model::model::ScratchRegionPool::new();
    let mut cmd = gpu_compute::CommandStream::recording(Arc::clone(vk)).map_err(gerr)?;
    let params = flm_model::model::ForwardParams {
        weights: &gw,
        kernels: reg,
        state: &state,
        arena: &arena,
        region_pool: Some(&pool),
        h_buf: &h_buf,
        out_logits: &out_logits,
        out_token_id: None,
        hidden_clip: gpu_model.hidden_clip,
        clip_counter_buf: None,
        slot_pool: None,
        taps: None,
        profiler: None,
    };
    gpu_model.record_forward(&mut cmd, &params)?;
    cmd.submit_and_wait().map_err(gerr)?;
    let gpu_logits = out_logits.read().map_err(gerr)?;

    assert!(max_abs_diff(&gpu_logits, &exact_logits) < MODEL_GPU_EXACT_TOL);
    flm_testkit::tolerance::assert_rel_l2(
        &gpu_logits,
        &exact_logits,
        flm_testkit::tolerance::TOL_CPU_GPU_F32,
    );
    flm_testkit::tolerance::assert_rel_l2(
        &gpu_logits,
        &cpu_exact_logits,
        flm_testkit::tolerance::TOL_CPU_GPU_F32,
    );
    flm_testkit::tolerance::assert_rel_l2(&gpu_logits, &cpu_logits, MODEL_GPU_TILED_CPU_REL_L2_TOL);
    println!(
        "AFTER GPU [256,256] VRAM bytes: Q4_0 w_q={} (raw={}), Q8_0 w_q={} (raw={}), IQ4_NL w_q={} (raw={})",
        gqa.q.w_q.size_bytes(),
        q4_0_raw.len(),
        gqa.k.w_q.size_bytes(),
        q8_0_raw.len(),
        gqa.v.w_q.size_bytes(),
        iq4_raw.len(),
    );
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn verify_non256_32block_gpu_and_cpu_parity(
    vk: &Arc<dyn ComputeDevice>,
    cpu_dev: &Arc<dyn ComputeDevice>,
    reg: &flm_ops::KernelRegistry,
) -> Result<()> {
    let head_raw_f32 = make_signal(NON256_OUT_F * NON256_IN_F, 21, 0.35)?;
    let attn_raw_f32 = make_signal(NON256_IN_F * NON256_IN_F, 27, 0.30)?;
    let ffn_raw_f32 = make_signal(NON256_FFN_DIM * NON256_IN_F, 33, 0.25)?;
    let x_m1 = make_signal(NON256_IN_F, 43, 0.75)?;
    let x_m16 = make_signal(BATCH_M16 * NON256_IN_F, 59, 0.75)?;
    let norm_bytes: Vec<u8> = bytemuck::cast_slice(&vec![1.0_f32; NON256_IN_F]).to_vec();
    let head_dims = [NON256_IN_F_U64, NON256_OUT_F_U64];
    let attn_dims = [NON256_IN_F_U64, NON256_IN_F_U64];
    let ffn_up_dims = [NON256_IN_F_U64, NON256_FFN_DIM_U64];
    let ffn_down_dims = [NON256_FFN_DIM_U64, NON256_IN_F_U64];
    let norm_dims = [NON256_IN_F_U64];
    let meta = llama_1layer_metadata_for((
        NON256_IN_F_U32,
        NON256_FFN_DIM_U32,
        NON256_HEAD_COUNT_U32,
        NON256_OUT_F_U32,
    ));

    for &(gt, expected_scheme, _, _) in &NINE_FORMATS[..3] {
        let head_raw = encode_gguf_payload(gt, &head_raw_f32)?;
        let attn_raw = encode_gguf_payload(gt, &attn_raw_f32)?;
        let ffn_raw = encode_gguf_payload(gt, &ffn_raw_f32)?;
        let store = Arc::new(GgufMappedStore::from_vec(build_gguf_v3_bytes(
            &meta,
            &llama_1layer_uniform_tensors(
                [
                    &head_dims,
                    &attn_dims,
                    &ffn_up_dims,
                    &ffn_down_dims,
                    &norm_dims,
                ],
                gt,
                &norm_bytes,
                [&head_raw, &attn_raw, &ffn_raw],
            ),
            GGUF_ALIGN_BYTES,
        )?)?);
        let gpu_model = Model::from_gguf_store(Arc::clone(vk), &store, None)?;
        let cpu_model = Model::from_gguf_store(Arc::clone(cpu_dev), &store, None)?;
        let gw = gpu_model.ensure_graph_weights()?;
        assert_eq!(gw.lm_head().kquant_scheme(), Some(expected_scheme));
        assert_eq!(
            usize::try_from(gw.lm_head().w_q.size_bytes()).map_err(terr)?,
            head_raw.len(),
            "{gt:?} [64, 320] GPU w_q must equal exact raw GGUF bytes without 2x Affine8 bloat"
        );
        let mut gpu_m1 = vec![0.0_f32; NON256_OUT_F];
        let mut gpu_m16 = vec![0.0_f32; BATCH_M16 * NON256_OUT_F];
        let p1 = gpu_model.lm_head.forward_gpu(reg, &x_m1, 1, &mut gpu_m1)?;
        let p16 = gpu_model
            .lm_head
            .forward_gpu(reg, &x_m16, BATCH_M16, &mut gpu_m16)?;
        assert_eq!(p1, MatmulPlan::Mmv);
        assert_eq!(
            p16,
            MatmulPlan::resolve(BATCH_M16, expected_scheme, vk.caps())
        );
        let ref_m1 = exact_f32_matmul(gt, &head_raw, &x_m1, (1, NON256_OUT_F, NON256_IN_F))?;
        let ref_m16 = exact_f32_matmul(
            gt,
            &head_raw,
            &x_m16,
            (BATCH_M16, NON256_OUT_F, NON256_IN_F),
        )?;
        let mut cpu_m1 = vec![0.0_f32; NON256_OUT_F];
        cpu_model.lm_head.forward_batch(&x_m1, 1, &mut cpu_m1);
        flm_testkit::tolerance::assert_rel_l2(
            &gpu_m1,
            &ref_m1,
            flm_testkit::tolerance::TOL_CPU_GPU_F32,
        );
        flm_testkit::tolerance::assert_rel_l2(&gpu_m16, &ref_m16, GPU_MMQ_REL_L2_TOL);
        flm_testkit::tolerance::assert_rel_l2(&gpu_m1, &cpu_m1, MODEL_GPU_TILED_CPU_REL_L2_TOL);
    }
    Ok(())
}

#[test]
fn test_l180b_after_throughput_and_memory_report() -> Result<()> {
    let _serial_guard = lock_test_serial();
    let par = flm_common::Parallelism::current();
    let topo = flm_common::Parallelism::topology();
    println!(
        "AFTER Parallelism: compute_workers={}, gemv_workers={}, physical_cores={}, l3_domains={}",
        par.worker_count(),
        par.gemv_worker_count(),
        topo.physical_cores,
        topo.l3_domains
    );

    let sbs = (KQUANT_BENCH_OUT * KQUANT_BENCH_IN).div_euclid(QK_K);
    let mut src_256 = [0.0_f32; QK_K];
    for (i, v) in src_256.iter_mut().enumerate() {
        let u = u16::try_from(i % 29).map_err(terr)?;
        *v = (f32::from(u) - 14.0) * 0.03125;
    }
    let q5_blk = BlockQ5_K::quantize_superblock(&src_256);
    let q5_bytes = encode_gguf_wire_blocks(&vec![q5_blk; sbs]);
    let x1 = vec![0.125_f32; KQUANT_BENCH_IN];
    let mut y1 = vec![0.0_f32; KQUANT_BENCH_OUT];
    let x8 = vec![0.125_f32; BATCH_M8 * KQUANT_BENCH_IN];
    let mut y8 = vec![0.0_f32; BATCH_M8 * KQUANT_BENCH_OUT];

    kquant_matmul_cpu(
        WeightScheme::Q5K,
        &q5_bytes,
        &x1,
        &mut y1,
        (1, KQUANT_BENCH_OUT, KQUANT_BENCH_IN),
    )?;
    let (res, calls_m1, bytes_m1) = measure_allocs(|| {
        kquant_matmul_cpu(
            WeightScheme::Q5K,
            &q5_bytes,
            &x1,
            &mut y1,
            (1, KQUANT_BENCH_OUT, KQUANT_BENCH_IN),
        )
    });
    res?;
    assert_eq!((calls_m1, bytes_m1), (0, 0));

    let t0 = Instant::now();
    for _ in 0..BENCH_ITERS_20 {
        kquant_matmul_cpu(
            WeightScheme::Q5K,
            &q5_bytes,
            &x1,
            &mut y1,
            (1, KQUANT_BENCH_OUT, KQUANT_BENCH_IN),
        )?;
        std::hint::black_box(&y1);
    }
    let kq_m1_us = t0.elapsed().as_secs_f64() * MICROSECONDS_PER_SEC / f64::from(BENCH_ITERS_20);

    let t1 = Instant::now();
    for _ in 0..BENCH_ITERS_20 {
        kquant_matmul_cpu(
            WeightScheme::Q5K,
            &q5_bytes,
            &x8,
            &mut y8,
            (BATCH_M8, KQUANT_BENCH_OUT, KQUANT_BENCH_IN),
        )?;
        std::hint::black_box(&y8);
    }
    let kq_m8_us = t1.elapsed().as_secs_f64() * MICROSECONDS_PER_SEC / f64::from(BENCH_ITERS_20);

    let q5_tile = repack_gguf_bytes_tile_4x8(
        GgufTensorType::Q5K,
        &q5_bytes,
        KQUANT_BENCH_OUT,
        KQUANT_BENCH_IN,
    )?
    .ok_or_else(|| terr("expected Q5_K tile"))?;
    q5_tile.compute_qmv(&x1, &mut y1)?;
    let t_tile1 = Instant::now();
    for _ in 0..BENCH_ITERS_50 {
        q5_tile.compute_qmv(&x1, &mut y1)?;
        std::hint::black_box(&y1);
    }
    let tile_q5_m1_us =
        t_tile1.elapsed().as_secs_f64() * MICROSECONDS_PER_SEC / f64::from(BENCH_ITERS_50);
    let t_tile8 = Instant::now();
    for _ in 0..BENCH_ITERS_20 {
        q5_tile.compute_qmm(&x8, BATCH_M8, &mut y8)?;
        std::hint::black_box(&y8);
    }
    let tile_q5_m8_us =
        t_tile8.elapsed().as_secs_f64() * MICROSECONDS_PER_SEC / f64::from(BENCH_ITERS_20);

    println!(
        "AFTER kquant_matmul_cpu Q5_K [512,1024]: M=1 {kq_m1_us:.1} us (alloc_calls={calls_m1}, alloc_bytes={bytes_m1}), M=8 {kq_m8_us:.1} us | Tiled Q5_K 4x8: M=1 {tile_q5_m1_us:.1} us, M=8 {tile_q5_m8_us:.1} us"
    );

    bench_q4_and_q4k_tiles(&src_256)?;
    Ok(())
}

fn bench_q4_and_q4k_tiles(src_256: &[f32; QK_K]) -> Result<()> {
    let q4_blocks = (Q4_BENCH_DIM * Q4_BENCH_DIM).div_euclid(Q8_BLOCK_ELEMS);
    let q4_raw = vec![0x55_u8; q4_blocks * BLOCK_Q4_0_BYTES];
    let q4_mat = Q4_0x8Matrix::from_gguf_bytes(&q4_raw, Q4_BENCH_DIM, Q4_BENCH_DIM)?;
    let x_q4_single = vec![0.1_f32; Q4_BENCH_DIM];
    let mut y_q4_single = vec![0.0_f32; Q4_BENCH_DIM];
    let x_q4_batch = vec![0.1_f32; BATCH_M32 * Q4_BENCH_DIM];
    let mut y_q4_batch = vec![0.0_f32; BATCH_M32 * Q4_BENCH_DIM];
    q4_mat.qmv(&x_q4_single, &mut y_q4_single)?;
    q4_mat.qmm(&x_q4_batch, BATCH_M32, &mut y_q4_batch)?;

    let t_a = Instant::now();
    for _ in 0..BENCH_ITERS_50 {
        q4_mat.qmv(&x_q4_single, &mut y_q4_single)?;
        std::hint::black_box(&y_q4_single);
    }
    let q4_single_us =
        t_a.elapsed().as_secs_f64() * MICROSECONDS_PER_SEC / f64::from(BENCH_ITERS_50);

    let t_b = Instant::now();
    for _ in 0..BENCH_ITERS_20 {
        q4_mat.qmm(&x_q4_batch, BATCH_M32, &mut y_q4_batch)?;
        std::hint::black_box(&y_q4_batch);
    }
    let q4_batch_us =
        t_b.elapsed().as_secs_f64() * MICROSECONDS_PER_SEC / f64::from(BENCH_ITERS_20);

    let q4k_blk = BlockQ4_K::quantize_superblock(src_256);
    let q4k_sbs = (Q4K_BENCH_DIM * Q4K_BENCH_DIM).div_euclid(QK_K);
    let super_raw = encode_gguf_wire_blocks(&vec![q4k_blk; q4k_sbs]);
    let q4k_tile = repack_gguf_bytes_tile_4x8(
        GgufTensorType::Q4K,
        &super_raw,
        Q4K_BENCH_DIM,
        Q4K_BENCH_DIM,
    )?
    .ok_or_else(|| terr("expected Q4_K tile"))?;
    let x_k_single = vec![0.1_f32; Q4K_BENCH_DIM];
    let mut y_k_single = vec![0.0_f32; Q4K_BENCH_DIM];
    let x_k_batch = vec![0.1_f32; BATCH_M16 * Q4K_BENCH_DIM];
    let mut y_k_batch = vec![0.0_f32; BATCH_M16 * Q4K_BENCH_DIM];
    q4k_tile.compute_qmv(&x_k_single, &mut y_k_single)?;
    q4k_tile.compute_qmm(&x_k_batch, BATCH_M16, &mut y_k_batch)?;

    let t_c = Instant::now();
    for _ in 0..BENCH_ITERS_50 {
        q4k_tile.compute_qmv(&x_k_single, &mut y_k_single)?;
        std::hint::black_box(&y_k_single);
    }
    let super_single_us =
        t_c.elapsed().as_secs_f64() * MICROSECONDS_PER_SEC / f64::from(BENCH_ITERS_50);

    let t_d = Instant::now();
    for _ in 0..BENCH_ITERS_20 {
        q4k_tile.compute_qmm(&x_k_batch, BATCH_M16, &mut y_k_batch)?;
        std::hint::black_box(&y_k_batch);
    }
    let super_batch_us =
        t_d.elapsed().as_secs_f64() * MICROSECONDS_PER_SEC / f64::from(BENCH_ITERS_20);

    println!(
        "AFTER Q4_0x8 [2048,2048]: M=1 {q4_single_us:.1} us, M=32 {q4_batch_us:.1} us | Q4_K tile [1024,1024]: M=1 {super_single_us:.1} us, M=16 {super_batch_us:.1} us"
    );
    Ok(())
}
