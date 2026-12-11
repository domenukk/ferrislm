// verification-level: V5
//! Test allocator
#![cfg(test)]
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

struct AllocTracker;
// SAFETY: We delegate alloc tracking and rely on System allocator without breaking contracts.
unsafe impl GlobalAlloc for AllocTracker {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.with(|c| c.set(c.get() + 1));
        ALLOC_BYTES.with(|c| c.set(c.get() + layout.size()));
        // SAFETY: We pass layout directly to System alloc validly.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: ptr and layout from System
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: AllocTracker = AllocTracker;

thread_local! {
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn get_alloc_count() -> usize {
    ALLOC_COUNT.with(Cell::get)
}

use flm_ops::kernels::{
    elementwise::silu_cpu,
    norm::rmsnorm_cpu,
    sampling::{argmax_cpu, softmax_cpu},
};
use flm_quant::QuantizedMatrix;

#[test]
fn test_zero_allocations() {
    let x = vec![0.5f32; 128];
    let weight = vec![1.0f32; 128];
    let mut out = vec![0.0f32; 128];
    let eps = 1e-5;
    let _count = get_alloc_count();

    let start_cases = get_alloc_count();
    rmsnorm_cpu(&x, &weight, eps, &mut out);
    assert_eq!(
        get_alloc_count() - start_cases,
        0,
        "rmsnorm_cpu allocated memory!"
    );

    let start = get_alloc_count();
    let _x = silu_cpu(0.5);
    assert_eq!(get_alloc_count() - start, 0, "silu_cpu allocated memory!");

    let start_softmax = get_alloc_count();
    softmax_cpu(&x, &mut out);
    assert_eq!(
        get_alloc_count() - start_softmax,
        0,
        "softmax_cpu allocated memory!"
    );

    let start_argmax = get_alloc_count();
    let _best = argmax_cpu(&x).unwrap();
    assert_eq!(
        get_alloc_count() - start_argmax,
        0,
        "argmax_cpu allocated memory!"
    );

    let w_q = vec![0x1111_1111; 64];
    let scales = vec![1.0f32; 8];
    let biases = vec![0.0f32; 8];
    let mut out_qmv = vec![0.0f32; 8];

    let start_qmv = get_alloc_count();
    flm_ops::kernels::qgemm::qmv_cpu(&x[0..64], &w_q, &scales, &biases, 8, 64, &mut out_qmv)
        .unwrap();
    assert_eq!(
        get_alloc_count() - start_qmv,
        0,
        "qmv_cpu allocated memory!"
    );
}

#[test]
fn test_vectorized_correctness() {
    let x = (0..128_u16)
        .map(|i| f32::from(i) / 128.0)
        .collect::<Vec<_>>();
    let weight = (0..128_u16)
        .map(|i| 1.0 - f32::from(i) / 128.0)
        .collect::<Vec<_>>();
    let eps = 1e-5;

    let mut out_opt = vec![0.0f32; 128];
    let mut out_ref = vec![0.0f32; 128];

    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / 128.0;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    for (i, &v) in x.iter().enumerate() {
        out_ref[i] = v * inv_rms * weight[i];
    }

    rmsnorm_cpu(&x, &weight, eps, &mut out_opt);

    for i in 0..128 {
        assert!(
            (out_opt[i] - out_ref[i]).abs() < 1e-5,
            "Mismatch in rmsnorm"
        );
    }

    let w_q = vec![0x1234_5678, 0x9ABC_DEF0];
    let scales = vec![0.5f32];
    let biases = vec![0.1f32];
    let x_test = vec![1.0; 16];
    let sx = vec![16.0];

    let w = QuantizedMatrix::from_dims(&w_q, &scales, &biases, 1, 16, 32);
    let val_opt = w.rows().next().unwrap().dot_x(&x_test, w.shape, &sx);

    let n1 = flm_quant::unpack_u32_nibbles(0x1234_5678);
    let n2 = flm_quant::unpack_u32_nibbles(0x9ABC_DEF0);
    let mut dot_ref = 0.0;
    for &n in &n1 {
        dot_ref += 1.0 * f32::from(n);
    }
    for &n in &n2 {
        dot_ref += 1.0 * f32::from(n);
    }
    let val_ref = 0.5 * dot_ref + 0.1 * 16.0;

    assert!(
        (val_opt - val_ref).abs() < 1e-5,
        "Mismatch in dot_x: {val_opt} vs {val_ref}"
    );
}
