//! Benchmark for Head-Cooperative Split-K Absorbed MLA Decode at `L = 4096` (`L75.H.4`).

use std::time::Instant;

use flm_ops::kernels::mla::{
    MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM, MLA_V_HEAD_DIM,
    mla_decode_cpu, mla_decode_splitk_preprojected_cpu, preproject_mla_q_absorbed_cpu,
};

const BENCH_SEQ_LEN: usize = 4096;

fn idx_to_f32(idx: usize) -> f32 {
    let hi = match u16::try_from(idx.div_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    let lo = match u16::try_from(idx.rem_euclid(1024)).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 0,
    };
    f32::from(hi) * 1024.0 + f32::from(lo)
}

fn main() {
    use std::io::Write;

    let q: Vec<f32> = (0..MLA_NUM_HEADS * MLA_QK_HEAD_DIM)
        .map(|i| (idx_to_f32(i) * 0.011).sin())
        .collect();
    let kv_b_proj: Vec<f32> = (0..4096 * MLA_KV_LORA_RANK)
        .map(|i| (idx_to_f32(i) * 0.002).cos() * 0.04)
        .collect();
    let kv_cache: Vec<f32> = (0..BENCH_SEQ_LEN * MLA_LATENT_CACHE_DIM)
        .map(|i| (idx_to_f32(i) * 0.005).sin() * 0.15)
        .collect();

    let mut q_absorbed = vec![0.0f32; MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM];
    preproject_mla_q_absorbed_cpu(&q, &kv_b_proj, &mut q_absorbed);

    let mut out = vec![0.0f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    let t0 = Instant::now();
    for _ in 0..4 {
        mla_decode_cpu(&q, &kv_cache, &kv_b_proj, BENCH_SEQ_LEN, &mut out);
    }
    let naive_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    for _ in 0..4 {
        mla_decode_splitk_preprojected_cpu(
            &q_absorbed,
            &kv_cache,
            &kv_b_proj,
            BENCH_SEQ_LEN,
            &mut out,
        );
    }
    let splitk_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let speedup = naive_ms / splitk_ms.max(1e-6);
    if let Err(err) = writeln!(
        std::io::stdout(),
        "mla_decode L={BENCH_SEQ_LEN}: naive_ms={naive_ms:.2}, splitk_ms={splitk_ms:.2}, speedup={speedup:.2}x",
    ) {
        std::hint::black_box(err);
    }
}
