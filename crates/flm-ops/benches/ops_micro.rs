//! Criterion microbenchmarks for core compute operations: `rmsnorm`, `gather_qmv`, and `gqa_decode`.

use std::hint::black_box;

use criterion::{BatchSize, Criterion};
use flm_ops::kernels::{
    attention_gqa::{GqaParams, gqa_decode_cpu},
    embed_gather::{EmbedGatherCpuInputs, embed_gather_4bit_cpu},
    norm::rmsnorm_cpu,
    qgemm::{GatherQmvCpuInputs, QUANT_GROUP_SIZE, embed_lookup_4bit_cpu, gather_qmv_cpu},
};

fn bench_rmsnorm(c: &mut Criterion) {
    let mut group = c.benchmark_group("norm_micro");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_millis(50));
    group.measurement_time(std::time::Duration::from_millis(150));

    let hidden_dim = 512usize;
    let x = vec![0.42f32; hidden_dim];
    let weight = vec![1.0f32; hidden_dim];
    let eps = 1e-6f32;

    group.bench_function("rmsnorm_cpu_512", |b| {
        let mut out = vec![0.0f32; hidden_dim];
        b.iter_batched(
            || (),
            |()| {
                rmsnorm_cpu(
                    black_box(&x),
                    black_box(&weight),
                    black_box(eps),
                    black_box(&mut out),
                );
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn bench_gather_qmv(c: &mut Criterion) {
    let mut group = c.benchmark_group("gather_qmv_micro");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_millis(50));
    group.measurement_time(std::time::Duration::from_millis(150));

    let out_features = 64usize;
    let in_features = 256usize;
    let num_experts = 4usize;
    let words_per_expert = out_features * in_features.div_euclid(8);
    let groups_per_expert = out_features * in_features.div_euclid(QUANT_GROUP_SIZE);

    let w_q = vec![0x1234_5678u32; num_experts * words_per_expert];
    let scales = vec![0.05f32; num_experts * groups_per_expert];
    let biases = vec![-0.02f32; num_experts * groups_per_expert];
    let x = vec![0.1f32; in_features];
    let expert_indices = [0u32, 2u32];
    let total_tokens = expert_indices.len();

    group.bench_function("gather_qmv_cpu_2x64x256", |b| {
        let mut out = vec![0.0f32; total_tokens * out_features];
        b.iter_batched(
            || (),
            |()| {
                let mut inputs = GatherQmvCpuInputs {
                    x: &x,
                    w_q: &w_q,
                    scales: &scales,
                    biases: &biases,
                    expert_indices: &expert_indices,
                    out_features,
                    in_features,
                    out: &mut out,
                };
                let res = gather_qmv_cpu(black_box(&mut inputs));
                assert!(black_box(res).is_ok());
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn bench_gqa_decode(c: &mut Criterion) {
    let mut group = c.benchmark_group("gqa_micro");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_millis(50));
    group.measurement_time(std::time::Duration::from_millis(150));

    let num_heads = 8u32;
    let num_kv_heads = 2u32;
    let head_dim = 64u32;
    let seq_len = 32u32;

    let head_dim_u16 = u16::try_from(head_dim).unwrap_or(64u16);
    let params = GqaParams {
        seq_len,
        num_heads,
        num_kv_heads,
        head_dim,
        scale: 1.0 / f32::from(head_dim_u16).sqrt(),
        softcap: 0.0,
        sliding_window: 0,
    };

    let q_len = usize::try_from(num_heads.saturating_mul(head_dim)).unwrap_or(512);
    let kv_len = usize::try_from(
        seq_len
            .saturating_mul(num_kv_heads)
            .saturating_mul(head_dim),
    )
    .unwrap_or(4096);

    let q = vec![0.1f32; q_len];
    let k = vec![0.05f32; kv_len];
    let v = vec![0.05f32; kv_len];

    group.bench_function("gqa_decode_cpu_8h_2kv_64d_32s", |b| {
        let mut out = vec![0.0f32; q_len];
        b.iter_batched(
            || (),
            |()| {
                let res = gqa_decode_cpu(
                    black_box(&q),
                    black_box(&k),
                    black_box(&v),
                    black_box(&params),
                    black_box(&mut out),
                );
                assert!(black_box(res).is_ok());
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn bench_embed_gather(c: &mut Criterion) {
    let mut group = c.benchmark_group("embed_gather_micro");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_millis(50));
    group.measurement_time(std::time::Duration::from_millis(150));

    let vocab_size = 256usize;
    let hidden_dim = 512usize;
    let num_tokens = 32usize;
    let words_per_row = hidden_dim.div_ceil(8);
    let groups_per_row = hidden_dim.div_ceil(QUANT_GROUP_SIZE);

    let w_q = vec![0x1234_5678u32; vocab_size * words_per_row];
    let scales = vec![0.05f32; vocab_size * groups_per_row];
    let biases = vec![-0.02f32; vocab_size * groups_per_row];
    let tokens: Vec<u32> = (0..u32::try_from(num_tokens).unwrap_or(32))
        .map(|t| t % u32::try_from(vocab_size).unwrap_or(256))
        .collect();

    group.bench_function("embed_gather_4bit_cpu_32x512", |b| {
        let mut out = vec![0.0f32; num_tokens * hidden_dim];
        b.iter_batched(
            || (),
            |()| {
                let mut inputs = EmbedGatherCpuInputs {
                    tokens: &tokens,
                    positions: None,
                    w_q: &w_q,
                    scales: &scales,
                    biases: &biases,
                    hidden_dim,
                    vocab_size,
                    out: &mut out,
                };
                let res = embed_gather_4bit_cpu(black_box(&mut inputs));
                assert!(black_box(res).is_ok());
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("embed_lookup_per_row_cpu_32x512", |b| {
        let mut out = vec![0.0f32; num_tokens * hidden_dim];
        b.iter_batched(
            || (),
            |()| {
                for (idx, &token) in tokens.iter().enumerate() {
                    let start = idx * hidden_dim;
                    let end = start + hidden_dim;
                    let out_slice = out.get_mut(start..end).unwrap_or(&mut []);
                    let token_idx = match usize::try_from(token).as_ref() {
                        Ok(&val) => val,
                        Err(_overflow) => 0,
                    };
                    let res = embed_lookup_4bit_cpu(
                        &w_q, &scales, &biases, token_idx, hidden_dim, out_slice,
                    );
                    assert!(black_box(res).is_ok());
                }
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn main() {
    let mut c = Criterion::default().configure_from_args();
    bench_rmsnorm(&mut c);
    bench_gather_qmv(&mut c);
    bench_gqa_decode(&mut c);
    bench_embed_gather(&mut c);
    c.final_summary();
}
