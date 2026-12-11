//! Criterion microbenchmarks for quantized operations: `dequant_row` and `qmv`.

use std::hint::black_box;

use criterion::{BatchSize, Criterion};
use flm_quant::{
    dequant::dequant_affine_row,
    matmul::{
        QuantizedMatrix, QuantizedShape, compute_full_group_dot, dot_product_nibbles_chunk, qmv,
    },
};

fn bench_dequant_affine(c: &mut Criterion) {
    let mut group = c.benchmark_group("dequant_affine");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_millis(50));
    group.measurement_time(std::time::Duration::from_millis(150));

    let in_features = 512usize;
    let group_size = 64usize;
    let num_groups = in_features.div_euclid(group_size);
    let words_per_row = in_features.div_euclid(8);

    let w_q_row = vec![0x1234_5678u32; words_per_row];
    let scales = vec![0.05f32; num_groups];
    let biases = vec![-0.1f32; num_groups];

    group.bench_function("dequant_affine_row_512", |b| {
        let mut out = vec![0.0f32; in_features];
        b.iter_batched(
            || (),
            |()| {
                dequant_affine_row(
                    black_box(&w_q_row),
                    black_box(&scales),
                    black_box(&biases),
                    black_box(in_features),
                    black_box(group_size),
                    black_box(&mut out),
                );
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn bench_qmv_dot(c: &mut Criterion) {
    let mut group = c.benchmark_group("qmv_dot");
    group.sample_size(10);
    group.warm_up_time(std::time::Duration::from_millis(50));
    group.measurement_time(std::time::Duration::from_millis(150));

    let x_chunk = [1.0f32, -0.5, 0.25, -0.125, 2.0, -1.5, 0.75, -0.375];
    let word = 0x9876_5432u32;

    group.bench_function("dot_product_nibbles_chunk_8", |b| {
        b.iter(|| dot_product_nibbles_chunk(black_box(&x_chunk), black_box(word)));
    });

    let group_size = 64usize;
    let x_group = vec![0.5f32; group_size];
    let w_group = vec![0xABCD_EF01u32; group_size.div_euclid(8)];

    group.bench_function("compute_full_group_dot_64", |b| {
        b.iter(|| compute_full_group_dot(black_box(&x_group), black_box(&w_group)));
    });

    let in_features = 512usize;
    let out_features = 64usize;
    let shape = QuantizedShape::new(out_features, in_features, group_size);
    let words_total = out_features * in_features.div_euclid(8);
    let groups_total = out_features * in_features.div_euclid(group_size);
    let w_q = vec![0x3456_789Au32; words_total];
    let scales = vec![0.02f32; groups_total];
    let biases = vec![-0.01f32; groups_total];
    let matrix = QuantizedMatrix::new(&w_q, &scales, &biases, shape);
    let x = vec![0.1f32; in_features];
    let mut y = vec![0.0f32; out_features];

    group.bench_function("qmv_matrix_vec_64x512", |b| {
        b.iter_batched(
            || (),
            |()| {
                assert!(qmv(black_box(&x), black_box(&matrix), black_box(&mut y)).is_ok());
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn main() {
    let mut c = Criterion::default().configure_from_args();
    bench_dequant_affine(&mut c);
    bench_qmv_dot(&mut c);
    c.final_summary();
}
