//! MLA (Multi-Head Latent Attention) prefill and decode parity tests.

use flm_common::{MlaForm, Shape};
use flm_ops::{
    kernels::mla::{
        MLA_HEAD_PROJ_STRIDE, MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS,
        MLA_QK_HEAD_DIM, MLA_V_HEAD_DIM, mla_decode_cpu, mla_decode_gpu, mla_decode_standard_cpu,
        mla_decode_with_form_cpu, mla_prefill_cpu, mla_prefill_gpu,
    },
    tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, TOL_MLA_FORM_EQUIVALENCE, rel_l2};

use super::{FastRng, setup_env, shape1};

#[test]
fn test_mla_decode_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let seq_len = 16;
    let q_elems = MLA_NUM_HEADS * MLA_QK_HEAD_DIM;
    let cache_elems = seq_len * MLA_LATENT_CACHE_DIM;
    let proj_elems = 4096 * 512;
    let out_elems = MLA_NUM_HEADS * MLA_V_HEAD_DIM;

    let mut rng = FastRng::new(271_828);
    let mut q = Vec::with_capacity(q_elems);
    for _ in 0..q_elems {
        q.push(rng.next_f32_range(-1.0, 1.0));
    }

    let mut kv_cache = Vec::with_capacity(cache_elems);
    for _ in 0..cache_elems {
        kv_cache.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut kv_b_proj = Vec::with_capacity(proj_elems);
    for _ in 0..proj_elems {
        kv_b_proj.push(rng.next_f32_range(-0.1, 0.1));
    }

    let mut cpu_out = vec![0.0f32; out_elems];
    mla_decode_cpu(&q, &kv_cache, &kv_b_proj, seq_len, &mut cpu_out);

    let q_gpu = GpuTensor::from_f32(ctx.clone(), shape1(q_elems), &q).unwrap();
    let cache_gpu = GpuTensor::from_f32(ctx.clone(), shape1(cache_elems), &kv_cache).unwrap();
    let proj_gpu = GpuTensor::from_f32(ctx.clone(), shape1(proj_elems), &kv_b_proj).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(out_elems)).unwrap();

    mla_decode_gpu(
        &reg.mla_decode,
        &q_gpu,
        &cache_gpu,
        &proj_gpu,
        &out_gpu,
        seq_len,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "MLA decode rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_mla_form_equivalence() {
    let q_elems = MLA_NUM_HEADS * MLA_QK_HEAD_DIM;
    let proj_elems = 4096 * MLA_KV_LORA_RANK;
    let out_elems = MLA_NUM_HEADS * MLA_V_HEAD_DIM;
    let test_seq_lens = [1usize, 4, 16, 32, 64];

    let mut rng = FastRng::new(582_194);
    let mut q = Vec::with_capacity(q_elems);
    for _ in 0..q_elems {
        q.push(rng.next_f32_range(-1.0, 1.0));
    }

    let mut kv_b_proj = Vec::with_capacity(proj_elems);
    for _ in 0..proj_elems {
        kv_b_proj.push(rng.next_f32_range(-0.1, 0.1));
    }

    for &seq_len in &test_seq_lens {
        let cache_elems = seq_len * MLA_LATENT_CACHE_DIM;
        let mut kv_cache = Vec::with_capacity(cache_elems);
        for _ in 0..cache_elems {
            kv_cache.push(rng.next_f32_range(-0.5, 0.5));
        }

        let mut out_absorbed = vec![0.0f32; out_elems];
        let mut out_standard = vec![0.0f32; out_elems];
        let mut out_absorbed_dispatch = vec![0.0f32; out_elems];
        let mut out_standard_dispatch = vec![0.0f32; out_elems];

        mla_decode_cpu(&q, &kv_cache, &kv_b_proj, seq_len, &mut out_absorbed);
        mla_decode_standard_cpu(&q, &kv_cache, &kv_b_proj, seq_len, &mut out_standard);

        mla_decode_with_form_cpu(
            &q,
            &kv_cache,
            &kv_b_proj,
            seq_len,
            &mut out_absorbed_dispatch,
            MlaForm::Absorbed,
        );
        mla_decode_with_form_cpu(
            &q,
            &kv_cache,
            &kv_b_proj,
            seq_len,
            &mut out_standard_dispatch,
            MlaForm::Standard,
        );

        let diff_direct = rel_l2(&out_absorbed, &out_standard);
        assert!(
            diff_direct < TOL_MLA_FORM_EQUIVALENCE,
            "MLA Absorbed vs Standard rel_l2 {diff_direct} >= {TOL_MLA_FORM_EQUIVALENCE} for seq_len {seq_len}"
        );

        let diff_dispatch = rel_l2(&out_absorbed_dispatch, &out_standard_dispatch);
        assert!(
            diff_dispatch < TOL_MLA_FORM_EQUIVALENCE,
            "MLA dispatch Absorbed vs Standard rel_l2 {diff_dispatch} >= {TOL_MLA_FORM_EQUIVALENCE} for seq_len {seq_len}"
        );

        assert_eq!(out_absorbed, out_absorbed_dispatch);
        assert_eq!(out_standard, out_standard_dispatch);
    }
}

#[test]
fn test_mla_prefill_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let seq_len = 8;
    let q_tok_stride = MLA_NUM_HEADS * MLA_QK_HEAD_DIM;
    let out_tok_stride = MLA_NUM_HEADS * MLA_V_HEAD_DIM;
    let q_elems = seq_len * q_tok_stride;
    let cache_elems = seq_len * MLA_LATENT_CACHE_DIM;
    let proj_rows = MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE;
    let proj_elems = proj_rows * MLA_KV_LORA_RANK;
    let out_elems = seq_len * out_tok_stride;

    let mut rng = FastRng::new(141_421);
    let mut q = Vec::with_capacity(q_elems);
    for _ in 0..q_elems {
        q.push(rng.next_f32_range(-1.0, 1.0));
    }

    let mut kv_cache = Vec::with_capacity(cache_elems);
    for _ in 0..cache_elems {
        kv_cache.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut kv_b_proj = Vec::with_capacity(proj_elems);
    for _ in 0..proj_elems {
        kv_b_proj.push(rng.next_f32_range(-0.1, 0.1));
    }

    let mut cpu_out = vec![0.0f32; out_elems];
    mla_prefill_cpu(&q, &kv_cache, &kv_b_proj, seq_len, &mut cpu_out);

    let q_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, MLA_NUM_HEADS, MLA_QK_HEAD_DIM]).unwrap(),
        &q,
    )
    .unwrap();
    let cache_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, MLA_LATENT_CACHE_DIM]).unwrap(),
        &kv_cache,
    )
    .unwrap();
    let proj_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[proj_rows, MLA_KV_LORA_RANK]).unwrap(),
        &kv_b_proj,
    )
    .unwrap();
    let out_gpu = GpuTensor::alloc_f32(
        ctx,
        Shape::new(&[seq_len, MLA_NUM_HEADS, MLA_V_HEAD_DIM]).unwrap(),
    )
    .unwrap();

    mla_prefill_gpu(
        &reg.mla_prefill,
        &q_gpu,
        &cache_gpu,
        &proj_gpu,
        &out_gpu,
        seq_len,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "MLA prefill rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_mla_prefill_single_token_edge_case() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let q_tok_stride = MLA_NUM_HEADS * MLA_QK_HEAD_DIM;
    let out_tok_stride = MLA_NUM_HEADS * MLA_V_HEAD_DIM;
    let proj_rows = MLA_NUM_HEADS * MLA_HEAD_PROJ_STRIDE;
    let proj_elems = proj_rows * MLA_KV_LORA_RANK;

    let mut rng = FastRng::new(141_421);
    let mut q = Vec::with_capacity(q_tok_stride);
    for _ in 0..q_tok_stride {
        q.push(rng.next_f32_range(-1.0, 1.0));
    }

    let mut kv_cache = Vec::with_capacity(MLA_LATENT_CACHE_DIM);
    for _ in 0..MLA_LATENT_CACHE_DIM {
        kv_cache.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut kv_b_proj = Vec::with_capacity(proj_elems);
    for _ in 0..proj_elems {
        kv_b_proj.push(rng.next_f32_range(-0.1, 0.1));
    }

    // Test edge case seq_len = 1 (single token prefill must match single token decode)
    let single_seq_len = 1;
    let mut single_cpu_out = vec![0.0f32; out_tok_stride];
    mla_prefill_cpu(
        &q,
        &kv_cache,
        &kv_b_proj,
        single_seq_len,
        &mut single_cpu_out,
    );

    let proj_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[proj_rows, MLA_KV_LORA_RANK]).unwrap(),
        &kv_b_proj,
    )
    .unwrap();
    let single_q_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[single_seq_len, MLA_NUM_HEADS, MLA_QK_HEAD_DIM]).unwrap(),
        &q,
    )
    .unwrap();
    let single_cache_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[single_seq_len, MLA_LATENT_CACHE_DIM]).unwrap(),
        &kv_cache,
    )
    .unwrap();
    let single_out_gpu = GpuTensor::alloc_f32(
        ctx,
        Shape::new(&[single_seq_len, MLA_NUM_HEADS, MLA_V_HEAD_DIM]).unwrap(),
    )
    .unwrap();

    mla_prefill_gpu(
        &reg.mla_prefill,
        &single_q_gpu,
        &single_cache_gpu,
        &proj_gpu,
        &single_out_gpu,
        single_seq_len,
    )
    .unwrap();

    let single_gpu_res = single_out_gpu.read_f32().unwrap();
    let single_diff = rel_l2(&single_gpu_res, &single_cpu_out);
    assert!(
        single_diff < TOL_CPU_GPU_F32,
        "Single-token MLA prefill rel_l2 {single_diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_gqa_decode_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let configs = [
        (8, 8, 32, 16),
        (8, 2, 64, 24),
        (8, 1, 64, 32),
        (8, 2, 256, 16),
    ];
    let mut rng = FastRng::new(314_159);

    for (num_heads, num_kv_heads, head_dim, seq_len) in configs {
        let q_elems = num_heads * head_dim;
        let kv_elems = seq_len * num_kv_heads * head_dim;
        let out_elems = num_heads * head_dim;
        let scale = 1.0 / f32::from(u16::try_from(head_dim).unwrap()).sqrt();

        let mut q = Vec::with_capacity(q_elems);
        for _ in 0..q_elems {
            q.push(rng.next_f32_range(-1.0, 1.0));
        }

        let mut k = Vec::with_capacity(kv_elems);
        let mut v = Vec::with_capacity(kv_elems);
        for _ in 0..kv_elems {
            k.push(rng.next_f32_range(-0.5, 0.5));
            v.push(rng.next_f32_range(-0.5, 0.5));
        }

        let params = flm_ops::kernels::attention_gqa::GqaParams {
            seq_len: u32::try_from(seq_len).unwrap(),
            num_heads: u32::try_from(num_heads).unwrap(),
            num_kv_heads: u32::try_from(num_kv_heads).unwrap(),
            head_dim: u32::try_from(head_dim).unwrap(),
            scale,
            softcap: 0.0,
            sliding_window: 0,
        };

        let mut cpu_out = vec![0.0f32; out_elems];
        flm_ops::kernels::attention_gqa::gqa_decode_cpu(&q, &k, &v, &params, &mut cpu_out)
            .expect("cpu gqa decode");

        let q_gpu = GpuTensor::from_f32(ctx.clone(), shape1(q_elems), &q).unwrap();
        let k_gpu = GpuTensor::from_f32(ctx.clone(), shape1(kv_elems), &k).unwrap();
        let v_gpu = GpuTensor::from_f32(ctx.clone(), shape1(kv_elems), &v).unwrap();
        let out_gpu = GpuTensor::alloc_f32(ctx.clone(), shape1(out_elems)).unwrap();

        flm_ops::kernels::attention_gqa::gqa_decode_gpu(
            &reg.gqa_decode,
            &q_gpu,
            &k_gpu,
            &v_gpu,
            &out_gpu,
            params,
        )
        .unwrap();

        let gpu_res = out_gpu.read_f32().unwrap();
        let diff = rel_l2(&gpu_res, &cpu_out);
        assert!(
            diff < TOL_CPU_GPU_F32,
            "GQA decode ({num_heads}:{num_kv_heads}, d={head_dim}, s={seq_len}) rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
        );
    }
}

#[test]
fn test_gqa_decode_softcap_and_sliding_window_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let (num_heads, num_kv_heads, head_dim, seq_len) = (8, 2, 64, 32);
    let scale = 1.0 / f32::from(u16::try_from(head_dim).unwrap()).sqrt();
    let softcap = 50.0f32;
    let sliding_window = 12usize;

    let q_elems = num_heads * head_dim;
    let kv_elems = seq_len * num_kv_heads * head_dim;
    let out_elems = num_heads * head_dim;

    let mut rng = FastRng::new(535_897);
    let mut q = Vec::with_capacity(q_elems);
    for _ in 0..q_elems {
        q.push(rng.next_f32_range(-1.2, 1.2));
    }
    let mut k = Vec::with_capacity(kv_elems);
    let mut v = Vec::with_capacity(kv_elems);
    for _ in 0..kv_elems {
        k.push(rng.next_f32_range(-0.8, 0.8));
        v.push(rng.next_f32_range(-0.8, 0.8));
    }

    let params = flm_ops::kernels::attention_gqa::GqaParams {
        seq_len: u32::try_from(seq_len).unwrap(),
        num_heads: u32::try_from(num_heads).unwrap(),
        num_kv_heads: u32::try_from(num_kv_heads).unwrap(),
        head_dim: u32::try_from(head_dim).unwrap(),
        scale,
        softcap,
        sliding_window: u32::try_from(sliding_window).unwrap(),
    };

    let mut cpu_out = vec![0.0f32; out_elems];
    flm_ops::kernels::attention_gqa::gqa_decode_cpu(&q, &k, &v, &params, &mut cpu_out)
        .expect("cpu gqa decode");

    let q_gpu = GpuTensor::from_f32(ctx.clone(), shape1(q_elems), &q).unwrap();
    let k_gpu = GpuTensor::from_f32(ctx.clone(), shape1(kv_elems), &k).unwrap();
    let v_gpu = GpuTensor::from_f32(ctx.clone(), shape1(kv_elems), &v).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(out_elems)).unwrap();

    flm_ops::kernels::attention_gqa::gqa_decode_gpu(
        &reg.gqa_decode,
        &q_gpu,
        &k_gpu,
        &v_gpu,
        &out_gpu,
        params,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "GQA decode with softcap+sliding_window rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_gqa_prefill_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let (num_heads, num_kv_heads, head_dim, seq_len) = (4, 2, 32, 6);
    let scale = 1.0 / f32::from(u16::try_from(head_dim).unwrap()).sqrt();
    let softcap = 30.0f32;
    let sliding_window = 4usize;

    let q_elems = seq_len * num_heads * head_dim;
    let kv_elems = seq_len * num_kv_heads * head_dim;
    let out_elems = seq_len * num_heads * head_dim;

    let mut rng = FastRng::new(932_384);
    let mut q = Vec::with_capacity(q_elems);
    for _ in 0..q_elems {
        q.push(rng.next_f32_range(-1.0, 1.0));
    }
    let mut k = Vec::with_capacity(kv_elems);
    let mut v = Vec::with_capacity(kv_elems);
    for _ in 0..kv_elems {
        k.push(rng.next_f32_range(-0.5, 0.5));
        v.push(rng.next_f32_range(-0.5, 0.5));
    }

    let params = flm_ops::kernels::attention_gqa::GqaParams {
        seq_len: u32::try_from(seq_len).unwrap(),
        num_heads: u32::try_from(num_heads).unwrap(),
        num_kv_heads: u32::try_from(num_kv_heads).unwrap(),
        head_dim: u32::try_from(head_dim).unwrap(),
        scale,
        softcap,
        sliding_window: u32::try_from(sliding_window).unwrap(),
    };

    let mut cpu_out = vec![0.0f32; out_elems];
    flm_ops::kernels::attention_gqa::gqa_prefill_cpu(&q, &k, &v, &params, &mut cpu_out)
        .expect("cpu gqa prefill");

    let q_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, num_heads, head_dim]).unwrap(),
        &q,
    )
    .unwrap();
    let k_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, num_kv_heads, head_dim]).unwrap(),
        &k,
    )
    .unwrap();
    let v_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, num_kv_heads, head_dim]).unwrap(),
        &v,
    )
    .unwrap();
    let out_gpu =
        GpuTensor::alloc_f32(ctx, Shape::new(&[seq_len, num_heads, head_dim]).unwrap()).unwrap();

    flm_ops::kernels::attention_gqa::gqa_prefill_gpu(
        &reg.gqa_prefill,
        &q_gpu,
        &k_gpu,
        &v_gpu,
        &out_gpu,
        params,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "GQA prefill rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_gqa_prefill_large_head_dim_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };

    let (num_heads, num_kv_heads, head_dim, seq_len) = (4, 2, 256, 4);
    let scale = 1.0 / f32::from(u16::try_from(head_dim).unwrap()).sqrt();
    let softcap = 0.0f32;
    let sliding_window = 0usize;

    let q_elems = seq_len * num_heads * head_dim;
    let kv_elems = seq_len * num_kv_heads * head_dim;
    let out_elems = seq_len * num_heads * head_dim;

    let mut rng = FastRng::new(543_210);
    let mut q = Vec::with_capacity(q_elems);
    for _ in 0..q_elems {
        q.push(rng.next_f32_range(-1.0, 1.0));
    }
    let mut k = Vec::with_capacity(kv_elems);
    let mut v = Vec::with_capacity(kv_elems);
    for _ in 0..kv_elems {
        k.push(rng.next_f32_range(-0.5, 0.5));
        v.push(rng.next_f32_range(-0.5, 0.5));
    }

    let params = flm_ops::kernels::attention_gqa::GqaParams {
        seq_len: u32::try_from(seq_len).unwrap(),
        num_heads: u32::try_from(num_heads).unwrap(),
        num_kv_heads: u32::try_from(num_kv_heads).unwrap(),
        head_dim: u32::try_from(head_dim).unwrap(),
        scale,
        softcap,
        sliding_window: u32::try_from(sliding_window).unwrap(),
    };

    let mut cpu_out = vec![0.0f32; out_elems];
    flm_ops::kernels::attention_gqa::gqa_prefill_cpu(&q, &k, &v, &params, &mut cpu_out)
        .expect("cpu gqa prefill");

    let q_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, num_heads, head_dim]).unwrap(),
        &q,
    )
    .unwrap();
    let k_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, num_kv_heads, head_dim]).unwrap(),
        &k,
    )
    .unwrap();
    let v_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, num_kv_heads, head_dim]).unwrap(),
        &v,
    )
    .unwrap();
    let out_gpu =
        GpuTensor::alloc_f32(ctx, Shape::new(&[seq_len, num_heads, head_dim]).unwrap()).unwrap();

    flm_ops::kernels::attention_gqa::gqa_prefill_gpu(
        &reg.gqa_prefill,
        &q_gpu,
        &k_gpu,
        &v_gpu,
        &out_gpu,
        params,
    )
    .unwrap();

    let gpu_res = out_gpu.read_f32().unwrap();
    let diff = rel_l2(&gpu_res, &cpu_out);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "GQA prefill large head_dim rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}
