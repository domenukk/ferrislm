//! KDA (Kernel-based Dynamic Attention) recurrent and chunked parity tests.

use flm_common::Shape;
use flm_ops::{
    kernels::kda::{
        KDA_HEAD_DIM, KDA_NUM_HEADS, KdaChunkInputs, KdaTensors, kda_chunk_cpu, kda_chunk_gpu,
        kda_recurrent_cpu, kda_recurrent_gpu,
    },
    tensor::GpuTensor,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, rel_l2};

use super::{FastRng, setup_env, shape1};

#[test]
fn test_kda_recurrent_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let num_heads = KDA_NUM_HEADS;
    let head_dim = KDA_HEAD_DIM;
    let total_elems = num_heads * head_dim;
    let state_elems = num_heads * head_dim * head_dim;

    let mut rng = FastRng::new(31415);
    let mut q = Vec::with_capacity(total_elems);
    let mut k = Vec::with_capacity(total_elems);
    let mut v = Vec::with_capacity(total_elems);
    let mut decay = Vec::with_capacity(total_elems);
    let mut beta = Vec::with_capacity(num_heads);
    let mut state = Vec::with_capacity(state_elems);

    for _ in 0..total_elems {
        q.push(rng.next_f32_range(-1.0, 1.0));
        k.push(rng.next_f32_range(-1.0, 1.0));
        v.push(rng.next_f32_range(-1.0, 1.0));
        decay.push(rng.next_f32_range(0.7, 0.99));
    }
    for _ in 0..num_heads {
        beta.push(rng.next_f32_range(0.1, 0.9));
    }
    for _ in 0..state_elems {
        state.push(rng.next_f32_range(-0.5, 0.5));
    }

    let mut cpu_state = state.clone();
    let mut cpu_out = vec![0.0f32; total_elems];
    kda_recurrent_cpu(&q, &k, &v, &decay, &beta, &mut cpu_state, &mut cpu_out);

    let q_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_elems), &q).unwrap();
    let k_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_elems), &k).unwrap();
    let v_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_elems), &v).unwrap();
    let d_gpu = GpuTensor::from_f32(ctx.clone(), shape1(total_elems), &decay).unwrap();
    let b_gpu = GpuTensor::from_f32(ctx.clone(), shape1(num_heads), &beta).unwrap();
    let s_gpu = GpuTensor::from_f32(ctx.clone(), shape1(state_elems), &state).unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape1(total_elems)).unwrap();

    let tensors = KdaTensors {
        q: &q_gpu,
        k: &k_gpu,
        v: &v_gpu,
        decay: &d_gpu,
        beta: &b_gpu,
        state: &s_gpu,
        out: &out_gpu,
    };
    kda_recurrent_gpu(&reg.kda_recurrent, &tensors).unwrap();

    let gpu_out_res = out_gpu.read_f32().unwrap();
    let gpu_state_res = s_gpu.read_f32().unwrap();

    let diff_out = rel_l2(&gpu_out_res, &cpu_out);
    assert!(
        diff_out < TOL_CPU_GPU_F32,
        "KDA out rel_l2 {diff_out} >= {TOL_CPU_GPU_F32}"
    );

    let diff_state = rel_l2(&gpu_state_res, &cpu_state);
    assert!(
        diff_state < TOL_CPU_GPU_F32,
        "KDA state rel_l2 {diff_state} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_kda_chunk_cpu_recurrent_consistency_l3_34() {
    let seq_len = 6;
    let head_stride = KDA_NUM_HEADS * KDA_HEAD_DIM; // 16 * 128 = 2048
    let state_size = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM; // 16 * 128 * 128 = 262144

    let mut rng = FastRng::new(50505);
    let mut q = Vec::with_capacity(seq_len * head_stride);
    let mut k = Vec::with_capacity(seq_len * head_stride);
    let mut v = Vec::with_capacity(seq_len * head_stride);
    let mut decay = Vec::with_capacity(seq_len * head_stride);
    for _ in 0..(seq_len * head_stride) {
        q.push(rng.next_f32_range(-1.0, 1.0));
        k.push(rng.next_f32_range(-1.0, 1.0));
        v.push(rng.next_f32_range(-2.0, 2.0));
        decay.push(rng.next_f32_range(0.8, 0.99));
    }

    let mut beta = Vec::with_capacity(seq_len * KDA_NUM_HEADS);
    for _ in 0..(seq_len * KDA_NUM_HEADS) {
        beta.push(rng.next_f32_range(0.1, 0.9));
    }

    let mut init_state = vec![0.0f32; state_size];
    for val in &mut init_state {
        *val = rng.next_f32_range(-0.1, 0.1);
    }

    // 1. CPU sequential recurrent steps
    let mut seq_recurrent_state = init_state.clone();
    let mut seq_recurrent_out = vec![0.0f32; seq_len * head_stride];
    for t in 0..seq_len {
        let t_tok = t * head_stride;
        let t_beta = t * KDA_NUM_HEADS;
        kda_recurrent_cpu(
            &q[t_tok..t_tok + head_stride],
            &k[t_tok..t_tok + head_stride],
            &v[t_tok..t_tok + head_stride],
            &decay[t_tok..t_tok + head_stride],
            &beta[t_beta..t_beta + KDA_NUM_HEADS],
            &mut seq_recurrent_state,
            &mut seq_recurrent_out[t_tok..t_tok + head_stride],
        );
    }

    // 2. CPU kda_chunk
    let mut chunk_cpu_state = init_state;
    let mut chunk_cpu_out = vec![0.0f32; seq_len * head_stride];
    let mut chunk_inputs = KdaChunkInputs {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        beta: &beta,
        state: &mut chunk_cpu_state,
        seq_len,
        out: &mut chunk_cpu_out,
    };
    kda_chunk_cpu(&mut chunk_inputs);

    // L3.34: Verify T tokens through kda_chunk produce identical outputs & final state as T
    // sequential steps
    assert_eq!(chunk_cpu_out, seq_recurrent_out);
    assert_eq!(chunk_cpu_state, seq_recurrent_state);
}

struct KdaInputData {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    decay: Vec<f32>,
    beta: Vec<f32>,
    init_state: Vec<f32>,
}

fn generate_kda_inputs(seq_len: usize, head_stride: usize, state_size: usize) -> KdaInputData {
    let mut rng = FastRng::new(50505);
    let total_elems = seq_len * head_stride;
    let (mut q, mut k, mut v, mut decay) = (
        Vec::with_capacity(total_elems),
        Vec::with_capacity(total_elems),
        Vec::with_capacity(total_elems),
        Vec::with_capacity(total_elems),
    );
    for _ in 0..total_elems {
        q.push(rng.next_f32_range(-1.0, 1.0));
        k.push(rng.next_f32_range(-1.0, 1.0));
        v.push(rng.next_f32_range(-2.0, 2.0));
        decay.push(rng.next_f32_range(0.8, 0.99));
    }

    let mut beta = Vec::with_capacity(seq_len * KDA_NUM_HEADS);
    for _ in 0..(seq_len * KDA_NUM_HEADS) {
        beta.push(rng.next_f32_range(0.1, 0.9));
    }

    let mut init_state = vec![0.0f32; state_size];
    for val in &mut init_state {
        *val = rng.next_f32_range(-0.1, 0.1);
    }

    KdaInputData {
        q,
        k,
        v,
        decay,
        beta,
        init_state,
    }
}

#[test]
fn test_kda_chunk_parity_l3_34() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let seq_len = 6;
    let head_stride = KDA_NUM_HEADS * KDA_HEAD_DIM; // 16 * 128 = 2048
    let state_size = KDA_NUM_HEADS * KDA_HEAD_DIM * KDA_HEAD_DIM; // 16 * 128 * 128 = 262144
    let d = generate_kda_inputs(seq_len, head_stride, state_size);

    let mut chunk_cpu_state = d.init_state.clone();
    let mut chunk_cpu_out = vec![0.0f32; seq_len * head_stride];
    let mut chunk_inputs = KdaChunkInputs {
        q: &d.q,
        k: &d.k,
        v: &d.v,
        decay: &d.decay,
        beta: &d.beta,
        state: &mut chunk_cpu_state,
        seq_len,
        out: &mut chunk_cpu_out,
    };
    kda_chunk_cpu(&mut chunk_inputs);

    // 3. GPU kda_chunk
    let shape_3d = Shape::new(&[seq_len, KDA_NUM_HEADS, KDA_HEAD_DIM]).unwrap();
    let q_gpu = GpuTensor::from_f32(ctx.clone(), shape_3d, &d.q).unwrap();
    let k_gpu = GpuTensor::from_f32(ctx.clone(), shape_3d, &d.k).unwrap();
    let v_gpu = GpuTensor::from_f32(ctx.clone(), shape_3d, &d.v).unwrap();
    let decay_gpu = GpuTensor::from_f32(ctx.clone(), shape_3d, &d.decay).unwrap();
    let beta_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[seq_len, KDA_NUM_HEADS]).unwrap(),
        &d.beta,
    )
    .unwrap();
    let state_gpu = GpuTensor::from_f32(
        ctx.clone(),
        Shape::new(&[KDA_NUM_HEADS, KDA_HEAD_DIM, KDA_HEAD_DIM]).unwrap(),
        &d.init_state,
    )
    .unwrap();
    let out_gpu = GpuTensor::alloc_f32(ctx, shape_3d).unwrap();

    let chunk_tensors = KdaTensors {
        q: &q_gpu,
        k: &k_gpu,
        v: &v_gpu,
        decay: &decay_gpu,
        beta: &beta_gpu,
        state: &state_gpu,
        out: &out_gpu,
    };
    kda_chunk_gpu(&reg.kda_chunk, &chunk_tensors, seq_len).unwrap();

    let gpu_chunk_out = out_gpu.read_f32().unwrap();
    let diff_out = rel_l2(&gpu_chunk_out, &chunk_cpu_out);
    assert!(
        diff_out < TOL_CPU_GPU_F32,
        "kda_chunk out rel_l2 {diff_out} >= {TOL_CPU_GPU_F32}"
    );

    let gpu_final_state = state_gpu.read_f32().unwrap();
    let diff_state = rel_l2(&gpu_final_state, &chunk_cpu_state);
    assert!(
        diff_state < TOL_CPU_GPU_F32,
        "kda_chunk final state rel_l2 {diff_state} >= {TOL_CPU_GPU_F32}"
    );
}

fn assert_gpu_cpu_close(gpu_tensor: &GpuTensor, cpu_ref: &[f32], label: &str) {
    let gpu_data = gpu_tensor.read_f32().unwrap();
    let err = gpu_data
        .iter()
        .zip(cpu_ref.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(err < 1e-5, "{label} max_abs_err {err} >= 1e-5");
}

#[test]
fn test_kda_prologue_fused_and_recurrent_rmsnorm_gated_parity() {
    use flm_ops::kernels::kda::{
        KdaPrologueFusedCpuInputs, KdaPrologueFusedParams, KdaPrologueFusedTensors,
        KdaRecurrentRmsnormGatedCpuInputs, KdaRecurrentRmsnormGatedParams,
        KdaRecurrentRmsnormGatedTensors, kda_prologue_fused_cpu, kda_prologue_fused_gpu,
        kda_recurrent_rmsnorm_gated_cpu, kda_recurrent_rmsnorm_gated_gpu,
    };

    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let num_heads = KDA_NUM_HEADS;
    let head_dim = KDA_HEAD_DIM;
    let proj_dim = num_heads * head_dim;
    let state_len = 3usize;
    let kernel_size = 4usize;
    let ssm_len = num_heads * head_dim * head_dim;

    let mut rng = FastRng::new(115_003);
    let mut rand_vec = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(rng.next_f32_range(lo, hi));
        }
        v
    };

    let q_init = rand_vec(proj_dim, -1.0, 1.0);
    let k_init = rand_vec(proj_dim, -1.0, 1.0);
    let v_init = rand_vec(proj_dim, -1.0, 1.0);
    let q_w = rand_vec(proj_dim * kernel_size, -0.5, 0.5);
    let k_w = rand_vec(proj_dim * kernel_size, -0.5, 0.5);
    let v_w = rand_vec(proj_dim * kernel_size, -0.5, 0.5);
    let q_st_init = rand_vec(proj_dim * state_len, -0.5, 0.5);
    let k_st_init = rand_vec(proj_dim * state_len, -0.5, 0.5);
    let v_st_init = rand_vec(proj_dim * state_len, -0.5, 0.5);
    let f_raw = rand_vec(proj_dim, -1.5, 1.5);
    let b_raw = rand_vec(num_heads, -1.5, 1.5);
    let a_log = rand_vec(num_heads, -0.5, 0.5);
    let dt_bias = rand_vec(proj_dim, -0.3, 0.3);

    let prologue_params = KdaPrologueFusedParams {
        num_heads: match u32::try_from(num_heads).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        head_dim: match u32::try_from(head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        scale: 0.088_388_35,
        eps: 1e-6,
        lower_bound: -5.0,
        use_rms_norm: 1,
        use_softplus: 1,
    };

    let mut cpu_query_vec = q_init.clone();
    let mut cpu_key_tensor = k_init.clone();
    let mut cpu_value_buffer = v_init.clone();
    let mut query_recurrent_state = q_st_init.clone();
    let mut key_conv_state = k_st_init.clone();
    let mut val_buffer_state = v_st_init.clone();
    let mut cpu_decay = vec![0.0f32; proj_dim];
    let mut cpu_beta = vec![0.0f32; num_heads];

    let mut cpu_prologue_in = KdaPrologueFusedCpuInputs {
        q_inout: &mut cpu_query_vec,
        q_weight: &q_w,
        q_state: &mut query_recurrent_state,
        k_inout: &mut cpu_key_tensor,
        k_weight: &k_w,
        k_state: &mut key_conv_state,
        v_inout: &mut cpu_value_buffer,
        v_weight: &v_w,
        v_state: &mut val_buffer_state,
        f_raw: &f_raw,
        b_raw: &b_raw,
        a_log: &a_log,
        dt_bias: &dt_bias,
        decay: &mut cpu_decay,
        beta: &mut cpu_beta,
        params: prologue_params,
    };
    kda_prologue_fused_cpu(&mut cpu_prologue_in);

    let gpu_query_tensor = GpuTensor::from_f32(ctx.clone(), shape1(proj_dim), &q_init).unwrap();
    let query_weight_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(proj_dim * kernel_size), &q_w).unwrap();
    let query_state_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(proj_dim * state_len), &q_st_init).unwrap();
    let gpu_key_tensor = GpuTensor::from_f32(ctx.clone(), shape1(proj_dim), &k_init).unwrap();
    let key_kernel_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(proj_dim * kernel_size), &k_w).unwrap();
    let key_rolling_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(proj_dim * state_len), &k_st_init).unwrap();
    let gpu_val_tensor = GpuTensor::from_f32(ctx.clone(), shape1(proj_dim), &v_init).unwrap();
    let val_projection_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(proj_dim * kernel_size), &v_w).unwrap();
    let val_recurrent_gpu =
        GpuTensor::from_f32(ctx.clone(), shape1(proj_dim * state_len), &v_st_init).unwrap();
    let f_raw_gpu = GpuTensor::from_f32(ctx.clone(), shape1(proj_dim), &f_raw).unwrap();
    let beta_bias_gpu = GpuTensor::from_f32(ctx.clone(), shape1(num_heads), &b_raw).unwrap();
    let a_log_gpu = GpuTensor::from_f32(ctx.clone(), shape1(num_heads), &a_log).unwrap();
    let dt_bias_gpu = GpuTensor::from_f32(ctx.clone(), shape1(proj_dim), &dt_bias).unwrap();
    let decay_gpu = GpuTensor::alloc_f32(ctx.clone(), shape1(proj_dim)).unwrap();
    let beta_gpu = GpuTensor::alloc_f32(ctx.clone(), shape1(num_heads)).unwrap();

    let prologue_tensors = KdaPrologueFusedTensors {
        q_inout: &gpu_query_tensor,
        q_weight: &query_weight_gpu,
        q_state: &query_state_gpu,
        k_inout: &gpu_key_tensor,
        k_weight: &key_kernel_gpu,
        k_state: &key_rolling_gpu,
        v_inout: &gpu_val_tensor,
        v_weight: &val_projection_gpu,
        v_state: &val_recurrent_gpu,
        f_raw: &f_raw_gpu,
        b_raw: &beta_bias_gpu,
        a_log: &a_log_gpu,
        dt_bias: &dt_bias_gpu,
        decay: &decay_gpu,
        beta: &beta_gpu,
    };
    kda_prologue_fused_gpu(
        reg.kda_prologue_fused.as_ref(),
        &prologue_tensors,
        &prologue_params,
    )
    .unwrap();

    assert_gpu_cpu_close(&gpu_query_tensor, &cpu_query_vec, "kda_prologue_fused q");
    assert_gpu_cpu_close(&gpu_key_tensor, &cpu_key_tensor, "kda_prologue_fused k");
    assert_gpu_cpu_close(&gpu_val_tensor, &cpu_value_buffer, "kda_prologue_fused v");
    assert_gpu_cpu_close(&decay_gpu, &cpu_decay, "kda_prologue_fused decay");
    assert_gpu_cpu_close(&beta_gpu, &cpu_beta, "kda_prologue_fused beta");

    // 2. Test kda_recurrent_rmsnorm_gated
    let ssm_init = rand_vec(ssm_len, -0.05, 0.05);
    let norm_weight = rand_vec(head_dim, 0.5, 1.5);
    let gate_vec = rand_vec(proj_dim, -1.5, 1.5);
    let rec_params = KdaRecurrentRmsnormGatedParams {
        num_heads: match u32::try_from(num_heads).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        head_dim: match u32::try_from(head_dim).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        },
        eps: 1e-6,
        use_silu: 1,
    };

    let mut cpu_ssm = ssm_init.clone();
    let mut cpu_rec_out = vec![0.0f32; proj_dim];
    let mut cpu_rec_in = KdaRecurrentRmsnormGatedCpuInputs {
        q: &cpu_query_vec,
        k: &cpu_key_tensor,
        v: &cpu_value_buffer,
        decay: &cpu_decay,
        beta: &cpu_beta,
        state: &mut cpu_ssm,
        norm_weight: &norm_weight,
        gate: &gate_vec,
        out: &mut cpu_rec_out,
        params: rec_params,
    };
    kda_recurrent_rmsnorm_gated_cpu(&mut cpu_rec_in);

    let ssm_gpu = GpuTensor::from_f32(ctx.clone(), shape1(ssm_len), &ssm_init).unwrap();
    let nw_gpu = GpuTensor::from_f32(ctx.clone(), shape1(head_dim), &norm_weight).unwrap();
    let gate_gpu = GpuTensor::from_f32(ctx.clone(), shape1(proj_dim), &gate_vec).unwrap();
    let rec_out_gpu = GpuTensor::alloc_f32(ctx, shape1(proj_dim)).unwrap();

    let rec_tensors = KdaRecurrentRmsnormGatedTensors {
        q: &gpu_query_tensor,
        k: &gpu_key_tensor,
        v: &gpu_val_tensor,
        decay: &decay_gpu,
        beta: &beta_gpu,
        state: &ssm_gpu,
        norm_weight: &nw_gpu,
        gate: &gate_gpu,
        out: &rec_out_gpu,
    };
    kda_recurrent_rmsnorm_gated_gpu(
        reg.kda_recurrent_rmsnorm_gated.as_ref(),
        &rec_tensors,
        &rec_params,
    )
    .unwrap();

    assert_gpu_cpu_close(
        &rec_out_gpu,
        &cpu_rec_out,
        "kda_recurrent_rmsnorm_gated out",
    );
    assert_gpu_cpu_close(&ssm_gpu, &cpu_ssm, "kda_recurrent_rmsnorm_gated state");
}
