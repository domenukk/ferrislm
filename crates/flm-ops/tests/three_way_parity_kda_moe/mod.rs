use super::*;

#[test]
fn test_three_way_parity_kda_norm_qk() -> TestResult {
    let num_heads = KDA_NUM_HEADS;
    let head_dim = KDA_HEAD_DIM;
    let total_elements = num_heads * head_dim;
    let scale = 0.125f32;
    let mut rng = FastRng::new(5001);
    let q: Vec<f32> = (0..total_elements)
        .map(|_idx| rng.next_f32_range(-2.0, 2.0))
        .collect();
    let k: Vec<f32> = (0..total_elements)
        .map(|_idx| rng.next_f32_range(-2.0, 2.0))
        .collect();
    let mut cpu_q = q.clone();
    let mut cpu_k = k.clone();
    kda_norm_qk_cpu(
        &mut cpu_q,
        &mut cpu_k,
        num_heads,
        head_dim,
        scale,
        RMS_NORM_EPS_STABILITY,
    );
    let params = KdaNormQkParams {
        num_heads: u32::try_from(num_heads)?,
        head_dim: u32::try_from(head_dim)?,
        scale,
        eps: RMS_NORM_EPS_STABILITY,
        use_rms_norm: 0,
    };
    let grid = Dispatch::x(u32::try_from(num_heads)?);
    let mut q_outputs = Vec::new();
    let mut k_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let q_buf = create_buffer_with_data(h.device.as_ref(), &q)?;
        let k_buf = create_buffer_with_data(h.device.as_ref(), &k)?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.kda_norm_qk.as_ref(),
            grid,
            &[q_buf.as_ref(), k_buf.as_ref()],
            &params,
        )?;
        let out_q = read_buffer_vec::<f32>(q_buf.as_ref(), total_elements)?;
        let out_k = read_buffer_vec::<f32>(k_buf.as_ref(), total_elements)?;
        q_outputs.push((h.name, out_q));
        k_outputs.push((h.name, out_k));
    }
    assert_three_way_parity_f32("kda_norm_qk_q", &cpu_q, &q_outputs)?;
    assert_three_way_parity_f32("kda_norm_qk_k", &cpu_k, &k_outputs)
}
#[test]
fn test_three_way_parity_kda_gating() -> TestResult {
    let num_heads = KDA_NUM_HEADS;
    let head_dim = KDA_HEAD_DIM;
    let total_elements = num_heads * head_dim;
    let lower_bound = -64.0f32;
    let mut rng = FastRng::new(5002);
    let f_raw: Vec<f32> = (0..total_elements)
        .map(|_idx| rng.next_f32_range(-2.0, 2.0))
        .collect();
    let b_raw: Vec<f32> = (0..num_heads)
        .map(|_idx| rng.next_f32_range(-1.0, 1.0))
        .collect();
    let a_log: Vec<f32> = (0..num_heads)
        .map(|_idx| rng.next_f32_range(-0.5, 0.5))
        .collect();
    let dt_bias: Vec<f32> = (0..total_elements)
        .map(|_idx| rng.next_f32_range(-0.1, 0.1))
        .collect();
    let mut cpu_decay = vec![0.0f32; total_elements];
    let mut cpu_beta = vec![0.0f32; num_heads];
    let mut inputs = KdaGatingCpuInputs {
        f_raw: &f_raw,
        b_raw: &b_raw,
        a_log: &a_log,
        dt_bias: &dt_bias,
        decay: &mut cpu_decay,
        beta: &mut cpu_beta,
        num_heads,
        head_dim,
        lower_bound,
        use_softplus: false,
    };
    kda_gating_cpu(&mut inputs);
    let params = KdaGatingParams {
        num_heads: u32::try_from(num_heads)?,
        head_dim: u32::try_from(head_dim)?,
        lower_bound,
        use_softplus: 0,
    };
    let grid = Dispatch::x(u32::try_from(num_heads)?);
    let mut decay_outputs = Vec::new();
    let mut beta_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let f_buf = create_buffer_with_data(h.device.as_ref(), &f_raw)?;
        let b_buf = create_buffer_with_data(h.device.as_ref(), &b_raw)?;
        let a_buf = create_buffer_with_data(h.device.as_ref(), &a_log)?;
        let dt_buf = create_buffer_with_data(h.device.as_ref(), &dt_bias)?;
        let decay_buf = alloc_storage(h.device.as_ref(), total_elements * size_of::<f32>())?;
        let beta_buf = alloc_storage(h.device.as_ref(), num_heads * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.kda_gating.as_ref(),
            grid,
            &[
                f_buf.as_ref(),
                b_buf.as_ref(),
                a_buf.as_ref(),
                dt_buf.as_ref(),
                decay_buf.as_ref(),
                beta_buf.as_ref(),
            ],
            &params,
        )?;
        let out_decay = read_buffer_vec::<f32>(decay_buf.as_ref(), total_elements)?;
        let out_beta = read_buffer_vec::<f32>(beta_buf.as_ref(), num_heads)?;
        decay_outputs.push((h.name, out_decay));
        beta_outputs.push((h.name, out_beta));
    }
    assert_three_way_parity_f32("kda_gating_decay", &cpu_decay, &decay_outputs)?;
    assert_three_way_parity_f32("kda_gating_beta", &cpu_beta, &beta_outputs)
}
#[test]
fn test_three_way_parity_kda_recurrent() -> TestResult {
    let num_heads = KDA_NUM_HEADS;
    let head_dim = KDA_HEAD_DIM;
    let total_elements = num_heads * head_dim;
    let state_size = num_heads * head_dim * head_dim;
    let mut rng = FastRng::new(5003);
    let q: Vec<f32> = (0..total_elements)
        .map(|_idx| rng.next_f32_range(-1.0, 1.0))
        .collect();
    let k: Vec<f32> = (0..total_elements)
        .map(|_idx| rng.next_f32_range(-1.0, 1.0))
        .collect();
    let v: Vec<f32> = (0..total_elements)
        .map(|_idx| rng.next_f32_range(-1.0, 1.0))
        .collect();
    let decay: Vec<f32> = (0..total_elements)
        .map(|_idx| rng.next_f32_range(0.8, 0.99))
        .collect();
    let beta: Vec<f32> = (0..num_heads)
        .map(|_idx| rng.next_f32_range(0.1, 0.9))
        .collect();
    let init_state: Vec<f32> = (0..state_size)
        .map(|_idx| rng.next_f32_range(-0.2, 0.2))
        .collect();
    let mut cpu_state = init_state.clone();
    let mut expected_cpu = vec![0.0f32; total_elements];
    kda_recurrent_cpu(&q, &k, &v, &decay, &beta, &mut cpu_state, &mut expected_cpu);
    let params = KdaParams {
        num_heads: u32::try_from(num_heads)?,
        head_dim: u32::try_from(head_dim)?,
        seq_len: 1,
    };
    let grid = Dispatch::linear(u32::try_from(num_heads)?);
    let mut out_outputs = Vec::new();
    let mut state_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let q_buf = create_buffer_with_data(h.device.as_ref(), &q)?;
        let k_buf = create_buffer_with_data(h.device.as_ref(), &k)?;
        let v_buf = create_buffer_with_data(h.device.as_ref(), &v)?;
        let d_buf = create_buffer_with_data(h.device.as_ref(), &decay)?;
        let b_buf = create_buffer_with_data(h.device.as_ref(), &beta)?;
        let s_buf = create_buffer_with_data(h.device.as_ref(), &init_state)?;
        let out_buf = alloc_storage(h.device.as_ref(), total_elements * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.kda_recurrent.as_ref(),
            grid,
            &[
                q_buf.as_ref(),
                k_buf.as_ref(),
                v_buf.as_ref(),
                d_buf.as_ref(),
                b_buf.as_ref(),
                s_buf.as_ref(),
                out_buf.as_ref(),
            ],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), total_elements)?;
        let st = read_buffer_vec::<f32>(s_buf.as_ref(), state_size)?;
        out_outputs.push((h.name, out));
        state_outputs.push((h.name, st));
    }
    assert_three_way_parity_f32("kda_recurrent_out", &expected_cpu, &out_outputs)?;
    assert_three_way_parity_f32("kda_recurrent_state", &cpu_state, &state_outputs)
}
#[test]
fn test_three_way_parity_moe_combine() -> TestResult {
    let total_tokens = 2usize;
    let top_k = 4usize;
    let hidden_dim = 64usize;
    let exp_elems = total_tokens * top_k * hidden_dim;
    let weight_elems = total_tokens * top_k;
    let out_elems = total_tokens * hidden_dim;
    let mut rng = FastRng::new(6001);
    let expert_outputs: Vec<f32> = (0..exp_elems)
        .map(|_idx| rng.next_f32_range(-2.0, 2.0))
        .collect();
    let weights: Vec<f32> = (0..weight_elems)
        .map(|_idx| rng.next_f32_range(0.1, 0.9))
        .collect();
    let mut expected_cpu = vec![0.0f32; out_elems];
    moe_combine_cpu(
        &expert_outputs,
        &weights,
        total_tokens,
        top_k,
        hidden_dim,
        &mut expected_cpu,
    );
    let params = MoeCombineParams {
        total_tokens: u32::try_from(total_tokens)?,
        top_k: u32::try_from(top_k)?,
        hidden_dim: u32::try_from(hidden_dim)?,
        add_to_output: 0,
        use_shared_gate: 0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let grid = Dispatch::linear(u32::try_from(out_elems)?.div_ceil(256));
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let exp_buf = create_buffer_with_data(h.device.as_ref(), &expert_outputs)?;
        let w_buf = create_buffer_with_data(h.device.as_ref(), &weights)?;
        let out_buf = alloc_storage(h.device.as_ref(), out_elems * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.moe_combine.as_ref(),
            grid,
            &[
                exp_buf.as_ref(),
                w_buf.as_ref(),
                out_buf.as_ref(),
                exp_buf.as_ref(),
                exp_buf.as_ref(),
            ],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), out_elems)?;
        device_outputs.push((h.name, out));
    }
    assert_three_way_parity_f32("moe_combine", &expected_cpu, &device_outputs)
}
#[test]
fn test_three_way_parity_moe_router() -> TestResult {
    let mut rng = FastRng::new(6002);
    let logits: Vec<f32> = (0..NUM_EXPERTS)
        .map(|_idx| rng.next_f32_range(-3.0, 3.0))
        .collect();
    let expert_bias: Vec<f32> = (0..NUM_EXPERTS)
        .map(|_idx| rng.next_f32_range(-0.5, 0.5))
        .collect();
    let routed_scaling = 2.5f32;
    let topk_group = 4usize;
    let mut cpu_indices = [0u32; TOPK];
    let mut cpu_weights = [0.0f32; TOPK];
    router_sigmoid_group_cpu(
        &logits,
        &expert_bias,
        routed_scaling,
        topk_group,
        &mut cpu_indices,
        &mut cpu_weights,
    );
    let params = RouterParams {
        routed_scaling,
        topk_group: u32::try_from(topk_group)?,
        router_denom_eps: ROUTER_DENOM_EPS,
        pad: 0,
    };
    let grid = Dispatch::linear(1);
    let mut idx_outputs = Vec::new();
    let mut weight_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let logits_buf = create_buffer_with_data(h.device.as_ref(), &logits)?;
        let bias_buf = create_buffer_with_data(h.device.as_ref(), &expert_bias)?;
        let idx_buf = alloc_storage(h.device.as_ref(), TOPK * size_of::<u32>())?;
        let weights_buf = alloc_storage(h.device.as_ref(), TOPK * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.moe_router.as_ref(),
            grid,
            &[
                logits_buf.as_ref(),
                bias_buf.as_ref(),
                idx_buf.as_ref(),
                weights_buf.as_ref(),
            ],
            &params,
        )?;
        let out_idx = read_buffer_vec::<u32>(idx_buf.as_ref(), TOPK)?;
        let out_w = read_buffer_vec::<f32>(weights_buf.as_ref(), TOPK)?;
        idx_outputs.push((h.name, out_idx));
        weight_outputs.push((h.name, out_w));
    }
    assert_three_way_parity_u32("moe_router_indices", &cpu_indices, &idx_outputs)?;
    assert_three_way_parity_f32("moe_router_weights", &cpu_weights, &weight_outputs)
}

#[test]
fn test_three_way_parity_moe_combine_shared_gate() -> TestResult {
    let total_tokens = 1usize;
    let top_k = 4usize;
    let hidden_dim = 64usize;
    let exp_elems = total_tokens * top_k * hidden_dim;
    let weight_elems = total_tokens * top_k;
    let out_elems = total_tokens * hidden_dim;
    let mut rng = FastRng::new(6003);
    let expert_outputs: Vec<f32> = (0..exp_elems)
        .map(|_idx| rng.next_f32_range(-1.5, 1.5))
        .collect();
    let weights: Vec<f32> = (0..weight_elems)
        .map(|_idx| rng.next_f32_range(0.1, 0.5))
        .collect();
    let shared_init: Vec<f32> = (0..out_elems)
        .map(|_idx| rng.next_f32_range(-2.0, 2.0))
        .collect();
    let in_x: Vec<f32> = (0..hidden_dim)
        .map(|_idx| rng.next_f32_range(-1.0, 1.0))
        .collect();
    let shared_gate_w: Vec<f32> = (0..hidden_dim)
        .map(|_idx| rng.next_f32_range(-0.5, 0.5))
        .collect();

    let dot: f32 = in_x
        .iter()
        .zip(shared_gate_w.iter())
        .map(|(a, b)| a * b)
        .sum();
    let scale = 1.0f32 / (1.0f32 + (-dot).exp());
    let mut expected_cpu: Vec<f32> = shared_init.iter().map(|v| v * scale).collect();
    for k in 0..top_k {
        let w = weights[k];
        for d in 0..hidden_dim {
            expected_cpu[d] += w * expert_outputs[k * hidden_dim + d];
        }
    }

    let params = MoeCombineParams {
        total_tokens: u32::try_from(total_tokens)?,
        top_k: u32::try_from(top_k)?,
        hidden_dim: u32::try_from(hidden_dim)?,
        add_to_output: 1,
        use_shared_gate: 1,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    let grid = Dispatch::linear(u32::try_from(out_elems)?.div_ceil(256));
    let mut device_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let exp_buf = create_buffer_with_data(h.device.as_ref(), &expert_outputs)?;
        let w_buf = create_buffer_with_data(h.device.as_ref(), &weights)?;
        let out_buf = create_buffer_with_data(h.device.as_ref(), &shared_init)?;
        let x_buf = create_buffer_with_data(h.device.as_ref(), &in_x)?;
        let sg_buf = create_buffer_with_data(h.device.as_ref(), &shared_gate_w)?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.moe_combine.as_ref(),
            grid,
            &[
                exp_buf.as_ref(),
                w_buf.as_ref(),
                out_buf.as_ref(),
                x_buf.as_ref(),
                sg_buf.as_ref(),
            ],
            &params,
        )?;
        let out = read_buffer_vec::<f32>(out_buf.as_ref(), out_elems)?;
        device_outputs.push((h.name, out));
    }
    assert_three_way_parity_f32("moe_combine_shared_gate", &expected_cpu, &device_outputs)
}

#[test]
fn test_three_way_parity_router_softmax_256() -> TestResult {
    use flm_ops::kernels::router::FusedRouterParams;
    let num_experts = 256usize;
    let top_k = 8usize;
    let hidden_dim = 64usize;
    let mut rng = FastRng::new(6004);
    let x: Vec<f32> = (0..hidden_dim)
        .map(|_idx| rng.next_f32_range(-1.0, 1.0))
        .collect();
    let gate_weight: Vec<f32> = (0..(num_experts * hidden_dim))
        .map(|_idx| rng.next_f32_range(-0.5, 0.5))
        .collect();
    let expert_bias = vec![0.0f32; num_experts];
    let mut logits = vec![0.0f32; num_experts];
    for (e, row) in gate_weight.chunks_exact(hidden_dim).enumerate() {
        logits[e] = x.iter().zip(row.iter()).map(|(a, b)| a * b).sum();
    }
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum_p: f32 = probs.iter().sum();
    let mut indexed: Vec<(usize, f32)> = probs.iter().map(|&p| p / sum_p).enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top_sum: f32 = indexed.iter().take(top_k).map(|(_, p)| *p).sum();
    let cpu_indices: Vec<u32> = indexed
        .iter()
        .take(top_k)
        .map(|(i, _)| u32::try_from(*i))
        .collect::<Result<Vec<u32>, _>>()?;
    let cpu_weights: Vec<f32> = indexed
        .iter()
        .take(top_k)
        .map(|(_, p)| *p / (top_sum + ROUTER_DENOM_EPS))
        .collect();

    let params = FusedRouterParams {
        hidden_dim: u32::try_from(hidden_dim)?,
        routed_scaling: 1.0,
        topk_group: 1,
        router_denom_eps: ROUTER_DENOM_EPS,
        slot_base: 0,
        num_experts: u32::try_from(num_experts)?,
        is_softmax: 1,
        top_k: u32::try_from(top_k)?,
    };
    let grid = Dispatch::linear(1);
    let mut idx_outputs = Vec::new();
    let mut weight_outputs = Vec::new();
    let (harnesses, _serial_guard) = get_harnesses()?;
    for h in harnesses {
        let x_buf = create_buffer_with_data(h.device.as_ref(), &x)?;
        let gw_buf = create_buffer_with_data(h.device.as_ref(), &gate_weight)?;
        let bias_buf = create_buffer_with_data(h.device.as_ref(), &expert_bias)?;
        let idx_buf = alloc_storage(h.device.as_ref(), top_k * size_of::<u32>())?;
        let weights_buf = alloc_storage(h.device.as_ref(), top_k * size_of::<f32>())?;
        record_and_submit(
            h.device.as_ref(),
            h.registry.fused_moe_router.as_ref(),
            grid,
            &[
                x_buf.as_ref(),
                gw_buf.as_ref(),
                bias_buf.as_ref(),
                idx_buf.as_ref(),
                weights_buf.as_ref(),
            ],
            &params,
        )?;
        let out_idx = read_buffer_vec::<u32>(idx_buf.as_ref(), top_k)?;
        let out_w = read_buffer_vec::<f32>(weights_buf.as_ref(), top_k)?;
        idx_outputs.push((h.name, out_idx));
        weight_outputs.push((h.name, out_w));
    }
    assert_three_way_parity_u32("router_softmax_256_indices", &cpu_indices, &idx_outputs)?;
    assert_three_way_parity_f32("router_softmax_256_weights", &cpu_weights, &weight_outputs)
}
