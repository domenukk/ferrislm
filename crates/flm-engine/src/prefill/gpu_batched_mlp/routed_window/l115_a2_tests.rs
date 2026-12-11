use std::sync::Arc;

use gpu_compute::TypedBuffer;

use super::{
    super::{GatherQmmSmallMSlotPoolParams, compile_gather_qmm_small_m_slot_pool_kernel},
    *,
};

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn test_batched_m4_soft_miss_slot_pool_prefill_parity() {
    let Ok(vk_ctx) = gpu_compute::vulkan::Context::new() else {
        return;
    };
    let ctx: Arc<dyn gpu_compute::ComputeDevice> = Arc::new(vk_ctx);
    let kernel = compile_gather_qmm_small_m_slot_pool_kernel(&ctx, 8, 32).unwrap();
    let m_tokens = 4u32;
    let top_k = 2u32;
    let out_feat = 4u32;
    let in_feat = 32u32;
    let num_unique = m_tokens * top_k;
    let x_vec: Vec<f32> = (0..(m_tokens * in_feat))
        .map(|i| {
            let u = match u16::try_from(i).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            };
            f32::from(u) * 0.02 - 0.5
        })
        .collect();
    let indices_flat = [3u32, 1, 3, 2, 2, 1, 3, 2];
    let lut = [u32::MAX, u32::MAX, 1u32, 0u32];
    let w_q: Vec<u32> = (0..(2 * 4 * 4))
        .map(|i| 0x1234_5678u32.wrapping_add(i * 0x1111))
        .collect();
    let scales = vec![0.1f32, 0.2, 0.15, 0.25, 0.3, 0.4, 0.35, 0.45];
    let biases = vec![-0.05f32, 0.05, -0.02, 0.02, -0.1, 0.1, -0.08, 0.08];

    let x_buf = TypedBuffer::<f32>::storage_from(ctx.as_ref(), &x_vec).unwrap();
    let idx_buf = TypedBuffer::<u32>::storage_from(ctx.as_ref(), &indices_flat).unwrap();
    let mask_buf = TypedBuffer::<u32>::storage_from(ctx.as_ref(), &[0u32; 8]).unwrap();
    let w_buf = TypedBuffer::<u32>::storage_from(ctx.as_ref(), &w_q).unwrap();
    let s_buf = TypedBuffer::<f32>::storage_from(ctx.as_ref(), &scales).unwrap();
    let b_buf = TypedBuffer::<f32>::storage_from(ctx.as_ref(), &biases).unwrap();
    let lut_buf = TypedBuffer::<u32>::storage_from(ctx.as_ref(), &lut).unwrap();
    let out_m4 =
        TypedBuffer::<f32>::storage(ctx.as_ref(), (num_unique * out_feat) as usize).unwrap();

    let p_m4 = GatherQmmSmallMSlotPoolParams {
        m_tokens,
        out_features: out_feat,
        in_features: in_feat,
        num_unique_experts: num_unique,
        overflow_slot_idx: 2,
        lut_stride: 4,
        window_slot_count: 2,
        top_k,
        ..bytemuck::Zeroable::zeroed()
    };
    let mut cmd = CommandStream::new(ctx.clone());
    cmd.begin().unwrap();
    let bindings_m4: [&dyn gpu_compute::Binding; 8] = [
        &x_buf, &idx_buf, &mask_buf, &w_buf, &s_buf, &b_buf, &out_m4, &lut_buf,
    ];
    cmd.dispatch_with(
        kernel.as_ref(),
        Dispatch::new(out_feat, num_unique, 1),
        &bindings_m4,
        bytemuck::bytes_of(&p_m4),
    )
    .unwrap();
    cmd.submit_async().unwrap();
    cmd.wait().unwrap();
    let m4_res = out_m4.read().unwrap();

    for m in 0..4usize {
        let x_m =
            TypedBuffer::<f32>::storage_from(ctx.as_ref(), &x_vec[m * 32..(m + 1) * 32]).unwrap();
        let idx_m =
            TypedBuffer::<u32>::storage_from(ctx.as_ref(), &indices_flat[m * 2..(m + 1) * 2])
                .unwrap();
        let out_m1 =
            TypedBuffer::<f32>::storage(ctx.as_ref(), (top_k * out_feat) as usize).unwrap();
        let p_m1 = GatherQmmSmallMSlotPoolParams {
            m_tokens: 1,
            num_unique_experts: top_k,
            ..p_m4
        };
        let mut cmd1 = CommandStream::new(ctx.clone());
        cmd1.begin().unwrap();
        let bindings_m1: [&dyn gpu_compute::Binding; 8] = [
            &x_m, &idx_m, &mask_buf, &w_buf, &s_buf, &b_buf, &out_m1, &lut_buf,
        ];
        cmd1.dispatch_with(
            kernel.as_ref(),
            Dispatch::new(out_feat, top_k, 1),
            &bindings_m1,
            bytemuck::bytes_of(&p_m1),
        )
        .unwrap();
        cmd1.submit_async().unwrap();
        cmd1.wait().unwrap();
        let m1_res = out_m1.read().unwrap();
        for (a, b) in m4_res[m * 8..(m + 1) * 8].iter().zip(m1_res.iter()) {
            assert!((a - b).abs() < 1e-5, "M=4 vs M=1 mismatch: {a} vs {b}");
        }
    }
    assert!(m4_res[4..8].iter().all(|&v| v == 0.0));
    assert!(m4_res[0..4].iter().any(|&v| v.abs() > 1e-3));
}
