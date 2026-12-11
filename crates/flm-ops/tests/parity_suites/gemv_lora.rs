use std::sync::Arc;

use flm_ops::{
    kernels::gemv_lora::{
        GemvLoraParams, gemv_lora_a_cpu, gemv_lora_a_sync, gemv_lora_b_add_cpu,
        gemv_lora_b_add_sync, gemv_lora_cpu,
    },
    registry::KernelRegistry,
};
use flm_testkit::tolerance::{TOL_CPU_GPU_F32, rel_l2};
use gpu_compute::vulkan::Context;

use super::{FastRng, setup_env};

#[test]
fn test_gemv_lora_a_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let in_features = 1536;
    let rank = 16;
    let in_features_u32 = u32::try_from(in_features).expect("in_features fits u32");
    let rank_u32 = u32::try_from(rank).expect("rank fits u32");
    let mut rng = FastRng::new(42);

    let mut x = Vec::with_capacity(in_features);
    for _ in 0..in_features {
        x.push(rng.next_f32_range(-1.0, 1.0));
    }
    let total_a = rank * in_features;
    let mut lora_a = Vec::with_capacity(total_a);
    for _ in 0..total_a {
        lora_a.push(rng.next_f32_range(-0.1, 0.1));
    }

    let mut cpu_h = vec![0.0f32; rank];
    gemv_lora_a_cpu(&x, &lora_a, rank, in_features, &mut cpu_h);

    let buf_x = ctx.storage_from(&x).expect("buf_x");
    let buf_a = ctx.storage_from(&lora_a).expect("buf_a");
    let buf_h = ctx.storage_from(&vec![0.0f32; rank]).expect("buf_h");

    gemv_lora_a_sync(
        ctx.as_ref(),
        reg.gemv_lora_a.as_ref(),
        &buf_x,
        &buf_a,
        &buf_h,
        in_features_u32,
        rank_u32,
    )
    .expect("gemv_lora_a_sync");

    let mut gpu_h = vec![0.0f32; rank];
    buf_h.read_into(&mut gpu_h).expect("read_into");

    let diff = rel_l2(&gpu_h, &cpu_h);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "gemv_lora_a rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

#[test]
fn test_gemv_lora_b_add_parity() {
    let Some((ctx, reg)) = setup_env() else {
        return;
    };
    let out_features = 4608;
    let rank = 16;
    let out_features_u32 = u32::try_from(out_features).expect("out_features fits u32");
    let rank_u32 = u32::try_from(rank).expect("rank fits u32");
    let scale = 2.0f32;
    let mut rng = FastRng::new(123);

    let mut h = Vec::with_capacity(rank);
    for _ in 0..rank {
        h.push(rng.next_f32_range(-0.5, 0.5));
    }
    let total_b = out_features * rank;
    let mut lora_b = Vec::with_capacity(total_b);
    for _ in 0..total_b {
        lora_b.push(rng.next_f32_range(-0.1, 0.1));
    }
    let mut y = Vec::with_capacity(out_features);
    for _ in 0..out_features {
        y.push(rng.next_f32_range(-2.0, 2.0));
    }

    let mut cpu_y = y.clone();
    gemv_lora_b_add_cpu(&h, &lora_b, rank, out_features, scale, &mut cpu_y);

    let buf_h = ctx.storage_from(&h).expect("buf_h");
    let buf_b = ctx.storage_from(&lora_b).expect("buf_b");
    let buf_y = ctx.storage_from(&y).expect("buf_y");

    gemv_lora_b_add_sync(
        ctx.as_ref(),
        reg.gemv_lora_b_add.as_ref(),
        &buf_h,
        &buf_b,
        &buf_y,
        &GemvLoraParams {
            in_features: 0,
            out_features: out_features_u32,
            rank: rank_u32,
            scale,
        },
    )
    .expect("gemv_lora_b_add_sync");

    let mut gpu_y = vec![0.0f32; out_features];
    buf_y.read_into(&mut gpu_y).expect("read_into");

    let diff = rel_l2(&gpu_y, &cpu_y);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "gemv_lora_b_add rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
}

fn check_gemv_lora_end_to_end_case(
    ctx: &Arc<Context>,
    reg: &KernelRegistry,
    in_features: usize,
    out_features: usize,
    rng: &mut FastRng,
) -> Result<(), String> {
    let rank: usize = 16;
    let rank_u32 = match u32::try_from(rank) {
        Ok(r) => r,
        Err(err) => return Err(err.to_string()),
    };
    let scale = 2.0f32;
    let in_features_u32 = match u32::try_from(in_features) {
        Ok(i) => i,
        Err(err) => return Err(err.to_string()),
    };
    let out_features_u32 = match u32::try_from(out_features) {
        Ok(o) => o,
        Err(err) => return Err(err.to_string()),
    };

    let mut x = Vec::with_capacity(in_features);
    for _ in 0..in_features {
        x.push(rng.next_f32_range(-1.0, 1.0));
    }
    let total_a = rank * in_features;
    let mut lora_a = Vec::with_capacity(total_a);
    for _ in 0..total_a {
        lora_a.push(rng.next_f32_range(-0.05, 0.05));
    }
    let total_b = out_features * rank;
    let mut lora_b = Vec::with_capacity(total_b);
    for _ in 0..total_b {
        lora_b.push(rng.next_f32_range(-0.05, 0.05));
    }
    let mut y = Vec::with_capacity(out_features);
    for _ in 0..out_features {
        y.push(rng.next_f32_range(-1.0, 1.0));
    }

    let mut cpu_y = y.clone();
    let params = GemvLoraParams {
        in_features: in_features_u32,
        out_features: out_features_u32,
        rank: rank_u32,
        scale,
    };
    gemv_lora_cpu(&x, &lora_a, &lora_b, &params, &mut cpu_y);

    let buf_x = ctx.storage_from(&x).map_err(|e| e.to_string())?;
    let buf_a = ctx.storage_from(&lora_a).map_err(|e| e.to_string())?;
    let buf_b = ctx.storage_from(&lora_b).map_err(|e| e.to_string())?;
    let buf_h = ctx
        .storage_from(&vec![0.0f32; rank])
        .map_err(|e| e.to_string())?;
    let buf_y = ctx.storage_from(&y).map_err(|e| e.to_string())?;

    gemv_lora_a_sync(
        ctx.as_ref(),
        reg.gemv_lora_a.as_ref(),
        &buf_x,
        &buf_a,
        &buf_h,
        in_features_u32,
        rank_u32,
    )
    .map_err(|e| e.to_string())?;

    gemv_lora_b_add_sync(
        ctx.as_ref(),
        reg.gemv_lora_b_add.as_ref(),
        &buf_h,
        &buf_b,
        &buf_y,
        &GemvLoraParams {
            in_features: 0,
            out_features: out_features_u32,
            rank: rank_u32,
            scale,
        },
    )
    .map_err(|e| e.to_string())?;

    let mut gpu_y = vec![0.0f32; out_features];
    buf_y.read_into(&mut gpu_y).map_err(|e| e.to_string())?;

    let diff = rel_l2(&gpu_y, &cpu_y);
    assert!(
        diff < TOL_CPU_GPU_F32,
        "gemv_lora end-to-end ({in_features} -> {out_features}) rel_l2 {diff} >= {TOL_CPU_GPU_F32}"
    );
    Ok(())
}

#[test]
fn test_gemv_lora_end_to_end_parity() -> Result<(), String> {
    let Some((ctx, reg)) = setup_env() else {
        return Ok(());
    };
    let test_cases = [
        (1536, 1536), // Q/K/V/O proj
        (1536, 4608), // MLP gate/up proj
        (4608, 1536), // MLP down proj
        (1536, 2048), // KDA proj
        (1536, 128),  // KDA b_proj
    ];
    let mut rng = FastRng::new(999);

    for (in_features, out_features) in test_cases {
        check_gemv_lora_end_to_end_case(&ctx, &reg, in_features, out_features, &mut rng)?;
    }
    Ok(())
}
