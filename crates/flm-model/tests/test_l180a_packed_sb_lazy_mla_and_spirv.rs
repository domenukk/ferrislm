// verification-level: V5
//! `L180.A` — Single-source `bf16x2` `packed_sb` (`Affine4`), lazy & coalesced MLA `kv_b_dense`,
//! byte-exact `device_bytes()`, and embedded `qmv_packed_lora` SPIR-V verification.
#![cfg(test)]
#![forbid(unsafe_code)]

mod l180a_support;

use std::{path::PathBuf, sync::Arc};

use flm_common::{DType, Error, LayerIdx, Result};
use flm_model::{
    QuantLinear,
    loader::load_model_from_dir,
    model::{
        AttentionModule, LayerState, MlpModule,
        graph_weights::{
            AttentionWeights, DeviceQuantWeights, ExpertResidency, GraphWeights, MlpWeights,
        },
    },
    modules::{
        FusedLoraProjKernels, LoraBindings, LoraDelta, ProjBindings, ProjDispatch,
        QuantProjBindings,
        mla::{
            MlaNormBindings, MlaPrefillKernels, MlaProjBindings, MlaRecordBindings,
            MlaRecordKernels, MlaScratchBindings,
        },
    },
};
use flm_ops::{
    KernelRegistry,
    embedded_spirv::lookup_embedded_for_template,
    kernels::{
        gemm::{
            GEMM_TILED_M, GEMM_TILED_M16_M, GEMM_TILED_M16_N, GEMM_TILED_M24_M, GEMM_TILED_M24_N,
            GEMM_TILED_M48_M, GEMM_TILED_M48_N, GEMM_TILED_N, GemmParams,
            get_or_compile_gemm_4bit_tiled_kernel, get_or_compile_gemm_4bit_tiled_m16_kernel,
            get_or_compile_gemm_4bit_tiled_m24_kernel, get_or_compile_gemm_4bit_tiled_m48_kernel,
        },
        gemv_lora::DEFAULT_FUSED_LORA_RANK,
        mla::{
            MLA_KV_LORA_RANK, MLA_LATENT_CACHE_DIM, MLA_NUM_HEADS, MLA_QK_HEAD_DIM,
            MLA_QK_NOPE_DIM, MLA_SPLITK_TOKENS_PER_SPLIT, MLA_V_HEAD_DIM, MlaPrefillAbsorbedParams,
            device_supports_mla_q4, mla_prefill_expanded_with_past_spec_cpu,
        },
    },
};
use flm_testkit::tolerance::rel_l2;
use gpu_compute::{CommandStream, ComputeDevice, Dispatch, TypedBuffer, vulkan::Context};
use l180a_support::{
    GROUP_SIZE_64, HIDDEN_SIZE, MOE_INTERMEDIATE, NUM_EXPERTS, TOP_K_EXPERTS, VOCAB_SIZE,
    assert_packed_bf16x2_only, build_two_layer_hybrid_model, make_forward_params,
    open_vulkan_or_skip, seeded_f32, seeded_quant_linear, standard_mla_spec,
};

const QWEN_REL_DIR: &str = "../../models/qwen3.5-0.8b";
const EDGE0_8B_REL_DIR: &str = "../../models/edge0-8b";

const MAX_SEQ_LEN: usize = 320;
const SPLITK_SEQ_LEN: usize = 260;
const ABSORBED_PREFILL_TOKENS: usize = 12;
const EXPANDED_PREFILL_TOKENS: usize = 170;
const ARENA_WORDS: usize = 512 * 1024;
const EXPECTED_KV_B_DENSE_BYTES: u64 =
    (MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM) * MLA_KV_LORA_RANK * 4) as u64;

const LORA_TEST_IN: usize = 256;
const LORA_TEST_OUT: usize = 128;
const LORA_SCALE: f32 = 0.25;

const TOL_GEMM_REL_L2: f64 = 5.0e-4;
const TOL_LAYER_REL_L2: f64 = 1.5e-2;
const TOL_MLA_Q4_REL_L2: f64 = 1.5e-2;
const TOL_MLA_DENSE_REL_L2: f64 = 1.0e-3;
const TOL_LORA_REL_L2: f64 = 1.0e-3;

#[test]
fn test_l180a_qmv_packed_lora_hits_embedded_spirv_and_matches_cpu() -> Result<()> {
    let rank_u32 = u32::try_from(DEFAULT_FUSED_LORA_RANK)
        .map_err(|e| Error::Config(format!("DEFAULT_FUSED_LORA_RANK overflow: {e}")))?;
    for (label, wg_size, sg16, reg_cache) in [
        ("sg16", 64_u32, true, false),
        ("sg32_direct", 128_u32, false, false),
        ("sg32_reg1024", 128_u32, false, true),
    ] {
        let tpl = flm_ops::shader::qmv_packed_lora::Params::builder()
            .scalar(flm_ops::shader::qmv_packed_lora::Scalar::F32)
            .workgroup_size(wg_size)
            .sg16(sg16)
            .reg_cache(reg_cache)
            .lora_rank(rank_u32)
            .build()
            .template();
        let entry_point: &str = flm_ops::shader::qmv_packed_lora::ENTRY_POINT.into();
        let hit = lookup_embedded_for_template(
            flm_ops::kernels::gemv_lora::ID_QMV_LORA_EPILOGUE.as_str(),
            entry_point,
            &tpl,
        );
        let spv = hit.unwrap_or_else(|| {
            panic!("qmv_packed_lora variant {label} must hit precompiled embedded SPIR-V")
        });
        assert_eq!(spv.kernel_id, "qmv_lora_epilogue");
        assert_eq!(spv.bindings().len(), 6);
        assert_ne!(spv.words().len(), 0);
    }

    let _guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = open_vulkan_or_skip() else {
        return Ok(());
    };
    let kernels = KernelRegistry::new(Arc::clone(&dev))?;
    let base_lin = seeded_quant_linear(LORA_TEST_IN, LORA_TEST_OUT, 0x7701)?;
    let lora_a = seeded_f32(DEFAULT_FUSED_LORA_RANK * LORA_TEST_IN, 0x7702, 0.1);
    let lora_b = seeded_f32(LORA_TEST_OUT * DEFAULT_FUSED_LORA_RANK, 0x7703, 0.1);
    let delta = LoraDelta::new_with_scale(
        "model.layers.0.self_attn.q_proj",
        LORA_TEST_IN,
        LORA_TEST_OUT,
        LORA_SCALE,
        lora_a.clone(),
        lora_b.clone(),
    )?;

    let packed_sb_words: Vec<u32> = base_lin
        .scales
        .as_slice()
        .iter()
        .zip(base_lin.biases.as_slice().iter())
        .map(|(&s, &b)| u32::from(s.to_bits()) | (u32::from(b.to_bits()) << 16))
        .collect();
    let x = seeded_f32(LORA_TEST_IN, 0x7704, 1.0);
    let mut cpu_out = vec![0.0_f32; LORA_TEST_OUT];
    flm_quant::q8_act::with_exact_f32_activations(|| base_lin.forward(&x, &mut cpu_out));
    let mut z = vec![0.0_f32; DEFAULT_FUSED_LORA_RANK];
    for (r, z_r) in z.iter_mut().enumerate() {
        let a_row = &lora_a[r * LORA_TEST_IN..(r + 1) * LORA_TEST_IN];
        *z_r = a_row.iter().zip(x.iter()).map(|(a, xv)| a * xv).sum();
    }
    for (o, out_o) in cpu_out.iter_mut().enumerate() {
        let b_row = &lora_b[o * DEFAULT_FUSED_LORA_RANK..(o + 1) * DEFAULT_FUSED_LORA_RANK];
        let dot: f32 = b_row.iter().zip(z.iter()).map(|(b, zv)| b * zv).sum();
        *out_o += LORA_SCALE * dot;
    }

    let x_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &x)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let wq_buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), base_lin.w_q.as_slice())
        .map_err(|e| Error::Compute(e.to_string()))?;
    let sb_buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &packed_sb_words)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let a_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &lora_a)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let b_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &lora_b)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let scratch_buf = TypedBuffer::<f32>::storage(dev.as_ref(), DEFAULT_FUSED_LORA_RANK * 4)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let out_buf = TypedBuffer::<f32>::storage(dev.as_ref(), LORA_TEST_OUT)
        .map_err(|e| Error::Compute(e.to_string()))?;

    let fused_kernels = FusedLoraProjKernels {
        qmv: kernels.qmv_4bit.as_ref(),
        lora_down_batch: kernels.lora_down_batch.as_ref(),
        qmv_lora_epilogue: kernels.qmv_lora_epilogue.as_ref(),
        gemv_lora_a: kernels.gemv_lora_a.as_ref(),
        gemv_lora_b_add: kernels.gemv_lora_b_add.as_ref(),
    };
    let group = [ProjDispatch {
        proj: ProjBindings {
            quant: QuantProjBindings::packed_bf16x2(&wq_buf, &sb_buf),
            lora: Some(LoraBindings {
                a: &a_buf,
                b: &b_buf,
            }),
        },
        lora: Some(&delta),
        input: &x_buf,
        output: &out_buf,
        in_features: u32::try_from(LORA_TEST_IN).map_err(|e| Error::Config(e.to_string()))?,
        out_features: u32::try_from(LORA_TEST_OUT).map_err(|e| Error::Config(e.to_string()))?,
    }];
    let mut cmd =
        CommandStream::recording(Arc::clone(&dev)).map_err(|e| Error::Compute(e.to_string()))?;
    flm_ops::registry::with_matmul_projection_scope(
        flm_ops::registry::MatmulProjectionKind::Attention,
        flm_ops::registry::MatmulPlan::Mmv,
        || {
            ProjDispatch::record_fused_lora_proj_group_with_plan(
                &mut cmd,
                &fused_kernels,
                Some(&scratch_buf),
                &group,
                flm_ops::registry::MatmulPlan::Mmv,
            )
        },
    )?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let gpu_out = out_buf.read().map_err(|e| Error::Compute(e.to_string()))?;
    let err = rel_l2(&gpu_out, &cpu_out);
    assert!(
        err <= TOL_LORA_REL_L2,
        "qmv_packed_lora GPU vs CPU rel_l2 {err:.3e} exceeded {TOL_LORA_REL_L2:.3e}"
    );
    Ok(())
}

#[test]
fn test_l180a_affine4_packed_sb_zero_f32_scales_exact_device_bytes_and_moe_mr16_parity()
-> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = open_vulkan_or_skip() else {
        return Ok(());
    };
    let base_alloc = dev.memory_usage().map_or(0, |u| u.allocated_bytes);

    let model = build_two_layer_hybrid_model(&dev)?;
    let gw = GraphWeights::upload_with_residency(&model, ExpertResidency::Static)?;
    let after_alloc = dev
        .memory_usage()
        .ok_or_else(|| Error::Compute("Vulkan device must report memory_usage".to_owned()))?
        .allocated_bytes;
    let delta_alloc = after_alloc.saturating_sub(base_alloc);

    if let Some(ew) = gw.word_embeddings() {
        assert_packed_bf16x2_only(&ew.scale_bias, "word_embeddings");
    }
    assert_packed_bf16x2_only(&gw.lm_head().scale_bias, "lm_head");

    let lw0 = gw.layer(LayerIdx::new(0))?;
    let AttentionWeights::Kda(ref kw) = lw0.attention else {
        return Err(Error::Config("expected KdaWeights on layer 0".to_owned()));
    };
    for (name, dw) in [
        ("kda.q", &kw.q),
        ("kda.k", &kw.k),
        ("kda.v", &kw.v),
        ("kda.f", &kw.f),
        ("kda.b", &kw.b),
        ("kda.g", &kw.g),
        ("kda.o", &kw.o),
    ] {
        assert_packed_bf16x2_only(&dw.scale_bias, name);
    }
    let MlpWeights::Dense(ref dw0) = lw0.mlp else {
        return Err(Error::Config("expected DenseWeights on layer 0".to_owned()));
    };
    for dw in [&dw0.gate, &dw0.up, &dw0.down] {
        assert_packed_bf16x2_only(&dw.scale_bias, "dense");
    }

    let lw1 = gw.layer(LayerIdx::new(1))?;
    let AttentionWeights::Mla(ref mw1) = lw1.attention else {
        return Err(Error::Config("expected MlaWeights on layer 1".to_owned()));
    };
    for dw in [&mw1.q_a, &mw1.q_b, &mw1.kv_a, &mw1.dense] {
        assert_packed_bf16x2_only(&dw.scale_bias, "mla");
    }
    let MlpWeights::Moe(ref moew) = lw1.mlp else {
        return Err(Error::Config("expected MoeWeights on layer 1".to_owned()));
    };
    for dw in [
        &moew.shared_gate,
        &moew.shared_up,
        &moew.shared_down,
        &moew.experts_gate,
        &moew.experts_up,
        &moew.experts_down,
    ] {
        assert_packed_bf16x2_only(&dw.scale_bias, "moe");
    }

    let manual_sum = lw0
        .device_bytes()
        .saturating_add(lw1.device_bytes())
        .saturating_add(gw.final_norm().size_bytes())
        .saturating_add(gw.lm_head().device_bytes())
        .saturating_add(
            gw.word_embeddings()
                .map_or(0, DeviceQuantWeights::device_bytes),
        )
        .saturating_add(gw.zero_index().size_bytes())
        .saturating_add(gw.dummy_clip_counter().size_bytes());
    assert_eq!(
        gw.device_bytes(),
        manual_sum,
        "GraphWeights::device_bytes() must equal exact sum of every live device buffer"
    );
    assert!(
        delta_alloc >= gw.device_bytes() && delta_alloc.saturating_sub(gw.device_bytes()) <= 256,
        "live Vulkan allocated delta ({delta_alloc}) must equal GraphWeights::device_bytes() ({}) plus <= 256 B buffer alignment rounding",
        gw.device_bytes()
    );

    if let MlpModule::Moe(ref moe_blk) = model.layers[1].mlp {
        let gate_refs: Vec<&QuantLinear> = moe_blk.experts.iter().map(|e| &e.gate_proj).collect();
        let stacked = DeviceQuantWeights::upload_stacked(
            dev.as_ref(),
            &gate_refs,
            flm_model::model::graph_weights::WeightRef::layer(
                LayerIdx::new(1),
                flm_model::model::graph_weights::TensorRole::MoeExpertsGateProj,
            ),
        )?;
        assert_packed_bf16x2_only(&stacked.scale_bias, "StackedQuantizedWeights");
        assert_eq!(
            stacked.device_bytes(),
            stacked
                .w_q
                .size_bytes()
                .saturating_add(stacked.scale_bias.device_bytes()),
        );
    }

    let kernels = KernelRegistry::new(Arc::clone(&dev))?;
    let mut gpu_state = model.create_state();
    gpu_state.allocate_device(dev.as_ref(), 16)?;
    let mut cpu_state = model.create_state();

    let tok = 5_u32;
    let mut cpu_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        model.forward(&[tok], &mut cpu_state, &mut cpu_logits)
    })?;

    let mut emb = vec![0.0_f32; HIDDEN_SIZE];
    model.word_embeddings.dequant_row(tok as usize, &mut emb);
    let h_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &emb)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let arena = TypedBuffer::<u32>::storage(dev.as_ref(), ARENA_WORDS)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let out_logits = TypedBuffer::<f32>::storage(dev.as_ref(), VOCAB_SIZE)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let params = make_forward_params(&kernels, &gw, &gpu_state, &h_buf, &arena, &out_logits, None);
    let mut cmd =
        CommandStream::recording(Arc::clone(&dev)).map_err(|e| Error::Compute(e.to_string()))?;
    model.record_forward(&mut cmd, &params)?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let gpu_logits = out_logits
        .read()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let err = rel_l2(&gpu_logits, &cpu_logits);
    assert!(
        err <= TOL_LAYER_REL_L2,
        "2-layer hybrid (KDA+Dense + MLA+MoE mr16) packed_sb GPU vs CPU rel_l2 {err:.3e} exceeded {TOL_LAYER_REL_L2:.3e}"
    );
    verify_gemm_4bit_tiled_packed_sb(&dev, &model.lm_head, gw.lm_head())
}

fn verify_gemm_4bit_tiled_packed_sb(
    dev: &Arc<dyn ComputeDevice>,
    gemm_lin: &QuantLinear,
    gemm_w: &DeviceQuantWeights,
) -> Result<()> {
    let packed_sb = gemm_w
        .scale_bias
        .packed_sb()
        .ok_or_else(|| Error::Config("lm_head must carry PackedBf16x2".to_owned()))?;
    for &(m_rows, tile_kind) in &[
        (16_usize, 16_u8),
        (24_usize, 24_u8),
        (32_usize, 64_u8),
        (48_usize, 48_u8),
        (64_usize, 64_u8),
    ] {
        let x_mat = seeded_f32(m_rows * HIDDEN_SIZE, 0x9900 + (m_rows as u64), 0.7);
        let mut cpu_mat = vec![0.0_f32; m_rows * VOCAB_SIZE];
        flm_quant::q8_act::with_exact_f32_activations(|| {
            for (x_row, y_row) in x_mat
                .as_chunks::<HIDDEN_SIZE>()
                .0
                .iter()
                .zip(cpu_mat.as_chunks_mut::<VOCAB_SIZE>().0.iter_mut())
            {
                gemm_lin.forward(x_row, y_row);
            }
        });
        let in_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &x_mat)
            .map_err(|e| Error::Compute(e.to_string()))?;
        let out_buf = TypedBuffer::<f32>::storage(dev.as_ref(), m_rows * VOCAB_SIZE)
            .map_err(|e| Error::Compute(e.to_string()))?;
        let m_u32 = u32::try_from(m_rows).map_err(|e| Error::Config(e.to_string()))?;
        let n_u32 = u32::try_from(VOCAB_SIZE).map_err(|e| Error::Config(e.to_string()))?;
        let k_u32 = u32::try_from(HIDDEN_SIZE).map_err(|e| Error::Config(e.to_string()))?;
        let params = GemmParams {
            m: m_u32,
            n: n_u32,
            k: k_u32,
        };
        let (tiled_k, grid) = match tile_kind {
            16 => (
                get_or_compile_gemm_4bit_tiled_m16_kernel(dev, DType::F32)?,
                Dispatch::xy(
                    n_u32.div_ceil(GEMM_TILED_M16_N),
                    m_u32.div_ceil(GEMM_TILED_M16_M),
                ),
            ),
            24 => (
                get_or_compile_gemm_4bit_tiled_m24_kernel(dev, DType::F32)?,
                Dispatch::xy(
                    n_u32.div_ceil(GEMM_TILED_M24_N),
                    m_u32.div_ceil(GEMM_TILED_M24_M),
                ),
            ),
            48 => (
                get_or_compile_gemm_4bit_tiled_m48_kernel(dev, DType::F32)?,
                Dispatch::xy(
                    n_u32.div_ceil(GEMM_TILED_M48_N),
                    m_u32.div_ceil(GEMM_TILED_M48_M),
                ),
            ),
            _ => (
                get_or_compile_gemm_4bit_tiled_kernel(dev, DType::F32)?,
                Dispatch::xy(n_u32.div_ceil(GEMM_TILED_N), m_u32.div_ceil(GEMM_TILED_M)),
            ),
        };
        let mut cmd =
            CommandStream::recording(Arc::clone(dev)).map_err(|e| Error::Compute(e.to_string()))?;
        cmd.dispatch_with(
            tiled_k.as_ref(),
            grid,
            &[&in_buf, gemm_w.w_q.as_ref(), packed_sb, &out_buf],
            bytemuck::bytes_of(&params),
        )
        .map_err(|e| Error::Compute(e.to_string()))?;
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;
        let gpu_mat = out_buf.read().map_err(|e| Error::Compute(e.to_string()))?;
        let err = rel_l2(&gpu_mat, &cpu_mat);
        assert!(
            err <= TOL_GEMM_REL_L2,
            "gemm_4bit_tiled (M={m_rows}) rel_l2 {err:.3e} exceeded {TOL_GEMM_REL_L2:.3e}"
        );
    }
    Ok(())
}

#[test]
fn test_l180a_lazy_mla_kv_b_dense_and_coalesced_w_uv_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = open_vulkan_or_skip() else {
        return Ok(());
    };
    if !device_supports_mla_q4(dev.caps()) {
        return Ok(());
    }

    let model = build_two_layer_hybrid_model(&dev)?;
    let gw = GraphWeights::upload_with_residency(&model, ExpertResidency::Static)?;
    let gw_bytes_initial = gw.device_bytes();
    let lw1 = gw.layer(LayerIdx::new(1))?;
    let AttentionWeights::Mla(ref mla_w) = lw1.attention else {
        return Err(Error::Config("expected MlaWeights on layer 1".to_owned()));
    };
    let AttentionModule::Mla(ref mla) = model.layers[1].attention else {
        return Err(Error::Config("expected MlaAttention on layer 1".to_owned()));
    };

    assert!(
        mla_w.kv_b.is_some(),
        "standard MLA must upload compact Q4 kv_b"
    );
    assert!(
        !mla_w.kv_b_dense.is_materialized(),
        "kv_b_dense must NOT be materialized at GraphWeights::upload time"
    );
    assert_eq!(mla_w.kv_b_dense.device_bytes(), 0);

    // 1. Decode (single-split pos=0..3 AND Split-K pos=259) must keep kv_b_dense unmaterialized (0 B)
    let kernels = KernelRegistry::new(Arc::clone(&dev))?;
    let mut gpu_state = model.create_state();
    gpu_state.allocate_device(dev.as_ref(), MAX_SEQ_LEN)?;
    let mut cpu_state = model.create_state();
    let arena = TypedBuffer::<u32>::storage(dev.as_ref(), ARENA_WORDS)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let out_logits = TypedBuffer::<f32>::storage(dev.as_ref(), VOCAB_SIZE)
        .map_err(|e| Error::Compute(e.to_string()))?;

    for tok in [3_u32, 11, 29] {
        let mut cpu_logits = vec![0.0_f32; VOCAB_SIZE];
        flm_quant::q8_act::with_exact_f32_activations(|| {
            model.forward(&[tok], &mut cpu_state, &mut cpu_logits)
        })?;
        let mut emb = vec![0.0_f32; HIDDEN_SIZE];
        model.word_embeddings.dequant_row(tok as usize, &mut emb);
        let h_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &emb)
            .map_err(|e| Error::Compute(e.to_string()))?;
        let params =
            make_forward_params(&kernels, &gw, &gpu_state, &h_buf, &arena, &out_logits, None);
        let mut cmd = CommandStream::recording(Arc::clone(&dev))
            .map_err(|e| Error::Compute(e.to_string()))?;
        model.record_forward(&mut cmd, &params)?;
        cmd.submit_and_wait()
            .map_err(|e| Error::Compute(e.to_string()))?;
        if let LayerState::Mla(ref mut c) = gpu_state.layers[1] {
            c.advance();
        }
        let gpu_logits = out_logits
            .read()
            .map_err(|e| Error::Compute(e.to_string()))?;
        let err = rel_l2(&gpu_logits, &cpu_logits);
        assert!(
            err <= TOL_MLA_Q4_REL_L2,
            "MLA Q4 decode tok={tok} rel_l2 {err:.3e} exceeded {TOL_MLA_Q4_REL_L2:.3e}"
        );
    }

    // Fresh Split-K state at SPLITK_SEQ_LEN - 1 (259) cloned identically onto CPU and GPU
    let mut cpu_sk_state = model.create_state();
    if let LayerState::Mla(ref mut cpu_c) = cpu_sk_state.layers[1] {
        for t in 0..(SPLITK_SEQ_LEN - 1) {
            let lat = seeded_f32(MLA_KV_LORA_RANK, 0xA300 + (t as u64), 0.3);
            let kpe = seeded_f32(64, 0xA400 + (t as u64), 0.3);
            cpu_c.push(&lat, &kpe);
        }
    }
    let mut gpu_sk_state = cpu_sk_state.clone();
    gpu_sk_state.allocate_device(dev.as_ref(), MAX_SEQ_LEN)?;
    gpu_sk_state.sync_to_device()?;

    let mut cpu_sk_logits = vec![0.0_f32; VOCAB_SIZE];
    flm_quant::q8_act::with_exact_f32_activations(|| {
        model.forward(&[23], &mut cpu_sk_state, &mut cpu_sk_logits)
    })?;
    let mut emb_sk = vec![0.0_f32; HIDDEN_SIZE];
    model.word_embeddings.dequant_row(23, &mut emb_sk);
    let sk_h_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &emb_sk)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let sk_params = make_forward_params(
        &kernels,
        &gw,
        &gpu_sk_state,
        &sk_h_buf,
        &arena,
        &out_logits,
        None,
    );
    let mut sk_cmd =
        CommandStream::recording(Arc::clone(&dev)).map_err(|e| Error::Compute(e.to_string()))?;
    model.record_forward(&mut sk_cmd, &sk_params)?;
    sk_cmd
        .submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let gpu_sk_logits = out_logits
        .read()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let sk_err = rel_l2(&gpu_sk_logits, &cpu_sk_logits);
    assert!(
        sk_err <= TOL_MLA_Q4_REL_L2,
        "Split-K MLA Q4 decode rel_l2 {sk_err:.3e} exceeded {TOL_MLA_Q4_REL_L2:.3e}"
    );
    assert!(
        !mla_w.kv_b_dense.is_materialized(),
        "kv_b_dense must remain 0 B across single-split and Split-K decode"
    );
    assert_eq!(gw.device_bytes(), gw_bytes_initial);

    // 2. Absorbed Q4 prefill (T = 12 < 170) via mla_prefill_absorbed_q4_kernel keeps kv_b_dense 0 B
    let q4_kv_b = mla_w
        .kv_b
        .as_ref()
        .ok_or_else(|| Error::Config("missing Q4 kv_b".to_owned()))?;
    let spec = standard_mla_spec();
    let kv_b_dense_host = mla.dequantized_kv_b_proj();
    let emb_small = seeded_f32(ABSORBED_PREFILL_TOKENS * HIDDEN_SIZE, 0xB300, 0.5);
    let (q_small, kv_small) = mla.project_prefill_q_and_kv(&emb_small, 0, ABSORBED_PREFILL_TOKENS);
    let mut cpu_attn_small =
        vec![0.0_f32; ABSORBED_PREFILL_TOKENS * MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    mla_prefill_expanded_with_past_spec_cpu(
        &spec,
        &q_small,
        &kv_small,
        &kv_b_dense_host,
        0,
        ABSORBED_PREFILL_TOKENS,
        &mut cpu_attn_small,
    );
    let q_small_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &q_small)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let kv_small_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &kv_small)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let out_small_buf = TypedBuffer::<f32>::storage(dev.as_ref(), cpu_attn_small.len())
        .map_err(|e| Error::Compute(e.to_string()))?;
    let absorbed_q4_k = kernels.mla_prefill_absorbed_q4_kernel()?;
    let absorbed_params = MlaPrefillAbsorbedParams {
        past_len: 0,
        num_tokens: u32::try_from(ABSORBED_PREFILL_TOKENS)
            .map_err(|e| Error::Config(e.to_string()))?,
        num_heads: u32::try_from(MLA_NUM_HEADS).map_err(|e| Error::Config(e.to_string()))?,
        scale: mla.scale,
    };
    let mut cmd =
        CommandStream::recording(Arc::clone(&dev)).map_err(|e| Error::Compute(e.to_string()))?;
    cmd.dispatch_with(
        absorbed_q4_k,
        Dispatch::new(absorbed_params.num_heads, absorbed_params.num_tokens, 1),
        &[
            &q_small_buf,
            &kv_small_buf,
            q4_kv_b.w_q.as_ref(),
            q4_kv_b.packed_sb.as_ref(),
            &out_small_buf,
        ],
        bytemuck::bytes_of(&absorbed_params),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    cmd.submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let gpu_attn_small = out_small_buf
        .read()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let small_err = rel_l2(&gpu_attn_small, &cpu_attn_small);
    assert!(
        small_err <= TOL_MLA_Q4_REL_L2,
        "mla_prefill_absorbed_q4 (T={ABSORBED_PREFILL_TOKENS}) rel_l2 {small_err:.3e} exceeded {TOL_MLA_Q4_REL_L2:.3e}"
    );
    assert!(
        !mla_w.kv_b_dense.is_materialized(),
        "kv_b_dense must STILL be unmaterialized after T={ABSORBED_PREFILL_TOKENS} absorbed Q4 prefill"
    );
    Ok(())
}

#[test]
fn test_l180a_lazy_mla_expanded_prefill_and_coalesced_w_uv_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = open_vulkan_or_skip() else {
        return Ok(());
    };
    if !device_supports_mla_q4(dev.caps()) {
        return Ok(());
    }
    let model = build_two_layer_hybrid_model(&dev)?;
    let gw = GraphWeights::upload_with_residency(&model, ExpertResidency::Static)?;
    let gw_bytes_initial = gw.device_bytes();
    let lw1 = gw.layer(LayerIdx::new(1))?;
    let AttentionWeights::Mla(ref mla_w) = lw1.attention else {
        return Err(Error::Config("expected MlaWeights on layer 1".to_owned()));
    };
    let AttentionModule::Mla(ref mla) = model.layers[1].attention else {
        return Err(Error::Config("expected MlaAttention on layer 1".to_owned()));
    };
    let kernels = KernelRegistry::new(Arc::clone(&dev))?;
    let spec = standard_mla_spec();
    let kv_b_dense_host = mla.dequantized_kv_b_proj();

    // 3. Expanded prefill (T = 170 >= 170) lazily materializes kv_b_dense and matches CPU reference
    let kv_b_dense_buf = mla_w.kv_b_dense.get_or_upload(dev.as_ref(), mla)?;
    assert!(mla_w.kv_b_dense.is_materialized());
    assert_eq!(mla_w.kv_b_dense.device_bytes(), EXPECTED_KV_B_DENSE_BYTES);
    assert_eq!(
        gw.device_bytes(),
        gw_bytes_initial.saturating_add(EXPECTED_KV_B_DENSE_BYTES),
        "GraphWeights::device_bytes() must reflect lazily materialized kv_b_dense"
    );

    let emb_large = seeded_f32(EXPANDED_PREFILL_TOKENS * HIDDEN_SIZE, 0xC400, 0.5);
    let (q_large, kv_large) = mla.project_prefill_q_and_kv(&emb_large, 0, EXPANDED_PREFILL_TOKENS);
    let mut cpu_attn_large =
        vec![0.0_f32; EXPANDED_PREFILL_TOKENS * MLA_NUM_HEADS * MLA_V_HEAD_DIM];
    mla_prefill_expanded_with_past_spec_cpu(
        &spec,
        &q_large,
        &kv_large,
        &kv_b_dense_host,
        0,
        EXPANDED_PREFILL_TOKENS,
        &mut cpu_attn_large,
    );
    let q_large_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &q_large)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let kv_large_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &kv_large)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let out_large_buf = TypedBuffer::<f32>::storage(dev.as_ref(), cpu_attn_large.len())
        .map_err(|e| Error::Compute(e.to_string()))?;
    let expanded_kv_buf = TypedBuffer::<f32>::storage(
        dev.as_ref(),
        EXPANDED_PREFILL_TOKENS * MLA_NUM_HEADS * (MLA_QK_NOPE_DIM + MLA_V_HEAD_DIM),
    )
    .map_err(|e| Error::Compute(e.to_string()))?;
    let dummy_f32 =
        TypedBuffer::<f32>::storage(dev.as_ref(), 16).map_err(|e| Error::Compute(e.to_string()))?;
    let mut rec_kernels = MlaRecordKernels::from(&kernels);
    rec_kernels.prefill_absorbed = Some(MlaPrefillKernels::from_registry(&kernels)?);
    let dummy_proj = QuantProjBindings::from(&mla_w.q_a);
    let rec_bindings = MlaRecordBindings {
        in_x: &dummy_f32,
        out_y: &dummy_f32,
        proj: MlaProjBindings {
            q_a: dummy_proj,
            q_b: ProjBindings::base(dummy_proj),
            kv_a: dummy_proj,
            dense: ProjBindings::base(dummy_proj),
            head_gate: None,
        },
        norms: MlaNormBindings {
            q_a: &mla_w.q_a_norm,
            kv_a: &mla_w.kv_a_norm,
        },
        scratch: MlaScratchBindings {
            q_a: &dummy_f32,
            q_normed: &dummy_f32,
            q_full: &q_large_buf,
            kv_a: &dummy_f32,
            attn_out: &out_large_buf,
            splitk: None,
            expanded_kv: Some(&expanded_kv_buf),
        },
        kv_cache: &kv_large_buf,
        kv_b_weights: Some(kv_b_dense_buf),
        lora_scratch: None,
    };
    let mut exp_cmd =
        CommandStream::recording(Arc::clone(&dev)).map_err(|e| Error::Compute(e.to_string()))?;
    mla.record_prefill(
        &mut exp_cmd,
        &rec_kernels,
        &rec_bindings,
        0,
        EXPANDED_PREFILL_TOKENS,
    )?;
    exp_cmd
        .submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    assert_eq!(exp_cmd.dispatch_count_for("kv_b_proj"), 1);
    assert_eq!(exp_cmd.dispatch_count_for("mla_prefill_expanded"), 1);
    let gpu_attn_large = out_large_buf
        .read()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let large_err = rel_l2(&gpu_attn_large, &cpu_attn_large);
    assert!(
        large_err <= TOL_MLA_DENSE_REL_L2,
        "expanded MLA prefill (T={EXPANDED_PREFILL_TOKENS}) rel_l2 {large_err:.3e} exceeded {TOL_MLA_DENSE_REL_L2:.3e}"
    );

    verify_coalesced_dense_w_uv_parity(
        &dev,
        &kernels,
        &spec,
        &kv_b_dense_host,
        kv_b_dense_buf,
        mla.scale,
    )
}

fn verify_coalesced_dense_w_uv_parity(
    dev: &Arc<dyn ComputeDevice>,
    kernels: &KernelRegistry,
    spec: &flm_common::MlaSpec,
    kv_b_dense_host: &[f32],
    kv_b_dense_buf: &TypedBuffer<f32>,
    mla_scale: f32,
) -> Result<()> {
    let kv_full_hist = seeded_f32(SPLITK_SEQ_LEN * MLA_LATENT_CACHE_DIM, 0xC500, 0.35);
    let q_row = seeded_f32(MLA_NUM_HEADS * MLA_QK_HEAD_DIM, 0xC600, 0.5);
    for &seq_len in &[16_usize, SPLITK_SEQ_LEN] {
        let kv_prefix = &kv_full_hist[..seq_len * MLA_LATENT_CACHE_DIM];
        let mut cpu_v = vec![0.0_f32; MLA_NUM_HEADS * MLA_V_HEAD_DIM];
        mla_prefill_expanded_with_past_spec_cpu(
            spec,
            &q_row,
            kv_prefix,
            kv_b_dense_host,
            seq_len - 1,
            1,
            &mut cpu_v,
        );
        let q_row_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &q_row)
            .map_err(|e| Error::Compute(e.to_string()))?;
        let kv_prefix_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), kv_prefix)
            .map_err(|e| Error::Compute(e.to_string()))?;
        let gpu_v_buf = TypedBuffer::<f32>::storage(dev.as_ref(), cpu_v.len())
            .map_err(|e| Error::Compute(e.to_string()))?;
        let seq_u32 = u32::try_from(seq_len).map_err(|e| Error::Config(e.to_string()))?;
        let heads_u32 = u32::try_from(MLA_NUM_HEADS).map_err(|e| Error::Config(e.to_string()))?;
        let mla_p = flm_ops::kernels::mla::MlaParams {
            seq_len: seq_u32,
            num_heads: heads_u32,
            scale: mla_scale,
        };
        let mut d_cmd =
            CommandStream::recording(Arc::clone(dev)).map_err(|e| Error::Compute(e.to_string()))?;
        if seq_len >= MLA_SPLITK_TOKENS_PER_SPLIT {
            let num_splits = seq_len.div_ceil(MLA_SPLITK_TOKENS_PER_SPLIT);
            let splits_u32 = u32::try_from(num_splits).map_err(|e| Error::Config(e.to_string()))?;
            let q_abs_buf =
                TypedBuffer::<f32>::storage(dev.as_ref(), MLA_NUM_HEADS * MLA_LATENT_CACHE_DIM)
                    .map_err(|e| Error::Compute(e.to_string()))?;
            let lse_buf = TypedBuffer::<f32>::storage(dev.as_ref(), num_splits * MLA_NUM_HEADS * 2)
                .map_err(|e| Error::Compute(e.to_string()))?;
            let lat_buf = TypedBuffer::<f32>::storage(
                dev.as_ref(),
                num_splits * MLA_NUM_HEADS * MLA_KV_LORA_RANK,
            )
            .map_err(|e| Error::Compute(e.to_string()))?;
            let sk_p = flm_ops::kernels::mla::MlaSplitKParams {
                seq_len: seq_u32,
                num_splits: splits_u32,
                scale: mla_scale,
                pad0: 0,
            };
            let reduce_p = flm_ops::kernels::mla::MlaReduceParams {
                num_splits: splits_u32,
                num_heads: heads_u32,
                pad0: 0,
                pad1: 0,
            };
            d_cmd
                .dispatch_with(
                    kernels.mla_absorb_q.as_ref(),
                    Dispatch::linear(heads_u32),
                    &[&q_row_buf, &kv_prefix_buf, kv_b_dense_buf, &q_abs_buf],
                    bytemuck::bytes_of(&mla_p),
                )
                .map_err(|e| Error::Compute(e.to_string()))?;
            d_cmd
                .barrier_compute()
                .map_err(|e| Error::Compute(e.to_string()))?;
            d_cmd
                .dispatch_with(
                    kernels.mla_decode_splitk.as_ref(),
                    Dispatch::linear(splits_u32),
                    &[&q_abs_buf, &kv_prefix_buf, &lse_buf, &lat_buf],
                    bytemuck::bytes_of(&sk_p),
                )
                .map_err(|e| Error::Compute(e.to_string()))?;
            d_cmd
                .barrier_compute()
                .map_err(|e| Error::Compute(e.to_string()))?;
            d_cmd
                .dispatch_with(
                    kernels.mla_decode_reduce.as_ref(),
                    Dispatch::linear(heads_u32),
                    &[&lse_buf, &lat_buf, kv_b_dense_buf, &gpu_v_buf],
                    bytemuck::bytes_of(&reduce_p),
                )
                .map_err(|e| Error::Compute(e.to_string()))?;
            d_cmd
                .submit_and_wait()
                .map_err(|e| Error::Compute(e.to_string()))?;
        } else {
            d_cmd
                .dispatch_with(
                    kernels.mla_decode.as_ref(),
                    Dispatch::x(heads_u32),
                    &[&q_row_buf, &kv_prefix_buf, kv_b_dense_buf, &gpu_v_buf],
                    bytemuck::bytes_of(&mla_p),
                )
                .map_err(|e| Error::Compute(e.to_string()))?;
            d_cmd
                .submit_and_wait()
                .map_err(|e| Error::Compute(e.to_string()))?;
        }
        let gpu_v = gpu_v_buf
            .read()
            .map_err(|e| Error::Compute(e.to_string()))?;
        let uv_err = rel_l2(&gpu_v, &cpu_v);
        assert!(
            uv_err <= TOL_MLA_DENSE_REL_L2,
            "coalesced dense W_UV seq_len={seq_len} rel_l2 {uv_err:.3e} exceeded {TOL_MLA_DENSE_REL_L2:.3e}"
        );
    }
    Ok(())
}

fn write_slot_proj(dst: &mut [u8], offsets: (u32, u32, u32), lin: &QuantLinear) {
    let (weight_word_off, scales_byte_off, biases_byte_off) = offsets;
    let weight_bytes: &[u8] = bytemuck::cast_slice(lin.w_q.as_slice());
    let scale_bytes: &[u8] = bytemuck::cast_slice(lin.scales.as_slice());
    let bias_bytes: &[u8] = bytemuck::cast_slice(lin.biases.as_slice());
    let weight_start = (weight_word_off as usize) * 4;
    dst[weight_start..weight_start + weight_bytes.len()].copy_from_slice(weight_bytes);
    let scale_start = scales_byte_off as usize;
    dst[scale_start..scale_start + scale_bytes.len()].copy_from_slice(scale_bytes);
    let bias_start = biases_byte_off as usize;
    dst[bias_start..bias_start + bias_bytes.len()].copy_from_slice(bias_bytes);
}

#[test]
fn test_l180a_class_s_slot_pool_moe_dispatch_and_parity() -> Result<()> {
    let _guard = flm_testkit::gpu::serial_guard();
    let Some(dev) = open_vulkan_or_skip() else {
        return Ok(());
    };
    let model = build_two_layer_hybrid_model(&dev)?;
    let gw = GraphWeights::upload_with_residency(&model, ExpertResidency::Streaming)?;
    let MlpModule::Moe(ref moe) = model.layers[1].mlp else {
        return Err(Error::Config("expected MoeBlock on layer 1".to_owned()));
    };
    let bundle = flm_common::ExpertBundleLayout::new(
        flm_common::QuantScheme::Affine4Bit {
            group_size: GROUP_SIZE_64,
        },
        HIDDEN_SIZE,
        MOE_INTERMEDIATE,
    )?;
    let slot_bytes = bundle.total_bytes as usize;
    let slot_words = slot_bytes.div_euclid(4);
    let total_slots = NUM_EXPERTS + 1;
    let mut arena_bytes = vec![0_u8; total_slots * slot_bytes];
    for (slot_i, exp) in moe.experts.iter().enumerate() {
        let base = slot_i * slot_bytes;
        let slot_dst = &mut arena_bytes[base..base + slot_bytes];
        write_slot_proj(
            slot_dst,
            (
                bundle.up_w_offset_words,
                bundle.up_s_offset_bytes,
                bundle.up_b_offset_bytes,
            ),
            &exp.up_proj,
        );
        write_slot_proj(
            slot_dst,
            (
                bundle.gate_w_offset_words,
                bundle.gate_s_offset_bytes,
                bundle.gate_b_offset_bytes,
            ),
            &exp.gate_proj,
        );
        write_slot_proj(
            slot_dst,
            (
                bundle.down_w_offset_words,
                bundle.down_s_offset_bytes,
                bundle.down_b_offset_bytes,
            ),
            &exp.down_proj,
        );
    }
    let slot_arena =
        TypedBuffer::<u32>::storage_from(dev.as_ref(), bytemuck::cast_slice(&arena_bytes))
            .map_err(|e| Error::Compute(e.to_string()))?;
    let indirection_words: Vec<u32> = (0..match u32::try_from(NUM_EXPERTS * 2).as_ref() {
        Ok(&val) => val,
        Err(_overflow) => 16,
    })
        .map(|i| {
            i % (match u32::try_from(NUM_EXPERTS).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 8,
            })
        })
        .collect();
    let indirection_buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &indirection_words)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let sp = flm_model::model::SlotPoolBinding {
        arena: &slot_arena,
        indirection: &indirection_buf,
        slot_stride_words: u32::try_from(slot_words).map_err(|e| Error::Config(e.to_string()))?,
        total_slots: u32::try_from(total_slots).map_err(|e| Error::Config(e.to_string()))?,
        bundle,
        window_base_slot: 0,
        window_slot_count: u32::try_from(NUM_EXPERTS).map_err(|e| Error::Config(e.to_string()))?,
        chunks: &[],
    };

    // Exercise QuantProjBindings::slot_pool(...).dispatch_gather_qmv_raw + dispatch_swiglu_down_proj_raw
    let kernels = KernelRegistry::new(Arc::clone(&dev))?;
    let x_vec = seeded_f32(HIDDEN_SIZE, 0xD701, 0.7);
    let x_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &x_vec)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let selected_slots = [0_u32, 1, 2, 3, 4, 5, 6, 7];
    let slots_buf = TypedBuffer::<u32>::storage_from(dev.as_ref(), &selected_slots)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let gate_buf = TypedBuffer::<f32>::storage(dev.as_ref(), TOP_K_EXPERTS * MOE_INTERMEDIATE)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let up_buf = TypedBuffer::<f32>::storage(dev.as_ref(), TOP_K_EXPERTS * MOE_INTERMEDIATE)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let down_buf = TypedBuffer::<f32>::storage(dev.as_ref(), TOP_K_EXPERTS * HIDDEN_SIZE)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let (gate_p, up_p) = flm_model::modules::moe::record::gather_qmv_gate_up_params(
        Some(sp),
        u32::try_from(HIDDEN_SIZE).map_err(|e| Error::Config(e.to_string()))?,
        u32::try_from(MOE_INTERMEDIATE).map_err(|e| Error::Config(e.to_string()))?,
        u32::try_from(NUM_EXPERTS).map_err(|e| Error::Config(e.to_string()))?,
        u32::try_from(TOP_K_EXPERTS).map_err(|e| Error::Config(e.to_string()))?,
    );
    let down_p = flm_model::modules::moe::record::swiglu_down_proj_params(
        Some(sp),
        u32::try_from(HIDDEN_SIZE).map_err(|e| Error::Config(e.to_string()))?,
        u32::try_from(MOE_INTERMEDIATE).map_err(|e| Error::Config(e.to_string()))?,
        u32::try_from(NUM_EXPERTS).map_err(|e| Error::Config(e.to_string()))?,
    );
    let sp_proj = QuantProjBindings::slot_pool(sp.arena, sp.indirection);
    let mut raw_cmd =
        CommandStream::recording(Arc::clone(&dev)).map_err(|e| Error::Compute(e.to_string()))?;
    sp_proj.dispatch_gather_qmv_raw(
        &mut raw_cmd,
        kernels.gather_qmv_4bit.as_ref(),
        (&x_buf, &slots_buf, &gate_buf),
        &gate_p,
    )?;
    sp_proj.dispatch_gather_qmv_raw(
        &mut raw_cmd,
        kernels.gather_qmv_4bit.as_ref(),
        (&x_buf, &slots_buf, &up_buf),
        &up_p,
    )?;
    raw_cmd
        .barrier_compute()
        .map_err(|e| Error::Compute(e.to_string()))?;
    sp_proj.dispatch_swiglu_down_proj_raw(
        &mut raw_cmd,
        kernels.swiglu_down_proj.as_ref(),
        (&gate_buf, &up_buf, &slots_buf, &down_buf),
        u32::try_from(TOP_K_EXPERTS).map_err(|e| Error::Config(e.to_string()))?,
        &down_p,
    )?;
    raw_cmd
        .submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let gpu_down = down_buf.read().map_err(|e| Error::Compute(e.to_string()))?;
    let mut cpu_down = vec![0.0_f32; TOP_K_EXPERTS * HIDDEN_SIZE];
    for (k, &eid) in selected_slots.iter().enumerate() {
        let exp = &moe.experts[eid as usize];
        let mut g = vec![0.0_f32; MOE_INTERMEDIATE];
        let mut u = vec![0.0_f32; MOE_INTERMEDIATE];
        exp.gate_proj.forward(&x_vec, &mut g);
        exp.up_proj.forward(&x_vec, &mut u);
        let swiglu: Vec<f32> = g
            .iter()
            .zip(u.iter())
            .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
            .collect();
        exp.down_proj.forward(
            &swiglu,
            &mut cpu_down[k * HIDDEN_SIZE..(k + 1) * HIDDEN_SIZE],
        );
    }
    let raw_err = rel_l2(&gpu_down, &cpu_down);
    assert!(
        raw_err <= TOL_LAYER_REL_L2,
        "Class S SlotPool raw gather/down rel_l2 {raw_err:.3e} exceeded {TOL_LAYER_REL_L2:.3e}"
    );

    // Also verify full Class S Model::record_forward with SlotPoolBinding matches CPU forward
    let mut gpu_state = model.create_state();
    gpu_state.allocate_device(dev.as_ref(), 8)?;
    let mut cpu_state = model.create_state();
    let tok = 7_u32;
    let mut cpu_logits = vec![0.0_f32; VOCAB_SIZE];
    model.forward(&[tok], &mut cpu_state, &mut cpu_logits)?;
    let mut emb = vec![0.0_f32; HIDDEN_SIZE];
    model.word_embeddings.dequant_row(tok as usize, &mut emb);
    let h_buf = TypedBuffer::<f32>::storage_from(dev.as_ref(), &emb)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let arena = TypedBuffer::<u32>::storage(dev.as_ref(), ARENA_WORDS)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let out_logits = TypedBuffer::<f32>::storage(dev.as_ref(), VOCAB_SIZE)
        .map_err(|e| Error::Compute(e.to_string()))?;
    let f_params = make_forward_params(
        &kernels,
        &gw,
        &gpu_state,
        &h_buf,
        &arena,
        &out_logits,
        Some(sp),
    );
    let mut layer_cmd =
        CommandStream::recording(Arc::clone(&dev)).map_err(|e| Error::Compute(e.to_string()))?;
    model.record_forward(&mut layer_cmd, &f_params)?;
    layer_cmd
        .submit_and_wait()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let gpu_logits = out_logits
        .read()
        .map_err(|e| Error::Compute(e.to_string()))?;
    let layer_err = rel_l2(&gpu_logits, &cpu_logits);
    assert!(
        layer_err <= TOL_LAYER_REL_L2,
        "Class S SlotPool Model::record_forward rel_l2 {layer_err:.3e} exceeded {TOL_LAYER_REL_L2:.3e}"
    );
    Ok(())
}

#[test]
#[ignore = "real-checkpoint hardware VRAM and GraphWeights::device_bytes() probe"]
fn probe_real_checkpoints_graph_weights_and_device_bytes() -> Result<()> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for (label, rel, residency) in [
        ("qwen3.5-0.8b", QWEN_REL_DIR, ExpertResidency::Static),
        (
            "edge0-8b-streaming",
            EDGE0_8B_REL_DIR,
            ExpertResidency::Streaming,
        ),
        ("edge0-8b-static", EDGE0_8B_REL_DIR, ExpertResidency::Static),
    ] {
        let dir = manifest.join(rel);
        assert!(
            dir.is_dir(),
            "expected checkpoint directory {}",
            dir.display()
        );
        let ctx = Context::new()
            .map_err(|e| Error::Compute(format!("failed opening Vulkan context: {e}")))?;
        let dev: Arc<dyn ComputeDevice> = Arc::new(ctx);
        let base_alloc = dev.memory_usage().map_or(0, |u| u.allocated_bytes);
        let upload_before = flm_ops::registry::gpu_weight_upload_bytes();
        let model = load_model_from_dir(Arc::clone(&dev), &dir)?;
        let gw = GraphWeights::upload_with_residency(&model, residency)?;
        let gw_bytes = gw.device_bytes();
        let usage = dev
            .memory_usage()
            .ok_or_else(|| Error::Compute("Vulkan device must report memory_usage".to_owned()))?;
        let delta_alloc = usage.allocated_bytes.saturating_sub(base_alloc);
        let uploaded_bytes =
            flm_ops::registry::gpu_weight_upload_bytes().saturating_sub(upload_before);
        println!(
            "[L180.A PROBE] {label}: device_name={:?} gw_device_bytes={gw_bytes} \
             device_allocated_bytes={} delta_allocated_bytes={delta_alloc} \
             peak_allocated_bytes={} uploaded_weight_bytes={uploaded_bytes}",
            dev.name(),
            usage.allocated_bytes,
            usage.peak_allocated_bytes,
        );
        drop(gw);
        drop(model);
    }
    Ok(())
}
