// verification-level: V5
//! Fast CI regression test locking in multi-model English inference and GPU GQA RoPE invariants:
//! 1. `models/flm-tiny` loads via `Engine` and decodes `"Paris."` from
//!    `"What is the capital of France? Answer in one short sentence."` on both CPU and Vulkan GPU;
//! 2. `CheckpointTemplateSource` falls back to `architectures[0]` when `model_type` is absent from
//!    `config.json` (e.g. `FlmForCausalLM`, `LlamaForCausalLM`);
//! 3. `GqaAttention::record_qk_norm_and_rope` on `minicpm5-2b` shape (`num_heads = 16`,
//!    `num_kv_heads = 2`, `head_dim = 128`, `rotary_dim = 128`, `ROPE_WORKGROUP_SIZE = 64`)
//!    rotates all 16 query heads and both KV heads (`< 1e-5` vs CPU), with explicit Gate R
//!    verification that reverting `Dispatch::xy(1, num_h)` to `Dispatch::x(num_h)` leaves heads
//!    `1..15` unrotated.
#![cfg(test)]

use std::{path::Path, sync::Arc};

use flm_common::spec::RopeStyle;
use flm_engine::{Engine, PrefillChunkSize};
use flm_model::modules::{
    ProjBindings,
    gqa::{
        GqaAttention, GqaCacheBindings, GqaConfig, GqaNormBindings, GqaProjBindings,
        GqaProjections, GqaRecordBindings, GqaRecordKernels, GqaScratchBindings,
    },
    linear::QuantLinear,
    norm::RmsNorm,
};
use flm_ops::{
    CpuDevice,
    kernels::rope::{
        ROPE_WORKGROUP_SIZE, RopeLayout, RopeParams, compute_inv_freq_standard, rope_cpu_with_freqs,
    },
    registry::KernelRegistry,
};
use flm_tokenizer::{
    BpeTokenizer, ChatTemplate, ChatTemplateStyle, CheckpointTemplateSource, Tokenizer,
};
use gpu_compute::{CommandStream, ComputeDevice, Dispatch, TypedBuffer};

const PROMPT_FRANCE_CAPITAL: &str = "What is the capital of France? Answer in one short sentence.";
const EXPECTED_PARIS_OUTPUT: &str = "Paris.";

fn decode_greedy_until_eos(
    engine: &Engine,
    prompt_tokens: &[u32],
    eos_token_id: u32,
    max_new_tokens: usize,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut session = engine.create_session()?;
    let vocab_size = engine.model.config.vocab_size;
    let mut logits = vec![0.0_f32; vocab_size];
    engine.prefill(
        prompt_tokens,
        &mut session,
        Some(PrefillChunkSize::new(64)?),
        &mut logits,
    )?;

    let mut generated = Vec::new();
    for _step in 0..max_new_tokens {
        let next_tok = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| match u32::try_from(idx).as_ref() {
                Ok(&val) => val,
                Err(_overflow) => 0,
            })
            .ok_or("empty logits")?;
        if next_tok == eos_token_id {
            break;
        }
        generated.push(next_tok);
        flm_engine::decode_step(&engine.model, next_tok, &mut session, &mut logits)?;
    }
    Ok(generated)
}

fn resolve_bailing_flm_tiny_dir() -> std::path::PathBuf {
    static BAILING_TINY_TMP: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
    let on_disk = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../models/flm-tiny"
    ));
    if std::fs::read_to_string(on_disk.join("config.json"))
        .is_ok_and(|s| s.contains("FlmForCausalLM"))
    {
        return on_disk.to_path_buf();
    }
    BAILING_TINY_TMP
        .get_or_init(|| {
            let td = tempfile::TempDir::new().expect("create flm-tiny tempdir");
            let out_dir = td.path().join("flm-tiny");
            let script =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../scripts/gen_tiny_hf_fixture.py");
            let status = std::process::Command::new("python3")
                .arg(&script)
                .arg(&out_dir)
                .status()
                .expect("run gen_tiny_hf_fixture.py");
            assert!(status.success(), "gen_tiny_hf_fixture.py failed");
            td
        })
        .path()
        .join("flm-tiny")
}

#[test]
fn test_checkpoint_template_source_architectures_fallback_and_flm_tiny_paris_cpu_gpu()
-> Result<(), Box<dyn std::error::Error>> {
    let tiny_dir_buf = resolve_bailing_flm_tiny_dir();
    let tiny_dir = tiny_dir_buf.as_path();
    assert!(
        tiny_dir.join("model.safetensors").exists(),
        "flm-tiny/model.safetensors must exist"
    );

    // 1. Verify CheckpointTemplateSource resolves architectures[0] when model_type is omitted
    let tiny_tpl_src = CheckpointTemplateSource::from_model_dir(tiny_dir);
    let resolved_tpl = ChatTemplate::resolve(&tiny_tpl_src)?;
    assert_eq!(resolved_tpl.style, ChatTemplateStyle::Bailing);

    let tmp_dir =
        std::env::temp_dir().join(format!("flm_test_arch_fallback_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_dir)?;
    std::fs::write(
        tmp_dir.join("config.json"),
        r#"{"architectures": ["LlamaForCausalLM"]}"#,
    )?;
    let llama_src = CheckpointTemplateSource::from_model_dir(&tmp_dir);
    let llama_tpl = ChatTemplate::resolve(&llama_src)?;
    assert_eq!(llama_tpl.style, ChatTemplateStyle::ChatMl);
    std::fs::remove_dir_all(&tmp_dir)?;

    // 2. Verify models/flm-tiny decodes "Paris." on CPU and Vulkan GPU
    let tokenizer = BpeTokenizer::from_file(tiny_dir.join("tokenizer.json"))?;
    let rendered_prompt = resolved_tpl.render(
        &[flm_tokenizer::ChatMessage::user(PROMPT_FRANCE_CAPITAL)],
        true,
    )?;
    let prompt_tokens = tokenizer.encode(&rendered_prompt, false)?;
    assert_ne!(prompt_tokens.len(), 0);
    let eos_token_id = 255u32;

    let cpu_dev: Arc<dyn ComputeDevice> = Arc::new(CpuDevice::new());
    let cpu_engine = Engine::load(cpu_dev, tiny_dir)?.with_force_cpu(true);
    let cpu_tokens = decode_greedy_until_eos(&cpu_engine, &prompt_tokens, eos_token_id, 8)?;
    let cpu_text = tokenizer.decode(&cpu_tokens, true)?;
    assert_eq!(
        cpu_text, EXPECTED_PARIS_OUTPUT,
        "CPU models/flm-tiny greedy decode must emit 'Paris.', got {cpu_text:?} (tokens={cpu_tokens:?})"
    );

    match gpu_compute::vulkan::Context::new() {
        Ok(vk_ctx) => {
            let gpu_dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
            let gpu_engine = Engine::load(gpu_dev, tiny_dir)?;
            let gpu_tokens = decode_greedy_until_eos(&gpu_engine, &prompt_tokens, eos_token_id, 8)?;
            let gpu_text = tokenizer.decode(&gpu_tokens, true)?;
            assert_eq!(
                gpu_text, EXPECTED_PARIS_OUTPUT,
                "Vulkan GPU models/flm-tiny greedy decode must emit 'Paris.', got {gpu_text:?} (tokens={gpu_tokens:?})"
            );
            assert_eq!(cpu_tokens, gpu_tokens);
        }
        Err(err) => {
            tracing::debug!("Vulkan context unavailable in test environment: {err}");
        }
    }

    Ok(())
}

#[test]
fn test_minicpm5_2b_gqa_record_qk_norm_and_rope_16_heads_rotary_128_and_gate_r()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(
        ROPE_WORKGROUP_SIZE, 64,
        "ROPE_WORKGROUP_SIZE must be 64 so rotary_dim = 128 (64 pairs) executes in a single workgroup without loop truncation"
    );

    let Ok(vk_ctx) = gpu_compute::vulkan::Context::new() else {
        return Ok(());
    };
    let dev: Arc<dyn ComputeDevice> = Arc::new(vk_ctx);
    let registry = KernelRegistry::new(Arc::clone(&dev))?;

    let num_heads = 16usize;
    let num_kv_heads = 2usize;
    let head_dim = 128usize;
    let hidden_size = 128usize;
    let rope_theta = 10_000.0_f64;
    let pos = 7usize;

    let dummy_proj = |out_f: usize, in_f: usize| -> QuantLinear {
        let words = (out_f * in_f).div_euclid(8);
        let groups = (out_f * in_f).div_euclid(32);
        QuantLinear::new(
            in_f,
            out_f,
            32,
            vec![0u32; words],
            vec![half::bf16::ONE; groups],
            vec![half::bf16::ZERO; groups],
        )
    };

    let norm_w_vec: Vec<f32> = (0..head_dim)
        .map(|i| {
            let i_f = u16::try_from(i).map_or(0.0, f32::from);
            0.85_f32 + i_f * 0.0025_f32
        })
        .collect();
    let cfg = GqaConfig {
        num_heads,
        num_kv_heads,
        head_dim,
        softcap: 0.0,
        sliding_window: 0,
        rope_theta,
        rope_style: RopeStyle::Neox,
        attn_output_gate: false,
        partial_rotary_factor: 1.0,
    };
    let projs = GqaProjections {
        q_proj: dummy_proj(num_heads * head_dim, hidden_size),
        k_proj: dummy_proj(num_kv_heads * head_dim, hidden_size),
        v_proj: dummy_proj(num_kv_heads * head_dim, hidden_size),
        o_proj: dummy_proj(hidden_size, num_heads * head_dim),
        q_norm: Some(RmsNorm::new(head_dim, 1e-6, norm_w_vec.clone())),
        k_norm: Some(RmsNorm::new(head_dim, 1e-6, norm_w_vec.clone())),
    };
    let gqa = GqaAttention::new(cfg, projs);
    assert_eq!(gqa.rotary_dim(), 128);

    let q_init: Vec<f32> = (0..(num_heads * head_dim))
        .map(|i| {
            let i_f = u16::try_from(i).map_or(0.0, f32::from);
            (i_f * 0.037_f32 + 0.2_f32).sin() * 0.9_f32
        })
        .collect();
    let k_init: Vec<f32> = (0..(num_kv_heads * head_dim))
        .map(|i| {
            let i_f = u16::try_from(i).map_or(0.0, f32::from);
            (i_f * 0.053_f32 - 0.3_f32).cos() * 0.8_f32
        })
        .collect();

    // Compute exact CPU reference (per-head RMSNorm + NeoX RoPE across all 128 rotary dims)
    let head_dim_f = u16::try_from(head_dim).map_or(1.0, f32::from);
    let rms_norm_head = |slice: &mut [f32]| {
        let mean_sq = slice.iter().map(|v| v * v).sum::<f32>() / head_dim_f;
        let inv_rms = (mean_sq + 1e-6_f32).sqrt().recip();
        for (x, &w) in slice.iter_mut().zip(norm_w_vec.iter()) {
            *x = *x * inv_rms * w;
        }
    };

    let mut query_normed_cpu = q_init.clone();
    for h in 0..num_heads {
        rms_norm_head(&mut query_normed_cpu[h * head_dim..(h + 1) * head_dim]);
    }
    let mut key_normed_cpu = k_init.clone();
    for h in 0..num_kv_heads {
        rms_norm_head(&mut key_normed_cpu[h * head_dim..(h + 1) * head_dim]);
    }

    let inv_freqs = compute_inv_freq_standard(head_dim, rope_theta);
    let mut query_expected_cpu = query_normed_cpu.clone();
    rope_cpu_with_freqs(
        &mut query_expected_cpu,
        1,
        num_heads,
        head_dim,
        pos,
        RopeLayout::NeoX,
        Some(&inv_freqs),
    );
    let mut key_expected_cpu = key_normed_cpu.clone();
    rope_cpu_with_freqs(
        &mut key_expected_cpu,
        1,
        num_kv_heads,
        head_dim,
        pos,
        RopeLayout::NeoX,
        Some(&inv_freqs),
    );

    // Allocate GPU buffers and run GqaAttention::record_qk_norm_and_rope
    let q_gpu = TypedBuffer::<f32>::storage_from(dev.as_ref(), &q_init)?;
    let k_gpu = TypedBuffer::<f32>::storage_from(dev.as_ref(), &k_init)?;
    let norm_w_gpu = TypedBuffer::<f32>::storage_from(dev.as_ref(), &norm_w_vec)?;
    let dummy_float_buf = TypedBuffer::<f32>::storage(dev.as_ref(), 16)?;
    let dummy_uint_buf = TypedBuffer::<u32>::storage(dev.as_ref(), 16)?;

    let dummy_pb = ProjBindings::base(flm_model::modules::QuantProjBindings::separate_f32(
        &dummy_uint_buf,
        &dummy_float_buf,
        &dummy_float_buf,
    ));
    let bindings = GqaRecordBindings {
        in_x: &dummy_float_buf,
        out_y: &dummy_float_buf,
        proj: GqaProjBindings {
            q: dummy_pb,
            k: dummy_pb,
            v: dummy_pb,
            o: dummy_pb,
        },
        scratch: GqaScratchBindings {
            q: &q_gpu,
            k: &k_gpu,
            v: &dummy_float_buf,
            attn_out: &dummy_float_buf,
        },
        cache: GqaCacheBindings {
            kv_cache: &dummy_float_buf,
            k_slice: &dummy_float_buf,
            v_slice: &dummy_float_buf,
        },
        norm: GqaNormBindings {
            q: Some(&norm_w_gpu),
            k: Some(&norm_w_gpu),
        },
        lora_scratch: None,
    };
    let kernels = GqaRecordKernels::from_registry(&registry, RopeStyle::Neox);

    let mut cmd = CommandStream::new(Arc::clone(&dev));
    cmd.begin()?;
    gqa.record_qk_norm_and_rope(&mut cmd, &kernels, &bindings, pos)?;
    cmd.submit_async()?;
    cmd.wait()?;

    let gpu_q = q_gpu.read()?;
    let gpu_k = k_gpu.read()?;

    // Verify ALL 16 query heads match CPU (< 1e-5) and rotated away from unrotated RMSNorm
    for h in 0..num_heads {
        let start = h * head_dim;
        let end = start + head_dim;
        let head_err = gpu_q[start..end]
            .iter()
            .zip(query_expected_cpu[start..end].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let rot_delta = gpu_q[start..end]
            .iter()
            .zip(query_normed_cpu[start..end].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            head_err < 1e-5,
            "Query head {h} GPU vs CPU max_abs_err {head_err} >= 1e-5"
        );
        assert!(
            rot_delta > 0.1,
            "Query head {h} was not rotated (rot_delta={rot_delta})"
        );
    }

    // Verify both KV heads match CPU (< 1e-5)
    for h in 0..num_kv_heads {
        let start = h * head_dim;
        let end = start + head_dim;
        let head_err = gpu_k[start..end]
            .iter()
            .zip(key_expected_cpu[start..end].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            head_err < 1e-5,
            "Key head {h} GPU vs CPU max_abs_err {head_err} >= 1e-5"
        );
    }

    verify_minicpm_gate_r_dispatch_revert(
        &dev,
        &kernels,
        &query_normed_cpu,
        &query_expected_cpu,
        head_dim,
        num_heads,
        pos,
    )?;

    Ok(())
}

fn verify_minicpm_gate_r_dispatch_revert(
    dev: &Arc<dyn ComputeDevice>,
    kernels: &GqaRecordKernels<'_>,
    query_normed_cpu: &[f32],
    query_expected_cpu: &[f32],
    head_dim: usize,
    num_heads: usize,
    pos: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let q_buggy_gpu = TypedBuffer::<f32>::storage_from(dev.as_ref(), query_normed_cpu)?;
    let head_dim_u32 = u32::try_from(head_dim)?;
    let num_heads_u32 = u32::try_from(num_heads)?;
    let pos_u32 = u32::try_from(pos)?;
    let theta_f32 = 10_000.0_f32;
    let rope_params = RopeParams {
        head_dim: head_dim_u32,
        num_heads: num_heads_u32,
        pos_offset: pos_u32,
        total_tokens: 1,
        theta: theta_f32,
        mrope_section_0: head_dim_u32,
        ..bytemuck::Zeroable::zeroed()
    };
    let mut cmd_buggy = CommandStream::new(Arc::clone(dev));
    cmd_buggy.begin()?;
    cmd_buggy.dispatch_with(
        kernels.rope,
        Dispatch::x(num_heads_u32),
        &[&q_buggy_gpu],
        bytemuck::bytes_of(&rope_params),
    )?;
    cmd_buggy.submit_async()?;
    cmd_buggy.wait()?;
    let buggy_q = q_buggy_gpu.read()?;

    for h in 1..num_heads {
        let start = h * head_dim;
        let end = start + head_dim;
        let buggy_rot_delta = buggy_q[start..end]
            .iter()
            .zip(query_normed_cpu[start..end].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let buggy_err_vs_cpu = buggy_q[start..end]
            .iter()
            .zip(query_expected_cpu[start..end].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            buggy_rot_delta <= f32::EPSILON,
            "Gate R: Dispatch::x(num_h) must leave head {h} unrotated"
        );
        assert!(
            buggy_err_vs_cpu > 0.1,
            "Gate R: Dispatch::x(num_h) must fail CPU parity on head {h}"
        );
    }

    Ok(())
}
