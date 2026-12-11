// verification-level: V2
//! `Track L200` end-to-end GPU vs CPU parity tests for [`InklingGpuRunner`] (`AllResident`,
//! forced multi-bank + aligned/unaligned chunked `output.weight`, `StreamedExperts` bounded LRU
//! cache + profiling + unaligned `F32`/`BF16` experts, `F32` & `WHT-KV4` KV banks, and verbatim
//! `FLMIKV1` cartridge export/mount with `dc_mean` and `bos_strip_tokens > 0`) across `Vulkan`,
//! `wgpu-default`, `wgpu-checked`, and Lavapipe, plus an ignored real-checkpoint benchmark test.

#![forbid(unsafe_code)]

mod l200_support;

use std::{
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use flm_common::{Error as FlmError, ModelSpec};
use flm_model::modules::{
    looped_core::{
        CartridgeExportMetadata, InklingConvSnapshot, InklingGgufRunner, InklingGpuOptions,
        InklingGpuResidencyMode, InklingGpuRunner,
    },
    sparse_kv::{FINGERPRINT_BYTES, FlmKvCartridge},
};
use flm_quant::{BLOCK_Q8_0_BYTES, Q8_BLOCK_ELEMS};
use flm_safetensors::GgufTensorType;
use gpu_compute::ComputeDevice;
use l200_support::{
    HIDDEN, INTER, SyntheticExpertKind, SyntheticSpec, TOP_K, TestResult, UNPADDED_VOCAB,
    apply_dc_mean_to_cartridge, assert_vec_close, build_synthetic_looped_gguf_with,
    collect_gpu_devices, test_sparse_policy,
};

const BYTES_PER_MIB_F64: f64 = 1_048_576.0;
const U32_SCALE_F64: f64 = 4_294_967_296.0;

fn bytes_to_mib_f64(bytes: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = bytes.to_le_bytes();
    let hi = f64::from(u32::from_le_bytes([b4, b5, b6, b7]));
    let lo = f64::from(u32::from_le_bytes([b0, b1, b2, b3]));
    hi.mul_add(U32_SCALE_F64, lo) / BYTES_PER_MIB_F64
}

struct CpuParityBaseline {
    prefill: Vec<f32>,
    steps: Vec<Vec<f32>>,
    toks: Vec<u32>,
    conv: InklingConvSnapshot,
}

fn verify_all_resident_and_banked(
    gguf_path: &Path,
    label: &str,
    dev: &Arc<dyn ComputeDevice>,
    prompt: &[u32],
    cpu: &CpuParityBaseline,
) -> Result<(InklingGpuRunner, Vec<f32>), Box<dyn std::error::Error>> {
    let gpu_runner = InklingGpuRunner::open(
        gguf_path,
        Arc::clone(dev),
        InklingGpuOptions {
            residency: InklingGpuResidencyMode::AllResident,
            ..InklingGpuOptions::default()
        },
    )?;
    assert_eq!(
        gpu_runner.residency_mode(),
        InklingGpuResidencyMode::AllResident
    );
    assert_eq!(gpu_runner.streamed_slots_per_pool(), 0);
    assert_eq!(
        gpu_runner.device_peak_allocated_bytes().is_some(),
        dev.memory_usage().is_some()
    );
    let mut st = gpu_runner.new_f32_state()?;
    let gpu_prefill = gpu_runner.prefill_prompt(prompt, &mut st)?;
    assert_vec_close(
        &format!("{label}/all_res/prefill"),
        &gpu_prefill,
        &cpu.prefill,
        5.0e-3,
        2.0e-3,
    )?;
    let first_tok = cpu
        .toks
        .first()
        .copied()
        .ok_or("cpu baseline missing first token")?;
    assert_eq!(InklingGgufRunner::argmax_token(&gpu_prefill)?, first_tok);
    for (i, want_l) in cpu.steps.iter().enumerate() {
        let step_in_tok = cpu
            .toks
            .get(i)
            .copied()
            .ok_or("cpu baseline missing step input token")?;
        let expected_next_tok = cpu
            .toks
            .get(i + 1)
            .copied()
            .ok_or("cpu baseline missing next token")?;
        let gl = gpu_runner.step_token(step_in_tok, &mut st)?;
        assert_vec_close(
            &format!("{label}/all_res/step_{i}"),
            &gl,
            want_l,
            5.0e-3,
            2.0e-3,
        )?;
        assert_eq!(InklingGgufRunner::argmax_token(&gl)?, expected_next_tok);
    }
    let gpu_conv = st.snapshot_conv()?;
    assert_eq!(gpu_conv.slots.len(), cpu.conv.slots.len());
    for (idx, (gs, cs)) in gpu_conv.slots.iter().zip(cpu.conv.slots.iter()).enumerate() {
        assert_vec_close(
            &format!("{label}/conv_k_{idx}"),
            &gs.k_conv,
            &cs.k_conv,
            2.0e-3,
            2.0e-3,
        )?;
        assert_vec_close(
            &format!("{label}/conv_ffn_{idx}"),
            &gs.ffn_post_conv,
            &cs.ffn_post_conv,
            2.0e-3,
            2.0e-3,
        )?;
    }

    // Verify GPU argmax fast path (4 B readback) matches exact token stream after reset.
    st.reset()?;
    let mut g_tok = gpu_runner.prefill_prompt_argmax(prompt, &mut st)?;
    assert_eq!(g_tok, first_tok);
    for &want_tok in cpu.toks.iter().skip(1) {
        g_tok = gpu_runner.step_token_argmax(g_tok, &mut st)?;
        assert_eq!(g_tok, want_tok);
    }

    // Forced multi-bank experts (`max_binding = 2 * Q8_0 expert size`).
    let q8_exp_bytes = (2 * INTER * HIDDEN.div_euclid(Q8_BLOCK_ELEMS) * BLOCK_Q8_0_BYTES) as u64;
    let banked_runner = InklingGpuRunner::open(
        gguf_path,
        Arc::clone(dev),
        InklingGpuOptions {
            residency: InklingGpuResidencyMode::AllResident,
            max_binding_bytes_override: Some(q8_exp_bytes * 2),
            ..InklingGpuOptions::default()
        },
    )?;
    let mut bst = banked_runner.new_f32_state()?;
    let banked_prefill = banked_runner.prefill_prompt(prompt, &mut bst)?;
    assert_vec_close(
        &format!("{label}/banked/prefill"),
        &banked_prefill,
        &gpu_prefill,
        1.0e-4,
        1.0e-4,
    )?;
    Ok((gpu_runner, gpu_prefill))
}

fn verify_streamed_and_profiling(
    gguf_path: &Path,
    label: &str,
    dev: &Arc<dyn ComputeDevice>,
    prompt: &[u32],
    gpu_prefill: &[f32],
    cpu: &CpuParityBaseline,
) -> Result<(u64, u64, u64), Box<dyn std::error::Error>> {
    for bad_slots in [0usize, TOP_K - 1] {
        let bad = InklingGpuRunner::open(
            gguf_path,
            Arc::clone(dev),
            InklingGpuOptions {
                residency: InklingGpuResidencyMode::StreamedExperts,
                streamed_expert_slots: Some(bad_slots),
                ..InklingGpuOptions::default()
            },
        );
        assert!(
            matches!(bad, Err(FlmError::Config(_))),
            "[{label}] expected Config error for streamed_expert_slots={bad_slots}"
        );
    }
    let streamed_runner = InklingGpuRunner::open(
        gguf_path,
        Arc::clone(dev),
        InklingGpuOptions {
            residency: InklingGpuResidencyMode::StreamedExperts,
            streamed_expert_slots: Some(3),
            ..InklingGpuOptions::default()
        },
    )?;
    assert_eq!(
        streamed_runner.residency_mode(),
        InklingGpuResidencyMode::StreamedExperts
    );
    assert_eq!(streamed_runner.streamed_slots_per_pool(), 3);
    assert_eq!(streamed_runner.memory_stats().resident_expert_bytes, 0);
    let mut sst = streamed_runner.new_f32_state()?;
    let streamed_prefill = streamed_runner.prefill_prompt(prompt, &mut sst)?;
    assert_vec_close(
        &format!("{label}/streamed/prefill"),
        &streamed_prefill,
        gpu_prefill,
        1.0e-4,
        1.0e-4,
    )?;
    let stats = sst
        .streamed_cache_stats()
        .ok_or("missing streamed_cache_stats")?;
    assert!(
        stats.misses > 0,
        "[{label}] expected streamed cache misses > 0"
    );
    assert!(
        stats.uploaded_bytes > 0,
        "[{label}] expected streamed uploaded_bytes > 0"
    );
    let pool_bytes_before = sst.gpu_streamed_pool_bytes();
    assert!(pool_bytes_before > 0);
    assert!(
        sst.gpu_state_allocated_bytes() > sst.kv_bytes_allocated() + pool_bytes_before,
        "[{label}] gpu_state_allocated_bytes must include conv + scratch buffers"
    );

    sst.set_profiling_enabled(true);
    let first_tok = cpu
        .toks
        .first()
        .copied()
        .ok_or("cpu baseline missing first token")?;
    let first_step = cpu
        .steps
        .first()
        .ok_or("cpu baseline missing first step logits")?;
    let streamed_step0 = streamed_runner.step_token(first_tok, &mut sst)?;
    assert_vec_close(
        &format!("{label}/streamed/step0"),
        &streamed_step0,
        first_step,
        5.0e-3,
        2.0e-3,
    )?;
    let s_prof = sst
        .last_profile
        .ok_or("StreamedExperts profiling_enabled=true must populate last_profile")?;
    assert!(s_prof.total_gpu_ms >= 0.0 && s_prof.total_gpu_ms.is_finite());
    assert!(s_prof.host_record_ms >= 0.0 && s_prof.host_wait_ms >= 0.0);

    sst.reset_streamed_cache_stats();
    let reset_stats = sst
        .streamed_cache_stats()
        .ok_or("missing streamed_cache_stats after reset_streamed_cache_stats")?;
    assert_eq!(reset_stats.hits, 0);
    assert_eq!(reset_stats.misses, 0);
    assert_eq!(reset_stats.uploaded_bytes, 0);
    assert_eq!(reset_stats.pool_bytes, pool_bytes_before);
    Ok((stats.hits, stats.misses, stats.uploaded_bytes))
}

fn verify_wht_cartridge_and_dc_mean(
    label: &str,
    gpu_runner: &InklingGpuRunner,
    cpu_runner: &InklingGgufRunner,
    spec: &ModelSpec,
    prompt: &[u32],
) -> TestResult {
    let model_fp = [0x11u8; FINGERPRINT_BYTES];
    let tok_fp = [0x22u8; FINGERPRINT_BYTES];
    let content_hash = [0x33u8; FINGERPRINT_BYTES];
    let policy = test_sparse_policy();
    let mut wht_a = gpu_runner.new_wht_kv4_state(policy)?;
    let prefill_wht = gpu_runner.prefill_prompt(prompt, &mut wht_a)?;
    assert_eq!(prefill_wht.len(), UNPADDED_VOCAB);
    let (cart, conv_snap) = gpu_runner.export_cartridge(
        spec,
        &wht_a,
        CartridgeExportMetadata {
            model_fingerprint: model_fp,
            tokenizer_fingerprint: tok_fp,
            content_hash,
            bos_strip_tokens: 0,
        },
    )?;
    let (mut dc_cart, dc_conv_snap) = gpu_runner.export_cartridge(
        spec,
        &wht_a,
        CartridgeExportMetadata {
            model_fingerprint: model_fp,
            tokenizer_fingerprint: tok_fp,
            content_hash,
            bos_strip_tokens: 1,
        },
    )?;
    assert_eq!(dc_cart.total_tokens as usize, prompt.len() - 1);
    assert_eq!(dc_cart.bos_stripped_tokens, 1);
    let cont_unmounted = gpu_runner.step_token(3, &mut wht_a)?;
    let cont_unmounted_2 = gpu_runner.step_token(5, &mut wht_a)?;

    // Invalid conv_snapshot (truncated last slot or missing slot) must fail atomically before
    // mutating state.kv or state.position.
    let mut wht_b = gpu_runner.new_wht_kv4_state(policy)?;
    let init_kv_bytes = wht_b.kv_bytes_allocated();
    let mut bad_conv_tail = conv_snap.clone();
    if let Some(last) = bad_conv_tail.slots.last_mut() {
        last.ffn_post_conv.pop();
    }
    let bad_tail_res = gpu_runner.mount_cartridge(
        spec,
        &cart,
        &model_fp,
        &tok_fp,
        Some(&bad_conv_tail),
        &mut wht_b,
    );
    assert!(matches!(bad_tail_res, Err(FlmError::InvalidShape(_))));
    assert_eq!(wht_b.position, 0);
    assert_eq!(wht_b.kv_bytes_allocated(), init_kv_bytes);
    let mut bad_conv_count = conv_snap.clone();
    bad_conv_count.slots.pop();
    let bad_count_res = gpu_runner.mount_cartridge(
        spec,
        &cart,
        &model_fp,
        &tok_fp,
        Some(&bad_conv_count),
        &mut wht_b,
    );
    assert!(matches!(bad_count_res, Err(FlmError::InvalidShape(_))));
    assert_eq!(wht_b.position, 0);

    let receipt = gpu_runner.mount_cartridge(
        spec,
        &cart,
        &model_fp,
        &tok_fp,
        Some(&conv_snap),
        &mut wht_b,
    )?;
    assert_eq!(receipt.global_receipt.mounted_tokens, prompt.len());
    let cont_mounted = gpu_runner.step_token(3, &mut wht_b)?;
    let cont_mounted_2 = gpu_runner.step_token(5, &mut wht_b)?;
    assert_vec_close(
        &format!("{label}/wht_cart_gpu_1"),
        &cont_mounted,
        &cont_unmounted,
        1.0e-4,
        1.0e-4,
    )?;
    assert_vec_close(
        &format!("{label}/wht_cart_gpu_2"),
        &cont_mounted_2,
        &cont_unmounted_2,
        1.0e-4,
        1.0e-4,
    )?;

    let mut cpu_wht = cpu_runner.new_wht_kv4_state(policy)?;
    let cpu_receipt = cpu_runner.mount_cartridge(
        spec,
        &cart,
        &model_fp,
        &tok_fp,
        Some(&conv_snap),
        &mut cpu_wht,
    )?;
    assert_eq!(cpu_receipt.global_receipt.mounted_tokens, prompt.len());
    let cpu_cont = cpu_runner.step_token(3, &mut cpu_wht)?;
    assert_vec_close(
        &format!("{label}/wht_cart_vs_cpu"),
        &cont_mounted,
        &cpu_cont,
        1.5e-2,
        5.0e-3,
    )?;

    verify_wht_dc_mean_roundtrip(
        label,
        gpu_runner,
        cpu_runner,
        spec,
        (&mut dc_cart, &dc_conv_snap, prompt.len() - 1),
        (&model_fp, &tok_fp, content_hash),
    )
}

fn verify_wht_dc_mean_roundtrip(
    label: &str,
    gpu_runner: &InklingGpuRunner,
    cpu_runner: &InklingGgufRunner,
    spec: &ModelSpec,
    (dc_cart, dc_conv_snap, expected_tokens): (&mut FlmKvCartridge, &InklingConvSnapshot, usize),
    (model_fp, tok_fp, content_hash): (
        &[u8; FINGERPRINT_BYTES],
        &[u8; FINGERPRINT_BYTES],
        [u8; FINGERPRINT_BYTES],
    ),
) -> TestResult {
    let policy = test_sparse_policy();
    apply_dc_mean_to_cartridge(dc_cart)?;
    let mut device_dc_state = gpu_runner.new_wht_kv4_state(policy)?;
    let mut host_dc_state = cpu_runner.new_wht_kv4_state(policy)?;
    let device_mount_receipt = gpu_runner.mount_cartridge(
        spec,
        dc_cart,
        model_fp,
        tok_fp,
        Some(dc_conv_snap),
        &mut device_dc_state,
    )?;
    let host_mount_receipt = cpu_runner.mount_cartridge(
        spec,
        dc_cart,
        model_fp,
        tok_fp,
        Some(dc_conv_snap),
        &mut host_dc_state,
    )?;
    assert_eq!(
        device_mount_receipt.global_receipt.mounted_tokens,
        expected_tokens
    );
    assert_eq!(
        host_mount_receipt.global_receipt.mounted_tokens,
        expected_tokens
    );
    let device_step_one = gpu_runner.step_token(3, &mut device_dc_state)?;
    let host_step_one = cpu_runner.step_token(3, &mut host_dc_state)?;
    assert_vec_close(
        &format!("{label}/wht_dc_bos_1"),
        &device_step_one,
        &host_step_one,
        1.5e-2,
        5.0e-3,
    )?;
    let device_step_two = gpu_runner.step_token(5, &mut device_dc_state)?;
    let host_step_two = cpu_runner.step_token(5, &mut host_dc_state)?;
    assert_vec_close(
        &format!("{label}/wht_dc_bos_2"),
        &device_step_two,
        &host_step_two,
        1.5e-2,
        5.0e-3,
    )?;
    let (dc_reexp, dc_reconv) = gpu_runner.export_cartridge(
        spec,
        &device_dc_state,
        CartridgeExportMetadata {
            model_fingerprint: *model_fp,
            tokenizer_fingerprint: *tok_fp,
            content_hash,
            bos_strip_tokens: 1,
        },
    )?;
    assert!(dc_reexp.global_layers.iter().all(|g| g.dc_mean.is_some()));
    let mut device_reexport_state = gpu_runner.new_wht_kv4_state(policy)?;
    let mut host_reexport_state = cpu_runner.new_wht_kv4_state(policy)?;
    let device_reexport_receipt = gpu_runner.mount_cartridge(
        spec,
        &dc_reexp,
        model_fp,
        tok_fp,
        Some(&dc_reconv),
        &mut device_reexport_state,
    )?;
    let host_reexport_receipt = cpu_runner.mount_cartridge(
        spec,
        &dc_reexp,
        model_fp,
        tok_fp,
        Some(&dc_reconv),
        &mut host_reexport_state,
    )?;
    assert_eq!(
        device_reexport_receipt.global_receipt.mounted_tokens,
        host_reexport_receipt.global_receipt.mounted_tokens
    );
    let device_reexport_logits = gpu_runner.step_token(6, &mut device_reexport_state)?;
    let host_reexport_logits = cpu_runner.step_token(6, &mut host_reexport_state)?;
    assert_vec_close(
        &format!("{label}/wht_dc_reexport"),
        &device_reexport_logits,
        &host_reexport_logits,
        1.5e-2,
        5.0e-3,
    )
}

#[test]
fn l200_synthetic_looped_gpu_vs_cpu_all_modes_and_cartridge() -> TestResult {
    let gguf_bytes = build_synthetic_looped_gguf_with(SyntheticSpec::default_mixed())?;
    let tmp = tempfile::NamedTempFile::new()?;
    std::fs::write(tmp.path(), &gguf_bytes)?;

    let cpu_runner = InklingGgufRunner::open(tmp.path())?;
    let mut cpu_state = cpu_runner.new_f32_state()?;
    let prompt = [1u32, 4, 7, 2, 9]; // 5 tokens (> SWA_WIN=4, > REL_EXTENT=4, > LOG_FLOOR=2)
    let cpu_prefill = cpu_runner.prefill_prompt(&prompt, &mut cpu_state)?;
    let mut cpu_steps = Vec::new();
    let mut cpu_toks = Vec::new();
    let mut next_tok = InklingGgufRunner::argmax_token(&cpu_prefill)?;
    cpu_toks.push(next_tok);
    for _step in 0..3 {
        let l = cpu_runner.step_token(next_tok, &mut cpu_state)?;
        next_tok = InklingGgufRunner::argmax_token(&l)?;
        cpu_toks.push(next_tok);
        cpu_steps.push(l);
    }
    let baseline = CpuParityBaseline {
        prefill: cpu_prefill,
        steps: cpu_steps,
        toks: cpu_toks,
        conv: cpu_state.snapshot_conv()?,
    };

    let devices = collect_gpu_devices();
    if devices.is_empty() {
        return Err("no GPU compute device available".into());
    }
    let cfg_json: serde_json::Value = serde_json::from_str(r#"{"dtype":"bfloat16"}"#)?;
    let spec = cpu_runner
        .config()
        .to_model_spec(&cfg_json)
        .map_err(|err| format!("to_model_spec failed: {err}"))?;

    for (label, dev) in &devices {
        let (gpu_runner, gpu_prefill) =
            verify_all_resident_and_banked(tmp.path(), label, dev, &prompt, &baseline)?;
        let (hits, misses, uploaded) = verify_streamed_and_profiling(
            tmp.path(),
            label,
            dev,
            &prompt,
            &gpu_prefill,
            &baseline,
        )?;
        verify_wht_cartridge_and_dc_mean(label, &gpu_runner, &cpu_runner, &spec, &prompt)?;
        eprintln!(
            "[L200-RUNNER] PASS {label} (streamed hits={hits} misses={misses} uploaded={uploaded}B)"
        );
    }
    Ok(())
}

#[test]
fn l200_forced_chunked_output_head_and_unaligned_streamed_experts() -> TestResult {
    let devices = collect_gpu_devices();
    if devices.is_empty() {
        return Err("no GPU compute device available".into());
    }
    let q8_exp_bytes = (2 * INTER * HIDDEN.div_euclid(Q8_BLOCK_ELEMS) * BLOCK_Q8_0_BYTES) as u64;
    let prompt = [1u32, 4, 7, 2];

    // 1. Aligned multi-chunk Q8_0 output.weight (300 rows * 136 B = 40,800 B > 17,408 B -> 3 chunks)
    //    and unaligned multi-chunk F32 output.weight (100 rows * 512 B = 51,200 B, raw_max_rows=34 < 64).
    for (tag, spec) in [
        (
            "chunked_q8_aligned",
            SyntheticSpec {
                vocab: 320,
                unpadded_vocab: 300,
                output_dtype: GgufTensorType::Q8_0,
                ..SyntheticSpec::default_mixed()
            },
        ),
        (
            "chunked_f32_unaligned",
            SyntheticSpec {
                vocab: 120,
                unpadded_vocab: 100,
                output_dtype: GgufTensorType::F32,
                ..SyntheticSpec::default_mixed()
            },
        ),
    ] {
        let bytes = build_synthetic_looped_gguf_with(spec)?;
        let tmp = tempfile::NamedTempFile::new()?;
        std::fs::write(tmp.path(), &bytes)?;
        let cpu = InklingGgufRunner::open(tmp.path())?;
        let mut cpu_st = cpu.new_f32_state()?;
        let want = cpu.prefill_prompt(&prompt, &mut cpu_st)?;
        for (label, dev) in &devices {
            let too_small = InklingGpuRunner::open(
                tmp.path(),
                Arc::clone(dev),
                InklingGpuOptions {
                    residency: InklingGpuResidencyMode::AllResident,
                    max_binding_bytes_override: Some(128),
                    ..InklingGpuOptions::default()
                },
            );
            assert!(
                matches!(too_small, Err(FlmError::Compute(_))),
                "[{label}/{tag}] expected Error::Compute when single output row exceeds max_binding"
            );

            let gpu = InklingGpuRunner::open(
                tmp.path(),
                Arc::clone(dev),
                InklingGpuOptions {
                    residency: InklingGpuResidencyMode::AllResident,
                    max_binding_bytes_override: Some(q8_exp_bytes),
                    ..InklingGpuOptions::default()
                },
            )?;
            assert!(
                gpu.output_chunk_count() > 1,
                "[{label}/{tag}] expected output_chunk_count() > 1, got {}",
                gpu.output_chunk_count()
            );
            let mut st = gpu.new_f32_state()?;
            let got = gpu.prefill_prompt(&prompt, &mut st)?;
            assert_vec_close(&format!("{label}/{tag}"), &got, &want, 5.0e-3, 2.0e-3)?;
        }
    }

    // 2. StreamedExperts with F32 and BF16 experts where out_f * in_f is NOT a multiple of 64
    //    (gate_up: 20*20 = 400 words, down: 20*10 = 200 words) -> exercises aligned stride_words
    //    under strict min_storage_buffer_offset_alignment (256 B = 64 words on wgpu-checked/Lavapipe).
    let unaligned_spec = SyntheticSpec {
        hidden: 20,
        inter: 10,
        q_heads: 2,
        kv_heads: 1,
        head_dim: 16,
        d_rel: 8,
        vocab: 16,
        unpadded_vocab: 13,
        output_dtype: GgufTensorType::F32,
        spine_f32: true,
        experts: SyntheticExpertKind::UnalignedF32Bf16,
    };
    let unaligned_bytes = build_synthetic_looped_gguf_with(unaligned_spec)?;
    let tmp_u = tempfile::NamedTempFile::new()?;
    std::fs::write(tmp_u.path(), &unaligned_bytes)?;
    let cpu_u = InklingGgufRunner::open(tmp_u.path())?;
    let mut cpu_ust = cpu_u.new_f32_state()?;
    let want_u0 = cpu_u.prefill_prompt(&prompt, &mut cpu_ust)?;
    let want_u1 = cpu_u.step_token(3, &mut cpu_ust)?;
    for (label, dev) in &devices {
        let gpu_u = InklingGpuRunner::open(
            tmp_u.path(),
            Arc::clone(dev),
            InklingGpuOptions {
                residency: InklingGpuResidencyMode::StreamedExperts,
                streamed_expert_slots: Some(3),
                ..InklingGpuOptions::default()
            },
        )?;
        assert_eq!(gpu_u.streamed_slots_per_pool(), 3);
        let mut st_u = gpu_u.new_f32_state()?;
        st_u.set_profiling_enabled(true);
        let got_u0 = gpu_u.prefill_prompt(&prompt, &mut st_u)?;
        assert_vec_close(
            &format!("{label}/unaligned_streamed_p0"),
            &got_u0,
            &want_u0,
            5.0e-3,
            2.0e-3,
        )?;
        let got_u1 = gpu_u.step_token(3, &mut st_u)?;
        assert_vec_close(
            &format!("{label}/unaligned_streamed_s1"),
            &got_u1,
            &want_u1,
            5.0e-3,
            2.0e-3,
        )?;
        let prof = st_u
            .last_profile
            .ok_or("missing last_profile on unaligned StreamedExperts")?;
        assert!(prof.total_gpu_ms >= 0.0 && prof.total_gpu_ms.is_finite());
    }
    Ok(())
}

#[test]
#[ignore = "requires local 15.47 GiB models/inkling-2-mini-q4km/Inkling-2-Mini-UD-Q4_K_M.gguf"]
fn l200_real_inkling2_mini_gpu_parity_and_profile() -> TestResult {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model_dir = manifest_dir.join("../../models/inkling-2-mini-q4km");
    let gguf_path = model_dir.join("Inkling-2-Mini-UD-Q4_K_M.gguf");
    let tok = flm_tokenizer::load_tokenizer_from_dir(&model_dir)?;
    let prompt_ids: Vec<u32> = tok.encode("The capital of France is", false)?;
    let expected_prefix = " Paris.\n\nA. Noun clause\n\nB. ";

    let devices = collect_gpu_devices();
    let (label, dev) = devices
        .first()
        .ok_or("no GPU compute device available for real Inkling-2-Mini test")?;
    let t_load = Instant::now();
    let runner = InklingGpuRunner::open(
        &gguf_path,
        Arc::clone(dev),
        InklingGpuOptions {
            residency: InklingGpuResidencyMode::Auto,
            ..InklingGpuOptions::default()
        },
    )?;
    let load_s = t_load.elapsed().as_secs_f64();
    let mem = runner.memory_stats();
    eprintln!(
        "[REAL] Loaded {} in {load_s:.2}s | mode={} spine={:.1}MiB experts={:.1}MiB",
        label,
        mem.residency_mode.as_str(),
        bytes_to_mib_f64(mem.spine_bytes),
        bytes_to_mib_f64(mem.resident_expert_bytes),
    );

    let mut st = runner.new_f32_state()?;
    st.set_profiling_enabled(true);
    let dense_prefill_start = Instant::now();
    let mut cur_tok = runner.prefill_prompt_argmax(&prompt_ids, &mut st)?;
    let dense_prefill_ms = dense_prefill_start.elapsed().as_secs_f64() * 1000.0;
    let mut generated = vec![cur_tok];
    let dense_decode_start = Instant::now();
    for _step in 1..12 {
        cur_tok = runner.step_token_argmax(cur_tok, &mut st)?;
        generated.push(cur_tok);
    }
    let dense_decode_ms = dense_decode_start.elapsed().as_secs_f64() * 1000.0;
    let decoded = tok.decode(&generated, false)?;
    let ms_per_tok = dense_decode_ms / 11.0;
    eprintln!(
        "[REAL-F32] pp={}tok in {dense_prefill_ms:.1}ms | tg=11tok in {dense_decode_ms:.1}ms ({ms_per_tok:.1} ms/tok = {:.2} tok/s) | text={decoded:?}",
        prompt_ids.len(),
        1000.0 / ms_per_tok
    );
    if let Some(p) = st.last_profile {
        eprintln!(
            "[REAL-PROF] total_gpu={:.2}ms rec={:.2}ms wait={:.2}ms | attn_proj={:.2} nope_attn={:.2} attn_out={:.2} moe_nvfp4={:.2} moe_kq={:.2} lm_head={:.2}",
            p.total_gpu_ms,
            p.host_record_ms,
            p.host_wait_ms,
            p.attn_proj_ms,
            p.nope_attn_ms,
            p.attn_out_ms,
            p.moe_nvfp4_ms,
            p.moe_kquant_ms,
            p.lm_head_ms
        );
    }
    assert_eq!(
        decoded, expected_prefix,
        "F32 GPU greedy mismatch vs CPU baseline"
    );

    // Verify WHT-KV4 parity and speed on the same resident runner (KV shrinks ~7x: 320 -> 45 MiB).
    drop(st);
    let mut wst = runner.new_wht_kv4_state(test_sparse_policy())?;
    let sparse_prefill_start = Instant::now();
    let mut w_tok = runner.prefill_prompt_argmax(&prompt_ids, &mut wst)?;
    let sparse_prefill_ms = sparse_prefill_start.elapsed().as_secs_f64() * 1000.0;
    let mut w_gen = vec![w_tok];
    let sparse_decode_start = Instant::now();
    for _step in 1..12 {
        w_tok = runner.step_token_argmax(w_tok, &mut wst)?;
        w_gen.push(w_tok);
    }
    let sparse_decode_ms = sparse_decode_start.elapsed().as_secs_f64() * 1000.0;
    let w_decoded = tok.decode(&w_gen, false)?;
    eprintln!(
        "[REAL-WHTKV4] kv={:.1}MiB | pp={}tok in {sparse_prefill_ms:.1}ms | tg=11tok in {sparse_decode_ms:.1}ms ({:.1} ms/tok = {:.2} tok/s) | text={w_decoded:?}",
        bytes_to_mib_f64(wst.kv_bytes_allocated()),
        prompt_ids.len(),
        sparse_decode_ms / 11.0,
        11_000.0 / sparse_decode_ms,
    );
    assert!(
        w_decoded.starts_with(" Paris.\n\nA. Noun"),
        "WHT-KV4 GPU greedy drifted unexpectedly: {w_decoded:?}"
    );
    Ok(())
}
