//! Unit tests for `StrataLoopAdapter`: `v3` `sushi_compat` vs `v4` `mlx` (`delta_rms_match`),
//! `HCWorkspaceEntry`, `HCCrossPassMixer`, `LoopCD-Hidden`, zero-rank `LoRA` auto-skip, and
//! end-to-end synthetic `StrataModel` multi-pass isolated recurrent state & prefill/decode parity.

use std::collections::BTreeMap;

use flm_common::{DType, Result, Shape};
use flm_quant::convert::f32_to_bf16_bits;
use flm_safetensors::{DeclaredTensor, SafeTensorsWriter};

use super::*;
use crate::strata::{
    StrataExpertFormat, StrataModel, StrataModelOpenOptions, SyntheticStrataOptions,
    build_synthetic_strata_byte_sources,
};

struct StEntry {
    name: String,
    dtype: DType,
    shape: Shape,
    bytes: Vec<u8>,
}

fn encode_safetensors(entries: &[StEntry]) -> Result<Vec<u8>> {
    let mut decls = Vec::with_capacity(entries.len());
    for e in entries {
        decls.push(DeclaredTensor::new(e.name.clone(), e.dtype, e.shape)?);
    }
    let mut writer = SafeTensorsWriter::new(Vec::new(), decls, BTreeMap::new())?;
    for e in entries {
        writer.write_tensor(&e.name, &e.bytes)?;
    }
    let (bytes, receipt) = writer.finish_into_inner()?;
    assert_eq!(receipt.tensor_offsets.len(), entries.len());
    Ok(bytes)
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn f32_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
    }
    out
}

fn build_synthetic_loop_adapter_bytes(
    manifest: &LoopAdapterManifest,
    rank: usize,
    include_tanh_keys: bool,
    include_zero_lora: bool,
    seed: u16,
) -> Result<Vec<u8>> {
    let hc = manifest.hc_count;
    let h = manifest.hidden_size;
    let hcd = manifest.hc_dim();
    let mut entries: Vec<StEntry> = Vec::new();
    let mut push_t = |name: String, dtype: DType, shape: Shape, bytes: Vec<u8>| {
        entries.push(StEntry {
            name,
            dtype,
            shape,
            bytes,
        });
    };

    let gen_vec = |len: usize, tag: u16, amp: f32| -> Vec<f32> {
        let offset = usize::from(tag).saturating_add(usize::from(seed));
        (0..len)
            .map(|i| {
                let phase = match u16::try_from((i + offset) % 997) {
                    Ok(v) => f32::from(v),
                    Err(_e) => 0.0,
                };
                (phase * 0.137).sin() * amp
            })
            .collect()
    };

    let ones_hc = vec![1.0_f32; hcd];
    push_t(
        "workspace_entry.norm_a.weight".to_owned(),
        DType::F32,
        Shape::from([hc, h]),
        f32_to_le_bytes(&ones_hc),
    );
    push_t(
        "workspace_entry.norm_s.weight".to_owned(),
        DType::F32,
        Shape::from([hc, h]),
        f32_to_le_bytes(&ones_hc),
    );
    push_t(
        "workspace_entry.entry_a_t".to_owned(),
        DType::BF16,
        Shape::from([hcd * 2, rank]),
        f32_to_bf16_le_bytes(&gen_vec(hcd * 2 * rank, 11, 0.05)),
    );
    push_t(
        "workspace_entry.entry_b_t".to_owned(),
        DType::BF16,
        Shape::from([rank, hcd]),
        f32_to_bf16_le_bytes(&gen_vec(rank * hcd, 23, 0.05)),
    );

    let passes = manifest
        .max_trained_passes
        .unwrap_or(manifest.num_passes)
        .min(manifest.num_passes);
    for p in 1..passes {
        let p_u16 = u16::try_from(p).map_err(|e| Error::InvalidShape(e.to_string()))?;
        let gs = gen_vec(hcd, 31 + p_u16 * 7, 0.15);
        let gm_raw = gen_vec(hcd, 47 + p_u16 * 11, 0.2);
        let gm_tanh: Vec<f32> = gm_raw.iter().map(|&v| v.tanh()).collect();
        push_t(
            format!("pass.{p}.workspace_entry.gs_tanh"),
            DType::F32,
            Shape::from([hc, h]),
            f32_to_le_bytes(&gs),
        );
        let gm_for_raw_key = if manifest.sushi_compat && manifest.delta_rms_match {
            &gm_tanh
        } else {
            &gm_raw
        };
        push_t(
            format!("pass.{p}.workspace_entry.gm"),
            DType::F32,
            Shape::from([hc, h]),
            f32_to_le_bytes(gm_for_raw_key),
        );
        if include_tanh_keys {
            push_t(
                format!("pass.{p}.workspace_entry.gm_tanh"),
                DType::F32,
                Shape::from([hc, h]),
                f32_to_le_bytes(&gm_tanh),
            );
        }
    }

    for &l in &manifest.mixer_layers {
        let l_u16 = u16::try_from(l).map_err(|e| Error::InvalidShape(e.to_string()))?;
        push_t(
            format!("mixer.{l}.norm.weight"),
            DType::F32,
            Shape::from([hc, h]),
            f32_to_le_bytes(&ones_hc),
        );
        push_t(
            format!("mixer.{l}.mix_a_t"),
            DType::BF16,
            Shape::from([hcd, rank]),
            f32_to_bf16_le_bytes(&gen_vec(hcd * rank, 61 + l_u16, 0.04)),
        );
        push_t(
            format!("mixer.{l}.mix_b_t"),
            DType::BF16,
            Shape::from([rank, hcd]),
            f32_to_bf16_le_bytes(&gen_vec(rank * hcd, 73 + l_u16, 0.04)),
        );
        for p in 1..passes {
            let p_u16 = u16::try_from(p).map_err(|e| Error::InvalidShape(e.to_string()))?;
            let gam_raw = gen_vec(hcd, 89 + l_u16 + p_u16 * 5, 0.12);
            let gam_tanh: Vec<f32> = gam_raw.iter().map(|&v| v.tanh()).collect();
            let dkap = gen_vec(hcd, 101 + l_u16 + p_u16 * 3, 0.08);
            let opd_raw: Vec<f32> = dkap.iter().map(|&v| 1.0 + v).collect();
            let opd_tanh: Vec<f32> = dkap.iter().map(|&v| 1.0 + v.tanh()).collect();
            let gam_store = if manifest.sushi_compat && manifest.delta_rms_match {
                &gam_tanh
            } else {
                &gam_raw
            };
            let opd_store = if manifest.sushi_compat && manifest.delta_rms_match {
                &opd_tanh
            } else {
                &opd_raw
            };
            push_t(
                format!("pass.{p}.mixer.{l}.gamma"),
                DType::F32,
                Shape::from([hc, h]),
                f32_to_le_bytes(gam_store),
            );
            push_t(
                format!("pass.{p}.mixer.{l}.one_plus_dkappa"),
                DType::F32,
                Shape::from([hc, h]),
                f32_to_le_bytes(opd_store),
            );
            if include_tanh_keys {
                push_t(
                    format!("pass.{p}.mixer.{l}.gamma_tanh"),
                    DType::F32,
                    Shape::from([hc, h]),
                    f32_to_le_bytes(&gam_tanh),
                );
                push_t(
                    format!("pass.{p}.mixer.{l}.one_plus_dkappa_tanh"),
                    DType::F32,
                    Shape::from([hc, h]),
                    f32_to_le_bytes(&opd_tanh),
                );
            }
        }
    }

    if include_zero_lora {
        let z_a = vec![0.0_f32; 4 * h];
        let z_b = vec![0.0_f32; h * 4];
        push_t(
            "coda.3.lora_a".to_owned(),
            DType::F32,
            Shape::from([4, h]),
            f32_to_le_bytes(&z_a),
        );
        push_t(
            "coda.3.lora_b".to_owned(),
            DType::F32,
            Shape::from([h, 4]),
            f32_to_le_bytes(&z_b),
        );
    }

    encode_safetensors(&entries)
}

#[test]
fn sushi_compat_and_mlx_v4_formats_produce_bit_identical_gates_and_skip_zero_loras() -> Result<()> {
    let base_manifest_json = r#"{
        "format": "mlx_serve_looped_qwen4_exp_v1",
        "num_passes": 3,
        "core_start": 1,
        "core_end": 3,
        "hc_count": 4,
        "hidden_size": 64,
        "mixer_layers": [2],
        "mixer_source": "core_exit",
        "s_hat_mode": "rms_match",
        "delta_rms_match": true,
        "sushi_compat": false,
        "strip_zero_loras": true,
        "max_trained_passes": 3,
        "coda_lora_layers": 0,
        "gate_lora_rank": 16,
        "coda_gate_lora_rank": 0,
        "loop_cd_omega": 0.25,
        "loop_cd_ref": "first",
        "loop_cd_rms_mode": "per_stream",
        "loop_cd_rms_match": true
    }"#;
    let m_mlx = LoopAdapterManifest::from_json_str(base_manifest_json)?;
    let mut m_sushi = m_mlx.clone();
    m_sushi.sushi_compat = true;

    let bytes_mlx = build_synthetic_loop_adapter_bytes(&m_mlx, 8, true, true, 7)?;
    let bytes_sushi = build_synthetic_loop_adapter_bytes(&m_sushi, 8, false, true, 7)?;

    let ad_mlx = StrataLoopAdapter::from_safetensors_bytes(m_mlx, &bytes_mlx)?;
    let ad_sushi = StrataLoopAdapter::from_safetensors_bytes(m_sushi, &bytes_sushi)?;

    // Zero-weight LoRA pair must be automatically skipped with 0 active pairs!
    assert_eq!(ad_mlx.active_lora_count(), 0);
    assert_eq!(ad_sushi.active_lora_count(), 0);

    // Effective folded sushi gates must match v4 explicit *_tanh gates bit-for-bit!
    assert_eq!(
        ad_mlx.workspace_entry.pass_gates,
        ad_sushi.workspace_entry.pass_gates
    );
    assert_eq!(
        ad_mlx.mixer_for_layer(2).expect("layer 2 mixer").pass_gates,
        ad_sushi
            .mixer_for_layer(2)
            .expect("layer 2 mixer")
            .pass_gates
    );
    Ok(())
}

#[test]
fn strata_model_with_loop_adapter_isolates_per_pass_states_and_matches_prefill_vs_decode()
-> Result<()> {
    let sources = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 207,
        nvfp4_ple: false,
    })?;
    let mut profile = flm_common::policy::DeviceProfile::default();
    profile.memory.total_ram_bytes = 2 << 30;
    profile.memory.available_budget_bytes = 1 << 30;
    let open_opts = StrataModelOpenOptions {
        device_profile: profile,
        requested_context_len: 128,
        explicit_memory_budget_bytes: Some(512 << 20),
        ..StrataModelOpenOptions::default()
    };
    let base_model = StrataModel::from_byte_sources(sources.clone(), open_opts.clone())?;
    let looped_model = StrataModel::from_byte_sources(sources, open_opts)?;

    let manifest = LoopAdapterManifest {
        format: "mlx_serve_looped_qwen4_exp_v1".to_owned(),
        source_ckpt: None,
        source_schema: None,
        sha256: None,
        num_passes: 3,
        core_start: 1,
        core_end: 3,
        hc_count: 4,
        hidden_size: 64,
        mixer_layers: vec![2],
        mixer_source: MixerSource::CoreExit,
        s_hat_mode: SHatMode::RmsMatch,
        delta_rms_match: true,
        sushi_compat: false,
        strip_zero_loras: true,
        max_trained_passes: Some(3),
        coda_lora_layers: 0,
        gate_lora_rank: 0,
        coda_gate_lora_rank: 0,
        loop_cd_omega: 0.2,
        loop_cd_ref: LoopCdRef::First,
        loop_cd_rms_mode: LoopCdRmsMode::PerStream,
        loop_cd_rms_match: true,
        has_dflash_bridges: false,
        dtype: Some("bfloat16".to_owned()),
        tensor_count: None,
        activation: LoopAdapterActivation::Silu,
    };
    let st_bytes = build_synthetic_loop_adapter_bytes(&manifest, 8, true, false, 42)?;
    let adapter = StrataLoopAdapter::from_safetensors_bytes(manifest, &st_bytes)?;
    looped_model.attach_loop_adapter(adapter)?;

    let vocab = looped_model.geometry().n_vocab;
    let prompt = [3u32, 7, 11];

    // 1. Batched prefill with LoopAdapter vs token-by-token decode with LoopAdapter must match.
    let mut st_prefill = looped_model.new_session_state()?;
    let mut ls_prefill = looped_model
        .new_loop_session_state()
        .expect("loop state allocated");
    let mut logits_prefill = vec![0.0_f32; vocab];
    looped_model.prefill_tokens_with_loop_state(
        &mut st_prefill,
        &mut ls_prefill,
        &prompt,
        &mut logits_prefill,
        None,
    )?;

    let mut st_decode = looped_model.new_session_state()?;
    let mut ls_decode = looped_model
        .new_loop_session_state()
        .expect("loop state allocated");
    let mut logits_decode = vec![0.0_f32; vocab];
    for &tok in &prompt {
        looped_model.decode_token_with_loop_state(
            &mut st_decode,
            &mut ls_decode,
            tok,
            &mut logits_decode,
            None,
        )?;
    }

    let max_pd_err = logits_prefill
        .iter()
        .zip(logits_decode.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_pd_err < 1e-3,
        "looped Strata prefill vs decode drift: {max_pd_err}"
    );

    // 2. Verify pass-0 vs pass-1 vs pass-2 GDN recurrent states are strictly isolated and distinct!
    assert_eq!(ls_decode.extra_pass_count(), 2);
    let pass0_gdn = &st_decode.gdn_layers[1].state;
    let pass1_gdn = &ls_decode.extra_passes[0].gdn_slots[0].1.state;
    let pass2_gdn = &ls_decode.extra_passes[1].gdn_slots[0].1.state;
    let diff_01 = pass0_gdn
        .iter()
        .zip(pass1_gdn.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    let diff_12 = pass1_gdn
        .iter()
        .zip(pass2_gdn.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        diff_01 > 1e-5,
        "pass 0 and pass 1 GDN states collapsed ({diff_01})"
    );
    assert!(
        diff_12 > 1e-5,
        "pass 1 and pass 2 GDN states collapsed ({diff_12})"
    );

    // 3. Verify looped logits genuinely diverge from unlooped base model logits.
    let mut st_base = base_model.new_session_state()?;
    let mut logits_base = vec![0.0_f32; vocab];
    base_model.prefill_tokens(&mut st_base, &prompt, &mut logits_base, None)?;
    let diff_base = logits_prefill
        .iter()
        .zip(logits_base.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(diff_base > 1e-3, "loop adapter had no effect ({diff_base})");
    Ok(())
}

fn poll_ready_future<F: Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, Waker};
    let mut pinned = std::pin::pin!(fut);
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    match pinned.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => {
            panic!("expected StrataSession async call to resolve synchronously on CPU")
        }
    }
}

fn default_test_manifest() -> LoopAdapterManifest {
    LoopAdapterManifest {
        format: "mlx_serve_looped_qwen4_exp_v1".to_owned(),
        source_ckpt: None,
        source_schema: None,
        sha256: None,
        num_passes: 3,
        core_start: 1,
        core_end: 3,
        hc_count: 4,
        hidden_size: 64,
        mixer_layers: vec![2],
        mixer_source: MixerSource::CoreExit,
        s_hat_mode: SHatMode::RmsMatch,
        delta_rms_match: true,
        sushi_compat: false,
        strip_zero_loras: true,
        max_trained_passes: Some(3),
        coda_lora_layers: 1,
        gate_lora_rank: 4,
        coda_gate_lora_rank: 4,
        loop_cd_omega: 0.2,
        loop_cd_ref: LoopCdRef::First,
        loop_cd_rms_mode: LoopCdRmsMode::PerStream,
        loop_cd_rms_match: true,
        has_dflash_bridges: false,
        dtype: Some("bfloat16".to_owned()),
        tensor_count: None,
        activation: LoopAdapterActivation::Silu,
    }
}

#[test]
fn strata_session_async_prefill_and_decode_route_through_loop_adapter() -> Result<()> {
    let sources = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 208,
        nvfp4_ple: false,
    })?;
    let mut profile = flm_common::policy::DeviceProfile::default();
    profile.memory.total_ram_bytes = 2 << 30;
    profile.memory.available_budget_bytes = 1 << 30;
    let load_opts = crate::strata::session::StrataLoadOptions {
        device_profile: Some(profile),
        max_context_len: 128,
        memory_budget_bytes: Some(512 << 20),
        ..crate::strata::session::StrataLoadOptions::default()
    };
    let manifest = default_test_manifest();
    let st_bytes = build_synthetic_loop_adapter_bytes(&manifest, 8, true, false, 77)?;
    let adapter = StrataLoopAdapter::from_safetensors_bytes(manifest, &st_bytes)?;

    let looped_engine = crate::strata::session::StrataEngine::from_byte_sources(
        sources.clone(),
        load_opts.clone(),
    )?;
    looped_engine.model().attach_loop_adapter(adapter)?;
    let base_engine = crate::strata::session::StrataEngine::from_byte_sources(sources, load_opts)?;

    let mut sync_sess = looped_engine.new_session()?;
    let mut async_sess = looped_engine.new_session()?;
    let mut base_async_sess = base_engine.new_session()?;

    let prompt = [2u32, 5, 9];
    let sync_pf = sync_sess.prefill(&prompt)?.to_vec();
    let async_pf = poll_ready_future(async_sess.prefill_async(&prompt))?.to_vec();
    let base_pf = poll_ready_future(base_async_sess.prefill_async(&prompt))?.to_vec();

    let pf_diff = sync_pf
        .iter()
        .zip(async_pf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        pf_diff < 1e-6,
        "prefill_async drifted from looped prefill: {pf_diff}"
    );
    let pf_vs_base = async_pf
        .iter()
        .zip(base_pf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        pf_vs_base > 1e-3,
        "prefill_async silently bypassed loop adapter ({pf_vs_base})"
    );

    let sync_dec = sync_sess.decode_step(4)?.to_vec();
    let async_dec = poll_ready_future(async_sess.decode_step_async(4))?.to_vec();
    let base_dec = poll_ready_future(base_async_sess.decode_step_async(4))?.to_vec();
    let dec_diff = sync_dec
        .iter()
        .zip(async_dec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        dec_diff < 1e-6,
        "decode_step_async drifted from looped decode_step: {dec_diff}"
    );
    let dec_vs_base = async_dec
        .iter()
        .zip(base_dec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        dec_vs_base > 1e-3,
        "decode_step_async silently bypassed loop adapter ({dec_vs_base})"
    );
    Ok(())
}

fn eval_looped_prefill_and_decode(
    model: &StrataModel,
    prompt: &[u32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    let vocab = model.geometry().n_vocab;
    let mut logits_pf = vec![0.0_f32; vocab];
    let mut st_pf = model.new_session_state()?;
    let mut ls_pf = model
        .new_loop_session_state()
        .ok_or_else(|| Error::Config("missing loop state".to_owned()))?;
    model.prefill_tokens_with_loop_state(&mut st_pf, &mut ls_pf, prompt, &mut logits_pf, None)?;
    let mut logits_dec = vec![0.0_f32; vocab];
    let mut st_dec = model.new_session_state()?;
    let mut ls_dec = model
        .new_loop_session_state()
        .ok_or_else(|| Error::Config("missing loop state".to_owned()))?;
    for &tok in prompt {
        model.decode_token_with_loop_state(&mut st_dec, &mut ls_dec, tok, &mut logits_dec, None)?;
    }
    Ok((logits_pf, logits_dec))
}

#[test]
fn active_non_zero_loras_alter_looped_logits_while_zero_rank_loras_skip() -> Result<()> {
    let sources = build_synthetic_strata_byte_sources(SyntheticStrataOptions {
        expert_format: StrataExpertFormat::Q3kIq4Nl,
        seed: 209,
        nvfp4_ple: false,
    })?;
    let mut profile = flm_common::policy::DeviceProfile::default();
    profile.memory.total_ram_bytes = 2 << 30;
    profile.memory.available_budget_bytes = 1 << 30;
    let open_opts = StrataModelOpenOptions {
        device_profile: profile,
        requested_context_len: 128,
        explicit_memory_budget_bytes: Some(512 << 20),
        ..StrataModelOpenOptions::default()
    };
    let manifest = default_test_manifest();
    let (h, hcd, rank) = (manifest.hidden_size, manifest.hc_dim(), 4usize);
    let st_base = build_synthetic_loop_adapter_bytes(&manifest, 8, true, true, 55)?;
    let ad_no_lora = StrataLoopAdapter::from_safetensors_bytes(manifest.clone(), &st_base)?;
    assert_eq!(ad_no_lora.active_lora_count(), 0);

    let mut ad_with_lora = ad_no_lora.clone();
    let coda_pair = OptionalLoraPair::build_or_skip(
        LowRankMatrix::from_row_major(rank, h, vec![0.15_f32; rank * h])?,
        LowRankMatrix::from_row_major(h, rank, vec![0.25_f32; h * rank])?,
        0.5,
    )?
    .expect("non-zero coda LoRA retained");
    ad_with_lora
        .active_loras
        .insert("coda.3".to_owned(), coda_pair);
    let core_pair = OptionalLoraPair::build_or_skip(
        LowRankMatrix::from_row_major(rank, hcd, vec![0.05_f32; rank * hcd])?,
        LowRankMatrix::from_row_major(hcd, rank, vec![-0.1_f32; hcd * rank])?,
        0.25,
    )?
    .expect("non-zero pass-1 core LoRA retained");
    ad_with_lora
        .active_loras
        .insert("pass.1.core.2".to_owned(), core_pair);
    assert_eq!(ad_with_lora.active_lora_count(), 2);

    let m_no_lora = StrataModel::from_byte_sources(sources.clone(), open_opts.clone())?
        .with_loop_adapter(ad_no_lora)?;
    let m_with_lora =
        StrataModel::from_byte_sources(sources, open_opts)?.with_loop_adapter(ad_with_lora)?;

    let prompt = [1u32, 4, 8];
    let (logits_plain, _) = eval_looped_prefill_and_decode(&m_no_lora, &prompt)?;
    let (logits_lora_pf, logits_lora_dec) = eval_looped_prefill_and_decode(&m_with_lora, &prompt)?;

    let delta = logits_plain
        .iter()
        .zip(logits_lora_pf.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(delta > 1e-3, "non-zero active_loras delta={delta}");
    let pf_vs_dec = logits_lora_pf
        .iter()
        .zip(logits_lora_dec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(pf_vs_dec < 1e-3, "active_loras pf/dec drift={pf_vs_dec}");

    let mut bad_adapter = StrataLoopAdapter::from_safetensors_bytes(manifest, &st_base)?;
    let bad_pair = OptionalLoraPair::build_or_skip(
        LowRankMatrix::from_row_major(2, h, vec![0.1_f32; 2 * h])?,
        LowRankMatrix::from_row_major(h, 2, vec![0.1_f32; h * 2])?,
        1.0,
    )?
    .expect("non-zero pair");
    bad_adapter
        .active_loras
        .insert("coda.99".to_owned(), bad_pair);
    let bad_attach = m_with_lora.attach_loop_adapter(bad_adapter);
    assert!(matches!(bad_attach, Err(Error::InvalidShape(_))));
    Ok(())
}
