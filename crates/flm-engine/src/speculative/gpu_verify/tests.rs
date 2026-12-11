use flm_model::{ModelConfig, loader::make_dummy_model, modules::lora::LoraDelta};

use super::*;

#[test]
fn gpu_single_submit_speculative_verify_applies_lm_head_lora_across_all_draft_rows() {
    const DRAFT_TOKENS: [u32; 3] = [6, 11, 19];
    const SPIKED_TOKEN: usize = 37;
    const TOL: f32 = 1.0e-3;

    let cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("tiny config");
    let gpu_dev = crate::device::select_compute_device(crate::device::DevicePreference::Vulkan)
        .or_else(|vk_err| {
            tracing::debug!(error = %vk_err, "Vulkan unavailable; trying Wgpu");
            crate::device::select_compute_device(crate::device::DevicePreference::Wgpu)
        })
        .expect("select Vulkan/Wgpu device");
    assert!(
        !gpu_dev.as_any().is::<flm_ops::CpuDevice>(),
        "expected Vulkan/Wgpu device"
    );
    let cpu_dev = crate::device::select_compute_device(crate::device::DevicePreference::Cpu)
        .expect("select CPU device");

    let mut gpu_model = make_dummy_model(gpu_dev, &cfg);
    let mut cpu_model = make_dummy_model(cpu_dev, &cfg);
    let d = cfg.hidden_size;
    let v = cfg.vocab_size;
    let down_a = vec![0.25_f32; 4 * d];
    let mut up_b = vec![0.0_f32; v * 4];
    up_b[SPIKED_TOKEN * 4] = 16.0;
    for m in [&mut gpu_model, &mut cpu_model] {
        m.lm_head_lora = Some(
            LoraDelta::new_with_scale("lm_head", d, v, 2.0, down_a.clone(), up_b.clone())
                .expect("lm_head_lora"),
        );
    }

    let mut gpu_sess = SessionState::for_model(&gpu_model);
    let mut cpu_sess = SessionState::for_model(&cpu_model);
    crate::prefill_intermediate_chunk(&gpu_model, &[2, 4], &mut gpu_sess, None)
        .expect("gpu prefill");
    crate::prefill_intermediate_chunk(&cpu_model, &[2, 4], &mut cpu_sess, None)
        .expect("cpu prefill");

    let mut gpu_batch_logits = vec![0.0_f32; DRAFT_TOKENS.len() * v];
    let gpu_start_pos = gpu_sess.step;
    let snaps = forward_batch_all_logits_gpu_into(
        &gpu_model,
        &DRAFT_TOKENS,
        gpu_start_pos,
        &mut gpu_sess,
        &mut gpu_batch_logits,
    )
    .expect("gpu speculative verify");
    assert_eq!(snaps.base_pos, 2);

    let mut cpu_batch_logits = vec![0.0_f32; DRAFT_TOKENS.len() * v];
    cpu_model
        .forward_batch_all_logits(
            &DRAFT_TOKENS,
            &mut cpu_sess.model_state,
            &mut cpu_batch_logits,
        )
        .expect("cpu forward_batch_all_logits");

    for row in 0..DRAFT_TOKENS.len() {
        let gpu_row = &gpu_batch_logits[row * v..(row + 1) * v];
        let cpu_row = &cpu_batch_logits[row * v..(row + 1) * v];
        assert!(
            gpu_row[SPIKED_TOKEN] > gpu_row[0] + 100.0,
            "row {row} must carry lm_head_lora spike on token {SPIKED_TOKEN}: gpu={}, base={}",
            gpu_row[SPIKED_TOKEN],
            gpu_row[0]
        );
        let max_diff = gpu_row
            .iter()
            .zip(cpu_row)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < TOL,
            "row {row} GPU vs CPU speculative lm_head_lora mismatch: max_diff={max_diff}"
        );
    }
}

#[test]
fn truncate_to_clears_fast_logits_cache_and_transient_state() {
    const PROMPT_TOKENS: [u32; 3] = [2, 4, 6];
    const STALE_TOKEN: u32 = 5;
    const REAL_WINNER: u32 = 17;
    const SELECTED_SENTINEL: f32 = 1.0;
    const REAL_WINNER_LOGIT: f32 = 9.5;

    let cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("tiny config");
    let cpu_dev = crate::device::select_compute_device(crate::device::DevicePreference::Cpu)
        .expect("select CPU device");
    let cpu_model = make_dummy_model(cpu_dev, &cfg);
    let mut sess = SessionState::for_model(&cpu_model);

    crate::prefill_intermediate_chunk(&cpu_model, &PROMPT_TOKENS, &mut sess, None)
        .expect("cpu prefill");
    sess.prerouter_staged_step = crate::prerouter_device::PrerouterStagedStep::Staged(sess.step);
    sess.prerecorded_decode_step = Some((sess.step, 1, 2));
    sess.last_sampled_token = Some(STALE_TOKEN);
    let delta = sess.sampling_workspace_owned.fold_history_delta(
        &PROMPT_TOKENS,
        STALE_TOKEN,
        sess.history_epoch,
        cfg.vocab_size,
        cfg.vocab_size,
    );
    assert!(!delta.is_empty());
    assert_ne!(sess.sampling_workspace_owned.unique_history.len(), 0);

    let mut logits = vec![0.0_f32; cfg.vocab_size];
    logits[STALE_TOKEN as usize] = SELECTED_SENTINEL;
    logits[REAL_WINNER as usize] = REAL_WINNER_LOGIT;
    crate::sampling::record_fast_gpu_argmax(
        logits.as_ptr() as usize,
        logits.len(),
        STALE_TOKEN,
        SELECTED_SENTINEL.to_bits(),
    );

    sess.truncate_to(0).expect("truncate_to 0");
    assert_eq!(sess.step, 0);
    assert_eq!(
        sess.prerouter_staged_step,
        crate::prerouter_device::PrerouterStagedStep::Unstaged
    );
    assert!(sess.prerecorded_decode_step.is_none());
    assert!(sess.last_sampled_token.is_none());
    assert_eq!(sess.sampling_workspace_owned.unique_history.len(), 0);

    let sampled = sess
        .sample_token_step_with_workspace(
            &mut logits,
            &sess.token_history,
            &crate::sampling::SamplingOptions::greedy(),
            None,
            None,
        )
        .expect("greedy sample after truncate_to");
    assert_eq!(
        sampled, REAL_WINNER,
        "truncate_to must clear stale fast GPU argmax cache so real logits argmax wins"
    );
}

#[test]
fn gpu_truncate_to_clears_stale_fast_logits_ptr() {
    use std::sync::atomic::Ordering;

    const PROMPT_TOKENS: [u32; 2] = [2, 4];
    const DRAFT_TOKENS: [u32; 3] = [6, 11, 19];
    const STALE_LOGITS_PTR: usize = 0x1234_5678;
    const STALE_ARGMAX_IDX: usize = 9;

    let cfg =
        ModelConfig::from_json_str(&flm_testkit::TinyModelSpec::default().config_json_string())
            .expect("tiny config");
    let gpu_dev = crate::device::select_compute_device(crate::device::DevicePreference::Vulkan)
        .or_else(|vk_err| {
            tracing::debug!(error = %vk_err, "Vulkan unavailable; trying Wgpu");
            crate::device::select_compute_device(crate::device::DevicePreference::Wgpu)
        })
        .expect("select Vulkan/Wgpu device");
    let gpu_model = make_dummy_model(gpu_dev, &cfg);
    let mut gpu_sess = SessionState::for_model(&gpu_model);
    crate::prefill_intermediate_chunk(&gpu_model, &PROMPT_TOKENS, &mut gpu_sess, None)
        .expect("gpu prefill");

    let vocab = cfg.vocab_size;
    let mut gpu_batch_logits = vec![0.0_f32; DRAFT_TOKENS.len() * vocab];
    let gpu_start_pos = gpu_sess.step;
    let snaps = forward_batch_all_logits_gpu_into(
        &gpu_model,
        &DRAFT_TOKENS,
        gpu_start_pos,
        &mut gpu_sess,
        &mut gpu_batch_logits,
    )
    .expect("gpu speculative verify");

    let gpu = Arc::clone(gpu_sess.gpu_state.as_ref().expect("gpu_state"));
    gpu.last_fast_logits_ptr
        .store(STALE_LOGITS_PTR, Ordering::Release);
    gpu.last_fast_logits_len.store(vocab, Ordering::Release);
    gpu.last_fast_argmax_idx
        .store(STALE_ARGMAX_IDX, Ordering::Release);
    gpu_sess.prerouter_staged_step =
        crate::prerouter_device::PrerouterStagedStep::Staged(gpu_sess.step);
    gpu_sess.prerecorded_decode_step = Some((gpu_sess.step, 1, 2));
    gpu_sess.last_sampled_token = Some(DRAFT_TOKENS[0]);

    let guard = ActiveGpuSpecSnapshotGuard::install(snaps);
    gpu_sess
        .truncate_to(gpu_start_pos + 1)
        .expect("gpu truncate_to rollback");
    guard.finish();

    assert_eq!(gpu.last_fast_logits_ptr.load(Ordering::Acquire), 0);
    assert_eq!(gpu.last_fast_logits_len.load(Ordering::Acquire), 0);
    assert_eq!(gpu.last_fast_argmax_idx.load(Ordering::Acquire), 0);
    assert_eq!(
        gpu_sess.prerouter_staged_step,
        crate::prerouter_device::PrerouterStagedStep::Unstaged
    );
    assert!(gpu_sess.prerecorded_decode_step.is_none());
    assert!(gpu_sess.last_sampled_token.is_none());
}
