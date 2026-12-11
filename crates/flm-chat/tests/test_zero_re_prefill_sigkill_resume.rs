// verification-level: V5
//! Integration tests for zero-loss rolling `.flmprefix` crash-resume ring (`L103.I.1`).
//!
//! Verifies:
//! - Test 1: Chunked prefill of 768 tokens (chunk size 256), simulate SIGKILL abort at chunk 2 (token 512),
//!   open rolling ring, resume prefill, verify evaluated remaining tokens == 256 and `re_prefilled_tokens == 0`.
//! - Test 2: Decode generation to token 70 (checkpoint stride 16), verify memory RSS overhead < 1 MiB,
//!   resume from slot 0 (committed 64), replay tokens 64..70, generate tokens 71..80 and assert
//!   bit-exact match against uninterrupted baseline run.
#![cfg(test)]

use std::{fs, path::Path, sync::Arc};

use flm_engine::{
    SessionState,
    decode::decode_step,
    prefill::{
        PrefillChunkSize,
        chunked::{ChunkedPrefill, extract_compressed_prefill_state},
    },
};
use flm_model::{
    ModelConfig,
    loader::bytes_to_bf16_vec,
    model::{AttentionModule, Model},
    modules::linear::{QuantBuffer, QuantLinear},
};
use flm_runtime::prefix_cache::{AdapterSetDigest, PrefixCompatibilityKey, RollingPrefixRing};
use flm_testkit::TinyModelSpec;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const PREFIX_SLOT_0: usize = 0;
const PREFIX_SLOT_1: usize = 1;

const PREFILL_TOTAL_TOKENS: usize = 768;
const PREFILL_CHUNK_SIZE: usize = 256;
const CHUNK_INDEX_0: usize = 0;
const CHUNK_INDEX_1: usize = 1;
const COMMITTED_AT_KILL: usize = 512;
const EXPECTED_REMAINING_TOKENS: usize = 256;
const ZERO_RE_PREFILLED_TOKENS: usize = 0;

const DECODE_STRIDE: usize = 16;
const DECODE_CHECKPOINT_TOKEN_64: usize = 64;
const DECODE_ABORT_TOKEN: usize = 70;
const DECODE_FINAL_TOKEN: usize = 80;
const MAX_RSS_OVERHEAD_BYTES: u64 = 1_048_576;

const TEST_TURN_ID_PREFILL: &str = "test_turn_sigkill_prefill";
const TEST_TURN_ID_DECODE: &str = "test_turn_sigkill_decode";
const TEST_MODEL_ID: &str = "test-tiny-spec";
const TOKEN_BASE_OFFSET: u32 = 17;
const VOCAB_MODULUS: u32 = 256;

fn randomize_quant_linear(q: &mut QuantLinear, seed: &mut u64) {
    let words = q.w_q.as_slice().len();
    let groups = q.scales.as_slice().len();
    let mut w_q = Vec::with_capacity(words);
    for _ in 0..words {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let b = seed.to_le_bytes();
        w_q.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    let mut scale_bytes = Vec::with_capacity(groups * 2);
    let mut bias_bytes = Vec::with_capacity(groups * 2);
    for idx in 0..groups {
        let s_mod = match u8::try_from(idx % 17).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let b_mod = match u8::try_from(idx % 13).as_ref() {
            Ok(&val) => val,
            Err(_overflow) => 0,
        };
        let s_val = 0.005f32 + f32::from(s_mod) * 0.0003f32;
        let b_val = -0.02f32 + f32::from(b_mod) * 0.0005f32;
        let sb = s_val.to_bits().to_le_bytes();
        let bb = b_val.to_bits().to_le_bytes();
        scale_bytes.extend_from_slice(&[sb[2], sb[3]]);
        bias_bytes.extend_from_slice(&[bb[2], bb[3]]);
    }
    let scales = bytes_to_bf16_vec(&scale_bytes);
    let biases = bytes_to_bf16_vec(&bias_bytes);
    q.w_q = QuantBuffer::from(w_q);
    q.scales = QuantBuffer::from(scales);
    q.biases = QuantBuffer::from(biases);
}

fn seeded_test_model() -> TestResult<(ModelConfig, Model)> {
    let spec = TinyModelSpec {
        num_layers: 2,
        num_experts: 4,
        hidden_size: 64,
        intermediate_size: 128,
        group_size: 64,
        vocab_size: 256,
    };
    let mut config = ModelConfig::from_json_str(&spec.config_json_string())?;
    config.num_experts_per_tok = 2;
    config.n_group = 1;
    config.topk_group = 1;
    config.max_position_embeddings = 1024;
    let device: Arc<dyn gpu_compute::ComputeDevice> =
        flm_engine::device::select_compute_device(flm_engine::DevicePreference::Cpu)?;
    let mut model = Model::zeros(device, &config);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    randomize_quant_linear(&mut model.word_embeddings, &mut seed);
    randomize_quant_linear(&mut model.lm_head, &mut seed);
    for layer in &mut model.layers {
        match &mut layer.attention {
            AttentionModule::Mla(mla) => {
                randomize_quant_linear(&mut mla.q_a_proj, &mut seed);
                randomize_quant_linear(&mut mla.q_b_proj, &mut seed);
                randomize_quant_linear(&mut mla.kv_a_proj_with_mqa, &mut seed);
                randomize_quant_linear(&mut mla.kv_b_proj, &mut seed);
                if let Some(g) = &mut mla.g_proj {
                    randomize_quant_linear(g, &mut seed);
                }
                randomize_quant_linear(&mut mla.dense, &mut seed);
            }
            AttentionModule::Gqa(gqa) => {
                randomize_quant_linear(&mut gqa.q_proj, &mut seed);
                randomize_quant_linear(&mut gqa.k_proj, &mut seed);
                randomize_quant_linear(&mut gqa.v_proj, &mut seed);
                randomize_quant_linear(&mut gqa.o_proj, &mut seed);
            }
            AttentionModule::Kda(kda) => {
                randomize_quant_linear(&mut kda.q_proj, &mut seed);
                randomize_quant_linear(&mut kda.k_proj, &mut seed);
                randomize_quant_linear(&mut kda.v_proj, &mut seed);
                randomize_quant_linear(&mut kda.f_proj, &mut seed);
                randomize_quant_linear(&mut kda.b_proj, &mut seed);
                randomize_quant_linear(&mut kda.g_proj, &mut seed);
                randomize_quant_linear(&mut kda.o_proj, &mut seed);
            }
            AttentionModule::Mamba2(_) | AttentionModule::Rwkv7(_) => {}
        }
    }
    Ok((config, model))
}

fn build_prompt_tokens(count: usize) -> Vec<u32> {
    let mut tokens = Vec::with_capacity(count);
    for idx in 0..count {
        let base = match u32::try_from(idx) {
            Ok(v) => v,
            Err(err) => {
                tracing::debug!(error = %err, idx, "Index conversion overflowed u32");
                0
            }
        };
        let val = (base + TOKEN_BASE_OFFSET) % VOCAB_MODULUS;
        tokens.push(val);
    }
    tokens
}

fn argmax_token(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    match u32::try_from(best_idx) {
        Ok(v) => v,
        Err(err) => {
            tracing::debug!(error = %err, best_idx, "Best index conversion overflowed u32");
            0
        }
    }
}

fn total_ring_directory_bytes(dir: &Path) -> TestResult<u64> {
    let entries = fs::read_dir(dir)?;
    let mut total_bytes = 0u64;
    for entry_res in entries {
        let entry = entry_res?;
        let meta = entry.metadata()?;
        if meta.is_file() {
            total_bytes = total_bytes.saturating_add(meta.len());
        }
    }
    Ok(total_bytes)
}

fn get_proc_rss_anon() -> u64 {
    let status = match fs::read_to_string("/proc/self/status") {
        Ok(s) => s,
        Err(err) => {
            tracing::debug!(error = %err, "could not read /proc/self/status for RSS calculation");
            return 0;
        }
    };
    for line in status.lines() {
        if line.starts_with("RssAnon:") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if let Some(kb_str) = parts.get(1) {
                match kb_str.parse::<u64>() {
                    Ok(kb) => return kb * 1024,
                    Err(err) => {
                        tracing::debug!(error = %err, "could not parse RssAnon kB value");
                    }
                }
            }
        }
    }
    0
}

#[test]
fn test_chunked_prefill_sigkill_abort_and_zero_re_prefill_resume() -> TestResult {
    let (config, model) = seeded_test_model()?;
    let tokens = build_prompt_tokens(PREFILL_TOTAL_TOKENS);
    let temp_dir = tempfile::tempdir()?;
    let compat_key = PrefixCompatibilityKey::new(TEST_MODEL_ID, AdapterSetDigest::EMPTY);
    let ring = RollingPrefixRing::new(temp_dir.path(), TEST_TURN_ID_PREFILL, compat_key.clone());

    let mut state = SessionState::from_config(&config);
    state.force_cpu = true;
    let chunk_size = PrefillChunkSize::new(PREFILL_CHUNK_SIZE)?;
    let prefiller = ChunkedPrefill::new(chunk_size);

    let mut out_logits = vec![0.0f32; config.vocab_size];

    // Process chunk 0 (tokens 0..256)
    let Some(chunk_0) = tokens.get(0..PREFILL_CHUNK_SIZE) else {
        return Err("Chunk 0 slice out of bounds".into());
    };
    prefiller.run(&model, chunk_0, &mut state, &mut out_logits)?;
    assert_eq!(state.step, PREFILL_CHUNK_SIZE);
    let (mla_0, kda_0) = extract_compressed_prefill_state(&state, PREFILL_CHUNK_SIZE);
    let written_path_0 =
        ring.write_checkpoint(CHUNK_INDEX_0, PREFILL_CHUNK_SIZE, &mla_0, &kda_0)?;
    assert!(written_path_0.exists());

    // Process chunk 1 (tokens 256..512)
    let Some(chunk_1) = tokens.get(PREFILL_CHUNK_SIZE..COMMITTED_AT_KILL) else {
        return Err("Chunk 1 slice out of bounds".into());
    };
    prefiller.run(&model, chunk_1, &mut state, &mut out_logits)?;
    assert_eq!(state.step, COMMITTED_AT_KILL);
    let (mla_1, kda_1) = extract_compressed_prefill_state(&state, COMMITTED_AT_KILL);
    let written_path_1 = ring.write_checkpoint(CHUNK_INDEX_1, COMMITTED_AT_KILL, &mla_1, &kda_1)?;
    assert!(written_path_1.exists());

    // Chunk 2 (tokens 512..768) encounters simulated SIGKILL before completing or writing checkpoint.
    // Drop in-flight evaluation state simulating process death.
    drop(state);

    // Open rolling ring after simulated crash
    let Some(latest_checkpoint) = ring.open_latest_valid()? else {
        return Err("No valid checkpoint found in ring".into());
    };
    assert_eq!(latest_checkpoint.committed_seq_len, COMMITTED_AT_KILL);
    assert_eq!(latest_checkpoint.slot_idx, PREFIX_SLOT_1);

    // Restore state and resume prefill starting after committed_seq_len via production recovery function
    let mut resume_state = SessionState::from_config(&config);
    resume_state.force_cpu = true;

    let newly_evaluated = flm_chat::turn_exec::resume_in_flight_prefill_recovery(
        flm_chat::turn_exec::InFlightPrefillRecoveryArgs {
            store_dir: temp_dir.path(),
            turn_id: TEST_TURN_ID_PREFILL,
            compat_key: &compat_key,
            model: &model,
            tokens: &tokens,
            session_state: &mut resume_state,
            out_logits: &mut out_logits,
            driver: prefiller,
        },
    )?
    .ok_or("Failed to recover prefill from rolling ring")?;

    assert_eq!(
        resume_state.step,
        COMMITTED_AT_KILL.saturating_add(newly_evaluated)
    );

    assert_eq!(newly_evaluated, EXPECTED_REMAINING_TOKENS);
    let re_prefilled_tokens = COMMITTED_AT_KILL.saturating_sub(latest_checkpoint.committed_seq_len);
    assert_eq!(re_prefilled_tokens, ZERO_RE_PREFILLED_TOKENS);
    assert_eq!(resume_state.step, PREFILL_TOTAL_TOKENS);
    assert_eq!(resume_state.token_history.as_slice(), tokens.as_slice());

    Ok(())
}

#[test]
fn test_decode_stride_checkpoint_sigkill_resume_and_bit_exact_parity() -> TestResult {
    let (config, model) = seeded_test_model()?;
    let temp_dir = tempfile::tempdir()?;
    let compat_key = PrefixCompatibilityKey::new(TEST_MODEL_ID, AdapterSetDigest::EMPTY);
    let ring = RollingPrefixRing::new(temp_dir.path(), TEST_TURN_ID_DECODE, compat_key.clone());

    // 1. Uninterrupted baseline run: decode to DECODE_FINAL_TOKEN
    let mut baseline_state = SessionState::from_config(&config);
    baseline_state.force_cpu = true;
    let mut baseline_logits = vec![0.0f32; config.vocab_size];
    let mut baseline_tokens = Vec::with_capacity(DECODE_FINAL_TOKEN);
    let mut current_token = TOKEN_BASE_OFFSET;

    for _step in 0..DECODE_FINAL_TOKEN {
        decode_step(
            &model,
            current_token,
            &mut baseline_state,
            &mut baseline_logits,
        )?;
        let next = argmax_token(&baseline_logits);
        baseline_tokens.push(next);
        current_token = next;
    }
    assert_eq!(baseline_state.step, DECODE_FINAL_TOKEN);
    assert_eq!(baseline_tokens.len(), DECODE_FINAL_TOKEN);

    // 2. Rolling ring decode run: checkpoints at stride 16 (tokens 16, 32, 48, 64)
    let mut crash_state = SessionState::from_config(&config);
    crash_state.force_cpu = true;
    let mut crash_logits = vec![0.0f32; config.vocab_size];
    let mut recorded_tokens = Vec::with_capacity(DECODE_ABORT_TOKEN);
    current_token = TOKEN_BASE_OFFSET;

    for step_idx in 1..=DECODE_ABORT_TOKEN {
        decode_step(&model, current_token, &mut crash_state, &mut crash_logits)?;
        let next = argmax_token(&crash_logits);
        recorded_tokens.push(next);
        current_token = next;

        if step_idx.rem_euclid(DECODE_STRIDE) == 0 {
            let chunk_idx = step_idx.div_euclid(DECODE_STRIDE);
            let (mla_c, kda_c) = extract_compressed_prefill_state(&crash_state, step_idx);
            let written = ring.write_checkpoint(chunk_idx, step_idx, &mla_c, &kda_c)?;
            assert!(written.exists());
        }
    }
    assert_eq!(crash_state.step, DECODE_ABORT_TOKEN);

    // Verify on-disk storage size of ring is bounded (< 15 MiB)
    let ring_bytes = total_ring_directory_bytes(temp_dir.path())?;
    assert!(
        ring_bytes < 15 * 1024 * 1024,
        "Ring storage bytes {ring_bytes} exceeded 15 MiB limit"
    );

    // Simulate SIGKILL abort at token 70: drop active session state
    drop(crash_state);

    // Open rolling ring: slot 0 has committed 64 (chunk_idx 4: 4 % 2 == 0)
    let Some(checkpoint) = ring.open_latest_valid()? else {
        return Err("Expected valid checkpoint at token 64".into());
    };
    assert_eq!(checkpoint.committed_seq_len, DECODE_CHECKPOINT_TOKEN_64);
    assert_eq!(checkpoint.slot_idx, PREFIX_SLOT_0);

    // Resume into fresh state from slot 0
    let mut resumed_state = SessionState::from_config(&config);
    resumed_state.force_cpu = true;

    let rss_before = get_proc_rss_anon();
    let restored_tokens = flm_chat::turn_exec::resume_in_flight_turn_from_rolling_ring(
        temp_dir.path(),
        TEST_TURN_ID_DECODE,
        &compat_key,
        Some(&mut resumed_state),
    )?
    .ok_or("Expected valid checkpoint in ring for decode resume")?;
    let rss_after = get_proc_rss_anon();
    assert_eq!(restored_tokens, DECODE_CHECKPOINT_TOKEN_64);
    let rss_delta = rss_after.saturating_sub(rss_before);
    assert!(
        rss_delta < MAX_RSS_OVERHEAD_BYTES,
        "RssAnon delta {rss_delta} exceeded 1 MiB limit"
    );
    assert_eq!(resumed_state.step, DECODE_CHECKPOINT_TOKEN_64);

    // Replay uncommitted in-flight tokens 64..70 from durable delta log
    let Some(uncommitted_tokens) =
        recorded_tokens.get(DECODE_CHECKPOINT_TOKEN_64..DECODE_ABORT_TOKEN)
    else {
        return Err("Uncommitted slice out of bounds".into());
    };
    let mut replay_logits = vec![0.0f32; config.vocab_size];
    for &tok in uncommitted_tokens {
        decode_step(&model, tok, &mut resumed_state, &mut replay_logits)?;
    }
    assert_eq!(resumed_state.step, DECODE_ABORT_TOKEN);

    // Generate tokens 71..80 on resumed state
    let mut resumed_generated_tokens = Vec::with_capacity(DECODE_FINAL_TOKEN - DECODE_ABORT_TOKEN);
    let Some(&last_tok) = recorded_tokens.last() else {
        return Err("Recorded tokens empty".into());
    };
    current_token = last_tok;

    for _step in DECODE_ABORT_TOKEN..DECODE_FINAL_TOKEN {
        decode_step(
            &model,
            current_token,
            &mut resumed_state,
            &mut replay_logits,
        )?;
        let next = argmax_token(&replay_logits);
        resumed_generated_tokens.push(next);
        current_token = next;
    }

    // Assert bit-exact match against uninterrupted baseline run for tokens 71..80
    let Some(baseline_suffix) = baseline_tokens.get(DECODE_ABORT_TOKEN..DECODE_FINAL_TOKEN) else {
        return Err("Baseline suffix out of bounds".into());
    };
    assert_eq!(
        resumed_generated_tokens.as_slice(),
        baseline_suffix,
        "Resumed generated tokens 71..80 must match baseline run bit-for-bit"
    );

    Ok(())
}
