// verification-level: V5
//! Acceptance & `Gate R` verification tests for `L149.C.1`:
//! Remove synthetic `(len * 0.0625 + 0.5)` and `±0.125` MLA/GQA KV padding from
//! [`MultiBranchDecodeGroup::from_shared_prefill_with_role_suffixes`] and
//! [`decode_step_heterogeneous_lockstep`].
#![cfg(test)]
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use flm_engine::{
    Engine,
    decode::{
        HeterogeneousBranchSlot, PositionVectorMode, decode_step,
        decode_step_heterogeneous_lockstep, sync_or_validate_slot_kv_for_lockstep,
    },
    device::create_cpu_device,
};
use flm_model::{model::LayerState, modules::mla::MlaTokenDims};
use flm_runtime::{
    prefix_cache::RadixKvCache,
    worker::slice::{
        EnsembleForkMode, MultiBranchDecodeGroup, run_ensemble_group_in_worker_slice,
        sync_and_validate_prefilled_session_kv,
    },
};

const EXPECTED_FLM_TINY_KV_LORA_RANK: usize = 64;
const EXPECTED_FLM_TINY_QK_ROPE_HEAD_DIM: usize = 16;
const EXPECTED_FLM_TINY_DIMS: MlaTokenDims = MlaTokenDims {
    latent: EXPECTED_FLM_TINY_KV_LORA_RANK,
    rope: EXPECTED_FLM_TINY_QK_ROPE_HEAD_DIM,
};
const ENSEMBLE_BRANCH_COUNT_TWO: usize = 2;
const ENSEMBLE_BRANCH_COUNT_THREE: usize = 3;
const LOCKSTEP_DECODE_STEPS: usize = 6;
const SHORT_CACHE_INITIAL_TOKENS: usize = 2;
const SHORT_CACHE_TARGET_STEP: u32 = 6;
const DEVICE_SYNC_CAPACITY_TOKENS: usize = 32;

fn flm_tiny_dir() -> PathBuf {
    static BAILING_TINY_TMP: std::sync::OnceLock<tempfile::TempDir> = std::sync::OnceLock::new();
    let on_disk = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flm-tiny");
    if std::fs::read_to_string(on_disk.join("config.json"))
        .is_ok_and(|s| s.contains("FlmForCausalLM"))
    {
        return on_disk;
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

fn load_flm_tiny_engine(force_cpu: bool) -> flm_common::Result<Engine> {
    let dir = flm_tiny_dir();
    let device = create_cpu_device();
    let engine = Engine::load(device, &dir)?;
    Ok(engine.with_force_cpu(force_cpu))
}

fn greedy_argmax_token(logits: &[f32], vocab_size: usize) -> u32 {
    let vocab = vocab_size.max(2);
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(1, |(idx, _)| u32::try_from(idx % vocab).unwrap_or(1))
}

fn run_single_branch_reference(
    engine: &Engine,
    shared_tokens: &[u32],
    suffix_tokens: &[u32],
    decode_steps: usize,
) -> flm_common::Result<(Vec<u32>, Vec<f32>)> {
    let mut state = engine.create_session()?;
    let vocab_size = engine.model.config.vocab_size;
    let mut logits = vec![0.0_f32; vocab_size];
    engine.prefill(shared_tokens, &mut state, None, &mut logits)?;
    for &tok in suffix_tokens {
        decode_step(&engine.model, tok, &mut state, &mut logits)?;
    }
    let mut next_tok = greedy_argmax_token(&logits, vocab_size);
    let mut emitted_tokens = Vec::with_capacity(decode_steps + 1);
    emitted_tokens.push(next_tok);
    for _ in 0..decode_steps {
        decode_step(&engine.model, next_tok, &mut state, &mut logits)?;
        next_tok = greedy_argmax_token(&logits, vocab_size);
        emitted_tokens.push(next_tok);
    }
    Ok((emitted_tokens, logits))
}

#[test]
fn test_l149_ensemble_branches_match_single_branch_greedy_tokens_on_flm_tiny()
-> flm_common::Result<()> {
    let engine = load_flm_tiny_engine(true)?;
    assert_eq!(
        engine.model.config.kv_lora_rank,
        EXPECTED_FLM_TINY_KV_LORA_RANK
    );
    assert_eq!(
        engine.model.config.qk_rope_head_dim,
        EXPECTED_FLM_TINY_QK_ROPE_HEAD_DIM
    );

    let shared_tokens: Vec<u32> = vec![3, 7, 11, 19, 23, 31, 41, 53];
    let role_suffixes: Vec<Vec<u32>> = vec![vec![5, 9, 13], vec![6, 14, 22, 29], vec![8, 17]];

    let mut radix_cache = RadixKvCache::new();
    let mut group = MultiBranchDecodeGroup::from_shared_prefill_with_role_suffixes(
        &engine,
        &mut radix_cache,
        &shared_tokens,
        &role_suffixes,
        ENSEMBLE_BRANCH_COUNT_THREE,
        EnsembleForkMode::CowZeroCopy,
    )
    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;

    let mut branch_token_traces: Vec<Vec<u32>> = group
        .branches
        .iter()
        .map(|b| {
            let mut v = Vec::with_capacity(LOCKSTEP_DECODE_STEPS + 1);
            v.push(b.next_token);
            v
        })
        .collect();

    for _ in 0..LOCKSTEP_DECODE_STEPS {
        let metrics = group
            .step_lockstep(&engine)
            .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
        assert_eq!(metrics.active_branches_m, ENSEMBLE_BRANCH_COUNT_THREE);
        for (branch, trace) in group.branches.iter().zip(branch_token_traces.iter_mut()) {
            trace.push(branch.next_token);
        }
    }

    for (branch_idx, branch) in group.branches.iter().enumerate() {
        let suffix = role_suffixes.get(branch_idx).map_or(&[][..], Vec::as_slice);
        let expected_kv_len = shared_tokens
            .len()
            .saturating_add(suffix.len())
            .saturating_add(LOCKSTEP_DECODE_STEPS);

        for layer in &branch.state.model_state.layers {
            if let LayerState::Mla(mla) = layer {
                assert_eq!(
                    mla.token_dims(),
                    EXPECTED_FLM_TINY_DIMS,
                    "Branch {branch_idx} MLA KV cache must preserve flm-tiny (64, 16) dims without 512/64 padding"
                );
                assert_eq!(
                    mla.len(),
                    expected_kv_len,
                    "Branch {branch_idx} MLA KV cache length must equal exact decoded sequence length"
                );
            }
        }

        let (ref_tokens, ref_logits) =
            run_single_branch_reference(&engine, &shared_tokens, suffix, LOCKSTEP_DECODE_STEPS)?;
        let actual_tokens = branch_token_traces
            .get(branch_idx)
            .ok_or_else(|| flm_common::Error::InvalidShape("missing branch trace".to_owned()))?;
        assert_eq!(
            actual_tokens, &ref_tokens,
            "Ensemble branch {branch_idx} greedy token trace must match single-branch run from the same prompt"
        );
        for (logit_idx, (&actual_l, &ref_l)) in
            branch.last_logits.iter().zip(ref_logits.iter()).enumerate()
        {
            assert_eq!(
                actual_l.to_bits(),
                ref_l.to_bits(),
                "Ensemble branch {branch_idx} logit[{logit_idx}] must be bit-exact to single-branch run"
            );
        }
    }

    // Also verify `run_ensemble_group_in_worker_slice` produces the exact same final state and tokens
    let mut slice_radix_cache = RadixKvCache::new();
    let two_suffixes: Vec<Vec<u32>> = role_suffixes
        .iter()
        .take(ENSEMBLE_BRANCH_COUNT_TWO)
        .cloned()
        .collect();
    let slice_group = run_ensemble_group_in_worker_slice(
        &engine,
        &mut slice_radix_cache,
        &shared_tokens,
        &two_suffixes,
        LOCKSTEP_DECODE_STEPS,
    )
    .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    for (branch_idx, branch) in slice_group.branches.iter().enumerate() {
        let suffix = two_suffixes.get(branch_idx).map_or(&[][..], Vec::as_slice);
        let (ref_tokens, ref_logits) =
            run_single_branch_reference(&engine, &shared_tokens, suffix, LOCKSTEP_DECODE_STEPS)?;
        let expected_last_tok = ref_tokens
            .last()
            .copied()
            .ok_or_else(|| flm_common::Error::InvalidShape("empty ref tokens".to_owned()))?;
        assert_eq!(branch.next_token, expected_last_tok);
        for (&actual_l, &ref_l) in branch.last_logits.iter().zip(ref_logits.iter()) {
            assert_eq!(actual_l.to_bits(), ref_l.to_bits());
        }
    }

    Ok(())
}

#[test]
fn test_l149_device_to_host_sync_populates_real_64_16_kv_without_fake_padding()
-> flm_common::Result<()> {
    let engine = load_flm_tiny_engine(true)?;
    let prompt_tokens: Vec<u32> = vec![4, 12, 18, 25, 33, 42];
    let target_len = prompt_tokens.len();
    let target_pos_u32 = u32::try_from(target_len)
        .map_err(|e| flm_common::Error::InvalidShape(format!("target_len overflow: {e}")))?;
    let vocab_size = engine.model.config.vocab_size;

    let mut ref_state = engine.create_session()?;
    let mut ref_logits = vec![0.0_f32; vocab_size];
    engine.prefill(&prompt_tokens, &mut ref_state, None, &mut ref_logits)?;
    let next_token = greedy_argmax_token(&ref_logits, vocab_size);

    // Helper that forks `ref_state`, uploads the real 64/16 MLA KV to a Vulkan device buffer,
    // and truncates the host cache to 1 token so device-to-host sync is required.
    let make_device_backed_truncated_state = || -> flm_common::Result<flm_engine::SessionState> {
        let mut st = ref_state.fork_cow();
        for layer in &mut st.model_state.layers {
            if let LayerState::Mla(mla) = layer {
                assert_eq!(mla.token_dims(), EXPECTED_FLM_TINY_DIMS);
                mla.allocate_device(&*engine.model.context, DEVICE_SYNC_CAPACITY_TOKENS)?;
                mla.truncate_tokens(1);
                assert_eq!(mla.len(), 1);
                assert!(mla.device_buffer().is_some());
            }
        }
        Ok(st)
    };

    // 1. Verify `sync_and_validate_prefilled_session_kv` restores the real 64/16 KV from device
    let mut prefill_sync_state = make_device_backed_truncated_state()?;
    sync_and_validate_prefilled_session_kv(&mut prefill_sync_state, target_len)
        .map_err(|e| flm_common::Error::Compute(e.to_string()))?;
    for (layer_a, layer_ref) in prefill_sync_state
        .model_state
        .layers
        .iter()
        .zip(ref_state.model_state.layers.iter())
    {
        if let (LayerState::Mla(mla_a), LayerState::Mla(mla_ref)) = (layer_a, layer_ref) {
            assert_eq!(mla_a.token_dims(), EXPECTED_FLM_TINY_DIMS);
            assert_eq!(mla_a.len(), target_len);
            let (_, rem_a) = mla_a.to_warm_pages();
            let (_, rem_ref) = mla_ref.to_warm_pages();
            assert_eq!(
                rem_a, rem_ref,
                "Device-synced MLA cache floats must match real prefilled 64/16 token values"
            );
        }
    }

    // 2. Verify `decode_step_heterogeneous_lockstep` syncs from device and decodes bit-exact logits
    let mut device_backed_state = make_device_backed_truncated_state()?;
    let mut lockstep_logits = vec![0.0_f32; vocab_size];
    let mut slots = [HeterogeneousBranchSlot {
        branch_idx: 0,
        token: next_token,
        pos_offset: target_pos_u32,
        seq_len: target_pos_u32,
        state: &mut device_backed_state,
        out_logits: &mut lockstep_logits,
    }];
    let metrics = decode_step_heterogeneous_lockstep(
        &engine.model,
        &mut slots,
        PositionVectorMode::HeterogeneousVector,
    )?;
    assert_eq!(metrics.active_branches_m, 1);

    let mut expected_step_logits = vec![0.0_f32; vocab_size];
    decode_step(
        &engine.model,
        next_token,
        &mut ref_state,
        &mut expected_step_logits,
    )?;
    for (idx, (&actual_l, &expected_l)) in lockstep_logits
        .iter()
        .zip(expected_step_logits.iter())
        .enumerate()
    {
        assert_eq!(
            actual_l.to_bits(),
            expected_l.to_bits(),
            "Lockstep decode after device-to-host MLA sync must be bit-exact at logit[{idx}]"
        );
    }

    Ok(())
}

#[test]
fn test_l149_short_host_kv_without_device_buffer_returns_error_instead_of_padding()
-> flm_common::Result<()> {
    let engine = load_flm_tiny_engine(true)?;
    let vocab_size = engine.model.config.vocab_size;

    let mut short_state = engine.create_session()?;
    let mut logits = vec![0.0_f32; vocab_size];
    let short_prompt: Vec<u32> = (0..SHORT_CACHE_INITIAL_TOKENS)
        .map(|i| u32::try_from(i + 2).unwrap_or(2))
        .collect();
    engine.prefill(&short_prompt, &mut short_state, None, &mut logits)?;

    // Ensure no device buffer is attached so host cache is strictly shorter than SHORT_CACHE_TARGET_STEP
    short_state.gpu_state = None;
    for layer in &mut short_state.model_state.layers {
        if let LayerState::Mla(mla) = layer {
            mla.device_buffer = None;
            mla.device_tensor = None;
            assert_eq!(mla.len(), SHORT_CACHE_INITIAL_TOKENS);
            assert!(mla.device_buffer().is_none());
        }
    }

    // 1. `sync_and_validate_prefilled_session_kv` must return Err without fabricating KV entries
    let prefill_check =
        sync_and_validate_prefilled_session_kv(&mut short_state, SHORT_CACHE_TARGET_STEP as usize);
    assert!(
        prefill_check.is_err(),
        "sync_and_validate_prefilled_session_kv must reject a host MLA cache shorter than expected_len"
    );

    // 2. `sync_or_validate_slot_kv_for_lockstep` must return Err without fabricating KV entries
    let slot_check = sync_or_validate_slot_kv_for_lockstep(
        0,
        &mut short_state,
        SHORT_CACHE_TARGET_STEP as usize,
    );
    assert!(
        slot_check.is_err(),
        "sync_or_validate_slot_kv_for_lockstep must reject a host MLA cache shorter than target_step"
    );

    // 3. `decode_step_heterogeneous_lockstep` must return Err instead of pushing ±0.125 fake MLA entries
    let mut out_logits = vec![0.0_f32; vocab_size];
    let mut slots = [HeterogeneousBranchSlot {
        branch_idx: 0,
        token: 5,
        pos_offset: SHORT_CACHE_TARGET_STEP,
        seq_len: SHORT_CACHE_TARGET_STEP,
        state: &mut short_state,
        out_logits: &mut out_logits,
    }];
    let lockstep_res = decode_step_heterogeneous_lockstep(
        &engine.model,
        &mut slots,
        PositionVectorMode::HeterogeneousVector,
    );
    assert!(
        lockstep_res.is_err(),
        "decode_step_heterogeneous_lockstep must return Err on short host cache with no device KV"
    );

    for layer in &short_state.model_state.layers {
        if let LayerState::Mla(mla) = layer {
            assert_eq!(
                mla.len(),
                SHORT_CACHE_INITIAL_TOKENS,
                "Short MLA cache must remain untouched (zero synthetic ±0.125 entries pushed)"
            );
            assert_eq!(mla.token_dims(), EXPECTED_FLM_TINY_DIMS);
        }
    }

    Ok(())
}
