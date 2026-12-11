// verification-level: V5
//! Wave 3C Gate R (Red-Before-Green) verification tests for `flm-engine`.

use std::sync::Arc;

use flm_common::GenerationConfig;
use flm_engine::{
    Engine, SessionState, StreamMode, StreamOptions,
    decode::{
        decode_step,
        replay::{
            AdapterSet, dispatches_recorded_last_step, reset_decode_replay_cache,
            set_decode_replay_enabled, set_session_active_adapter,
        },
    },
    pressure::EnginePressureFastPath,
    speculative::ngram_index::NgramFingerprintTable,
    state_machine::drivers::build_seeded_random_model,
    stream_init::build_default_oracle_for_model,
};
use flm_model::ModelConfig;
use flm_stream::{SlotPool, SlotSizingPolicy, VulkanSlotPool};
use flm_tokenizer::BpeTokenizer;
#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
use gpu_compute::{ComputeDevice, vulkan::Context};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const TINY_MLA_Q4_JSON: &str = r#"{"architectures":["BailingMoeV3ForCausalLM"],"attention_dropout":0.0,"embedding_dropout":0.0,"eos_token_id":2,"expert_swiglu_limit_list":null,"first_k_dense_replace":2,"gated_attention_proj_granularity_type":"head_wise","group_norm_size":1,"head_dim":128,"hidden_act":"silu","hidden_size":1536,"intermediate_size":256,"kda_lower_bound":-5,"kda_safe_gate":true,"kv_lora_rank":512,"layer_group_size":2,"linear_silu":true,"max_position_embeddings":256,"max_window_layers":2,"moe_intermediate_size":128,"moe_router_enable_expert_bias":true,"moe_shared_expert_intermediate_size":128,"mtp_loss_scaling_factor":0,"mtp_use_kda":false,"n_group":8,"no_kda_lora":true,"norm_topk_prob":true,"num_attention_heads":16,"num_experts":8,"num_experts_per_tok":2,"num_hidden_layers":2,"num_key_value_heads":16,"num_kv_heads_for_linear_attn":0,"num_nextn_predict_layers":0,"num_shared_experts":1,"output_dropout":0.0,"output_router_logits":false,"pad_token_id":1,"partial_rotary_factor":0.5,"q_lora_rank":256,"qk_head_dim":192,"qk_nope_head_dim":128,"qk_rope_head_dim":64,"rms_norm_eps":1e-06,"rope_interleave":true,"rope_parameters":{"partial_rotary_factor":0.5,"rope_theta":10000.0,"rope_type":"default"},"rope_theta":10000.0,"rotary_dim":64,"routed_scaling_factor":2.5,"router_dtype":"fp32","scale_router_input":false,"score_function":"sigmoid","scoring_func":"sigmoid","seq_aux":true,"share_expert_swiglu_limit_list":null,"short_conv_kernel_size":4,"tie_word_embeddings":false,"topk_group":4,"topk_method":"noaux_tc","up_proj_norm":false,"use_bias":false,"use_cache":false,"use_kda_lora":false,"use_mla_nope":false,"use_nGPT":false,"use_qk_norm":true,"use_qkv_bias":false,"v_head_dim":128,"value_norm":false,"vocab_size":128,"pregate_enabled":false}"#;

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn bailing_flm_tiny_dir() -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
    static BAILING_TINY_TMP: std::sync::Mutex<Option<tempfile::TempDir>> =
        std::sync::Mutex::new(None);
    let on_disk = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flm-tiny");
    if std::fs::read_to_string(on_disk.join("config.json"))
        .is_ok_and(|s| s.contains("FlmForCausalLM"))
    {
        return Ok(on_disk);
    }
    let mut slot = BAILING_TINY_TMP
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(ref td) = *slot {
        return Ok(td.path().join("flm-tiny"));
    }
    let td = tempfile::TempDir::new()?;
    let out_dir = td.path().join("flm-tiny");
    let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../scripts/gen_tiny_hf_fixture.py");
    let status = std::process::Command::new("python3")
        .arg(&script)
        .arg(&out_dir)
        .status()?;
    if !status.success() {
        return Err(format!("gen_tiny_hf_fixture.py failed with status {status}").into());
    }
    let out = td.path().join("flm-tiny");
    *slot = Some(td);
    drop(slot);
    Ok(out)
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
fn bailing_flm_tiny_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let cfg_path = bailing_flm_tiny_dir()?.join("config.json");
    let cfg = ModelConfig::from_file(&cfg_path)?;
    Ok(cfg)
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_gate_r_stream_init_direct_io_and_gpu_oracle_and_preserved_predictions() -> TestResult {
    let guard = flm_testkit::gpu::serial_guard();
    let tiny_dir = bailing_flm_tiny_dir()?;
    let vk = Arc::new(Context::new()?);
    let dev: Arc<dyn ComputeDevice> = vk;
    let opts = StreamOptions {
        slots: 4,
        slot_sizing: SlotSizingPolicy::Explicit,
        mode: StreamMode::Verify,
        warm_on_start: false,
        ..StreamOptions::default()
    };

    let engine = Engine::load_with_arch_and_options(dev.clone(), &tiny_dir, None, opts)?;
    let io_pool = engine
        .io_pool
        .as_ref()
        .ok_or("Class-S streamed MoE engine must attach IoPool")?;
    assert!(
        io_pool.direct_io().is_some(),
        "Gate R: Class-S streamed MoE engine must wire IoPool::with_direct_io instead of mmap IoPool::new"
    );

    let mut cfg = bailing_flm_tiny_config()?;
    cfg.pregate_enabled = Some(true);
    let mut model = build_seeded_random_model(dev, &cfg, 0xCAFE_3C01);
    let feat_dim = cfg.hidden_size + 2 * cfg.num_experts;
    let h_dim = 64usize;
    let n_exp = cfg.num_experts;
    let head0 = flm_model::modules::prerouter::PrerouterHead::new(
        0,
        flm_model::modules::Linear::new(feat_dim, n_exp, vec![0.01_f32; n_exp * feat_dim], None),
        flm_model::modules::Linear::new(feat_dim, h_dim, vec![0.01_f32; h_dim * feat_dim], None),
        flm_model::modules::Linear::new(h_dim, n_exp, vec![0.01_f32; n_exp * h_dim], None),
        flm_model::modules::prerouter::FeatureTopKMode::default(),
    );
    if let Some(layer0) = model.layers.get_mut(0) {
        layer0.prerouter = Some(head0);
    }
    let oracle = build_default_oracle_for_model(&model)
        .ok_or("build_default_oracle_for_model must construct oracle when prerouter head exists")?;
    let tier = oracle.tier().ok_or("oracle must report tier")?;
    assert!(
        tier.is_in_stream(),
        "Gate R: build_default_oracle_for_model on Vulkan GPU must select an in-stream GPU tier, got {tier:?}"
    );

    let mut session = SessionState::for_model(&model);
    session.oracle = Some(oracle);
    session.step = 1;
    session.next_predicted_experts.insert(1, vec![2, 5]);
    session.stage_prerouter_at_token_boundary(&model);
    assert_eq!(
        session.predicted_experts.get(&1).map(Vec::as_slice),
        Some(&[2usize, 5][..]),
        "Gate R: stage_prerouter_at_token_boundary wiped GPU-staged next_predicted_experts!"
    );
    drop(guard);
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_gate_r_decode_replay_no_fake_sha256_noise_mla_q4_hit_and_no_vram_leak() -> TestResult {
    let guard = flm_testkit::gpu::serial_guard();
    let vk: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let cfg = ModelConfig::from_json_str(TINY_MLA_Q4_JSON)?;
    let model = Arc::new(build_seeded_random_model(vk, &cfg, 0x5EED_3C02));

    set_decode_replay_enabled(true);
    reset_decode_replay_cache();
    set_session_active_adapter(None);

    let mut state_clean = SessionState::for_model(&model);
    state_clean.set_cpu_logits_required(true);
    let mut logits_clean = vec![0.0_f32; model.config.vocab_size];
    decode_step(&model, 5, &mut state_clean, &mut logits_clean)?;

    reset_decode_replay_cache();
    set_session_active_adapter(Some(AdapterSet::with_adapter_id("lora_unattached_id")));
    let mut state_tag = SessionState::for_model(&model);
    state_tag.set_cpu_logits_required(true);
    let mut logits_tag = vec![0.0_f32; model.config.vocab_size];
    decode_step(&model, 5, &mut state_tag, &mut logits_tag)?;
    set_session_active_adapter(None);

    assert_eq!(
        logits_clean, logits_tag,
        "Gate R: DecodeReplayCache injected fake SHA-256 noise into logits on AdapterSet ID 'lora_*'!"
    );

    reset_decode_replay_cache();
    let mut state_replay = SessionState::for_model(&model);
    let mut out_r1 = vec![0.0_f32; model.config.vocab_size];
    let mut out_r2 = vec![0.0_f32; model.config.vocab_size];
    decode_step(&model, 7, &mut state_replay, &mut out_r1)?;
    decode_step(&model, 11, &mut state_replay, &mut out_r2)?;
    let recorded_step2 = dispatches_recorded_last_step();
    assert_eq!(
        recorded_step2, 0,
        "Gate R: MLA-Q4 decode step 2 must hit DecodeReplayCache (0 host dispatches recorded), got {recorded_step2}"
    );

    set_decode_replay_enabled(false);
    let mut state_direct = SessionState::for_model(&model);
    let mut direct_logits_1 = vec![0.0_f32; model.config.vocab_size];
    let mut direct_logits_2 = vec![0.0_f32; model.config.vocab_size];
    decode_step(&model, 7, &mut state_direct, &mut direct_logits_1)?;
    decode_step(&model, 11, &mut state_direct, &mut direct_logits_2)?;
    set_decode_replay_enabled(true);
    assert_eq!(
        state_replay.last_sampled_token, state_direct.last_sampled_token,
        "Gate R: MLA-Q4 DecodeReplayCache sampled token diverged from direct decode!"
    );

    let weak_gpu = state_replay
        .gpu_state
        .as_ref()
        .map(Arc::downgrade)
        .ok_or("expected gpu_state on Vulkan session")?;
    drop(state_replay);
    drop(state_clean);
    drop(state_tag);
    drop(state_direct);
    assert!(
        weak_gpu.strong_count() <= 1,
        "Gate R: GLOBAL_REPLAY_CACHE leaked strong Arc<GpuDecodeState> beyond ModelGpuRuntimeCache slot!"
    );
    drop(model);
    assert!(
        weak_gpu.upgrade().is_none(),
        "Gate R: GLOBAL_REPLAY_CACHE leaked strong Arc<GpuDecodeState> after SessionState and Model were dropped!"
    );
    drop(guard);
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_gate_r_default_cpu_logits_not_required_and_pressure_fast_path_slot_bytes() -> TestResult {
    let guard = flm_testkit::gpu::serial_guard();
    let vk: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let cfg = ModelConfig::from_json_str(include_str!("../../../models/flm-tiny/config.json"))?;
    let model = Arc::new(build_seeded_random_model(vk, &cfg, 0x5EED_3C03));
    let tokenizer = Arc::new(BpeTokenizer::dummy());
    let gen_cfg = GenerationConfig {
        temperature: 0.8,
        top_k: 8,
        ..GenerationConfig::default()
    };
    let engine = Engine::new(model, tokenizer, gen_cfg.clone())?;

    let token_gen = engine.generator(&[1, 4, 7], Some(&gen_cfg), Some(2), Some(42), false)?;
    assert!(
        !token_gen.session().is_cpu_logits_required(),
        "Gate R: stochastic TokenGenerator without host grammar/processor/mirostat must keep cpu_logits_required=false!"
    );
    drop(token_gen);

    let small_pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::new_host(16, 4096)?);
    let mut fast_path = EnginePressureFastPath::new(65_536);
    fast_path.set_background_ui_hidden(true);
    let outcome = fast_path.poll_and_reconcile_decode_step(None, None, Some(&small_pool))?;
    assert!(outcome.shrink_triggered);
    assert_eq!(
        outcome.reclaimed_bytes,
        ((16usize.saturating_sub(outcome.admitted_slots_after)) as u64) * 4096,
        "Gate R: EnginePressureFastPath used hardcoded 1,327,104 BUNDLE_BYTES instead of slot_pool.slot_bytes()=4096!"
    );

    let history = [10_u32, 20, 30, 10, 20, 40, 50];
    let table = NgramFingerprintTable::new(1024);
    let mut scratch = Vec::with_capacity(8);
    let pos = table.find_latest_match(&history, &[10, 20], 6);
    assert_eq!(pos, Some(3));
    flm_simd::find_ngram_matches_u32_into(&history[..6], &[10, 20], &mut scratch);
    assert_eq!(scratch, vec![0, 3]);
    drop(guard);
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_gate_r_mtp_rejects_missing_weights_and_try_restore_syncs_gpu_lut() -> TestResult {
    let guard = flm_testkit::gpu::serial_guard();
    let vk: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let cfg = bailing_flm_tiny_config()?;
    let model = Arc::new(build_seeded_random_model(vk, &cfg, 0x5EED_3C04));

    let mut mtp_drafter = flm_engine::MtpDrafter::new(cfg.vocab_size, cfg.hidden_size);
    let spurious_drafts = flm_engine::Drafter::draft(&mut mtp_drafter, &[1, 2, 3], 2);
    assert!(
        spurious_drafts.is_empty(),
        "Gate R: unattached MtpDrafter::new emitted drafts {spurious_drafts:?} from random 0xA5A5_5A5A weights!"
    );

    let bundle_bytes = model.expert_bundle_bytes().max(4096);
    let pool: Arc<dyn SlotPool> = Arc::new(VulkanSlotPool::new_host(8, bundle_bytes)?);
    let mut session = SessionState::for_model(&model);
    session.slot_pool = Some(Arc::clone(&pool));
    let layer_counts = flm_engine::stream_init::model_layer_expert_counts(&model);
    let mut res = flm_stream::ResidencyManager::new_with_topology(8, &layer_counts);
    res.mark_resident(
        flm_common::LayerIdx::new(1),
        flm_common::ExpertId::new(0),
        flm_common::SlotId::new(2),
    );
    session.residency = Some(res);
    let gpu = Arc::clone(session.ensure_gpu_state(&model)?);
    if let Some(r) = session.residency() {
        flm_engine::gpu_decode_state::GpuDecodeState::sync_residency_lut_into(
            &gpu.expert_to_slot_buf,
            &gpu.synced_lut_generation,
            r.device_lut(),
        )?;
    }
    let lut_before = gpu.expert_to_slot_buf.read()?;
    assert!(
        lut_before.contains(&2),
        "Precondition: GPU LUT must contain mapped slot 2 before epoch-mismatched try_restore"
    );

    let snap = session.try_fork_cow()?;
    // Mutate pool epoch behind the snapshot's back so try_restore invalidates non-pinned CPU residency
    let zero_bytes = vec![0u8; bundle_bytes];
    let dummy_bundle = flm_stream::ExpertBundleRef {
        gate_w: &[],
        gate_s: &[],
        gate_b: &[],
        up_w: &zero_bytes,
        up_s: &[],
        up_b: &[],
        down_w: &[],
        down_s: &[],
        down_b: &[],
        bit_width: 4,
    };
    pool.write_slot_bundle(flm_common::SlotId::new(2), &dummy_bundle)?;
    assert_ne!(pool.mutation_epoch(), snap.snapshot_epoch);
    session.try_restore(&snap)?;

    let gpu_after = session
        .gpu_state
        .as_ref()
        .ok_or("expected gpu_state after try_restore")?;
    let lut_words = gpu_after.expert_to_slot_buf.read()?;
    assert!(
        lut_words
            .iter()
            .all(|&w| w == flm_stream::DEVICE_LUT_MISS_BIT),
        "Gate R: try_restore invalidated CPU residency on epoch mismatch without syncing gpu.expert_to_slot_buf! got non-unmapped entries in GPU LUT"
    );
    drop(guard);
    Ok(())
}

#[cfg(all(feature = "vulkan", not(target_arch = "wasm32")))]
#[test]
fn test_gate_r_gpu_speculative_history_parity_and_per_layer_oracle_weights() -> TestResult {
    let guard = flm_testkit::gpu::serial_guard();
    let vk: Arc<dyn ComputeDevice> = Arc::new(Context::new()?);
    let mut cfg = bailing_flm_tiny_config()?;
    cfg.pregate_enabled = Some(true);
    let mut model = build_seeded_random_model(vk, &cfg, 0x5EED_3C05);

    // Attach TWO distinct prerouter heads on owner layers 0 and 1:
    // owner 0 -> consumer 1 heavily favors expert 0; owner 1 -> consumer 2 heavily favors expert (n_exp - 1).
    let feat_dim = cfg.hidden_size + 2 * cfg.num_experts;
    let h_dim = 64usize;
    let n_exp = cfg.num_experts;
    if model.layers.len() >= 2 && n_exp >= 2 {
        let mut w_init_0 = vec![0.0_f32; n_exp * feat_dim];
        w_init_0[0] = 50.0;
        let mut w_init_1 = vec![0.0_f32; n_exp * feat_dim];
        w_init_1[(n_exp - 1) * feat_dim] = 50.0;
        model.layers[0].prerouter = Some(flm_model::modules::prerouter::PrerouterHead::new(
            0,
            flm_model::modules::Linear::new(feat_dim, n_exp, w_init_0, None),
            flm_model::modules::Linear::new(feat_dim, h_dim, vec![0.0_f32; h_dim * feat_dim], None),
            flm_model::modules::Linear::new(h_dim, n_exp, vec![0.0_f32; n_exp * h_dim], None),
            flm_model::modules::prerouter::FeatureTopKMode::default(),
        ));
        model.layers[1].prerouter = Some(flm_model::modules::prerouter::PrerouterHead::new(
            1,
            flm_model::modules::Linear::new(feat_dim, n_exp, w_init_1, None),
            flm_model::modules::Linear::new(feat_dim, h_dim, vec![0.0_f32; h_dim * feat_dim], None),
            flm_model::modules::Linear::new(h_dim, n_exp, vec![0.0_f32; n_exp * h_dim], None),
            flm_model::modules::prerouter::FeatureTopKMode::default(),
        ));
        let mut oracle =
            build_default_oracle_for_model(&model).ok_or("expected oracle for multi-head model")?;
        let mut feats = vec![0.0_f32; feat_dim];
        feats[0] = 1.0;
        oracle.submit_features(1, &feats, None)?;
        oracle.submit_features(2, &feats, None)?;
        let start = std::time::Instant::now();
        let (p1, p2) = loop {
            let r1 = oracle.take_prediction(1).map(<[usize]>::to_vec);
            let r2 = oracle.take_prediction(2).map(<[usize]>::to_vec);
            if let (Some(v1), Some(v2)) = (r1, r2) {
                break (v1, v2);
            }
            if start.elapsed() > std::time::Duration::from_secs(2) {
                return Err("oracle prediction timed out".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        assert_ne!(
            p1, p2,
            "Gate R: build_default_oracle_for_model reused layer-0 prerouter weights for consumer layer 2 instead of per-layer weights!"
        );
    }

    // Verify GPU speculative round with stochastic seed does not double-append drafts into history_scratch!
    let model_arc = Arc::new(model);
    let mut serial_sess = SessionState::for_model(&model_arc);
    serial_sess.set_cpu_logits_required(true);
    let mut serial_logits = vec![0.0_f32; cfg.vocab_size];
    decode_step(&model_arc, 3, &mut serial_sess, &mut serial_logits)?;

    let mut spec_sess = SessionState::for_model(&model_arc);
    spec_sess.set_cpu_logits_required(true);
    let mut spec_logits = vec![0.0_f32; cfg.vocab_size];
    decode_step(&model_arc, 3, &mut spec_sess, &mut spec_logits)?;

    let opts = flm_engine::SamplingOptions {
        greedy: false,
        temperature: 0.9,
        top_k: Some(8),
        seed: Some(12345),
        ..flm_engine::SamplingOptions::default()
    };

    let mut serial_emitted = Vec::new();
    for _ in 0..3 {
        let tok = serial_sess.sample_token_step_with_workspace(
            &mut serial_logits,
            &serial_sess.token_history,
            &opts,
            None,
            None,
        )?;
        serial_emitted.push(tok);
        decode_step(&model_arc, tok, &mut serial_sess, &mut serial_logits)?;
    }

    let drafts = [serial_emitted[0], serial_emitted[1]];
    let probs = [Some(1.0_f32), Some(1.0_f32)];
    let mut metrics = flm_engine::SpeculativeMetrics::default();
    let round = flm_engine::speculative::execute_speculative_round_with_probs(
        &model_arc,
        &drafts,
        &probs,
        &mut spec_sess,
        &mut spec_logits,
        &opts,
        &mut metrics,
    )?;
    assert_eq!(
        round.tokens, serial_emitted,
        "Gate R: GPU speculative round corrupted history_scratch (double-appended drafts) causing bonus token divergence from serial decode!"
    );
    drop(guard);
    Ok(())
}

#[test]
fn test_gate_r_round2_static_ngram_cache_and_fingerprint_oom_bounds() -> TestResult {
    use flm_engine::speculative::cascade::{
        MAX_STATIC_NGRAM_CAPACITY, STATIC_NGRAM_MAGIC, STATIC_NGRAM_VERSION, StaticNgramCache,
    };

    fn fnv1a_64_test(bytes: &[u8]) -> u64 {
        let mut h = 0xCBF2_9CE4_8422_2325_u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01B3);
        }
        h
    }

    for hostile_cap in [
        0x8000_0000_u32,
        u32::MAX,
        u32::try_from(MAX_STATIC_NGRAM_CAPACITY)? + 1,
    ] {
        let mut payload = Vec::with_capacity(40);
        payload.extend_from_slice(&STATIC_NGRAM_MAGIC);
        payload.extend_from_slice(&STATIC_NGRAM_VERSION.to_le_bytes());
        payload.extend_from_slice(&0x1234_5678_9ABC_DEF0_u64.to_le_bytes());
        payload.extend_from_slice(&hostile_cap.to_le_bytes());
        payload.extend_from_slice(&1_u32.to_le_bytes());
        payload.extend_from_slice(&0_u32.to_le_bytes());
        let csum = fnv1a_64_test(&payload);
        payload.extend_from_slice(&csum.to_le_bytes());
        assert_eq!(payload.len(), 40);

        let parsed = StaticNgramCache::from_bytes(&payload);
        assert!(
            matches!(parsed, Err(_err)),
            "Gate R: crafted 40-byte .flmngrm with hostile capacity={hostile_cap:#x} must return Err without OOM/panic"
        );
    }

    let tbl = NgramFingerprintTable::new(usize::MAX);
    assert!(
        tbl.capacity() <= flm_engine::speculative::ngram_index::MAX_NGRAM_FINGERPRINT_BUCKETS,
        "Gate R: NgramFingerprintTable::new(usize::MAX) must clamp to MAX_NGRAM_FINGERPRINT_BUCKETS without panic"
    );
    Ok(())
}
