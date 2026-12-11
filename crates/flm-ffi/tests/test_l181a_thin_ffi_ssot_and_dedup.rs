// verification-level: V5
#![forbid(unsafe_code)]
//! `L181.A` V5 integration verification:
//! 1. Thin `flm-ffi` domain extraction (`studio.rs`, `embedded_server/**`, `domain_ffi/**`) with
//!    real dynamic `DeviceProfile` probing and real `.safetensors` + `.gguf` checkpoint inspection
//!    (zero fabricated `Unified` assumptions or hardcoded `15M/6/384` student dimensions).
//! 2. Single canonical `sanitize_schema_for_provider` (`flm-agent` == `flm-chat` re-export).
//! 3. Unified 64-byte-aligned `WarmStatePayload::pack_binary` / `unpack_binary` (`COLD_SPILL_BINARY_MAGIC`),
//!    rejecting retired `FLMWARM1` framing and raw JSON fallbacks with `RuntimeError::CorruptedPrefix`.

use std::{collections::HashMap, fs, path::Path};

use flm_agent::agent_loop::{
    sanitize_schema_for_provider as agent_sanitize_schema_for_provider,
    schema_sanitize::ProviderSchemaTarget,
};
use flm_chat::turn::schema_sanitize::sanitize_schema_for_provider as chat_sanitize_schema_for_provider;
use flm_common::policy::MemoryArchitecture;
use flm_ffi::{
    api::{
        embedded_server::{
            generate_cluster_pairing_uri, list_cluster_peers, pair_cluster_node_uri,
            remove_cluster_peer,
        },
        training::studio::{TrainingStudioJobRequestDto, plan_training_studio_job},
    },
    domain_ffi::{handle_catalogue_inspect_rpc_json, handle_diagnostics_rpc_json},
};
use flm_runtime::{
    RuntimeError, SessionId,
    tiered_state::{
        COLD_SPILL_ALIGNMENT_BYTES, COLD_SPILL_BINARY_MAGIC, ColdSpillStore, WarmGqaLayer,
        WarmKdaLayer, WarmStatePayload,
    },
};
use flm_train::studio::{
    StudioEnvironment, TrainingStudioError, inspect_studio_checkpoint_on_disk,
    plan_training_studio_job_with_env, probe_studio_device_profile,
    start_training_studio_job_with_env,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const TEACHER_VOCAB: usize = 512;
const TEACHER_HIDDEN: usize = 64;
const TEACHER_LAYERS: usize = 4;

const STUDENT_VOCAB: usize = 512;
const STUDENT_HIDDEN: usize = 32;
const STUDENT_LAYERS: usize = 2;

const GGUF_VOCAB: u32 = 320;
const GGUF_HIDDEN: u32 = 48;
const GGUF_LAYERS: u32 = 3;

const RETIRED_HARDCODED_STUDENT_HIDDEN: usize = 384;
const RETIRED_HARDCODED_STUDENT_LAYERS: usize = 6;
const RETIRED_FLMWARM1_MAGIC: &[u8; 8] = b"FLMWARM1";

/// Writes a valid minimal `.safetensors` checkpoint directory (`config.json` + `model.safetensors`).
fn write_minimal_safetensors_checkpoint(
    dir: &Path,
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
) -> TestResult {
    fs::create_dir_all(dir)?;
    let config_json = format!(
        r#"{{"model_type":"qwen3","vocab_size":{vocab_size},"hidden_size":{hidden_size},"num_hidden_layers":{num_layers}}}"#
    );
    fs::write(dir.join("config.json"), config_json)?;

    let embed_elems = vocab_size.saturating_mul(hidden_size);
    let embed_bytes = embed_elems.saturating_mul(2);
    let q_elems = hidden_size.saturating_mul(hidden_size);
    let q_bytes = q_elems.saturating_mul(2);
    let mut tensor_entries = Vec::with_capacity(1 + num_layers);
    let mut offset = 0_usize;
    tensor_entries.push(format!(
        r#""model.embed_tokens.weight":{{"dtype":"BF16","shape":[{vocab_size},{hidden_size}],"data_offsets":[{offset},{}]}}"#,
        offset + embed_bytes
    ));
    offset += embed_bytes;
    for l in 0..num_layers {
        let next = offset + q_bytes;
        tensor_entries.push(format!(
            r#""model.layers.{l}.self_attn.q_proj.weight":{{"dtype":"BF16","shape":[{hidden_size},{hidden_size}],"data_offsets":[{offset},{next}]}}"#
        ));
        offset = next;
    }
    let header_json = format!("{{{}}}", tensor_entries.join(","));
    let header_len = u64::try_from(header_json.len())?;
    let mut bytes = Vec::with_capacity(8 + header_json.len() + offset);
    bytes.extend_from_slice(&header_len.to_le_bytes());
    bytes.extend_from_slice(header_json.as_bytes());
    let data_start = bytes.len();
    bytes.resize(data_start + offset, 0_u8);
    // Populate deterministic small non-zero BF16 weights so teacher forward extraction runs genuinely
    // while keeping full-vocabulary logits near-uniform across all `vocab_size` rows.
    let payload_slice = bytes
        .get_mut(data_start..)
        .ok_or("missing safetensors payload slice")?;
    for (elem_idx, chunk) in payload_slice.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let centered = f32::from(i8::try_from(elem_idx % 7)? - 3);
        let f_val = centered * 0.01_f32;
        let bf16_bits = u16::try_from(f_val.to_bits() >> 16)?;
        *chunk = bf16_bits.to_le_bytes();
    }
    fs::write(dir.join("model.safetensors"), bytes)?;
    Ok(())
}

fn push_gguf_string(buf: &mut Vec<u8>, s: &str) -> TestResult {
    let len_u64 = u64::try_from(s.len())?;
    buf.extend_from_slice(&len_u64.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Writes a valid minimal GGUF v3 checkpoint file with explicit architecture dimensions and 1 F32 tensor.
fn write_minimal_gguf_checkpoint(
    file_path: &Path,
    vocab_size: u32,
    embd_dim: u32,
    num_layers: u32,
) -> TestResult {
    const GGUF_VERSION_V3: u32 = 3;
    const GGUF_TYPE_UINT32: u32 = 4;
    const GGUF_TYPE_STRING: u32 = 8;
    const GGML_TYPE_F32: u32 = 0;
    const GGUF_DEFAULT_ALIGNMENT: usize = 32;

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
    buf.extend_from_slice(&1_u64.to_le_bytes());
    buf.extend_from_slice(&4_u64.to_le_bytes());

    push_gguf_string(&mut buf, "general.architecture")?;
    buf.extend_from_slice(&GGUF_TYPE_STRING.to_le_bytes());
    push_gguf_string(&mut buf, "llama")?;

    push_gguf_string(&mut buf, "llama.embedding_length")?;
    buf.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
    buf.extend_from_slice(&embd_dim.to_le_bytes());

    push_gguf_string(&mut buf, "llama.block_count")?;
    buf.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
    buf.extend_from_slice(&num_layers.to_le_bytes());

    push_gguf_string(&mut buf, "llama.vocab_size")?;
    buf.extend_from_slice(&GGUF_TYPE_UINT32.to_le_bytes());
    buf.extend_from_slice(&vocab_size.to_le_bytes());

    push_gguf_string(&mut buf, "blk.0.attn_q.weight")?;
    buf.extend_from_slice(&2_u32.to_le_bytes());
    buf.extend_from_slice(&u64::from(embd_dim).to_le_bytes());
    buf.extend_from_slice(&u64::from(embd_dim).to_le_bytes());
    buf.extend_from_slice(&GGML_TYPE_F32.to_le_bytes());
    buf.extend_from_slice(&0_u64.to_le_bytes());

    let rem = buf.len() % GGUF_DEFAULT_ALIGNMENT;
    if rem != 0 {
        buf.resize(buf.len() + (GGUF_DEFAULT_ALIGNMENT - rem), 0_u8);
    }
    let dim_count = usize::try_from(embd_dim)?;
    let payload_bytes = dim_count
        .saturating_mul(dim_count)
        .saturating_mul(size_of::<f32>());
    buf.resize(buf.len() + payload_bytes, 0_u8);
    fs::write(file_path, buf)?;
    Ok(())
}

#[test]
fn training_studio_probes_real_device_and_inspects_real_safetensors_and_gguf_checkpoints()
-> TestResult {
    let tmp = tempfile::tempdir()?;
    let teacher_dir = tmp.path().join("teacher_ckpt");
    let student_dir = tmp.path().join("student_ckpt");
    let gguf_path = tmp.path().join("quantized_student.gguf");

    write_minimal_safetensors_checkpoint(
        &teacher_dir,
        TEACHER_VOCAB,
        TEACHER_HIDDEN,
        TEACHER_LAYERS,
    )?;
    write_minimal_safetensors_checkpoint(
        &student_dir,
        STUDENT_VOCAB,
        STUDENT_HIDDEN,
        STUDENT_LAYERS,
    )?;
    write_minimal_gguf_checkpoint(&gguf_path, GGUF_VOCAB, GGUF_HIDDEN, GGUF_LAYERS)?;

    // 1. Dynamic device probing produces non-zero CPU cores, real memory bounds, and valid architecture.
    let profile = probe_studio_device_profile(Some(8 * 1024 * 1024 * 1024), None, Some(tmp.path()));
    assert!(profile.compute.cores >= 1);
    assert!(profile.memory.available_budget_bytes > 0);
    assert!(matches!(
        profile.memory.architecture,
        MemoryArchitecture::Unified | MemoryArchitecture::Discrete
    ));

    // 2. Direct checkpoint inspection reads REAL dimensions from both .safetensors and .gguf!
    let inspected_student = inspect_studio_checkpoint_on_disk(&student_dir)?;
    assert_eq!(inspected_student.vocab_size, STUDENT_VOCAB);
    assert_eq!(inspected_student.hidden_size, STUDENT_HIDDEN);
    assert_eq!(inspected_student.num_layers, STUDENT_LAYERS);
    assert_ne!(
        inspected_student.hidden_size,
        RETIRED_HARDCODED_STUDENT_HIDDEN
    );
    assert_ne!(
        inspected_student.num_layers,
        RETIRED_HARDCODED_STUDENT_LAYERS
    );

    let inspected_gguf = inspect_studio_checkpoint_on_disk(&gguf_path)?;
    assert!(inspected_gguf.is_gguf);
    assert_eq!(inspected_gguf.vocab_size, usize::try_from(GGUF_VOCAB)?);
    assert_eq!(inspected_gguf.hidden_size, usize::try_from(GGUF_HIDDEN)?);
    assert_eq!(inspected_gguf.num_layers, usize::try_from(GGUF_LAYERS)?);

    // 3. TeacherStudentDistil plan uses real student/teacher checkpoints and fails loudly when missing!
    let distil_plan = plan_training_studio_job(TrainingStudioJobRequestDto {
        workflow: "teacher_student_distil".to_owned(),
        model_id: student_dir.display().to_string(),
        teacher_model_id: Some(teacher_dir.display().to_string()),
        lora_rank: 8,
        seq_len: 128,
        steps: 4,
        teacher_top_k: 64,
        output_path: tmp.path().join("distil_out").display().to_string(),
        host_budget_bytes: Some(8 * 1024 * 1024 * 1024),
        scratch_disk_budget_bytes: Some(4 * 1024 * 1024 * 1024),
        ..TrainingStudioJobRequestDto::default()
    })?;
    assert!(distil_plan.admitted, "{:?}", distil_plan.refusal_reason);
    assert!(
        distil_plan
            .cli_command_preview
            .contains(&student_dir.display().to_string())
    );
    assert!(
        distil_plan
            .cli_command_preview
            .contains(&teacher_dir.display().to_string())
    );

    // Missing student checkpoint in TeacherStudentDistil MUST fail loudly (never invent 15M/6/384!).
    let missing_req = TrainingStudioJobRequestDto {
        workflow: "teacher_student_distil".to_owned(),
        model_id: tmp.path().join("nonexistent_student").display().to_string(),
        teacher_model_id: Some(teacher_dir.display().to_string()),
        output_path: tmp.path().join("distil_out2").display().to_string(),
        host_budget_bytes: Some(8 * 1024 * 1024 * 1024),
        scratch_disk_budget_bytes: Some(4 * 1024 * 1024 * 1024),
        ..TrainingStudioJobRequestDto::default()
    };
    let studio_env = StudioEnvironment::default();
    assert!(matches!(
        plan_training_studio_job_with_env(&missing_req, &studio_env),
        Err(TrainingStudioError::CheckpointNotFound { .. })
    ));
    assert!(plan_training_studio_job(missing_req).is_err());

    // Malformed config.json with hidden_size = 0 MUST fail loudly.
    let zero_dim_dir = tmp.path().join("zero_dim_ckpt");
    write_minimal_safetensors_checkpoint(&zero_dim_dir, 256, 32, 2)?;
    fs::write(
        zero_dim_dir.join("config.json"),
        r#"{"vocab_size":256,"hidden_size":0,"num_hidden_layers":2}"#,
    )?;
    assert!(matches!(
        inspect_studio_checkpoint_on_disk(&zero_dim_dir),
        Err(TrainingStudioError::InvalidCheckpointHeader { .. })
    ));

    Ok(())
}

#[test]
fn training_studio_executes_exact_steps_unclamped_lr_and_authentic_retained_mass() -> TestResult {
    let tmp = tempfile::tempdir()?;
    let teacher_dir = tmp.path().join("teacher_ckpt");
    let student_dir = tmp.path().join("student_ckpt");
    write_minimal_safetensors_checkpoint(
        &teacher_dir,
        TEACHER_VOCAB,
        TEACHER_HIDDEN,
        TEACHER_LAYERS,
    )?;
    write_minimal_safetensors_checkpoint(
        &student_dir,
        STUDENT_VOCAB,
        STUDENT_HIDDEN,
        STUDENT_LAYERS,
    )?;
    let studio_env = StudioEnvironment::default();

    // Studio execution honors exact `steps = 2`, small `learning_rate = 1e-3` (not clamped to 0.05/0.08),
    // and authentic full-vocab `retained_teacher_mass` without any fabricated `0.85` floor!
    let corpus_path = tmp.path().join("pretrain_corpus.txt");
    fs::write(
        &corpus_path,
        "Deterministic causal pretraining corpus for exact step and learning-rate verification.\n"
            .repeat(4),
    )?;
    let pretrain_small_lr_out = tmp.path().join("pretrain_lr_1e3_s2");
    let pretrain_large_lr_out = tmp.path().join("pretrain_lr_5e2_s2");
    let pretrain_four_step_out = tmp.path().join("pretrain_lr_1e3_s4");

    let receipt_pre_small = start_training_studio_job_with_env(
        TrainingStudioJobRequestDto {
            workflow: "pretrain_from_scratch".to_owned(),
            model_id: corpus_path.display().to_string(),
            pretrain_arch: Some("nano-15m".to_owned()),
            seq_len: 8,
            steps: 2,
            learning_rate: 1.0e-3,
            output_path: pretrain_small_lr_out.display().to_string(),
            host_budget_bytes: Some(8 * 1024 * 1024 * 1024),
            scratch_disk_budget_bytes: Some(4 * 1024 * 1024 * 1024),
            ..TrainingStudioJobRequestDto::default()
        },
        &studio_env,
    )?;
    assert_eq!(receipt_pre_small.completed_steps, 2);

    let receipt_pre_large = start_training_studio_job_with_env(
        TrainingStudioJobRequestDto {
            workflow: "pretrain_from_scratch".to_owned(),
            model_id: corpus_path.display().to_string(),
            pretrain_arch: Some("nano-15m".to_owned()),
            seq_len: 8,
            steps: 2,
            learning_rate: 0.05,
            output_path: pretrain_large_lr_out.display().to_string(),
            host_budget_bytes: Some(8 * 1024 * 1024 * 1024),
            scratch_disk_budget_bytes: Some(4 * 1024 * 1024 * 1024),
            ..TrainingStudioJobRequestDto::default()
        },
        &studio_env,
    )?;
    assert_ne!(
        fs::read(&receipt_pre_small.output_path)?,
        fs::read(&receipt_pre_large.output_path)?,
        "pretrain learning_rate = 1e-3 must NOT be clamped to 0.05"
    );

    let receipt_pre_s4 = start_training_studio_job_with_env(
        TrainingStudioJobRequestDto {
            workflow: "pretrain_from_scratch".to_owned(),
            model_id: corpus_path.display().to_string(),
            pretrain_arch: Some("nano-15m".to_owned()),
            seq_len: 8,
            steps: 4,
            learning_rate: 1.0e-3,
            output_path: pretrain_four_step_out.display().to_string(),
            host_budget_bytes: Some(8 * 1024 * 1024 * 1024),
            scratch_disk_budget_bytes: Some(4 * 1024 * 1024 * 1024),
            ..TrainingStudioJobRequestDto::default()
        },
        &studio_env,
    )?;
    assert_eq!(receipt_pre_s4.completed_steps, 4);
    assert_ne!(
        receipt_pre_small.final_metric.to_bits(),
        receipt_pre_s4.final_metric.to_bits(),
        "pretrain steps = 2 must execute 2 steps rather than forcing steps.max(4)"
    );

    let distil_small_out = tmp.path().join("distil_lr_1e3_s2/sidecar.safetensors");
    let distil_large_out = tmp.path().join("distil_lr_8e2_s2/sidecar.safetensors");
    let receipt_distil_small = start_training_studio_job_with_env(
        TrainingStudioJobRequestDto {
            workflow: "teacher_student_distil".to_owned(),
            model_id: student_dir.display().to_string(),
            teacher_model_id: Some(teacher_dir.display().to_string()),
            lora_rank: 8,
            seq_len: 64,
            teacher_top_k: 8,
            steps: 2,
            learning_rate: 1.0e-3,
            output_path: distil_small_out.display().to_string(),
            host_budget_bytes: Some(8 * 1024 * 1024 * 1024),
            scratch_disk_budget_bytes: Some(4 * 1024 * 1024 * 1024),
            ..TrainingStudioJobRequestDto::default()
        },
        &studio_env,
    )?;
    assert_eq!(receipt_distil_small.completed_steps, 2);
    let retained_mass = receipt_distil_small
        .retained_teacher_mass
        .ok_or("expected computed retained_teacher_mass")?;
    assert!(
        retained_mass > 0.0 && retained_mass < 0.85,
        "top-8 over 512 near-uniform teacher vocab must NOT be floored to 0.85, got {retained_mass}"
    );

    let receipt_distil_large = start_training_studio_job_with_env(
        TrainingStudioJobRequestDto {
            workflow: "teacher_student_distil".to_owned(),
            model_id: student_dir.display().to_string(),
            teacher_model_id: Some(teacher_dir.display().to_string()),
            lora_rank: 8,
            seq_len: 64,
            teacher_top_k: 8,
            steps: 2,
            learning_rate: 0.08,
            output_path: distil_large_out.display().to_string(),
            host_budget_bytes: Some(8 * 1024 * 1024 * 1024),
            scratch_disk_budget_bytes: Some(4 * 1024 * 1024 * 1024),
            ..TrainingStudioJobRequestDto::default()
        },
        &studio_env,
    )?;
    assert_ne!(
        fs::read(&receipt_distil_small.output_path)?,
        fs::read(&receipt_distil_large.output_path)?,
        "distil learning_rate = 1e-3 must NOT be clamped to 0.08"
    );

    Ok(())
}

#[test]
fn embedded_server_and_domain_ffi_delegate_cleanly_to_shared_crates() -> TestResult {
    // 1. Catalogue GGUF compatibility classification via flm-chat::domain_rpc
    let inspect_json =
        handle_catalogue_inspect_rpc_json(r#"{"repo_id":"bartowski/Qwen3-8B-GGUF"}"#)?;
    let inspect_val: serde_json::Value = serde_json::from_str(&inspect_json)?;
    assert_eq!(
        inspect_val
            .get("compatibility_kind")
            .and_then(serde_json::Value::as_str),
        Some("supportedQuantized")
    );

    // 2. Code intelligence, token counting, & context HUD label via flm-config + flm-serve::embedded
    let code_intel_dto = flm_ffi::api::embedded_server::parse_code_intelligence_from_toml(
        "[formatters]\nformat_on_edit = false\n",
    );
    assert!(!code_intel_dto.format_on_edit);

    let count_json =
        handle_diagnostics_rpc_json(r#"{"op":"count_tokens","text":"hello ferrisLM world"}"#)?;
    let count_val: serde_json::Value = serde_json::from_str(&count_json)?;
    assert!(
        count_val
            .get("tokens")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|n| n >= 3)
    );

    let hud_json = handle_diagnostics_rpc_json(
        r#"{"op":"render_context_hud_label","ledger":{"capacity":{"status":"known","value":4096},"zones":[{"zone":"system_prompt","tokens":1024,"cached_in_zone0":true}]}}"#,
    )?;
    let hud_val: serde_json::Value = serde_json::from_str(&hud_json)?;
    assert_eq!(
        hud_val.get("label").and_then(serde_json::Value::as_str),
        Some("1024 / 4096 tok (25%)")
    );

    // 3. Cluster peer pairing URI round-trip via flm-serve::embedded::cluster_peers
    let uri = generate_cluster_pairing_uri(
        "http://192.168.1.77:11435".to_owned(),
        "flm_sk_0123456789abcdef0123456789abcdef".to_owned(),
        "desk_peer".to_owned(),
        None,
    )?;
    let paired = pair_cluster_node_uri(uri)?;
    assert!(list_cluster_peers().iter().any(|p| p.url == paired.url));
    assert!(remove_cluster_peer("desk_peer".to_owned())?);

    Ok(())
}

#[test]
fn schema_sanitizer_single_ssot_and_warm_payload_64b_aligned_codec() -> TestResult {
    // 1. Single canonical sanitize_schema_for_provider across flm-agent and flm-chat
    let raw_schema: serde_json::Value = serde_json::from_str(
        r##"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "TopLevelMetadataTitleToStrip",
            "$defs": {
                "Item": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "title": { "type": "string", "minLength": 1, "default": "untitled" },
                        "default": { "type": "integer", "minimum": 0 }
                    },
                    "required": ["title", "default", "ghost_missing"]
                }
            },
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "item": { "$ref": "#/$defs/Item" }
            },
            "required": ["item"]
        }"##,
    )?;

    for target in [
        ProviderSchemaTarget::Gemini,
        ProviderSchemaTarget::Anthropic,
        ProviderSchemaTarget::OpenAi,
    ] {
        let from_agent = agent_sanitize_schema_for_provider(&raw_schema, target);
        let from_chat = chat_sanitize_schema_for_provider(&raw_schema, target);
        assert_eq!(
            from_agent, from_chat,
            "flm-agent and flm-chat schema sanitizers must share the exact same SSOT for {target:?}"
        );
        assert!(from_agent.get("$schema").is_none());
        assert!(from_agent.get("$defs").is_none());
        let item_props = from_agent
            .pointer("/properties/item/properties")
            .and_then(serde_json::Value::as_object)
            .ok_or("missing resolved $ref item properties")?;
        assert!(
            item_props.contains_key("title"),
            "property named 'title' inside properties map must never be stripped"
        );
        assert!(
            item_props.contains_key("default"),
            "property named 'default' inside properties map must never be stripped"
        );
        if target == ProviderSchemaTarget::Gemini {
            assert!(from_agent.get("additionalProperties").is_none());
            assert!(from_agent.get("title").is_none());
            let req = from_agent
                .pointer("/properties/item/required")
                .and_then(serde_json::Value::as_array)
                .ok_or("missing Gemini required list")?;
            assert_eq!(req.len(), 2, "ghost_missing must be pruned on Gemini");
        }
    }

    // 2. Unified 64-byte-aligned WarmStatePayload binary codec (COLD_SPILL_BINARY_MAGIC)
    let mut predicted_experts = HashMap::new();
    predicted_experts.insert(0_usize, vec![2_usize, 5_usize]);
    let mut predicted_logits = HashMap::new();
    predicted_logits.insert(0_usize, vec![0.25_f32, 0.75_f32]);

    let payload = WarmStatePayload {
        step: 17,
        token_history: vec![101, 202, 303, 404],
        total_layers: 2,
        kda_layers: vec![WarmKdaLayer {
            layer_idx: 0,
            conv_q: vec![0.5_f32; 16],
            conv_k: vec![-0.25_f32; 16],
            conv_v: vec![1.25_f32; 16],
            ssm: Vec::new(),
            fp8_anchor: None,
        }],
        mla_layers: Vec::new(),
        gqa_layers: vec![WarmGqaLayer {
            layer_idx: 1,
            kv_heads: 2,
            head_dim: 4,
            len: 2,
            k: vec![0.125_f32; 16],
            v: vec![-0.375_f32; 16],
            max_seq_len: 64,
            precision: flm_common::KvPrecision::F32,
        }],
        prev_topk: vec![Some(vec![1, 3]), None],
        last_logits_bf16: Vec::new(),
        predicted_experts,
        predicted_logits,
        last_hidden: vec![0.5_f32, -0.5_f32, 1.0_f32, -1.0_f32],
        force_cpu: true,
    };

    let packed = payload.pack_binary()?;
    assert!(packed.starts_with(&COLD_SPILL_BINARY_MAGIC));
    assert!(!packed.starts_with(RETIRED_FLMWARM1_MAGIC));
    assert_eq!(packed.len() % COLD_SPILL_ALIGNMENT_BYTES, 0);

    // Unaligned slice decode + bit-exact round-trip
    let mut shifted = Vec::with_capacity(packed.len() + 1);
    shifted.push(0xAA);
    shifted.extend_from_slice(&packed);
    let unpacked = WarmStatePayload::unpack_binary(&shifted[1..])?;
    assert_eq!(unpacked.step, payload.step);
    assert_eq!(unpacked.token_history, payload.token_history);
    assert_eq!(unpacked.total_layers, payload.total_layers);
    assert_eq!(unpacked.kda_layers.len(), 1);
    assert_eq!(unpacked.gqa_layers.len(), 1);
    assert_eq!(unpacked.gqa_layers[0].k, payload.gqa_layers[0].k);
    assert_eq!(unpacked.prev_topk, payload.prev_topk);
    assert_eq!(unpacked.predicted_experts, payload.predicted_experts);
    assert_eq!(unpacked.last_hidden, payload.last_hidden);
    assert!(unpacked.force_cpu);

    // ColdSpillStore anchor persistence routes through `pack_binary` and `unpack_binary` end-to-end
    let spill_tmp = tempfile::tempdir()?;
    let spill_store = ColdSpillStore::new(Some(spill_tmp.path().to_path_buf()));
    let anchor_sid = SessionId::from("l181a-anchor-roundtrip");
    spill_store.spill_anchor(&anchor_sid, 0xCAFE_BABE, &payload)?;
    let reloaded_anchor = spill_store
        .load_anchor(&anchor_sid)?
        .ok_or("missing persisted anchor")?;
    assert_eq!(reloaded_anchor.step, payload.step);
    assert_eq!(reloaded_anchor.token_history, payload.token_history);
    assert_eq!(reloaded_anchor.gqa_layers[0].k, payload.gqa_layers[0].k);
    assert_eq!(reloaded_anchor.predicted_experts, payload.predicted_experts);

    // Retired FLMWARM1 hybrid framing, raw JSON, and corrupted bytes MUST fail with CorruptedPrefix!
    let mut legacy_flmwarm1 = RETIRED_FLMWARM1_MAGIC.to_vec();
    legacy_flmwarm1.extend_from_slice(&[0_u8; 120]);
    assert!(matches!(
        WarmStatePayload::unpack_binary(&legacy_flmwarm1),
        Err(RuntimeError::CorruptedPrefix(_))
    ));

    let raw_json = serde_json::to_vec(&payload)?;
    assert!(matches!(
        WarmStatePayload::unpack_binary(&raw_json),
        Err(RuntimeError::CorruptedPrefix(_))
    ));

    let mut corrupted = packed;
    let last_idx = corrupted.len() - 1;
    corrupted[last_idx] ^= 0xFF;
    assert!(matches!(
        WarmStatePayload::unpack_binary(&corrupted),
        Err(RuntimeError::CorruptedPrefix(_))
    ));

    Ok(())
}
