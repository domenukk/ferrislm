// verification-level: V5
#![forbid(unsafe_code)]
#![cfg(test)]
//! Acceptance & Conformance Suite for Track L193.A:
//! - **Test 1**: Monotonic `capability_score` across `0.8B < 2B < 4B < 8B < 35B < 120B < 145B`
//!   (`Frontier >= 500`, never `50`).
//! - **Test 2**: Zero-hardcoding structural `StrataPack` fitness with brand-free directory
//!   names (`custom-latent-moe-pack` & `custom-strata-alpha`) proving `can_load() == true` (`Tight`)
//!   under a `3.5 GiB` mobile `load_budget`, `Fit` under a `64 GiB` / `250 GiB` desktop budget,
//!   and `Oom` under `512 MiB` and `< 1.5 GiB` budgets.
//! - **Test 3**: Full 5-slot local auto-population (`Tiny = 0.8B`, `Small = 2B`, `Medium = 8B`,
//!   `Large = 35B`, `XLarge = 145B`) and accurate probed context windows + tier trade-offs in
//!   `format_available_higher_tiers_table` and `render_tier_router_triage_prompt`.
//! - **Test 4**: End-to-end `ChatApp::schedule_conversation_turn_with_pre_agent` routing easy ->
//!   `DirectReplyShortcut` on `Tiny`, moderate tool -> `Medium`, multi-file coding -> `Large`,
//!   frontier engineering -> `XLarge`, and post-escalation fresh-chat spin-down from `XLarge`/`Large`
//!   back to `Tiny`.

use std::{
    collections::HashMap,
    error::Error,
    fmt::Write as _,
    path::Path,
    sync::{Arc, Mutex},
};

use flm_agent::{
    BackendCaps, ExecutionPath, GenerateFuture, GenerateRequest, InferenceBackend, Role,
    TokenCount, TokenEvent,
    backend::{GenerationHandle, NextEventFuture},
    prompts::render_tier_router_triage_prompt,
};
use flm_chat::{
    BackendTarget, ChatApp, ChatConfig, ModelCard, PresetId, UserInput,
    app::{LocalModelMountFuture, LocalModelMounter},
    catalogue::{ModelEntry, ModelStatus},
    tier_router::{auto_populate_local_tier_slots, format_available_higher_tiers_table},
};
use flm_common::{
    constants::{GIB, MIB},
    model_fitness::{
        FRONTIER_MODEL_WEIGHT_FLOOR_BYTES, FitnessVerdict, evaluate_model_fitness,
        evaluate_model_fitness_with_resident_floor,
    },
};
use flm_config::{
    ModelTiersConfig,
    tiers::{ActiveTierRoster, ModelTierSlot, TurnCloudPolicy, TurnRoutingDirective},
};

struct RawGgufTensor<'a> {
    name: &'a str,
    dims: &'a [u64],
    ggml_type: u32,
    bytes: Vec<u8>,
}

struct SkeletonBuildSpec<'a> {
    arch: &'a str,
    layers: u32,
    context_len: u32,
    n_embd: u32,
    n_experts: u32,
    n_experts_used: u32,
    expert_ff: u32,
}

fn build_gguf_v3_skeleton(
    spec: &SkeletonBuildSpec<'_>,
    tensors: &[RawGgufTensor<'_>],
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&7u64.to_le_bytes());

    let push_str = |buf: &mut Vec<u8>, s: &str| {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    };
    let push_u32_kv = |buf: &mut Vec<u8>, key: &str, val: u32| {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };

    let arch = spec.arch;
    push_str(&mut out, "general.architecture");
    out.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut out, arch);

    push_u32_kv(&mut out, &format!("{arch}.block_count"), spec.layers);
    push_u32_kv(
        &mut out,
        &format!("{arch}.context_length"),
        spec.context_len,
    );
    push_u32_kv(&mut out, &format!("{arch}.embedding_length"), spec.n_embd);
    push_u32_kv(&mut out, &format!("{arch}.expert_count"), spec.n_experts);
    push_u32_kv(
        &mut out,
        &format!("{arch}.expert_used_count"),
        spec.n_experts_used,
    );
    push_u32_kv(
        &mut out,
        &format!("{arch}.expert_feed_forward_length"),
        spec.expert_ff,
    );

    let mut rel_off = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for t in tensors {
        offsets.push(rel_off);
        push_str(&mut out, t.name);
        let ndims = u32::try_from(t.dims.len())?;
        out.extend_from_slice(&ndims.to_le_bytes());
        for &d in t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ggml_type.to_le_bytes());
        out.extend_from_slice(&(rel_off as u64).to_le_bytes());
        rel_off = (rel_off + t.bytes.len()).next_multiple_of(32);
    }

    let data_start = out.len().next_multiple_of(32);
    out.resize(data_start + rel_off, 0u8);
    for (t, &off) in tensors.iter().zip(offsets.iter()) {
        if let Some(dst) = out.get_mut(data_start + off..data_start + off + t.bytes.len()) {
            dst.copy_from_slice(&t.bytes);
        }
    }
    Ok(out)
}

fn write_strata_pack_fixture_with_params(
    dir: &Path,
    declared_params: &str,
    declared_active_params: &str,
    context_len: u32,
) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(dir.join("tokenizer"))?;
    std::fs::create_dir_all(dir.join("scales"))?;

    let skeleton = build_gguf_v3_skeleton(
        &SkeletonBuildSpec {
            arch: "qwen4exp",
            layers: 48,
            context_len,
            n_embd: 256,
            n_experts: 64,
            n_experts_used: 10,
            expert_ff: 128,
        },
        &[
            RawGgufTensor {
                name: "token_embd.weight",
                dims: &[256, 512],
                ggml_type: 8,
                bytes: vec![0x11; 4 * 34 * 512],
            },
            RawGgufTensor {
                name: "output.weight",
                dims: &[256, 512],
                ggml_type: 8,
                bytes: vec![0x22; 4 * 34 * 512],
            },
        ],
    )?;

    let model_json = format!(
        r#"{{"architecture":"latent sparse","params":"{declared_params}","active_params":"{declared_active_params}","layers":48,"experts":64,"experts_per_token":"10 routed + 1 shared","latent_dim":256,"context":{context_len},"build":"Q3_K","pack_format":"strata pack index v3"}}"#
    );
    let mut native_txt =
        String::from("# strata native experts v6: Q3_K (expert_embd 256, expert_ff 128)\n");
    for l in 0..48u64 {
        let off = l * 64 * 512;
        writeln!(&mut native_txt, "{l} 11 20 {off} 512")?;
    }

    std::fs::write(dir.join("model.json"), model_json.as_bytes())?;
    std::fs::write(dir.join("index.txt"), b"# strata pack index v3\n")?;
    std::fs::write(dir.join("native_experts.txt"), native_txt.as_bytes())?;
    std::fs::write(dir.join("model-skeleton.gguf"), &skeleton)?;
    std::fs::write(dir.join("experts.bin"), vec![0x5Au8; 8_192])?;
    std::fs::write(dir.join("labels.bin"), vec![0x01u8; 1_024])?;
    std::fs::write(dir.join("latent_dense_q4.bin"), vec![0x33u8; 2_048])?;
    std::fs::write(
        dir.join("tokenizer/tokenizer.json"),
        br#"{"version":"1.0","model":{"type":"BPE"}}"#,
    )?;
    std::fs::write(dir.join("scales/l0.f32"), vec![0u8; 512])?;
    Ok(())
}

fn write_safetensors_fixture_dir(
    dir: &Path,
    arch: &str,
    model_type: &str,
    layers: usize,
    max_pos: usize,
) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(dir)?;
    let cfg = format!(
        r#"{{"architectures":["{arch}"],"model_type":"{model_type}","num_hidden_layers":{layers},"max_position_embeddings":{max_pos}}}"#
    );
    std::fs::write(dir.join("config.json"), cfg.as_bytes())?;
    std::fs::write(dir.join("model.safetensors"), b"dummy_weights")?;
    Ok(())
}

#[test]
fn test_1_monotonic_capability_score_across_0_8b_through_145b() {
    let desktop_budget = 256 * GIB;
    let ladder = [
        ("qwen3.5-0.8b", 652_092_491_u64),
        ("qwen3.5-2b", 1_550_000_000_u64),
        ("qwen3.5-4b", 2_650_000_000_u64),
        ("edge0-8b", 4_572_765_449_u64),
        ("edge0-35b", 19_250_000_000_u64),
        ("edge0-120b", 98_204_726_886_u64),
        ("edge0-145b", 114_106_531_020_u64),
    ];

    let mut prev_disk_score = 0_u32;
    let mut prev_name_score = 0_u32;
    for (id, bytes) in ladder {
        let fit_disk = evaluate_model_fitness(id, bytes, None, desktop_budget);
        let fit_name = evaluate_model_fitness(id, 0, None, desktop_budget);
        assert!(
            fit_disk.capability_score > prev_disk_score,
            "capability_score must increase strictly across ladder at {id}: {} <= {prev_disk_score}",
            fit_disk.capability_score
        );
        assert!(
            fit_name.capability_score > prev_name_score,
            "name-inferred capability_score must increase strictly across ladder at {id}: {} <= {prev_name_score}",
            fit_name.capability_score
        );
        if bytes >= FRONTIER_MODEL_WEIGHT_FLOOR_BYTES {
            assert!(
                fit_disk.capability_score >= 500,
                "Frontier {id} must score >= 500 (never 50), got {}",
                fit_disk.capability_score
            );
            assert!(fit_name.capability_score >= 500);
            assert!(fit_disk.is_frontier);
        }
        prev_disk_score = fit_disk.capability_score;
        prev_name_score = fit_name.capability_score;
    }
}

#[test]
fn test_2_zero_hardcoding_structural_strata_pack_fitness_across_device_budgets()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;

    // 1. Neutral directory name `custom-latent-moe-pack` (24 GiB pack: Fit on 64 GiB Desktop, Tight on 3.5 GiB Mobile, Oom on 512 MiB)
    let pack_dir_a = temp.path().join("custom-latent-moe-pack");
    write_strata_pack_fixture_with_params(&pack_dir_a, "48B", "6B", 262_144)?;
    let entry_a = ModelEntry::new(
        "custom-latent-moe-pack",
        pack_dir_a,
        ModelStatus::Ready,
        24 * GIB,
        None,
    );
    let floor_a = ModelCard::structural_resident_min_bytes(&entry_a)
        .ok_or("expected structural LowRamStream floor for StrataPack")?;
    assert!(
        floor_a > 512 * MIB && floor_a < 1_228 * MIB,
        "expected LowRamStream floor strictly < 1.2 GiB, got {floor_a}"
    );
    assert_eq!(
        ModelCard::lookup_probed_max_context("custom-latent-moe-pack"),
        Some(262_144)
    );

    let fit_mobile = evaluate_model_fitness_with_resident_floor(
        &entry_a.id,
        entry_a.disk_usage_bytes,
        entry_a.spec.as_ref(),
        Some(floor_a),
        3_584 * MIB,
    );
    assert!(fit_mobile.can_load(), "{fit_mobile:?}");
    assert_eq!(fit_mobile.verdict, FitnessVerdict::Tight);
    assert!(fit_mobile.is_frontier);
    assert!(fit_mobile.capability_score >= 500);

    let fit_desktop_64g = evaluate_model_fitness_with_resident_floor(
        &entry_a.id,
        entry_a.disk_usage_bytes,
        entry_a.spec.as_ref(),
        Some(floor_a),
        64 * GIB,
    );
    assert!(fit_desktop_64g.can_load(), "{fit_desktop_64g:?}");
    assert_eq!(fit_desktop_64g.verdict, FitnessVerdict::Fit);
    assert_eq!(
        fit_mobile.capability_score,
        fit_desktop_64g.capability_score
    );

    let fit_oom_512m = evaluate_model_fitness_with_resident_floor(
        &entry_a.id,
        entry_a.disk_usage_bytes,
        entry_a.spec.as_ref(),
        Some(floor_a),
        512 * MIB,
    );
    assert!(!fit_oom_512m.can_load());
    assert_eq!(fit_oom_512m.verdict, FitnessVerdict::Oom);
    assert!(fit_oom_512m.shortfall_bytes > 0);

    // 2. Neutral non-model-named directory `custom-strata-alpha` with ZERO `moe`, `a3b`, or `a4b` substrings (`98 GiB` pack)
    let pack_dir_b = temp.path().join("custom-strata-alpha");
    write_strata_pack_fixture_with_params(&pack_dir_b, "120B", "10B", 262_144)?;
    let entry_b = ModelEntry::new(
        "custom-strata-alpha",
        pack_dir_b,
        ModelStatus::Ready,
        98 * GIB,
        None,
    );
    let floor_b = ModelCard::structural_resident_min_bytes(&entry_b)
        .ok_or("expected structural floor for custom-strata-alpha")?;

    let fit_b_mobile_2_2g = evaluate_model_fitness_with_resident_floor(
        &entry_b.id,
        entry_b.disk_usage_bytes,
        entry_b.spec.as_ref(),
        Some(floor_b),
        2_252 * MIB,
    );
    assert!(fit_b_mobile_2_2g.can_load());
    assert_eq!(fit_b_mobile_2_2g.verdict, FitnessVerdict::Tight);

    let fit_b_desktop_250g = evaluate_model_fitness_with_resident_floor(
        &entry_b.id,
        entry_b.disk_usage_bytes,
        entry_b.spec.as_ref(),
        Some(floor_b),
        250 * GIB,
    );
    assert_eq!(fit_b_desktop_250g.verdict, FitnessVerdict::Fit);

    let fit_b_tiny_1_4g = evaluate_model_fitness_with_resident_floor(
        &entry_b.id,
        entry_b.disk_usage_bytes,
        entry_b.spec.as_ref(),
        Some(floor_b),
        1_400 * MIB,
    );
    assert!(!fit_b_tiny_1_4g.can_load());
    assert_eq!(fit_b_tiny_1_4g.verdict, FitnessVerdict::Oom);

    Ok(())
}

#[test]
fn test_3_full_five_slot_local_tier_auto_population_and_triage_table() -> Result<(), Box<dyn Error>>
{
    let temp = tempfile::tempdir()?;
    let models_dir = temp.path().join("models");

    let tiny_dir = models_dir.join("qwen3.5-0.8b");
    write_safetensors_fixture_dir(
        &tiny_dir,
        "Qwen3_5ForConditionalGeneration",
        "qwen3_5",
        28,
        32_768,
    )?;
    let small_dir = models_dir.join("qwen3.5-2b");
    write_safetensors_fixture_dir(
        &small_dir,
        "Qwen3_5ForConditionalGeneration",
        "qwen3_5",
        28,
        32_768,
    )?;
    let medium_dir = models_dir.join("edge0-8b");
    write_safetensors_fixture_dir(
        &medium_dir,
        "BailingMoeV3ForCausalLM",
        "bailing_moe",
        24,
        32_768,
    )?;
    let workhorse_dir = models_dir.join("edge0-35b");
    write_safetensors_fixture_dir(
        &workhorse_dir,
        "Qwen3_5MoeForConditionalGeneration",
        "qwen3_5_moe",
        40,
        131_072,
    )?;
    let strata_runner_up_dir = models_dir.join("edge0-120b");
    write_strata_pack_fixture_with_params(&strata_runner_up_dir, "120B", "10B", 262_144)?;
    let flagship_dir = models_dir.join("edge0-145b");
    write_strata_pack_fixture_with_params(&flagship_dir, "145B", "12B", 262_144)?;

    for two_b_disk_bytes in [1_150_000_000_u64, 1_550_000_000_u64] {
        let entries = vec![
            ModelEntry::new(
                "qwen3.5-0.8b",
                tiny_dir.clone(),
                ModelStatus::Ready,
                652_092_491,
                None,
            ),
            ModelEntry::new(
                "qwen3.5-2b",
                small_dir.clone(),
                ModelStatus::Ready,
                two_b_disk_bytes,
                None,
            ),
            ModelEntry::new(
                "edge0-8b",
                medium_dir.clone(),
                ModelStatus::Ready,
                4_572_765_449,
                None,
            ),
            ModelEntry::new(
                "edge0-35b",
                workhorse_dir.clone(),
                ModelStatus::Ready,
                19_250_000_000,
                None,
            ),
            ModelEntry::new(
                "edge0-120b",
                strata_runner_up_dir.clone(),
                ModelStatus::Ready,
                98_204_726_886,
                None,
            ),
            ModelEntry::new(
                "edge0-145b",
                flagship_dir.clone(),
                ModelStatus::Ready,
                114_106_531_020,
                None,
            ),
        ];

        for load_budget in [64 * GIB, 250 * GIB] {
            let tiers_cfg = ModelTiersConfig::default();
            let mut roster = ActiveTierRoster::default();
            auto_populate_local_tier_slots(&tiers_cfg, &mut roster, &entries, load_budget);
            assert_eq!(
                roster.tiny.as_deref(),
                Some("qwen3.5-0.8b"),
                "two_b={two_b_disk_bytes}, budget={load_budget}"
            );
            assert_eq!(
                roster.small.as_deref(),
                Some("qwen3.5-2b"),
                "two_b={two_b_disk_bytes}, budget={load_budget}"
            );
            assert_eq!(
                roster.medium.as_deref(),
                Some("edge0-8b"),
                "two_b={two_b_disk_bytes}, budget={load_budget}"
            );
            assert_eq!(
                roster.large.as_deref(),
                Some("edge0-35b"),
                "two_b={two_b_disk_bytes}, budget={load_budget}"
            );
            assert_eq!(
                roster.xlarge.as_deref(),
                Some("edge0-145b"),
                "two_b={two_b_disk_bytes}, budget={load_budget}"
            );
        }
    }

    let higher = vec![
        (ModelTierSlot::Small, "qwen3.5-2b".to_owned()),
        (ModelTierSlot::Medium, "edge0-8b".to_owned()),
        (ModelTierSlot::Large, "edge0-35b".to_owned()),
        (ModelTierSlot::XLarge, "edge0-145b".to_owned()),
    ];
    let table = format_available_higher_tiers_table(
        &higher,
        &ModelTiersConfig::default(),
        Some("edge0-8b"),
        true,
    );
    assert!(table.contains(ModelTierSlot::Small.best_for()), "{table}");
    assert!(table.contains(ModelTierSlot::Medium.best_for()), "{table}");
    assert!(table.contains(ModelTierSlot::Large.best_for()), "{table}");
    assert!(table.contains(ModelTierSlot::XLarge.best_for()), "{table}");
    assert!(
        table.contains("| 32k |"),
        "expected probed 32k context in:\n{table}"
    );
    assert!(
        table.contains("| 128k |"),
        "expected probed 128k context in:\n{table}"
    );
    assert!(
        table.contains("| 256k |"),
        "expected probed 256k context in:\n{table}"
    );

    let rendered =
        render_tier_router_triage_prompt("tiny", "qwen3.5-0.8b", &table, "List files in src/")?;
    assert!(rendered.contains("SMALLEST sufficient tier"), "{rendered}");

    Ok(())
}

#[derive(Debug)]
struct SingleChunkHandle(Option<String>);

impl GenerationHandle for SingleChunkHandle {
    fn next_event(&mut self) -> NextEventFuture<'_> {
        let next = self
            .0
            .take()
            .map(|t| TokenEvent::content_with_token_id(t, Some(1)));
        Box::pin(async move { next })
    }

    fn abort(&mut self) {}
}

#[derive(Debug)]
struct TierAwareMockBackend {
    model_id: String,
    streams_weights: Option<bool>,
    caps: BackendCaps,
    triage_calls: Mutex<Vec<String>>,
}

impl TierAwareMockBackend {
    fn new(model_id: &str, streams_weights: Option<bool>) -> Arc<Self> {
        Arc::new(Self {
            model_id: model_id.to_owned(),
            streams_weights,
            caps: BackendCaps {
                max_context_length: TokenCount::new(65_536),
                supports_reasoning: true,
                supports_tools: true,
                execution_path: ExecutionPath::GpuVulkan,
            },
            triage_calls: Mutex::new(Vec::new()),
        })
    }
}

impl InferenceBackend for TierAwareMockBackend {
    fn caps(&self) -> &BackendCaps {
        &self.caps
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn streams_weights_from_storage(&self) -> Option<bool> {
        self.streams_weights
    }

    fn generate(&self, req: GenerateRequest) -> GenerateFuture<'_> {
        let all_text: String = req
            .messages
            .iter()
            .filter(|m| m.role == Role::User)
            .flat_map(|m| {
                m.content.iter().filter_map(|p| match p {
                    flm_agent::ContentPart::Text(t) => Some(t.as_str()),
                    _ => None,
                })
            })
            .collect::<Vec<_>>()
            .join("\n");
        self.triage_calls
            .lock()
            .expect("lock triage_calls")
            .push(all_text.clone());

        let reply = if all_text.contains("[EASY]") {
            r#"{"action":"direct_reply","complexity":"trivial","response":"12"}"#.to_owned()
        } else if all_text.contains("[MODERATE_TOOL]") {
            r#"{"action":"route_to_tier","complexity":"moderate","target_tier":"medium","thinking_mode":"normal","reason":"single-file tool check"}"#.to_owned()
        } else if all_text.contains("[COMPLEX_MULTI_FILE]") {
            r#"{"action":"route_to_tier","complexity":"high","target_tier":"large","thinking_mode":"deep","reason":"multi-crate refactor"}"#.to_owned()
        } else {
            r#"{"action":"route_to_tier","complexity":"high","target_tier":"xlarge","thinking_mode":"deep","reason":"frontier architecture & formal proof"}"#.to_owned()
        };

        Box::pin(async move {
            let handle: Box<dyn GenerationHandle> = Box::new(SingleChunkHandle(Some(reply)));
            Ok(handle)
        })
    }
}

#[derive(Debug)]
struct RecordingLocalMounter {
    backends: HashMap<String, Arc<TierAwareMockBackend>>,
    mounted_history: Mutex<Vec<String>>,
}

impl RecordingLocalMounter {
    fn new(backends: HashMap<String, Arc<TierAwareMockBackend>>) -> Arc<Self> {
        Arc::new(Self {
            backends,
            mounted_history: Mutex::new(Vec::new()),
        })
    }
}

impl LocalModelMounter for RecordingLocalMounter {
    fn mount_local_model<'a>(
        &'a self,
        app: &'a ChatApp,
        model_id: &'a str,
    ) -> LocalModelMountFuture<'a> {
        Box::pin(async move {
            let Some(backend) = self.backends.get(model_id).cloned() else {
                return Ok(false);
            };
            let dyn_backend: Arc<dyn InferenceBackend> = backend;
            app.switch_backend(BackendTarget::Local(dyn_backend))?;
            self.mounted_history
                .lock()
                .expect("lock mounted_history")
                .push(model_id.to_owned());
            Ok(true)
        })
    }
}

#[tokio::test]
async fn test_4_end_to_end_chat_app_auto_routing_and_post_escalation_spin_down()
-> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let store_dir = temp.path().join("store");
    let models_dir = temp.path().join("models");

    write_safetensors_fixture_dir(
        &models_dir.join("qwen3.5-0.8b"),
        "Qwen3_5ForConditionalGeneration",
        "qwen3_5",
        28,
        32_768,
    )?;
    write_safetensors_fixture_dir(
        &models_dir.join("qwen3.5-2b"),
        "Qwen3_5ForConditionalGeneration",
        "qwen3_5",
        28,
        32_768,
    )?;
    write_safetensors_fixture_dir(
        &models_dir.join("edge0-8b"),
        "BailingMoeV3ForCausalLM",
        "bailing_moe",
        24,
        32_768,
    )?;
    write_safetensors_fixture_dir(
        &models_dir.join("edge0-35b"),
        "Qwen3_5MoeForConditionalGeneration",
        "qwen3_5_moe",
        40,
        131_072,
    )?;
    write_strata_pack_fixture_with_params(&models_dir.join("edge0-120b"), "120B", "10B", 262_144)?;
    write_strata_pack_fixture_with_params(&models_dir.join("edge0-145b"), "145B", "12B", 262_144)?;

    let tiny_backend = TierAwareMockBackend::new("qwen3.5-0.8b", Some(false));
    let small_backend = TierAwareMockBackend::new("qwen3.5-2b", Some(false));
    let medium_backend = TierAwareMockBackend::new("edge0-8b", Some(false));
    let workhorse_backend = TierAwareMockBackend::new("edge0-35b", Some(true));
    let flagship_backend = TierAwareMockBackend::new("edge0-145b", Some(true));

    let mut backend_map = HashMap::new();
    backend_map.insert("qwen3.5-0.8b".to_owned(), tiny_backend.clone());
    backend_map.insert("qwen3.5-2b".to_owned(), small_backend);
    backend_map.insert("edge0-8b".to_owned(), medium_backend);
    backend_map.insert("edge0-35b".to_owned(), workhorse_backend);
    backend_map.insert("edge0-145b".to_owned(), flagship_backend);

    let mut cfg = ChatConfig::new(&store_dir);
    cfg.auto_title = false;
    cfg.models_dir = Some(models_dir);
    let dyn_tiny: Arc<dyn InferenceBackend> = tiny_backend;
    let app = ChatApp::open(cfg, dyn_tiny).await?;
    let mounter = RecordingLocalMounter::new(backend_map);
    app.set_local_model_mounter(Some(mounter));

    let conv = app.create(PresetId::new("assistant")).await?;
    assert_ne!(conv.as_str(), "");

    let snap = app.capture_scheduler_runtime_snapshot().await;
    assert_eq!(snap.roster.tiny.as_deref(), Some("qwen3.5-0.8b"));
    assert_eq!(snap.roster.small.as_deref(), Some("qwen3.5-2b"));
    assert_eq!(snap.roster.medium.as_deref(), Some("edge0-8b"));
    assert_eq!(snap.roster.large.as_deref(), Some("edge0-35b"));
    assert_eq!(snap.roster.xlarge.as_deref(), Some("edge0-145b"));

    let directive = TurnRoutingDirective::SmartSchedule {
        cloud_policy: TurnCloudPolicy::DisableCloud,
    };

    // 1. Easy prompt -> DirectReplyShortcut on Tiny (`qwen3.5-0.8b`)
    let easy_plan = app
        .schedule_conversation_turn_with_pre_agent(
            &UserInput::text("[EASY] What is 7 + 5?"),
            None,
            directive.clone(),
            24,
        )
        .await?;
    assert_eq!(easy_plan.final_tier, Some(ModelTierSlot::Tiny));
    assert_eq!(easy_plan.final_model_id, "qwen3.5-0.8b");
    assert_eq!(
        easy_plan
            .direct_reply_shortcut
            .as_ref()
            .map(|s| s.text.as_str()),
        Some("12")
    );

    // 2. Moderate tool prompt -> Medium (`edge0-8b`)
    let mod_plan = app
        .schedule_conversation_turn_with_pre_agent(
            &UserInput::text("[MODERATE_TOOL] Grep TODO in src/main.rs"),
            None,
            directive.clone(),
            48,
        )
        .await?;
    assert_eq!(mod_plan.final_tier, Some(ModelTierSlot::Medium));
    assert_eq!(mod_plan.final_model_id, "edge0-8b");
    assert!(mod_plan.direct_reply_shortcut.is_none());

    // 3. Multi-file coding prompt -> Large (`edge0-35b`)
    let large_plan = app
        .schedule_conversation_turn_with_pre_agent(
            &UserInput::text("[COMPLEX_MULTI_FILE] Refactor scheduler across 4 crates"),
            None,
            directive.clone(),
            96,
        )
        .await?;
    assert_eq!(large_plan.final_tier, Some(ModelTierSlot::Large));
    assert_eq!(large_plan.final_model_id, "edge0-35b");

    // 4. Complex architecture & proof prompt -> XLarge (`edge0-145b`)
    let xl_plan = app
        .schedule_conversation_turn_with_pre_agent(
            &UserInput::text("[FRONTIER_PROOF] Prove convergence and design distributed consensus"),
            None,
            directive.clone(),
            128,
        )
        .await?;
    assert_eq!(xl_plan.final_tier, Some(ModelTierSlot::XLarge));
    assert_eq!(xl_plan.final_model_id, "edge0-145b");

    // 5. Post-escalation fresh-chat spin-down from sole-mounted XLarge (`edge0-145b`) AND Large (`edge0-35b`) back to Tiny (`qwen3.5-0.8b`)!
    for (idx, heavy_id) in ["edge0-145b", "edge0-35b"].into_iter().enumerate() {
        let fresh_heavy = TierAwareMockBackend::new(heavy_id, Some(true));
        let fresh_tiny = TierAwareMockBackend::new("qwen3.5-0.8b", Some(false));
        let mut spindown_map = HashMap::new();
        spindown_map.insert("qwen3.5-0.8b".to_owned(), fresh_tiny.clone());
        let spindown_mounter = RecordingLocalMounter::new(spindown_map);

        let mut spindown_cfg = ChatConfig::new(temp.path().join(format!("store_spindown_{idx}")));
        spindown_cfg.auto_title = false;
        spindown_cfg.models_dir = Some(temp.path().join("models"));
        let dyn_heavy: Arc<dyn InferenceBackend> = fresh_heavy.clone();
        let spindown_app = ChatApp::open(spindown_cfg, dyn_heavy).await?;
        spindown_app.set_local_model_mounter(Some(spindown_mounter.clone()));

        let spindown_plan = spindown_app
            .schedule_conversation_turn_with_pre_agent(
                &UserInput::text("[EASY] Fresh chat quick check"),
                None,
                directive.clone(),
                20,
            )
            .await?;
        assert_eq!(
            spindown_plan.final_tier,
            Some(ModelTierSlot::Tiny),
            "fresh chat while {heavy_id} was mounted must spin down to Tiny"
        );
        assert_eq!(spindown_plan.final_model_id, "qwen3.5-0.8b");
        assert!(
            spindown_plan.direct_reply_shortcut.is_some(),
            "trivial fresh-chat turn after spin-down from {heavy_id} must answer via DirectReplyShortcut"
        );
        let history = spindown_mounter
            .mounted_history
            .lock()
            .expect("lock mounted_history")
            .clone();
        assert_eq!(
            history,
            vec!["qwen3.5-0.8b".to_owned()],
            "mounter must swap from {heavy_id} down to qwen3.5-0.8b for triage"
        );
        assert_eq!(
            fresh_heavy.triage_calls.lock().expect("lock heavy").len(),
            0,
            "heavy model {heavy_id} must NOT run pre-agent triage on fresh chat"
        );
        assert_eq!(
            fresh_tiny.triage_calls.lock().expect("lock tiny").len(),
            1,
            "Tiny model must execute pre-agent triage after spin-down"
        );
    }

    Ok(())
}
