#![forbid(unsafe_code)]
//! Shared test environment, real-checkpoint discovery, and turn/wave runners for `Track L193.C`.

pub(crate) mod backends;

use std::{
    collections::HashMap,
    error::Error,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

pub(crate) use backends::{
    LiveOnDemandLocalMounter, LiveStrataAgentBackend, MounterConfig, ObservedLocalGpuBackend,
    lock_unpoisoned,
};
use flm_agent::{
    Tool,
    tools::spawn_subagent::{SpawnSubagentTool, SubagentWaveOutput},
};
use flm_chat::{
    ChatApp, ChatConfig, ChatEvent, Preset, PresetId, ThinkingMode, UserInput,
    app::LocalModelMounter,
    catalogue::ModelEntry,
    types::{TurnStats, Usage},
};
use flm_common::{
    constants::{GIB, MIB},
    memory_budget::StrataResidencyMode,
};
use flm_config::tiers::{ActiveTierRoster, ModelSelector, TurnCloudPolicy};
use flm_engine::strata_exec::{
    StrataExpertFormat, SyntheticStrataOptions, write_synthetic_strata_pack,
};
use gpu_compute::ComputeDevice;

const ENV_FLM_MODELS_DIR: &str = "FLM_MODELS_DIR";
const REL_MODELS_DIR: &str = "models";
const REL_WORKSPACE_MODELS_DIR: &str = "../../models";
const ANDROID_TMP_MODELS_DIR: &str = "/data/local/tmp/models";
const FIXTURE_MANIFEST_FILE: &str = "fixture_manifest.json";
pub(crate) const CONFIG_JSON_FILE: &str = "config.json";
pub(crate) const DESKTOP_LOAD_BUDGET_BYTES: u64 = 250 * GIB;
pub(crate) const MOBILE_UMA_LOAD_BUDGET_BYTES: u64 = 11_673 * MIB;
pub(crate) const MIN_REAL_LADDER_MODELS: usize = 5;
pub(crate) const DEFAULT_STRATA_TURN_MAX_TOKENS: usize = 96;
pub(crate) const DESKTOP_CONTEXT_CAP: usize = 4_096;
pub(crate) const MOBILE_CONTEXT_CAP: usize = 2_048;
pub(crate) const MOBILE_STREAM_SLOTS: usize = 256;
pub(crate) const SUBAGENT_STEP_MAX_TOKENS: usize = 48;
const AUTO_PRESET_ID: &str = "l193c_auto_preset";

pub(crate) struct CleanModelsView {
    pub(crate) _temp: tempfile::TempDir,
    pub(crate) models_dir: PathBuf,
    pub(crate) is_real_checkpoints: bool,
}

fn discover_real_models_root() -> Option<PathBuf> {
    let mut candidates = Vec::with_capacity(4);
    match std::env::var(ENV_FLM_MODELS_DIR) {
        Ok(env_val) if !env_val.trim().is_empty() => {
            candidates.push(PathBuf::from(env_val.trim()));
        }
        Ok(_empty) => {}
        Err(err) => tracing::trace!(error = %err, "FLM_MODELS_DIR unset"),
    }
    candidates.extend([
        PathBuf::from(REL_MODELS_DIR),
        PathBuf::from(REL_WORKSPACE_MODELS_DIR),
        PathBuf::from(ANDROID_TMP_MODELS_DIR),
    ]);
    for root in candidates {
        let Ok(rd) = std::fs::read_dir(&root) else {
            continue;
        };
        let real_dirs = rd
            .filter_map(Result::ok)
            .filter(|e| match e.file_type() {
                Ok(ft) => ft.is_dir(),
                Err(_err) => false,
            })
            .map(|e| e.path())
            .filter(|p| !p.join(FIXTURE_MANIFEST_FILE).is_file())
            .filter(|p| p.join(CONFIG_JSON_FILE).is_file() || flm_get::is_strata_pack_dir(p))
            .count();
        if real_dirs >= MIN_REAL_LADDER_MODELS {
            return Some(root);
        }
    }
    None
}

fn build_ci_fallback_models_fixture(models_dir: &Path) -> Result<(), Box<dyn Error>> {
    std::fs::create_dir_all(models_dir)?;
    for (sub, arch, mtype, layers, ctx, bytes) in [
        (
            "dense-0.8b",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            28_usize,
            32_768_usize,
            650_000_000_u64,
        ),
        (
            "dense-2b",
            "Qwen3_5ForConditionalGeneration",
            "qwen3_5",
            28,
            32_768,
            1_550_000_000,
        ),
        (
            "moe-8b",
            "BailingMoeV3ForCausalLM",
            "bailing_moe",
            24,
            32_768,
            4_570_000_000,
        ),
        (
            "moe-35b",
            "Qwen3_5MoeForConditionalGeneration",
            "qwen3_5_moe",
            40,
            131_072,
            19_250_000_000,
        ),
    ] {
        let d = models_dir.join(sub);
        std::fs::create_dir_all(&d)?;
        let cfg = format!(
            r#"{{"architectures":["{arch}"],"model_type":"{mtype}","num_hidden_layers":{layers},"max_position_embeddings":{ctx}}}"#
        );
        std::fs::write(d.join(CONFIG_JSON_FILE), cfg.as_bytes())?;
        std::fs::File::create(d.join("model.safetensors"))?.set_len(bytes)?;
    }
    for (slug, params, active, sparse_len) in [
        ("strata-120b", "120B", "10B", 88_000_000_000_u64),
        ("strata-145b", "145B", "12B", 102_000_000_000_u64),
    ] {
        let d = models_dir.join(slug);
        write_synthetic_strata_pack(
            &d,
            SyntheticStrataOptions {
                expert_format: StrataExpertFormat::Q3kIq4Nl,
                seed: 42,
                nvfp4_ple: false,
            },
        )?;
        let model_json = format!(
            r#"{{"architecture":"latent sparse","params":"{params}","active_params":"{active}","layers":48,"experts":512,"experts_per_token":"10 routed + 1 shared","latent_dim":1792,"context":262144,"build":"Q3_K","pack_format":"strata pack index v3"}}"#
        );
        std::fs::write(d.join("model.json"), model_json.as_bytes())?;
        std::fs::OpenOptions::new()
            .write(true)
            .open(d.join("experts.bin"))?
            .set_len(sparse_len)?;
    }
    Ok(())
}

pub(crate) fn prepare_clean_models_view() -> Result<CleanModelsView, Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let view_dir = temp.path().join("models_view");
    std::fs::create_dir_all(&view_dir)?;
    if let Some(real_root) = discover_real_models_root() {
        for entry_res in std::fs::read_dir(&real_root)? {
            let entry = entry_res?;
            if !entry.file_type()?.is_dir() {
                continue;
            }
            let src_path = entry.path();
            if src_path.join(FIXTURE_MANIFEST_FILE).is_file() {
                continue;
            }
            if !src_path.join(CONFIG_JSON_FILE).is_file() && !flm_get::is_strata_pack_dir(&src_path)
            {
                continue;
            }
            let canon = std::fs::canonicalize(&src_path)?;
            let link_dst = view_dir.join(entry.file_name());
            #[cfg(unix)]
            std::os::unix::fs::symlink(&canon, &link_dst)?;
            #[cfg(windows)]
            std::os::windows::fs::symlink_dir(&canon, &link_dst)?;
        }
        return Ok(CleanModelsView {
            _temp: temp,
            models_dir: view_dir,
            is_real_checkpoints: true,
        });
    }
    build_ci_fallback_models_fixture(&view_dir)?;
    Ok(CleanModelsView {
        _temp: temp,
        models_dir: view_dir,
        is_real_checkpoints: false,
    })
}

pub(crate) fn select_hardware_gpu_device() -> Result<Arc<dyn ComputeDevice>, Box<dyn Error>> {
    let dev =
        flm_engine::device::select_compute_device(flm_engine::device::DevicePreference::Auto)?;
    assert_ne!(
        dev.name(),
        "cpu",
        "live L193.C test requires hardware GPU, got CPU device"
    );
    assert!(
        !flm_engine::device::is_software_rasterizer(dev.as_ref()),
        "live L193.C test requires hardware GPU, got software rasterizer: {}",
        dev.name()
    );
    Ok(dev)
}

#[derive(Debug)]
pub(crate) struct DrainedChatTurn {
    pub(crate) text: String,
    pub(crate) committed_model: Option<String>,
    pub(crate) usage: Usage,
    pub(crate) stats: TurnStats,
}

pub(crate) async fn run_chat_turn_with_selector(
    app: &ChatApp,
    conv: &flm_chat::ConversationId,
    prompt: &str,
    selector: &str,
) -> Result<DrainedChatTurn, Box<dyn Error>> {
    let mut input = UserInput::text(prompt);
    input.enable_thinking = Some(false);
    input.model_override = Some(selector.to_owned());
    let (mut stream, _spec_receipt) = app.send_message(conv, input).await?;

    let mut text = String::new();
    let mut final_usage: Option<Usage> = None;
    let mut final_stats: Option<TurnStats> = None;
    while let Some(ev) = stream.next().await {
        match ev {
            ChatEvent::Delta { text: chunk } => text.push_str(&chunk),
            ChatEvent::Done { usage, stats, .. } => {
                final_usage = Some(usage);
                final_stats = Some(stats);
                break;
            }
            ChatEvent::Error(err) => return Err(format!("ChatApp turn failed: {err}").into()),
            _ => {}
        }
    }
    let usage = final_usage.ok_or("ChatEvent::Done missing usage")?;
    let stats = final_stats.ok_or("ChatEvent::Done missing stats")?;
    let tree = app.get_conversation(conv).await?;
    let committed_model = tree
        .active_messages()
        .into_iter()
        .rev()
        .find(|m| m.role == flm_agent::Role::Assistant)
        .and_then(|m| m.meta.model)
        .or_else(|| {
            tree.cursor
                .as_ref()
                .and_then(|cid| tree.nodes.get(cid))
                .and_then(|node| node.model_binding.as_ref().map(|b| b.model_id.clone()))
        });
    Ok(DrainedChatTurn {
        text,
        committed_model,
        usage,
        stats,
    })
}

pub(crate) async fn run_auto_chat_turn(
    app: &ChatApp,
    conv: &flm_chat::ConversationId,
    prompt: &str,
) -> Result<DrainedChatTurn, Box<dyn Error>> {
    let auto_sel = ModelSelector::Auto(TurnCloudPolicy::DisableCloud).to_string();
    run_chat_turn_with_selector(app, conv, prompt, &auto_sel).await
}

pub(crate) fn sample_proc_self_status_kib() -> (u64, u64, u64, u64) {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return (0, 0, 0, 0);
    };
    let (mut vm_rss, mut vm_hwm, mut rss_anon, mut vm_swap) = (0, 0, 0, 0);
    for line in status.lines() {
        let mut parts = line.split_whitespace();
        let (Some(k), Some(v)) = (parts.next(), parts.next()) else {
            continue;
        };
        let Ok(val) = v.parse::<u64>() else {
            continue;
        };
        match k {
            "VmRSS:" => vm_rss = val,
            "VmHWM:" => vm_hwm = val,
            "RssAnon:" => rss_anon = val,
            "VmSwap:" => vm_swap = val,
            _ => {}
        }
    }
    (vm_rss, vm_hwm, rss_anon, vm_swap)
}

fn u64_to_f64_lossless(val: u64) -> f64 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = val.to_le_bytes();
    f64::from(u32::from_le_bytes([b4, b5, b6, b7])) * 4_294_967_296.0
        + f64::from(u32::from_le_bytes([b0, b1, b2, b3]))
}

pub(crate) fn bytes_to_mib_f64(bytes: u64) -> f64 {
    u64_to_f64_lossless(bytes) / 1_048_576.0
}

pub(crate) fn kib_to_mib_f64(kib: u64) -> f64 {
    u64_to_f64_lossless(kib) / 1_024.0
}

pub(crate) async fn execute_subagent_wave_tasks(
    spawn_tool: &SpawnSubagentTool,
    tasks: &[(&str, &str)],
) -> Result<(SubagentWaveOutput, f64), Box<dyn Error>> {
    let args = if let [(role, prompt)] = tasks {
        serde_json::json!({
            "wait": true,
            "timeout_ms": 60_000,
            "orchestrator_mode": "auto",
            "role": role,
            "task_description": prompt,
            "max_steps": 1,
        })
    } else {
        let task_items: Vec<serde_json::Value> = tasks
            .iter()
            .map(|(role, prompt)| {
                serde_json::json!({
                    "role": role,
                    "prompt": prompt,
                    "max_steps": 1
                })
            })
            .collect();
        serde_json::json!({
            "wait": true,
            "timeout_ms": 60_000,
            "orchestrator_mode": "auto",
            "tasks": task_items,
        })
    };
    let start = Instant::now();
    let raw = spawn_tool.execute(&args).await?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
    let parsed: SubagentWaveOutput = serde_json::from_value(raw)?;
    for (idx, child) in parsed.children.iter().enumerate() {
        eprintln!(
            "[L193.C WAVE_CHILD #{idx}] role={} status={} is_error={:?} out_preview={:?}",
            child.role,
            child.status,
            child.is_error,
            child
                .output
                .as_deref()
                .map(|s| s.chars().take(120).collect::<String>())
        );
    }
    Ok((parsed, elapsed_ms))
}

pub(crate) struct LiveAppOpenOpts<'a> {
    pub(crate) store_dir: &'a Path,
    pub(crate) models_dir: &'a Path,
    pub(crate) gpu_device: Arc<dyn ComputeDevice>,
    pub(crate) entries: &'a [ModelEntry],
    pub(crate) initial_model_id: &'a str,
    pub(crate) roster_override: Option<ActiveTierRoster>,
    pub(crate) max_ctx: usize,
    pub(crate) mobile_slots: Option<usize>,
    pub(crate) strata_res: StrataResidencyMode,
    pub(crate) max_tokens: u32,
}

pub(crate) async fn open_live_auto_chat_app(
    opts: LiveAppOpenOpts<'_>,
) -> Result<(ChatApp, Arc<LiveOnDemandLocalMounter>, PresetId), Box<dyn Error>> {
    let model_paths: HashMap<String, PathBuf> = opts
        .entries
        .iter()
        .map(|e| (e.id.clone(), e.path.clone()))
        .collect();
    let initial_dir = model_paths
        .get(opts.initial_model_id)
        .cloned()
        .ok_or_else(|| format!("missing path for '{}'", opts.initial_model_id))?;
    let mounter = LiveOnDemandLocalMounter::new(MounterConfig {
        gpu_device: Arc::clone(&opts.gpu_device),
        model_paths,
        max_context_tokens: opts.max_ctx,
        mobile_moe_slots: opts.mobile_slots,
        strata_residency: opts.strata_res,
        strata_max_tokens: opts.max_tokens as usize,
    });
    let init_id_owned = opts.initial_model_id.to_owned();
    let mounter_for_init = Arc::clone(&mounter);
    let (init_handle, init_dyn) = tokio::task::spawn_blocking(move || {
        mounter_for_init.load_handle_blocking(&init_id_owned, &initial_dir)
    })
    .await?
    .map_err(|e| -> Box<dyn Error> { e.into() })?;
    *lock_unpoisoned(&mounter.active_handle) = Some(init_handle);

    let mut cfg = ChatConfig::new(opts.store_dir);
    cfg.auto_title = false;
    cfg.models_dir = Some(opts.models_dir.to_path_buf());
    cfg.agent_config.model_tiers.default_cloud_policy = TurnCloudPolicy::DisableCloud;
    if let Some(active_override) = opts.roster_override {
        cfg.agent_config.model_tiers.active = active_override;
    }
    let app = ChatApp::open(cfg, Arc::clone(&init_dyn)).await?;
    app.register_local_model_backend(opts.initial_model_id, init_dyn);
    let dyn_mounter: Arc<dyn LocalModelMounter> = mounter.clone();
    app.set_local_model_mounter(Some(dyn_mounter));

    let preset_id = PresetId::new(AUTO_PRESET_ID);
    let mut preset = Preset::default_assistant();
    preset.id = preset_id.clone();
    preset.name = "L193.C Live Auto".to_owned();
    preset.temperature = 0.0;
    preset.max_tokens = Some(opts.max_tokens);
    preset.enabled_tools = Vec::new();
    preset.thinking_enabled = false;
    preset.thinking_mode = ThinkingMode::Off;
    preset.max_steps = Some(1);
    preset.model = Some(ModelSelector::Auto(TurnCloudPolicy::DisableCloud).to_string());
    app.presets().write().await.register(preset);
    Ok((app, mounter, preset_id))
}
