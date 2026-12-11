#![forbid(unsafe_code)]
//! Personal Assistant FFI boundary entrypoints (`Track L138.H.2` & `L138.H.3`).

use std::{
    fs,
    path::{Component, Path, PathBuf},
};

use flm_agent::{
    MemoryStore,
    prompts::{
        prompt_zones::{
            MAX_PINNED_MEMORY_TOKENS, sanitize_markdown_memory_block, truncate_pinned_memory_tokens,
        },
        skills::{
            SkillEligibility, SkillInstallOptions, SkillLoader, install_skill_from_git_or_path,
            remove_installed_skill, resolve_skills_root_dir,
        },
    },
    tools::MemoryValue,
};
use flm_chat::{ChatError, scripts::ScriptScheduler};
use flm_config::{
    CONFIG_FILE_NAME, DEFAULT_HEARTBEAT_CHECKLIST_PATH, DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID,
    FlmConfig, HeartbeatConfig, MEMORY_MD_FILENAME, SOUL_MD_FILENAME, USER_MD_FILENAME,
    parse_quiet_hours_utc_str,
};
use serde::{Deserialize, Serialize};

use crate::{
    names::TARGET_FLM_FFI,
    state::{block_on_bg_runtime, get_app, run_boundary_sync},
};

type FfiRes<T> = Result<T, ChatError>;

pub use crate::names::{
    BYTES_PER_ESTIMATED_TOKEN, CHANNEL_ID_DISCORD, CHANNEL_ID_SLACK, CHANNEL_ID_TELEGRAM,
    CHANNEL_ID_WEBHOOK_CHAT, HOURS_PER_UTC_DAY, MINUTES_PER_HOUR, WORKSPACE_FERRISLM_DIR,
    WORKSPACE_FLM_DIR, WORKSPACE_MEMORY_SUBDIR,
};

fn invalid_arg(r: impl Into<String>) -> ChatError {
    ChatError::InvalidArgument { reason: r.into() }
}

/// FFI DTO representing a structured `.flm/memory/<key>.md` memory vault topic (`L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryVaultTopicDto {
    /// Clean topic key (without `.md` extension).
    pub key: String,
    /// Workspace-relative file path (e.g. `.flm/memory/architecture.md`).
    pub relative_path: String,
    /// YAML frontmatter description.
    pub description: String,
    /// YAML frontmatter tags.
    pub tags: Vec<String>,
    /// Optional ISO-8601 / epoch timestamp when the topic was last updated.
    pub updated_at: Option<String>,
    /// Sanitized markdown body content.
    pub content: String,
}

/// FFI DTO representing a hybrid BM25 + semantic RRF memory vault search hit (`L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySearchHitDto {
    /// Topic key.
    pub key: String,
    /// Optional workspace-relative path to the markdown file.
    pub relative_path: Option<String>,
    /// Frontmatter description.
    pub description: String,
    /// Matched text snippet.
    pub snippet: String,
    /// Lexical BM25 score.
    pub bm25_score: f32,
    /// Optional semantic cosine similarity score.
    pub cosine_score: Option<f32>,
    /// Reciprocal Rank Fusion (`RRF`) combined score.
    pub rrf_score: f32,
}

/// Canonical persona markdown slot kind (`SOUL.md`, `USER.md`, or `MEMORY.md`, `L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PersonaMarkdownFileKind {
    /// `.flm/SOUL.md` persona instructions.
    Soul,
    /// `.flm/USER.md` user profile instructions.
    User,
    /// `.flm/MEMORY.md` pinned index memory file.
    Memory,
}

#[flutter_rust_bridge::frb(ignore)]
impl PersonaMarkdownFileKind {
    /// All three canonical persona markdown slot kinds.
    pub const ALL: [Self; 3] = [Self::Soul, Self::User, Self::Memory];
    /// Returns the canonical file name (`SOUL.md`, `USER.md`, or `MEMORY.md`).
    #[must_use]
    pub const fn file_name(self) -> &'static str {
        match self {
            Self::Soul => SOUL_MD_FILENAME,
            Self::User => USER_MD_FILENAME,
            Self::Memory => MEMORY_MD_FILENAME,
        }
    }
}

/// FFI DTO representing a persona markdown slot (`SOUL.md`, `USER.md`, `MEMORY.md`, `L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PersonaMarkdownSlotDto {
    /// Slot kind.
    pub kind: PersonaMarkdownFileKind,
    /// Canonical file name.
    pub file_name: String,
    /// Resolved filesystem path.
    pub path: String,
    /// Sanitized markdown content.
    pub content: String,
    /// Estimated token count of `content`.
    pub token_estimate: usize,
}

/// FFI DTO representing `[heartbeat]` configuration (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeartbeatConfigDto {
    /// Whether periodic proactive heartbeat ticks are enabled.
    pub enabled: bool,
    /// Tick interval in seconds (`> 0`).
    pub interval_secs: u64,
    /// Workspace-relative or absolute path to `HEARTBEAT.md`.
    pub checklist_path: String,
    /// Optional workspace-relative or absolute path to `.flm/heartbeat.py`.
    pub gatekeeper_script: Option<String>,
    /// Optional UTC quiet-hours window formatted as `"HH:00-HH:00"`.
    pub quiet_hours_utc: Option<String>,
    /// Target conversation ID woken when Stage 0 emits `"wake"`.
    pub target_conversation_id: String,
}

/// FFI DTO receipt returned by an on-demand Stage 0/Stage 1 heartbeat tick (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeartbeatTickReceiptDto {
    /// Stage pathway executed (`"disabled"`, `"quiet_hours_suppressed"`, `"stage0_monty_python"`, `"stage0_tiny_checklist"`, `"stage0_noop"`).
    pub stage_executed: String,
    /// Resulting Stage 0 action (`"ok"`, `"none"`, `"wake"`).
    pub action: String,
    /// Optional wake reason when `action == "wake"`.
    pub wake_reason: Option<String>,
    /// Whether `AgentInbox` was notified.
    pub inbox_notified: bool,
}

fn tick_inactive(stage: &str, action: &str) -> HeartbeatTickReceiptDto {
    HeartbeatTickReceiptDto {
        stage_executed: stage.to_owned(),
        action: action.to_owned(),
        wake_reason: None,
        inbox_notified: false,
    }
}

/// FFI DTO representing a discovered skill and its platform/requirement eligibility (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillAuditEntryDto {
    /// Skill identifier.
    pub name: String,
    /// Human-readable skill description without `[requires: ...]` suffix.
    pub description: String,
    /// Discovery scope (`".flm/skills/"`, `"global"`, etc.).
    pub scope: String,
    /// Estimated prompt token cost (`0` when ineligible).
    pub token_count: usize,
    /// Whether all `requires` constraints are satisfied on the current host.
    pub eligible: bool,
    /// Unmet requirement reasons when `eligible == false`.
    pub unmet_reasons: Vec<String>,
}

/// FFI DTO representing `[web_sandbox]` configuration (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebSandboxConfigDto {
    /// Backend mode (`"headless"`, `"persistent_cdp"`, `"system_webview"`).
    pub backend_mode: String,
    /// Optional Chrome DevTools Protocol (`CDP`) WebSocket/HTTP endpoint.
    pub cdp_endpoint: Option<String>,
    /// Optional persistent browser profile directory.
    pub user_data_dir: Option<String>,
    /// Whether JavaScript evaluation is permitted inside the web sandbox.
    pub allow_js_eval: bool,
    /// Whether navigation outside the initial origin is permitted.
    pub allow_external_navigation: bool,
}

/// FFI DTO representing a messaging channel gateway configuration entry (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelGatewayEntryDto {
    /// Channel identifier (`"telegram"`, `"slack"`, `"discord"`, `"webhook_chat"`).
    pub channel_id: String,
    /// Whether the channel gateway is enabled.
    pub enabled: bool,
    /// Secret key name holding the bot token or webhook secret.
    pub bot_token_secret: String,
    /// Non-empty allowlist of authorized external sender IDs.
    pub allowed_sender_ids: Vec<String>,
    /// Default execution mode (`"standard"`, `"anonymous"`, `"yolo"`, `"plan"`).
    pub default_execution_mode: String,
}

/// FFI DTO representing an inbound `[webhooks.<hook_id>]` endpoint configuration (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebhookEndpointEntryDto {
    /// Webhook endpoint identifier (`hook_id`).
    pub hook_id: String,
    /// Secret key name used for HMAC-SHA256 or Bearer verification.
    pub secret_key_name: String,
    /// HTTP signature header name (e.g. `"x-hub-signature-256"`).
    pub signature_header: String,
    /// Target conversation ID woken by verified webhook payloads.
    pub target_conversation_id: String,
    /// Optional tool allowlist override for turns triggered by this webhook.
    pub allowed_tools_override: Vec<String>,
}

/// Combined FFI DTO carrying all messaging channel gateways and webhook endpoints (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChannelsAndWebhooksDto {
    /// Configured messaging channel gateways.
    pub channels: Vec<ChannelGatewayEntryDto>,
    /// Configured inbound webhook endpoints.
    pub webhooks: Vec<WebhookEndpointEntryDto>,
}

pub(super) fn resolve_effective_workdir(wd: Option<String>) -> FfiRes<PathBuf> {
    match wd {
        Some(r) if r.trim().is_empty() => Err(invalid_arg("workdir_override must not be empty")),
        Some(r) => Ok(PathBuf::from(r.trim())),
        None => Ok(get_app()?.workdir()),
    }
}

fn open_store(wd: Option<String>) -> FfiRes<(PathBuf, MemoryStore)> {
    let p = resolve_effective_workdir(wd)?;
    let s = MemoryStore::with_workspace_root(&p);
    Ok((p, s))
}

fn validate_clean_topic_key(raw_key: &str) -> FfiRes<String> {
    let t = raw_key
        .trim()
        .trim_start_matches('/')
        .trim_end_matches(".md");
    let mut parts = Vec::new();
    for comp in Path::new(t).components() {
        let Component::Normal(seg) = comp else {
            return Err(invalid_arg(format!("Path traversal in '{raw_key}'")));
        };
        let s = seg.to_str().ok_or_else(|| invalid_arg("Invalid UTF-8"))?;
        if s.is_empty() || s.starts_with('.') {
            return Err(invalid_arg(format!("Hidden segment in '{raw_key}'")));
        }
        parts.push(s);
    }
    (!parts.is_empty())
        .then(|| parts.join("/"))
        .ok_or_else(|| invalid_arg("Memory vault topic key must not be empty"))
}

fn non_empty_trimmed(opt: Option<&str>) -> Option<String> {
    let s = opt?.trim();
    (!s.is_empty()).then(|| s.to_owned())
}

fn default_or_trimmed(s: &str, def: &str) -> String {
    non_empty_trimmed(Some(s)).unwrap_or_else(|| def.to_owned())
}

fn memory_value_to_string(value: MemoryValue) -> String {
    match value {
        MemoryValue::Text(s) => s,
        other => serde_json::to_string(&serde_json::Value::from(other)).unwrap_or_else(|err| {
            tracing::debug!(target: TARGET_FLM_FFI, error = %err, "Failed serializing MemoryValue");
            String::new()
        }),
    }
}

fn topic_dto(store: &MemoryStore, key: String, content: String) -> MemoryVaultTopicDto {
    let fm = store.topic_frontmatter(&key).unwrap_or_else(|| {
        tracing::debug!(
            target: TARGET_FLM_FFI,
            key = %key,
            "No indexed topic frontmatter found; using empty metadata"
        );
        flm_agent::tools::MemoryTopicFrontmatter::default()
    });
    MemoryVaultTopicDto {
        relative_path: format!(".flm/memory/{key}.md"),
        key,
        description: fm.description,
        tags: fm.tags,
        updated_at: fm.updated_at,
        content,
    }
}

pub(super) fn load_workspace_flm_config(workdir: &Path, used_override: bool) -> FfiRes<FlmConfig> {
    for sub in [WORKSPACE_FLM_DIR, WORKSPACE_FERRISLM_DIR, ""] {
        let p = workdir.join(sub).join(CONFIG_FILE_NAME);
        if p.is_file() {
            return FlmConfig::from_toml(&fs::read_to_string(&p)?).map_err(|e| ChatError::Config {
                details: e.to_string(),
            });
        }
    }
    if !used_override {
        match get_app() {
            Ok(app) => return Ok(app.config_snapshot()),
            Err(e) => {
                tracing::debug!(target: TARGET_FLM_FFI, error = %e, "Using default FlmConfig");
            }
        }
    }
    Ok(FlmConfig::default())
}

fn load_cfg(wd: Option<String>) -> FfiRes<(PathBuf, FlmConfig, bool)> {
    let used_override = wd.is_some();
    let workdir = resolve_effective_workdir(wd)?;
    let cfg = load_workspace_flm_config(&workdir, used_override)?;
    Ok((workdir, cfg, used_override))
}

pub(super) fn save_workspace_flm_config(
    workdir: &Path,
    cfg: &FlmConfig,
    used_override: bool,
) -> FfiRes<()> {
    save_cfg(workdir, cfg, used_override)
}

fn save_cfg(workdir: &Path, cfg: &FlmConfig, used_override: bool) -> FfiRes<()> {
    let toml_text = cfg.to_toml().map_err(|e| ChatError::Config {
        details: e.to_string(),
    })?;
    let flm_dir = workdir.join(WORKSPACE_FLM_DIR);
    fs::create_dir_all(&flm_dir)?;
    fs::write(flm_dir.join(CONFIG_FILE_NAME), toml_text.as_bytes())?;
    if !used_override {
        match get_app() {
            Ok(app) => {
                if let Err(e) = app.config_service().hot_reload().commit_updated_config(cfg) {
                    tracing::debug!(target: TARGET_FLM_FFI, error = %e, "Hot-reload commit failed");
                }
            }
            Err(e) => tracing::debug!(target: TARGET_FLM_FFI, error = %e, "Skipping hot-reload"),
        }
    }
    Ok(())
}

/// Lists all structured memory vault topics in `.flm/memory/` (`L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
pub fn list_memory_vault_topics(wd: Option<String>) -> FfiRes<Vec<MemoryVaultTopicDto>> {
    run_boundary_sync(move || {
        let (_, store) = open_store(wd)?;
        Ok(store
            .export_entries()
            .into_iter()
            .map(|(k, v)| topic_dto(&store, k, memory_value_to_string(v)))
            .collect())
    })
}

/// Fetches a single memory vault topic by `key` (`L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
pub fn get_memory_vault_topic(key: String, wd: Option<String>) -> FfiRes<MemoryVaultTopicDto> {
    run_boundary_sync(move || {
        let k = validate_clean_topic_key(&key)?;
        let (_, store) = open_store(wd)?;
        let val = store
            .get(&k)
            .ok_or_else(|| invalid_arg(format!("Memory vault topic '{k}' not found")))?;
        Ok(topic_dto(&store, k, memory_value_to_string(val)))
    })
}

/// Creates or updates a sanitized memory vault topic (`L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
pub fn put_memory_vault_topic(
    key: String,
    content: String,
    description: String,
    tags: Vec<String>,
    wd: Option<String>,
) -> FfiRes<MemoryVaultTopicDto> {
    run_boundary_sync(move || {
        let k = validate_clean_topic_key(&key)?;
        let (_, store) = open_store(wd)?;
        let b = sanitize_markdown_memory_block(&content);
        let d = sanitize_markdown_memory_block(&description);
        let previous = store.put_with_metadata(
            k.clone(),
            MemoryValue::Text(b.clone()),
            Some(&d),
            Some(&tags),
            None,
        );
        tracing::debug!(
            target: TARGET_FLM_FFI,
            key = %k,
            replaced_existing = previous.is_some(),
            "Persisted memory vault topic"
        );
        Ok(topic_dto(&store, k, b))
    })
}

/// Deletes a memory vault topic by `key` (`L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
pub fn delete_memory_vault_topic(key: String, wd: Option<String>) -> FfiRes<bool> {
    run_boundary_sync(move || {
        let k = validate_clean_topic_key(&key)?;
        let (workdir, store) = open_store(wd)?;
        let mut removed = store.remove(&k).is_some();
        for dir in [WORKSPACE_FLM_DIR, WORKSPACE_FERRISLM_DIR] {
            let p = workdir
                .join(dir)
                .join(WORKSPACE_MEMORY_SUBDIR)
                .join(format!("{k}.md"));
            if p.is_file() {
                fs::remove_file(&p)?;
                removed = true;
            }
        }
        Ok(removed)
    })
}

/// Executes hybrid BM25 + semantic RRF search across the memory vault (`L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
pub fn search_memory_vault_hybrid(
    query: String,
    limit: usize,
    wd: Option<String>,
) -> FfiRes<Vec<MemorySearchHitDto>> {
    run_boundary_sync(move || {
        let (_, store) = open_store(wd)?;
        Ok(store
            .search(&query, limit.max(1))
            .into_iter()
            .map(|h| MemorySearchHitDto {
                key: h.key,
                relative_path: h.relative_path,
                description: h.description,
                snippet: h.snippet,
                bm25_score: h.bm25_score,
                cosine_score: h.cosine_score,
                rrf_score: h.rrf_score,
            })
            .collect())
    })
}

fn build_persona_slot(
    path: &Path,
    kind: PersonaMarkdownFileKind,
    raw: &str,
) -> PersonaMarkdownSlotDto {
    let s = if raw.trim().is_empty() {
        String::new()
    } else {
        sanitize_markdown_memory_block(raw)
    };
    let content = if kind == PersonaMarkdownFileKind::Memory {
        truncate_pinned_memory_tokens(&s, MAX_PINNED_MEMORY_TOKENS)
    } else {
        s
    };
    PersonaMarkdownSlotDto {
        kind,
        file_name: kind.file_name().to_owned(),
        path: path.to_string_lossy().into_owned(),
        token_estimate: content.trim().len().div_ceil(BYTES_PER_ESTIMATED_TOKEN),
        content,
    }
}

/// Lists all three persona markdown slots (`SOUL.md`, `USER.md`, `MEMORY.md`, `L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
pub fn list_persona_markdown_slots(wd: Option<String>) -> FfiRes<Vec<PersonaMarkdownSlotDto>> {
    run_boundary_sync(move || {
        let workdir = resolve_effective_workdir(wd)?;
        PersonaMarkdownFileKind::ALL
            .into_iter()
            .map(|kind| {
                let p1 = workdir.join(WORKSPACE_FLM_DIR).join(kind.file_name());
                let p2 = workdir.join(WORKSPACE_FERRISLM_DIR).join(kind.file_name());
                let active = if p1.is_file() || !p2.is_file() {
                    p1
                } else {
                    p2
                };
                let raw = if active.is_file() {
                    fs::read_to_string(&active)?
                } else {
                    String::new()
                };
                Ok(build_persona_slot(&active, kind, &raw))
            })
            .collect()
    })
}

/// Saves and sanitizes a persona markdown slot (`SOUL.md`, `USER.md`, or `MEMORY.md`, `L138.H.2`).
#[flutter_rust_bridge::frb(ignore)]
pub fn save_persona_markdown_slot(
    kind: PersonaMarkdownFileKind,
    content: String,
    wd: Option<String>,
) -> FfiRes<PersonaMarkdownSlotDto> {
    run_boundary_sync(move || {
        let flm_dir = resolve_effective_workdir(wd)?.join(WORKSPACE_FLM_DIR);
        fs::create_dir_all(&flm_dir)?;
        let target = flm_dir.join(kind.file_name());
        let slot = build_persona_slot(&target, kind, &content);
        fs::write(&target, slot.content.as_bytes())?;
        Ok(slot)
    })
}

fn path_opt_str(p: Option<&Path>) -> Option<String> {
    Some(p?.to_string_lossy().into_owned())
}

fn default_conv_id(s: &str) -> String {
    default_or_trimmed(s, DEFAULT_HEARTBEAT_TARGET_CONVERSATION_ID)
}

fn heartbeat_config_to_dto(hb: &HeartbeatConfig) -> HeartbeatConfigDto {
    HeartbeatConfigDto {
        enabled: hb.enabled,
        interval_secs: hb.interval_secs,
        checklist_path: path_opt_str(hb.checklist_path.as_deref())
            .unwrap_or_else(|| DEFAULT_HEARTBEAT_CHECKLIST_PATH.to_owned()),
        gatekeeper_script: path_opt_str(hb.gatekeeper_script.as_deref()),
        quiet_hours_utc: hb
            .quiet_hours_utc
            .map(|(s, e)| format!("{s:02}:00-{e:02}:00")),
        target_conversation_id: default_conv_id(&hb.target_conversation_id),
    }
}

/// Returns the active `[heartbeat]` configuration DTO (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
pub fn get_heartbeat_config_dto(wd: Option<String>) -> FfiRes<HeartbeatConfigDto> {
    run_boundary_sync(move || Ok(heartbeat_config_to_dto(&load_cfg(wd)?.1.heartbeat)))
}

/// Updates and persists `[heartbeat]` configuration (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
pub fn set_heartbeat_config_dto(
    dto: HeartbeatConfigDto,
    wd: Option<String>,
) -> FfiRes<HeartbeatConfigDto> {
    run_boundary_sync(move || {
        if dto.interval_secs == 0 {
            return Err(invalid_arg("heartbeat.interval_secs must be > 0"));
        }
        let quiet_hours = non_empty_trimmed(dto.quiet_hours_utc.as_deref())
            .map(|r| parse_quiet_hours_utc_str(&r).map_err(|e| invalid_arg(e.to_string())))
            .transpose()?;
        let (workdir, mut cfg, used_override) = load_cfg(wd)?;
        let chk = default_or_trimmed(&dto.checklist_path, DEFAULT_HEARTBEAT_CHECKLIST_PATH);
        cfg.heartbeat = HeartbeatConfig {
            enabled: dto.enabled,
            interval_secs: dto.interval_secs,
            checklist_path: Some(PathBuf::from(chk)),
            gatekeeper_script: non_empty_trimmed(dto.gatekeeper_script.as_deref())
                .map(PathBuf::from),
            quiet_hours_utc: quiet_hours,
            target_conversation_id: default_conv_id(&dto.target_conversation_id),
        };
        save_cfg(&workdir, &cfg, used_override)?;
        Ok(heartbeat_config_to_dto(&cfg.heartbeat))
    })
}

fn resolve_opt_file(workdir: &Path, opt: Option<&Path>) -> Option<PathBuf> {
    let p = workdir.join(opt?);
    p.is_file().then_some(p)
}

fn notify_app_inbox_on_wake(target_conv_id: &str, reason: Option<&str>) {
    match get_app() {
        Ok(app) => {
            let text = match reason {
                Some(r) => r.to_owned(),
                None => "proactive heartbeat check requested wake".to_owned(),
            };
            let msg = flm_agent::AgentInboxMessage::PeerAgentMessage {
                sender_id: "heartbeat".to_owned(),
                sender_model_id: "heartbeat_wake".to_owned(),
                mode: flm_agent::mailbox::SteerMode::Interrupt,
                interrupt: true,
                content: text,
            };
            let delivered_id = app.agent_inbox().deliver(
                target_conv_id.to_owned(),
                msg,
                flm_chat::scripts::now_unix_ms(),
            );
            tracing::debug!(
                target: TARGET_FLM_FFI,
                message_id = %delivered_id,
                target_conv_id,
                "Delivered proactive heartbeat wake to agent inbox"
            );
        }
        Err(e) => tracing::debug!(target: TARGET_FLM_FFI, error = %e, "Skipping inbox delivery"),
    }
}

/// Executes an on-demand Stage 0/Stage 1 heartbeat tick (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
pub fn run_heartbeat_tick_now_dto(
    hour_utc: u8,
    minute_utc: u8,
    wd: Option<String>,
) -> FfiRes<HeartbeatTickReceiptDto> {
    run_boundary_sync(move || {
        if hour_utc >= HOURS_PER_UTC_DAY || minute_utc >= MINUTES_PER_HOUR {
            return Err(invalid_arg(format!(
                "Invalid UTC time {hour_utc:02}:{minute_utc:02}"
            )));
        }
        let (workdir, cfg, used_override) = load_cfg(wd)?;
        let hb = &cfg.heartbeat;
        if !hb.enabled {
            return Ok(tick_inactive("disabled", "none"));
        }
        if hb.is_in_quiet_hours_utc(hour_utc) {
            return Ok(tick_inactive("quiet_hours_suppressed", "none"));
        }
        let gatekeeper = resolve_opt_file(&workdir, hb.gatekeeper_script.as_deref());
        let checklist = resolve_opt_file(&workdir, hb.checklist_path.as_deref());
        let (stage_executed, stage0) = if let Some(script_path) = gatekeeper {
            let source = fs::read_to_string(&script_path)?;
            let wd_buf = workdir.clone();
            let out = block_on_bg_runtime(async move {
                ScriptScheduler::run_stage0_python(&source, Some(&wd_buf)).await
            })?;
            ("stage0_monty_python".to_owned(), out)
        } else if let Some(md_path) = checklist {
            let md = fs::read_to_string(&md_path)?;
            let out =
                block_on_bg_runtime(
                    async move { ScriptScheduler::run_stage0_tiny(&md, None).await },
                )?;
            ("stage0_tiny_checklist".to_owned(), out)
        } else {
            return Ok(tick_inactive("stage0_noop", "ok"));
        };
        let inbox_notified = stage0.action.should_wake();
        if inbox_notified && !used_override {
            notify_app_inbox_on_wake(&hb.target_conversation_id, stage0.reason.as_deref());
        }
        Ok(HeartbeatTickReceiptDto {
            stage_executed,
            action: stage0.action.as_str().to_owned(),
            wake_reason: stage0.reason,
            inbox_notified,
        })
    })
}

fn skill_audit_dto(
    name: String,
    description: String,
    scope: String,
    el: SkillEligibility,
    raw_tokens: usize,
) -> SkillAuditEntryDto {
    let (eligible, unmet_reasons, token_count) = match el {
        SkillEligibility::Eligible => (true, Vec::new(), raw_tokens),
        SkillEligibility::Unmet(r) => (false, r.into_iter().map(|x| x.to_string()).collect(), 0),
    };
    SkillAuditEntryDto {
        name,
        description,
        scope,
        token_count,
        eligible,
        unmet_reasons,
    }
}

/// Lists all discovered workspace and global skills with their eligibility audit (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
pub fn list_skills_audit_dto(wd: Option<String>) -> FfiRes<Vec<SkillAuditEntryDto>> {
    run_boundary_sync(move || {
        let workdir = resolve_effective_workdir(wd)?;
        let mut loader = SkillLoader::new(workdir.to_string_lossy().into_owned());
        Ok(loader
            .discover_workspace_skills(&workdir)
            .into_iter()
            .map(|s| {
                let el = loader.evaluate_metadata_eligibility(&s.metadata);
                skill_audit_dto(
                    s.metadata.name.clone(),
                    s.metadata.description_without_requires(),
                    s.source.to_string(),
                    el,
                    s.token_count as usize,
                )
            })
            .collect())
    })
}

/// Installs a skill from a VCS repository or local directory path (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
pub fn install_skill_vcs_dto(
    repo_or_path: String,
    subpath: Option<String>,
    global: bool,
    wd: Option<String>,
) -> FfiRes<SkillAuditEntryDto> {
    run_boundary_sync(move || {
        let workdir = resolve_effective_workdir(wd)?;
        let mut options = SkillInstallOptions::for_workspace(&workdir);
        options.subpath = subpath;
        options.global = global;
        if global {
            options.global_skills_dir = Some(workdir.join(WORKSPACE_FLM_DIR).join("global_skills"));
        }
        let r = install_skill_from_git_or_path(&repo_or_path, &options)
            .map_err(|e| invalid_arg(e.to_string()))?;
        let desc = r.metadata.description_without_requires();
        let tokens = (r.metadata.name.len() + desc.len())
            .div_euclid(BYTES_PER_ESTIMATED_TOKEN)
            .max(1);
        let scope = if global { "global" } else { ".flm/skills/" }.to_owned();
        Ok(skill_audit_dto(
            r.skill_name,
            desc,
            scope,
            r.eligibility,
            tokens,
        ))
    })
}

/// Removes an installed skill by `name` (`L138.H.3`).
#[flutter_rust_bridge::frb(ignore)]
pub fn remove_skill_dto(name: String, global: bool, wd: Option<String>) -> FfiRes<bool> {
    run_boundary_sync(move || {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(invalid_arg("Skill name must not be empty"));
        }
        let workdir = resolve_effective_workdir(wd)?;
        let global_dir = global.then(|| workdir.join(WORKSPACE_FLM_DIR).join("global_skills"));
        let existed = resolve_skills_root_dir(&workdir, global, global_dir.as_deref())
            .join(trimmed)
            .exists();
        let removed = remove_installed_skill(&workdir, trimmed, global, global_dir.as_deref())
            .map_err(|e| ChatError::Internal {
                details: e.to_string(),
            })?;
        Ok(existed && !removed.exists())
    })
}

/// Web sandbox, messaging channel gateway, and inbound HTTP webhook FFI entrypoints (`L138.H.3`).
pub mod personal_assistant_gateways;
pub use personal_assistant_gateways::*;
