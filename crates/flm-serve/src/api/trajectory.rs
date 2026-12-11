//! Persisted trajectory and session state routes backed by the attached [`flm_chat::ChatApp`],
//! with strict per-tenant isolation when multi-tenant authentication is active (`P1-6`, `P0-3`).
//!
//! `GET /v1/flm/conversations/{id}/messages`, `GET /v1/flm/conversations/{id}/messages/{msg}`,
//! and `GET|PUT /v1/flm/session` delegate to `flm-chat` while isolating session state and
//! conversation ownership per authenticated [`AuthenticatedClient`] tenant.

#![forbid(unsafe_code)]

use std::{
    collections::{HashMap, VecDeque},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use axum::{
    Extension,
    extract::{Path as AxumPath, Query, State},
    http::StatusCode,
    response::Json,
};
use flm_chat::{
    ChatApp, ChatError, ConversationId, MessageId, SessionState, TrajectoryMessage, TrajectoryPage,
    build_trajectory_page, find_trajectory_message,
};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};

use crate::{
    api::replay_hub::resolve_authenticated_tenant_name,
    auth_keys::{AuthenticatedClient, DEFAULT_KEY_NAME},
    error::ApiError,
    state::{AppState, TrajectoryStoreAttachment},
};

/// Error message returned when the server runs without an attached trajectory store.
pub const MSG_TRAJECTORY_STORE_NOT_ATTACHED: &str = "Trajectory store is not attached to this server instance (standalone `flm serve` runs without a conversation store)";
/// Error message returned when the requested message is absent from the active branch.
pub const MSG_TRAJECTORY_MESSAGE_NOT_FOUND: &str = "Message not found on the active branch";
/// Error message returned when the `limit` query parameter is zero.
pub const MSG_TRAJECTORY_LIMIT_ZERO: &str = "Query parameter 'limit' must be greater than zero";
/// Error classification tag for store-side failures surfaced by these routes.
pub const ERROR_TYPE_TRAJECTORY_STORE: &str = "trajectory_store_error";
/// Upper bound on tracked `(conversation_id -> tenant)` ownership entries per server state (`[P0-3]`).
pub const MAX_TRACKED_CONVERSATION_OWNERS: usize = 4_096;

const TENANT_SESSIONS_SUBDIR: &str = "tenant_sessions";
const TENANT_CONV_OWNERS_FILE: &str = "tenant_conversation_owners.json";
const TEMP_FILE_SUFFIX: &str = ".tmp";

static NEXT_ATOMIC_WRITE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Default)]
struct StateTenantTrajectoryRegistry {
    sessions: HashMap<String, SessionState>,
    conversation_owners: HashMap<String, String>,
    owner_order: VecDeque<String>,
    owners_loaded_from_disk: bool,
}

impl StateTenantTrajectoryRegistry {
    fn insert_owner_bounded(&mut self, conv_id: String, owner: String) {
        if let Some(existing) = self.conversation_owners.get_mut(&conv_id) {
            *existing = owner;
            return;
        }
        while self.conversation_owners.len() >= MAX_TRACKED_CONVERSATION_OWNERS {
            if let Some(oldest_key) = self.owner_order.pop_front() {
                self.conversation_owners.remove(&oldest_key);
            } else {
                break;
            }
        }
        self.owner_order.push_back(conv_id.clone());
        self.conversation_owners.insert(conv_id, owner);
    }
}

fn tenant_registries() -> &'static Mutex<HashMap<u64, StateTenantTrajectoryRegistry>> {
    static REGISTRIES: OnceLock<Mutex<HashMap<u64, StateTenantTrajectoryRegistry>>> =
        OnceLock::new();
    REGISTRIES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lock_tenant_registries()
-> std::sync::MutexGuard<'static, HashMap<u64, StateTenantTrajectoryRegistry>> {
    match tenant_registries().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Remove in-memory tenant trajectory state associated with a dropped [`AppState`].
pub fn remove_tenant_trajectory_state_for_state_id(state_id: u64) {
    let mut guard = lock_tenant_registries();
    guard.remove(&state_id);
}

fn tenant_session_file_path(store_dir: &Path, tenant: &str) -> PathBuf {
    let digest = hex::encode(Sha256::digest(tenant.as_bytes()));
    store_dir
        .join(TENANT_SESSIONS_SUBDIR)
        .join(format!("{digest}.json"))
}

fn unique_atomic_temp_path(target: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = NEXT_ATOMIC_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut os = target.as_os_str().to_os_string();
    os.push(format!(".{pid}.{seq}{TEMP_FILE_SUFFIX}"));
    PathBuf::from(os)
}

async fn write_atomic_async(target: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        tokio::fs::create_dir_all(parent).await?;
    }
    let tmp_path = unique_atomic_temp_path(target);
    tokio::fs::write(&tmp_path, bytes).await?;
    if let Err(rename_err) = tokio::fs::rename(&tmp_path, target).await {
        if let Err(rm_err) = tokio::fs::remove_file(&tmp_path).await
            && rm_err.kind() != std::io::ErrorKind::NotFound
        {
            tracing::debug!(
                path = %tmp_path.display(),
                error = %rm_err,
                "Failed cleaning up temporary file after rename error"
            );
        }
        return Err(rename_err);
    }
    Ok(())
}

async fn ensure_disk_owners_loaded_async(state_id: u64, store_dir: &Path) {
    let already_loaded = {
        let guard = match tenant_registries().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .get(&state_id)
            .is_some_and(|reg| reg.owners_loaded_from_disk)
    };
    if already_loaded {
        return;
    }

    let owners_path = store_dir.join(TENANT_CONV_OWNERS_FILE);
    let persisted_opt = match tokio::fs::read(&owners_path).await {
        Ok(bytes) => match serde_json::from_slice::<HashMap<String, String>>(&bytes) {
            Ok(map) => Some(map),
            Err(err) => {
                tracing::warn!(
                    path = %owners_path.display(),
                    error = %err,
                    "Failed parsing tenant_conversation_owners.json"
                );
                None
            }
        },
        Err(err) => {
            if err.kind() != std::io::ErrorKind::NotFound {
                tracing::debug!(
                    path = %owners_path.display(),
                    error = %err,
                    "Failed reading tenant_conversation_owners.json"
                );
            }
            None
        }
    };

    let mut guard = lock_tenant_registries();
    let reg = guard.entry(state_id).or_default();
    if reg.owners_loaded_from_disk {
        return;
    }
    reg.owners_loaded_from_disk = true;
    if let Some(persisted) = persisted_opt {
        for (conv, owner) in persisted {
            if !reg.conversation_owners.contains_key(&conv) {
                reg.insert_owner_bounded(conv, owner);
            }
        }
    }
    drop(guard);
}

async fn persist_disk_owners_async(owners: &HashMap<String, String>, store_dir: &Path) {
    let owners_path = store_dir.join(TENANT_CONV_OWNERS_FILE);
    match serde_json::to_vec(owners) {
        Ok(bytes) => {
            if let Err(err) = write_atomic_async(&owners_path, &bytes).await {
                tracing::debug!(
                    path = %owners_path.display(),
                    error = %err,
                    "Failed persisting tenant_conversation_owners.json"
                );
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, "Failed serializing tenant conversation owners");
        }
    }
}

fn extract_explicit_tenant_prefix(conversation_id: &str) -> Option<&str> {
    let trimmed = conversation_id.trim();
    if let Some((prefix, _rest)) = trimmed.split_once("__")
        && !prefix.is_empty()
    {
        return Some(prefix);
    }
    if let Some((prefix, _rest)) = trimmed.split_once(':')
        && !prefix.is_empty()
    {
        return Some(prefix);
    }
    None
}

/// Returns `true` when `conversation_id` carries an explicit `<prefix>__` or `<prefix>:` prefix
/// belonging to a tenant other than `caller_tenant` (`[P0-3]`).
#[must_use]
pub fn has_foreign_tenant_prefix(conversation_id: &str, caller_tenant: &str) -> bool {
    extract_explicit_tenant_prefix(conversation_id).is_some_and(|prefix| prefix != caller_tenant)
}

/// Returns the current number of tracked conversation ownership entries for `state_id`.
#[must_use]
pub fn tracked_conversation_owner_count(state_id: u64) -> usize {
    let guard = match tenant_registries().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard
        .get(&state_id)
        .map_or(0, |reg| reg.conversation_owners.len())
}

/// Bind a freshly created `conversation_id` to `tenant`, enforcing tenant-prefix consistency,
/// bounded `4,096`-entry eviction, and non-blocking atomic disk persistence (`P1-6`, `[P0-3]`).
///
/// # Errors
/// Returns [`ApiError::Forbidden`] if `conversation_id` carries another tenant's prefix or is
/// already owned by another tenant.
pub async fn claim_conversation_for_tenant(
    state: &AppState,
    conversation_id: &str,
    tenant: &str,
) -> Result<(), ApiError> {
    let trimmed = conversation_id.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    if has_foreign_tenant_prefix(trimmed, tenant) {
        return Err(ApiError::forbidden(format!(
            "Conversation '{trimmed}' carries another tenant's namespace prefix"
        )));
    }
    let store_dir = match &state.trajectory_store {
        TrajectoryStoreAttachment::Attached(app) => Some(app.store_dir().to_path_buf()),
        TrajectoryStoreAttachment::NotAttached => None,
    };
    if let Some(ref dir) = store_dir {
        ensure_disk_owners_loaded_async(state.state_id(), dir).await;
    }
    let snapshot_to_persist = {
        let mut guard = match tenant_registries().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let reg = guard.entry(state.state_id()).or_default();
        if let Some(existing_owner) = reg.conversation_owners.get(trimmed) {
            let owned_by_caller = existing_owner == tenant;
            drop(guard);
            if !owned_by_caller {
                return Err(ApiError::forbidden(format!(
                    "Conversation '{trimmed}' belongs to another authenticated tenant"
                )));
            }
            return Ok(());
        }
        reg.insert_owner_bounded(trimmed.to_owned(), tenant.to_owned());
        store_dir.as_ref().map(|_d| reg.conversation_owners.clone())
    };
    if let (Some(dir), Some(owners_snapshot)) = (store_dir.as_deref(), snapshot_to_persist.as_ref())
    {
        persist_disk_owners_async(owners_snapshot, dir).await;
    }
    Ok(())
}

async fn verify_session_conversation_for_tenant(
    state: &AppState,
    app: &ChatApp,
    conversation_id: &str,
    tenant: &str,
) -> Result<(), ApiError> {
    let trimmed = conversation_id.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    if let Some(prefix) = extract_explicit_tenant_prefix(trimmed) {
        if prefix != tenant {
            return Err(ApiError::forbidden(format!(
                "Conversation '{trimmed}' belongs to another authenticated tenant"
            )));
        }
        return Ok(());
    }

    ensure_disk_owners_loaded_async(state.state_id(), app.store_dir()).await;
    let existing_owner = {
        let mut guard = lock_tenant_registries();
        let owner = guard
            .entry(state.state_id())
            .or_default()
            .conversation_owners
            .get(trimmed)
            .cloned();
        drop(guard);
        owner
    };
    match existing_owner {
        Some(owner) if owner == tenant => Ok(()),
        Some(_other_owner) => Err(ApiError::forbidden(format!(
            "Conversation '{trimmed}' belongs to another authenticated tenant"
        ))),
        None => {
            let conv_id = parse_conversation_id(trimmed)?;
            if app.get_conversation(&conv_id).await.is_ok() {
                Err(ApiError::forbidden(format!(
                    "Conversation '{trimmed}' is not owned by the authenticated tenant"
                )))
            } else {
                Err(ApiError::not_found(format!(
                    "Conversation '{trimmed}' not found"
                )))
            }
        }
    }
}

/// Verify that `conversation_id` is owned by `tenant` (`P1-6`, `[P0-3]`).
///
/// # Errors
/// Returns [`ApiError::NotFound`] when `conversation_id` is unowned or owned by another tenant.
pub async fn verify_conversation_owned_by_tenant(
    state: &AppState,
    store_dir: &Path,
    conversation_id: &str,
    tenant: &str,
) -> Result<(), ApiError> {
    let trimmed = conversation_id.trim();
    if let Some(prefix) = extract_explicit_tenant_prefix(trimmed) {
        if prefix == tenant {
            return Ok(());
        }
        return Err(ApiError::not_found(format!(
            "Conversation '{trimmed}' not found"
        )));
    }
    ensure_disk_owners_loaded_async(state.state_id(), store_dir).await;
    let is_owner = {
        let mut guard = lock_tenant_registries();
        let matches_owner = guard
            .entry(state.state_id())
            .or_default()
            .conversation_owners
            .get(trimmed)
            .is_some_and(|owner| owner == tenant);
        drop(guard);
        matches_owner
    };
    if is_owner {
        Ok(())
    } else {
        Err(ApiError::not_found(format!(
            "Conversation '{trimmed}' not found"
        )))
    }
}

async fn load_tenant_session_async(
    state_id: u64,
    store_dir: &Path,
    tenant: &str,
) -> Option<SessionState> {
    let maybe_cached = {
        let guard = match tenant_registries().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .get(&state_id)
            .and_then(|reg| reg.sessions.get(tenant).cloned())
    };
    if maybe_cached.is_some() {
        return maybe_cached;
    }
    let path = tenant_session_file_path(store_dir, tenant);
    let bytes = match tokio::fs::read(&path).await {
        Ok(b) => b,
        Err(err) => {
            if err.kind() != std::io::ErrorKind::NotFound {
                tracing::debug!(
                    path = %path.display(),
                    error = %err,
                    "Failed reading persisted tenant SessionState"
                );
            }
            return None;
        }
    };
    let parsed = match serde_json::from_slice::<SessionState>(&bytes) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!(
                path = %path.display(),
                error = %err,
                "Failed deserializing persisted tenant SessionState"
            );
            return None;
        }
    };
    {
        let mut guard = match tenant_registries().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .entry(state_id)
            .or_default()
            .sessions
            .insert(tenant.to_owned(), parsed.clone());
    }
    Some(parsed)
}

async fn store_tenant_session_async(
    state_id: u64,
    store_dir: &Path,
    tenant: &str,
    session: &SessionState,
) -> Result<(), ApiError> {
    let path = tenant_session_file_path(store_dir, tenant);
    let bytes = serde_json::to_vec(session).map_err(|err| {
        ApiError::internal(
            format!("Failed serializing tenant SessionState: {err}"),
            ERROR_TYPE_TRAJECTORY_STORE,
        )
    })?;
    write_atomic_async(&path, &bytes).await.map_err(|err| {
        ApiError::internal(
            format!("Failed writing tenant SessionState: {err}"),
            ERROR_TYPE_TRAJECTORY_STORE,
        )
    })?;
    {
        let mut guard = match tenant_registries().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard
            .entry(state_id)
            .or_default()
            .sessions
            .insert(tenant.to_owned(), session.clone());
    }
    Ok(())
}

/// Resolve the active multi-tenant scope for `/v1/flm/session` and `/v1/flm/conversations/*`.
///
/// Returns `None` in unauthenticated mode or single unnamed `--api-key` (`"default"`) mode so
/// single-user desktop/CLI stores operate directly on the root `ChatApp`, and `Some(tenant)`
/// whenever named or multi-key tenant authentication is active (`P1-6`).
#[must_use]
pub fn resolve_trajectory_tenant_scope(
    state: &AppState,
    client_ext: Option<&Extension<AuthenticatedClient>>,
) -> Option<String> {
    let tenant = resolve_authenticated_tenant_name(state, client_ext)?;
    let is_single_unnamed_default = tenant == DEFAULT_KEY_NAME
        && state.key_ring().map_or(true, |ring| {
            ring.len() <= 1 && ring.keys().iter().all(|k| k.name == DEFAULT_KEY_NAME)
        });
    if is_single_unnamed_default {
        None
    } else {
        Some(tenant)
    }
}

/// Query parameters accepted by `GET /v1/flm/conversations/{id}/messages`.
#[derive(Debug, Clone, Deserialize)]
pub struct TrajectoryPageQuery {
    /// Exclusive end index of the requested slice; defaults to the trajectory tail.
    pub before_index: Option<usize>,
    /// Maximum number of messages to return; defaults to
    /// [`flm_chat::DEFAULT_TRAJECTORY_PAGE_SIZE`].
    pub limit: Option<usize>,
}

fn attached_app(state: &AppState) -> Result<Arc<ChatApp>, ApiError> {
    match &state.trajectory_store {
        TrajectoryStoreAttachment::Attached(app) => Ok(Arc::clone(app)),
        TrajectoryStoreAttachment::NotAttached => {
            Err(ApiError::not_implemented(MSG_TRAJECTORY_STORE_NOT_ATTACHED))
        }
    }
}

fn map_chat_error(err: &ChatError) -> ApiError {
    match err {
        ChatError::MalformedId { .. } | ChatError::InvalidArgument { .. } => {
            ApiError::bad_request(err.to_string())
        }
        ChatError::ConversationNotFound { .. }
        | ChatError::MessageNotFound { .. }
        | ChatError::NodeNotFound { .. }
        | ChatError::BranchNotFound { .. } => ApiError::not_found(err.to_string()),
        ChatError::ModelNotReady { .. }
        | ChatError::AttachmentTooLarge { .. }
        | ChatError::AttachmentNotFound { .. }
        | ChatError::UnsupportedModality { .. }
        | ChatError::ContextFull { .. }
        | ChatError::ToolDenied { .. }
        | ChatError::BackendUnreachable { .. }
        | ChatError::Cancelled { .. }
        | ChatError::Store { .. }
        | ChatError::Io { .. }
        | ChatError::Serialization { .. }
        | ChatError::PresetNotFound { .. }
        | ChatError::BackendError { .. }
        | ChatError::DecryptionFailed { .. }
        | ChatError::InvalidKey { .. }
        | ChatError::Internal { .. }
        | ChatError::Vcs { .. }
        | ChatError::Config { .. } => {
            ApiError::internal(err.to_string(), ERROR_TYPE_TRAJECTORY_STORE)
        }
    }
}

fn parse_conversation_id(raw: &str) -> Result<ConversationId, ApiError> {
    ConversationId::try_from(raw)
        .map_err(ChatError::from)
        .map_err(|e| map_chat_error(&e))
}

/// Handle `GET /v1/flm/conversations/{id}/messages?before_index=&limit=`.
///
/// # Errors
/// Returns [`ApiError::NotImplemented`] without an attached store, [`ApiError::BadRequest`]
/// for malformed identifiers or a zero `limit`, [`ApiError::NotFound`] for unknown or
/// cross-tenant conversations, and [`ApiError::Internal`] for store failures.
pub async fn handle_get_trajectory_page(
    State(state): State<Arc<AppState>>,
    client_ext: Option<Extension<AuthenticatedClient>>,
    AxumPath(conversation): AxumPath<String>,
    Query(query): Query<TrajectoryPageQuery>,
) -> Result<Json<TrajectoryPage>, ApiError> {
    let app = attached_app(&state)?;
    let conv_id = parse_conversation_id(&conversation)?;
    if let Some(tenant) = resolve_trajectory_tenant_scope(&state, client_ext.as_ref()) {
        verify_conversation_owned_by_tenant(&state, app.store_dir(), conv_id.as_str(), &tenant)
            .await?;
    }
    let limit = match query.limit {
        Some(0) => return Err(ApiError::bad_request(MSG_TRAJECTORY_LIMIT_ZERO)),
        Some(limit) => limit,
        None => flm_chat::DEFAULT_TRAJECTORY_PAGE_SIZE,
    };
    let tree = app
        .get_conversation(&conv_id)
        .await
        .map_err(|e| map_chat_error(&e))?;
    let page =
        build_trajectory_page(&tree, query.before_index, limit).map_err(|e| map_chat_error(&e))?;
    Ok(Json(page))
}

/// Handle `GET /v1/flm/conversations/{id}/messages/{msg}`.
///
/// # Errors
/// Returns [`ApiError::NotImplemented`] without an attached store, [`ApiError::BadRequest`]
/// for malformed identifiers, [`ApiError::NotFound`] when the conversation or message is
/// absent or owned by another tenant, and [`ApiError::Internal`] for store failures.
pub async fn handle_get_trajectory_message(
    State(state): State<Arc<AppState>>,
    client_ext: Option<Extension<AuthenticatedClient>>,
    AxumPath((conversation, message)): AxumPath<(String, String)>,
) -> Result<Json<TrajectoryMessage>, ApiError> {
    let app = attached_app(&state)?;
    let conv_id = parse_conversation_id(&conversation)?;
    if let Some(tenant) = resolve_trajectory_tenant_scope(&state, client_ext.as_ref()) {
        verify_conversation_owned_by_tenant(&state, app.store_dir(), conv_id.as_str(), &tenant)
            .await?;
    }
    let msg_id = MessageId::try_from(message.as_str())
        .map_err(ChatError::from)
        .map_err(|e| map_chat_error(&e))?;
    let tree = app
        .get_conversation(&conv_id)
        .await
        .map_err(|e| map_chat_error(&e))?;
    match find_trajectory_message(&tree, &msg_id).map_err(|e| map_chat_error(&e))? {
        Some(found) => Ok(Json(found)),
        None => Err(ApiError::not_found(format!(
            "{MSG_TRAJECTORY_MESSAGE_NOT_FOUND}: '{message}'"
        ))),
    }
}

/// Handle `GET /v1/flm/session`.
///
/// Responds `200` with the persisted [`SessionState`] JSON (isolated per authenticated tenant),
/// or `204 No Content` when no session state has been stored yet.
///
/// # Errors
/// Returns [`ApiError::NotImplemented`] without an attached store and [`ApiError::Internal`]
/// for store failures.
pub async fn handle_get_session_state(
    State(state): State<Arc<AppState>>,
    client_ext: Option<Extension<AuthenticatedClient>>,
) -> Result<(StatusCode, Json<Option<SessionState>>), ApiError> {
    let app = attached_app(&state)?;
    let session = if let Some(tenant) = resolve_trajectory_tenant_scope(&state, client_ext.as_ref())
    {
        load_tenant_session_async(state.state_id(), app.store_dir(), &tenant).await
    } else {
        app.get_session_state()
            .await
            .map_err(|e| map_chat_error(&e))?
    };
    let status = if session.is_some() {
        StatusCode::OK
    } else {
        StatusCode::NO_CONTENT
    };
    Ok((status, Json(session)))
}

/// Handle `PUT /v1/flm/session`.
///
/// # Errors
/// Returns [`ApiError::NotImplemented`] without an attached store, [`ApiError::Forbidden`] or
/// [`ApiError::NotFound`] on cross-tenant or unknown conversation references, and
/// [`ApiError::Internal`] for store failures.
pub async fn handle_put_session_state(
    State(state): State<Arc<AppState>>,
    client_ext: Option<Extension<AuthenticatedClient>>,
    Json(session): Json<SessionState>,
) -> Result<StatusCode, ApiError> {
    let app = attached_app(&state)?;
    if let Some(tenant) = resolve_trajectory_tenant_scope(&state, client_ext.as_ref()) {
        if let Some(ref active_conv) = session.active_conversation_id {
            verify_session_conversation_for_tenant(&state, &app, active_conv.as_str(), &tenant)
                .await?;
        }
        if let Some(ref inflight) = session.in_flight {
            verify_session_conversation_for_tenant(
                &state,
                &app,
                inflight.conv_id.as_str(),
                &tenant,
            )
            .await?;
        }
        store_tenant_session_async(state.state_id(), app.store_dir(), &tenant, &session).await?;
        return Ok(StatusCode::NO_CONTENT);
    }
    app.put_session_state(&session)
        .await
        .map_err(|e| map_chat_error(&e))?;
    Ok(StatusCode::NO_CONTENT)
}
