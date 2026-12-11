#![forbid(unsafe_code)]
//! PermissionBroker trait and approval mechanisms for interactive agent runs.
//!
//! Decouples interactive approval prompts (CLI terminal, Flutter modal card,
//! auto-deny server) from the security `Policy` decision engine.

use std::{fmt, future::Future, pin::Pin, sync::Arc};

use flm_config::ApprovalGrantScope;
use serde::{Deserialize, Serialize};

use crate::{
    agent_loop::{ApprovalFuture, ApprovalProvider},
    parser::ParsedToolCall,
    permission::Permission,
};

/// Type alias for the boxed future returned by a [`PermissionBroker`].
pub type BrokerApprovalFuture<'a> = Pin<Box<dyn Future<Output = ApprovalGrantScope> + Send + 'a>>;

/// Structured approval request delivered to a [`PermissionBroker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    /// Unique identifier for this approval inquiry.
    pub id: String,
    /// Identifier of the active conversation or session, if available.
    pub session_id: Option<String>,
    /// Name of the tool requesting execution.
    pub tool_name: String,
    /// Permission level associated with the requested operation.
    pub permission: Permission,
    /// Optional target argument (e.g. file path, shell command, or domain).
    pub target: Option<String>,
    /// Human-readable explanation of why user authorization is required.
    pub reason: String,
    /// Available grant scopes presented to the user.
    pub available_scopes: Vec<ApprovalGrantScope>,
    /// Whether this tool call originated from inside a running `python` (`monty`) script.
    #[serde(default)]
    pub from_python_script: bool,
}

impl ApprovalRequest {
    /// Constructs a new approval request with standard grant scopes.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        tool_name: impl Into<String>,
        permission: Permission,
        target: Option<String>,
        reason: impl Into<String>,
    ) -> Self {
        let name = tool_name.into();
        let scopes = Self::default_scopes_for_tool(&name, &target);
        Self {
            id: id.into(),
            session_id: None,
            tool_name: name,
            permission,
            target,
            reason: reason.into(),
            available_scopes: scopes,
            from_python_script: false,
        }
    }

    /// Marks this request as originating from inside a running `python` (`monty`) script,
    /// exposing `ApprovalGrantScope::AbortScript` in the popup so the user can stop the script.
    #[must_use]
    pub fn with_from_python_script(mut self, from_python_script: bool) -> Self {
        self.from_python_script = from_python_script;
        if from_python_script
            && !self
                .available_scopes
                .contains(&ApprovalGrantScope::AbortScript)
        {
            self.available_scopes.push(ApprovalGrantScope::AbortScript);
        }
        self
    }

    /// Attaches an optional session identifier.
    #[must_use]
    pub fn with_session_id(mut self, session_id: Option<String>) -> Self {
        self.session_id = session_id;
        self
    }

    /// Infers default available grant scopes based on tool name and target.
    #[must_use]
    pub fn default_scopes_for_tool(
        tool_name: &str,
        target: &Option<String>,
    ) -> Vec<ApprovalGrantScope> {
        let mut scopes = vec![
            ApprovalGrantScope::AllowOnce,
            ApprovalGrantScope::AllowForSession,
        ];

        match tool_name {
            "shell" => {
                scopes.push(ApprovalGrantScope::AllowExactCommandAlways);
                scopes.push(ApprovalGrantScope::AllowCommandPrefixAlways);
                scopes.push(ApprovalGrantScope::NeverAllowCommand);
            }
            "file_read" | "file_write" | "list_dir" if target.is_some() => {
                scopes.push(ApprovalGrantScope::AllowThisFileAlways);
                scopes.push(ApprovalGrantScope::AllowThisFolderAlways);
                scopes.push(ApprovalGrantScope::NeverAllowPath);
            }
            _ => {}
        }

        scopes.push(ApprovalGrantScope::DenyOnce);
        scopes
    }
}

/// Core interface for mediating sensitive tool execution requests.
///
/// Frontends (CLI readline, Flutter UI approval card, Server auto-denier, test harnesses)
/// implement this trait to present authorization inquiries to users or automated policies.
pub trait PermissionBroker: Send + Sync {
    /// Prompts for authorization, returning the granted [`ApprovalGrantScope`].
    fn request(&self, req: ApprovalRequest) -> BrokerApprovalFuture<'_>;
}

/// An automated permission broker that immediately denies all requests.
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoDenyBroker;

impl PermissionBroker for AutoDenyBroker {
    fn request(&self, _req: ApprovalRequest) -> BrokerApprovalFuture<'_> {
        Box::pin(std::future::ready(ApprovalGrantScope::DenyOnce))
    }
}

/// An automated permission broker that immediately approves all requests for single execution.
#[derive(Debug, Clone, Copy, Default)]
pub struct AutoApproveBroker;

impl PermissionBroker for AutoApproveBroker {
    fn request(&self, _req: ApprovalRequest) -> BrokerApprovalFuture<'_> {
        Box::pin(std::future::ready(ApprovalGrantScope::AllowOnce))
    }
}

/// A closure-backed synchronous permission broker for tests and scripting.
pub struct FnPermissionBroker<F>
where
    F: Fn(&ApprovalRequest) -> ApprovalGrantScope + Send + Sync,
{
    handler: F,
}

impl<F> fmt::Debug for FnPermissionBroker<F>
where
    F: Fn(&ApprovalRequest) -> ApprovalGrantScope + Send + Sync,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("FnPermissionBroker")
    }
}

impl<F> FnPermissionBroker<F>
where
    F: Fn(&ApprovalRequest) -> ApprovalGrantScope + Send + Sync,
{
    /// Creates a new closure-backed permission broker.
    #[must_use]
    pub const fn new(handler: F) -> Self {
        Self { handler }
    }
}

impl<F> PermissionBroker for FnPermissionBroker<F>
where
    F: Fn(&ApprovalRequest) -> ApprovalGrantScope + Send + Sync,
{
    fn request(&self, req: ApprovalRequest) -> BrokerApprovalFuture<'_> {
        let decision = (self.handler)(&req);
        Box::pin(std::future::ready(decision))
    }
}

/// Pending approval item forwarded across an async channel.
#[derive(Debug)]
pub struct PendingApproval {
    /// The inbound request details.
    pub request: ApprovalRequest,
    /// Channel sender to return the granted scope.
    pub responder: tokio::sync::oneshot::Sender<ApprovalGrantScope>,
}

/// Channel-backed permission broker for dispatching requests to UI event loops.
#[derive(Debug, Clone)]
pub struct ChannelPermissionBroker {
    sender: tokio::sync::mpsc::Sender<PendingApproval>,
}

impl ChannelPermissionBroker {
    /// Creates a new channel broker attached to the provided sender.
    #[must_use]
    pub const fn new(sender: tokio::sync::mpsc::Sender<PendingApproval>) -> Self {
        Self { sender }
    }
}

impl PermissionBroker for ChannelPermissionBroker {
    fn request(&self, req: ApprovalRequest) -> BrokerApprovalFuture<'_> {
        let sender = self.sender.clone();
        Box::pin(async move {
            let (tx, rx) = tokio::sync::oneshot::channel();
            let pending = PendingApproval {
                request: req,
                responder: tx,
            };

            if sender.send(pending).await.is_err() {
                tracing::error!("Permission broker receiver dropped, auto-denying");
                return ApprovalGrantScope::DenyOnce;
            }

            rx.await.unwrap_or(ApprovalGrantScope::DenyOnce)
        })
    }
}

/// Structured audit entry recording an authorization decision made by a [`PermissionBroker`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionAuditEntry {
    /// Unique approval request ID.
    pub request_id: String,
    /// Active session or conversation ID, if any.
    pub session_id: Option<String>,
    /// Name of the tool requesting execution.
    pub tool_name: String,
    /// Permission level requested.
    pub permission: Permission,
    /// Target argument (path, command, URL), if any.
    pub target: Option<String>,
    /// Granted scope decision.
    pub granted_scope: ApprovalGrantScope,
    /// Whether the tool execution was permitted as a result.
    pub allowed: bool,
}

impl PermissionAuditEntry {
    /// Returns whether the granted scope permits execution.
    #[must_use]
    pub const fn scope_is_allowed(scope: &ApprovalGrantScope) -> bool {
        matches!(
            scope,
            ApprovalGrantScope::AllowOnce
                | ApprovalGrantScope::AllowForSession
                | ApprovalGrantScope::AllowThisFileAlways
                | ApprovalGrantScope::AllowThisFolderAlways
                | ApprovalGrantScope::AllowExactCommandAlways
                | ApprovalGrantScope::AllowCommandPrefixAlways
        )
    }

    /// Constructs a new audit entry from an [`ApprovalRequest`] and resulting [`ApprovalGrantScope`].
    #[must_use]
    pub fn from_request(req: &ApprovalRequest, granted_scope: ApprovalGrantScope) -> Self {
        let allowed = Self::scope_is_allowed(&granted_scope);
        Self {
            request_id: req.id.clone(),
            session_id: req.session_id.clone(),
            tool_name: req.tool_name.clone(),
            permission: req.permission,
            target: req.target.clone(),
            granted_scope,
            allowed,
        }
    }
}

/// A wrapper around a [`PermissionBroker`] that records structured [`PermissionAuditEntry`] logs.
pub struct AuditingPermissionBroker {
    inner: Arc<dyn PermissionBroker>,
    audit_log: Arc<std::sync::Mutex<Vec<PermissionAuditEntry>>>,
}

impl fmt::Debug for AuditingPermissionBroker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuditingPermissionBroker")
            .field("entries", &self.audit_log().len())
            .finish_non_exhaustive()
    }
}

impl AuditingPermissionBroker {
    /// Creates a new auditing broker wrapping `inner`.
    #[must_use]
    pub fn new(inner: Arc<dyn PermissionBroker>) -> Self {
        Self {
            inner,
            audit_log: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    /// Returns a snapshot of all recorded permission audit entries.
    #[must_use]
    pub fn audit_log(&self) -> Vec<PermissionAuditEntry> {
        self.audit_log
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "AuditingPermissionBroker audit_log mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .clone()
    }

    /// Clears all recorded audit entries.
    pub fn clear_audit_log(&self) {
        self.audit_log
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "AuditingPermissionBroker audit_log mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .clear();
    }
}

impl PermissionBroker for AuditingPermissionBroker {
    fn request(&self, req: ApprovalRequest) -> BrokerApprovalFuture<'_> {
        let inner = self.inner.clone();
        let audit_log = self.audit_log.clone();
        Box::pin(async move {
            let scope = inner.request(req.clone()).await;
            let entry = PermissionAuditEntry::from_request(&req, scope.clone());
            audit_log
                .lock()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "AuditingPermissionBroker audit_log mutex poisoned; recovering");
                    poisoned.into_inner()
                })
                .push(entry);
            scope
        })
    }
}

/// Adapter bridging a [`PermissionBroker`] into the legacy [`ApprovalProvider`] interface.
pub struct BrokerApprovalAdapter {
    broker: Arc<dyn PermissionBroker>,
    audit_log: Arc<std::sync::Mutex<Vec<PermissionAuditEntry>>>,
}

impl fmt::Debug for BrokerApprovalAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BrokerApprovalAdapter")
    }
}

impl BrokerApprovalAdapter {
    /// Creates a new adapter wrapping the given broker.
    #[must_use]
    pub fn new(broker: Arc<dyn PermissionBroker>) -> Self {
        Self {
            broker,
            audit_log: Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    /// Returns a snapshot of all recorded permission audit entries.
    #[must_use]
    pub fn audit_log(&self) -> Vec<PermissionAuditEntry> {
        self.audit_log
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "BrokerApprovalAdapter audit_log mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .clone()
    }

    /// Clears all recorded audit entries.
    pub fn clear_audit_log(&self) {
        self.audit_log
            .lock()
            .unwrap_or_else(|poisoned| {
                tracing::warn!(error = %poisoned, "BrokerApprovalAdapter audit_log mutex poisoned; recovering");
                poisoned.into_inner()
            })
            .clear();
    }

    fn extract_target(tool_call: &ParsedToolCall) -> Option<String> {
        if let Some(cmd) = tool_call.arguments.get("command").and_then(|v| v.as_str()) {
            return Some(cmd.to_owned());
        }
        if let Some(path) = tool_call.arguments.get("path").and_then(|v| v.as_str()) {
            return Some(path.to_owned());
        }
        if let Some(url) = tool_call.arguments.get("url").and_then(|v| v.as_str()) {
            return Some(url.to_owned());
        }
        None
    }
}

impl ApprovalProvider for BrokerApprovalAdapter {
    fn request_approval<'a>(
        &'a self,
        tool_call: &'a ParsedToolCall,
        permission: Permission,
    ) -> ApprovalFuture<'a> {
        let target = Self::extract_target(tool_call);
        let req = ApprovalRequest::new(
            tool_call.id.to_string(),
            tool_call.name.clone(),
            permission,
            target,
            format!("Permission required to execute tool '{}'", tool_call.name),
        );
        let audit_log = self.audit_log.clone();

        Box::pin(async move {
            let scope = self.broker.request(req.clone()).await;
            let entry = PermissionAuditEntry::from_request(&req, scope);
            let allowed = entry.allowed;
            audit_log
                .lock()
                .unwrap_or_else(|poisoned| {
                    tracing::warn!(error = %poisoned, "BrokerApprovalAdapter audit_log mutex poisoned; recovering");
                    poisoned.into_inner()
                })
                .push(entry);
            allowed
        })
    }
}

/// Adapter bridging an [`ApprovalProvider`] into the [`PermissionBroker`] interface.
///
/// Allows embedded runtimes (such as [`crate::tools::PythonTool`]) to delegate authorization
/// requests (`open(..., 'w')`, `replace_file_content`, `tools.*`) to the active [`crate::agent_loop::AgentLoop`]
/// approval provider.
pub struct ApprovalProviderBrokerAdapter {
    provider: Arc<dyn ApprovalProvider>,
}

impl fmt::Debug for ApprovalProviderBrokerAdapter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApprovalProviderBrokerAdapter")
    }
}

impl ApprovalProviderBrokerAdapter {
    /// Creates a new [`PermissionBroker`] adapter delegating to `provider`.
    #[must_use]
    pub fn new(provider: Arc<dyn ApprovalProvider>) -> Self {
        Self { provider }
    }
}

impl PermissionBroker for ApprovalProviderBrokerAdapter {
    fn request(&self, req: ApprovalRequest) -> BrokerApprovalFuture<'_> {
        let provider = Arc::clone(&self.provider);
        Box::pin(async move {
            #[derive(serde::Serialize)]
            struct RawTargetArgs<'a> {
                target: &'a str,
            }

            let args_val = match req.target.as_deref() {
                Some(raw) => match serde_json::from_str::<serde_json::Value>(raw) {
                    Ok(parsed) => parsed,
                    Err(_non_json) => match serde_json::to_value(RawTargetArgs { target: raw }) {
                        Ok(val) => val,
                        Err(err) => {
                            tracing::error!(
                                error = %err,
                                "failed serializing fallback approval target arguments"
                            );
                            serde_json::Value::Object(serde_json::Map::new())
                        }
                    },
                },
                None => serde_json::Value::Object(serde_json::Map::new()),
            };
            let arguments_raw = args_val.to_string();
            let parsed_call = ParsedToolCall {
                index: 0,
                id: crate::types::ToolCallId::new(req.id),
                name: req.tool_name,
                arguments: args_val,
                arguments_raw,
                was_repaired: false,
            };
            if provider
                .request_approval(&parsed_call, req.permission)
                .await
            {
                ApprovalGrantScope::AllowOnce
            } else {
                ApprovalGrantScope::DenyOnce
            }
        })
    }
}
