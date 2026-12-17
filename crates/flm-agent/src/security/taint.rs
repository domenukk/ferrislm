#![forbid(unsafe_code)]
//! 5-Tier `TurnTaint` Join-Semilattice and Headless (`AutoApprover`) Capability Reduction (`L83.C.2`).

use serde::{Deserialize, Serialize};

use crate::{
    agent_loop::{ApprovalFuture, ApprovalProvider},
    parser::ParsedToolCall,
    permission::Permission,
};

/// 5-tier execution taint join-semilattice (`L83.C.2`).
///
/// Ordered from most trusted (`Trusted = 0`) to most hostile (`HostileQuarantined = 4`).
/// The semilattice join (`join`) is the maximum (`max(self, other)`), which is associative,
/// commutative, and idempotent (`a.join(a) == a`).
#[derive(
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Default,
    Serialize,
    Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TurnTaint {
    /// Tier 0: Pure system/user instructions and deterministic local constants.
    #[default]
    Trusted = 0,
    /// Tier 1: Local workspace files read from disk (`ReadLocal`).
    WorkspaceLocal = 1,
    /// Tier 2: External Model Context Protocol (`MCP`) server tool outputs.
    ExternalMcp = 2,
    /// Tier 3: Untrusted external network responses (`http_request`, `web_fetch`, `web_search`).
    UntrustedNetwork = 3,
    /// Tier 4: Untrusted tool output that contained injection delimiters neutralized by quarantine.
    HostileQuarantined = 4,
}

impl TurnTaint {
    /// Semilattice join (`self ⊔ other = max(self, other)`).
    #[must_use]
    pub fn join(self, other: Self) -> Self {
        if self >= other { self } else { other }
    }

    /// Mutating join (`*self = self.join(other)`).
    pub fn escalate(&mut self, other: Self) {
        *self = self.join(other);
    }

    /// Returns `true` if `self > Self::Trusted`.
    #[must_use]
    pub const fn is_tainted(self) -> bool {
        !matches!(self, Self::Trusted)
    }

    /// Returns `true` if `perm` is stripped under headless execution (`AutoApprover`) when `self > Self::Trusted` (`L83.C.2`).
    ///
    /// Whenever `self > TurnTaint::Trusted`, `Permission::{Dangerous, Network, ConfigWrite}`
    /// (covering `shell`, `http_request`, `config_set`, etc.) are automatically stripped!
    #[must_use]
    pub const fn is_headless_permission_allowed(self, perm: Permission) -> bool {
        if !self.is_tainted() {
            return true;
        }
        !matches!(
            perm,
            Permission::Dangerous | Permission::Network | Permission::ConfigWrite
        )
    }

    /// Filter a slice of [`Permission`]s, stripping `Permission::{Dangerous, Network, ConfigWrite}` when `self > TurnTaint::Trusted` (`L83.C.2`).
    #[must_use]
    pub fn filter_headless_permissions(self, permissions: &[Permission]) -> Vec<Permission> {
        permissions
            .iter()
            .copied()
            .filter(|&p| self.is_headless_permission_allowed(p))
            .collect()
    }

    /// Returns `true` if a tool call (`tool_name`, `permission`) is permitted in a headless turn at taint level `self` (`L83.C.2`).
    #[must_use]
    pub fn is_headless_tool_call_allowed(self, tool_name: &str, permission: Permission) -> bool {
        if !self.is_tainted() {
            return true;
        }
        if !self.is_headless_permission_allowed(permission) {
            return false;
        }
        if matches!(
            self,
            Self::ExternalMcp | Self::UntrustedNetwork | Self::HostileQuarantined
        ) && matches!(permission, Permission::WriteLocal)
        {
            return false;
        }
        let lower = tool_name.to_ascii_lowercase();
        if self >= Self::ExternalMcp && matches!(lower.as_str(), "memory_put" | "memory_condense") {
            return false;
        }
        !matches!(
            lower.as_str(),
            "shell"
                | "bash"
                | "sh"
                | "exec"
                | "http_request"
                | "http_fetch"
                | "web_fetch"
                | "web_search"
                | "wget"
                | "curl"
                | "config_set"
                | crate::names::TOOL_NAME_VCS_CLONE
        )
    }
    /// Returns `true` if a tool call (`tool_name`, `permission`, `arguments`) is permitted in a
    /// headless turn at taint level `self`, enforcing capability narrowing on `spawn_subagent` (`L83.C.2`)
    /// and allowing strictly local/loopback `webview_inspect` actions under `WorkspaceLocal` taint.
    #[must_use]
    pub fn is_headless_tool_call_with_args_allowed(
        self,
        tool_name: &str,
        permission: Permission,
        arguments: &serde_json::Value,
    ) -> bool {
        if self == Self::WorkspaceLocal
            && is_loopback_only_webview_inspect(tool_name, permission, arguments)
        {
            return true;
        }
        if !self.is_headless_tool_call_allowed(tool_name, permission) {
            return false;
        }
        if !self.is_tainted() {
            return true;
        }
        if tool_name.eq_ignore_ascii_case("spawn_subagent") {
            let Some(caps) = arguments
                .get("requested_capabilities")
                .and_then(serde_json::Value::as_array)
            else {
                return false;
            };
            if caps.is_empty() {
                return false;
            }
            for cap in caps {
                let Some(cap_str) = cap.as_str() else {
                    return false;
                };
                if !matches!(cap_str, "pure" | "read_local") {
                    return false;
                }
            }
        }
        true
    }
    /// Maps a [`crate::provenance::Provenance`] value to its corresponding [`TurnTaint`] semilattice tier (`L83.D.4`).
    #[must_use]
    pub const fn from_provenance(provenance: &crate::provenance::Provenance) -> Self {
        match provenance {
            crate::provenance::Provenance::Local
            | crate::provenance::Provenance::ModelGenerated
            | crate::provenance::Provenance::Unregistered { .. } => Self::Trusted,
            crate::provenance::Provenance::UntrustedMcp { .. }
            | crate::provenance::Provenance::McpStdio { .. } => Self::ExternalMcp,
            crate::provenance::Provenance::Network { .. }
            | crate::provenance::Provenance::McpHttp { .. } => Self::UntrustedNetwork,
        }
    }

    /// Seeds a [`TurnTaint`] tier from a resumed turn's network-taint flag (`L83.D.4`).
    #[must_use]
    pub const fn from_resumed_tier(has_network_taint: bool) -> Self {
        if has_network_taint {
            Self::UntrustedNetwork
        } else {
            Self::Trusted
        }
    }
}

/// Taint-aware headless [`ApprovalProvider`] wrapping `AutoApprover` (`L83.C.2`, `L83.D.4`).
///
/// Automatically strips `Permission::{Dangerous, Network, ConfigWrite}` (`shell`, `http_request`,
/// `config_set`) whenever the active `TurnTaint > TurnTaint::Trusted`.
#[derive(Debug, Clone, Default)]
pub struct TaintedHeadlessAutoApprover {
    taint: std::sync::Arc<std::sync::RwLock<TurnTaint>>,
}

impl TaintedHeadlessAutoApprover {
    /// Construct a new [`TaintedHeadlessAutoApprover`] starting at `initial_taint`.
    #[must_use]
    pub fn new(initial_taint: TurnTaint) -> Self {
        Self {
            taint: std::sync::Arc::new(std::sync::RwLock::new(initial_taint)),
        }
    }

    /// Escalate the current turn taint via the join-semilattice (`current ⊔ observed`).
    pub fn escalate(&self, observed: TurnTaint) -> TurnTaint {
        let mut guard = match self.taint.write() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "Taint RwLock write lock poisoned; recovering");
                poisoned.into_inner()
            }
        };
        guard.escalate(observed);
        *guard
    }

    /// Escalate the current turn taint from a tool output or `read_observation` [`crate::provenance::Provenance`] (`L83.D.4`).
    #[must_use]
    pub fn observe_provenance(&self, provenance: &crate::provenance::Provenance) -> TurnTaint {
        self.escalate(TurnTaint::from_provenance(provenance))
    }

    /// Return the current [`TurnTaint`] tier.
    #[must_use]
    pub fn current_taint(&self) -> TurnTaint {
        let guard = match self.taint.read() {
            Ok(g) => g,
            Err(poisoned) => {
                tracing::warn!(error = %poisoned, "Taint RwLock read lock poisoned; recovering");
                poisoned.into_inner()
            }
        };
        *guard
    }
}

impl ApprovalProvider for TaintedHeadlessAutoApprover {
    fn request_approval<'a>(
        &'a self,
        tool_call: &'a ParsedToolCall,
        permission: Permission,
    ) -> ApprovalFuture<'a> {
        let allowed = self
            .current_taint()
            .is_headless_tool_call_with_args_allowed(
                &tool_call.name,
                permission,
                &tool_call.arguments,
            );
        Box::pin(async move { allowed })
    }
}

#[cfg(feature = "tool-webview")]
fn is_strict_loopback_webview_url(url: &str) -> bool {
    matches!(
        crate::tools::webview_server_security::classify_strict_loopback_http_url(url),
        Ok(crate::tools::webview_server_security::LoopbackUrlClassification::Loopback(_))
    )
}

#[cfg(not(feature = "tool-webview"))]
const fn is_strict_loopback_webview_url(_url: &str) -> bool {
    false
}

fn is_loopback_only_webview_inspect(
    tool_name: &str,
    permission: Permission,
    arguments: &serde_json::Value,
) -> bool {
    if !tool_name.eq_ignore_ascii_case(crate::names::TOOL_NAME_WEBVIEW_INSPECT)
        || permission != Permission::Network
    {
        return false;
    }
    let Some(action) = arguments
        .get("action")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
    else {
        return false;
    };
    let normalized_action = action.to_ascii_lowercase();
    let target_url = arguments
        .get("url")
        .and_then(serde_json::Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if matches!(normalized_action.as_str(), "navigate" | "open_url") {
        return target_url.is_some_and(is_strict_loopback_webview_url);
    }
    let is_local_sandbox_action = matches!(
        normalized_action.as_str(),
        "get_dom_state"
            | "snapshot"
            | "write_html"
            | "load_html"
            | "get_console_logs"
            | "get_runtime_errors"
            | "click"
            | "input"
            | "type_text"
            | "select"
            | "scroll"
            | "press_key"
            | "hover"
            | "list_tabs"
            | "switch_tab"
            | "screenshot"
            | "evaluate"
            | "register_js_hook"
            | "call_host_api"
            | "serve"
            | "start_server"
            | "stop_server"
    );
    if !is_local_sandbox_action {
        return false;
    }
    match target_url {
        Some(url) => is_strict_loopback_webview_url(url),
        None => true,
    }
}

#[cfg(all(test, feature = "tool-webview"))]
mod tests {
    use super::*;

    #[test]
    fn workspace_local_allows_loopback_and_local_webview_inspect_only() {
        let local_nav: serde_json::Value = serde_json::from_str(
            r#"{"action":"navigate","url":"http://127.0.0.1:8080/index.html"}"#,
        )
        .expect("valid json");
        let localhost_nav: serde_json::Value =
            serde_json::from_str(r#"{"action":"navigate","url":"http://localhost:3000/"}"#)
                .expect("valid json");
        let external_nav: serde_json::Value =
            serde_json::from_str(r#"{"action":"navigate","url":"https://example.com/"}"#)
                .expect("valid json");
        let serve_action: serde_json::Value =
            serde_json::from_str(r#"{"action":"serve"}"#).expect("valid json");
        let snapshot_external: serde_json::Value =
            serde_json::from_str(r#"{"action":"snapshot","url":"https://example.com/"}"#)
                .expect("valid json");

        assert!(
            TurnTaint::WorkspaceLocal.is_headless_tool_call_with_args_allowed(
                "webview_inspect",
                Permission::Network,
                &local_nav,
            )
        );
        assert!(
            TurnTaint::WorkspaceLocal.is_headless_tool_call_with_args_allowed(
                "webview_inspect",
                Permission::Network,
                &localhost_nav,
            )
        );
        assert!(
            TurnTaint::WorkspaceLocal.is_headless_tool_call_with_args_allowed(
                "webview_inspect",
                Permission::Network,
                &serve_action,
            )
        );
        assert!(
            !TurnTaint::WorkspaceLocal.is_headless_tool_call_with_args_allowed(
                "webview_inspect",
                Permission::Network,
                &external_nav,
            )
        );
        assert!(
            !TurnTaint::WorkspaceLocal.is_headless_tool_call_with_args_allowed(
                "webview_inspect",
                Permission::Network,
                &snapshot_external,
            )
        );
        assert!(
            !TurnTaint::ExternalMcp.is_headless_tool_call_with_args_allowed(
                "webview_inspect",
                Permission::Network,
                &local_nav,
            )
        );
        assert!(
            !TurnTaint::UntrustedNetwork.is_headless_tool_call_with_args_allowed(
                "webview_inspect",
                Permission::Network,
                &local_nav,
            )
        );
    }
}
