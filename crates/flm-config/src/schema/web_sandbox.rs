#![forbid(unsafe_code)]
//! Cross-platform Web Sandbox (`[web_sandbox]`) and 1-Click MCP OAuth PKCE preset schemas (`Track L138.G.4`).
//!
//! Companion to `docs/design/web_sandbox_and_browser.md` §4–§6 and `docs/design/personal_assistant_and_channels.md` §8.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

const fn default_ws_true() -> bool {
    true
}

/// Canonical Web Sandbox backend mode (`docs/design/web_sandbox_and_browser.md` §6.1, `Track L138.G.4`, `L188.G`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WebSandboxBackendModeConfig {
    /// Automatic platform selection (`auto`, default): resolves to native OS `WebView` when
    /// registered (iOS/Android/macOS), else `Playwright` if present, else `EmbeddedDomEngine`.
    #[default]
    Auto,
    /// Deterministic pure-Rust HTML/DOM engine (`pure_rust_html_dom`).
    #[serde(alias = "embedded_dom_engine", alias = "embedded_dom")]
    PureRustHtmlDom,
    /// Persistent Chrome `DevTools` Protocol (CDP) browser connection (`cdp_chrome`).
    #[serde(alias = "cdp", alias = "chromium")]
    CdpChrome,
    /// Headless Playwright browser automation (`playwright`).
    #[serde(alias = "playwright_headless", alias = "headless")]
    Playwright,
    /// Native OS `WebView` (`WKWebView` / Android `WebView` / Desktop `WebView`).
    #[serde(alias = "native_webview", alias = "webview")]
    NativePlatformWebView,
    /// Browser HTML5 `<iframe sandbox srcdoc>` (`Flutter Web`).
    #[serde(alias = "iframe", alias = "srcdoc")]
    WebIframeSrcDoc,
}

impl WebSandboxBackendModeConfig {
    /// Returns the canonical `snake_case` wire string for this backend mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::PureRustHtmlDom => "pure_rust_html_dom",
            Self::CdpChrome => "cdp_chrome",
            Self::Playwright => "playwright",
            Self::NativePlatformWebView => "native_platform_webview",
            Self::WebIframeSrcDoc => "web_iframe_srcdoc",
        }
    }

    /// Parses a wire string into a [`WebSandboxBackendModeConfig`].
    #[must_use]
    pub fn parse_mode(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "pure_rust_html_dom" | "embedded_dom_engine" | "embedded_dom" | "embedded" => {
                Some(Self::PureRustHtmlDom)
            }
            "cdp_chrome" | "cdp" | "chromium" => Some(Self::CdpChrome),
            "playwright" | "playwright_headless" | "headless" => Some(Self::Playwright),
            "native_platform_webview" | "native_webview" | "webview" => {
                Some(Self::NativePlatformWebView)
            }
            "web_iframe_srcdoc" | "iframe" | "srcdoc" => Some(Self::WebIframeSrcDoc),
            _ => None,
        }
    }
}

/// `[web_sandbox]` configuration section in `agent.toml` (`docs/design/web_sandbox_and_browser.md` §4–§6, `Track L138.G.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebSandboxTomlConfig {
    /// Selected Web Sandbox backend mode (`auto`, `pure_rust_html_dom`, `cdp_chrome`, `playwright`, `native_platform_webview`, `web_iframe_srcdoc`).
    #[serde(default)]
    pub backend_mode: WebSandboxBackendModeConfig,
    /// Optional Chrome `DevTools` Protocol (CDP) WebSocket or HTTP endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cdp_endpoint: Option<String>,
    /// Optional persistent Chromium user profile directory (`--user-data-dir`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_data_dir: Option<String>,
    /// Optional explicit path to a local Chromium, Chrome, or Playwright executable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playwright_executable_path: Option<String>,
    /// Ordered list of custom JavaScript snippets injected into every page load before DOM snapshot capture.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub custom_init_scripts: Vec<String>,
    /// Whether arbitrary agent JavaScript evaluation (`WebViewAction::Evaluate`) is permitted.
    #[serde(default)]
    pub allow_js_eval: bool,
    /// Whether navigation to non-loopback external `http(s)://` URLs is permitted.
    #[serde(default = "default_ws_true")]
    pub allow_external_navigation: bool,
    /// Whether custom host JavaScript APIs (`window.flmHost.invoke(...)`) are exposed to sandboxed pages.
    #[serde(default)]
    pub allow_custom_host_apis: bool,
}

impl Default for WebSandboxTomlConfig {
    fn default() -> Self {
        Self {
            backend_mode: WebSandboxBackendModeConfig::Auto,
            cdp_endpoint: None,
            user_data_dir: None,
            playwright_executable_path: None,
            custom_init_scripts: Vec::new(),
            allow_js_eval: false,
            allow_external_navigation: true,
            allow_custom_host_apis: false,
        }
    }
}

impl WebSandboxTomlConfig {
    /// Creates a new [`WebSandboxTomlConfig`] with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when `self` equals [`Self::default`].
    #[must_use]
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// Returns `self.backend_mode` wrapped in `Some` for callers expecting `Option<WebSandboxBackendModeConfig>`.
    #[must_use]
    pub const fn parsed_backend_mode(&self) -> Option<WebSandboxBackendModeConfig> {
        Some(self.backend_mode)
    }

    /// Sets the [`WebSandboxBackendModeConfig`].
    #[must_use]
    pub const fn with_backend_mode(mut self, mode: WebSandboxBackendModeConfig) -> Self {
        self.backend_mode = mode;
        self
    }

    /// Sets the custom CDP WebSocket or HTTP endpoint.
    #[must_use]
    pub fn with_cdp_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        let ep = endpoint.into();
        let trimmed = ep.trim();
        self.cdp_endpoint = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        };
        self
    }

    /// Sets the persistent Chromium user data directory (`--user-data-dir`).
    #[must_use]
    pub fn with_user_data_dir(mut self, dir: impl Into<String>) -> Self {
        let raw = dir.into();
        let trimmed = raw.trim();
        self.user_data_dir = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        };
        self
    }

    /// Sets the explicit Playwright / Chromium executable path.
    #[must_use]
    pub fn with_playwright_executable_path(mut self, path: impl Into<String>) -> Self {
        let raw = path.into();
        let trimmed = raw.trim();
        self.playwright_executable_path = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        };
        self
    }

    /// Replaces the ordered custom init scripts list.
    #[must_use]
    pub fn with_custom_init_scripts(mut self, scripts: Vec<String>) -> Self {
        self.custom_init_scripts = scripts;
        self
    }

    /// Sets whether arbitrary JavaScript evaluation (`evaluate`) is permitted.
    #[must_use]
    pub const fn with_allow_js_eval(mut self, allow: bool) -> Self {
        self.allow_js_eval = allow;
        self
    }

    /// Sets whether external `http(s)://` navigation is permitted.
    #[must_use]
    pub const fn with_allow_external_navigation(mut self, allow: bool) -> Self {
        self.allow_external_navigation = allow;
        self
    }

    /// Sets whether custom host API hooks are exposed to guest pages.
    #[must_use]
    pub const fn with_allow_custom_host_apis(mut self, allow: bool) -> Self {
        self.allow_custom_host_apis = allow;
        self
    }
}

/// Canonical OAuth PKCE authentication prefix stored in `McpTransportConfig::Http::auth_token`.
pub const MCP_OAUTH_PKCE_TOKEN_PREFIX: &str = "oauth_pkce:";

/// Strongly-typed identifier for the 6 canonical 1-Click MCP OAuth PKCE presets (`docs/design/personal_assistant_and_channels.md` §8, `Track L138.G.4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpOAuthPresetId {
    /// Google Workspace (`Gmail, Calendar, Drive`).
    GoogleWorkspace,
    /// Slack (`Channels, DMs, Search`).
    Slack,
    /// GitHub (`Repos, Issues, PRs, Actions`).
    Github,
    /// Notion (`Pages, Databases, Search`).
    Notion,
    /// Home Assistant (`Entities, Automations, States`).
    HomeAssistant,
    /// Linear (`Issues, Projects, Cycles`).
    Linear,
}

impl McpOAuthPresetId {
    /// All 6 canonical MCP OAuth PKCE preset identifiers in UI display order.
    pub const ALL: [Self; 6] = [
        Self::GoogleWorkspace,
        Self::Slack,
        Self::Github,
        Self::Notion,
        Self::HomeAssistant,
        Self::Linear,
    ];

    /// Returns the canonical `snake_case` server identifier for this preset.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GoogleWorkspace => "google_workspace",
            Self::Slack => "slack",
            Self::Github => "github",
            Self::Notion => "notion",
            Self::HomeAssistant => "home_assistant",
            Self::Linear => "linear",
        }
    }

    /// Parses a preset identifier string into an [`McpOAuthPresetId`].
    #[must_use]
    pub fn parse_id(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "google_workspace" | "google-workspace" => Some(Self::GoogleWorkspace),
            "slack" => Some(Self::Slack),
            "github" => Some(Self::Github),
            "notion" => Some(Self::Notion),
            "home_assistant" | "home-assistant" => Some(Self::HomeAssistant),
            "linear" => Some(Self::Linear),
            _ => None,
        }
    }

    /// Returns the full [`McpOAuthPresetSpec`] for this preset identifier.
    #[must_use]
    pub fn spec(self) -> McpOAuthPresetSpec {
        let (label, description, url, scopes): (&str, &str, &str, &[&str]) = match self {
            Self::GoogleWorkspace => (
                "Google Workspace",
                "Gmail, Calendar, Drive",
                "https://mcp.googleapis.com/v1/sse",
                &[
                    "https://www.googleapis.com/auth/gmail.modify",
                    "https://www.googleapis.com/auth/calendar",
                    "https://www.googleapis.com/auth/drive.readonly",
                ],
            ),
            Self::Slack => (
                "Slack",
                "Channels, DMs, Search",
                "https://mcp.slack.com/v1/sse",
                &[
                    "channels:history",
                    "channels:read",
                    "chat:write",
                    "search:read",
                ],
            ),
            Self::Github => (
                "GitHub",
                "Repos, Issues, PRs, Actions",
                "https://api.githubcopilot.com/mcp/sse",
                &["repo", "read:org", "workflow"],
            ),
            Self::Notion => (
                "Notion",
                "Pages, Databases, Search",
                "https://mcp.notion.com/v1/sse",
                &["read_content", "update_content", "insert_content"],
            ),
            Self::HomeAssistant => (
                "Home Assistant",
                "Entities, Automations, States",
                "https://homeassistant.local:8123/mcp_server/sse",
                &["mcp:access"],
            ),
            Self::Linear => (
                "Linear",
                "Issues, Projects, Cycles",
                "https://mcp.linear.app/sse",
                &["read", "write", "issues:create"],
            ),
        };
        McpOAuthPresetSpec {
            id: self.as_str().to_owned(),
            preset_id: self,
            label: label.to_owned(),
            description: description.to_owned(),
            url: url.to_owned(),
            transport: "http_sse".to_owned(),
            oauth_enabled: true,
            auth_type: "oauth_pkce".to_owned(),
            oauth_scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
        }
    }
}

/// Canonical 1-Click MCP OAuth 2.1 + PKCE preset specification (`docs/design/personal_assistant_and_channels.md` §8, `Track L138.G.4`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpOAuthPresetSpec {
    /// Canonical server identifier (`"google_workspace"`, `"slack"`, `"github"`, `"notion"`, `"home_assistant"`, `"linear"`).
    pub id: String,
    /// Strongly-typed preset enum variant.
    pub preset_id: McpOAuthPresetId,
    /// Human-readable display title (e.g. `"Google Workspace"`).
    pub label: String,
    /// Short summary of capabilities (e.g. `"Gmail, Calendar, Drive"`).
    pub description: String,
    /// Canonical remote MCP HTTP+SSE endpoint URL.
    pub url: String,
    /// Canonical transport kind (`"http_sse"`).
    pub transport: String,
    /// Whether OAuth 2.1 + PKCE authentication is enabled (`true`).
    pub oauth_enabled: bool,
    /// Canonical authentication mechanism (`"oauth_pkce"`).
    pub auth_type: String,
    /// Default OAuth 2.1 scopes requested during PKCE authorization.
    pub oauth_scopes: Vec<String>,
}

impl McpOAuthPresetSpec {
    /// Returns all 6 canonical MCP OAuth PKCE presets.
    #[must_use]
    pub fn all() -> Vec<Self> {
        McpOAuthPresetId::ALL
            .into_iter()
            .map(McpOAuthPresetId::spec)
            .collect()
    }

    /// Looks up a canonical MCP OAuth PKCE preset by its identifier string.
    #[must_use]
    pub fn by_id(id: &str) -> Option<Self> {
        McpOAuthPresetId::parse_id(id).map(McpOAuthPresetId::spec)
    }

    /// Converts this preset into a canonical [`crate::mcp::McpServerConfig`] configured for
    /// `http_sse` transport and OAuth 2.1 + PKCE authentication.
    #[must_use]
    pub fn to_mcp_server_config(&self) -> crate::mcp::McpServerConfig {
        crate::mcp::McpServerConfig {
            id: self.id.clone(),
            enabled: true,
            transport: crate::mcp::McpTransportConfig::Http {
                url: self.url.clone(),
                auth_token: Some(format!(
                    "{}{}",
                    MCP_OAUTH_PKCE_TOKEN_PREFIX,
                    self.oauth_scopes.join(" ")
                )),
            },
            tool_overrides: BTreeMap::new(),
            description: Some(format!("{} ({})", self.label, self.description)),
        }
    }
}

/// Returns all 6 canonical 1-Click MCP OAuth PKCE preset specifications (`Track L138.G.4`).
#[must_use]
pub fn all_mcp_oauth_presets() -> Vec<McpOAuthPresetSpec> {
    McpOAuthPresetSpec::all()
}

impl crate::mcp::McpServerConfig {
    /// Returns the HTTP/SSE endpoint URL when this server uses [`crate::mcp::McpTransportConfig::Http`].
    #[must_use]
    pub const fn http_url(&self) -> Option<&str> {
        match &self.transport {
            crate::mcp::McpTransportConfig::Http { url, .. } => Some(url.as_str()),
            crate::mcp::McpTransportConfig::Stdio { .. } => None,
        }
    }

    /// Returns `true` if this server is configured for OAuth 2.1 + PKCE authentication.
    #[must_use]
    pub fn oauth_enabled(&self) -> bool {
        match &self.transport {
            crate::mcp::McpTransportConfig::Http {
                auth_token: Some(tok),
                ..
            } => tok.starts_with(MCP_OAUTH_PKCE_TOKEN_PREFIX) || tok == "oauth_pkce",
            crate::mcp::McpTransportConfig::Http {
                auth_token: None, ..
            } => McpOAuthPresetSpec::by_id(&self.id).is_some(),
            crate::mcp::McpTransportConfig::Stdio { .. } => false,
        }
    }

    /// Returns the canonical authentication mechanism (`"oauth_pkce"`, `"bearer"`, or `"none"`).
    #[must_use]
    pub fn auth_type(&self) -> &'static str {
        if self.oauth_enabled() {
            "oauth_pkce"
        } else if matches!(
            &self.transport,
            crate::mcp::McpTransportConfig::Http { auth_token: Some(tok), .. } if !tok.trim().is_empty()
        ) {
            "bearer"
        } else {
            "none"
        }
    }

    /// Returns the configured OAuth 2.1 scopes for this server when OAuth PKCE is enabled.
    #[must_use]
    pub fn oauth_scopes(&self) -> Vec<String> {
        if let crate::mcp::McpTransportConfig::Http {
            auth_token: Some(tok),
            ..
        } = &self.transport
            && let Some(rest) = tok.strip_prefix(MCP_OAUTH_PKCE_TOKEN_PREFIX)
        {
            let scopes: Vec<String> = rest.split_whitespace().map(str::to_owned).collect();
            if !scopes.is_empty() {
                return scopes;
            }
        }
        McpOAuthPresetSpec::by_id(&self.id).map_or_else(Vec::new, |spec| spec.oauth_scopes)
    }
}

impl super::FlmConfig {
    /// Resolves the canonical conversation retention period in days (`[session].retention_days` primary `SSoT`,
    /// falling back to `[storage].retention_days` only when `[session].retention_days` is not explicitly configured).
    #[must_use]
    pub const fn effective_retention_days(&self) -> u32 {
        self.session
            .effective_retention_days(self.storage.retention_days)
    }

    /// Resolves the canonical conversation retention period in days using explicit layer provenance.
    #[must_use]
    pub fn effective_retention_days_with_provenance(
        &self,
        provenance: &crate::provenance::ProvenanceTracker,
    ) -> u32 {
        let session_explicit = provenance
            .get(crate::session::SESSION_RETENTION_DAYS_KEY)
            .is_some_and(|e| e.layer != crate::provenance::ConfigLayer::Default);
        self.session
            .resolve_retention_days(self.storage.retention_days, session_explicit)
    }

    /// Resolves the canonical conversation retention period in days from `ConfigOverviewSnapshot::provenance`.
    #[must_use]
    pub fn effective_retention_days_from_items(
        &self,
        provenance: &[crate::voice::ConfigProvenanceItem],
    ) -> u32 {
        let session_explicit = provenance.iter().any(|item| {
            item.key == crate::session::SESSION_RETENTION_DAYS_KEY
                && item.layer != crate::provenance::ConfigLayer::Default.display_name()
                && item.layer != crate::provenance::ConfigLayer::Default.as_str()
        });
        self.session
            .resolve_retention_days(self.storage.retention_days, session_explicit)
    }

    /// Deterministically reconciles `[policy.tool_overrides]` and `[permissions.<tool>]` under `Deny > AskUser > Approve` (`Decision::max`).
    pub fn reconcile_policy_and_permissions(&mut self) {
        for (tool_name, &override_dec) in &self.policy.tool_overrides {
            let canon = super::PermissionsMatrixConfig::canonical_tool_key(tool_name);
            for (perm_key, rule_set) in &mut self.permissions.tools {
                if super::PermissionsMatrixConfig::canonical_tool_key(perm_key) == canon {
                    for rule_dec in rule_set.rules.values_mut() {
                        let merged = rule_dec.to_decision().max(override_dec);
                        *rule_dec = match merged {
                            super::Decision::Approve => super::PermissionRuleDecision::Allow,
                            super::Decision::AskUser => super::PermissionRuleDecision::Ask,
                            super::Decision::Deny => super::PermissionRuleDecision::Deny,
                        };
                    }
                }
            }
        }
        for (perm_key, rule_set) in &self.permissions.tools {
            if let Some(&wildcard_rule) = rule_set.rules.get("*") {
                let wildcard_dec = wildcard_rule.to_decision();
                let canon_perm = super::PermissionsMatrixConfig::canonical_tool_key(perm_key);
                for (tool_name, override_dec) in &mut self.policy.tool_overrides {
                    if super::PermissionsMatrixConfig::canonical_tool_key(tool_name) == canon_perm {
                        *override_dec = (*override_dec).max(wildcard_dec);
                    }
                }
            }
        }
    }
}
