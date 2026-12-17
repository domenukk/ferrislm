#![forbid(unsafe_code)]
//! Per-layer merge of one parsed `agent.toml` document into the accumulated [`FlmConfig`] (`L84.A.1`).
//! Leaves copy only when present in the TOML section; arrays replace wholesale; maps and hooks merge per key/scope.
use crate::{
    error::ConfigError,
    execution::ExecutionConfig,
    hooks::HookConfig,
    mcp::{McpConfig, ToolsConfig},
    policy_config::PolicySettingsConfig,
    provenance::{ConfigLayer, ProvenanceTracker},
    schema::{
        BackendsConfig, FilesystemConfig, FlmConfig, LocalBackendConfig, NetworkConfig,
        RoutingConfig, SandboxConfig, SchedulingConfig, ServerConfig, ServerToolsConfig,
        ShellConfig, StorageConfig,
    },
    session::{AgentTunablesConfig, SessionConfig},
    voice::VoiceConfig,
};
/// Separator between the segments of a dotted provenance key.
pub(super) const KEY_SEPARATOR: char = '.';
/// Root-level key of the schema format version.
const KEY_SCHEMA_VERSION: &str = "schema_version";
/// Root-level key of the hook list.
const KEY_HOOKS: &str = "hooks";
const SECTION_EXECUTION: &str = "execution";
const SECTION_BACKENDS: &str = "backends";
const SECTION_BACKENDS_LOCAL: &str = "local";
const SECTION_ROUTING: &str = "routing";
const SECTION_SCHEDULING: &str = "scheduling";
const SECTION_FILESYSTEM: &str = "filesystem";
const SECTION_SHELL: &str = "shell";
const SECTION_NETWORK: &str = "network";
const SECTION_SANDBOX: &str = "sandbox";
const SECTION_STORAGE: &str = "storage";
const SECTION_SERVER: &str = "server";
const SECTION_VOICE: &str = "voice";
const SECTION_MCP: &str = "mcp";
const SECTION_MCP_SERVERS: &str = "servers";
const SECTION_TOOLS: &str = "tools";
const SECTION_TOOLS_ENABLED: &str = "enabled_tools";
const SECTION_POLICY: &str = "policy";
const SECTION_POLICY_TOOL_OVERRIDES: &str = "tool_overrides";
const SECTION_SESSION: &str = "session";
const SECTION_AGENT: &str = "agent";
const SECTION_SAMPLING: &str = "sampling";
const SECTION_MEMORY: &str = "memory";
const SECTION_HUB: &str = "hub";
const SECTION_KEYBINDINGS: &str = "keybindings";
const SECTION_NOTIFICATIONS: &str = "notifications";
const SECTION_CPU: &str = "cpu";
const SECTION_SPECULATIVE: &str = "speculative";
const SECTION_MODEL_TIERS: &str = "model_tiers";
/// `[server].tokens` may also be spelled `api_keys` (serde alias); both mark the leaf as set.
const SERVER_TOKENS_FIELD: &str = "tokens";
const SERVER_TOKENS_ALIAS: &str = "api_keys";
/// Provenance prefix of `[ext]` keys that are declared in the registry.
pub(super) const EXT_DECLARED_PREFIX: &str = "ext";
/// Provenance prefix of `[ext]` keys that are not declared in the registry.
pub(super) const EXT_UNDECLARED_PREFIX: &str = "ext:undeclared";
/// Parses `content` strictly, validates it and merges every section into `config`, recording
/// provenance for each applied leaf under `layer` / `source`.
///
/// # Errors
/// Returns [`ConfigError::TomlParse`] for malformed TOML or unknown keys, the section
/// validation errors of [`FlmConfig::validate`], and [`ConfigError`] from `[ext]` insertion.
pub(super) fn merge_layer(
    content: &str,
    source: &str,
    layer: ConfigLayer,
    config: &mut FlmConfig,
    provenance: &mut ProvenanceTracker,
) -> Result<(), ConfigError> {
    let root: toml::Table = toml::from_str(content).map_err(|err| ConfigError::TomlParse {
        file: Some(source.to_owned()),
        message: err.to_string(),
    })?;
    // Strict deserialization enforces deny_unknown_fields.
    let mut parsed: FlmConfig =
        root.clone()
            .try_into::<FlmConfig>()
            .map_err(|err| ConfigError::TomlParse {
                file: Some(source.to_owned()),
                message: err.to_string(),
            })?;
    parsed.validate()?;
    if !parsed.instructions.is_empty() {
        config
            .instructions
            .extend(std::mem::take(&mut parsed.instructions));
    }
    crate::loader::merge_l132_sections(
        crate::loader::L132LayerInput {
            root_table: &root,
            parsed_agents: &parsed.agents,
            parsed_permissions: std::mem::take(&mut parsed.permissions),
            parsed_lsp: std::mem::take(&mut parsed.lsp),
            parsed_formatters: std::mem::take(&mut parsed.formatters),
            layer,
            source,
        },
        config,
        provenance,
    );
    let mut cursor = LayerCursor {
        layer,
        source,
        provenance,
    };
    let root_section = Section::root(&root);
    cursor.model_tiers(
        &root_section.child(SECTION_MODEL_TIERS),
        std::mem::take(&mut parsed.model_tiers),
        &mut config.model_tiers,
    );
    cursor.merge_first_half(&root_section, &mut parsed, config);
    cursor.merge_second_half(&root, &root_section, parsed, config)
}
/// One table of the raw layer document together with its dotted provenance prefix.
pub(super) struct Section<'a> {
    /// Dotted prefix of every leaf in this table (empty for the document root).
    prefix: String,
    /// The raw table, or `None` when the layer does not declare it.
    pub(super) table: Option<&'a toml::Table>,
}
impl<'a> Section<'a> {
    /// The document root: leaves are recorded without a prefix.
    pub(super) const fn root(root: &'a toml::Table) -> Self {
        Self {
            prefix: String::new(),
            table: Some(root),
        }
    }
    /// The sub-table `name` of this section (absent when the layer does not declare it).
    pub(super) fn child(&self, name: &str) -> Self {
        Self {
            prefix: self.key(name),
            table: self
                .table
                .and_then(|table| table.get(name))
                .and_then(toml::Value::as_table),
        }
    }
    /// Whether the layer sets `field` in this table.
    pub(super) fn has(&self, field: &str) -> bool {
        self.table.is_some_and(|table| table.contains_key(field))
    }
    /// Dotted provenance key of `field` inside this table.
    pub(super) fn key(&self, field: &str) -> String {
        if self.prefix.is_empty() {
            field.to_owned()
        } else {
            format!("{}{KEY_SEPARATOR}{field}", self.prefix)
        }
    }
}
/// Layer identity threaded through every section merge.
pub(super) struct LayerCursor<'a> {
    pub(super) layer: ConfigLayer,
    pub(super) source: &'a str,
    pub(super) provenance: &'a mut ProvenanceTracker,
}
impl LayerCursor<'_> {
    fn merge_first_half(
        &mut self,
        root_section: &Section<'_>,
        parsed: &mut FlmConfig,
        config: &mut FlmConfig,
    ) {
        self.leaf(
            root_section,
            KEY_SCHEMA_VERSION,
            &mut config.schema_version,
            parsed.schema_version,
        );
        self.execution(
            &root_section.child(SECTION_EXECUTION),
            &parsed.execution,
            &mut config.execution,
        );
        self.backends(
            &root_section.child(SECTION_BACKENDS),
            std::mem::take(&mut parsed.backends),
            &mut config.backends,
        );
        self.routing(
            &root_section.child(SECTION_ROUTING),
            std::mem::take(&mut parsed.routing),
            &mut config.routing,
        );
        self.scheduling(
            &root_section.child(SECTION_SCHEDULING),
            &parsed.scheduling,
            &mut config.scheduling,
        );
        self.filesystem(
            &root_section.child(SECTION_FILESYSTEM),
            std::mem::take(&mut parsed.filesystem),
            &mut config.filesystem,
        );
        self.shell(
            &root_section.child(SECTION_SHELL),
            std::mem::take(&mut parsed.shell),
            &mut config.shell,
        );
        self.network(
            &root_section.child(SECTION_NETWORK),
            std::mem::take(&mut parsed.network),
            &mut config.network,
        );
        self.sandbox(
            &root_section.child(SECTION_SANDBOX),
            std::mem::take(&mut parsed.sandbox),
            &mut config.sandbox,
        );
        self.storage(
            &root_section.child(SECTION_STORAGE),
            std::mem::take(&mut parsed.storage),
            &mut config.storage,
        );
        self.server(
            &root_section.child(SECTION_SERVER),
            std::mem::take(&mut parsed.server),
            &mut config.server,
        );
        self.voice(
            &root_section.child(SECTION_VOICE),
            &parsed.voice,
            &mut config.voice,
        );
        self.mcp(
            &root_section.child(SECTION_MCP),
            std::mem::take(&mut parsed.mcp),
            &mut config.mcp,
        );
        self.tools(
            &root_section.child(SECTION_TOOLS),
            std::mem::take(&mut parsed.tools),
            &mut config.tools,
        );
        self.policy(
            &root_section.child(SECTION_POLICY),
            std::mem::take(&mut parsed.policy),
            &mut config.policy,
        );
    }

    fn merge_second_half(
        &mut self,
        root: &toml::Table,
        root_section: &Section<'_>,
        parsed: FlmConfig,
        config: &mut FlmConfig,
    ) -> Result<(), ConfigError> {
        self.hooks(root_section, &parsed.hooks, &mut config.hooks);
        self.session(
            &root_section.child(SECTION_SESSION),
            &parsed.session,
            &mut config.session,
        );
        self.agent(
            &root_section.child(SECTION_AGENT),
            &parsed.agent,
            &mut config.agent,
        );
        self.sampling(
            &root_section.child(SECTION_SAMPLING),
            parsed.sampling,
            &mut config.sampling,
        );
        self.memory(
            &root_section.child(SECTION_MEMORY),
            &parsed.memory,
            &mut config.memory,
        );
        self.hub(
            &root_section.child(SECTION_HUB),
            parsed.hub,
            &mut config.hub,
        );
        self.keybindings(
            &root_section.child(SECTION_KEYBINDINGS),
            parsed.keybindings,
            &mut config.keybindings,
        );
        self.notifications(
            &root_section.child(SECTION_NOTIFICATIONS),
            &parsed.notifications,
            &mut config.notifications,
        );
        if let Some(engine_tab) = root.get("engine").and_then(toml::Value::as_table) {
            if engine_tab.contains_key("wgpu_shader_bounds") {
                config.engine.wgpu_shader_bounds = parsed.engine.wgpu_shader_bounds;
                self.provenance.record(
                    crate::schema::ENGINE_WGPU_SHADER_BOUNDS_KEY,
                    self.layer,
                    Some(self.source),
                );
            }
            if engine_tab.contains_key("moe") {
                config.engine.moe = parsed.engine.moe;
            }
            if engine_tab.contains_key("placement") {
                config.engine.placement = parsed.engine.placement;
            }
        }
        if root.contains_key("heartbeat") {
            config.heartbeat = parsed.heartbeat;
        }
        if root.contains_key("webhooks") {
            config.webhooks = parsed.webhooks;
        }
        if root.contains_key("channels") {
            config.channels = parsed.channels;
        }
        if root.contains_key("web_sandbox") {
            config.web_sandbox = parsed.web_sandbox;
        }
        if root.contains_key("placement") {
            config.placement = parsed.placement;
        }
        if root.contains_key("adapters") {
            config.adapters = parsed.adapters;
        }
        self.speculative(
            &root_section.child(SECTION_SPECULATIVE),
            parsed.speculative,
            &mut config.speculative,
        );
        self.cpu(
            &root_section.child(SECTION_CPU),
            parsed.cpu,
            &mut config.cpu,
        )?;
        self.ext(&parsed.ext, &mut config.ext)?;
        Ok(())
    }

    /// Records that `key` is now provided by this layer.
    pub(super) fn record(&mut self, key: &str) {
        self.provenance.record(key, self.layer, Some(self.source));
    }
    /// Copies `value` into `slot` and records `section.field` when the layer sets `field`.
    pub(super) fn leaf<T>(&mut self, section: &Section<'_>, field: &str, slot: &mut T, value: T) {
        self.leaf_keyed(section, field, &section.key(field), slot, value);
    }
    /// Like [`Self::leaf`] but records provenance under an explicit `key` constant.
    pub(super) fn leaf_keyed<T>(
        &mut self,
        section: &Section<'_>,
        field: &str,
        key: &str,
        slot: &mut T,
        value: T,
    ) {
        if section.has(field) {
            *slot = value;
            self.record(key);
        }
    }
    /// Merges a `BTreeMap<String, V>` per entry, recording provenance for each entry key.
    pub(super) fn merge_map<V>(
        &mut self,
        section: &Section<'_>,
        value: std::collections::BTreeMap<String, V>,
        target: &mut std::collections::BTreeMap<String, V>,
    ) {
        for (entry_key, entry_val) in value {
            let key = section.key(&entry_key);
            target.insert(entry_key, entry_val);
            self.record(&key);
        }
    }
    /// Every `[execution]` field is `Copy`, hence the by-reference destructuring.
    fn execution(
        &mut self,
        section: &Section<'_>,
        value: &ExecutionConfig,
        target: &mut ExecutionConfig,
    ) {
        let ExecutionConfig {
            default_mode,
            confirm_yolo_activation,
            background_service_ram_limit_mb,
            background_python_heap_limit_mb,
        } = *value;
        self.leaf(
            section,
            "default_mode",
            &mut target.default_mode,
            default_mode,
        );
        self.leaf(
            section,
            "confirm_yolo_activation",
            &mut target.confirm_yolo_activation,
            confirm_yolo_activation,
        );
        self.leaf(
            section,
            "background_service_ram_limit_mb",
            &mut target.background_service_ram_limit_mb,
            background_service_ram_limit_mb,
        );
        self.leaf(
            section,
            "background_python_heap_limit_mb",
            &mut target.background_python_heap_limit_mb,
            background_python_heap_limit_mb,
        );
    }
    fn backends(
        &mut self,
        section: &Section<'_>,
        value: BackendsConfig,
        target: &mut BackendsConfig,
    ) {
        let BackendsConfig { local, remote } = value;
        let LocalBackendConfig {
            enabled,
            default_model,
            model_path,
            models_dir,
            max_context,
        } = local;
        let local_section = section.child(SECTION_BACKENDS_LOCAL);
        self.leaf(
            &local_section,
            "enabled",
            &mut target.local.enabled,
            enabled,
        );
        self.leaf(
            &local_section,
            "default_model",
            &mut target.local.default_model,
            default_model,
        );
        self.leaf(
            &local_section,
            "model_path",
            &mut target.local.model_path,
            model_path,
        );
        self.leaf(
            &local_section,
            "models_dir",
            &mut target.local.models_dir,
            models_dir,
        );
        self.leaf(
            &local_section,
            "max_context",
            &mut target.local.max_context,
            max_context,
        );
        self.leaf(section, "remote", &mut target.remote, remote);
    }
    fn routing(&mut self, section: &Section<'_>, value: RoutingConfig, target: &mut RoutingConfig) {
        let RoutingConfig {
            default,
            title_generation,
            long_context_threshold_tokens,
            on_local_unavailable,
            allowed_models,
        } = value;
        self.leaf(section, "default", &mut target.default, default);
        self.leaf(
            section,
            "title_generation",
            &mut target.title_generation,
            title_generation,
        );
        self.leaf(
            section,
            "long_context_threshold_tokens",
            &mut target.long_context_threshold_tokens,
            long_context_threshold_tokens,
        );
        self.leaf(
            section,
            "on_local_unavailable",
            &mut target.on_local_unavailable,
            on_local_unavailable,
        );
        self.leaf(
            section,
            "allowed_models",
            &mut target.allowed_models,
            allowed_models,
        );
    }
    /// Every `[scheduling]` field is `Copy`, hence the by-reference destructuring.
    fn scheduling(
        &mut self,
        section: &Section<'_>,
        value: &SchedulingConfig,
        target: &mut SchedulingConfig,
    ) {
        let SchedulingConfig {
            quantum_tokens,
            interactive_weight,
            background_weight,
            bulk_weight,
            max_concurrent_runs,
        } = *value;
        self.leaf(
            section,
            "quantum_tokens",
            &mut target.quantum_tokens,
            quantum_tokens,
        );
        self.leaf(
            section,
            "interactive_weight",
            &mut target.interactive_weight,
            interactive_weight,
        );
        self.leaf(
            section,
            "background_weight",
            &mut target.background_weight,
            background_weight,
        );
        self.leaf(section, "bulk_weight", &mut target.bulk_weight, bulk_weight);
        self.leaf(
            section,
            "max_concurrent_runs",
            &mut target.max_concurrent_runs,
            max_concurrent_runs,
        );
    }

    /// `allowlist` and `denylist` are replaced as whole tables (their inner lists are the
    /// unit the security engine reasons about).
    fn filesystem(
        &mut self,
        section: &Section<'_>,
        value: FilesystemConfig,
        target: &mut FilesystemConfig,
    ) {
        let FilesystemConfig {
            allowlist,
            denylist,
        } = value;
        self.leaf(section, "allowlist", &mut target.allowlist, allowlist);
        self.leaf(section, "denylist", &mut target.denylist, denylist);
    }

    fn shell(&mut self, s: &Section<'_>, value: ShellConfig, t: &mut ShellConfig) {
        let ShellConfig {
            enabled_on_desktop,
            full_shell,
            use_internal_shell,
            shell_program,
            default_engine,
            enabled_on_mobile,
            termux_bridge_enabled,
            command_patterns,
            deny_patterns,
            env_passthrough,
        } = value;
        self.leaf(
            s,
            "enabled_on_desktop",
            &mut t.enabled_on_desktop,
            enabled_on_desktop,
        );
        self.leaf(s, "full_shell", &mut t.full_shell, full_shell);
        self.leaf(
            s,
            "use_internal_shell",
            &mut t.use_internal_shell,
            use_internal_shell,
        );
        self.leaf(s, "shell_program", &mut t.shell_program, shell_program);
        self.leaf(s, "default_engine", &mut t.default_engine, default_engine);
        self.leaf(
            s,
            "enabled_on_mobile",
            &mut t.enabled_on_mobile,
            enabled_on_mobile,
        );
        self.leaf(
            s,
            "termux_bridge_enabled",
            &mut t.termux_bridge_enabled,
            termux_bridge_enabled,
        );
        self.leaf(
            s,
            "command_patterns",
            &mut t.command_patterns,
            command_patterns,
        );
        self.leaf(s, "deny_patterns", &mut t.deny_patterns, deny_patterns);
        self.leaf(
            s,
            "env_passthrough",
            &mut t.env_passthrough,
            env_passthrough,
        );
    }

    fn network(&mut self, section: &Section<'_>, value: NetworkConfig, target: &mut NetworkConfig) {
        let NetworkConfig {
            allow_lan_access,
            allowed_domains,
            blocked_domains,
        } = value;
        self.leaf(
            section,
            "allow_lan_access",
            &mut target.allow_lan_access,
            allow_lan_access,
        );
        self.leaf(
            section,
            "allowed_domains",
            &mut target.allowed_domains,
            allowed_domains,
        );
        self.leaf(
            section,
            "blocked_domains",
            &mut target.blocked_domains,
            blocked_domains,
        );
    }

    fn sandbox(&mut self, section: &Section<'_>, value: SandboxConfig, target: &mut SandboxConfig) {
        let SandboxConfig {
            app_local_root,
            allow_app_local_writes_in_standard,
            strict_ram_only_in_anonymous,
            allowed_origins,
        } = value;
        self.leaf(
            section,
            "app_local_root",
            &mut target.app_local_root,
            app_local_root,
        );
        self.leaf(
            section,
            "allow_app_local_writes_in_standard",
            &mut target.allow_app_local_writes_in_standard,
            allow_app_local_writes_in_standard,
        );
        self.leaf(
            section,
            "strict_ram_only_in_anonymous",
            &mut target.strict_ram_only_in_anonymous,
            strict_ram_only_in_anonymous,
        );
        self.leaf(
            section,
            "allowed_origins",
            &mut target.allowed_origins,
            allowed_origins,
        );
    }

    fn storage(&mut self, section: &Section<'_>, value: StorageConfig, target: &mut StorageConfig) {
        let StorageConfig {
            store_dir,
            encrypted,
            retention_days,
            snapshot_interval_turns,
        } = value;
        self.leaf(section, "store_dir", &mut target.store_dir, store_dir);
        self.leaf(section, "encrypted", &mut target.encrypted, encrypted);
        self.leaf(
            section,
            "retention_days",
            &mut target.retention_days,
            retention_days,
        );
        self.leaf(
            section,
            "snapshot_interval_turns",
            &mut target.snapshot_interval_turns,
            snapshot_interval_turns,
        );
    }

    fn server(&mut self, section: &Section<'_>, value: ServerConfig, target: &mut ServerConfig) {
        let ServerConfig {
            host,
            port,
            api_key,
            api_key_ref,
            require_auth,
            rate_limit_rpm,
            rate_limit_burst,
            default_max_tokens,
            max_tokens_cap,
            cors_origins,
            enable_unix_socket,
            unix_socket_path,
            tokens,
            cache_reuse_min_tokens,
            ctx_checkpoints,
            tools,
        } = value;
        self.leaf(section, "host", &mut target.host, host);
        self.leaf(section, "port", &mut target.port, port);
        self.leaf(section, "api_key", &mut target.api_key, api_key);
        self.leaf(section, "api_key_ref", &mut target.api_key_ref, api_key_ref);
        self.leaf(
            section,
            "require_auth",
            &mut target.require_auth,
            require_auth,
        );
        self.leaf(
            section,
            "rate_limit_rpm",
            &mut target.rate_limit_rpm,
            rate_limit_rpm,
        );
        self.leaf(
            section,
            "rate_limit_burst",
            &mut target.rate_limit_burst,
            rate_limit_burst,
        );
        self.leaf(
            section,
            "default_max_tokens",
            &mut target.default_max_tokens,
            default_max_tokens,
        );
        self.leaf(
            section,
            "max_tokens_cap",
            &mut target.max_tokens_cap,
            max_tokens_cap,
        );
        self.leaf(
            section,
            "cors_origins",
            &mut target.cors_origins,
            cors_origins,
        );
        self.leaf(
            section,
            "enable_unix_socket",
            &mut target.enable_unix_socket,
            enable_unix_socket,
        );
        self.leaf(
            section,
            "unix_socket_path",
            &mut target.unix_socket_path,
            unix_socket_path,
        );
        self.leaf(
            section,
            "cache_reuse_min_tokens",
            &mut target.cache_reuse_min_tokens,
            cache_reuse_min_tokens,
        );
        self.leaf(
            section,
            "ctx_checkpoints",
            &mut target.ctx_checkpoints,
            ctx_checkpoints,
        );
        if section.has(SERVER_TOKENS_FIELD) || section.has(SERVER_TOKENS_ALIAS) {
            target.tokens = tokens;
            self.record(&section.key(SERVER_TOKENS_FIELD));
        }
        self.server_tools(&section.child(SECTION_TOOLS), tools, &mut target.tools);
    }

    fn server_tools(
        &mut self,
        section: &Section<'_>,
        value: ServerToolsConfig,
        target: &mut ServerToolsConfig,
    ) {
        let ServerToolsConfig {
            expose_web,
            search_endpoint,
        } = value;
        self.leaf(section, "expose_web", &mut target.expose_web, expose_web);
        self.leaf(
            section,
            "search_endpoint",
            &mut target.search_endpoint,
            search_endpoint,
        );
    }

    fn voice(&mut self, section: &Section<'_>, value: &VoiceConfig, target: &mut VoiceConfig) {
        let VoiceConfig {
            tts_response_mode,
            stt_inject_system_phonetic_tag,
            barge_in_interrupt_tts,
        } = *value;
        self.leaf(
            section,
            "tts_response_mode",
            &mut target.tts_response_mode,
            tts_response_mode,
        );
        self.leaf(
            section,
            "stt_inject_system_phonetic_tag",
            &mut target.stt_inject_system_phonetic_tag,
            stt_inject_system_phonetic_tag,
        );
        self.leaf(
            section,
            "barge_in_interrupt_tts",
            &mut target.barge_in_interrupt_tts,
            barge_in_interrupt_tts,
        );
    }

    fn mcp(&mut self, section: &Section<'_>, value: McpConfig, target: &mut McpConfig) {
        let McpConfig {
            enabled,
            expose_builtin_tools_as_server,
            server_exposure_scope,
            server_auth_token,
            servers,
        } = value;
        self.leaf(section, "enabled", &mut target.enabled, enabled);
        self.leaf(
            section,
            "expose_builtin_tools_as_server",
            &mut target.expose_builtin_tools_as_server,
            expose_builtin_tools_as_server,
        );
        self.leaf(
            section,
            "server_exposure_scope",
            &mut target.server_exposure_scope,
            server_exposure_scope,
        );
        self.leaf(
            section,
            "server_auth_token",
            &mut target.server_auth_token,
            server_auth_token,
        );
        let servers_section = section.child(SECTION_MCP_SERVERS);
        for (server_id, server) in servers {
            let key = servers_section.key(&server_id);
            target.servers.insert(server_id, server);
            self.record(&key);
        }
    }

    /// `enabled_tools` and scoped allow/denylists are merged per tool name.
    fn tools(&mut self, s: &Section<'_>, v: ToolsConfig, t: &mut ToolsConfig) {
        let ToolsConfig {
            allow_agent_config_edit: edit,
            enabled_tools,
            allowed_tools: allow,
            denied_tools: deny,
            subagent_allowed_tools: sub_allow,
            subagent_denied_tools: sub_deny,
            python_allowed_tools: py_allow,
            python_denied_tools: py_deny,
            python_enabled_tools,
            python_enable_requests: py_req,
            python_enable_vfs: py_vfs,
        } = v;
        self.leaf(
            s,
            "allow_agent_config_edit",
            &mut t.allow_agent_config_edit,
            edit,
        );
        self.leaf(
            s,
            "python_enable_requests",
            &mut t.python_enable_requests,
            py_req,
        );
        self.leaf(s, "python_enable_vfs", &mut t.python_enable_vfs, py_vfs);
        self.leaf(s, "allowed_tools", &mut t.allowed_tools, allow);
        self.leaf(s, "denied_tools", &mut t.denied_tools, deny);
        self.leaf(
            s,
            "subagent_allowed_tools",
            &mut t.subagent_allowed_tools,
            sub_allow,
        );
        self.leaf(
            s,
            "subagent_denied_tools",
            &mut t.subagent_denied_tools,
            sub_deny,
        );
        self.leaf(
            s,
            "python_allowed_tools",
            &mut t.python_allowed_tools,
            py_allow,
        );
        self.leaf(
            s,
            "python_denied_tools",
            &mut t.python_denied_tools,
            py_deny,
        );
        let enabled_section = s.child(SECTION_TOOLS_ENABLED);
        for (tool_name, enabled) in enabled_tools {
            let key = enabled_section.key(&tool_name);
            t.enabled_tools.insert(tool_name, enabled);
            self.record(&key);
        }
        let py_enabled_section = s.child("python_enabled_tools");
        for (tool_name, enabled) in python_enabled_tools {
            let key = py_enabled_section.key(&tool_name);
            t.python_enabled_tools.insert(tool_name, enabled);
            self.record(&key);
        }
    }

    /// `tool_overrides` are merged per tool name.
    fn policy(&mut self, s: &Section<'_>, v: PolicySettingsConfig, t: &mut PolicySettingsConfig) {
        let PolicySettingsConfig {
            pure,
            read_local,
            write_local,
            network,
            dangerous,
            tool_overrides,
            max_tool_memory_mb: mem_mb,
            max_python_suspensions: py_susp,
            max_python_duration_secs: py_dur,
            max_python_recursion_depth: py_rec,
            max_traversal_entries: trav,
        } = v;
        self.leaf(s, "pure", &mut t.pure, pure);
        self.leaf(s, "read_local", &mut t.read_local, read_local);
        self.leaf(s, "write_local", &mut t.write_local, write_local);
        self.leaf(s, "network", &mut t.network, network);
        self.leaf(s, "dangerous", &mut t.dangerous, dangerous);
        self.leaf(s, "max_tool_memory_mb", &mut t.max_tool_memory_mb, mem_mb);
        self.leaf(
            s,
            "max_python_suspensions",
            &mut t.max_python_suspensions,
            py_susp,
        );
        self.leaf(
            s,
            "max_python_duration_secs",
            &mut t.max_python_duration_secs,
            py_dur,
        );
        self.leaf(
            s,
            "max_python_recursion_depth",
            &mut t.max_python_recursion_depth,
            py_rec,
        );
        self.leaf(
            s,
            "max_traversal_entries",
            &mut t.max_traversal_entries,
            trav,
        );
        let overrides_section = s.child(SECTION_POLICY_TOOL_OVERRIDES);
        for (tool_name, decision) in tool_overrides {
            let key = overrides_section.key(&tool_name);
            t.tool_overrides.insert(tool_name, decision);
            self.record(&key);
        }
    }

    /// Hooks of this layer are resolved on top of the accumulated ones
    /// ([`HookConfig::resolve_scopes`], lowest precedence first).
    fn hooks(&mut self, root: &Section<'_>, value: &[HookConfig], target: &mut Vec<HookConfig>) {
        if root.has(KEY_HOOKS) {
            *target = HookConfig::resolve_scopes(&[target.as_slice(), value]);
            self.record(&root.key(KEY_HOOKS));
        }
    }

    fn session(&mut self, s: &Section<'_>, v: &SessionConfig, t: &mut SessionConfig) {
        if let Some(table) = s.table {
            t.merge_from_toml_table(table, v, self.provenance, self.layer, self.source);
        }
    }

    fn agent(&mut self, s: &Section<'_>, v: &AgentTunablesConfig, t: &mut AgentTunablesConfig) {
        if let Some(table) = s.table {
            t.merge_from_toml_table(table, v, self.provenance, self.layer, self.source);
        }
    }
}
