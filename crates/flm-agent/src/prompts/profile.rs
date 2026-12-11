#![forbid(unsafe_code)]
//! Unified agent assembly, capability intersection, and host capability profiles.
//!
//! Provides [`AgentProfile::assemble`](crate::prompts::profile::AgentProfile::assemble) which enforces that effective agent capabilities
//! are strictly the mathematical intersection of compiled features, host platform permissions,
//! user configuration, and model capabilities.

use std::{path::PathBuf, sync::Arc};

use flm_config::{FlmConfig, SessionExecutionMode, expand_tilde};
use serde::{Deserialize, Serialize};

use crate::{
    agent_loop::{
        AgentBudgets, DEFAULT_MAX_STEPS, DEFAULT_MAX_TOOL_CALLS, DEFAULT_WALL_CLOCK_TIMEOUT,
    },
    capabilities::ModelCapabilities,
    policy::{Policy, PolicyError},
    prompt::{SystemPrompt, render_agent_prompt},
    registry::{RegistryError, ToolRegistry},
    tool::ToolError,
};

#[cfg(not(all(feature = "tool-shell", not(target_arch = "wasm32"))))]
const EMPTY_SHELL_PROGRAM: &str = "";
#[cfg(not(all(feature = "tool-shell", not(target_arch = "wasm32"))))]
const ERR_EMPTY_SHELL_PROGRAM: &str = "shell.shell_program must not be empty when specified";
const MOBILE_AUDIT_DEFAULT_CONTEXT_TOKENS: u32 = 8192;
const FORBIDDEN_MOBILE_SHELL_TOOLS: [&str; 5] =
    [crate::names::TOOL_NAME_SHELL, "bash", "exec", "sh", "cmd"];

struct RegistryAssemblyContext<'a> {
    cfg: &'a FlmConfig,
    policy: &'a Policy,
    host: HostCapabilities,
    workspace_root: &'a std::path::Path,
    shared_skill_loader: &'a Arc<std::sync::RwLock<crate::skills::SkillLoader>>,
    mcp_manager: &'a crate::mcp::McpClientManager,
}

/// Physical availability of interactive shell execution on the host platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ShellAvailability {
    /// Host OS supports interactive process spawning and shell execution (desktop Linux/macOS/Windows).
    #[default]
    Available,
    /// Host OS runs under mobile or strict container sandbox with process spawning denied.
    UnavailableSandboxedOs,
}

/// Physical filesystem access level permitted by the host platform sandbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FsAvailability {
    /// Host permits arbitrary filesystem paths subject to user permissions.
    #[default]
    FullPaths,
    /// Host strictly confines file operations to app-scoped sandbox directory.
    AppScopedOnly,
}

/// Physical network connectivity available on the host platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum NetworkAvailability {
    /// Host has outbound network access.
    #[default]
    Available,
    /// Host is offline or network sockets are disabled by sandbox.
    OfflineOnly,
}

/// Physical availability of webview inspection capabilities on the host platform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum WebViewAvailability {
    /// Host platform provides an active webview surface.
    #[default]
    Available,
    /// Host platform is headless or lacks webview integration.
    HeadlessOrUnavailable,
}

pub use crate::host_capabilities::{CapabilitySet, HostCapabilities, TargetFamily};

/// Recorded effective capabilities resulting from three-way intersection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectiveCapabilities {
    /// Whether shell command execution is active.
    pub shell_enabled: bool,
    /// Whether host filesystem operations have unconfined access.
    pub host_fs_full_access: bool,
    /// Whether outbound network fetch tools are active.
    pub network_enabled: bool,
    /// Whether webview inspection tools are active.
    pub webview_enabled: bool,
    /// Whether tool calling is supported and enabled.
    pub tool_calling_active: bool,
}

/// Errors occurring during agent profile assembly.
#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    /// Capability negotiation or invariant failure.
    #[error("Capability error: {0}")]
    Capability(#[from] crate::capabilities::CapabilityError),
    /// Required capability is missing.
    #[error("Capability gap: {reason}")]
    CapabilityGap {
        /// Reason describing the capability shortfall.
        reason: String,
    },
    /// Configuration validation failure.
    #[error("Configuration error: {0}")]
    Config(#[from] flm_config::ConfigError),
    /// Tool registry registration failure.
    #[error("Registry error: {0}")]
    Registry(#[from] RegistryError),
    /// Tool initialization error.
    #[error("Tool error: {0}")]
    Tool(#[from] ToolError),
    /// Policy construction error.
    #[error("Policy error: {0}")]
    Policy(#[from] PolicyError),
}

/// Resulting fully assembled agent bundle ready for execution.
#[derive(Debug)]
pub struct AssembledAgent {
    /// Configured tool registry containing all authorized tools.
    pub registry: ToolRegistry,
    /// Evaluated security policy.
    pub policy: Policy,
    /// Rendered typed system prompt.
    pub system_prompt: SystemPrompt,
    /// Execution token and step budgets.
    pub budgets: AgentBudgets,
    /// Intersection summary of effective capabilities.
    pub effective_capabilities: EffectiveCapabilities,
    /// Active capability badges negotiated for this profile.
    pub badges: Vec<crate::capabilities::CapabilityBadge>,
    /// Shared subagent supervisor wired into `registry` and `spawn_subagent` (`L75.D.2`).
    pub subagent_supervisor: crate::subagent::SubagentSupervisor,
    /// Connected MCP client manager wired into `registry` (`L79.A.1`).
    pub mcp_manager: Arc<std::sync::RwLock<crate::mcp::McpClientManager>>,
    /// Progressive skill loader scanning `.agents/skills/`, `.claude/skills/`, and `.ferrislm/skills/` (`L79.A.2`).
    pub skill_loader: Arc<std::sync::RwLock<crate::skills::SkillLoader>>,
    /// Planned Zone 0c skill catalog metadata at `t = 0` (`L79.A.2`).
    pub zone_0c_skills: crate::skills::SkillCatalogInjectionResult,
    /// Discovered Markdown persona (`SOUL.md`, `USER.md`), pinned memory (`MEMORY.md`), and topic vault metadata (`L138.A.1`).
    pub ecosystem_assets: flm_config::DiscoveredEcosystemAssets,
    /// Pre-tokenized 16-token aligned `Zone0StaticPrefix` including sanitized persona and memory context (`L138.A.1`).
    pub zone0_prefix: crate::prompt_zones::Zone0StaticPrefix,
    /// Lifecycle hook registry (`L79.B.1`).
    pub hook_registry: Arc<std::sync::RwLock<crate::hooks::HookRegistry>>,
}

/// Profile assembler implementing one-agent-assembly across frontends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct AgentProfile;

impl AgentProfile {
    /// Assembles an agent runtime environment, enforcing the strict intersection
    /// of compile-time features, host platform permissions, user configuration,
    /// and model capabilities.
    ///
    /// # Errors
    /// Returns [`ProfileError`] if tool registration, policy resolution, or budget calculation fails.
    pub fn assemble(
        cfg: &FlmConfig,
        host: HostCapabilities,
        caps: &ModelCapabilities,
    ) -> Result<AssembledAgent, ProfileError> {
        let mut host = host;
        if host.shell == ShellAvailability::Available {
            host.has_native_subprocess = true;
        }
        let is_anonymous = cfg.execution.default_mode == SessionExecutionMode::Anonymous;
        let is_yolo = cfg.execution.default_mode == SessionExecutionMode::Yolo;

        let policy = if is_yolo {
            Policy::yolo()
        } else if is_anonymous || host.shell == ShellAvailability::UnavailableSandboxedOs {
            Policy::default_mobile()
        } else {
            Policy::default_desktop()
        };

        let mut registry = ToolRegistry::new(policy.clone());
        registry.set_host_capabilities(host);
        let tools_allowed = caps.tool_calling.is_supported();

        let workspace_root = Self::resolve_workspace_root(cfg);
        let mut skill_loader =
            crate::skills::SkillLoader::new(workspace_root.to_string_lossy().into_owned());
        let discovered_skills = skill_loader.discover_workspace_skills(&workspace_root);
        let zone_0c_skills =
            skill_loader.plan_zone_0c_skill_catalog(&discovered_skills, caps.max_context.get());
        let zone_0c_banner = if zone_0c_skills.injected_skills.is_empty() {
            None
        } else {
            Some(skill_loader.render_zone_0c_catalog(&zone_0c_skills.injected_skills))
        };
        let shared_skill_loader = Arc::new(std::sync::RwLock::new(skill_loader));

        let mcp_manager = crate::mcp::McpClientManager::from_mcp_config(&cfg.mcp)
            .with_consent_file(workspace_root.join(crate::mcp::MCP_CONSENT_FILENAME));
        let effective_capabilities = if tools_allowed {
            let assembly_ctx = RegistryAssemblyContext {
                cfg,
                policy: &policy,
                host,
                workspace_root: &workspace_root,
                shared_skill_loader: &shared_skill_loader,
                mcp_manager: &mcp_manager,
            };
            Self::populate_assembled_registry(&mut registry, &assembly_ctx)?
        } else {
            EffectiveCapabilities {
                shell_enabled: false,
                host_fs_full_access: false,
                network_enabled: false,
                webview_enabled: false,
                tool_calling_active: false,
            }
        };

        let system_prompt =
            render_agent_prompt(&registry, zone_0c_banner.as_deref(), caps.tool_calling);
        let ecosystem_assets = flm_config::discover_ecosystem_compat(&workspace_root);
        let sorted_tools: std::collections::BTreeMap<
            crate::types::ToolName,
            crate::tool::ToolSpec,
        > = registry
            .specs()
            .into_iter()
            .map(|spec| (spec.name.clone(), spec.clone()))
            .collect();
        let zone0_prefix = crate::prompt_zones::Zone0StaticPrefix::with_ecosystem_assets(
            system_prompt.as_str(),
            &sorted_tools,
            &ecosystem_assets,
        )
        .unwrap_or_else(|err| {
            tracing::warn!(error = %err, "failed building Zone0StaticPrefix; falling back to default_mock");
            crate::prompt_zones::Zone0StaticPrefix::default_mock()
        });
        let badges = match crate::capabilities::negotiate_capabilities(
            tools_allowed && !registry.is_empty(),
            caps.modalities,
            0,
            caps,
        ) {
            Ok(b) => b,
            Err(err) => {
                tracing::warn!("failed to negotiate capabilities: {err}");
                Vec::new()
            }
        };

        let budgets = AgentBudgets {
            max_steps: DEFAULT_MAX_STEPS,
            max_tool_calls: DEFAULT_MAX_TOOL_CALLS,
            token_budget: caps.max_output.get() as usize,
            wall_clock_timeout: DEFAULT_WALL_CLOCK_TIMEOUT,
            max_parallel_tool_calls: crate::tool::MAX_PARALLEL_TOOL_CALLS,
            max_post_cancel_steps: flm_config::AgentTunablesConfig::default().max_post_cancel_steps,
        };

        let subagent_supervisor = registry.execution_context().subagent_supervisor.clone();

        Ok(AssembledAgent {
            registry,
            policy,
            system_prompt,
            budgets,
            effective_capabilities,
            badges,
            subagent_supervisor,
            mcp_manager: Arc::new(std::sync::RwLock::new(mcp_manager)),
            skill_loader: shared_skill_loader,
            zone_0c_skills,
            ecosystem_assets,
            zone0_prefix,
            hook_registry: Arc::new(std::sync::RwLock::new(crate::hooks::HookRegistry::empty())),
        })
    }

    fn populate_assembled_registry(
        registry: &mut ToolRegistry,
        ctx: &RegistryAssemblyContext<'_>,
    ) -> Result<EffectiveCapabilities, ProfileError> {
        let is_anonymous = ctx.cfg.execution.default_mode == SessionExecutionMode::Anonymous;
        Self::register_pure_tools(registry, ctx.workspace_root)?;
        registry.register_or_replace(Arc::new(
            crate::skills::ReadSkillTool::from_shared_loader(
                Arc::clone(ctx.shared_skill_loader),
                ctx.workspace_root.to_path_buf(),
            ),
        ))?;
        Self::register_config_tools(registry, ctx.cfg)?;
        let shell = Self::try_register_shell(registry, ctx.cfg, ctx.host, is_anonymous)?;
        let fs = Self::try_register_fs(registry, ctx.cfg, ctx.host, is_anonymous)?;
        let net = Self::try_register_network(registry, ctx.cfg, ctx.host, ctx.workspace_root)?;
        #[cfg(feature = "tool-webview")]
        let webview = Self::try_register_webview(registry, ctx.cfg, ctx.host)?;
        #[cfg(not(feature = "tool-webview"))]
        let webview = false;
        Self::try_register_device(registry, ctx.host)?;
        let effective_caps = EffectiveCapabilities {
            shell_enabled: shell,
            host_fs_full_access: fs,
            network_enabled: net,
            webview_enabled: webview,
            tool_calling_active: true,
        };
        Self::try_register_spawn_subagent(registry, ctx.policy, &effective_caps, is_anonymous)?;
        let registered_mcp = ctx.mcp_manager.register_into_tool_registry(registry)?;
        tracing::trace!(
            count = registered_mcp.len(),
            "Registered MCP tools into ToolRegistry"
        );
        let populated_batch = Arc::new(crate::tools::BatchTool::new(Arc::new(registry.clone())));
        registry.register_or_replace(populated_batch)?;
        registry.apply_flm_config(ctx.cfg);
        registry.sync_python_tool();
        registry
            .execution_context()
            .subagent_supervisor
            .set_parent_registry(registry.clone());
        Ok(effective_caps)
    }

    fn register_pure_tools(
        registry: &mut ToolRegistry,
        workspace_root: &std::path::Path,
    ) -> Result<(), ProfileError> {
        let ctx = registry.execution_context().clone();

        let clock = Arc::new(crate::tools::ClockTool::new());
        let calc = Arc::new(crate::tools::CalculatorTool::new());
        let rand = Arc::new(crate::tools::RandomTool::new());
        let dev = Arc::new(crate::tools::DeviceInfoTool::new());
        let bat = Arc::new(crate::tools::BatteryTool::new());
        let ask_q = Arc::new(crate::tools::AskQuestionTool::new(
            ctx.question_broker.clone(),
        ));
        let notify_u = Arc::new(crate::tools::NotifyUserTool::new(ctx.notice_broker.clone()));
        let schedule = Arc::new(
            crate::tools::ScheduleTool::new(ctx.run_id.clone(), ctx.timer_wheel.clone())
                .with_clock(Arc::clone(&ctx.clock)),
        );
        let manage_tasks = Arc::new(
            crate::tools::ManageTasksTool::new(ctx.runtime.clone(), ctx.timer_wheel.clone())
                .with_subagent_supervisor(ctx.subagent_supervisor.clone())
                .with_owner_run_id(ctx.run_id.clone())
                .with_clock(Arc::clone(&ctx.clock)),
        );
        let report_to_parent = Arc::new(crate::subagent::ReportToParentTool::new(
            ctx.run_id.clone(),
            ctx.subagent_supervisor.clone(),
        ));

        let mem_store = crate::tools::MemoryStore::with_workspace_root(workspace_root);
        let mem_get = Arc::new(crate::tools::MemoryGetTool::new(mem_store.clone()));
        let mem_put = Arc::new(crate::tools::MemoryPutTool::new(mem_store.clone()));
        let mem_search = Arc::new(crate::tools::MemorySearchTool::new(mem_store));

        let conv_index = crate::tools::ConversationHistoryIndex::new();
        let conv_search = Arc::new(crate::tools::ConversationSearchTool::new(conv_index));

        let batch = Arc::new(crate::tools::BatchTool::new(Arc::new(registry.clone())));
        if let Some(backend) = ctx.subagent_supervisor.backend() {
            ctx.advisor_tracker.set_backend(backend);
        }
        let advisor = Arc::new(crate::tools::ConsultAdvisorTool::new(Arc::clone(
            &ctx.advisor_tracker,
        )));

        registry.register_or_replace(clock)?;
        registry.register_or_replace(calc)?;
        registry.register_or_replace(rand)?;
        registry.register_or_replace(dev)?;
        registry.register_or_replace(bat)?;
        registry.register_or_replace(ask_q)?;
        registry.register_or_replace(notify_u)?;
        registry.register_or_replace(schedule)?;
        registry.register_or_replace(manage_tasks)?;
        registry.register_or_replace(report_to_parent)?;
        registry.register_or_replace(mem_get)?;
        registry.register_or_replace(mem_put)?;
        registry.register_or_replace(mem_search)?;
        registry.register_or_replace(conv_search)?;
        registry.register_or_replace(batch)?;
        registry.register_or_replace(advisor)?;
        registry.register_bookmark_tools(crate::bookmarks::BookmarkStore::new());
        registry.register_observation_tool(registry.observation_store().clone());
        registry.register_or_replace(Arc::new(crate::tools::DiscoverToolsTool::default()))?;

        let py = Arc::new(crate::tools::PythonTool::new());
        registry.register_or_replace(py)?;

        ctx.subagent_supervisor
            .set_parent_registry(registry.clone());

        Ok(())
    }

    fn register_config_tools(
        registry: &mut ToolRegistry,
        cfg: &FlmConfig,
    ) -> Result<(), ProfileError> {
        let handle = crate::tools::ConfigHandle::new(cfg.clone());
        let config_get = Arc::new(crate::tools::ConfigGetTool::new(handle.clone()));
        let config_set = Arc::new(crate::tools::ConfigSetTool::new(handle));
        registry.register_or_replace(config_get)?;
        registry.register_or_replace(config_set)?;
        Ok(())
    }

    fn resolve_workspace_root(cfg: &FlmConfig) -> PathBuf {
        let mut root = expand_tilde(&PathBuf::from(&cfg.sandbox.app_local_root));
        if let Err(err) = std::fs::create_dir_all(&root) {
            tracing::warn!(
                error = %err,
                path = %root.display(),
                "failed creating workspace root; falling back to temp workspace"
            );
            let fallback = flm_config::security::resolve_writable_temp_dir()
                .join(crate::registry::FALLBACK_WORKSPACE_DIR_NAME);
            if let Err(fallback_err) = std::fs::create_dir_all(&fallback) {
                tracing::warn!(
                    error = %fallback_err,
                    path = %fallback.display(),
                    "failed creating fallback workspace directory"
                );
            }
            root = fallback;
        }
        root
    }

    fn try_register_shell(
        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        registry: &mut ToolRegistry,
        #[cfg(not(all(feature = "tool-shell", not(target_arch = "wasm32"))))]
        _registry: &mut ToolRegistry,
        cfg: &FlmConfig,
        host: HostCapabilities,
        is_anonymous: bool,
    ) -> Result<bool, ProfileError> {
        use crate::host_capabilities::TargetFamily;
        let is_mobile_target = matches!(
            host.target_family,
            TargetFamily::Android | TargetFamily::Ios
        );
        let shell_config_enabled = if is_mobile_target {
            cfg.shell.enabled_on_mobile || cfg.shell.termux_bridge_enabled
        } else {
            cfg.shell.enabled_on_desktop
        };
        let shell_permitted = (host.shell == ShellAvailability::Available
            || (host.target_family == TargetFamily::Android
                && (cfg.shell.enabled_on_mobile || cfg.shell.termux_bridge_enabled)))
            && shell_config_enabled
            && !is_anonymous;

        if !shell_permitted {
            return Ok(false);
        }

        #[cfg(all(feature = "tool-shell", not(target_arch = "wasm32")))]
        {
            let mut updated_host = *registry.platform_capabilities();
            updated_host.has_native_subprocess = true;
            updated_host.shell = ShellAvailability::Available;
            registry.set_host_capabilities(updated_host);

            let workspace_root = Self::resolve_workspace_root(cfg);
            let shell_tool = crate::tools::ShellTool::new(cfg.clone())
                .with_workspace_root(workspace_root.clone())
                .with_default_cwd(workspace_root);
            registry.register_or_replace(Arc::new(shell_tool))?;
            Ok(true)
        }
        #[cfg(not(all(feature = "tool-shell", not(target_arch = "wasm32"))))]
        {
            if cfg.shell.shell_program.as_deref() == Some(EMPTY_SHELL_PROGRAM) {
                return Err(ProfileError::Tool(ToolError::InvalidArgs {
                    name: crate::types::ToolName::new(crate::names::TOOL_NAME_SHELL),
                    reason: ERR_EMPTY_SHELL_PROGRAM.to_owned(),
                }));
            }
            Ok(false)
        }
    }

    fn try_register_fs(
        registry: &mut ToolRegistry,
        cfg: &FlmConfig,
        host: HostCapabilities,
        is_anonymous: bool,
    ) -> Result<bool, ProfileError> {
        let workspace_root = Self::resolve_workspace_root(cfg);
        let sandbox = match crate::tools::FsSandbox::new(&workspace_root) {
            Ok(sb) => sb,
            Err(err) => {
                tracing::trace!(
                    "could not init sandbox at {}: {err}",
                    workspace_root.display()
                );
                let fallback_dir = flm_config::security::resolve_writable_temp_dir()
                    .join(crate::registry::FALLBACK_WORKSPACE_DIR_NAME);
                if let Err(create_err) = std::fs::create_dir_all(&fallback_dir) {
                    tracing::warn!(
                        error = %create_err,
                        path = %fallback_dir.display(),
                        "failed creating fallback sandbox directory"
                    );
                }
                match crate::tools::FsSandbox::new(fallback_dir) {
                    Ok(sb) => sb,
                    Err(inner_err) => {
                        return Err(ProfileError::Tool(ToolError::Internal {
                            name: crate::types::ToolName::new(crate::names::TOOL_NAME_FS_SANDBOX),
                            message: inner_err.to_string(),
                        }));
                    }
                }
            }
        };

        let read = Arc::new(crate::tools::FileReadTool::new(sandbox.clone()));
        registry.register_or_replace(read)?;

        let read_alias = Arc::new(crate::tools::ReadFileTool::new(sandbox.clone()));
        registry.register_or_replace(read_alias)?;

        let list = Arc::new(crate::tools::ListDirTool::new(sandbox.clone()));
        registry.register_or_replace(list)?;

        let search = Arc::new(crate::tools::SearchFilesTool::new(sandbox.clone()));
        registry.register_or_replace(search)?;

        let grep = Arc::new(crate::tools::GrepTool::new(sandbox.clone()));
        registry.register_or_replace(grep)?;

        let find = Arc::new(crate::tools::FindFilesTool::new(sandbox.clone()));
        registry.register_or_replace(find)?;

        let glob = Arc::new(crate::tools::GlobTool::new(sandbox.clone()));
        registry.register_or_replace(glob)?;

        let stat = Arc::new(crate::tools::FsStatTool::new(sandbox.clone()));
        registry.register_or_replace(stat)?;

        if !is_anonymous {
            let lsp_tool = Arc::new(crate::hardening::LspDiagnosticsTool::new(sandbox.clone()));
            let post_edit_pipeline = crate::hardening::PostEditPipeline::new(sandbox.clone())
                .with_lsp_tool(Arc::clone(&lsp_tool));

            let write = Arc::new(crate::tools::FileWriteTool::new(sandbox.clone()));
            registry.register_or_replace(write)?;

            let write_alias = Arc::new(crate::hardening::WriteFileAliasTool::new(
                sandbox.clone(),
                post_edit_pipeline.clone(),
            ));
            registry.register_or_replace(write_alias)?;

            let edit = Arc::new(crate::tools::EditFileTool::new(sandbox.clone()));
            registry.register_or_replace(edit)?;

            let multiedit = Arc::new(crate::hardening::MultiEditTool::with_pipeline(
                sandbox.clone(),
                post_edit_pipeline,
            ));
            registry.register_or_replace(multiedit)?;

            let patch = Arc::new(crate::tools::ApplyPatchTool::new(sandbox.clone()));
            registry.register_or_replace(patch)?;

            let copy = Arc::new(crate::tools::FsCopyTool::new(sandbox.clone()));
            registry.register_or_replace(copy)?;

            let delete = Arc::new(crate::tools::FsDeleteTool::new(sandbox.clone()));
            registry.register_or_replace(delete)?;

            let mv = Arc::new(crate::tools::FsMoveTool::new(sandbox));
            registry.register_or_replace(mv)?;
        }

        let full_access = host.host_filesystem == FsAvailability::FullPaths && !is_anonymous;
        Ok(full_access)
    }

    fn try_register_network(
        registry: &mut ToolRegistry,
        cfg: &FlmConfig,
        host: HostCapabilities,
        #[cfg(all(feature = "tool-http", not(target_arch = "wasm32")))]
        workspace_root: &std::path::Path,
        #[cfg(not(all(feature = "tool-http", not(target_arch = "wasm32"))))]
        _workspace_root: &std::path::Path,
    ) -> Result<bool, ProfileError> {
        if host.network != NetworkAvailability::Available {
            return Ok(false);
        }

        let http_req =
            Arc::new(crate::tools::HttpRequestTool::new().with_network_config(&cfg.network));
        registry.register_or_replace(http_req)?;

        let wiki = Arc::new(crate::tools::WikipediaTool::new());
        registry.register_or_replace(wiki)?;

        let web_search = Arc::new(crate::tools::WebSearchTool::with_default_provider());
        registry.register_or_replace(web_search)?;

        #[cfg(all(feature = "tool-http", not(target_arch = "wasm32")))]
        {
            let http =
                Arc::new(crate::tools::HttpFetchTool::new().with_network_config(&cfg.network));
            registry.register_or_replace(http)?;

            let web_fetch = Arc::new(
                crate::tools::WebFetchTool::new()
                    .with_workspace_root(workspace_root.to_path_buf())
                    .with_network_config(&cfg.network),
            );
            registry.register_or_replace(web_fetch)?;
        }

        Ok(true)
    }

    #[cfg(feature = "tool-webview")]
    fn try_register_webview(
        registry: &mut ToolRegistry,
        cfg: &FlmConfig,
        host: HostCapabilities,
    ) -> Result<bool, ProfileError> {
        if host.webview != WebViewAvailability::Available {
            return Ok(false);
        }
        let workspace_root = Self::resolve_workspace_root(cfg);
        let webview =
            Arc::new(crate::tools::WebViewInspectTool::new().with_workspace_root(workspace_root));
        registry.register_or_replace(webview)?;
        Ok(true)
    }

    fn try_register_device(
        registry: &mut ToolRegistry,
        host: HostCapabilities,
    ) -> Result<bool, ProfileError> {
        if !host.has_host_device_bridge {
            return Ok(false);
        }
        let bridge: Arc<dyn crate::tools::HostDeviceBridge> =
            Arc::new(crate::tools::SystemHostDeviceBridge::shared());
        crate::tools::register_all_device_tools(registry, bridge)?;
        Ok(true)
    }

    fn try_register_spawn_subagent(
        registry: &mut ToolRegistry,
        policy: &Policy,
        effective: &EffectiveCapabilities,
        is_anonymous: bool,
    ) -> Result<(), ProfileError> {
        let mut allowed_permissions = std::collections::HashSet::new();
        allowed_permissions.insert(crate::Permission::Pure);
        allowed_permissions.insert(crate::Permission::ReadLocal);
        if effective.host_fs_full_access || !is_anonymous {
            allowed_permissions.insert(crate::Permission::WriteLocal);
        }
        if effective.network_enabled {
            allowed_permissions.insert(crate::Permission::Network);
        }
        if effective.shell_enabled {
            allowed_permissions.insert(crate::Permission::Dangerous);
        }
        let spawn_tool = Arc::new(
            crate::tools::SpawnSubagentTool::new(policy.clone(), allowed_permissions)
                .with_execution_context(registry.execution_context().clone()),
        );
        registry.register_or_replace(spawn_tool)?;
        Ok(())
    }
}

/// High-level target platform profile for agent bundle assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PlatformProfile {
    /// Unconfined desktop environment (Linux, macOS, Windows).
    #[default]
    Desktop,
    /// Sandboxed mobile bundle environment (Android, iOS).
    Mobile,
    /// Strictly sandboxed / headless environment.
    Sandboxed,
}

impl PlatformProfile {
    /// Returns the corresponding [`HostCapabilities`] for this platform profile.
    #[must_use]
    pub const fn platform_capabilities(self) -> HostCapabilities {
        match self {
            Self::Desktop => HostCapabilities::desktop(),
            Self::Mobile => HostCapabilities::mobile(),
            Self::Sandboxed => HostCapabilities::sandboxed(),
        }
    }
}

/// Verifies that assembling the mobile agent bundle (`PlatformProfile::Mobile`) contains
/// zero shell or process execution tools (`shell`, `bash`, `exec`, `sh`, `cmd`).
#[must_use]
pub fn mobile_bundle_has_no_shell_tool() -> bool {
    let cfg = FlmConfig::default();
    let host = PlatformProfile::Mobile.platform_capabilities();
    let caps = ModelCapabilities::local_default(crate::types::TokenCount::new(
        MOBILE_AUDIT_DEFAULT_CONTEXT_TOKENS,
    ));
    let Ok(assembled) = AgentProfile::assemble(&cfg, host, &caps) else {
        return false;
    };
    !assembled.effective_capabilities.shell_enabled
        && FORBIDDEN_MOBILE_SHELL_TOOLS.iter().all(|name| {
            !assembled
                .registry
                .contains(&crate::types::ToolName::new(*name))
        })
}

impl AgentProfile {
    /// Renders the system prompt for a selected [`crate::tool_prompts::PersonaKind`] using
    /// the unified persona system template (`prompts/personas/persona_system.tmpl.md`, `L75.K.2`, `L165.A.5`).
    #[must_use]
    pub fn render_persona_prompt(
        persona: crate::tool_prompts::PersonaKind,
        verbosity: crate::tool_prompts::PersonaVerbosity,
        tone: crate::tool_prompts::PersonaTone,
    ) -> String {
        crate::tool_prompts::render_persona_system_prompt(persona, verbosity, tone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mobile_profile_excludes_shell_tools_and_maps_capabilities() {
        assert!(mobile_bundle_has_no_shell_tool());
        assert_eq!(
            PlatformProfile::Mobile.platform_capabilities().shell,
            ShellAvailability::UnavailableSandboxedOs
        );
    }
}
