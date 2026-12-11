use super::*;

fn patched(patches: &[ConfigPatch]) -> Result<FlmConfig, ConfigError> {
    let mut config = FlmConfig::default();
    for patch in patches {
        patch.apply_to(&mut config)?;
    }
    Ok(config)
}

#[test]
fn scalar_variants_land_in_their_sections() {
    let config = patched(&[
        ConfigPatch::TtsResponseMode(TtsResponseMode::AlwaysEnabled),
        ConfigPatch::DefaultSessionMode(SessionExecutionMode::Yolo),
        ConfigPatch::DefaultBackend("remote".to_owned()),
        ConfigPatch::RemoteEndpoint("https://example.invalid/v1".to_owned()),
        ConfigPatch::LocalModelPath("/models/a.gguf".to_owned()),
        ConfigPatch::AllowedModels(vec!["m1".to_owned()]),
        ConfigPatch::AllowAgentConfigEdit(true),
        ConfigPatch::ToolEnabled {
            tool: "shell".to_owned(),
            enabled: false,
        },
        ConfigPatch::Autoresume(AutoresumePolicy::RestoreView),
    ])
    .expect("patches apply");
    assert_eq!(config.session.autoresume, AutoresumePolicy::RestoreView);
    assert_eq!(
        config.voice.tts_response_mode,
        TtsResponseMode::AlwaysEnabled
    );
    assert_eq!(config.execution.default_mode, SessionExecutionMode::Yolo);
    assert_eq!(config.routing.default, "remote");
    let remote = config.backends.remote.first().expect("implicit remote");
    assert_eq!(remote.id, IMPLICIT_REMOTE_BACKEND_ID);
    assert_eq!(remote.endpoint, "https://example.invalid/v1");
    assert_eq!(
        config.backends.local.model_path.as_deref(),
        Some("/models/a.gguf")
    );
    assert_eq!(config.routing.allowed_models, vec!["m1".to_owned()]);
    assert!(config.tools.allow_agent_config_edit);
    assert_eq!(config.tools.enabled_tools.get("shell"), Some(&false));
}

#[test]
fn remote_endpoint_updates_existing_backend_in_place() {
    let config = patched(&[
        ConfigPatch::RemoteEndpoint("https://one.invalid".to_owned()),
        ConfigPatch::RemoteEndpoint("https://two.invalid".to_owned()),
    ])
    .expect("patches apply");
    assert_eq!(config.backends.remote.len(), 1);
    assert_eq!(config.backends.remote[0].endpoint, "https://two.invalid");
}

#[test]
fn local_max_context_and_sampling_variants_land_in_their_sections() {
    let config = patched(&[
        ConfigPatch::LocalMaxContext(32_768),
        ConfigPatch::SamplingTemperature(1.25),
        ConfigPatch::SamplingTopP(0.5),
        ConfigPatch::SamplingMaxOutputTokens(512),
        ConfigPatch::SamplingSeed(Some(7)),
    ])
    .expect("patches apply");
    assert_eq!(config.backends.local.max_context, Some(32_768));
    assert_eq!(config.sampling.seed, Some(7));
    let cleared = patched(&[
        ConfigPatch::SamplingSeed(Some(7)),
        ConfigPatch::SamplingSeed(None),
    ])
    .expect("patches apply");
    assert_eq!(cleared.sampling.seed, None);
    assert_eq!(
        config.sampling.temperature,
        FiniteF64::new(1.25).expect("finite")
    );
    assert_eq!(config.sampling.top_p, FiniteF64::new(0.5).expect("finite"));
    assert_eq!(config.sampling.max_output_tokens, 512);
    config.validate().expect("patched config validates");
}

#[test]
fn sampling_variants_reject_out_of_range_and_non_finite_values() {
    use crate::sampling::{
        MAX_MAX_OUTPUT_TOKENS, MAX_TEMPERATURE, SAMPLING_MAX_OUTPUT_TOKENS_KEY,
        SAMPLING_TEMPERATURE_KEY, SAMPLING_TOP_P_KEY,
    };
    assert!(matches!(
        patched(&[ConfigPatch::SamplingTemperature(MAX_TEMPERATURE + 1.0)]),
        Err(ConfigError::InvalidValue { key, .. }) if key == SAMPLING_TEMPERATURE_KEY
    ));
    assert!(matches!(
        patched(&[ConfigPatch::SamplingTemperature(f64::NAN)]),
        Err(ConfigError::InvalidValue { .. })
    ));
    assert!(matches!(
        patched(&[ConfigPatch::SamplingTopP(0.0)]),
        Err(ConfigError::InvalidValue { key, .. }) if key == SAMPLING_TOP_P_KEY
    ));
    assert!(matches!(
        patched(&[ConfigPatch::SamplingMaxOutputTokens(MAX_MAX_OUTPUT_TOKENS + 1)]),
        Err(ConfigError::InvalidValue { key, .. }) if key == SAMPLING_MAX_OUTPUT_TOKENS_KEY
    ));
}

#[test]
fn sampling_patches_survive_a_toml_round_trip() {
    let config = patched(&[
        ConfigPatch::SamplingTemperature(0.15),
        ConfigPatch::SamplingMaxOutputTokens(2048),
    ])
    .expect("patches apply");
    let text = config.to_toml().expect("serialize");
    let reparsed = FlmConfig::from_toml(&text).expect("parse");
    assert_eq!(reparsed.sampling, config.sampling);
}

#[test]
fn unknown_mcp_server_fails_loudly() {
    let outcome = patched(&[ConfigPatch::McpServerEnabled {
        server_id: "ghost".to_owned(),
        enabled: false,
    }]);
    assert!(matches!(
        outcome,
        Err(ConfigError::UnknownMcpServer { server_id }) if server_id == "ghost"
    ));
}

#[test]
fn ext_set_and_remove_round_trip() {
    let key = ExtKeyName::parse("ui.theme_mode").expect("key");
    let config = patched(&[
        ConfigPatch::ExtSet {
            key: key.clone(),
            value: toml::Value::String("lights_out".to_owned()),
        },
        ConfigPatch::ExtRemove(ExtKeyName::parse("ui.never_set").expect("key")),
    ])
    .expect("patches apply");
    assert_eq!(
        config.ext.get_raw(&key),
        Some(&toml::Value::String("lights_out".to_owned()))
    );
    let cleared = {
        let mut cfg = config;
        ConfigPatch::ExtRemove(key.clone())
            .apply_to(&mut cfg)
            .expect("remove applies");
        cfg
    };
    assert_eq!(cleared.ext.get_raw(&key), None);
}

#[test]
fn raw_toml_override_replaces_earlier_patches() {
    let default_allows_edit = FlmConfig::default().tools.allow_agent_config_edit;
    let config = patched(&[
        ConfigPatch::AllowAgentConfigEdit(!default_allows_edit),
        ConfigPatch::RawTomlOverride(FlmConfig::default().to_toml().expect("default toml")),
    ])
    .expect("patches apply");
    assert_eq!(config.tools.allow_agent_config_edit, default_allows_edit);
}

#[test]
fn kind_names_are_unique_and_snake_case() {
    let samples = [
        ConfigPatch::TtsResponseMode(TtsResponseMode::AlwaysDisabled),
        ConfigPatch::DefaultSessionMode(SessionExecutionMode::Standard),
        ConfigPatch::DefaultBackend(String::new()),
        ConfigPatch::RemoteEndpoint(String::new()),
        ConfigPatch::RemoteDefaultModel(None),
        ConfigPatch::RemoteProvider(None),
        ConfigPatch::LocalModelPath(String::new()),
        ConfigPatch::AllowedModels(Vec::new()),
        ConfigPatch::AllowAgentConfigEdit(false),
        ConfigPatch::ToolEnabled {
            tool: String::new(),
            enabled: true,
        },
        ConfigPatch::PythonToolEnabled {
            tool: String::new(),
            enabled: true,
        },
        ConfigPatch::PythonEnableRequests(true),
        ConfigPatch::PythonEnableVfs(true),
        ConfigPatch::McpServerEnabled {
            server_id: String::new(),
            enabled: true,
        },
        ConfigPatch::ImportMcpJson(String::new()),
        ConfigPatch::Autoresume(AutoresumePolicy::Off),
        ConfigPatch::LocalMaxContext(0),
        ConfigPatch::SamplingTemperature(0.0),
        ConfigPatch::SamplingTopP(0.0),
        ConfigPatch::SamplingMaxOutputTokens(0),
        ConfigPatch::SamplingSeed(None),
        ConfigPatch::PolicyClassDecision {
            class_name: String::new(),
            decision: Decision::Approve,
        },
        ConfigPatch::PolicyToolOverride {
            tool: String::new(),
            decision: Decision::Approve,
        },
        ConfigPatch::PolicyAllowlistFiles(Vec::new()),
        ConfigPatch::PolicyAllowlistDirectories(Vec::new()),
        ConfigPatch::SandboxAllowLan(false),
        ConfigPatch::SandboxLimits {
            max_tool_memory_mb: 64,
            max_python_suspensions: 64,
            max_traversal_entries: 5000,
        },
        ConfigPatch::ExtSet {
            key: ExtKeyName::parse("a.b").expect("key"),
            value: toml::Value::Boolean(true),
        },
        ConfigPatch::ExtRemove(ExtKeyName::parse("a.b").expect("key")),
        ConfigPatch::UpsertRemoteCatalogueModel {
            entry: Box::new(
                RemoteModelEntryConfig::from_preset(
                    crate::tiers::CloudProviderPreset::OpenAi,
                    "gpt-4.1",
                    None,
                    None,
                )
                .expect("valid sample entry"),
            ),
            assign_active_tier: None,
        },
        ConfigPatch::RemoveRemoteCatalogueModel {
            id: "open_ai/gpt-4.1".to_owned(),
        },
        ConfigPatch::SetOsSystemCatalogueModelEnabled {
            id: "os/android-gemini-nano".to_owned(),
            enabled: false,
        },
        ConfigPatch::SetModelSizeTierTag {
            model_id: "qwen3.5-0.8b".to_owned(),
            tier: ModelTierSlot::Tiny,
        },
        ConfigPatch::RawTomlOverride(String::new()),
    ];
    let mut kinds: Vec<&str> = samples.iter().map(ConfigPatch::kind).collect();
    let total = kinds.len();
    kinds.sort_unstable();
    kinds.dedup();
    assert_eq!(kinds.len(), total, "duplicate ConfigPatch::kind names");
    for kind in kinds {
        assert!(
            kind.chars().all(|c| c.is_ascii_lowercase() || c == '_'),
            "{kind} is not snake_case"
        );
    }
    let json = serde_json::to_string(&samples[0]).expect("serialize");
    assert!(json.contains("\"kind\":\"tts_response_mode\""));
}

#[test]
fn mcp_exposure_scope_auth_token_and_tool_override_patches_apply_and_roundtrip() {
    use crate::mcp::McpServerExposureScope;

    let mcp_json = r#"{
        "mcpServers": {
            "filesystem": {
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-filesystem", "/workspace"]
            },
            "sqlite": {
                "url": "http://127.0.0.1:8080/mcp",
                "auth_token": "tok_sqlite_1"
            }
        }
    }"#;
    let config = patched(&[
        ConfigPatch::ImportMcpJson(mcp_json.to_owned()),
        ConfigPatch::McpServerExposureScope(McpServerExposureScope::UnixSocketOnly),
        ConfigPatch::McpServerAuthToken(Some("  flm_server_tok_xyz  ".to_owned())),
        ConfigPatch::McpServerToolOverride {
            server_id: "filesystem".to_owned(),
            tool: "write_file".to_owned(),
            enabled: false,
        },
    ])
    .expect("mcp patches apply");

    assert!(config.mcp.expose_builtin_tools_as_server);
    assert_eq!(
        config.mcp.server_exposure_scope,
        McpServerExposureScope::UnixSocketOnly
    );
    assert_eq!(
        config.mcp.effective_exposure_scope(),
        McpServerExposureScope::UnixSocketOnly
    );
    assert_eq!(
        config.mcp.server_auth_token.as_deref(),
        Some("flm_server_tok_xyz")
    );
    assert!(
        config
            .mcp
            .verify_server_auth_token(Some("flm_server_tok_xyz"))
    );
    assert!(!config.mcp.verify_server_auth_token(Some("wrong")));
    assert!(
        !config
            .mcp
            .is_server_tool_enabled("filesystem", Some("write_file"))
    );
    assert!(
        config
            .mcp
            .is_server_tool_enabled("filesystem", Some("read_file"))
    );

    // Disabling via McpServerExposureScope::Disabled sets expose_builtin_tools_as_server = false
    let mut disabled_cfg = config;
    ConfigPatch::McpServerExposureScope(McpServerExposureScope::Disabled)
        .apply_to(&mut disabled_cfg)
        .expect("disable scope");
    assert!(!disabled_cfg.mcp.expose_builtin_tools_as_server);
    assert_eq!(
        disabled_cfg.mcp.effective_exposure_scope(),
        McpServerExposureScope::Disabled
    );
}

#[test]
fn policy_and_sandbox_patches_apply_to_config_and_preserve_user_toml_comments() {
    let mut initial = FlmConfig::default();
    initial
        .policy
        .set_tool_override("file_read", Decision::AskUser);
    let patches = [
        ConfigPatch::PolicyClassDecision {
            class_name: "write_local".to_owned(),
            decision: Decision::Approve,
        },
        ConfigPatch::PolicyClassDecision {
            class_name: "dangerous".to_owned(),
            decision: Decision::Deny,
        },
        ConfigPatch::PolicyToolOverride {
            tool: "file_read".to_owned(),
            decision: Decision::Deny,
        },
        ConfigPatch::PolicyToolOverride {
            tool: "http_fetch".to_owned(),
            decision: Decision::Approve,
        },
        ConfigPatch::PolicyAllowlistFiles(vec![" /tmp/notes.md ".to_owned(), String::new()]),
        ConfigPatch::PolicyAllowlistDirectories(vec![" /workspace/docs ".to_owned()]),
        ConfigPatch::SandboxAllowLan(true),
        ConfigPatch::SandboxLimits {
            max_tool_memory_mb: 256,
            max_python_suspensions: 16,
            max_traversal_entries: 10_000,
        },
    ];
    for patch in &patches {
        patch.apply_to(&mut initial).expect("patch applies");
    }

    assert_eq!(initial.policy.write_local, Decision::Approve);
    assert_eq!(initial.policy.dangerous, Decision::Deny);
    assert_eq!(
        initial.policy.tool_overrides.get("read_file"),
        Some(&Decision::Deny)
    );
    assert!(!initial.policy.tool_overrides.contains_key("file_read"));
    assert_eq!(
        initial.policy.tool_overrides.get("web_fetch"),
        Some(&Decision::Approve)
    );
    assert_eq!(
        initial.filesystem.allowlist.files,
        vec!["/tmp/notes.md".to_owned()]
    );
    assert_eq!(
        initial.filesystem.allowlist.directories,
        vec!["/workspace/docs".to_owned()]
    );
    assert!(initial.network.allow_lan_access);
    assert_eq!(initial.policy.max_tool_memory_mb, 256);
    assert_eq!(initial.policy.max_python_suspensions, 16);
    assert_eq!(initial.policy.max_traversal_entries, 10_000);

    let existing_toml = "# Keep top-level comment\n[policy]\n# Keep policy comment\npure = \"approve\"\n\n[policy.tool_overrides]\nfile_read = \"ask_user\"\n";
    let updated_toml =
        ConfigPatch::apply_patches_to_user_toml(Some(existing_toml), &patches, &initial)
            .expect("apply_patches_to_user_toml succeeds");
    assert!(updated_toml.contains("# Keep top-level comment"));
    assert!(updated_toml.contains("# Keep policy comment"));
    assert!(updated_toml.contains("read_file = \"deny\""));
    assert!(!updated_toml.contains("file_read ="));
    assert!(updated_toml.contains("web_fetch = \"approve\""));
    assert!(updated_toml.contains("max_tool_memory_mb = 256"));
    assert!(updated_toml.contains("max_python_suspensions = 16"));
    assert!(updated_toml.contains("max_traversal_entries = 10000"));
    assert!(updated_toml.contains("allow_lan_access = true"));
}

#[test]
fn l181d_advanced_typed_patches_and_structured_json_roundtrip_without_regex() {
    use super::{
        AppendHookPatchData, CodeIntelligencePatchData, CpuExecutionPatchData,
        MemoryBudgetPatchData, PatchFieldUpdate, PlacementAndAdaptersPatchData,
        SpeculativeDecodingPatchData, SpeculativeModePatch,
    };
    use crate::{
        adapters::ControlVectorEntryConfig,
        hooks::{HookErrorPolicy, HookEventName},
        memory::MemoryCoexistenceMode,
        placement::{ClusterRoutingMode, LayerRangeSpec},
        schema::{CpuPriority, SplitMode},
    };

    let mut cfg = FlmConfig::default();
    let patches = [
        ConfigPatch::CodeIntelligence(CodeIntelligencePatchData {
            lsp_enabled: Some(true),
            format_on_edit: Some(true),
        }),
        ConfigPatch::CpuExecution(CpuExecutionPatchData {
            threads: PatchFieldUpdate::Set(8),
            threads_batch: PatchFieldUpdate::Set(16),
            poll_us: PatchFieldUpdate::Set(50),
            priority: Some(CpuPriority::High),
            repack: Some(false),
        }),
        ConfigPatch::SpeculativeDecoding(SpeculativeDecodingPatchData {
            mode: Some(SpeculativeModePatch::DraftModel),
            ngram_static: PatchFieldUpdate::Keep,
            draft_model: PatchFieldUpdate::Set("qwen3.5-0.8b".to_owned()),
            draft_max: PatchFieldUpdate::Set(6),
            draft_min: PatchFieldUpdate::Set(2),
            draft_p_min: PatchFieldUpdate::Set(0.65),
        }),
        ConfigPatch::PlacementAndAdapters(PlacementAndAdaptersPatchData {
            split_mode: Some(SplitMode::Layer),
            layer_range: PatchFieldUpdate::Set(
                LayerRangeSpec::parse("0..16", "placement.layer_range").expect("valid range"),
            ),
            routing_mode: Some(ClusterRoutingMode::LayerRangePipeline),
            activation_dtype: Some(crate::placement::WireActivationDType::Q8_0),
            topology: Some(crate::placement::PipelineTopology::Ring),
            remote_peers: Some(vec![crate::placement::RemoteLayerRangePeerConfig {
                url: "http://192.168.1.41:8080".to_owned(),
                layers: LayerRangeSpec::parse("16..32", "placement.remote.layers")
                    .expect("valid remote range"),
                token_ref: Some(crate::secrets::SecretRef::env("FLM_REMOTE_PEER_TOKEN")),
            }]),
            cluster_peers: Some(vec![crate::placement::ClusterPeerConfig {
                name: "mac-studio".to_owned(),
                url: "http://192.168.1.42:8080".to_owned(),
                token_ref: Some(crate::secrets::SecretRef::env("FLM_PEER_TOKEN_MAC_STUDIO")),
                tls_cert_fp: None,
                roles: crate::placement::ClusterPeerRoles {
                    request_routing: true,
                    layer_range_worker: true,
                    mcp_tools: false,
                },
                layer_range: Some(
                    LayerRangeSpec::parse("16..32", "placement.peers.layer_range")
                        .expect("valid peer layer range"),
                ),
            }]),
            control_vectors: Some(vec![ControlVectorEntryConfig::new(
                "vectors/concise.gguf",
                0.75,
            )]),
            control_vector_layers: PatchFieldUpdate::Set([4, 20]),
        }),
        ConfigPatch::MemoryBudget(MemoryBudgetPatchData {
            mode: Some(MemoryCoexistenceMode::CoexistFriendly),
            max_total_bytes: PatchFieldUpdate::Set(8 * 1024 * 1024 * 1024),
        }),
        ConfigPatch::AppendHook(AppendHookPatchData {
            event: HookEventName::PreToolUse,
            on_error: HookErrorPolicy::Ask,
            command: "echo verify".to_owned(),
        }),
    ];

    for patch in &patches {
        let json_str = serde_json::to_string(patch).expect("serialize ConfigPatch JSON");
        let envelope = ConfigPatch::StructuredJson(json_str);
        envelope.apply_to(&mut cfg).expect("apply StructuredJson");
    }

    assert!(cfg.lsp.enabled);
    assert!(cfg.formatters.format_on_edit);
    assert_eq!(cfg.cpu.threads, Some(8));
    assert_eq!(cfg.cpu.threads_batch, Some(16));
    assert_eq!(cfg.cpu.priority, CpuPriority::High);
    assert!(!cfg.cpu.repack);
    assert_eq!(cfg.speculative.draft_model.as_deref(), Some("qwen3.5-0.8b"));
    assert_eq!(cfg.speculative.draft_max, Some(6));
    assert_eq!(cfg.engine.placement.split_mode, SplitMode::Layer);
    assert_eq!(
        cfg.placement.routing_mode,
        ClusterRoutingMode::LayerRangePipeline
    );
    assert_eq!(
        cfg.placement.activation_dtype,
        crate::placement::WireActivationDType::Q8_0
    );
    assert_eq!(
        cfg.placement.topology,
        crate::placement::PipelineTopology::Ring
    );
    assert_eq!(cfg.placement.remote.len(), 1);
    assert_eq!(cfg.placement.remote[0].url, "http://192.168.1.41:8080");
    assert_eq!(cfg.placement.peers.len(), 1);
    assert_eq!(cfg.placement.peers[0].name, "mac-studio");
    assert!(!cfg.placement.peers[0].roles.mcp_tools);
    assert_eq!(cfg.adapters.control_vectors.len(), 1);
    assert_eq!(cfg.adapters.control_vector_layers, Some([4, 20]));
    assert_eq!(
        cfg.memory.mode,
        Some(MemoryCoexistenceMode::CoexistFriendly)
    );
    assert_eq!(cfg.hooks.len(), 1);

    let seed_toml = "# Preserve header comment\nschema_version = 1\n";
    let emitted = ConfigPatch::apply_patches_to_user_toml(Some(seed_toml), &patches, &cfg)
        .expect("emit toml");
    assert!(emitted.contains("# Preserve header comment"));
    let reparsed = FlmConfig::from_toml(&emitted).expect("reparse emitted toml");
    assert!(reparsed.lsp.enabled);
    assert!(reparsed.formatters.format_on_edit);
    assert_eq!(reparsed.cpu.threads, Some(8));
    assert_eq!(
        reparsed.speculative.draft_model.as_deref(),
        Some("qwen3.5-0.8b")
    );
    assert_eq!(reparsed.engine.placement.split_mode, SplitMode::Layer);
    assert_eq!(
        reparsed.placement.activation_dtype,
        crate::placement::WireActivationDType::Q8_0
    );
    assert_eq!(
        reparsed.placement.topology,
        crate::placement::PipelineTopology::Ring
    );
    assert_eq!(reparsed.placement.remote.len(), 1);
    assert_eq!(reparsed.placement.remote[0].url, "http://192.168.1.41:8080");
    assert_eq!(reparsed.placement.peers.len(), 1);
    assert_eq!(reparsed.placement.peers[0].name, "mac-studio");
    assert!(!reparsed.placement.peers[0].roles.mcp_tools);
    assert_eq!(reparsed.adapters.control_vector_layers, Some([4, 20]));
    assert_eq!(
        reparsed.memory.mode,
        Some(MemoryCoexistenceMode::CoexistFriendly)
    );
    assert_eq!(reparsed.hooks.len(), 1);

    // Verify clearing remote_peers and cluster_peers round-trips cleanly
    let clear_peers_patch = ConfigPatch::PlacementAndAdapters(PlacementAndAdaptersPatchData {
        split_mode: None,
        layer_range: PatchFieldUpdate::Keep,
        routing_mode: None,
        activation_dtype: None,
        topology: None,
        remote_peers: Some(Vec::new()),
        cluster_peers: Some(Vec::new()),
        control_vectors: None,
        control_vector_layers: PatchFieldUpdate::Keep,
    });
    clear_peers_patch
        .apply_to(&mut cfg)
        .expect("clear remote and cluster peers");
    assert_eq!(cfg.placement.remote.len(), 0);
    assert_eq!(cfg.placement.peers.len(), 0);
    let cleared_toml = ConfigPatch::apply_patches_to_user_toml(
        Some(&emitted),
        std::slice::from_ref(&clear_peers_patch),
        &cfg,
    )
    .expect("emit cleared peers toml");
    let reparsed_cleared = FlmConfig::from_toml(&cleared_toml).expect("reparse cleared peers toml");
    assert_eq!(reparsed_cleared.placement.remote.len(), 0);
    assert_eq!(reparsed_cleared.placement.peers.len(), 0);

    // Reject nested StructuredJson and invalid bounds loudly
    let nested =
        ConfigPatch::StructuredJson(r#"{"kind":"structured_json","value":"{}"}"#.to_owned());
    assert!(nested.apply_to(&mut cfg).is_err());
    let bad_cpu = ConfigPatch::CpuExecution(CpuExecutionPatchData {
        threads: PatchFieldUpdate::Set(0),
        threads_batch: PatchFieldUpdate::Keep,
        poll_us: PatchFieldUpdate::Keep,
        priority: None,
        repack: None,
    });
    assert!(bad_cpu.apply_to(&mut cfg).is_err());
}

#[test]
fn l192b_wgpu_shader_bounds_canonical_config_roundtrip_and_layer_merge() {
    use crate::{
        ConfigLayer, ConfigLoader, ENGINE_WGPU_SHADER_BOUNDS_KEY, MemoryConfigStore,
        WGPU_SHADER_BOUNDS_CHECKED_STR, WGPU_SHADER_BOUNDS_TRUSTED_STR, WgpuShaderBoundsConfig,
    };

    // 1. Default follows default_for_native_platform (Trusted on native Apple, Checked elsewhere)
    //    and serializes strictly as "checked" / "trusted".
    assert_eq!(
        WgpuShaderBoundsConfig::default_for_target(true, false),
        WgpuShaderBoundsConfig::Trusted
    );
    assert_eq!(
        WgpuShaderBoundsConfig::default_for_target(false, false),
        WgpuShaderBoundsConfig::Checked
    );
    assert_eq!(
        WgpuShaderBoundsConfig::default_for_target(true, true),
        WgpuShaderBoundsConfig::Checked
    );
    let mut cfg = FlmConfig::default();
    let expected_default = WgpuShaderBoundsConfig::default_for_native_platform();
    assert_eq!(cfg.engine.wgpu_shader_bounds, expected_default);
    assert!(cfg.engine.is_default());
    assert_eq!(
        cfg.get_key_value(ENGINE_WGPU_SHADER_BOUNDS_KEY)
            .expect("get default key"),
        Some(serde_json::Value::String(
            expected_default.as_str().to_owned()
        ))
    );
    // Explicit wgpu_shader_bounds = "checked" overrides even on native Apple targets.
    let explicit_checked = FlmConfig::from_toml("[engine]\nwgpu_shader_bounds = \"checked\"\n")
        .expect("parse explicit checked");
    assert_eq!(
        explicit_checked.engine.wgpu_shader_bounds,
        WgpuShaderBoundsConfig::Checked
    );

    // 2. Patch via canonical dot-path key updates both struct and TOML cleanly.
    let patch_trusted = ConfigPatch::from_key_value(
        ENGINE_WGPU_SHADER_BOUNDS_KEY,
        serde_json::Value::String(WGPU_SHADER_BOUNDS_TRUSTED_STR.to_owned()),
    )
    .expect("parse trusted patch");
    assert_eq!(
        patch_trusted,
        ConfigPatch::WgpuShaderBounds(WgpuShaderBoundsConfig::Trusted)
    );
    patch_trusted.apply_to(&mut cfg).expect("apply trusted");
    assert_eq!(
        cfg.engine.wgpu_shader_bounds,
        WgpuShaderBoundsConfig::Trusted
    );
    assert!(cfg.engine.wgpu_shader_bounds.is_trusted());
    assert_eq!(
        cfg.engine.is_default(),
        expected_default == WgpuShaderBoundsConfig::Trusted
    );
    assert_eq!(
        WGPU_SHADER_BOUNDS_CHECKED_STR,
        WgpuShaderBoundsConfig::Checked.as_str()
    );
    assert_eq!(
        cfg.get_key_value(ENGINE_WGPU_SHADER_BOUNDS_KEY)
            .expect("get trusted key"),
        Some(serde_json::Value::String(
            WGPU_SHADER_BOUNDS_TRUSTED_STR.to_owned()
        ))
    );

    let user_toml = ConfigPatch::apply_patches_to_user_toml(
        Some("schema_version = 1\n"),
        std::slice::from_ref(&patch_trusted),
        &cfg,
    )
    .expect("emit user toml");
    assert!(user_toml.contains("wgpu_shader_bounds = \"trusted\""));
    let reparsed = FlmConfig::from_toml(&user_toml).expect("reparse trusted toml");
    assert_eq!(
        reparsed.engine.wgpu_shader_bounds,
        WgpuShaderBoundsConfig::Trusted
    );

    // 3. Invalid values and unknown/synonym keys under [engine] fail loudly.
    assert!(
        ConfigPatch::from_key_value(
            ENGINE_WGPU_SHADER_BOUNDS_KEY,
            serde_json::Value::String("unchecked".to_owned()),
        )
        .is_err()
    );
    assert!(FlmConfig::from_toml("[engine]\nwgpu_trusted_shaders = true\n").is_err());

    // 4. Workspace layer setting [engine.moe] preserves user layer wgpu_shader_bounds = "trusted".
    let store = std::sync::Arc::new(
        MemoryConfigStore::new()
            .with_layer(
                ConfigLayer::User,
                "[engine]\nwgpu_shader_bounds = \"trusted\"\n",
            )
            .expect("seed user layer")
            .with_layer(
                ConfigLayer::Workspace,
                "[engine.moe]\nmin_k = 2\nmax_k = 8\n",
            )
            .expect("seed workspace layer"),
    );
    let resolved = ConfigLoader::with_store(store)
        .with_env_prefix(None)
        .with_workspace_trusted(true)
        .load()
        .expect("resolve merged layers");
    assert_eq!(
        resolved.config.engine.wgpu_shader_bounds,
        WgpuShaderBoundsConfig::Trusted
    );
    assert_eq!(resolved.config.engine.moe.min_k, 2);
}

#[test]
fn l194b_orchestrator_subagent_mode_canonical_config_roundtrip_and_layer_merge() {
    use std::str::FromStr;

    use crate::{
        ConfigLayer, ConfigLoader, MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY, MemoryConfigStore,
        ORCHESTRATOR_MODE_AUTO_STR, ORCHESTRATOR_MODE_DISABLED_STR,
        ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR, ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR,
        OrchestratorSubagentMode, patch::decode_config_patch_json_value,
    };

    // 1. Canonical enum ALL / Display / FromStr / kebab-case CLI spellings.
    assert_eq!(OrchestratorSubagentMode::ALL.len(), 4);
    for mode in OrchestratorSubagentMode::ALL {
        assert_eq!(
            OrchestratorSubagentMode::from_str(mode.as_str()).expect("parse snake_case"),
            mode
        );
        assert_eq!(
            OrchestratorSubagentMode::from_str(&mode.to_string()).expect("parse display"),
            mode
        );
    }
    assert_eq!(
        OrchestratorSubagentMode::from_str("prefer-small-subagents").expect("kebab prefer"),
        OrchestratorSubagentMode::PreferSmallSubagents
    );
    assert_eq!(
        OrchestratorSubagentMode::from_str("force-shared-prefill").expect("kebab shared"),
        OrchestratorSubagentMode::ForceSharedPrefill
    );
    assert!(OrchestratorSubagentMode::from_str("turbo_mode").is_err());

    // 2. Default is Auto and dot-key getter returns "auto".
    let mut cfg = FlmConfig::default();
    assert_eq!(
        cfg.model_tiers.orchestrator_subagent_mode,
        OrchestratorSubagentMode::Auto
    );
    assert!(cfg.model_tiers.is_default());
    assert_eq!(
        cfg.get_key_value(MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY)
            .expect("get default mode"),
        Some(serde_json::Value::String(
            ORCHESTRATOR_MODE_AUTO_STR.to_owned()
        ))
    );

    // 3. Patch via from_key_value and StructuredJson envelopes (kind + key).
    let patch_prefer = ConfigPatch::from_key_value(
        MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY,
        serde_json::Value::String("prefer-small-subagents".to_owned()),
    )
    .expect("parse prefer_small_subagents patch");
    assert_eq!(
        patch_prefer,
        ConfigPatch::OrchestratorSubagentMode(OrchestratorSubagentMode::PreferSmallSubagents)
    );
    assert_eq!(patch_prefer.kind(), "orchestrator_subagent_mode");
    patch_prefer.apply_to(&mut cfg).expect("apply patch");
    assert_eq!(
        cfg.model_tiers.orchestrator_subagent_mode,
        OrchestratorSubagentMode::PreferSmallSubagents
    );
    assert!(!cfg.model_tiers.is_default());
    assert_eq!(
        cfg.get_key_value(MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY)
            .expect("get updated mode"),
        Some(serde_json::Value::String(
            ORCHESTRATOR_MODE_PREFER_SMALL_SUBAGENTS_STR.to_owned()
        ))
    );

    let json_kind_val: serde_json::Value = serde_json::from_str(
        r#"{"kind":"orchestrator_subagent_mode","value":"force-shared-prefill"}"#,
    )
    .expect("valid kind json");
    let decoded_kind = decode_config_patch_json_value(json_kind_val).expect("decode kind patch");
    assert_eq!(
        decoded_kind,
        ConfigPatch::OrchestratorSubagentMode(OrchestratorSubagentMode::ForceSharedPrefill)
    );

    let json_key_val: serde_json::Value = serde_json::from_str(&format!(
        r#"{{"key":"{MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY}","value":"{ORCHESTRATOR_MODE_DISABLED_STR}"}}"#
    ))
    .expect("valid key json");
    let decoded_key = decode_config_patch_json_value(json_key_val).expect("decode key patch");
    assert_eq!(
        decoded_key,
        ConfigPatch::OrchestratorSubagentMode(OrchestratorSubagentMode::Disabled)
    );

    // 4. TOML persistence and round-trip.
    let user_toml = ConfigPatch::apply_patches_to_user_toml(
        Some("schema_version = 1\n"),
        std::slice::from_ref(&decoded_kind),
        &cfg,
    )
    .expect("emit user toml");
    assert!(user_toml.contains(&format!(
        "orchestrator_subagent_mode = \"{ORCHESTRATOR_MODE_FORCE_SHARED_PREFILL_STR}\""
    )));
    let reparsed = FlmConfig::from_toml(&user_toml).expect("reparse toml");
    assert_eq!(
        reparsed.model_tiers.orchestrator_subagent_mode,
        OrchestratorSubagentMode::ForceSharedPrefill
    );

    // 5. Invalid value rejected loudly.
    assert!(
        ConfigPatch::from_key_value(
            MODEL_TIERS_ORCHESTRATOR_SUBAGENT_MODE_KEY,
            serde_json::Value::String("not_a_mode".to_owned()),
        )
        .is_err()
    );

    // 6. Layer merging preserves user orchestrator_subagent_mode when workspace sets other [model_tiers] fields.
    let store = std::sync::Arc::new(
        MemoryConfigStore::new()
            .with_layer(
                ConfigLayer::User,
                "[model_tiers]\norchestrator_subagent_mode = \"prefer_small_subagents\"\n",
            )
            .expect("seed user layer")
            .with_layer(
                ConfigLayer::Workspace,
                "[model_tiers]\nmax_triage_retries = 4\n",
            )
            .expect("seed workspace layer"),
    );
    let resolved = ConfigLoader::with_store(store)
        .with_env_prefix(None)
        .with_workspace_trusted(true)
        .load()
        .expect("resolve merged layers");
    assert_eq!(
        resolved.config.model_tiers.orchestrator_subagent_mode,
        OrchestratorSubagentMode::PreferSmallSubagents
    );
    assert_eq!(resolved.config.model_tiers.max_triage_retries, 4);
}
