import 'dart:convert';

import '../../../core/constants/models_backend_constants.dart';
import '../../../rust/api/config.dart' as frb_config;
import '../models/agent_config.dart';
import 'settings_config_patches.dart';
import 'settings_patch.dart';
import 'storage_retention_config_dto.dart';

export 'adapters_and_placement_config_dto.dart';
export 'code_intelligence_config_dto.dart';
export 'cpu_execution_config_dto.dart';
export 'hub_config_dto.dart';
export 'instructions_and_hooks_config_dto.dart';
export 'keybindings_config_dto.dart';
export 'notification_config_dto.dart';
export 'sampling_defaults_config_dto.dart';
export 'speculative_decoding_config_dto.dart';

const String configPatchWireKey = 'config_patch';
const String _cloudIdPrefix = 'cloud:';
const String _envSecretPrefix = 'env:';
const String _keychainSecretPrefix = 'keychain:';

String _stripCloudPrefix(String rawId) {
  final String trimmed = rawId.trim();
  return trimmed.startsWith(_cloudIdPrefix)
      ? trimmed.substring(_cloudIdPrefix.length)
      : trimmed;
}

String _normalizeSecretRefWire(String rawRef) {
  final String trimmed = rawRef.trim();
  if (trimmed.startsWith(_envSecretPrefix) ||
      trimmed.startsWith(_keychainSecretPrefix)) {
    return trimmed;
  }
  return '$_envSecretPrefix$trimmed';
}

List<List<dynamic>> _kv(String key, Object? val) => <List<dynamic>>[
      <dynamic>[key, val],
    ];

Map<String, Object?> _fieldUpdateJson<T extends Object>(
  bool clear,
  T? value,
) {
  if (clear) {
    return const <String, Object?>{'op': 'clear'};
  }
  if (value != null) {
    return <String, Object?>{'op': 'set', 'value': value};
  }
  return const <String, Object?>{'op': 'keep'};
}

List<List<dynamic>> _trajectoryMaintenanceKeyValues(
  TrajectoryMaintenancePatch patch,
) {
  final config = patch.config;
  return <List<dynamic>>[
    <dynamic>['session.compression_mode', config.compressionMode.wireName],
    <dynamic>['session.compress_after_days', config.compressAfterDays],
    <dynamic>['session.retention_days', config.retentionDays],
    <dynamic>[
      'session.max_retained_conversations',
      config.maxRetainedConversations,
    ],
    <dynamic>[
      'session.artifact_cleanup_policy',
      config.artifactCleanupPolicy.wireName,
    ],
    <dynamic>[
      'session.artifact_retention_days',
      config.artifactRetentionDays,
    ],
    <dynamic>['session.max_artifact_versions', config.maxArtifactVersions],
    <dynamic>[
      'session.preserve_bookmarked_conversations',
      config.preserveBookmarkedConversations,
    ],
    <dynamic>[
      'session.prune_unreferenced_attachments',
      config.pruneUnreferencedAttachments,
    ],
    <dynamic>['session.maintenance_batch_size', config.maintenanceBatchSize],
    <dynamic>[
      'execution.background_python_heap_limit_mb',
      config.backgroundPythonHeapLimitMb,
    ],
  ];
}

List<List<dynamic>> _memoryBudgetKeyValues(MemoryBudgetSettingsPatch patch) {
  final List<List<dynamic>> out = <List<dynamic>>[];
  if (patch.coexistenceMode != null ||
      patch.clearCustomMaxRamBytes ||
      patch.customMaxRamBytes != null) {
    out.add(<dynamic>[
      configPatchWireKey,
      <String, Object?>{
        'kind': 'memory_budget',
        if (patch.coexistenceMode != null)
          'mode': patch.coexistenceMode!.trim(),
        'max_total_bytes': _fieldUpdateJson<int>(
          patch.clearCustomMaxRamBytes,
          patch.customMaxRamBytes,
        ),
      },
    ]);
  }
  if (patch.maxRssGib != null) {
    out.add(<dynamic>['ui.max_rss_gib', patch.maxRssGib]);
  }
  if (patch.vramHeadroomMib != null) {
    out.add(<dynamic>['ui.vram_headroom_mib', patch.vramHeadroomMib]);
  }
  if (patch.classSChunkSize != null) {
    out.add(<dynamic>['ui.class_s_chunk_size', patch.classSChunkSize]);
  }
  return out;
}

/// Converts a [SettingsPatch] into key-value pairs for the web worker `OpfsConfigStore` RPC bridge (`L181.D`).
List<List<dynamic>> settingsPatchToKeyValues(SettingsPatch patch) {
  return switch (patch) {
    ThemeModePatch(:final mode) => _kv('ui.theme_mode', mode.wireName),
    AutoresumePatch(:final policy) =>
      _kv('session.autoresume', policy.wireName),
    TtsResponseModePatch(:final mode) =>
      _kv('voice.tts_response_mode', mode.wireName),
    final DefaultBackendPatch backendPatch =>
      _kv('routing.default', backendPatch.effectiveRoutingTarget),
    RemoteEndpointPatch(:final endpoint) =>
      _kv('backends.remote.0.endpoint', endpoint),
    RemoteDefaultModelPatch(:final model) =>
      _kv('backends.remote.0.default_model', model ?? ''),
    RemoteProviderPatch(:final provider) =>
      _kv('backends.remote.0.provider', provider ?? ''),
    LocalModelPathPatch(:final path) =>
      _kv('backends.local.model_path', path.trim()),
    LocalMaxContextPatch(:final tokens) =>
      _kv('backends.local.max_context', tokens),
    SamplingTemperaturePatch(:final value) =>
      _kv('sampling.temperature', value),
    SamplingTopPPatch(:final value) => _kv('sampling.top_p', value),
    SamplingMaxOutputTokensPatch(:final tokens) =>
      _kv('sampling.max_output_tokens', tokens),
    SamplingSeedPatch(:final seed) => _kv('sampling.seed', seed),
    ActivePresetPatch(:final presetId) =>
      _kv('assistant.active_preset', presetId),
    AllowedModelsPatch(:final models) => _kv('routing.allowed_models', models),
    AllowAgentConfigEditPatch(:final allow) =>
      _kv('tools.allow_agent_config_edit', allow),
    ToolEnabledPatch(:final tool, :final enabled) =>
      _kv('tools.enabled_tools.$tool', enabled),
    McpServerEnabledPatch(:final serverId, :final enabled) =>
      _kv('mcp.servers.$serverId.enabled', enabled),
    ImportMcpJsonPatch(:final json) => _kv('mcp.import_json', json),
    McpServerExposureScopePatch(:final scope) =>
      _kv('mcp.server_exposure_scope', scope.wireValue),
    McpServerAuthTokenPatch(:final token) =>
      _kv('mcp.server_auth_token', token ?? ''),
    OnboardingCompletedPatch(:final completed) =>
      _kv('ui.onboarding_completed', completed),
    MicrophonePermissionPatch(:final granted) =>
      _kv('ui.microphone_permission_granted', granted),
    BackgroundServicePermissionPatch(:final granted) =>
      _kv('ui.background_service_permission_granted', granted),
    RedactSecretsInLogsPatch(:final redact) =>
      _kv('ui.redact_secrets_in_logs', redact),
    SessionEphemeralPatch(:final ephemeral) => _kv(
        AgentConfig.sessionEphemeralExtKey,
        ephemeral ? AgentConfig.sessionEphemeralTrueWire : null,
      ),
    DefaultSessionModePatch(:final mode) =>
      _kv('execution.default_mode', mode.name),
    SettingsLastCategoryPatch(:final category) =>
      _kv('ui.settings.last_category', category.name),
    final TrajectoryMaintenancePatch maint =>
      _trajectoryMaintenanceKeyValues(maint),
    PythonToolsSandboxPatch(:final config) => <List<dynamic>>[
        <dynamic>['tools.python_enable_requests', config.pythonEnableRequests],
        <dynamic>['tools.python_enable_vfs', config.pythonEnableVfs],
        <dynamic>['agent.tool_timeout_secs', config.toolTimeoutSecs],
        for (final MapEntry<String, bool> entry
            in config.pythonEnabledTools.entries)
          <dynamic>['tools.python_enabled_tools.${entry.key}', entry.value],
      ],
    ShellUseInternalShellPatch(:final useInternalShell) =>
      _kv('shell.use_internal_shell', useInternalShell),
    ShellEnabledOnMobilePatch(:final enabled) =>
      _kv('shell.enabled_on_mobile', enabled),
    ShellTermuxBridgeEnabledPatch(:final enabled) =>
      _kv('shell.termux_bridge_enabled', enabled),
    ShellDefaultEnginePatch(:final engine) =>
      _kv('shell.default_engine', engine.trim()),
    ShellCommandPatternsPatch(:final patterns) =>
      _kv('shell.command_patterns', patterns),
    PolicyClassDecisionPatch(:final className, :final decision) =>
      _kv('policy.$className', decision.wireName),
    PolicyToolOverridePatch(:final tool, :final decision) => _kv(
        'policy.tool_overrides.${AgentConfig.canonicalToolKey(tool)}',
        decision.wireName,
      ),
    PolicyAllowlistFilesPatch(:final files) =>
      _kv('filesystem.allowlist.files', files),
    PolicyAllowlistDirectoriesPatch(:final directories) =>
      _kv('filesystem.allowlist.directories', directories),
    SandboxAllowLanPatch(:final allowLan) =>
      _kv('network.allow_lan_access', allowLan),
    final SandboxLimitsPatch limits => _kv(
        configPatchWireKey,
        <String, Object?>{
          'kind': 'sandbox_limits',
          'max_tool_memory_mb': limits.maxToolMemoryMb,
          'max_python_suspensions': limits.maxPythonSuspensions,
          'max_traversal_entries': limits.maxTraversalEntries,
        },
      ),
    final MemoryBudgetSettingsPatch memPatch =>
      _memoryBudgetKeyValues(memPatch),
    OrchestratorSubagentModePatch(:final mode) =>
      _kv(ModelsBackendConstants.orchestratorSubagentModeDotKey, mode.wireName),
    WgpuShaderBoundsPatch(:final policy) =>
      _kv(ModelsBackendConstants.wgpuShaderBoundsDotKey, policy.wireName),
    RawTomlPatch(:final toml) => toml.trim().isEmpty
        ? const <List<dynamic>>[]
        : _kv('raw_toml_override', toml),
  };
}

/// Serializes any structured [SettingsGatewayPatch] into its Rust `flm_config::ConfigPatch` JSON map (`L181.D`).
Map<String, Object?>? structuredConfigPatchJson(
  Object patch, {
  frb_config.ConfigOverviewDto? current,
}) {
  if (patch is LocalModelPathPatch) {
    return <String, Object?>{
      'kind': 'local_model_path',
      'value': patch.path.trim(),
    };
  }
  if (patch is McpServerExposureScopePatch) {
    return <String, Object?>{
      'kind': 'mcp_server_exposure_scope',
      'value': patch.scope.wireValue,
    };
  }
  if (patch is McpServerAuthTokenPatch) {
    final String? clean = patch.token?.trim();
    return <String, Object?>{
      'kind': 'mcp_server_auth_token',
      'value': (clean == null || clean.isEmpty) ? null : clean,
    };
  }
  if (patch is RedactSecretsInLogsPatch) {
    return <String, Object?>{
      'key': 'ui.redact_secrets_in_logs',
      'value': patch.redact,
    };
  }
  if (patch is SessionEphemeralPatch) {
    return <String, Object?>{
      'key': AgentConfig.sessionEphemeralExtKey,
      'value': patch.ephemeral ? AgentConfig.sessionEphemeralTrueWire : null,
    };
  }
  if (patch is ShellEnabledOnMobilePatch) {
    return <String, Object?>{
      'kind': 'shell_enabled_on_mobile',
      'value': patch.enabled,
    };
  }
  if (patch is ShellTermuxBridgeEnabledPatch) {
    return <String, Object?>{
      'kind': 'shell_termux_bridge_enabled',
      'value': patch.enabled,
    };
  }
  if (patch is ShellDefaultEnginePatch) {
    return <String, Object?>{
      'kind': 'shell_default_engine',
      'value': patch.engine.trim(),
    };
  }
  if (patch is MemoryBudgetSettingsPatch) {
    final List<Map<String, Object?>> subpatches = <Map<String, Object?>>[];
    if (patch.coexistenceMode != null ||
        patch.clearCustomMaxRamBytes ||
        patch.customMaxRamBytes != null) {
      subpatches.add(<String, Object?>{
        'kind': 'memory_budget',
        if (patch.coexistenceMode != null)
          'mode': patch.coexistenceMode!.trim(),
        'max_total_bytes': _fieldUpdateJson<int>(
          patch.clearCustomMaxRamBytes,
          patch.customMaxRamBytes,
        ),
      });
    }
    if (patch.maxRssGib != null) {
      subpatches.add(<String, Object?>{
        'key': 'ui.max_rss_gib',
        'value': patch.maxRssGib,
      });
    }
    if (patch.vramHeadroomMib != null) {
      subpatches.add(<String, Object?>{
        'key': 'ui.vram_headroom_mib',
        'value': patch.vramHeadroomMib,
      });
    }
    if (patch.classSChunkSize != null) {
      subpatches.add(<String, Object?>{
        'key': 'ui.class_s_chunk_size',
        'value': patch.classSChunkSize,
      });
    }
    if (subpatches.length == 1) {
      return subpatches.first;
    }
    return <String, Object?>{'kind': 'batch', 'patches': subpatches};
  }
  if (patch is OrchestratorSubagentModePatch) {
    return <String, Object?>{
      'kind': ModelsBackendConstants.orchestratorSubagentModePatchKind,
      'value': patch.mode.wireName,
    };
  }
  if (patch is WgpuShaderBoundsPatch) {
    return <String, Object?>{
      'kind': ModelsBackendConstants.wgpuShaderBoundsPatchKind,
      'value': patch.policy.wireName,
    };
  }
  if (patch is ModelTierSlotActivePatch) {
    final String? rawModel = patch.modelId?.trim();
    return <String, Object?>{
      'kind': 'model_tier_slot_active',
      'slot': patch.slot.trim(),
      'model_id': (rawModel != null && rawModel.isNotEmpty)
          ? _stripCloudPrefix(rawModel)
          : null,
    };
  }
  if (patch is SubagentRoleTierPatch) {
    return <String, Object?>{
      'kind': 'subagent_role_tier',
      'role': patch.role.trim(),
      'slot': patch.slot.trim(),
    };
  }
  if (patch is RemoveRemoteModelPatch) {
    return <String, Object?>{
      'kind': 'remove_remote_catalogue_model',
      'id': _stripCloudPrefix(patch.id),
    };
  }
  if (patch is SchedulingLimitsPatch) {
    return <String, Object?>{
      'kind': 'scheduling_limits',
      'quantum_tokens': patch.quantumTokens,
      'interactive_weight': patch.interactiveWeight,
      'background_weight': patch.backgroundWeight,
      'bulk_weight': patch.bulkWeight,
      'max_concurrent_runs': patch.maxConcurrentRuns,
    };
  }
  if (patch is EngineMoePatch) {
    return <String, Object?>{
      'kind': 'engine_moe',
      'min_k': patch.minK,
      'max_k': patch.maxK,
      'top_p_experts': patch.topPExperts,
      'locality_bias_delta': patch.localityBiasDelta,
      'max_cold_experts_per_layer': patch.maxColdExpertsPerLayer,
      'singleton_miss_weight_floor': patch.singletonMissWeightFloor,
    };
  }
  if (patch is AgentTunablesPatch) {
    return <String, Object?>{
      'kind': 'agent_tunables',
      'max_turn_steps': patch.maxTurnSteps,
      'tool_timeout_secs': patch.toolTimeoutSecs,
      'async_upgrade_threshold_ms': patch.asyncUpgradeThresholdMs,
    };
  }
  if (patch is NotificationSettingsPatch) {
    return <String, Object?>{
      'kind': 'notification_settings',
      'system_notifications': patch.systemNotifications,
      'sound': patch.sound,
      'attention_banner': patch.attentionBanner,
    };
  }
  if (patch is KeybindingsConfigPatch) {
    return <String, Object?>{
      'kind': 'keybindings',
      'vim_mode': patch.vimMode,
      'leader_key': patch.leaderKey.trim(),
    };
  }
  if (patch is HubSettingsPatch) {
    final String? cleanEp = patch.endpoint?.trim();
    return <String, Object?>{
      'kind': 'hub_settings',
      'endpoint': (cleanEp != null && cleanEp.isNotEmpty) ? cleanEp : null,
      'max_parallel_files': patch.maxParallelFiles,
      'token': patch.token?.trim(),
    };
  }
  if (patch is StorageRetentionConfigPatch) {
    return <String, Object?>{
      'kind': 'storage_retention',
      'retention_days':
          (patch.retentionDays != null && patch.retentionDays! > 0)
              ? patch.retentionDays
              : null,
      'snapshot_interval_turns': patch.snapshotIntervalTurns,
    };
  }
  if (patch is SamplingDefaultsPatch) {
    return <String, Object?>{
      'kind': 'sampling_defaults',
      'temperature': patch.temperature,
      'top_p': patch.topP,
      'top_k': patch.topK,
      'max_tokens': patch.maxTokens,
    };
  }
  if (patch is CodeIntelligencePatch) {
    return <String, Object?>{
      'kind': 'code_intelligence',
      if (patch.lspEnabled != null) 'lsp_enabled': patch.lspEnabled,
      if (patch.formatOnSave != null) 'format_on_edit': patch.formatOnSave,
    };
  }
  if (patch is CpuExecutionConfigPatch) {
    return <String, Object?>{
      'kind': 'cpu_execution',
      'threads': _fieldUpdateJson<int>(patch.clearThreads, patch.threads),
      'threads_batch':
          _fieldUpdateJson<int>(patch.clearThreadsBatch, patch.threadsBatch),
      'poll_us': _fieldUpdateJson<int>(patch.clearPollUs, patch.pollUs),
      if (patch.priority != null) 'priority': patch.priority!.wireName,
      if (patch.repack != null) 'repack': patch.repack,
    };
  }
  if (patch is SpeculativeDecodingPatch) {
    return <String, Object?>{
      'kind': 'speculative_decoding',
      if (patch.mode != null) 'mode': patch.mode!.wireName,
      'ngram_static':
          _fieldUpdateJson<String>(patch.clearNgramStatic, patch.ngramStatic),
      'draft_model':
          _fieldUpdateJson<String>(patch.clearDraftModel, patch.draftModel),
      'draft_max': _fieldUpdateJson<int>(patch.clearDraftMax, patch.draftMax),
      'draft_min': _fieldUpdateJson<int>(patch.clearDraftMin, patch.draftMin),
      'draft_p_min':
          _fieldUpdateJson<double>(patch.clearDraftPMin, patch.draftPMin),
    };
  }
  if (patch is TrajectoryMaintenancePatch) {
    return <String, Object?>{
      'kind': 'batch',
      'patches': <Map<String, Object?>>[
        for (final List<dynamic> pair in _trajectoryMaintenanceKeyValues(patch))
          <String, Object?>{
            'key': pair[0] as String,
            'value': pair[1],
          },
      ],
    };
  }
  if (patch is PythonToolsSandboxPatch) {
    final config = patch.config;
    return <String, Object?>{
      'kind': 'batch',
      'patches': <Map<String, Object?>>[
        <String, Object?>{
          'key': 'tools.python_enable_requests',
          'value': config.pythonEnableRequests,
        },
        <String, Object?>{
          'key': 'tools.python_enable_vfs',
          'value': config.pythonEnableVfs,
        },
        <String, Object?>{
          'key': 'agent.tool_timeout_secs',
          'value': config.toolTimeoutSecs,
        },
        for (final MapEntry<String, bool> entry
            in config.pythonEnabledTools.entries)
          <String, Object?>{
            'key': 'tools.python_enabled_tools.${entry.key}',
            'value': entry.value,
          },
      ],
    };
  }
  if (patch is AdaptersAndPlacementPatch) {
    return <String, Object?>{
      'kind': 'placement_and_adapters',
      if (patch.splitMode != null) 'split_mode': patch.splitMode!.wireName,
      'layer_range': patch.clearWorkerLayerRange
          ? const <String, Object?>{'op': 'clear'}
          : (patch.workerLayerRange != null
              ? <String, Object?>{
                  'op': 'set',
                  'value': patch.workerLayerRange!.toDotRange(),
                }
              : const <String, Object?>{'op': 'keep'}),
      if (patch.routingMode != null)
        'routing_mode': patch.routingMode!.wireName,
      if (patch.activationDtype != null)
        'activation_dtype': patch.activationDtype!.wireName,
      if (patch.topology != null) 'topology': patch.topology!.wireName,
      if (patch.clearRemotePeers || patch.remotePeers != null)
        'remote_peers': patch.clearRemotePeers
            ? const <Object?>[]
            : <Map<String, Object?>>[
                for (final PlacementRemotePeerDto peer in patch.remotePeers!)
                  <String, Object?>{
                    'url': peer.url.trim(),
                    'layers': peer.layers.toDotRange(),
                    if (peer.tokenRef != null &&
                        peer.tokenRef!.trim().isNotEmpty)
                      'token_ref': _normalizeSecretRefWire(peer.tokenRef!),
                  },
              ],
      if (patch.clearClusterPeers || patch.clusterPeers != null)
        'cluster_peers': patch.clearClusterPeers
            ? const <Object?>[]
            : <Map<String, Object?>>[
                for (final ClusterPeerEntryDto peer in patch.clusterPeers!)
                  <String, Object?>{
                    'name': peer.slug.trim(),
                    'url': peer.url.trim(),
                    if (peer.tokenRef != null &&
                        peer.tokenRef!.trim().isNotEmpty)
                      'token_ref': _normalizeSecretRefWire(peer.tokenRef!),
                    'roles': <String, Object?>{
                      'request_routing': peer.routing,
                      'layer_range_worker': peer.pipeline,
                      'mcp_tools': peer.mcp,
                    },
                    if (peer.layers != null)
                      'layer_range': peer.layers!.toDotRange(),
                  },
              ],
      if (patch.clearControlVectors || patch.controlVectors != null)
        'control_vectors': patch.clearControlVectors
            ? const <Object?>[]
            : <Map<String, Object?>>[
                for (final ControlVectorEntryDto vec in patch.controlVectors!)
                  <String, Object?>{'path': vec.path, 'scale': vec.scale},
              ],
      'control_vector_layers': patch.clearControlVectorLayers
          ? const <String, Object?>{'op': 'clear'}
          : (patch.controlVectorLayers != null
              ? <String, Object?>{
                  'op': 'set',
                  'value': <int>[
                    patch.controlVectorLayers!.start,
                    patch.controlVectorLayers!.end,
                  ],
                }
              : const <String, Object?>{'op': 'keep'}),
    };
  }
  if (patch is HooksConfigPatch) {
    if (patch.clearHooks &&
        patch.addHook == null &&
        (patch.hooks == null || patch.hooks!.isEmpty)) {
      return const <String, Object?>{'kind': 'clear_hooks'};
    }
    if (patch.addHook != null &&
        !patch.clearHooks &&
        patch.hooks == null &&
        patch.removeHookIndex == null) {
      return <String, Object?>{
        'kind': 'append_hook',
        'event': patch.addHook!.event.wireName,
        'on_error': patch.addHook!.onError.wireName,
        'command': patch.addHook!.command,
      };
    }
    final ConfigInstructionsAndHooksDto baseDto = current != null
        ? ConfigInstructionsAndHooksDto.fromToml(current.tomlText)
        : const ConfigInstructionsAndHooksDto();
    final List<HookConfigDto> nextHooks = patch.toDto(base: baseDto).hooks;
    return <String, Object?>{
      'kind': 'batch',
      'patches': <Map<String, Object?>>[
        const <String, Object?>{'kind': 'clear_hooks'},
        for (final HookConfigDto h in nextHooks)
          <String, Object?>{
            'kind': 'append_hook',
            'event': h.event.wireName,
            'on_error': h.onError.wireName,
            'command': h.command,
          },
      ],
    };
  }
  return null;
}

/// Encodes a structured [SettingsGatewayPatch] as a JSON string for `ConfigPatch::StructuredJson` (`L181.D`).
String encodeStructuredConfigPatchJson(
  Object patch, {
  frb_config.ConfigOverviewDto? current,
}) {
  final Map<String, Object?>? map =
      structuredConfigPatchJson(patch, current: current);
  if (map == null) {
    throw ArgumentError('Unsupported structured patch: ${patch.runtimeType}');
  }
  return jsonEncode(map);
}

/// Converts a tier, scheduling, MoE, or advanced patch into web worker `config_apply_key_values` entries (`L181.D`).
List<List<dynamic>> tierOrAdvancedPatchToWorkerEntries(
  Object patch, {
  frb_config.ConfigOverviewDto? current,
}) {
  if (patch is SettingsPatch) {
    return settingsPatchToKeyValues(patch);
  }
  if (patch is UpsertRemoteModelPatch) {
    final frb_config.ConfigRemoteModelEntryDto entry = patch.entry;
    final String cleanId = _stripCloudPrefix(entry.id);
    return _kv('model_tiers.upsert_remote_model', <String, Object?>{
      'id': cleanId,
      'display_name': entry.displayName.trim().isNotEmpty
          ? entry.displayName.trim()
          : cleanId,
      'preset': entry.preset,
      'endpoint_url': entry.endpointUrl,
      'remote_model_id': entry.remoteModelId.trim(),
      if (entry.contextWindow != null && entry.contextWindow! > 0)
        'context_window': entry.contextWindow,
      if (entry.supportsVision != null) 'supports_vision': entry.supportsVision,
      if (entry.supportsAudio != null) 'supports_audio': entry.supportsAudio,
      if (entry.supportsVideo != null) 'supports_video': entry.supportsVideo,
      if (entry.supportsTools != null) 'supports_tools': entry.supportsTools,
      if (entry.supportsThinking != null)
        'supports_thinking': entry.supportsThinking,
      'candidate_tiers': entry.candidateTiers,
      'use_case_tags': entry.useCaseTags,
    });
  }
  final Map<String, Object?>? jsonMap =
      structuredConfigPatchJson(patch, current: current);
  if (jsonMap != null) {
    return _kv(configPatchWireKey, jsonMap);
  }
  return const <List<dynamic>>[];
}

/// Validates [patch] via [SettingsGatewayPatch.validate] with strong static typing (`L181.D`).
void validateDynamicConfigPatch(Object patch) {
  if (patch is SettingsGatewayPatch) {
    patch.validate();
  }
}

/// Applies a typed [SettingsGatewayPatch] to `current.tomlText` for in-memory/test projections (`L181.D`).
String? tryApplyDynamicPatchToToml(
  Object patch,
  frb_config.ConfigOverviewDto current,
) {
  validateDynamicConfigPatch(patch);
  if (patch is SchedulingLimitsPatch) {
    return patch.toDto().applyToTomlText(current.tomlText);
  }
  if (patch is EngineMoePatch) {
    return patch.toDto().applyToTomlText(current.tomlText);
  }
  if (patch is AgentTunablesPatch) {
    return patch.toDto().applyToTomlText(current.tomlText);
  }
  if (patch is NotificationSettingsPatch) {
    return patch.toDto().applyToTomlText(current.tomlText);
  }
  if (patch is KeybindingsConfigPatch) {
    return patch.toDto().applyToTomlText(current.tomlText);
  }
  if (patch is CodeIntelligencePatch) {
    return patch.applyToTomlText(current.tomlText);
  }
  if (patch is CpuExecutionConfigPatch) {
    return patch.applyToTomlText(current.tomlText);
  }
  if (patch is SpeculativeDecodingPatch) {
    return patch.applyToTomlText(current.tomlText);
  }
  if (patch is AdaptersAndPlacementPatch) {
    return patch.applyToTomlText(current.tomlText);
  }
  if (patch is HubSettingsPatch) {
    return patch
        .toDto(base: current.hub)
        .applyToTomlText(current.tomlText, token: patch.token);
  }
  if (patch is StorageRetentionConfigPatch) {
    return ConfigStorageSectionDto.applyToToml(
      current.tomlText,
      retentionDays: patch.retentionDays,
      snapshotIntervalTurns: patch.snapshotIntervalTurns,
    );
  }
  if (patch is SamplingDefaultsPatch) {
    return patch
        .toDto(base: current.samplingDefaults)
        .applyToTomlText(current.tomlText);
  }
  if (patch is HooksConfigPatch) {
    return patch.applyToTomlText(current.tomlText);
  }
  return null;
}

/// Strongly-typed `[lsp]` and `[formatters]` configuration patch factory (`L151.A.2`).
abstract final class SettingsCodeIntelligencePatch {
  static CodeIntelligencePatch codeIntelligence({
    bool? lspEnabled,
    bool? formatOnSave,
  }) =>
      CodeIntelligencePatch(
        lspEnabled: lspEnabled,
        formatOnSave: formatOnSave,
      );

  static CodeIntelligencePatch formatOnSave(bool enabled) =>
      CodeIntelligencePatch(formatOnSave: enabled);

  static CodeIntelligencePatch lspEnabled(bool enabled) =>
      CodeIntelligencePatch(lspEnabled: enabled);
}

/// Strongly-typed `[cpu]` configuration patch factory (`L151.B.1`).
abstract final class SettingsCpuExecutionPatch {
  static CpuExecutionConfigPatch cpu({
    int? threads,
    bool clearThreads = false,
    int? threadsBatch,
    bool clearThreadsBatch = false,
    int? pollUs,
    bool clearPollUs = false,
    CpuPriorityUi? priority,
    bool? repack,
  }) =>
      CpuExecutionConfigPatch(
        threads: threads,
        clearThreads: clearThreads,
        threadsBatch: threadsBatch,
        clearThreadsBatch: clearThreadsBatch,
        pollUs: pollUs,
        clearPollUs: clearPollUs,
        priority: priority,
        repack: repack,
      );

  static CpuExecutionConfigPatch decodeThreads(int? threads) =>
      CpuExecutionConfigPatch(
        threads: threads,
        clearThreads: threads == null,
      );

  static CpuExecutionConfigPatch batchThreads(int? threadsBatch) =>
      CpuExecutionConfigPatch(
        threadsBatch: threadsBatch,
        clearThreadsBatch: threadsBatch == null,
      );

  static CpuExecutionConfigPatch priority(CpuPriorityUi priority) =>
      CpuExecutionConfigPatch(priority: priority);

  static CpuExecutionConfigPatch repack(bool repack) =>
      CpuExecutionConfigPatch(repack: repack);
}

/// Strongly-typed `[speculative]` configuration patch factory (`L151.B.2`).
abstract final class SettingsSpeculativePatch {
  static SpeculativeDecodingPatch speculative({
    SpeculativeModeUi? mode,
    String? ngramStatic,
    bool clearNgramStatic = false,
    String? draftModel,
    bool clearDraftModel = false,
    int? draftMax,
    bool clearDraftMax = false,
    int? draftMin,
    bool clearDraftMin = false,
    double? draftPMin,
    bool clearDraftPMin = false,
  }) =>
      SpeculativeDecodingPatch(
        mode: mode,
        ngramStatic: ngramStatic,
        clearNgramStatic: clearNgramStatic,
        draftModel: draftModel,
        clearDraftModel: clearDraftModel,
        draftMax: draftMax,
        clearDraftMax: clearDraftMax,
        draftMin: draftMin,
        clearDraftMin: clearDraftMin,
        draftPMin: draftPMin,
        clearDraftPMin: clearDraftPMin,
      );

  static SpeculativeDecodingPatch mode(SpeculativeModeUi mode) =>
      SpeculativeDecodingPatch(mode: mode);

  static SpeculativeDecodingPatch disabled() => SpeculativeDecodingPatch(
        mode: SpeculativeModeUi.disabled,
        clearNgramStatic: true,
        clearDraftModel: true,
      );

  static SpeculativeDecodingPatch ngramStatic(String path) =>
      SpeculativeDecodingPatch(
        mode: SpeculativeModeUi.ngramStatic,
        ngramStatic: path,
        clearDraftModel: true,
      );

  static SpeculativeDecodingPatch draftModel(String modelId) =>
      SpeculativeDecodingPatch(
        mode: SpeculativeModeUi.draftModel,
        draftModel: modelId,
        clearNgramStatic: true,
      );
}

/// Strongly-typed `[adapters]`, `[engine.placement]`, and `[placement]` patch factory (`L151.B.3`).
abstract final class SettingsAdaptersAndPlacementPatch {
  static AdaptersAndPlacementPatch splitMode(SplitModeUi mode) =>
      AdaptersAndPlacementPatch(splitMode: mode);

  static AdaptersAndPlacementPatch workerLayerRange(LayerRangeDto range) =>
      AdaptersAndPlacementPatch(workerLayerRange: range);

  static AdaptersAndPlacementPatch clearWorkerLayerRange() =>
      AdaptersAndPlacementPatch(clearWorkerLayerRange: true);

  static AdaptersAndPlacementPatch controlVectors(
    List<ControlVectorEntryDto> vectors,
  ) =>
      AdaptersAndPlacementPatch(controlVectors: vectors);

  static AdaptersAndPlacementPatch clearControlVectors() =>
      AdaptersAndPlacementPatch(clearControlVectors: true);

  static AdaptersAndPlacementPatch controlVectorLayers(LayerRangeDto range) =>
      AdaptersAndPlacementPatch(controlVectorLayers: range);

  static AdaptersAndPlacementPatch clearControlVectorLayers() =>
      AdaptersAndPlacementPatch(clearControlVectorLayers: true);

  static AdaptersAndPlacementPatch remotePeers(
    List<PlacementRemotePeerDto> peers,
  ) =>
      AdaptersAndPlacementPatch(remotePeers: peers);

  static AdaptersAndPlacementPatch clearRemotePeers() =>
      AdaptersAndPlacementPatch(clearRemotePeers: true);
}

/// Strongly-typed `[[hooks]]` configuration patch factory (`L151.B.4`).
abstract final class SettingsHooksPatch {
  static HooksConfigPatch add(HookConfigDto hook) =>
      HooksConfigPatch(addHook: hook);

  static HooksConfigPatch remove(int index) =>
      HooksConfigPatch(removeHookIndex: index);

  static HooksConfigPatch clear() => HooksConfigPatch(clearHooks: true);

  static HooksConfigPatch replaceAll(List<HookConfigDto> hooks) =>
      HooksConfigPatch(hooks: hooks);
}
