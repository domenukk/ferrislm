import '../../../core/constants/models_backend_constants.dart';
import '../../../rust/api/config.dart' as frb_config;
import 'toml_config_mutator.dart';

/// Pure helpers overlaying canonical Rust `FlmConfig` snake_case JSON (`OpfsConfigStore`
/// `ConfigSnapshotReady`) onto [frb_config.ConfigOverviewDto] (`L181.D`).
abstract final class FlmConfigJsonOverlay {
  static const List<String> _policyClasses = <String>[
    'pure',
    'read_local',
    'write_local',
    'network',
    'dangerous',
  ];

  static Map<String, dynamic>? _subMap(Map<String, dynamic> map, String key) {
    final Object? raw = map[key];
    return raw is Map<String, dynamic> ? raw : null;
  }

  static int? _intField(Map<String, dynamic>? map, String key) {
    if (map == null) return null;
    final Object? raw = map[key];
    if (raw is num && raw.isFinite) return raw.toInt();
    return null;
  }

  static double? _doubleField(Map<String, dynamic>? map, String key) {
    if (map == null) return null;
    final Object? raw = map[key];
    if (raw is num && raw.isFinite) return raw.toDouble();
    return null;
  }

  static frb_config.ConfigSessionMode? parseSessionMode(String? raw) {
    if (raw == null) return null;
    return switch (raw.trim()) {
      'standard' => frb_config.ConfigSessionMode.standard,
      'anonymous' => frb_config.ConfigSessionMode.anonymous,
      'yolo' => frb_config.ConfigSessionMode.yolo,
      'planReadOnly' ||
      'plan_read_only' =>
        frb_config.ConfigSessionMode.planReadOnly,
      _ => null,
    };
  }

  static List<frb_config.ConfigExtEntryDto>? extractExtEntries(
    Map<String, dynamic> map,
  ) {
    final Object? rawList = map['extEntries'];
    if (rawList is List<dynamic>) {
      final List<frb_config.ConfigExtEntryDto> out =
          <frb_config.ConfigExtEntryDto>[];
      for (final Object? item in rawList) {
        if (item is Map<String, dynamic> &&
            item['key'] is String &&
            item['valueDisplay'] is String) {
          out.add(
            frb_config.ConfigExtEntryDto(
              key: item['key'] as String,
              valueDisplay: item['valueDisplay'] as String,
              isDeclared: item['isDeclared'] != false,
            ),
          );
        }
      }
      return out;
    }
    final Map<String, dynamic>? extSection = _subMap(map, 'ext');
    if (extSection == null) return null;
    return <frb_config.ConfigExtEntryDto>[
      for (final MapEntry<String, dynamic> entry in extSection.entries)
        frb_config.ConfigExtEntryDto(
          key: entry.key,
          valueDisplay: '${entry.value}',
          isDeclared: true,
        ),
    ];
  }

  static List<frb_config.ConfigRemoteModelEntryDto>?
      extractSnakeCaseRemoteModels(Map<String, dynamic> map) {
    final Map<String, dynamic>? tiers = _subMap(map, 'model_tiers');
    final Object? rawList = tiers?['remote_models'];
    if (rawList is! List<dynamic>) return null;
    final List<frb_config.ConfigRemoteModelEntryDto> out =
        <frb_config.ConfigRemoteModelEntryDto>[];
    for (final Object? item in rawList) {
      if (item is! Map<String, dynamic> || item['id'] is! String) continue;
      final String id = (item['id'] as String).trim();
      if (id.isEmpty) continue;
      final String rawName = item['display_name'] is String
          ? (item['display_name'] as String).trim()
          : '';
      final int? ctxWindow = _intField(item, 'context_window');
      out.add(
        frb_config.ConfigRemoteModelEntryDto(
          id: id,
          displayName: rawName.isNotEmpty ? rawName : id,
          preset:
              item['preset'] is String ? item['preset'] as String : 'custom',
          endpointUrl: item['endpoint_url'] is String
              ? item['endpoint_url'] as String
              : '',
          remoteModelId: item['remote_model_id'] is String
              ? item['remote_model_id'] as String
              : '',
          hasApiKey: item['api_key'] is String || item['api_key_ref'] is String,
          contextWindow:
              (ctxWindow != null && ctxWindow > 0) ? ctxWindow : null,
          supportsVision: item['supports_vision'] is bool
              ? item['supports_vision'] as bool
              : null,
          supportsAudio: item['supports_audio'] is bool
              ? item['supports_audio'] as bool
              : null,
          supportsVideo: item['supports_video'] is bool
              ? item['supports_video'] as bool
              : null,
          supportsTools: item['supports_tools'] is bool
              ? item['supports_tools'] as bool
              : null,
          supportsThinking: item['supports_thinking'] is bool
              ? item['supports_thinking'] as bool
              : null,
          candidateTiers: item['candidate_tiers'] is List<dynamic>
              ? (item['candidate_tiers'] as List<dynamic>)
                  .whereType<String>()
                  .toList(growable: false)
              : const <String>[],
          useCaseTags: item['use_case_tags'] is List<dynamic>
              ? (item['use_case_tags'] as List<dynamic>)
                  .whereType<String>()
                  .toList(growable: false)
              : const <String>[],
        ),
      );
    }
    return out;
  }

  static List<frb_config.ConfigActiveTierEntryDto>? extractSnakeCaseActiveTiers(
      Map<String, dynamic> map) {
    final Map<String, dynamic>? tiers = _subMap(map, 'model_tiers');
    final Map<String, dynamic>? active =
        tiers != null ? _subMap(tiers, 'active') : null;
    if (active == null) return null;
    final List<frb_config.ConfigActiveTierEntryDto> out =
        <frb_config.ConfigActiveTierEntryDto>[];
    for (final MapEntry<String, dynamic> entry in active.entries) {
      final String slot = entry.key.trim();
      if (slot.isEmpty) continue;
      final String? modelId =
          (entry.value is String && (entry.value as String).trim().isNotEmpty)
              ? (entry.value as String).trim()
              : null;
      out.add(
        frb_config.ConfigActiveTierEntryDto(slot: slot, modelId: modelId),
      );
    }
    return out;
  }

  static List<frb_config.ConfigSubagentRoleTierDto>?
      extractSnakeCaseSubagentRoleTiers(Map<String, dynamic> map) {
    final Map<String, dynamic>? tiers = _subMap(map, 'model_tiers');
    final Map<String, dynamic>? roles =
        tiers != null ? _subMap(tiers, 'subagent_role_tiers') : null;
    if (roles == null) return null;
    return <frb_config.ConfigSubagentRoleTierDto>[
      for (final MapEntry<String, dynamic> entry in roles.entries)
        if (entry.key.trim().isNotEmpty &&
            entry.value is String &&
            (entry.value as String).trim().isNotEmpty)
          frb_config.ConfigSubagentRoleTierDto(
            role: entry.key.trim(),
            slot: (entry.value as String).trim(),
          ),
    ];
  }

  static frb_config.ConfigOverviewDto applyFlmSections(
    frb_config.ConfigOverviewDto dto,
    Map<String, dynamic> map,
  ) {
    final Map<String, dynamic>? extSection = _subMap(map, 'ext');
    final Map<String, dynamic>? executionSection = _subMap(map, 'execution');
    final Map<String, dynamic>? voiceSection = _subMap(map, 'voice');
    final Map<String, dynamic>? backendsSection = _subMap(map, 'backends');
    final Map<String, dynamic>? localBackend =
        backendsSection != null ? _subMap(backendsSection, 'local') : null;
    final Object? remoteListRaw = backendsSection?['remote'];
    final Map<String, dynamic>? remote0 = (remoteListRaw is List<dynamic> &&
            remoteListRaw.isNotEmpty &&
            remoteListRaw.first is Map<String, dynamic>)
        ? remoteListRaw.first as Map<String, dynamic>
        : null;
    final Map<String, dynamic>? samplingSection = _subMap(map, 'sampling');
    final Map<String, dynamic>? sessionSection = _subMap(map, 'session');
    final Map<String, dynamic>? toolsSection = _subMap(map, 'tools');
    final Map<String, dynamic>? shellSection = _subMap(map, 'shell');
    final Map<String, dynamic>? policySection = _subMap(map, 'policy');
    final Map<String, dynamic>? fsSection = _subMap(map, 'filesystem');
    final Map<String, dynamic>? allowlistSection =
        fsSection != null ? _subMap(fsSection, 'allowlist') : null;
    final Map<String, dynamic>? networkSection = _subMap(map, 'network');
    final Map<String, dynamic>? schedulingSection = _subMap(map, 'scheduling');
    final Map<String, dynamic>? modelTiersSection =
        _subMap(map, ModelsBackendConstants.modelTiersTomlSection);
    final Map<String, dynamic>? engineSection =
        _subMap(map, ModelsBackendConstants.engineTomlSection);
    final Map<String, dynamic>? moeSection =
        engineSection != null ? _subMap(engineSection, 'moe') : null;
    final Map<String, dynamic>? agentSection = _subMap(map, 'agent');
    final Map<String, dynamic>? mcpSection = _subMap(map, 'mcp');
    final Map<String, dynamic>? mcpServersMap =
        mcpSection != null ? _subMap(mcpSection, 'servers') : null;

    final frb_config.ConfigPolicySectionDto? nextPolicy =
        (policySection != null || allowlistSection != null)
            ? frb_config.ConfigPolicySectionDto(
                classDecisions: policySection != null
                    ? <frb_config.ConfigPolicyDecisionEntryDto>[
                        for (final String cls in _policyClasses)
                          if (policySection[cls] is String)
                            frb_config.ConfigPolicyDecisionEntryDto(
                              key: cls,
                              decision: policySection[cls] as String,
                            ),
                      ]
                    : dto.policy.classDecisions,
                toolOverrides:
                    policySection?['tool_overrides'] is Map<String, dynamic>
                        ? <frb_config.ConfigPolicyDecisionEntryDto>[
                            for (final MapEntry<String, dynamic> e
                                in (policySection!['tool_overrides']
                                        as Map<String, dynamic>)
                                    .entries)
                              if (e.value is String)
                                frb_config.ConfigPolicyDecisionEntryDto(
                                  key: e.key,
                                  decision: e.value as String,
                                ),
                          ]
                        : dto.policy.toolOverrides,
                allowlistFiles: allowlistSection?['files'] is List<dynamic>
                    ? (allowlistSection!['files'] as List<dynamic>)
                        .whereType<String>()
                        .toList(growable: false)
                    : dto.policy.allowlistFiles,
                allowlistDirectories:
                    allowlistSection?['directories'] is List<dynamic>
                        ? (allowlistSection!['directories'] as List<dynamic>)
                            .whereType<String>()
                            .toList(growable: false)
                        : dto.policy.allowlistDirectories,
              )
            : null;

    final frb_config.ConfigSandboxSectionDto? nextSandbox =
        (policySection != null || networkSection != null)
            ? frb_config.ConfigSandboxSectionDto(
                allowLan: networkSection?['allow_lan_access'] is bool
                    ? networkSection!['allow_lan_access'] as bool
                    : dto.sandbox.allowLan,
                maxToolMemoryMb: BigInt.from(
                  _intField(policySection, 'max_tool_memory_mb') ??
                      dto.sandbox.maxToolMemoryMb.toInt(),
                ),
                maxPythonSuspensions: BigInt.from(
                  _intField(policySection, 'max_python_suspensions') ??
                      dto.sandbox.maxPythonSuspensions.toInt(),
                ),
                maxTraversalEntries: BigInt.from(
                  _intField(policySection, 'max_traversal_entries') ??
                      dto.sandbox.maxTraversalEntries.toInt(),
                ),
              )
            : null;

    final frb_config.ConfigTrajectoryMaintenanceDto? nextMaint =
        sessionSection != null
            ? frb_config.ConfigTrajectoryMaintenanceDto(
                compressAfterDays: _intField(
                      sessionSection,
                      'compress_after_days',
                    ) ??
                    dto.trajectoryMaintenance.compressAfterDays,
                compressionMode: sessionSection['compression_mode'] is String
                    ? sessionSection['compression_mode'] as String
                    : dto.trajectoryMaintenance.compressionMode,
                retentionDays: _intField(sessionSection, 'retention_days') ??
                    dto.trajectoryMaintenance.retentionDays,
                maxRetainedConversations: _intField(
                      sessionSection,
                      'max_retained_conversations',
                    ) ??
                    dto.trajectoryMaintenance.maxRetainedConversations,
                artifactCleanupPolicy:
                    sessionSection['artifact_cleanup_policy'] is String
                        ? sessionSection['artifact_cleanup_policy'] as String
                        : dto.trajectoryMaintenance.artifactCleanupPolicy,
                artifactRetentionDays: _intField(
                      sessionSection,
                      'artifact_retention_days',
                    ) ??
                    dto.trajectoryMaintenance.artifactRetentionDays,
                maxArtifactVersions: _intField(
                      sessionSection,
                      'max_artifact_versions',
                    ) ??
                    dto.trajectoryMaintenance.maxArtifactVersions,
                pruneUnreferencedAttachments:
                    sessionSection['prune_unreferenced_attachments'] is bool
                        ? sessionSection['prune_unreferenced_attachments']
                            as bool
                        : dto
                            .trajectoryMaintenance.pruneUnreferencedAttachments,
                preserveBookmarkedConversations:
                    sessionSection['preserve_bookmarked_conversations'] is bool
                        ? sessionSection['preserve_bookmarked_conversations']
                            as bool
                        : dto.trajectoryMaintenance
                            .preserveBookmarkedConversations,
                maintenanceBatchSize: BigInt.from(
                  _intField(sessionSection, 'maintenance_batch_size') ??
                      dto.trajectoryMaintenance.maintenanceBatchSize.toInt(),
                ),
              )
            : null;

    final frb_config.ConfigPythonSandboxDto? nextPySandbox =
        toolsSection != null
            ? frb_config.ConfigPythonSandboxDto(
                pythonEnableRequests:
                    toolsSection['python_enable_requests'] is bool
                        ? toolsSection['python_enable_requests'] as bool
                        : dto.pythonSandbox.pythonEnableRequests,
                pythonEnableVfs: toolsSection['python_enable_vfs'] is bool
                    ? toolsSection['python_enable_vfs'] as bool
                    : dto.pythonSandbox.pythonEnableVfs,
                pythonEnabledTools:
                    toolsSection['python_enabled_tools'] is Map<String, dynamic>
                        ? <frb_config.ConfigToolEntryDto>[
                            for (final MapEntry<String, dynamic> e
                                in (toolsSection['python_enabled_tools']
                                        as Map<String, dynamic>)
                                    .entries)
                              if (e.value is bool)
                                frb_config.ConfigToolEntryDto(
                                  name: e.key,
                                  enabled: e.value as bool,
                                ),
                          ]
                        : dto.pythonSandbox.pythonEnabledTools,
              )
            : null;

    final frb_config.ConfigSchedulingSectionDto? nextScheduling =
        schedulingSection != null
            ? frb_config.ConfigSchedulingSectionDto(
                quantumTokens: BigInt.from(
                  _intField(schedulingSection, 'quantum_tokens') ??
                      dto.scheduling.quantumTokens.toInt(),
                ),
                interactiveWeight: _intField(
                      schedulingSection,
                      'interactive_weight',
                    ) ??
                    dto.scheduling.interactiveWeight,
                backgroundWeight: _intField(
                      schedulingSection,
                      'background_weight',
                    ) ??
                    dto.scheduling.backgroundWeight,
                bulkWeight: _intField(schedulingSection, 'bulk_weight') ??
                    dto.scheduling.bulkWeight,
                maxConcurrentRuns: schedulingSection
                        .containsKey('max_concurrent_runs')
                    ? (_intField(schedulingSection, 'max_concurrent_runs') !=
                            null
                        ? BigInt.from(
                            _intField(
                              schedulingSection,
                              'max_concurrent_runs',
                            )!,
                          )
                        : null)
                    : dto.scheduling.maxConcurrentRuns,
              )
            : null;

    final frb_config.ConfigEngineMoeDto? nextMoe = moeSection != null
        ? frb_config.ConfigEngineMoeDto(
            minK: BigInt.from(
              _intField(moeSection, 'min_k') ?? dto.engineMoe.minK.toInt(),
            ),
            maxK: BigInt.from(
              _intField(moeSection, 'max_k') ?? dto.engineMoe.maxK.toInt(),
            ),
            topPExperts: moeSection.containsKey('top_p_experts')
                ? _doubleField(moeSection, 'top_p_experts')
                : dto.engineMoe.topPExperts,
            localityBiasDelta: _doubleField(
                  moeSection,
                  'locality_bias_delta',
                ) ??
                dto.engineMoe.localityBiasDelta,
            maxColdExpertsPerLayer: BigInt.from(
              _intField(moeSection, 'max_cold_experts_per_layer') ??
                  dto.engineMoe.maxColdExpertsPerLayer.toInt(),
            ),
            singletonMissWeightFloor: _doubleField(
                  moeSection,
                  'singleton_miss_weight_floor',
                ) ??
                dto.engineMoe.singletonMissWeightFloor,
          )
        : null;

    final frb_config.ConfigAgentTunablesDto? nextAgent = agentSection != null
        ? frb_config.ConfigAgentTunablesDto(
            maxTurnSteps: BigInt.from(
              _intField(agentSection, 'max_turn_steps') ??
                  dto.agentTunables.maxTurnSteps.toInt(),
            ),
            toolTimeoutSecs: BigInt.from(
              _intField(agentSection, 'tool_timeout_secs') ??
                  dto.agentTunables.toolTimeoutSecs.toInt(),
            ),
            asyncUpgradeThresholdMs: BigInt.from(
              _intField(agentSection, 'async_upgrade_threshold_ms') ??
                  dto.agentTunables.asyncUpgradeThresholdMs.toInt(),
            ),
          )
        : null;

    final List<frb_config.ConfigMcpServerEntryDto>? nextMcpServers =
        mcpServersMap != null
            ? <frb_config.ConfigMcpServerEntryDto>[
                for (final MapEntry<String, dynamic> e in mcpServersMap.entries)
                  if (e.value is Map<String, dynamic>)
                    frb_config.ConfigMcpServerEntryDto(
                      id: e.key,
                      enabled:
                          (e.value as Map<String, dynamic>)['enabled'] != false,
                      transportSummary: (e.value as Map<String, dynamic>)['url']
                              is String
                          ? 'http: ${(e.value as Map<String, dynamic>)['url']}'
                          : 'stdio: ${(e.value as Map<String, dynamic>)['command'] ?? ''}',
                    ),
              ]
            : null;

    final bool hasSamplingSeedKey =
        samplingSection != null && samplingSection.containsKey('seed');
    final int? samplingSeedInt = _intField(samplingSection, 'seed');

    final frb_config.ConfigShellSectionDto? nextShell = shellSection != null
        ? frb_config.ConfigShellSectionDto(
            useInternalShell: shellSection['use_internal_shell'] is bool
                ? shellSection['use_internal_shell'] as bool
                : dto.shell.useInternalShell,
            compiledWithInternalShell: dto.shell.compiledWithInternalShell,
            fullShell: shellSection['full_shell'] is bool
                ? shellSection['full_shell'] as bool
                : dto.shell.fullShell,
            timeoutSecs: dto.shell.timeoutSecs,
            maxOutputBytes: dto.shell.maxOutputBytes,
            allowedCommands: shellSection['command_patterns'] is List<dynamic>
                ? (shellSection['command_patterns'] as List<dynamic>)
                    .whereType<String>()
                    .toList(growable: false)
                : dto.shell.allowedCommands,
            deniedCommands: dto.shell.deniedCommands,
          )
        : null;

    final String? remoteEp =
        remote0?['endpoint'] is String ? remote0!['endpoint'] as String : null;
    final bool hasRemoteDefaultModel =
        remote0 != null && remote0.containsKey('default_model');
    final String? remoteDefModel = remote0?['default_model'] is String
        ? remote0!['default_model'] as String
        : null;
    final bool hasRemoteProvider =
        remote0 != null && remote0.containsKey('provider');
    final String? remoteProv =
        remote0?['provider'] is String ? remote0!['provider'] as String : null;

    return TomlConfigMutator.copyDto(
      dto,
      themeMode: extSection?['ui.theme_mode'] is String
          ? extSection!['ui.theme_mode'] as String
          : null,
      onboardingCompleted: extSection?['ui.onboarding_completed'] is bool
          ? extSection!['ui.onboarding_completed'] as bool
          : null,
      settingsLastCategory: extSection?['ui.settings.last_category'] is String
          ? extSection!['ui.settings.last_category'] as String
          : null,
      workbenchLeftRailWidthPx:
          _intField(extSection, 'ui.workbench.left_rail_width_px'),
      defaultSessionMode:
          parseSessionMode(executionSection?['default_mode'] as String?),
      ttsResponseMode: voiceSection?['tts_response_mode'] is String
          ? voiceSection!['tts_response_mode'] as String
          : null,
      remoteEndpoint: remoteEp,
      remoteResolvedEndpoint: remoteEp,
      remoteDefaultModel: remoteDefModel,
      clearRemoteDefaultModel: hasRemoteDefaultModel &&
          (remoteDefModel == null || remoteDefModel.isEmpty),
      remoteProvider: remoteProv,
      clearRemoteProvider:
          hasRemoteProvider && (remoteProv == null || remoteProv.isEmpty),
      maxContextLength: _intField(localBackend, 'max_context'),
      autoresumePolicy: sessionSection?['autoresume'] is String
          ? sessionSection!['autoresume'] as String
          : null,
      seed: samplingSeedInt != null ? BigInt.from(samplingSeedInt) : null,
      clearSeed: hasSamplingSeedKey && samplingSeedInt == null,
      activePreset: extSection?['assistant.active_preset'] is String
          ? extSection!['assistant.active_preset'] as String
          : null,
      microphonePermissionGranted:
          extSection?['ui.microphone_permission_granted'] is bool
              ? extSection!['ui.microphone_permission_granted'] as bool
              : null,
      backgroundServicePermissionGranted:
          extSection?['ui.background_service_permission_granted'] is bool
              ? extSection!['ui.background_service_permission_granted'] as bool
              : null,
      extEntries: extractExtEntries(map),
      remoteModels: extractSnakeCaseRemoteModels(map),
      activeModelTiers: extractSnakeCaseActiveTiers(map),
      subagentRoleTiers: extractSnakeCaseSubagentRoleTiers(map),
      orchestratorSubagentMode: modelTiersSection?[
              ModelsBackendConstants.orchestratorSubagentModeTomlKey] is String
          ? modelTiersSection![
              ModelsBackendConstants.orchestratorSubagentModeTomlKey] as String
          : null,
      mcpServers: nextMcpServers,
      shell: nextShell,
      policy: nextPolicy,
      sandbox: nextSandbox,
      trajectoryMaintenance: nextMaint,
      pythonSandbox: nextPySandbox,
      scheduling: nextScheduling,
      wgpuShaderBounds:
          engineSection?[ModelsBackendConstants.wgpuShaderBoundsTomlKey]
                  is String
              ? engineSection![ModelsBackendConstants.wgpuShaderBoundsTomlKey]
                  as String
              : null,
      engineMoe: nextMoe,
      agentTunables: nextAgent,
    );
  }
}
