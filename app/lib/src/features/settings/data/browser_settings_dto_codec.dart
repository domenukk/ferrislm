import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart'
    show PlatformInt64, PlatformInt64Util;

import '../../../core/constants/models_backend_constants.dart';
import '../../../rust/api/config.dart' as frb_config;
import 'toml_config_mutator_helpers.dart';

/// Lossless JSON codec for persisting every structured section and full `tomlText`
/// of [frb_config.ConfigOverviewDto] across browser reloads (`L181.D`).
abstract final class BrowserSettingsDtoCodec {
  /// Encodes all persisted fields and sections of [dto] into a JSON-serializable map.
  static Map<String, dynamic> encodeDto(
    frb_config.ConfigOverviewDto dto, {
    bool Function(String canonicalRemoteId, bool currentHasApiKey)?
        resolveRemoteHasApiKey,
  }) {
    return <String, dynamic>{
      'tomlText': dto.tomlText,
      'mcpJsonText': dto.mcpJsonText,
      'themeMode': dto.themeMode,
      'onboardingCompleted': dto.onboardingCompleted,
      'settingsLastCategory': dto.settingsLastCategory,
      'workbenchLeftRailWidth': dto.workbenchLeftRailWidth?.toInt(),
      'defaultSessionMode': dto.defaultSessionMode.name,
      'ttsResponseMode': dto.ttsResponseMode,
      'defaultBackend': dto.defaultBackend,
      'remoteEndpoint': dto.remoteEndpoint,
      'remoteDefaultModel': dto.remoteDefaultModel,
      'remoteProvider': dto.remoteProvider,
      'remoteResolvedEndpoint': dto.remoteResolvedEndpoint,
      'remoteModels': <Map<String, dynamic>>[
        for (final frb_config.ConfigRemoteModelEntryDto entry
            in dto.remoteModels)
          <String, dynamic>{
            'id': entry.id,
            'displayName': entry.displayName,
            'preset': entry.preset,
            'endpointUrl': entry.endpointUrl,
            'remoteModelId': entry.remoteModelId,
            'hasApiKey': resolveRemoteHasApiKey != null
                ? resolveRemoteHasApiKey(entry.id, entry.hasApiKey)
                : entry.hasApiKey,
            'contextWindow': entry.contextWindow,
            'supportsVision': entry.supportsVision,
            'supportsAudio': entry.supportsAudio,
            'supportsVideo': entry.supportsVideo,
            'supportsTools': entry.supportsTools,
            'supportsThinking': entry.supportsThinking,
            'candidateTiers': entry.candidateTiers,
            'useCaseTags': entry.useCaseTags,
          },
      ],
      'activeModelTiers': <Map<String, dynamic>>[
        for (final frb_config.ConfigActiveTierEntryDto entry
            in dto.activeModelTiers)
          <String, dynamic>{
            'slot': entry.slot,
            'modelId': entry.modelId,
          },
      ],
      'subagentRoleTiers': <Map<String, dynamic>>[
        for (final frb_config.ConfigSubagentRoleTierDto entry
            in dto.subagentRoleTiers)
          <String, dynamic>{
            'role': entry.role,
            'slot': entry.slot,
          },
      ],
      ModelsBackendConstants.orchestratorSubagentModeJsonKey:
          dto.orchestratorSubagentMode,
      'maxContextLength': dto.maxContextLength,
      'allowedModels': dto.allowedModels,
      'allowAgentConfigEdit': dto.allowAgentConfigEdit,
      'enabledTools': <String, bool>{
        for (final frb_config.ConfigToolEntryDto entry in dto.enabledTools)
          entry.name: entry.enabled,
      },
      'mcpServers': <Map<String, dynamic>>[
        for (final frb_config.ConfigMcpServerEntryDto server in dto.mcpServers)
          <String, dynamic>{
            'id': server.id,
            'enabled': server.enabled,
            'transportSummary': server.transportSummary,
          },
      ],
      'extEntries': <Map<String, dynamic>>[
        for (final frb_config.ConfigExtEntryDto ext in dto.extEntries)
          <String, dynamic>{
            'key': ext.key,
            'valueDisplay': ext.valueDisplay,
            'isDeclared': ext.isDeclared,
          },
      ],
      'autoresumePolicy': dto.autoresumePolicy,
      'temperature': dto.temperature,
      'topP': dto.topP,
      'maxOutputTokens': dto.maxOutputTokens,
      'seed': dto.seed?.toString(),
      'activePreset': dto.activePreset,
      'microphonePermissionGranted': dto.microphonePermissionGranted,
      'backgroundServicePermissionGranted':
          dto.backgroundServicePermissionGranted,
      'shell': <String, dynamic>{
        'use_internal_shell': dto.shell.useInternalShell,
        'compiled_with_internal_shell': dto.shell.compiledWithInternalShell,
        'full_shell': dto.shell.fullShell,
        'timeout_secs': dto.shell.timeoutSecs.toString(),
        'max_output_bytes': dto.shell.maxOutputBytes.toString(),
        'allowed_commands': dto.shell.allowedCommands,
        'denied_commands': dto.shell.deniedCommands,
      },
      'trajectoryMaintenance': <String, dynamic>{
        'compressAfterDays': dto.trajectoryMaintenance.compressAfterDays,
        'compressionMode': dto.trajectoryMaintenance.compressionMode,
        'retentionDays': dto.trajectoryMaintenance.retentionDays,
        'maxRetainedConversations':
            dto.trajectoryMaintenance.maxRetainedConversations,
        'artifactCleanupPolicy':
            dto.trajectoryMaintenance.artifactCleanupPolicy,
        'artifactRetentionDays':
            dto.trajectoryMaintenance.artifactRetentionDays,
        'maxArtifactVersions': dto.trajectoryMaintenance.maxArtifactVersions,
        'pruneUnreferencedAttachments':
            dto.trajectoryMaintenance.pruneUnreferencedAttachments,
        'preserveBookmarkedConversations':
            dto.trajectoryMaintenance.preserveBookmarkedConversations,
        'maintenanceBatchSize':
            dto.trajectoryMaintenance.maintenanceBatchSize.toString(),
      },
      'pythonSandbox': <String, dynamic>{
        'pythonEnableRequests': dto.pythonSandbox.pythonEnableRequests,
        'pythonEnableVfs': dto.pythonSandbox.pythonEnableVfs,
        'pythonEnabledTools': <String, bool>{
          for (final frb_config.ConfigToolEntryDto entry
              in dto.pythonSandbox.pythonEnabledTools)
            entry.name: entry.enabled,
        },
      },
      'policy': <String, dynamic>{
        'classDecisions': <Map<String, dynamic>>[
          for (final frb_config.ConfigPolicyDecisionEntryDto entry
              in dto.policy.classDecisions)
            <String, dynamic>{'key': entry.key, 'decision': entry.decision},
        ],
        'toolOverrides': <Map<String, dynamic>>[
          for (final frb_config.ConfigPolicyDecisionEntryDto entry
              in dto.policy.toolOverrides)
            <String, dynamic>{'key': entry.key, 'decision': entry.decision},
        ],
        'allowlistFiles': dto.policy.allowlistFiles,
        'allowlistDirectories': dto.policy.allowlistDirectories,
      },
      'sandbox': <String, dynamic>{
        'allowLan': dto.sandbox.allowLan,
        'maxToolMemoryMb': dto.sandbox.maxToolMemoryMb.toString(),
        'maxPythonSuspensions': dto.sandbox.maxPythonSuspensions.toString(),
        'maxTraversalEntries': dto.sandbox.maxTraversalEntries.toString(),
      },
      'scheduling': <String, dynamic>{
        'quantumTokens': dto.scheduling.quantumTokens.toString(),
        'interactiveWeight': dto.scheduling.interactiveWeight,
        'backgroundWeight': dto.scheduling.backgroundWeight,
        'bulkWeight': dto.scheduling.bulkWeight,
        'maxConcurrentRuns': dto.scheduling.maxConcurrentRuns?.toString(),
      },
      ModelsBackendConstants.wgpuShaderBoundsJsonKey: dto.wgpuShaderBounds,
      'engineMoe': <String, dynamic>{
        'minK': dto.engineMoe.minK.toString(),
        'maxK': dto.engineMoe.maxK.toString(),
        'topPExperts': dto.engineMoe.topPExperts,
        'localityBiasDelta': dto.engineMoe.localityBiasDelta,
        'maxColdExpertsPerLayer':
            dto.engineMoe.maxColdExpertsPerLayer.toString(),
        'singletonMissWeightFloor': dto.engineMoe.singletonMissWeightFloor,
      },
      'agentTunables': <String, dynamic>{
        'maxTurnSteps': dto.agentTunables.maxTurnSteps.toString(),
        'toolTimeoutSecs': dto.agentTunables.toolTimeoutSecs.toString(),
        'asyncUpgradeThresholdMs':
            dto.agentTunables.asyncUpgradeThresholdMs.toString(),
      },
    };
  }

  static BigInt _parseBigIntField(
    Map<String, dynamic> section,
    String key,
    BigInt fallback, {
    String? snakeKey,
  }) {
    final Object? raw =
        section[key] ?? (snakeKey != null ? section[snakeKey] : null);
    if (raw is String) {
      return BigInt.tryParse(raw) ?? fallback;
    }
    if (raw is int) {
      return BigInt.from(raw);
    }
    if (raw is num && raw.isFinite) {
      return BigInt.from(raw.toInt());
    }
    return fallback;
  }

  static int _parseIntField(
    Map<String, dynamic> section,
    String key,
    int fallback, {
    String? snakeKey,
  }) {
    final Object? raw =
        section[key] ?? (snakeKey != null ? section[snakeKey] : null);
    if (raw is num && raw.isFinite) {
      return raw.toInt();
    }
    return fallback;
  }

  static double _parseDoubleField(
    Map<String, dynamic> section,
    String key,
    double fallback, {
    String? snakeKey,
  }) {
    final Object? raw =
        section[key] ?? (snakeKey != null ? section[snakeKey] : null);
    if (raw is num && raw.isFinite) {
      return raw.toDouble();
    }
    return fallback;
  }

  static bool _parseBoolField(
    Map<String, dynamic> section,
    String key,
    bool fallback, {
    String? snakeKey,
  }) {
    final Object? raw =
        section[key] ?? (snakeKey != null ? section[snakeKey] : null);
    return raw is bool ? raw : fallback;
  }

  static List<String> _parseStringList(
    Map<String, dynamic> section,
    String key,
    List<String> fallback, {
    String? snakeKey,
  }) {
    final Object? raw =
        section[key] ?? (snakeKey != null ? section[snakeKey] : null);
    if (raw is List<dynamic>) {
      return raw.whereType<String>().toList(growable: false);
    }
    return fallback;
  }

  static PlatformInt64? decodeWorkbenchLeftRailWidth(
    Map<String, dynamic> map,
    PlatformInt64? fallback,
    void Function()? onFieldCorrupted,
  ) {
    if (!map.containsKey('workbenchLeftRailWidth')) {
      return fallback;
    }
    final Object? raw = map['workbenchLeftRailWidth'];
    if (raw == null) return null;
    if (raw is num && raw.isFinite && raw > 0) {
      return PlatformInt64Util.from(raw.toInt());
    }
    onFieldCorrupted?.call();
    return fallback;
  }

  static List<frb_config.ConfigMcpServerEntryDto> decodeMcpServers(
    Map<String, dynamic> map,
    List<frb_config.ConfigMcpServerEntryDto> fallback,
    void Function()? onFieldCorrupted,
  ) {
    final List<dynamic>? rawList =
        TomlConfigTextHelpers.extractField<List<dynamic>>(
      map,
      'mcpServers',
      onFieldCorrupted,
    );
    if (rawList == null) return fallback;
    final List<frb_config.ConfigMcpServerEntryDto> out =
        <frb_config.ConfigMcpServerEntryDto>[];
    for (final Object? item in rawList) {
      if (item is! Map<String, dynamic> || item['id'] is! String) {
        onFieldCorrupted?.call();
        continue;
      }
      final String id = (item['id'] as String).trim();
      if (id.isEmpty) continue;
      out.add(
        frb_config.ConfigMcpServerEntryDto(
          id: id,
          enabled: item['enabled'] != false,
          transportSummary: item['transportSummary'] is String
              ? item['transportSummary'] as String
              : '',
        ),
      );
    }
    return out;
  }

  static List<frb_config.ConfigExtEntryDto> decodeExtEntries(
    Map<String, dynamic> map,
    List<frb_config.ConfigExtEntryDto> fallback,
    void Function()? onFieldCorrupted,
  ) {
    final List<dynamic>? rawList =
        TomlConfigTextHelpers.extractField<List<dynamic>>(
      map,
      'extEntries',
      onFieldCorrupted,
    );
    if (rawList == null) return fallback;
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
            isDeclared: item['isDeclared'] == true,
          ),
        );
      }
    }
    return out;
  }

  static frb_config.ConfigShellSectionDto decodeShell(
    Map<String, dynamic> map,
    frb_config.ConfigShellSectionDto base,
  ) {
    final Object? raw = map['shell'];
    if (raw is! Map<String, dynamic>) return base;
    return frb_config.ConfigShellSectionDto(
      useInternalShell: _parseBoolField(
        raw,
        'use_internal_shell',
        base.useInternalShell,
        snakeKey: 'useInternalShell',
      ),
      compiledWithInternalShell: _parseBoolField(
        raw,
        'compiled_with_internal_shell',
        base.compiledWithInternalShell,
        snakeKey: 'compiledWithInternalShell',
      ),
      fullShell: _parseBoolField(
        raw,
        'full_shell',
        base.fullShell,
        snakeKey: 'fullShell',
      ),
      timeoutSecs: _parseBigIntField(
        raw,
        'timeout_secs',
        base.timeoutSecs,
        snakeKey: 'timeoutSecs',
      ),
      maxOutputBytes: _parseBigIntField(
        raw,
        'max_output_bytes',
        base.maxOutputBytes,
        snakeKey: 'maxOutputBytes',
      ),
      allowedCommands: _parseStringList(
        raw,
        'allowed_commands',
        base.allowedCommands,
        snakeKey: 'allowedCommands',
      ),
      deniedCommands: _parseStringList(
        raw,
        'denied_commands',
        base.deniedCommands,
        snakeKey: 'deniedCommands',
      ),
    );
  }

  static frb_config.ConfigTrajectoryMaintenanceDto decodeTrajectoryMaintenance(
    Map<String, dynamic> map,
    frb_config.ConfigTrajectoryMaintenanceDto base,
  ) {
    final Object? raw = map['trajectoryMaintenance'] ?? map['session'];
    if (raw is! Map<String, dynamic>) return base;
    return frb_config.ConfigTrajectoryMaintenanceDto(
      compressAfterDays: _parseIntField(
        raw,
        'compressAfterDays',
        base.compressAfterDays,
        snakeKey: 'compress_after_days',
      ),
      compressionMode: (raw['compressionMode'] as String?) ??
          (raw['compression_mode'] as String?) ??
          base.compressionMode,
      retentionDays: _parseIntField(
        raw,
        'retentionDays',
        base.retentionDays,
        snakeKey: 'retention_days',
      ),
      maxRetainedConversations: _parseIntField(
        raw,
        'maxRetainedConversations',
        base.maxRetainedConversations,
        snakeKey: 'max_retained_conversations',
      ),
      artifactCleanupPolicy: (raw['artifactCleanupPolicy'] as String?) ??
          (raw['artifact_cleanup_policy'] as String?) ??
          base.artifactCleanupPolicy,
      artifactRetentionDays: _parseIntField(
        raw,
        'artifactRetentionDays',
        base.artifactRetentionDays,
        snakeKey: 'artifact_retention_days',
      ),
      maxArtifactVersions: _parseIntField(
        raw,
        'maxArtifactVersions',
        base.maxArtifactVersions,
        snakeKey: 'max_artifact_versions',
      ),
      pruneUnreferencedAttachments: _parseBoolField(
        raw,
        'pruneUnreferencedAttachments',
        base.pruneUnreferencedAttachments,
        snakeKey: 'prune_unreferenced_attachments',
      ),
      preserveBookmarkedConversations: _parseBoolField(
        raw,
        'preserveBookmarkedConversations',
        base.preserveBookmarkedConversations,
        snakeKey: 'preserve_bookmarked_conversations',
      ),
      maintenanceBatchSize: _parseBigIntField(
        raw,
        'maintenanceBatchSize',
        base.maintenanceBatchSize,
        snakeKey: 'maintenance_batch_size',
      ),
    );
  }

  static frb_config.ConfigPythonSandboxDto decodePythonSandbox(
    Map<String, dynamic> map,
    frb_config.ConfigPythonSandboxDto base,
  ) {
    final Object? raw = map['pythonSandbox'] ?? map['tools'];
    if (raw is! Map<String, dynamic>) return base;
    final Object? toolsRaw =
        raw['pythonEnabledTools'] ?? raw['python_enabled_tools'];
    final List<frb_config.ConfigToolEntryDto> pyTools =
        toolsRaw is Map<String, dynamic>
            ? <frb_config.ConfigToolEntryDto>[
                for (final MapEntry<String, dynamic> e in toolsRaw.entries)
                  if (e.value is bool)
                    frb_config.ConfigToolEntryDto(
                      name: e.key,
                      enabled: e.value as bool,
                    ),
              ]
            : base.pythonEnabledTools;
    return frb_config.ConfigPythonSandboxDto(
      pythonEnableRequests: _parseBoolField(
        raw,
        'pythonEnableRequests',
        base.pythonEnableRequests,
        snakeKey: 'python_enable_requests',
      ),
      pythonEnableVfs: _parseBoolField(
        raw,
        'pythonEnableVfs',
        base.pythonEnableVfs,
        snakeKey: 'python_enable_vfs',
      ),
      pythonEnabledTools: pyTools,
    );
  }

  static List<frb_config.ConfigPolicyDecisionEntryDto> _decodeDecisionList(
    Object? raw,
    List<frb_config.ConfigPolicyDecisionEntryDto> fallback,
  ) {
    if (raw is List<dynamic>) {
      return <frb_config.ConfigPolicyDecisionEntryDto>[
        for (final Object? item in raw)
          if (item is Map<String, dynamic> &&
              item['key'] is String &&
              item['decision'] is String)
            frb_config.ConfigPolicyDecisionEntryDto(
              key: item['key'] as String,
              decision: item['decision'] as String,
            ),
      ];
    }
    if (raw is Map<String, dynamic>) {
      return <frb_config.ConfigPolicyDecisionEntryDto>[
        for (final MapEntry<String, dynamic> e in raw.entries)
          if (e.value is String)
            frb_config.ConfigPolicyDecisionEntryDto(
              key: e.key,
              decision: e.value as String,
            ),
      ];
    }
    return fallback;
  }

  static frb_config.ConfigPolicySectionDto decodePolicy(
    Map<String, dynamic> map,
    frb_config.ConfigPolicySectionDto base,
  ) {
    final Object? raw = map['policy'];
    if (raw is! Map<String, dynamic>) return base;
    return frb_config.ConfigPolicySectionDto(
      classDecisions: _decodeDecisionList(
        raw['classDecisions'] ?? raw['class_decisions'],
        base.classDecisions,
      ),
      toolOverrides: _decodeDecisionList(
        raw['toolOverrides'] ?? raw['tool_overrides'],
        base.toolOverrides,
      ),
      allowlistFiles: _parseStringList(
        raw,
        'allowlistFiles',
        base.allowlistFiles,
        snakeKey: 'allowlist_files',
      ),
      allowlistDirectories: _parseStringList(
        raw,
        'allowlistDirectories',
        base.allowlistDirectories,
        snakeKey: 'allowlist_directories',
      ),
    );
  }

  static frb_config.ConfigSandboxSectionDto decodeSandbox(
    Map<String, dynamic> map,
    frb_config.ConfigSandboxSectionDto base,
  ) {
    final Object? raw = map['sandbox'];
    if (raw is! Map<String, dynamic>) return base;
    return frb_config.ConfigSandboxSectionDto(
      allowLan: _parseBoolField(
        raw,
        'allowLan',
        base.allowLan,
        snakeKey: 'allow_lan',
      ),
      maxToolMemoryMb: _parseBigIntField(
        raw,
        'maxToolMemoryMb',
        base.maxToolMemoryMb,
        snakeKey: 'max_tool_memory_mb',
      ),
      maxPythonSuspensions: _parseBigIntField(
        raw,
        'maxPythonSuspensions',
        base.maxPythonSuspensions,
        snakeKey: 'max_python_suspensions',
      ),
      maxTraversalEntries: _parseBigIntField(
        raw,
        'maxTraversalEntries',
        base.maxTraversalEntries,
        snakeKey: 'max_traversal_entries',
      ),
    );
  }

  static frb_config.ConfigSchedulingSectionDto decodeScheduling(
    Map<String, dynamic> map,
    frb_config.ConfigSchedulingSectionDto base,
  ) {
    final Object? raw = map['scheduling'];
    if (raw is! Map<String, dynamic>) return base;
    final bool hasMaxRuns = raw.containsKey('maxConcurrentRuns') ||
        raw.containsKey('max_concurrent_runs');
    final Object? rawMax =
        raw['maxConcurrentRuns'] ?? raw['max_concurrent_runs'];
    BigInt? maxRuns = base.maxConcurrentRuns;
    if (hasMaxRuns) {
      if (rawMax == null) {
        maxRuns = null;
      } else if (rawMax is String) {
        maxRuns = BigInt.tryParse(rawMax);
      } else if (rawMax is num && rawMax.isFinite) {
        maxRuns = BigInt.from(rawMax.toInt());
      } else {
        maxRuns = null;
      }
    }
    return frb_config.ConfigSchedulingSectionDto(
      quantumTokens: _parseBigIntField(
        raw,
        'quantumTokens',
        base.quantumTokens,
        snakeKey: 'quantum_tokens',
      ),
      interactiveWeight: _parseIntField(
        raw,
        'interactiveWeight',
        base.interactiveWeight,
        snakeKey: 'interactive_weight',
      ),
      backgroundWeight: _parseIntField(
        raw,
        'backgroundWeight',
        base.backgroundWeight,
        snakeKey: 'background_weight',
      ),
      bulkWeight: _parseIntField(
        raw,
        'bulkWeight',
        base.bulkWeight,
        snakeKey: 'bulk_weight',
      ),
      maxConcurrentRuns: maxRuns,
    );
  }

  static frb_config.ConfigEngineMoeDto decodeEngineMoe(
    Map<String, dynamic> map,
    frb_config.ConfigEngineMoeDto base,
  ) {
    final Object? engineMap = map['engine'];
    final Object? nestedMoe =
        engineMap is Map<String, dynamic> ? engineMap['moe'] : null;
    final Object? raw = map['engineMoe'] ?? nestedMoe;
    if (raw is! Map<String, dynamic>) return base;
    final bool hasTopP =
        raw.containsKey('topPExperts') || raw.containsKey('top_p_experts');
    final Object? rawTopP = raw['topPExperts'] ?? raw['top_p_experts'];
    final double? resolvedTopP = hasTopP
        ? (rawTopP is num && rawTopP.isFinite ? rawTopP.toDouble() : null)
        : base.topPExperts;
    return frb_config.ConfigEngineMoeDto(
      minK: _parseBigIntField(raw, 'minK', base.minK, snakeKey: 'min_k'),
      maxK: _parseBigIntField(raw, 'maxK', base.maxK, snakeKey: 'max_k'),
      topPExperts: resolvedTopP,
      localityBiasDelta: _parseDoubleField(
        raw,
        'localityBiasDelta',
        base.localityBiasDelta,
        snakeKey: 'locality_bias_delta',
      ),
      maxColdExpertsPerLayer: _parseBigIntField(
        raw,
        'maxColdExpertsPerLayer',
        base.maxColdExpertsPerLayer,
        snakeKey: 'max_cold_experts_per_layer',
      ),
      singletonMissWeightFloor: _parseDoubleField(
        raw,
        'singletonMissWeightFloor',
        base.singletonMissWeightFloor,
        snakeKey: 'singleton_miss_weight_floor',
      ),
    );
  }

  static frb_config.ConfigAgentTunablesDto decodeAgentTunables(
    Map<String, dynamic> map,
    frb_config.ConfigAgentTunablesDto base,
  ) {
    final Object? raw = map['agentTunables'] ?? map['agent'];
    if (raw is! Map<String, dynamic>) return base;
    return frb_config.ConfigAgentTunablesDto(
      maxTurnSteps: _parseBigIntField(
        raw,
        'maxTurnSteps',
        base.maxTurnSteps,
        snakeKey: 'max_turn_steps',
      ),
      toolTimeoutSecs: _parseBigIntField(
        raw,
        'toolTimeoutSecs',
        base.toolTimeoutSecs,
        snakeKey: 'tool_timeout_secs',
      ),
      asyncUpgradeThresholdMs: _parseBigIntField(
        raw,
        'asyncUpgradeThresholdMs',
        base.asyncUpgradeThresholdMs,
        snakeKey: 'async_upgrade_threshold_ms',
      ),
    );
  }
}
