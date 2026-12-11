import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart'
    show PlatformInt64, PlatformInt64Util;

import '../../../core/constants/app_constants.dart';
import '../../../core/constants/models_backend_constants.dart';
import '../../../core/theme/app_theme_mode.dart';
import '../../../rust/api/config.dart' as frb_config;
import '../../../rust/frb_generated.dart';
import '../../composer/models/slash_command_descriptors_generated.dart';
import '../models/mcp_server_ui_model.dart';
import 'autoresume_policy.dart';
import 'browser_settings_dto_codec.dart';
import 'python_tools_sandbox_policy.dart';
import 'toml_config_flm_json_overlay.dart';
import 'toml_config_mutator_helpers.dart';
import 'trajectory_maintenance_policy.dart';

export 'toml_config_mutator_helpers.dart';

/// Projected `[mcp]`, `[security]`, `[shell]`, `[memory]`, and `[agents.*]` fields from [frb_config.ConfigOverviewDto] (`L168.A.1`).
final class ConfigDtoProjectedFields {
  final List<String> presets;
  final McpServerExposureScopeUi scope;
  final String token;
  final bool redactSecrets;
  final bool shellMobile;
  final bool shellTermuxBridge;
  final String shellEngine;
  final String memoryCoexistence;
  final int? customMaxRamBytes;
  final int maxRssGib;
  final int vramHeadroomMib;
  final int classSChunkSize;
  final PythonToolsSandboxConfig pythonToolsSandbox;
  final TrajectoryMaintenanceConfig trajectoryMaintenance;

  const ConfigDtoProjectedFields({
    required this.presets,
    required this.scope,
    required this.token,
    required this.redactSecrets,
    required this.shellMobile,
    required this.shellTermuxBridge,
    required this.shellEngine,
    required this.memoryCoexistence,
    required this.customMaxRamBytes,
    required this.maxRssGib,
    required this.vramHeadroomMib,
    required this.classSChunkSize,
    required this.pythonToolsSandbox,
    required this.trajectoryMaintenance,
  });
}

/// Canonical `ConfigOverviewDto` projection, `ConfigPatch` dispatch, and structured TOML section mutation utilities (`L168.A.1`).
abstract final class TomlConfigMutator {
  static const String browserConfigPath = 'opfs://config/agent.toml';
  static const String browserStoreKind = 'browser_storage';
  static const String browserStoreDescription =
      'Browser Storage (config/agent.toml)';
  static const String defaultTtsWire = 'when_input_was_stt';
  static const String defaultBackendWire = 'local';
  static const String defaultPresetWire = 'assistant';

  static const List<String> defaultPresetIds = <String>[
    defaultPresetWire,
  ];

  static const String _duplicateWriteFileAlias = 'write_file';

  /// Canonical built-in agent tools derived from Rust-generated [`GeneratedBuiltinTools.recommended`]
  /// with zero duplicate synonym tool catalogs (`D-05`).
  static final List<frb_config.ConfigToolEntryDto> defaultBuiltinTools =
      List<frb_config.ConfigToolEntryDto>.unmodifiable(
    <frb_config.ConfigToolEntryDto>[
      for (final CanonicalBuiltinToolDescriptor tool
          in GeneratedBuiltinTools.recommended)
        if (tool.wireName != _duplicateWriteFileAlias)
          frb_config.ConfigToolEntryDto(name: tool.wireName, enabled: true),
    ],
  );

  /// Applies a typed [frb_config.ConfigPatch] through `flm-ffi` (`configApply` + `snapshotToDto`) (`L168.A.1`).
  static Future<frb_config.ConfigOverviewDto> applyConfigPatchViaFfi(
    frb_config.ConfigPatch patch,
  ) async {
    if (!isRealRustLibBridgeReady) {
      throw StateError(
        'RustLib FFI is not initialized for applyConfigPatchViaFfi.',
      );
    }
    final frb_config.ConfigOverviewSnapshot snapshot =
        await frb_config.configApply(patch: patch);
    return frb_config.snapshotToDto(snapshot: snapshot);
  }

  /// Generates a valid fallback [frb_config.ConfigOverviewDto] with default settings.
  static frb_config.ConfigOverviewDto defaultDto() {
    return frb_config.ConfigOverviewDto(
      tomlText: 'schema_version = 1\n',
      mcpJsonText: '{"mcpServers":{}}',
      persistedPath: browserConfigPath,
      storeKind: browserStoreKind,
      storeDescription: browserStoreDescription,
      themeMode: AppThemeMode.unsetDefault.wireName,
      onboardingCompleted: false,
      settingsLastCategory: null,
      workbenchLeftRailWidth: null,
      defaultSessionMode: frb_config.ConfigSessionMode.standard,
      ttsResponseMode: defaultTtsWire,
      defaultBackend: defaultBackendWire,
      remoteEndpoint: null,
      remoteDefaultModel: null,
      remoteProvider: null,
      remoteResolvedEndpoint: null,
      remoteModels: const <frb_config.ConfigRemoteModelEntryDto>[],
      maxContextLength: AppConstants.fullModelMaxContextLength,
      allowedModels: const <String>[],
      allowAgentConfigEdit: true,
      enabledTools: defaultBuiltinTools,
      mcpServers: const <frb_config.ConfigMcpServerEntryDto>[],
      autoresumePolicy: AutoresumePolicy.resumePrompt.wireName,
      temperature: 0.7,
      topP: 0.9,
      maxOutputTokens: AppConstants.defaultMaxTurnTokens,
      seed: null,
      activePreset: defaultPresetWire,
      microphonePermissionGranted: false,
      backgroundServicePermissionGranted: !kIsWeb,
      provenance: const <frb_config.ConfigProvenanceItemDto>[],
      extEntries: const <frb_config.ConfigExtEntryDto>[],
      activeModelTiers: const <frb_config.ConfigActiveTierEntryDto>[],
      subagentRoleTiers: const <frb_config.ConfigSubagentRoleTierDto>[],
      orchestratorSubagentMode: ModelsBackendConstants.orchestratorModeAutoWire,
      shell: frb_config.ConfigShellSectionDto(
        useInternalShell: kIsWeb,
        compiledWithInternalShell: kIsWeb,
        fullShell: false,
        timeoutSecs: BigInt.from(30),
        maxOutputBytes: BigInt.from(1048576),
        allowedCommands: const <String>[],
        deniedCommands: const <String>[],
      ),
      trajectoryMaintenance: frb_config.ConfigTrajectoryMaintenanceDto(
        compressAfterDays: 14,
        compressionMode: 'zstd',
        retentionDays: 90,
        maxRetainedConversations: 100,
        artifactCleanupPolicy: 'keep_recent',
        artifactRetentionDays: 30,
        maxArtifactVersions: 5,
        pruneUnreferencedAttachments: true,
        preserveBookmarkedConversations: true,
        maintenanceBatchSize: BigInt.from(10),
      ),
      pythonSandbox: const frb_config.ConfigPythonSandboxDto(
        pythonEnableRequests: false,
        pythonEnableVfs: true,
        pythonEnabledTools: <frb_config.ConfigToolEntryDto>[],
      ),
      policy: const frb_config.ConfigPolicySectionDto(
        classDecisions: <frb_config.ConfigPolicyDecisionEntryDto>[],
        toolOverrides: <frb_config.ConfigPolicyDecisionEntryDto>[],
        allowlistFiles: <String>[],
        allowlistDirectories: <String>[],
      ),
      sandbox: frb_config.ConfigSandboxSectionDto(
        allowLan: false,
        maxToolMemoryMb: BigInt.from(512),
        maxPythonSuspensions: BigInt.from(32),
        maxTraversalEntries: BigInt.from(1000),
      ),
      scheduling: frb_config.ConfigSchedulingSectionDto(
        quantumTokens: BigInt.from(64),
        interactiveWeight: 4,
        backgroundWeight: 2,
        bulkWeight: 1,
        maxConcurrentRuns: null,
      ),
      wgpuShaderBounds: ModelsBackendConstants.wgpuShaderBoundsCheckedWire,
      engineMoe: frb_config.ConfigEngineMoeDto(
        minK: BigInt.from(1),
        maxK: BigInt.from(4),
        topPExperts: 0.9,
        localityBiasDelta: 0.1,
        maxColdExpertsPerLayer: BigInt.from(2),
        singletonMissWeightFloor: 0.05,
      ),
      agentTunables: frb_config.ConfigAgentTunablesDto(
        maxTurnSteps: BigInt.from(30),
        toolTimeoutSecs: BigInt.from(120),
        asyncUpgradeThresholdMs: BigInt.from(5000),
      ),
    );
  }

  /// Projects structured fields from [dto] without regexes (`L168.A.1`).
  static ConfigDtoProjectedFields projectOverviewDto(
    frb_config.ConfigOverviewDto dto, {
    bool defaultRedactSecrets = true,
    bool defaultShellMobile = false,
    bool defaultShellTermuxBridge = false,
    String defaultShellEngine = 'auto',
    String defaultMemoryCoexistence = 'balanced_auto',
    int? defaultCustomMaxRamBytes,
    int defaultMaxRssGib = 12,
    int defaultVramHeadroomMib = 512,
    int defaultClassSChunkSize = 4096,
  }) {
    final List<String> presets = List<String>.from(defaultPresetIds);
    McpServerExposureScopeUi? explicitScope;
    bool? legacyExpose;
    String token = '';
    bool redactSecrets = defaultRedactSecrets;
    bool shellMobile = defaultShellMobile;
    bool shellTermuxBridge = defaultShellTermuxBridge;
    String shellEngine = defaultShellEngine;
    String memoryCoexistence = defaultMemoryCoexistence;
    int? customMaxRamBytes = defaultCustomMaxRamBytes;
    int maxRssGib = defaultMaxRssGib;
    int vramHeadroomMib = defaultVramHeadroomMib;
    int classSChunkSize = defaultClassSChunkSize;

    String currentSection = '';
    for (final String rawLine in dto.tomlText.split('\n')) {
      final String line = rawLine.trim();
      if (line.isEmpty || line.startsWith('#')) {
        continue;
      }
      if (line.startsWith('[') && line.endsWith(']')) {
        currentSection = line.substring(1, line.length - 1).trim();
        if (currentSection.startsWith('agents.')) {
          final String id = currentSection.substring('agents.'.length).trim();
          if (id.isNotEmpty && !presets.contains(id)) {
            presets.add(id);
          }
        }
        continue;
      }
      final int eqIdx = line.indexOf('=');
      if (eqIdx <= 0) continue;
      final String keyName = line.substring(0, eqIdx).trim();
      final String valText =
          TomlConfigTextHelpers.stripInlineComment(line.substring(eqIdx + 1));
      final String unquoted = TomlConfigTextHelpers.stripQuotes(valText);
      if (currentSection == 'mcp') {
        if (keyName == 'server_exposure_scope') {
          explicitScope = McpServerExposureScopeUi.fromWire(unquoted);
        } else if (keyName == 'expose_builtin_tools_as_server') {
          legacyExpose = valText != 'false';
        } else if (keyName == 'server_auth_token') {
          token = unquoted;
        }
      } else if (currentSection == 'security' &&
          keyName == 'redact_secrets_in_logs') {
        redactSecrets = valText != 'false';
      } else if (currentSection == 'shell') {
        if (keyName == 'enabled_on_mobile') {
          shellMobile = valText == 'true';
        } else if (keyName == 'termux_bridge_enabled') {
          shellTermuxBridge = valText == 'true';
        } else if (keyName == 'default_engine') {
          shellEngine = unquoted;
        }
      } else if (currentSection == 'memory') {
        if (keyName == 'mode' || keyName == 'coexistence_mode') {
          memoryCoexistence = unquoted;
        } else if (keyName == 'max_total_bytes' ||
            keyName == 'custom_max_ram_bytes') {
          customMaxRamBytes = int.tryParse(valText);
        } else if (keyName == 'max_rss_gib') {
          maxRssGib = int.tryParse(valText) ?? maxRssGib;
        } else if (keyName == 'vram_headroom_mib') {
          vramHeadroomMib = int.tryParse(valText) ?? vramHeadroomMib;
        } else if (keyName == 'class_s_chunk_size') {
          classSChunkSize = int.tryParse(valText) ?? classSChunkSize;
        }
      } else if (currentSection == 'ext') {
        final String cleanExtKey = TomlConfigTextHelpers.stripQuotes(keyName);
        if (cleanExtKey == 'ui.redact_secrets_in_logs') {
          redactSecrets = valText != 'false' && unquoted != 'false';
        } else if (cleanExtKey == 'ui.max_rss_gib') {
          maxRssGib = int.tryParse(unquoted) ?? maxRssGib;
        } else if (cleanExtKey == 'ui.vram_headroom_mib') {
          vramHeadroomMib = int.tryParse(unquoted) ?? vramHeadroomMib;
        } else if (cleanExtKey == 'ui.class_s_chunk_size') {
          classSChunkSize = int.tryParse(unquoted) ?? classSChunkSize;
        }
      }
    }

    for (final frb_config.ConfigExtEntryDto ext in dto.extEntries) {
      final String valClean =
          TomlConfigTextHelpers.stripQuotes(ext.valueDisplay);
      if (ext.key == 'ui.redact_secrets_in_logs') {
        redactSecrets = valClean != 'false';
      } else if (ext.key == 'ui.max_rss_gib') {
        maxRssGib = int.tryParse(valClean) ?? maxRssGib;
      } else if (ext.key == 'ui.vram_headroom_mib') {
        vramHeadroomMib = int.tryParse(valClean) ?? vramHeadroomMib;
      } else if (ext.key == 'ui.class_s_chunk_size') {
        classSChunkSize = int.tryParse(valClean) ?? classSChunkSize;
      }
    }

    if (dto.activePreset.isNotEmpty && !presets.contains(dto.activePreset)) {
      presets.add(dto.activePreset);
    }

    final McpServerExposureScopeUi scope = explicitScope ??
        ((legacyExpose == false)
            ? McpServerExposureScopeUi.disabled
            : McpServerExposureScopeUi.loopbackOnly);

    final PythonToolsSandboxConfig pyFromToml =
        PythonToolsSandboxConfig.fromTomlText(dto.tomlText);
    final bool hasToolsSectionInToml = TomlConfigTextHelpers.extractSectionMap(
          dto.tomlText,
          'tools',
        ).isNotEmpty ||
        TomlConfigTextHelpers.extractSectionMap(
          dto.tomlText,
          'tools.python_enabled_tools',
        ).isNotEmpty;
    final PythonToolsSandboxConfig pythonSandbox = hasToolsSectionInToml
        ? pyFromToml
        : PythonToolsSandboxConfig(
            pythonEnableRequests: dto.pythonSandbox.pythonEnableRequests,
            pythonEnableVfs: dto.pythonSandbox.pythonEnableVfs,
            pythonEnabledTools: <String, bool>{
              for (final frb_config.ConfigToolEntryDto entry
                  in dto.pythonSandbox.pythonEnabledTools)
                entry.name: entry.enabled,
            },
            toolTimeoutSecs: dto.agentTunables.toolTimeoutSecs.toInt(),
          );

    final TrajectoryMaintenanceConfig maintFromToml =
        TrajectoryMaintenanceConfig.fromTomlText(dto.tomlText);
    final bool hasSessionMaintInToml = TomlConfigTextHelpers.extractSectionMap(
      dto.tomlText,
      'session',
    ).isNotEmpty;
    final TrajectoryMaintenanceConfig trajectoryMaintenance =
        hasSessionMaintInToml
            ? maintFromToml
            : TrajectoryMaintenanceConfig(
                compressionMode: TrajectoryCompressionMode.tryParseWire(
                      dto.trajectoryMaintenance.compressionMode,
                    ) ??
                    TrajectoryCompressionMode.compactDeltasAndZlib,
                compressAfterDays: dto.trajectoryMaintenance.compressAfterDays,
                retentionDays: dto.trajectoryMaintenance.retentionDays,
                maxRetainedConversations:
                    dto.trajectoryMaintenance.maxRetainedConversations,
                artifactCleanupPolicy: ArtifactCleanupPolicy.tryParseWire(
                      dto.trajectoryMaintenance.artifactCleanupPolicy,
                    ) ??
                    ArtifactCleanupPolicy.pruneOldVersions,
                artifactRetentionDays:
                    dto.trajectoryMaintenance.artifactRetentionDays,
                maxArtifactVersions:
                    dto.trajectoryMaintenance.maxArtifactVersions,
                preserveBookmarkedConversations:
                    dto.trajectoryMaintenance.preserveBookmarkedConversations,
                pruneUnreferencedAttachments:
                    dto.trajectoryMaintenance.pruneUnreferencedAttachments,
                maintenanceBatchSize:
                    dto.trajectoryMaintenance.maintenanceBatchSize.toInt(),
              );

    return ConfigDtoProjectedFields(
      presets: presets,
      scope: scope,
      token: token,
      redactSecrets: redactSecrets,
      shellMobile: shellMobile,
      shellTermuxBridge: shellTermuxBridge,
      shellEngine: shellEngine,
      memoryCoexistence: memoryCoexistence,
      customMaxRamBytes: customMaxRamBytes,
      maxRssGib: maxRssGib,
      vramHeadroomMib: vramHeadroomMib,
      classSChunkSize: classSChunkSize,
      pythonToolsSandbox: pythonSandbox,
      trajectoryMaintenance: trajectoryMaintenance,
    );
  }

  /// Extracts typed field from JSON map with error salvage logging.
  static T? extractField<T>(
    Map<String, dynamic> map,
    String key,
    void Function()? onFieldCorrupted,
  ) =>
      TomlConfigTextHelpers.extractField<T>(map, key, onFieldCorrupted);

  /// Best-effort salvage for partially truncated or malformed JSON payloads without regexes.
  static Map<String, dynamic> salvagePartialJsonMap(String raw) =>
      TomlConfigTextHelpers.salvagePartialJsonMap(raw);

  /// Overlays a decoded JSON map on top of a baseline [frb_config.ConfigOverviewDto].
  static frb_config.ConfigOverviewDto overlayJson(
    frb_config.ConfigOverviewDto inputBase,
    Map<String, dynamic> map, {
    void Function()? onFieldCorrupted,
  }) {
    final frb_config.ConfigOverviewDto base =
        FlmConfigJsonOverlay.applyFlmSections(inputBase, map);
    final Map<String, dynamic>? routingSection =
        map['routing'] is Map<String, dynamic>
            ? map['routing'] as Map<String, dynamic>
            : null;
    final Map<String, dynamic>? samplingSection =
        map['sampling'] is Map<String, dynamic>
            ? map['sampling'] as Map<String, dynamic>
            : null;
    final Map<String, dynamic>? toolsSection =
        map['tools'] is Map<String, dynamic>
            ? map['tools'] as Map<String, dynamic>
            : null;

    final String? sessionModeName =
        extractField<String>(map, 'defaultSessionMode', onFieldCorrupted);
    final frb_config.ConfigSessionMode sessionMode =
        FlmConfigJsonOverlay.parseSessionMode(sessionModeName) ??
            base.defaultSessionMode;
    final bool hasCamelSeed = map.containsKey('seed');
    final String? seedStr = extractField<String>(map, 'seed', onFieldCorrupted);
    final BigInt? seed = hasCamelSeed
        ? (seedStr != null ? BigInt.tryParse(seedStr) : null)
        : base.seed;
    final List<dynamic>? rawAllowedModels =
        extractField<List<dynamic>>(map, 'allowedModels', onFieldCorrupted) ??
            (routingSection?['allowed_models'] is List<dynamic>
                ? routingSection!['allowed_models'] as List<dynamic>
                : null);
    final List<String> allowedModels = rawAllowedModels != null
        ? rawAllowedModels.whereType<String>().toList()
        : base.allowedModels;
    final Map<String, dynamic>? toolMap = extractField<Map<String, dynamic>>(
          map,
          'enabledTools',
          onFieldCorrupted,
        ) ??
        (toolsSection?['enabled_tools'] is Map<String, dynamic>
            ? toolsSection!['enabled_tools'] as Map<String, dynamic>
            : null);
    final List<frb_config.ConfigToolEntryDto> enabledTools = toolMap != null
        ? <frb_config.ConfigToolEntryDto>[
            for (final frb_config.ConfigToolEntryDto entry in base.enabledTools)
              frb_config.ConfigToolEntryDto(
                name: entry.name,
                enabled: toolMap[entry.name] is bool
                    ? toolMap[entry.name] as bool
                    : entry.enabled,
              ),
            for (final MapEntry<String, dynamic> extra in toolMap.entries)
              if (extra.value is bool &&
                  !base.enabledTools.any((e) => e.name == extra.key))
                frb_config.ConfigToolEntryDto(
                  name: extra.key,
                  enabled: extra.value as bool,
                ),
          ]
        : base.enabledTools;

    final String? persistedToml =
        extractField<String>(map, 'tomlText', onFieldCorrupted) ??
            extractField<String>(map, 'toml_text', onFieldCorrupted);
    final String effectiveToml =
        (persistedToml != null && persistedToml.trim().isNotEmpty)
            ? persistedToml
            : base.tomlText;
    final frb_config.ConfigOverviewDto tomlSeededBase =
        (persistedToml != null && persistedToml.trim().isNotEmpty)
            ? copyDto(base, tomlText: effectiveToml)
            : base;
    final PlatformInt64? resolvedRailWidth =
        BrowserSettingsDtoCodec.decodeWorkbenchLeftRailWidth(
      map,
      base.workbenchLeftRailWidth,
      onFieldCorrupted,
    );
    final bool hasExplicitRemoteEndpoint = map.containsKey('remoteEndpoint');
    final String? resolvedRemoteEndpoint = hasExplicitRemoteEndpoint
        ? extractField<String>(map, 'remoteEndpoint', onFieldCorrupted)
        : base.remoteEndpoint;
    final bool hasExplicitRemoteModel = map.containsKey('remoteDefaultModel');
    final String? resolvedRemoteModel = hasExplicitRemoteModel
        ? extractField<String>(map, 'remoteDefaultModel', onFieldCorrupted)
        : base.remoteDefaultModel;
    final bool hasExplicitRemoteProvider = map.containsKey('remoteProvider');
    final String? resolvedRemoteProvider = hasExplicitRemoteProvider
        ? extractField<String>(map, 'remoteProvider', onFieldCorrupted)
        : base.remoteProvider;
    final bool hasExplicitResolvedEndpoint =
        map.containsKey('remoteResolvedEndpoint');
    final String? resolvedRemoteResolvedEndpoint = hasExplicitResolvedEndpoint
        ? extractField<String>(
            map,
            'remoteResolvedEndpoint',
            onFieldCorrupted,
          )
        : base.remoteResolvedEndpoint;
    final bool hasExplicitSeed = hasCamelSeed;
    final BigInt? resolvedSeed = seed;

    return copyDto(
      tomlSeededBase,
      tomlText: effectiveToml,
      themeMode: extractField<String>(map, 'themeMode', onFieldCorrupted) ??
          base.themeMode,
      onboardingCompleted:
          extractField<bool>(map, 'onboardingCompleted', onFieldCorrupted) ??
              base.onboardingCompleted,
      settingsLastCategory: extractField<String>(
            map,
            'settingsLastCategory',
            onFieldCorrupted,
          ) ??
          base.settingsLastCategory,
      workbenchLeftRailWidth: resolvedRailWidth,
      clearWorkbenchLeftRailWidth: map.containsKey('workbenchLeftRailWidth') &&
          resolvedRailWidth == null,
      defaultSessionMode: sessionMode,
      ttsResponseMode:
          extractField<String>(map, 'ttsResponseMode', onFieldCorrupted) ??
              base.ttsResponseMode,
      defaultBackend:
          extractField<String>(map, 'defaultBackend', onFieldCorrupted) ??
              (routingSection?['default'] as String?) ??
              base.defaultBackend,
      remoteEndpoint: resolvedRemoteEndpoint,
      clearRemoteEndpoint:
          hasExplicitRemoteEndpoint && resolvedRemoteEndpoint == null,
      remoteDefaultModel: resolvedRemoteModel,
      clearRemoteDefaultModel:
          hasExplicitRemoteModel && resolvedRemoteModel == null,
      remoteProvider: resolvedRemoteProvider,
      clearRemoteProvider:
          hasExplicitRemoteProvider && resolvedRemoteProvider == null,
      remoteResolvedEndpoint: resolvedRemoteResolvedEndpoint,
      clearRemoteResolvedEndpoint:
          hasExplicitResolvedEndpoint && resolvedRemoteResolvedEndpoint == null,
      remoteModels: _extractRemoteModelEntries(
            map,
            onFieldCorrupted,
          ) ??
          base.remoteModels,
      maxContextLength: _extractFiniteInt(
            map,
            'maxContextLength',
            onFieldCorrupted,
          ) ??
          base.maxContextLength,
      allowedModels: allowedModels,
      allowAgentConfigEdit:
          extractField<bool>(map, 'allowAgentConfigEdit', onFieldCorrupted) ??
              (toolsSection?['allow_agent_config_edit'] as bool?) ??
              base.allowAgentConfigEdit,
      enabledTools: enabledTools,
      mcpServers: BrowserSettingsDtoCodec.decodeMcpServers(
        map,
        base.mcpServers,
        onFieldCorrupted,
      ),
      extEntries: BrowserSettingsDtoCodec.decodeExtEntries(
        map,
        base.extEntries,
        onFieldCorrupted,
      ),
      autoresumePolicy:
          extractField<String>(map, 'autoresumePolicy', onFieldCorrupted) ??
              base.autoresumePolicy,
      temperature: _extractFiniteDouble(map, 'temperature', onFieldCorrupted) ??
          _extractFiniteDouble(
            samplingSection,
            'temperature',
            onFieldCorrupted,
          ) ??
          base.temperature,
      topP: _extractFiniteDouble(map, 'topP', onFieldCorrupted) ??
          _extractFiniteDouble(samplingSection, 'top_p', onFieldCorrupted) ??
          base.topP,
      maxOutputTokens: _extractFiniteInt(
            map,
            'maxOutputTokens',
            onFieldCorrupted,
          ) ??
          _extractFiniteInt(
            samplingSection,
            'max_output_tokens',
            onFieldCorrupted,
          ) ??
          base.maxOutputTokens,
      seed: resolvedSeed,
      clearSeed: hasExplicitSeed && resolvedSeed == null,
      activePreset:
          extractField<String>(map, 'activePreset', onFieldCorrupted) ??
              base.activePreset,
      microphonePermissionGranted: extractField<bool>(
            map,
            'microphonePermissionGranted',
            onFieldCorrupted,
          ) ??
          base.microphonePermissionGranted,
      backgroundServicePermissionGranted: extractField<bool>(
            map,
            'backgroundServicePermissionGranted',
            onFieldCorrupted,
          ) ??
          base.backgroundServicePermissionGranted,
      mcpJsonText: extractField<String>(map, 'mcpJsonText', onFieldCorrupted) ??
          extractField<String>(map, 'mcp_json_text', onFieldCorrupted) ??
          base.mcpJsonText,
      activeModelTiers: _extractActiveModelTierEntries(
            map,
            onFieldCorrupted,
          ) ??
          base.activeModelTiers,
      subagentRoleTiers: _extractSubagentRoleTierEntries(
            map,
            onFieldCorrupted,
          ) ??
          base.subagentRoleTiers,
      orchestratorSubagentMode: extractField<String>(
            map,
            ModelsBackendConstants.orchestratorSubagentModeJsonKey,
            onFieldCorrupted,
          ) ??
          tomlSeededBase.orchestratorSubagentMode,
      shell: BrowserSettingsDtoCodec.decodeShell(map, tomlSeededBase.shell),
      trajectoryMaintenance:
          BrowserSettingsDtoCodec.decodeTrajectoryMaintenance(
        map,
        tomlSeededBase.trajectoryMaintenance,
      ),
      pythonSandbox: BrowserSettingsDtoCodec.decodePythonSandbox(
        map,
        tomlSeededBase.pythonSandbox,
      ),
      policy: BrowserSettingsDtoCodec.decodePolicy(map, tomlSeededBase.policy),
      sandbox:
          BrowserSettingsDtoCodec.decodeSandbox(map, tomlSeededBase.sandbox),
      scheduling: BrowserSettingsDtoCodec.decodeScheduling(
        map,
        map['scheduling'] is Map<String, dynamic>
            ? base.scheduling
            : tomlSeededBase.scheduling,
      ),
      wgpuShaderBounds: extractField<String>(
            map,
            ModelsBackendConstants.wgpuShaderBoundsJsonKey,
            onFieldCorrupted,
          ) ??
          tomlSeededBase.wgpuShaderBounds,
      engineMoe: BrowserSettingsDtoCodec.decodeEngineMoe(
        map,
        (map['engine'] is Map<String, dynamic> &&
                (map['engine'] as Map<String, dynamic>)['moe']
                    is Map<String, dynamic>)
            ? base.engineMoe
            : tomlSeededBase.engineMoe,
      ),
      agentTunables: BrowserSettingsDtoCodec.decodeAgentTunables(
        map,
        map['agent'] is Map<String, dynamic>
            ? base.agentTunables
            : tomlSeededBase.agentTunables,
      ),
    );
  }

  /// Updates or inserts `allowed_models` in `[routing]` of a TOML document.
  static String updateAllowedModelsInToml(String toml, List<String> models) =>
      TomlConfigTextHelpers.updateAllowedModelsInToml(toml, models);

  /// Updates or inserts `use_internal_shell` in `[shell]` of a TOML document.
  static String updateShellUseInternalShellInToml(
    String toml,
    bool useInternalShell,
  ) =>
      TomlConfigTextHelpers.updateShellUseInternalShellInToml(
        toml,
        useInternalShell,
      );

  /// Updates or inserts MCP server exposure scope in `[mcp]` of a TOML document.
  static String updateMcpExposureScopeInToml(
    String toml,
    McpServerExposureScopeUi scope,
  ) =>
      TomlConfigTextHelpers.updateMcpExposureScopeInToml(toml, scope);

  /// Extracts built-in + custom `[agents.<slug>]` preset IDs from [tomlText] without regexes.
  static List<String> extractPresetIdsFromToml(String tomlText) =>
      TomlConfigTextHelpers.extractPresetIdsFromToml(
        tomlText,
        defaultPresetIds: defaultPresetIds,
      );

  /// Updates, inserts, or removes MCP server auth token in `[mcp]` of a TOML document.
  static String updateMcpAuthTokenInToml(
    String toml,
    String? token,
  ) =>
      TomlConfigTextHelpers.updateMcpAuthTokenInToml(toml, token);

  /// Extracts `[scheduling]` values from canonical `agent.toml` text.
  static frb_config.ConfigSchedulingSectionDto parseSchedulingFromToml(
    String tomlText,
  ) =>
      TomlConfigTextHelpers.parseSchedulingFromToml(tomlText);

  /// Extracts `[engine.moe]` values from canonical `agent.toml` text.
  static frb_config.ConfigEngineMoeDto parseEngineMoeFromToml(
    String tomlText,
  ) =>
      TomlConfigTextHelpers.parseEngineMoeFromToml(tomlText);

  /// Extracts `[model_tiers].orchestrator_subagent_mode` from canonical `agent.toml` text.
  static String parseOrchestratorSubagentModeFromToml(String tomlText) =>
      TomlConfigTextHelpers.parseOrchestratorSubagentModeFromToml(tomlText);

  /// Extracts `[engine].wgpu_shader_bounds` from canonical `agent.toml` text.
  static String parseWgpuShaderBoundsFromToml(String tomlText) =>
      TomlConfigTextHelpers.parseWgpuShaderBoundsFromToml(tomlText);

  /// Extracts `[agent]` tunables from canonical `agent.toml` text.
  static frb_config.ConfigAgentTunablesDto parseAgentTunablesFromToml(
    String tomlText,
  ) =>
      TomlConfigTextHelpers.parseAgentTunablesFromToml(tomlText);

  /// Inserts, updates, or removes (`valueLiteral == null`) a `key = valueLiteral` entry inside `[section]` of [rawToml] without regexes.
  static String upsertSectionKey(
    String rawToml,
    String section,
    String key,
    String? valueLiteral,
  ) =>
      TomlConfigTextHelpers.upsertSectionKey(
        rawToml,
        section,
        key,
        valueLiteral,
      );

  static int? _extractFiniteInt(
    Map<String, dynamic>? map,
    String key,
    void Function()? onFieldCorrupted,
  ) {
    if (map == null) {
      return null;
    }
    final num? rawValue = extractField<num>(map, key, onFieldCorrupted);
    if (rawValue == null) {
      return null;
    }
    if (!rawValue.isFinite) {
      onFieldCorrupted?.call();
      return null;
    }
    return rawValue.toInt();
  }

  static double? _extractFiniteDouble(
    Map<String, dynamic>? map,
    String key,
    void Function()? onFieldCorrupted,
  ) {
    if (map == null) {
      return null;
    }
    final num? rawValue = extractField<num>(map, key, onFieldCorrupted);
    if (rawValue == null) {
      return null;
    }
    if (!rawValue.isFinite) {
      onFieldCorrupted?.call();
      return null;
    }
    return rawValue.toDouble();
  }

  static List<frb_config.ConfigRemoteModelEntryDto>? _extractRemoteModelEntries(
    Map<String, dynamic> map,
    void Function()? onFieldCorrupted,
  ) {
    final List<dynamic>? rawList = extractField<List<dynamic>>(
      map,
      'remoteModels',
      onFieldCorrupted,
    );
    if (rawList == null) {
      return null;
    }
    final List<frb_config.ConfigRemoteModelEntryDto> entries =
        <frb_config.ConfigRemoteModelEntryDto>[];
    for (final Object? item in rawList) {
      if (item is! Map<String, dynamic> || item['id'] is! String) {
        onFieldCorrupted?.call();
        continue;
      }
      final String id = (item['id'] as String).trim();
      if (id.isEmpty) {
        onFieldCorrupted?.call();
        continue;
      }
      final String rawDisplayName = item['displayName'] is String
          ? (item['displayName'] as String).trim()
          : '';
      final String displayName =
          rawDisplayName.isNotEmpty ? rawDisplayName : id;
      final String preset =
          item['preset'] is String ? item['preset'] as String : 'custom';
      final String endpointUrl =
          item['endpointUrl'] is String ? item['endpointUrl'] as String : '';
      final String remoteModelId = item['remoteModelId'] is String
          ? item['remoteModelId'] as String
          : '';
      final Object? rawContextWindow = item['contextWindow'];
      int? sanitizedContextWindow;
      if (rawContextWindow is num) {
        if (!rawContextWindow.isFinite) {
          onFieldCorrupted?.call();
        } else {
          final int candidateWindow = rawContextWindow.toInt();
          if (candidateWindow > 0) {
            sanitizedContextWindow = candidateWindow;
          } else {
            onFieldCorrupted?.call();
          }
        }
      } else if (rawContextWindow != null) {
        onFieldCorrupted?.call();
      }
      entries.add(
        frb_config.ConfigRemoteModelEntryDto(
          id: id,
          displayName: displayName,
          preset: preset,
          endpointUrl: endpointUrl,
          remoteModelId: remoteModelId,
          hasApiKey: item['hasApiKey'] == true,
          contextWindow: sanitizedContextWindow,
          supportsVision: item['supportsVision'] is bool
              ? item['supportsVision'] as bool
              : null,
          supportsAudio: item['supportsAudio'] is bool
              ? item['supportsAudio'] as bool
              : null,
          supportsVideo: item['supportsVideo'] is bool
              ? item['supportsVideo'] as bool
              : null,
          supportsTools: item['supportsTools'] is bool
              ? item['supportsTools'] as bool
              : null,
          supportsThinking: item['supportsThinking'] is bool
              ? item['supportsThinking'] as bool
              : null,
          candidateTiers: (item['candidateTiers'] is List<dynamic>)
              ? (item['candidateTiers'] as List<dynamic>)
                  .whereType<String>()
                  .toList(growable: false)
              : const <String>[],
          useCaseTags: (item['useCaseTags'] is List<dynamic>)
              ? (item['useCaseTags'] as List<dynamic>)
                  .whereType<String>()
                  .toList(growable: false)
              : const <String>[],
        ),
      );
    }
    return entries;
  }

  static List<frb_config.ConfigActiveTierEntryDto>?
      _extractActiveModelTierEntries(
    Map<String, dynamic> map,
    void Function()? onFieldCorrupted,
  ) {
    final List<dynamic>? rawList = extractField<List<dynamic>>(
      map,
      'activeModelTiers',
      onFieldCorrupted,
    );
    if (rawList == null) {
      return null;
    }
    final List<frb_config.ConfigActiveTierEntryDto> entries =
        <frb_config.ConfigActiveTierEntryDto>[];
    for (final Object? item in rawList) {
      if (item is! Map<String, dynamic> || item['slot'] is! String) {
        onFieldCorrupted?.call();
        continue;
      }
      final String slot = (item['slot'] as String).trim();
      if (slot.isEmpty) {
        onFieldCorrupted?.call();
        continue;
      }
      final Object? rawModelId = item['modelId'];
      if (rawModelId != null && rawModelId is! String) {
        onFieldCorrupted?.call();
        continue;
      }
      final String? modelId =
          (rawModelId is String && rawModelId.trim().isNotEmpty)
              ? rawModelId.trim()
              : null;
      entries.add(
        frb_config.ConfigActiveTierEntryDto(slot: slot, modelId: modelId),
      );
    }
    return entries;
  }

  static List<frb_config.ConfigSubagentRoleTierDto>?
      _extractSubagentRoleTierEntries(
    Map<String, dynamic> map,
    void Function()? onFieldCorrupted,
  ) {
    final List<dynamic>? rawList = extractField<List<dynamic>>(
      map,
      'subagentRoleTiers',
      onFieldCorrupted,
    );
    if (rawList == null) {
      return null;
    }
    final List<frb_config.ConfigSubagentRoleTierDto> entries =
        <frb_config.ConfigSubagentRoleTierDto>[];
    for (final Object? item in rawList) {
      if (item is! Map<String, dynamic> ||
          item['role'] is! String ||
          item['slot'] is! String) {
        onFieldCorrupted?.call();
        continue;
      }
      final String role = (item['role'] as String).trim();
      final String slot = (item['slot'] as String).trim();
      if (role.isEmpty || slot.isEmpty) {
        onFieldCorrupted?.call();
        continue;
      }
      entries.add(
        frb_config.ConfigSubagentRoleTierDto(role: role, slot: slot),
      );
    }
    return entries;
  }

  /// Immutably clones a [frb_config.ConfigOverviewDto] with overridden fields,
  /// updating TOML representations in sync.
  static frb_config.ConfigOverviewDto copyDto(
    frb_config.ConfigOverviewDto dto, {
    String? tomlText,
    String? themeMode,
    bool? onboardingCompleted,
    String? settingsLastCategory,
    int? workbenchLeftRailWidthPx,
    PlatformInt64? workbenchLeftRailWidth,
    bool clearWorkbenchLeftRailWidth = false,
    frb_config.ConfigSessionMode? defaultSessionMode,
    String? ttsResponseMode,
    String? defaultBackend,
    String? remoteEndpoint,
    bool clearRemoteEndpoint = false,
    String? remoteDefaultModel,
    bool clearRemoteDefaultModel = false,
    String? remoteProvider,
    bool clearRemoteProvider = false,
    String? remoteResolvedEndpoint,
    bool clearRemoteResolvedEndpoint = false,
    List<frb_config.ConfigRemoteModelEntryDto>? remoteModels,
    int? maxContextLength,
    List<String>? allowedModels,
    bool? allowAgentConfigEdit,
    List<frb_config.ConfigToolEntryDto>? enabledTools,
    List<frb_config.ConfigMcpServerEntryDto>? mcpServers,
    List<frb_config.ConfigExtEntryDto>? extEntries,
    String? autoresumePolicy,
    double? temperature,
    double? topP,
    int? maxOutputTokens,
    BigInt? seed,
    bool clearSeed = false,
    String? activePreset,
    bool? microphonePermissionGranted,
    bool? backgroundServicePermissionGranted,
    String? mcpJsonText,
    frb_config.ConfigShellSectionDto? shell,
    frb_config.ConfigTrajectoryMaintenanceDto? trajectoryMaintenance,
    frb_config.ConfigPythonSandboxDto? pythonSandbox,
    frb_config.ConfigPolicySectionDto? policy,
    frb_config.ConfigSandboxSectionDto? sandbox,
    frb_config.ConfigSchedulingSectionDto? scheduling,
    String? wgpuShaderBounds,
    frb_config.ConfigEngineMoeDto? engineMoe,
    frb_config.ConfigAgentTunablesDto? agentTunables,
    List<frb_config.ConfigActiveTierEntryDto>? activeModelTiers,
    List<frb_config.ConfigSubagentRoleTierDto>? subagentRoleTiers,
    String? orchestratorSubagentMode,
  }) {
    final List<String> resolvedAllowedModels =
        allowedModels ?? dto.allowedModels;
    final String baseToml = tomlText ?? dto.tomlText;
    String resolvedToml = allowedModels != null
        ? updateAllowedModelsInToml(baseToml, resolvedAllowedModels)
        : baseToml;
    if (ttsResponseMode != null) {
      resolvedToml = upsertSectionKey(
        resolvedToml,
        'voice',
        'tts_response_mode',
        '"$ttsResponseMode"',
      );
    }
    if (orchestratorSubagentMode != null) {
      resolvedToml = upsertSectionKey(
        resolvedToml,
        ModelsBackendConstants.modelTiersTomlSection,
        ModelsBackendConstants.orchestratorSubagentModeTomlKey,
        '"$orchestratorSubagentMode"',
      );
    }
    if (wgpuShaderBounds != null) {
      resolvedToml = upsertSectionKey(
        resolvedToml,
        ModelsBackendConstants.engineTomlSection,
        ModelsBackendConstants.wgpuShaderBoundsTomlKey,
        '"$wgpuShaderBounds"',
      );
    }
    return frb_config.ConfigOverviewDto(
      tomlText: resolvedToml,
      mcpJsonText: mcpJsonText ?? dto.mcpJsonText,
      persistedPath: dto.persistedPath,
      storeKind: dto.storeKind,
      storeDescription: dto.storeDescription,
      themeMode: themeMode ?? dto.themeMode,
      onboardingCompleted: onboardingCompleted ?? dto.onboardingCompleted,
      settingsLastCategory: settingsLastCategory ?? dto.settingsLastCategory,
      workbenchLeftRailWidth: clearWorkbenchLeftRailWidth
          ? null
          : (workbenchLeftRailWidth ??
              (workbenchLeftRailWidthPx != null
                  ? PlatformInt64Util.from(workbenchLeftRailWidthPx)
                  : dto.workbenchLeftRailWidth)),
      defaultSessionMode: defaultSessionMode ?? dto.defaultSessionMode,
      ttsResponseMode: ttsResponseMode ?? dto.ttsResponseMode,
      defaultBackend: defaultBackend ?? dto.defaultBackend,
      remoteEndpoint:
          clearRemoteEndpoint ? null : (remoteEndpoint ?? dto.remoteEndpoint),
      remoteDefaultModel: clearRemoteDefaultModel
          ? null
          : (remoteDefaultModel ?? dto.remoteDefaultModel),
      remoteProvider:
          clearRemoteProvider ? null : (remoteProvider ?? dto.remoteProvider),
      remoteResolvedEndpoint: clearRemoteResolvedEndpoint
          ? null
          : (remoteResolvedEndpoint ?? dto.remoteResolvedEndpoint),
      remoteModels: remoteModels ?? dto.remoteModels,
      maxContextLength: maxContextLength ?? dto.maxContextLength,
      allowedModels: resolvedAllowedModels,
      allowAgentConfigEdit: allowAgentConfigEdit ?? dto.allowAgentConfigEdit,
      enabledTools: enabledTools ?? dto.enabledTools,
      mcpServers: mcpServers ?? dto.mcpServers,
      autoresumePolicy: autoresumePolicy ?? dto.autoresumePolicy,
      temperature: temperature ?? dto.temperature,
      topP: topP ?? dto.topP,
      maxOutputTokens: maxOutputTokens ?? dto.maxOutputTokens,
      seed: clearSeed ? null : (seed ?? dto.seed),
      activePreset: activePreset ?? dto.activePreset,
      microphonePermissionGranted:
          microphonePermissionGranted ?? dto.microphonePermissionGranted,
      backgroundServicePermissionGranted: backgroundServicePermissionGranted ??
          dto.backgroundServicePermissionGranted,
      provenance: dto.provenance,
      extEntries: extEntries ?? dto.extEntries,
      shell: shell ?? dto.shell,
      trajectoryMaintenance: trajectoryMaintenance ?? dto.trajectoryMaintenance,
      pythonSandbox: pythonSandbox ?? dto.pythonSandbox,
      policy: policy ?? dto.policy,
      sandbox: sandbox ?? dto.sandbox,
      activeModelTiers: activeModelTiers ?? dto.activeModelTiers,
      subagentRoleTiers: subagentRoleTiers ?? dto.subagentRoleTiers,
      orchestratorSubagentMode: orchestratorSubagentMode ??
          (tomlText != null
              ? parseOrchestratorSubagentModeFromToml(resolvedToml)
              : dto.orchestratorSubagentMode),
      scheduling: scheduling ??
          (tomlText != null
              ? parseSchedulingFromToml(resolvedToml)
              : dto.scheduling),
      wgpuShaderBounds: wgpuShaderBounds ??
          (tomlText != null
              ? parseWgpuShaderBoundsFromToml(resolvedToml)
              : dto.wgpuShaderBounds),
      engineMoe: engineMoe ??
          (tomlText != null
              ? parseEngineMoeFromToml(resolvedToml)
              : dto.engineMoe),
      agentTunables: agentTunables ??
          (tomlText != null
              ? parseAgentTunablesFromToml(resolvedToml)
              : dto.agentTunables),
    );
  }
}
