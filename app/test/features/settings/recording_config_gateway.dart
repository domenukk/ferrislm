import 'dart:async';

import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart'
    hide ConfigSchedulingSectionDto, ConfigEngineMoeDto, ConfigAgentTunablesDto;
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';

/// In-memory stand-in for the Rust config store used to drive the notifier deterministically.
///
/// It is a test double for the *transport*, not for the data: every snapshot handed out is a
/// complete [ConfigOverviewDto] the notifier must project verbatim. [reduce] plays the role of
/// the Rust `ConfigPatch::apply_to` for the patch kinds a test exercises.
final class RecordingConfigGateway implements SettingsConfigGateway {
  RecordingConfigGateway({
    required this.current,
    this.reduce = reduceCommonPatches,
  });

  /// Snapshot returned by the next [snapshot] / [apply] call.
  ConfigOverviewDto current;

  /// Error thrown by [snapshot] while set.
  SettingsConfigError? snapshotError;

  /// Error thrown by [apply] while set.
  SettingsConfigError? applyError;

  /// Applies a patch to a snapshot the way Rust would.
  final ConfigOverviewDto Function(ConfigOverviewDto, SettingsPatch) reduce;

  /// Every patch handed to [apply], in order.
  final List<SettingsPatch> applied = <SettingsPatch>[];

  /// Broadcasts from "other writers" (CLI, agent, external editor).
  final StreamController<ConfigOverviewDto> external =
      StreamController<ConfigOverviewDto>.broadcast();

  /// How often [updates] was subscribed.
  int updatesSubscriptions = 0;

  @override
  Future<ConfigOverviewDto> snapshot() async {
    final SettingsConfigError? error = snapshotError;
    if (error != null) {
      throw error;
    }
    return current;
  }

  @override
  Future<ConfigOverviewDto> apply(SettingsPatch patch) async {
    applied.add(patch);
    final SettingsConfigError? error = applyError;
    if (error != null) {
      throw error;
    }
    current = reduce(current, patch);
    return current;
  }

  @override
  Stream<ConfigOverviewDto> updates() {
    updatesSubscriptions++;
    return external.stream;
  }

  /// Reducer covering the patch kinds the settings tests exercise.
  static ConfigOverviewDto reduceCommonPatches(
    ConfigOverviewDto dto,
    SettingsPatch patch,
  ) {
    return switch (patch) {
      AutoresumePatch(:final policy) => copyDto(
          dto,
          autoresumePolicy: policy.wireName,
        ),
      ThemeModePatch(:final mode) => copyDto(dto, themeMode: mode.wireName),
      TtsResponseModePatch(:final mode) => copyDto(
          dto,
          ttsResponseMode: mode.wireName,
          tomlText: _withVoiceLine(dto.tomlText, mode.wireName),
          provenance: <ConfigProvenanceItemDto>[
            for (final ConfigProvenanceItemDto item in dto.provenance)
              if (item.key != voiceTtsResponseModeKey) item,
            const ConfigProvenanceItemDto(
              key: voiceTtsResponseModeKey,
              layer: userLayer,
            ),
          ],
        ),
      SamplingTemperaturePatch(:final value) => copyDto(
          dto,
          temperature: value,
        ),
      SamplingTopPPatch(:final value) => copyDto(
          dto,
          topP: value,
        ),
      SamplingMaxOutputTokensPatch(:final tokens) => copyDto(
          dto,
          maxOutputTokens: tokens,
        ),
      SamplingSeedPatch(:final seed) => copyDto(
          dto,
          seed: seed != null ? BigInt.from(seed) : null,
          clearSeed: seed == null,
        ),
      ActivePresetPatch(:final presetId) => copyDto(
          dto,
          activePreset: presetId,
        ),
      MicrophonePermissionPatch(:final granted) => copyDto(
          dto,
          microphonePermissionGranted: granted,
        ),
      BackgroundServicePermissionPatch(:final granted) => copyDto(
          dto,
          backgroundServicePermissionGranted: granted,
        ),
      LocalMaxContextPatch(:final tokens) => copyDto(
          dto,
          maxContextLength: tokens,
          tomlText: _upsertTomlKeyInSection(
            dto.tomlText,
            'backends.local',
            'max_context',
            '$tokens',
          ),
        ),
      AllowAgentConfigEditPatch(:final allow) => copyDto(
          dto,
          allowAgentConfigEdit: allow,
        ),
      ToolEnabledPatch(:final tool, :final enabled) => copyDto(
          dto,
          enabledTools: <ConfigToolEntryDto>[
            for (final ConfigToolEntryDto entry in dto.enabledTools)
              if (entry.name != tool &&
                  !(tool == 'shell_exec' && entry.name == 'shell') &&
                  !(tool == 'shell' && entry.name == 'shell_exec'))
                entry,
            ConfigToolEntryDto(name: tool, enabled: enabled),
            if (tool == 'shell_exec')
              ConfigToolEntryDto(name: 'shell', enabled: enabled),
            if (tool == 'shell')
              ConfigToolEntryDto(name: 'shell_exec', enabled: enabled),
          ],
        ),
      McpServerEnabledPatch(:final serverId, :final enabled) => copyDto(
          dto,
          mcpServers: <ConfigMcpServerEntryDto>[
            for (final ConfigMcpServerEntryDto server in dto.mcpServers)
              if (server.id == serverId)
                ConfigMcpServerEntryDto(
                  id: server.id,
                  enabled: enabled,
                  transportSummary: server.transportSummary,
                )
              else
                server,
          ],
        ),
      DefaultSessionModePatch(:final mode) => copyDto(
          dto,
          defaultSessionMode: mode.configSessionMode,
        ),
      SessionEphemeralPatch(:final ephemeral) => copyDto(
          dto,
          extEntries: <ConfigExtEntryDto>[
            for (final ConfigExtEntryDto entry in dto.extEntries)
              if (entry.key != AgentConfig.sessionEphemeralExtKey) entry,
            if (ephemeral)
              const ConfigExtEntryDto(
                key: AgentConfig.sessionEphemeralExtKey,
                valueDisplay: AgentConfig.sessionEphemeralTrueLiteral,
                isDeclared: true,
              ),
          ],
          tomlText: AgentConfig.updateSessionEphemeralInToml(
            dto.tomlText,
            ephemeral,
          ),
        ),
      SettingsLastCategoryPatch(:final category) => copyDto(
          dto,
          settingsLastCategory: category.name,
        ),
      AllowedModelsPatch(:final models) => copyDto(dto, allowedModels: models),
      TrajectoryMaintenancePatch(:final config) => copyDto(
          dto,
          tomlText: config.applyToTomlText(dto.tomlText),
        ),
      PythonToolsSandboxPatch(:final config) => copyDto(
          dto,
          tomlText: config.applyToTomlText(dto.tomlText),
        ),
      RawTomlPatch(:final toml) => copyDto(
          dto,
          tomlText: toml,
        ),
      ImportMcpJsonPatch(:final json) => copyDto(
          dto,
          mcpJsonText: json,
        ),
      ShellCommandPatternsPatch(:final patterns) => copyDto(
          dto,
          shell: ConfigShellSectionDto(
            useInternalShell: dto.shell.useInternalShell,
            compiledWithInternalShell: dto.shell.compiledWithInternalShell,
            fullShell: dto.shell.fullShell,
            timeoutSecs: dto.shell.timeoutSecs,
            maxOutputBytes: dto.shell.maxOutputBytes,
            allowedCommands: List<String>.unmodifiable(patterns),
            deniedCommands: dto.shell.deniedCommands,
          ),
          tomlText: _upsertTomlKeyInSection(
            dto.tomlText,
            'shell',
            'command_patterns',
            _formatTomlArray(patterns),
          ),
        ),
      PolicyClassDecisionPatch(:final className, :final decision) => copyDto(
          dto,
          policy: ConfigPolicySectionDto(
            classDecisions: <ConfigPolicyDecisionEntryDto>[
              for (final ConfigPolicyDecisionEntryDto entry
                  in dto.policy.classDecisions)
                if (entry.key != className) entry,
              ConfigPolicyDecisionEntryDto(
                key: className,
                decision: decision.wireName,
              ),
            ],
            toolOverrides: dto.policy.toolOverrides,
            allowlistFiles: dto.policy.allowlistFiles,
            allowlistDirectories: dto.policy.allowlistDirectories,
          ),
          tomlText: _upsertTomlKeyInSection(
            dto.tomlText,
            'policy',
            className,
            '"${decision.wireName}"',
          ),
        ),
      PolicyToolOverridePatch(:final tool, :final decision) => copyDto(
          dto,
          policy: ConfigPolicySectionDto(
            classDecisions: dto.policy.classDecisions,
            toolOverrides: <ConfigPolicyDecisionEntryDto>[
              for (final ConfigPolicyDecisionEntryDto entry
                  in dto.policy.toolOverrides)
                if (entry.key != tool) entry,
              ConfigPolicyDecisionEntryDto(
                key: tool,
                decision: decision.wireName,
              ),
            ],
            allowlistFiles: dto.policy.allowlistFiles,
            allowlistDirectories: dto.policy.allowlistDirectories,
          ),
          tomlText: _upsertTomlKeyInSection(
            dto.tomlText,
            'policy.tool_overrides',
            tool,
            '"${decision.wireName}"',
          ),
        ),
      PolicyAllowlistFilesPatch(:final files) => copyDto(
          dto,
          policy: ConfigPolicySectionDto(
            classDecisions: dto.policy.classDecisions,
            toolOverrides: dto.policy.toolOverrides,
            allowlistFiles: List<String>.unmodifiable(files),
            allowlistDirectories: dto.policy.allowlistDirectories,
          ),
          tomlText: _upsertTomlKeyInSection(
            dto.tomlText,
            'filesystem.allowlist',
            'files',
            _formatTomlArray(files),
          ),
        ),
      PolicyAllowlistDirectoriesPatch(:final directories) => copyDto(
          dto,
          policy: ConfigPolicySectionDto(
            classDecisions: dto.policy.classDecisions,
            toolOverrides: dto.policy.toolOverrides,
            allowlistFiles: dto.policy.allowlistFiles,
            allowlistDirectories: List<String>.unmodifiable(directories),
          ),
          tomlText: _upsertTomlKeyInSection(
            dto.tomlText,
            'filesystem.allowlist',
            'directories',
            _formatTomlArray(directories),
          ),
        ),
      SandboxAllowLanPatch(:final allowLan) => copyDto(
          dto,
          sandbox: ConfigSandboxSectionDto(
            allowLan: allowLan,
            maxToolMemoryMb: dto.sandbox.maxToolMemoryMb,
            maxPythonSuspensions: dto.sandbox.maxPythonSuspensions,
            maxTraversalEntries: dto.sandbox.maxTraversalEntries,
          ),
          tomlText: _upsertTomlKeyInSection(
            dto.tomlText,
            'network',
            'allow_lan_access',
            '$allowLan',
          ),
        ),
      SandboxLimitsPatch(
        :final maxToolMemoryMb,
        :final maxPythonSuspensions,
        :final maxTraversalEntries,
      ) =>
        copyDto(
          dto,
          sandbox: ConfigSandboxSectionDto(
            allowLan: dto.sandbox.allowLan,
            maxToolMemoryMb: BigInt.from(maxToolMemoryMb),
            maxPythonSuspensions: BigInt.from(maxPythonSuspensions),
            maxTraversalEntries: BigInt.from(maxTraversalEntries),
          ),
          tomlText: _upsertTomlKeyInSection(
            _upsertTomlKeyInSection(
              _upsertTomlKeyInSection(
                dto.tomlText,
                'policy',
                'max_tool_memory_mb',
                '$maxToolMemoryMb',
              ),
              'policy',
              'max_python_suspensions',
              '$maxPythonSuspensions',
            ),
            'policy',
            'max_traversal_entries',
            '$maxTraversalEntries',
          ),
        ),
      McpServerExposureScopePatch(:final scope) => copyDto(
          dto,
          tomlText: BrowserSettingsConfigGateway.updateMcpExposureScopeInToml(
            dto.tomlText,
            scope,
          ),
        ),
      McpServerAuthTokenPatch(:final token) => copyDto(
          dto,
          tomlText: BrowserSettingsConfigGateway.updateMcpAuthTokenInToml(
            dto.tomlText,
            token,
          ),
        ),
      final DefaultBackendPatch backendPatch => copyDto(
          dto,
          defaultBackend: backendPatch.effectiveRoutingTarget,
        ),
      RemoteEndpointPatch(:final endpoint) => copyDto(
          dto,
          remoteEndpoint: endpoint,
        ),
      RemoteDefaultModelPatch(:final model) => copyDto(
          dto,
          remoteDefaultModel: model,
          clearRemoteDefaultModel: model == null || model.trim().isEmpty,
        ),
      RemoteProviderPatch(:final provider) => copyDto(
          dto,
          remoteProvider: provider,
          clearRemoteProvider: provider == null || provider.trim().isEmpty,
        ),
      OrchestratorSubagentModePatch(:final mode) => copyDto(
          dto,
          orchestratorSubagentMode: mode.wireName,
          tomlText: _upsertTomlKeyInSection(
            dto.tomlText,
            'model_tiers',
            'orchestrator_subagent_mode',
            '"${mode.wireName}"',
          ),
        ),
      WgpuShaderBoundsPatch(:final policy) => copyDto(
          dto,
          wgpuShaderBounds: policy.wireName,
          tomlText: _upsertTomlKeyInSection(
            dto.tomlText,
            'engine',
            'wgpu_shader_bounds',
            '"${policy.wireName}"',
          ),
        ),
      _ => dto,
    };
  }
}

String _formatTomlArray(List<String> values) {
  if (values.isEmpty) {
    return '[]';
  }
  return '[${values.map((String s) => '"$s"').join(', ')}]';
}

String _upsertTomlKeyInSection(
  String toml,
  String section,
  String key,
  String formattedValue,
) {
  final String escapedSection = RegExp.escape(section);
  final RegExp sectionPattern = RegExp(
    '(?<=^|\\n)\\[$escapedSection\\]\\n([\\s\\S]*?)(?=\\n\\[|\\z)',
  );
  final RegExpMatch? match = sectionPattern.firstMatch(toml);
  if (match == null) {
    return '${toml.trimRight()}\n\n[$section]\n$key = $formattedValue\n';
  }
  final String body = match.group(1) ?? '';
  final RegExp keyPattern = RegExp(
    '(?<=^|\\n)\\s*${RegExp.escape(key)}\\s*=\\s*[^\\n]*',
  );
  final String updatedBody = keyPattern.hasMatch(body)
      ? body.replaceFirst(keyPattern, '$key = $formattedValue')
      : '${body.trimRight()}${body.trim().isEmpty ? '' : '\n'}$key = $formattedValue\n';
  return toml.replaceRange(
    match.start,
    match.end,
    '[$section]\n$updatedBody',
  );
}

/// Copies [dto] with selected fields replaced.
ConfigOverviewDto copyDto(
  ConfigOverviewDto dto, {
  String? persistedPath,
  String? storeKind,
  String? autoresumePolicy,
  String? themeMode,
  double? temperature,
  double? topP,
  int? maxOutputTokens,
  BigInt? seed,
  bool clearSeed = false,
  String? activePreset,
  String? ttsResponseMode,
  bool? allowAgentConfigEdit,
  List<ConfigToolEntryDto>? enabledTools,
  List<ConfigMcpServerEntryDto>? mcpServers,
  String? mcpJsonText,
  String? tomlText,
  ConfigSessionMode? defaultSessionMode,
  String? settingsLastCategory,
  String? defaultBackend,
  String? remoteEndpoint,
  bool clearRemoteEndpoint = false,
  String? remoteDefaultModel,
  bool clearRemoteDefaultModel = false,
  String? remoteProvider,
  bool clearRemoteProvider = false,
  String? remoteResolvedEndpoint,
  bool clearRemoteResolvedEndpoint = false,
  List<ConfigRemoteModelEntryDto>? remoteModels,
  int? maxContextLength,
  List<String>? allowedModels,
  String? storeDescription,
  List<ConfigExtEntryDto>? extEntries,
  bool? microphonePermissionGranted,
  bool? backgroundServicePermissionGranted,
  List<ConfigProvenanceItemDto>? provenance,
  ConfigShellSectionDto? shell,
  ConfigTrajectoryMaintenanceDto? trajectoryMaintenance,
  ConfigPythonSandboxDto? pythonSandbox,
  ConfigPolicySectionDto? policy,
  ConfigSandboxSectionDto? sandbox,
  List<ConfigActiveTierEntryDto>? activeModelTiers,
  List<ConfigSubagentRoleTierDto>? subagentRoleTiers,
  String? orchestratorSubagentMode,
  ConfigSchedulingSectionDto? scheduling,
  String? wgpuShaderBounds,
  ConfigEngineMoeDto? engineMoe,
  ConfigAgentTunablesDto? agentTunables,
  bool? onboardingCompleted,
  PlatformInt64? workbenchLeftRailWidth,
}) {
  return ConfigOverviewDto(
    tomlText: tomlText ?? dto.tomlText,
    mcpJsonText: mcpJsonText ?? dto.mcpJsonText,
    persistedPath: persistedPath ?? dto.persistedPath,
    storeKind: storeKind ?? dto.storeKind,
    storeDescription: storeDescription ?? dto.storeDescription,
    themeMode: themeMode ?? dto.themeMode,
    onboardingCompleted: onboardingCompleted ?? dto.onboardingCompleted,
    settingsLastCategory: settingsLastCategory ?? dto.settingsLastCategory,
    workbenchLeftRailWidth:
        workbenchLeftRailWidth ?? dto.workbenchLeftRailWidth,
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
    allowedModels: allowedModels ?? dto.allowedModels,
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
    provenance: provenance ?? dto.provenance,
    extEntries: extEntries ?? dto.extEntries,
    shell: shell ?? dto.shell,
    trajectoryMaintenance: trajectoryMaintenance ?? dto.trajectoryMaintenance,
    pythonSandbox: pythonSandbox ?? dto.pythonSandbox,
    policy: policy ?? dto.policy,
    sandbox: sandbox ?? dto.sandbox,
    activeModelTiers: activeModelTiers ?? dto.activeModelTiers,
    subagentRoleTiers: subagentRoleTiers ?? dto.subagentRoleTiers,
    orchestratorSubagentMode:
        orchestratorSubagentMode ?? dto.orchestratorSubagentMode,
    scheduling: scheduling ?? dto.scheduling,
    wgpuShaderBounds: wgpuShaderBounds ?? dto.wgpuShaderBounds,
    engineMoe: engineMoe ?? dto.engineMoe,
    agentTunables: agentTunables ?? dto.agentTunables,
  );
}

/// Dotted key of the spoken-response policy in `agent.toml`.
const String voiceTtsResponseModeKey = 'voice.tts_response_mode';

/// Precedence layer name Rust reports for values written by the UI.
const String userLayer = 'user';

/// Re-renders the `[voice]` table of [toml] with [wire] the way the Rust store serialises it.
String _withVoiceLine(String toml, String wire) {
  final RegExp existing = RegExp(r'tts_response_mode\s*=\s*"[^"]*"');
  final String line = 'tts_response_mode = "$wire"';
  if (existing.hasMatch(toml)) {
    return toml.replaceFirst(existing, line);
  }
  return '$toml[voice]\n$line\n';
}

/// A complete, realistic snapshot to start tests from.
final ConfigOverviewDto baseConfigDto = ConfigOverviewDto(
  tomlText: 'schema_version = 1\n',
  mcpJsonText: '{"mcpServers":{}}',
  persistedPath: '/tmp/agent.toml',
  storeKind: 'File',
  storeDescription: 'agent.toml at /tmp/agent.toml',
  themeMode: 'lights_out',
  onboardingCompleted: true,
  settingsLastCategory: 'assistant',
  defaultSessionMode: ConfigSessionMode.standard,
  ttsResponseMode: 'always_enabled',
  defaultBackend: 'remote',
  remoteEndpoint: 'http://inference.internal:8084',
  remoteModels: <ConfigRemoteModelEntryDto>[],
  maxContextLength: 8192,
  allowedModels: <String>['edge0-8b'],
  allowAgentConfigEdit: false,
  enabledTools: <ConfigToolEntryDto>[
    ConfigToolEntryDto(name: 'calculator', enabled: true),
    ConfigToolEntryDto(name: 'shell', enabled: true),
  ],
  mcpServers: <ConfigMcpServerEntryDto>[
    ConfigMcpServerEntryDto(
      id: 'docs',
      enabled: true,
      transportSummary: 'http: https://docs.example/mcp',
    ),
  ],
  autoresumePolicy: 'resume_prompt',
  temperature: 0.3,
  topP: 0.8,
  maxOutputTokens: 2048,
  activePreset: 'coder',
  microphonePermissionGranted: true,
  backgroundServicePermissionGranted: false,
  provenance: <ConfigProvenanceItemDto>[
    ConfigProvenanceItemDto(key: 'routing.default', layer: 'user'),
  ],
  extEntries: <ConfigExtEntryDto>[],
  activeModelTiers: <ConfigActiveTierEntryDto>[],
  subagentRoleTiers: <ConfigSubagentRoleTierDto>[],
  orchestratorSubagentMode: 'auto',
  shell: ConfigShellSectionDto(
    useInternalShell: true,
    compiledWithInternalShell: true,
    fullShell: false,
    timeoutSecs: BigInt.from(30),
    maxOutputBytes: BigInt.from(1048576),
    allowedCommands: <String>[],
    deniedCommands: <String>[],
  ),
  trajectoryMaintenance: ConfigTrajectoryMaintenanceDto(
    compressAfterDays: 7,
    compressionMode: 'balanced',
    retentionDays: 30,
    maxRetainedConversations: 100,
    artifactCleanupPolicy: 'auto',
    artifactRetentionDays: 30,
    maxArtifactVersions: 5,
    pruneUnreferencedAttachments: true,
    preserveBookmarkedConversations: true,
    maintenanceBatchSize: BigInt.from(10),
  ),
  pythonSandbox: ConfigPythonSandboxDto(
    pythonEnableRequests: false,
    pythonEnableVfs: false,
    pythonEnabledTools: <ConfigToolEntryDto>[],
  ),
  policy: ConfigPolicySectionDto(
    classDecisions: <ConfigPolicyDecisionEntryDto>[],
    toolOverrides: <ConfigPolicyDecisionEntryDto>[],
    allowlistFiles: <String>[],
    allowlistDirectories: <String>[],
  ),
  sandbox: ConfigSandboxSectionDto(
    allowLan: false,
    maxToolMemoryMb: BigInt.from(512),
    maxPythonSuspensions: BigInt.from(5),
    maxTraversalEntries: BigInt.from(10000),
  ),
  scheduling: ConfigSchedulingSectionDto(
    quantumTokens: BigInt.from(1024),
    interactiveWeight: 1,
    backgroundWeight: 1,
    bulkWeight: 1,
  ),
  wgpuShaderBounds: 'checked',
  engineMoe: ConfigEngineMoeDto(
    minK: BigInt.from(1),
    maxK: BigInt.from(2),
    localityBiasDelta: 0.0,
    maxColdExpertsPerLayer: BigInt.from(2),
    singletonMissWeightFloor: 0.0,
  ),
  agentTunables: ConfigAgentTunablesDto(
    maxTurnSteps: BigInt.from(25),
    toolTimeoutSecs: BigInt.from(30),
    asyncUpgradeThresholdMs: BigInt.from(500),
  ),
);
