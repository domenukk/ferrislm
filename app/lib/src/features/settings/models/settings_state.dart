import 'mcp_server_ui_model.dart';
export 'mcp_server_ui_model.dart';
import '../../../core/constants/app_constants.dart';
import '../../../core/constants/models_backend_constants.dart';
import '../../../core/services/tts_service.dart';
import '../../../core/theme/app_theme_mode.dart';
import '../../../rust/api/config.dart';
import '../data/autoresume_policy.dart';
import '../data/settings_config_error.dart';
import '../data/settings_patch.dart';
import '../data/toml_config_mutator.dart';
import '../presentation/backend_picker.dart';
import 'builtin_tool_name.dart';

/// UI representation of an `[ext]` table entry.
class ConfigExtEntryUiModel {
  final String key;
  final String valueDisplay;
  final bool isDeclared;

  const ConfigExtEntryUiModel({
    required this.key,
    required this.valueDisplay,
    required this.isDeclared,
  });

  ConfigExtEntryUiModel copyWith({
    String? key,
    String? valueDisplay,
    bool? isDeclared,
  }) {
    return ConfigExtEntryUiModel(
      key: key ?? this.key,
      valueDisplay: valueDisplay ?? this.valueDisplay,
      isDeclared: isDeclared ?? this.isDeclared,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigExtEntryUiModel &&
          runtimeType == other.runtimeType &&
          key == other.key &&
          valueDisplay == other.valueDisplay &&
          isDeclared == other.isDeclared;

  @override
  int get hashCode =>
      key.hashCode ^ valueDisplay.hashCode ^ isDeclared.hashCode;
}

/// Settings domain model holding backend configurations, preset selections, permissions,
/// spoken response policy (`TtsResponseMode`), allowed models allowlist (`allowedModels`),
/// MCP server configuration (`mcpJsonText`, `mcpServers`), tool enablement (`enabledTools`),
/// Python sandbox tool configuration (`pythonToolsSandbox`),
/// agent self-configuration (`allowAgentConfigEdit`), and the Rust-resolved `agent.toml` snapshot.
class SettingsState {
  static const String defaultRustConfigPath = '~/.config/ferrislm/agent.toml';
  static const String defaultMcpJsonText = '{\n  "mcpServers": {}\n}';

  final bool isRemoteBackend;
  final InferenceBackendMode? _backendMode;
  final String remoteBackendId;
  final String remoteUrl;
  final String remoteDefaultModel;
  final String? remoteProvider;
  final String? remoteResolvedEndpoint;
  final String bearerToken;
  final bool demoMode;
  final String activePreset;
  final List<String> availablePresets;
  final Map<String, bool> toolPermissions;
  final int storageUsageBytes;

  /// `[backends.local].max_context`; `null` while unset (the engine's own limit applies and
  /// is reported through `BackendCaps.maxContextLength`).
  final int? maxContextLength;
  final List<int> availableContextLengths;
  final double temperature;
  final double topP;
  final int maxOutputTokens;
  final int? seed;
  final TtsResponseMode ttsResponseMode;
  final List<String> allowedModels;
  final bool allowAgentConfigEdit;
  final Map<String, bool> enabledTools;
  final PythonToolsSandboxConfig pythonToolsSandbox;
  final String mcpJsonText;
  final Map<String, McpServerUiModel> mcpServers;
  final String rustConfigToml;
  final String rustConfigPath;
  final String rustConfigStoreKind;
  final String rustConfigStoreDescription;
  final Map<String, String> rustConfigProvenance;
  final List<ConfigExtEntryUiModel> extEntries;
  final bool hasCompletedOnboarding;
  final bool microphonePermissionGranted;
  final bool backgroundServicePermissionGranted;

  /// `[ext] ui.theme_mode`; [AppThemeMode.unsetDefault] while the key is absent.
  final AppThemeMode themeMode;

  /// `[session].autoresume`; `null` until the first Rust snapshot has been projected, because
  /// the built-in default is chosen per host platform by Rust.
  final AutoresumePolicy? autoresumePolicy;

  /// `[session]` trajectory compression, artifact cleanup, and retention policy.
  final TrajectoryMaintenanceConfig trajectoryMaintenance;

  /// `[model_tiers].orchestrator_subagent_mode` (`L194.B`).
  final OrchestratorSubagentModeOption orchestratorSubagentMode;

  /// `[engine].wgpu_shader_bounds` (`L192.B`).
  final WgpuShaderBoundsOption wgpuShaderBounds;

  final ConfigOverviewDto? overviewDto;
  final ConfigOverviewSnapshot? snapshot;

  /// Active inference backend mode.
  InferenceBackendMode get backendMode {
    if (_backendMode != null) {
      return _backendMode;
    }
    return isRemoteBackend
        ? InferenceBackendMode.remoteServer
        : InferenceBackendMode.localOnDevice;
  }

  /// `[mcp].server_exposure_scope` (`disabled`, `unix_socket_only`, `loopback_only`, `general`).
  final McpServerExposureScopeUi mcpServerExposureScope;

  /// `[mcp].server_auth_token` (optional dedicated MCP JSON-RPC authentication token).
  final String mcpServerAuthToken;

  /// Whether `[shell].use_internal_shell` is active (defaults to `true` for safe in-memory virtual shell).
  final bool shellUseInternalShell;

  /// Whether `[security].redact_secrets_in_logs` is enabled (`L151.B.2`).
  final bool redactSecretsInLogs;

  /// Whether `[shell].enabled_on_mobile` is enabled (`L151.B.2`).
  final bool shellEnabledOnMobile;

  /// Whether `[shell].termux_bridge_enabled` is enabled (Android Termux `$PREFIX` & `RUN_COMMAND` `apt`/`pkg` bridge).
  final bool shellTermuxBridgeEnabled;

  /// `[shell].default_engine` (`auto`, `internal`, `system`, `termux`) (`L151.B.2`).
  final String shellDefaultEngine;

  /// `[memory].coexistence_mode` (`max_performance`, `balanced_auto`, `coexist_friendly`) (`L151.B.3`).
  final String memoryCoexistenceMode;

  /// `[memory].custom_max_ram_bytes` override (`L151.B.3`).
  final int? customMaxRamBytes;

  /// `[memory].max_rss_gib` limit (`L151.B.3`).
  final int maxRssGib;

  /// `[memory].vram_headroom_mib` limit (`L151.B.3`).
  final int vramHeadroomMib;

  /// `[memory].class_s_chunk_size` limit (`L151.B.3`).
  final int classSChunkSize;

  /// Whether `[mcp].expose_builtin_tools_as_server` is enabled (`POST /mcp` & `flm mcp serve`).
  bool get exposeBuiltinToolsAsServer =>
      mcpServerExposureScope != McpServerExposureScopeUi.disabled;

  static String get defaultRemoteUrl {
    final host = Uri.base.host;
    if (host.isNotEmpty && host != '0.0.0.0') {
      return 'http://$host:8084';
    }
    return 'http://127.0.0.1:8084';
  }

  /// Dotted `agent.toml` keys named in [ConfigSnapshotInvalid] errors.
  static const String _ttsResponseModeKey = 'voice.tts_response_mode';
  static const String _themeModeKey = 'ext.ui.theme_mode';
  static const String _autoresumeKey = 'session.autoresume';
  static const String _seedKey = 'sampling.seed';

  /// Constructs a [SettingsState] projection from a canonical Rust [ConfigOverviewDto].
  ///
  /// Every persisted value comes from [dto]; only [bearerToken] (secure storage) and [demoMode]
  /// (debug-only, process lifetime) are supplied by the caller. Throws [ConfigSnapshotInvalid]
  /// when the DTO carries an enum wire value this UI does not know.
  factory SettingsState.fromDto(
    ConfigOverviewDto dto, {
    ConfigOverviewSnapshot? snapshot,
    String bearerToken = '',
    bool demoMode = false,
    SettingsState? fallbackState,
  }) {
    final bool isRemote =
        InferenceBackendMode.isRemoteRoutingTarget(dto.defaultBackend);
    final String resolvedRemoteBackendId = isRemote
        ? dto.defaultBackend.trim()
        : (fallbackState?.remoteBackendId ??
            InferenceBackendMode.remoteServer.wireName);
    final String? rawRemoteEndpoint = dto.remoteEndpoint?.trim();
    final String? resolvedRemoteEndpoint = dto.remoteResolvedEndpoint?.trim();
    final String effectiveRemoteUrl = (rawRemoteEndpoint != null &&
            rawRemoteEndpoint.isNotEmpty)
        ? dto.remoteEndpoint!
        : ((resolvedRemoteEndpoint != null && resolvedRemoteEndpoint.isNotEmpty)
            ? resolvedRemoteEndpoint
            : SettingsState.defaultRemoteUrl);
    final ConfigDtoProjectedFields proj = TomlConfigMutator.projectOverviewDto(
      dto,
      defaultRedactSecrets: fallbackState?.redactSecretsInLogs ?? true,
      defaultShellMobile: fallbackState?.shellEnabledOnMobile ?? false,
      defaultShellTermuxBridge:
          fallbackState?.shellTermuxBridgeEnabled ?? false,
      defaultShellEngine: fallbackState?.shellDefaultEngine ?? 'auto',
      defaultMemoryCoexistence:
          fallbackState?.memoryCoexistenceMode ?? 'balanced_auto',
      defaultCustomMaxRamBytes: fallbackState?.customMaxRamBytes,
      defaultMaxRssGib: fallbackState?.maxRssGib ?? 12,
      defaultVramHeadroomMib: fallbackState?.vramHeadroomMib ?? 512,
      defaultClassSChunkSize: fallbackState?.classSChunkSize ?? 4096,
    );
    return SettingsState(
      isRemoteBackend: isRemote,
      backendMode: isRemote
          ? InferenceBackendMode.remoteServer
          : InferenceBackendMode.localOnDevice,
      remoteBackendId: resolvedRemoteBackendId,
      remoteUrl: effectiveRemoteUrl,
      remoteDefaultModel: dto.remoteDefaultModel ?? '',
      remoteProvider: dto.remoteProvider,
      remoteResolvedEndpoint: dto.remoteResolvedEndpoint,
      bearerToken: bearerToken,
      demoMode: demoMode,
      activePreset: dto.activePreset,
      availablePresets: proj.presets,
      maxContextLength: dto.maxContextLength,
      temperature: dto.temperature,
      topP: dto.topP,
      maxOutputTokens: dto.maxOutputTokens,
      seed: _seedFromDto(dto.seed),
      ttsResponseMode: _ttsResponseModeFromDto(dto.ttsResponseMode),
      allowedModels: dto.allowedModels,
      allowAgentConfigEdit: dto.allowAgentConfigEdit,
      enabledTools: <String, bool>{
        for (final ConfigToolEntryDto t in dto.enabledTools) t.name: t.enabled,
      },
      pythonToolsSandbox: proj.pythonToolsSandbox,
      mcpJsonText: dto.mcpJsonText,
      mcpServers: <String, McpServerUiModel>{
        for (final ConfigMcpServerEntryDto s in dto.mcpServers)
          s.id: McpServerUiModel(
            id: s.id,
            enabled: s.enabled,
            transportSummary: s.transportSummary,
          ),
      },
      mcpServerExposureScope: proj.scope,
      mcpServerAuthToken: proj.token,
      shellUseInternalShell: dto.shell.useInternalShell,
      redactSecretsInLogs: proj.redactSecrets,
      shellEnabledOnMobile: proj.shellMobile,
      shellTermuxBridgeEnabled: proj.shellTermuxBridge,
      shellDefaultEngine: proj.shellEngine,
      memoryCoexistenceMode: proj.memoryCoexistence,
      customMaxRamBytes: proj.customMaxRamBytes,
      maxRssGib: proj.maxRssGib,
      vramHeadroomMib: proj.vramHeadroomMib,
      classSChunkSize: proj.classSChunkSize,
      rustConfigToml: dto.tomlText,
      rustConfigPath: dto.persistedPath.isNotEmpty
          ? dto.persistedPath
          : SettingsState.defaultRustConfigPath,
      rustConfigStoreKind: dto.storeKind,
      rustConfigStoreDescription: dto.storeDescription,
      rustConfigProvenance: <String, String>{
        for (final ConfigProvenanceItemDto i in dto.provenance) i.key: i.layer,
      },
      extEntries: <ConfigExtEntryUiModel>[
        for (final ConfigExtEntryDto e in dto.extEntries)
          ConfigExtEntryUiModel(
            key: e.key,
            valueDisplay: e.valueDisplay,
            isDeclared: e.isDeclared,
          ),
      ],
      hasCompletedOnboarding: dto.onboardingCompleted,
      microphonePermissionGranted: dto.microphonePermissionGranted,
      backgroundServicePermissionGranted:
          dto.backgroundServicePermissionGranted,
      themeMode: _themeModeFromDto(dto.themeMode),
      autoresumePolicy: _autoresumeFromDto(dto.autoresumePolicy),
      trajectoryMaintenance: proj.trajectoryMaintenance,
      orchestratorSubagentMode: _orchestratorSubagentModeFromDto(
        dto.orchestratorSubagentMode,
      ),
      wgpuShaderBounds: _wgpuShaderBoundsFromDto(dto.wgpuShaderBounds),
      overviewDto: dto,
      snapshot: snapshot,
    );
  }

  static TtsResponseMode _ttsResponseModeFromDto(String wire) {
    for (final TtsResponseMode mode in TtsResponseMode.values) {
      if (mode.wireName == wire) {
        return mode;
      }
    }
    throw ConfigSnapshotInvalid(key: _ttsResponseModeKey, value: wire);
  }

  static AppThemeMode _themeModeFromDto(String? wire) {
    if (wire == null) {
      return AppThemeMode.unsetDefault;
    }
    final AppThemeMode? parsed = AppThemeMode.tryParseWire(wire);
    if (parsed == null) {
      throw ConfigSnapshotInvalid(key: _themeModeKey, value: wire);
    }
    return parsed;
  }

  static AutoresumePolicy _autoresumeFromDto(String wire) {
    final AutoresumePolicy? parsed = AutoresumePolicy.tryParseWire(wire);
    if (parsed == null) {
      throw ConfigSnapshotInvalid(key: _autoresumeKey, value: wire);
    }
    return parsed;
  }

  static OrchestratorSubagentModeOption _orchestratorSubagentModeFromDto(
    String wire,
  ) {
    final OrchestratorSubagentModeOption? parsed =
        OrchestratorSubagentModeOption.tryParseWire(wire);
    if (parsed == null) {
      throw ConfigSnapshotInvalid(
        key: ModelsBackendConstants.orchestratorSubagentModeDotKey,
        value: wire,
      );
    }
    return parsed;
  }

  static WgpuShaderBoundsOption _wgpuShaderBoundsFromDto(String wire) {
    final WgpuShaderBoundsOption? parsed =
        WgpuShaderBoundsOption.tryParseWire(wire);
    if (parsed == null) {
      throw ConfigSnapshotInvalid(
        key: ModelsBackendConstants.wgpuShaderBoundsDotKey,
        value: wire,
      );
    }
    return parsed;
  }

  /// Rust caps the seed at `i64::MAX`, which is exactly the range a Dart `int` represents.
  static int? _seedFromDto(BigInt? seed) {
    if (seed == null) {
      return null;
    }
    if (!seed.isValidInt) {
      throw ConfigSnapshotInvalid(key: _seedKey, value: seed.toString());
    }
    return seed.toInt();
  }

  const SettingsState({
    bool? isRemoteBackend,
    InferenceBackendMode? backendMode,
    this.remoteBackendId = 'remote',
    this.remoteUrl = 'http://127.0.0.1:8084',
    this.remoteDefaultModel = '',
    this.remoteProvider,
    this.remoteResolvedEndpoint,
    this.bearerToken = '',
    this.demoMode = false,
    this.activePreset = TomlConfigMutator.defaultPresetWire,
    this.availablePresets = const <String>[
      TomlConfigMutator.defaultPresetWire,
    ],
    this.toolPermissions = const <String, bool>{
      'web_search': true,
      'calculator': true,
      'code_eval': false,
      'fs_read': true,
      'fs_write': false,
    },
    this.storageUsageBytes = 0,
    this.maxContextLength,
    this.availableContextLengths = AppConstants.supportedContextLengths,
    this.temperature = 0.7,
    this.topP = 0.9,
    this.maxOutputTokens = 4096,
    this.seed,
    this.ttsResponseMode = TtsResponseMode.whenInputWasStt,
    this.allowedModels = const <String>[],
    this.allowAgentConfigEdit = false,
    // Pre-snapshot placeholder: no tool has been projected yet. Effective enablement is
    // resolved by [isToolEnabled]; the tools UI is gated by `SettingsLoadState`.
    this.enabledTools = const <String, bool>{},
    this.pythonToolsSandbox = const PythonToolsSandboxConfig(),
    this.mcpJsonText = defaultMcpJsonText,
    this.mcpServers = const <String, McpServerUiModel>{},
    this.mcpServerExposureScope = McpServerExposureScopeUi.loopbackOnly,
    this.mcpServerAuthToken = '',
    this.shellUseInternalShell = true,
    this.redactSecretsInLogs = true,
    this.shellEnabledOnMobile = false,
    this.shellTermuxBridgeEnabled = false,
    this.shellDefaultEngine = 'auto',
    this.memoryCoexistenceMode = 'balanced_auto',
    this.customMaxRamBytes,
    this.maxRssGib = 12,
    this.vramHeadroomMib = 512,
    this.classSChunkSize = 4096,
    this.rustConfigToml = '',
    this.rustConfigPath = defaultRustConfigPath,
    this.rustConfigStoreKind = 'Filesystem',
    this.rustConfigStoreDescription = 'Filesystem ($defaultRustConfigPath)',
    this.rustConfigProvenance = const <String, String>{},
    this.extEntries = const <ConfigExtEntryUiModel>[],
    this.hasCompletedOnboarding = false,
    this.microphonePermissionGranted = false,
    this.backgroundServicePermissionGranted = true,
    this.themeMode = AppThemeMode.unsetDefault,
    this.autoresumePolicy,
    this.trajectoryMaintenance = const TrajectoryMaintenanceConfig(),
    this.orchestratorSubagentMode = OrchestratorSubagentModeOption.auto,
    this.wgpuShaderBounds = WgpuShaderBoundsOption.checked,
    this.overviewDto,
    this.snapshot,
  })  : _backendMode = backendMode,
        isRemoteBackend = isRemoteBackend ??
            (backendMode == InferenceBackendMode.remoteServer);

  /// Alias for activePreset matching preset identifier conventions.
  String get activePresetId => activePreset;

  /// Returns true if `modelId` is enabled in `allowedModels` for per-message overrides and subagents.
  bool isModelAllowed(String modelId) => allowedModels.contains(modelId);

  /// Effective enablement of [tool] under Rust's `ToolsConfig::is_tool_enabled` rule.
  ///
  /// `[tools].enabled_tools` only lists tools the user has explicitly toggled; a tool absent
  /// from the map is enabled by the Rust registry (`crates/flm-config/src/mcp.rs`). This is the
  /// only place the UI applies that rule.
  bool isToolEnabled(BuiltinToolName tool) {
    return switch (enabledTools[tool.wireName]) {
      final bool explicit => explicit,
      null => true,
    };
  }

  (InferenceBackendMode?, bool) _resolveBackendCopy(
    bool? isRemoteBackend,
    InferenceBackendMode? backendMode,
  ) {
    final InferenceBackendMode? resolvedMode = backendMode ??
        (isRemoteBackend != null
            ? (isRemoteBackend
                ? InferenceBackendMode.remoteServer
                : (_backendMode == InferenceBackendMode.webGpuBrowser
                    ? InferenceBackendMode.webGpuBrowser
                    : InferenceBackendMode.localOnDevice))
            : _backendMode);
    final bool resolvedIsRemote = isRemoteBackend ??
        (backendMode != null
            ? backendMode == InferenceBackendMode.remoteServer
            : this.isRemoteBackend);
    return (resolvedMode, resolvedIsRemote);
  }

  SettingsState copyWith({
    bool? isRemoteBackend,
    InferenceBackendMode? backendMode,
    String? remoteBackendId,
    String? remoteUrl,
    String? remoteDefaultModel,
    String? remoteProvider,
    bool clearRemoteProvider = false,
    String? remoteResolvedEndpoint,
    bool clearRemoteResolvedEndpoint = false,
    String? bearerToken,
    bool? demoMode,
    String? activePreset,
    List<String>? availablePresets,
    Map<String, bool>? toolPermissions,
    int? storageUsageBytes,
    int? maxContextLength,
    List<int>? availableContextLengths,
    double? temperature,
    double? topP,
    int? maxOutputTokens,
    int? seed,
    bool clearSeed = false,
    TtsResponseMode? ttsResponseMode,
    List<String>? allowedModels,
    bool? allowAgentConfigEdit,
    Map<String, bool>? enabledTools,
    PythonToolsSandboxConfig? pythonToolsSandbox,
    String? mcpJsonText,
    Map<String, McpServerUiModel>? mcpServers,
    McpServerExposureScopeUi? mcpServerExposureScope,
    String? mcpServerAuthToken,
    bool? shellUseInternalShell,
    bool? redactSecretsInLogs,
    bool? shellEnabledOnMobile,
    bool? shellTermuxBridgeEnabled,
    String? shellDefaultEngine,
    String? memoryCoexistenceMode,
    int? customMaxRamBytes,
    bool clearCustomMaxRamBytes = false,
    int? maxRssGib,
    int? vramHeadroomMib,
    int? classSChunkSize,
    String? rustConfigToml,
    String? rustConfigPath,
    String? rustConfigStoreKind,
    String? rustConfigStoreDescription,
    Map<String, String>? rustConfigProvenance,
    List<ConfigExtEntryUiModel>? extEntries,
    bool? hasCompletedOnboarding,
    bool? microphonePermissionGranted,
    bool? backgroundServicePermissionGranted,
    AppThemeMode? themeMode,
    AutoresumePolicy? autoresumePolicy,
    TrajectoryMaintenanceConfig? trajectoryMaintenance,
    OrchestratorSubagentModeOption? orchestratorSubagentMode,
    WgpuShaderBoundsOption? wgpuShaderBounds,
    ConfigOverviewDto? overviewDto,
    ConfigOverviewSnapshot? snapshot,
  }) {
    final (InferenceBackendMode? resolvedMode, bool resolvedIsRemote) =
        _resolveBackendCopy(isRemoteBackend, backendMode);
    return SettingsState(
      isRemoteBackend: resolvedIsRemote,
      backendMode: resolvedMode,
      remoteBackendId: remoteBackendId ?? this.remoteBackendId,
      remoteUrl: remoteUrl ?? this.remoteUrl,
      remoteDefaultModel: remoteDefaultModel ?? this.remoteDefaultModel,
      remoteProvider:
          clearRemoteProvider ? null : (remoteProvider ?? this.remoteProvider),
      remoteResolvedEndpoint: clearRemoteResolvedEndpoint
          ? null
          : (remoteResolvedEndpoint ?? this.remoteResolvedEndpoint),
      bearerToken: bearerToken ?? this.bearerToken,
      demoMode: demoMode ?? this.demoMode,
      activePreset: activePreset ?? this.activePreset,
      availablePresets: availablePresets ?? this.availablePresets,
      toolPermissions: toolPermissions ?? this.toolPermissions,
      storageUsageBytes: storageUsageBytes ?? this.storageUsageBytes,
      maxContextLength: maxContextLength ?? this.maxContextLength,
      availableContextLengths:
          availableContextLengths ?? this.availableContextLengths,
      temperature: temperature ?? this.temperature,
      topP: topP ?? this.topP,
      maxOutputTokens: maxOutputTokens ?? this.maxOutputTokens,
      seed: clearSeed ? null : (seed ?? this.seed),
      ttsResponseMode: ttsResponseMode ?? this.ttsResponseMode,
      allowedModels: allowedModels ?? this.allowedModels,
      allowAgentConfigEdit: allowAgentConfigEdit ?? this.allowAgentConfigEdit,
      enabledTools: enabledTools ?? this.enabledTools,
      pythonToolsSandbox: pythonToolsSandbox ?? this.pythonToolsSandbox,
      mcpJsonText: mcpJsonText ?? this.mcpJsonText,
      mcpServers: mcpServers ?? this.mcpServers,
      mcpServerExposureScope:
          mcpServerExposureScope ?? this.mcpServerExposureScope,
      mcpServerAuthToken: mcpServerAuthToken ?? this.mcpServerAuthToken,
      shellUseInternalShell:
          shellUseInternalShell ?? this.shellUseInternalShell,
      redactSecretsInLogs: redactSecretsInLogs ?? this.redactSecretsInLogs,
      shellEnabledOnMobile: shellEnabledOnMobile ?? this.shellEnabledOnMobile,
      shellTermuxBridgeEnabled:
          shellTermuxBridgeEnabled ?? this.shellTermuxBridgeEnabled,
      shellDefaultEngine: shellDefaultEngine ?? this.shellDefaultEngine,
      memoryCoexistenceMode:
          memoryCoexistenceMode ?? this.memoryCoexistenceMode,
      customMaxRamBytes: clearCustomMaxRamBytes
          ? null
          : (customMaxRamBytes ?? this.customMaxRamBytes),
      maxRssGib: maxRssGib ?? this.maxRssGib,
      vramHeadroomMib: vramHeadroomMib ?? this.vramHeadroomMib,
      classSChunkSize: classSChunkSize ?? this.classSChunkSize,
      rustConfigToml: rustConfigToml ?? this.rustConfigToml,
      rustConfigPath: rustConfigPath ?? this.rustConfigPath,
      rustConfigStoreKind: rustConfigStoreKind ?? this.rustConfigStoreKind,
      rustConfigStoreDescription:
          rustConfigStoreDescription ?? this.rustConfigStoreDescription,
      rustConfigProvenance: rustConfigProvenance ?? this.rustConfigProvenance,
      extEntries: extEntries ?? this.extEntries,
      hasCompletedOnboarding:
          hasCompletedOnboarding ?? this.hasCompletedOnboarding,
      microphonePermissionGranted:
          microphonePermissionGranted ?? this.microphonePermissionGranted,
      backgroundServicePermissionGranted: backgroundServicePermissionGranted ??
          this.backgroundServicePermissionGranted,
      themeMode: themeMode ?? this.themeMode,
      autoresumePolicy: autoresumePolicy ?? this.autoresumePolicy,
      trajectoryMaintenance:
          trajectoryMaintenance ?? this.trajectoryMaintenance,
      orchestratorSubagentMode:
          orchestratorSubagentMode ?? this.orchestratorSubagentMode,
      wgpuShaderBounds: wgpuShaderBounds ?? this.wgpuShaderBounds,
      overviewDto: overviewDto ?? this.overviewDto,
      snapshot: snapshot ?? this.snapshot,
    );
  }
}
