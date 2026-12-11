import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint, kIsWeb;

import '../../../core/constants/models_backend_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/services/secure_token_storage.dart';
import '../../../core/services/web_worker_transport.dart';
import '../../../core/theme/app_theme_mode.dart';
import '../../../rust/api/config.dart' as frb_config;
import '../../../rust/frb_generated.dart';
import '../models/agent_config.dart';
import '../models/mcp_server_ui_model.dart';
import '../providers/mcp_server_config_coordinator.dart';
import 'browser_config_storage.dart';
import 'browser_settings_dto_codec.dart';
import 'settings_config_gateway.dart';
import 'settings_patch.dart';
import 'tune_assistant_toml_codec.dart';

/// [SettingsConfigGateway] backed by browser local storage (`opfs://config/agent.toml` mirror)
/// for Flutter Web builds where `libflm_ffi` native dynamic library is not loaded.
final class BrowserSettingsConfigGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  BrowserSettingsConfigGateway({
    BrowserConfigStorage storage = const BrowserConfigStorage(),
    WebWorkerRpcTransport? transport,
    SecureTokenStorage? tokenStorage,
  })  : _storage = storage,
        _transport = transport,
        _tokenStorage = tokenStorage {
    _initWorkerRpc();
  }

  static const String _storageKey = 'flm_browser_config_v1';
  static const String _cloudIdPrefix = 'cloud:';

  static String _stripCloudPrefix(String rawId) {
    final String trimmed = rawId.trim();
    return trimmed.startsWith(_cloudIdPrefix)
        ? trimmed.substring(_cloudIdPrefix.length)
        : trimmed;
  }

  final BrowserConfigStorage _storage;
  final WebWorkerRpcTransport? _transport;
  final SecureTokenStorage? _tokenStorage;
  final StreamController<frb_config.ConfigOverviewDto> _updatesController =
      StreamController<frb_config.ConfigOverviewDto>.broadcast();
  StreamSubscription<Map<String, dynamic>>? _workerSubscription;
  int _rpcRequestId = 1000;
  bool _migrationAttempted = false;
  frb_config.ConfigOverviewDto? _inMemoryDto;

  /// Exposes static backward-compatible forwarding method for MCP exposure scope TOML updates.
  static String updateMcpExposureScopeInToml(
    String toml,
    McpServerExposureScopeUi scope,
  ) =>
      TomlConfigMutator.updateMcpExposureScopeInToml(toml, scope);

  /// Exposes static backward-compatible forwarding method for MCP auth token TOML updates.
  static String updateMcpAuthTokenInToml(
    String toml,
    String? token,
  ) =>
      TomlConfigMutator.updateMcpAuthTokenInToml(toml, token);

  frb_config.ConfigOverviewDto _loadDto() {
    frb_config.ConfigOverviewDto dto =
        _inMemoryDto ?? TomlConfigMutator.defaultDto();
    final String? raw = _storage.read(_storageKey);
    if (raw != null && raw.isNotEmpty) {
      Map<String, dynamic>? mapToApply;
      bool quarantined = false;
      try {
        final Object? decoded = jsonDecode(raw);
        if (decoded is Map<String, dynamic>) {
          mapToApply = decoded;
        } else {
          debugPrint(
            '[BrowserSettingsConfigGateway] Expected JSON object in $_storageKey, got ${decoded.runtimeType}',
          );
          _storage.quarantine(_storageKey, raw);
          quarantined = true;
        }
      } on Object catch (error, stackTrace) {
        debugPrint(
          '[BrowserSettingsConfigGateway] _loadDto JSON decode failed: $error\n$stackTrace',
        );
        _storage.quarantine(_storageKey, raw);
        quarantined = true;
        mapToApply = TomlConfigMutator.salvagePartialJsonMap(raw);
      }
      if (mapToApply != null) {
        dto = TomlConfigMutator.overlayJson(
          dto,
          mapToApply,
          onFieldCorrupted: () {
            if (!quarantined) {
              _storage.quarantine(_storageKey, raw);
              quarantined = true;
            }
          },
        );
      }
    }
    final SecureTokenStorage? tokenStore = _tokenStorage;
    if (tokenStore != null && dto.remoteModels.isNotEmpty) {
      dto = _reconcileRemoteModelApiKeyFlags(dto, tokenStore);
    }
    if (kIsWeb) {
      final String? themeParam =
          Uri.base.queryParameters[ThemeConstants.themeQueryParam];
      if (themeParam != null && AppThemeMode.tryParseWire(themeParam) != null) {
        dto = TomlConfigMutator.copyDto(
          dto,
          themeMode: AppThemeMode.tryParseWire(themeParam)!.wireName,
        );
      }
    }
    _inMemoryDto = dto;
    return dto;
  }

  static frb_config.ConfigOverviewDto _reconcileRemoteModelApiKeyFlags(
    frb_config.ConfigOverviewDto dto,
    SecureTokenStorage tokenStore,
  ) {
    bool changed = false;
    final List<frb_config.ConfigRemoteModelEntryDto> reconciled =
        <frb_config.ConfigRemoteModelEntryDto>[];
    for (final frb_config.ConfigRemoteModelEntryDto entry in dto.remoteModels) {
      final bool effectiveHasKey = tokenStore.reconcileRemoteModelHasApiKey(
        canonicalId: entry.id,
        persistedHasApiKey: entry.hasApiKey,
      );
      if (effectiveHasKey != entry.hasApiKey) {
        changed = true;
        reconciled.add(
          frb_config.ConfigRemoteModelEntryDto(
            id: entry.id,
            displayName: entry.displayName,
            preset: entry.preset,
            endpointUrl: entry.endpointUrl,
            remoteModelId: entry.remoteModelId,
            hasApiKey: effectiveHasKey,
            contextWindow: entry.contextWindow,
            supportsVision: entry.supportsVision,
            supportsAudio: entry.supportsAudio,
            supportsVideo: entry.supportsVideo,
            supportsTools: entry.supportsTools,
            supportsThinking: entry.supportsThinking,
            candidateTiers: entry.candidateTiers,
            useCaseTags: entry.useCaseTags,
          ),
        );
      } else {
        reconciled.add(entry);
      }
    }
    return changed
        ? TomlConfigMutator.copyDto(dto, remoteModels: reconciled)
        : dto;
  }

  void _saveDto(frb_config.ConfigOverviewDto dto) {
    final SecureTokenStorage? tokenStore = _tokenStorage;
    final frb_config.ConfigOverviewDto effectiveDto = tokenStore != null
        ? _reconcileRemoteModelApiKeyFlags(dto, tokenStore)
        : dto;
    _inMemoryDto = effectiveDto;
    final bool clearVolatileKeyFlag =
        tokenStore?.securityMode == StorageSecurityMode.volatileBrowserSession;
    final Map<String, dynamic> payload = BrowserSettingsDtoCodec.encodeDto(
      effectiveDto,
      resolveRemoteHasApiKey: clearVolatileKeyFlag ? (_, __) => false : null,
    );
    _storage.write(_storageKey, jsonEncode(payload));
  }

  void _initWorkerRpc() {
    final WebWorkerRpcTransport? transport = _transport;
    if (transport == null) {
      return;
    }
    _workerSubscription = transport.responses.listen(
      _handleWorkerResponse,
      onError: (Object error, StackTrace stackTrace) {
        debugPrint(
          '[BrowserSettingsConfigGateway] Worker response error: $error\n$stackTrace',
        );
      },
    );
    _migrateLegacyLocalStorageToOpfs();
    _requestWorkerSnapshot();
  }

  void _handleWorkerResponse(Map<String, dynamic> msg) {
    final String? type = msg['type'] as String?;
    if (type == 'error') {
      debugPrint(
        '[BrowserSettingsConfigGateway] Worker RPC error (request_id=${msg['request_id']}): ${msg['error']}',
      );
      return;
    }
    if (type == 'config_snapshot_ready') {
      try {
        final String? tomlText = msg['toml_text'] as String?;
        final String? mcpJsonText = msg['mcp_json_text'] as String?;
        final Object? configRaw = msg['config'];
        frb_config.ConfigOverviewDto current = _loadDto();
        final Map<String, dynamic> merged = <String, dynamic>{
          if (configRaw is Map<String, dynamic>) ...configRaw,
          if (tomlText != null) 'toml_text': tomlText,
          if (mcpJsonText != null) 'mcp_json_text': mcpJsonText,
        };
        if (merged.isNotEmpty) {
          current = TomlConfigMutator.overlayJson(current, merged);
        }
        final frb_config.ConfigOverviewDto updated = TomlConfigMutator.copyDto(
          current,
          tomlText: tomlText,
          mcpJsonText: mcpJsonText,
        );
        _saveDto(updated);
        if (!_updatesController.isClosed) {
          _updatesController.add(updated);
        }
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[BrowserSettingsConfigGateway] _handleWorkerResponse error: $err\n$stackTrace',
        );
      }
    }
  }

  void _migrateLegacyLocalStorageToOpfs() {
    if (_migrationAttempted) {
      return;
    }
    _migrationAttempted = true;
    final WebWorkerRpcTransport? transport = _transport;
    if (transport == null) {
      return;
    }
    final String? raw = _storage.read(_storageKey);
    if (raw == null || raw.isEmpty) {
      return;
    }
    try {
      final Object? decoded = jsonDecode(raw);
      if (decoded is! Map<String, dynamic>) {
        return;
      }
      final List<List<dynamic>> entries = <List<dynamic>>[];
      if (decoded['themeMode'] is String) {
        entries.add(<dynamic>['ui.theme_mode', decoded['themeMode']]);
      }
      if (decoded['temperature'] is num &&
          (decoded['temperature'] as num).isFinite) {
        entries.add(<dynamic>[
          'sampling.temperature',
          (decoded['temperature'] as num).toDouble(),
        ]);
      }
      if (decoded['topP'] is num && (decoded['topP'] as num).isFinite) {
        entries.add(<dynamic>[
          'sampling.top_p',
          (decoded['topP'] as num).toDouble(),
        ]);
      }
      if (decoded['maxOutputTokens'] is num &&
          (decoded['maxOutputTokens'] as num).isFinite) {
        entries.add(<dynamic>[
          'sampling.max_output_tokens',
          (decoded['maxOutputTokens'] as num).toInt(),
        ]);
      }
      if (decoded['defaultBackend'] is String) {
        entries.add(<dynamic>['routing.default', decoded['defaultBackend']]);
      }
      if (decoded['allowedModels'] is List) {
        entries.add(<dynamic>[
          'routing.allowed_models',
          decoded['allowedModels'],
        ]);
      }
      final frb_config.ConfigOverviewDto overlaid =
          TomlConfigMutator.overlayJson(
        TomlConfigMutator.defaultDto(),
        decoded,
      );
      for (final frb_config.ConfigRemoteModelEntryDto entry
          in overlaid.remoteModels) {
        entries.add(<dynamic>[
          'model_tiers.upsert_remote_model',
          <String, dynamic>{
            'id': entry.id,
            'display_name': entry.displayName,
            'preset': entry.preset,
            'endpoint_url': entry.endpointUrl,
            'remote_model_id': entry.remoteModelId,
            if (entry.contextWindow != null)
              'context_window': entry.contextWindow,
            if (entry.supportsVision != null)
              'supports_vision': entry.supportsVision,
            if (entry.supportsAudio != null)
              'supports_audio': entry.supportsAudio,
            if (entry.supportsVideo != null)
              'supports_video': entry.supportsVideo,
            if (entry.supportsTools != null)
              'supports_tools': entry.supportsTools,
            if (entry.supportsThinking != null)
              'supports_thinking': entry.supportsThinking,
            'candidate_tiers': entry.candidateTiers,
            'use_case_tags': entry.useCaseTags,
          },
        ]);
      }
      for (final frb_config.ConfigActiveTierEntryDto tier
          in overlaid.activeModelTiers) {
        entries.add(<dynamic>[
          'model_tiers.active.${tier.slot}',
          tier.modelId,
        ]);
      }
      for (final frb_config.ConfigSubagentRoleTierDto roleTier
          in overlaid.subagentRoleTiers) {
        entries.add(<dynamic>[
          'model_tiers.subagent_role_tiers.${roleTier.role}',
          roleTier.slot,
        ]);
      }
      if (decoded[ModelsBackendConstants.orchestratorSubagentModeJsonKey]
          is String) {
        entries.add(<dynamic>[
          ModelsBackendConstants.orchestratorSubagentModeDotKey,
          overlaid.orchestratorSubagentMode,
        ]);
      }
      if (decoded[ModelsBackendConstants.wgpuShaderBoundsJsonKey] is String) {
        entries.add(<dynamic>[
          ModelsBackendConstants.wgpuShaderBoundsDotKey,
          overlaid.wgpuShaderBounds,
        ]);
      }
      if (entries.isNotEmpty) {
        transport.sendRequestJson(<String, dynamic>{
          'type': 'config_apply_key_values',
          'request_id': ++_rpcRequestId,
          'entries': entries,
        });
      }
    } on Object catch (error, stackTrace) {
      debugPrint(
        '[BrowserSettingsConfigGateway] Legacy config migration failed: $error\n$stackTrace',
      );
    }
  }

  void _requestWorkerSnapshot() {
    final WebWorkerRpcTransport? transport = _transport;
    if (transport == null) {
      return;
    }
    transport.sendRequestJson(<String, dynamic>{
      'type': 'config_snapshot',
      'request_id': ++_rpcRequestId,
    });
  }

  void dispose() {
    _workerSubscription?.cancel();
    _updatesController.close();
  }

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async {
    if (isRealRustLibBridgeReady) {
      return const FrbSettingsConfigGateway().snapshot();
    }
    return _loadDto();
  }

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    patch.validate();
    if (isRealRustLibBridgeReady) {
      return const FrbSettingsConfigGateway().apply(patch);
    }
    final frb_config.ConfigOverviewDto current = _loadDto();
    final frb_config.ConfigOverviewDto updated =
        _applyPatchToDto(current, patch);
    _saveDto(updated);
    final List<List<dynamic>> keyValues = settingsPatchToKeyValues(patch);
    _sendWorkerEntries(keyValues);
    if (!_updatesController.isClosed) {
      _updatesController.add(updated);
    }
    return updated;
  }

  void _sendWorkerEntries(List<List<dynamic>> entries) {
    final WebWorkerRpcTransport? transport = _transport;
    if (transport != null && entries.isNotEmpty) {
      transport.sendRequestJson(<String, dynamic>{
        'type': 'config_apply_key_values',
        'request_id': ++_rpcRequestId,
        'entries': entries,
      });
    }
  }

  static frb_config.ConfigOverviewDto _applyPatchToDto(
    frb_config.ConfigOverviewDto current,
    SettingsPatch patch,
  ) =>
      switch (patch) {
        ThemeModePatch(:final mode) =>
          TomlConfigMutator.copyDto(current, themeMode: mode.wireName),
        AutoresumePatch(:final policy) =>
          TomlConfigMutator.copyDto(current, autoresumePolicy: policy.wireName),
        TtsResponseModePatch(:final mode) =>
          TomlConfigMutator.copyDto(current, ttsResponseMode: mode.wireName),
        final DefaultBackendPatch backendPatch =>
          _applyDefaultBackend(current, backendPatch.effectiveRoutingTarget),
        RemoteEndpointPatch(:final endpoint) =>
          TomlConfigMutator.copyDto(current, remoteEndpoint: endpoint),
        RemoteDefaultModelPatch(:final model) => TomlConfigMutator.copyDto(
            current,
            remoteDefaultModel: model,
            clearRemoteDefaultModel: model == null || model.trim().isEmpty,
          ),
        RemoteProviderPatch(:final provider) => TomlConfigMutator.copyDto(
            current,
            remoteProvider: provider,
            clearRemoteProvider: provider == null || provider.trim().isEmpty,
          ),
        LocalModelPathPatch(:final path) => TomlConfigMutator.copyDto(
            current,
            tomlText: TomlConfigMutator.upsertSectionKey(
              current.tomlText,
              'backends.local',
              'model_path',
              '"${path.trim()}"',
            ),
          ),
        LocalMaxContextPatch(:final tokens) =>
          TomlConfigMutator.copyDto(current, maxContextLength: tokens),
        SamplingTemperaturePatch(:final value) => _applySamplingKey(
            current, 'temperature', value.toStringAsFixed(2),
            temp: value),
        SamplingTopPPatch(:final value) => _applySamplingKey(
            current, 'top_p', value.toStringAsFixed(2),
            topP: value),
        SamplingMaxOutputTokensPatch(:final tokens) => _applySamplingKey(
            current, 'max_output_tokens', '$tokens',
            maxTokens: tokens),
        SamplingSeedPatch(:final seed) => _applySamplingSeed(current, seed),
        ActivePresetPatch(:final presetId) =>
          TomlConfigMutator.copyDto(current, activePreset: presetId),
        AllowedModelsPatch(:final models) =>
          TomlConfigMutator.copyDto(current, allowedModels: models),
        AllowAgentConfigEditPatch(:final allow) =>
          TomlConfigMutator.copyDto(current, allowAgentConfigEdit: allow),
        ToolEnabledPatch(:final tool, :final enabled) =>
          _applyToolEnabled(current, tool, enabled),
        McpServerEnabledPatch(:final serverId, :final enabled) =>
          _applyMcpServerEnabled(current, serverId, enabled),
        ImportMcpJsonPatch(:final json) => _applyImportMcpJson(current, json),
        McpServerExposureScopePatch(:final scope) =>
          _applyMcpExposureScope(current, scope),
        McpServerAuthTokenPatch(:final token) =>
          _applyMcpAuthToken(current, token),
        OnboardingCompletedPatch(:final completed) =>
          TomlConfigMutator.copyDto(current, onboardingCompleted: completed),
        MicrophonePermissionPatch(:final granted) =>
          _applyPermission(current, mic: granted),
        BackgroundServicePermissionPatch(:final granted) =>
          _applyPermission(current, bg: granted),
        RedactSecretsInLogsPatch(:final redact) =>
          _upsertExtEntry(current, 'ui.redact_secrets_in_logs', '$redact'),
        SessionEphemeralPatch(:final ephemeral) => ephemeral
            ? _upsertExtEntry(
                current,
                AgentConfig.sessionEphemeralExtKey,
                AgentConfig.sessionEphemeralTrueLiteral,
              )
            : _removeExtEntry(current, AgentConfig.sessionEphemeralExtKey),
        DefaultSessionModePatch(:final mode) =>
          _applySessionMode(current, mode.configSessionMode),
        SettingsLastCategoryPatch(:final category) => TomlConfigMutator.copyDto(
            current,
            settingsLastCategory: category.name),
        final TrajectoryMaintenancePatch maint =>
          _applyTrajectoryMaintenance(current, maint),
        final PythonToolsSandboxPatch sandbox =>
          _applyPythonToolsSandbox(current, sandbox),
        ShellUseInternalShellPatch(:final useInternalShell) =>
          _applyShellUseInternal(current, useInternalShell),
        ShellEnabledOnMobilePatch(:final enabled) => TomlConfigMutator.copyDto(
            current,
            tomlText: TomlConfigMutator.upsertSectionKey(
              current.tomlText,
              'shell',
              'enabled_on_mobile',
              '$enabled',
            ),
          ),
        ShellTermuxBridgeEnabledPatch(:final enabled) =>
          TomlConfigMutator.copyDto(
            current,
            tomlText: TomlConfigMutator.upsertSectionKey(
              current.tomlText,
              'shell',
              'termux_bridge_enabled',
              '$enabled',
            ),
          ),
        ShellDefaultEnginePatch(:final engine) => TomlConfigMutator.copyDto(
            current,
            tomlText: TomlConfigMutator.upsertSectionKey(
              current.tomlText,
              'shell',
              'default_engine',
              engine.trim().isEmpty ? null : '"${engine.trim()}"',
            ),
          ),
        ShellCommandPatternsPatch(:final patterns) =>
          _applyShellCommandPatterns(current, patterns),
        PolicyClassDecisionPatch(:final className, :final decision) =>
          _applyPolicyClassDecision(current, className, decision.wireName),
        PolicyToolOverridePatch(:final tool, :final decision) =>
          _applyPolicyToolOverride(current, tool, decision.wireName),
        PolicyAllowlistFilesPatch(:final files) =>
          _applyPolicyAllowlist(current, files: files),
        PolicyAllowlistDirectoriesPatch(:final directories) =>
          _applyPolicyAllowlist(current, directories: directories),
        SandboxAllowLanPatch(:final allowLan) =>
          _applySandboxAllowLan(current, allowLan),
        final SandboxLimitsPatch limits => _applySandboxLimits(current, limits),
        final MemoryBudgetSettingsPatch mem => _applyMemoryBudget(current, mem),
        OrchestratorSubagentModePatch(:final mode) => TomlConfigMutator.copyDto(
            current,
            orchestratorSubagentMode: mode.wireName,
          ),
        WgpuShaderBoundsPatch(:final policy) => TomlConfigMutator.copyDto(
            current,
            wgpuShaderBounds: policy.wireName,
          ),
        RawTomlPatch(:final toml) => _applyRawToml(current, toml),
      };

  static frb_config.ConfigOverviewDto _applyRawToml(
    frb_config.ConfigOverviewDto current,
    String toml,
  ) {
    final bool hadSampling =
        TuneAssistantTomlCodec.parseGlobalSampling(current.tomlText)
            .hasAnyOverride;
    final ModelSamplingOverride parsed =
        TuneAssistantTomlCodec.parseGlobalSampling(toml);
    if (!hadSampling && !parsed.hasAnyOverride) {
      return TomlConfigMutator.copyDto(current, tomlText: toml);
    }
    final frb_config.ConfigOverviewDto defaults =
        TomlConfigMutator.defaultDto();
    return TomlConfigMutator.copyDto(
      current,
      tomlText: toml,
      temperature: parsed.temperature ?? defaults.temperature,
      topP: parsed.topP ?? defaults.topP,
      maxOutputTokens: parsed.maxOutputTokens ?? defaults.maxOutputTokens,
      seed: parsed.seed != null ? BigInt.from(parsed.seed!) : null,
      clearSeed: parsed.seed == null,
    );
  }

  static frb_config.ConfigOverviewDto _applySamplingKey(
    frb_config.ConfigOverviewDto cur,
    String key,
    String val, {
    double? temp,
    double? topP,
    int? maxTokens,
  }) =>
      TomlConfigMutator.copyDto(
        cur,
        temperature: temp,
        topP: topP,
        maxOutputTokens: maxTokens,
        tomlText: TomlConfigMutator.upsertSectionKey(
          cur.tomlText,
          'sampling',
          key,
          val,
        ),
      );

  static frb_config.ConfigOverviewDto _applyDefaultBackend(
    frb_config.ConfigOverviewDto current,
    String target,
  ) =>
      TomlConfigMutator.copyDto(current, defaultBackend: target);

  static frb_config.ConfigOverviewDto _applySamplingSeed(
    frb_config.ConfigOverviewDto current,
    int? seed,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        seed: seed == null ? null : BigInt.from(seed),
        clearSeed: seed == null,
        tomlText: TomlConfigMutator.upsertSectionKey(
          current.tomlText,
          'sampling',
          'seed',
          seed == null ? null : '$seed',
        ),
      );

  static frb_config.ConfigOverviewDto _applyMcpExposureScope(
    frb_config.ConfigOverviewDto current,
    McpServerExposureScopeUi scope,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        tomlText: updateMcpExposureScopeInToml(current.tomlText, scope),
      );

  static frb_config.ConfigOverviewDto _applyMcpAuthToken(
    frb_config.ConfigOverviewDto current,
    String? token,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        tomlText: updateMcpAuthTokenInToml(current.tomlText, token),
      );

  static frb_config.ConfigOverviewDto _applyPermission(
    frb_config.ConfigOverviewDto current, {
    bool? mic,
    bool? bg,
  }) =>
      TomlConfigMutator.copyDto(
        current,
        microphonePermissionGranted: mic,
        backgroundServicePermissionGranted: bg,
      );

  static frb_config.ConfigOverviewDto _applySessionMode(
    frb_config.ConfigOverviewDto current,
    frb_config.ConfigSessionMode mode,
  ) =>
      TomlConfigMutator.copyDto(current, defaultSessionMode: mode);

  static frb_config.ConfigOverviewDto _applyToolEnabled(
    frb_config.ConfigOverviewDto current,
    String tool,
    bool enabled,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        enabledTools: <frb_config.ConfigToolEntryDto>[
          for (final frb_config.ConfigToolEntryDto entry
              in current.enabledTools)
            if (entry.name != tool) entry,
          frb_config.ConfigToolEntryDto(name: tool, enabled: enabled),
        ],
      );

  static frb_config.ConfigOverviewDto _applyMcpServerEnabled(
    frb_config.ConfigOverviewDto current,
    String serverId,
    bool enabled,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        mcpServers: <frb_config.ConfigMcpServerEntryDto>[
          for (final frb_config.ConfigMcpServerEntryDto server
              in current.mcpServers)
            if (server.id == serverId)
              frb_config.ConfigMcpServerEntryDto(
                id: server.id,
                enabled: enabled,
                transportSummary: server.transportSummary,
              )
            else
              server,
        ],
      );

  static frb_config.ConfigOverviewDto _applyImportMcpJson(
    frb_config.ConfigOverviewDto current,
    String json,
  ) {
    final Map<String, bool> existingEnabled = <String, bool>{
      for (final frb_config.ConfigMcpServerEntryDto server
          in current.mcpServers)
        server.id: server.enabled,
    };
    final Map<String, McpServerUiModel> parsed =
        const McpServerConfigCoordinator().parseServersFromJson(
      json,
      existingEnabled: existingEnabled,
    );
    return TomlConfigMutator.copyDto(
      current,
      mcpJsonText: json,
      mcpServers: <frb_config.ConfigMcpServerEntryDto>[
        for (final McpServerUiModel entry in parsed.values)
          frb_config.ConfigMcpServerEntryDto(
            id: entry.id,
            enabled: entry.enabled,
            transportSummary: entry.transportSummary,
          ),
      ],
    );
  }

  static frb_config.ConfigOverviewDto _applyTrajectoryMaintenance(
    frb_config.ConfigOverviewDto current,
    TrajectoryMaintenancePatch patch,
  ) {
    final config = patch.config;
    return TomlConfigMutator.copyDto(
      current,
      trajectoryMaintenance: frb_config.ConfigTrajectoryMaintenanceDto(
        compressionMode: config.compressionMode.wireName,
        compressAfterDays: config.compressAfterDays,
        retentionDays: config.retentionDays,
        maxRetainedConversations: config.maxRetainedConversations,
        artifactCleanupPolicy: config.artifactCleanupPolicy.wireName,
        artifactRetentionDays: config.artifactRetentionDays,
        maxArtifactVersions: config.maxArtifactVersions,
        pruneUnreferencedAttachments: config.pruneUnreferencedAttachments,
        preserveBookmarkedConversations: config.preserveBookmarkedConversations,
        maintenanceBatchSize: BigInt.from(config.maintenanceBatchSize),
      ),
      tomlText: config.applyToTomlText(current.tomlText),
    );
  }

  static frb_config.ConfigOverviewDto _applyPythonToolsSandbox(
    frb_config.ConfigOverviewDto current,
    PythonToolsSandboxPatch patch,
  ) {
    final config = patch.config;
    return TomlConfigMutator.copyDto(
      current,
      pythonSandbox: frb_config.ConfigPythonSandboxDto(
        pythonEnableRequests: config.pythonEnableRequests,
        pythonEnableVfs: config.pythonEnableVfs,
        pythonEnabledTools: <frb_config.ConfigToolEntryDto>[
          for (final MapEntry<String, bool> entry
              in config.pythonEnabledTools.entries)
            frb_config.ConfigToolEntryDto(
              name: entry.key,
              enabled: entry.value,
            ),
        ],
      ),
      agentTunables: frb_config.ConfigAgentTunablesDto(
        maxTurnSteps: current.agentTunables.maxTurnSteps,
        toolTimeoutSecs: BigInt.from(config.toolTimeoutSecs),
        asyncUpgradeThresholdMs: current.agentTunables.asyncUpgradeThresholdMs,
      ),
      tomlText: config.applyToTomlText(current.tomlText),
    );
  }

  static frb_config.ConfigOverviewDto _applyShellUseInternal(
    frb_config.ConfigOverviewDto current,
    bool useInternalShell,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        shell: frb_config.ConfigShellSectionDto(
          useInternalShell: useInternalShell,
          compiledWithInternalShell: current.shell.compiledWithInternalShell,
          fullShell: current.shell.fullShell,
          timeoutSecs: current.shell.timeoutSecs,
          maxOutputBytes: current.shell.maxOutputBytes,
          allowedCommands: current.shell.allowedCommands,
          deniedCommands: current.shell.deniedCommands,
        ),
        tomlText: TomlConfigMutator.updateShellUseInternalShellInToml(
          current.tomlText,
          useInternalShell,
        ),
      );

  static frb_config.ConfigOverviewDto _applyShellCommandPatterns(
    frb_config.ConfigOverviewDto current,
    List<String> patterns,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        shell: frb_config.ConfigShellSectionDto(
          useInternalShell: current.shell.useInternalShell,
          compiledWithInternalShell: current.shell.compiledWithInternalShell,
          fullShell: current.shell.fullShell,
          timeoutSecs: current.shell.timeoutSecs,
          maxOutputBytes: current.shell.maxOutputBytes,
          allowedCommands: List<String>.unmodifiable(patterns),
          deniedCommands: current.shell.deniedCommands,
        ),
      );

  static frb_config.ConfigOverviewDto _applyPolicyClassDecision(
    frb_config.ConfigOverviewDto current,
    String className,
    String decisionWireName,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        policy: frb_config.ConfigPolicySectionDto(
          classDecisions: <frb_config.ConfigPolicyDecisionEntryDto>[
            for (final frb_config.ConfigPolicyDecisionEntryDto entry
                in current.policy.classDecisions)
              if (entry.key != className) entry,
            frb_config.ConfigPolicyDecisionEntryDto(
              key: className,
              decision: decisionWireName,
            ),
          ],
          toolOverrides: current.policy.toolOverrides,
          allowlistFiles: current.policy.allowlistFiles,
          allowlistDirectories: current.policy.allowlistDirectories,
        ),
      );

  static frb_config.ConfigOverviewDto _applyPolicyToolOverride(
    frb_config.ConfigOverviewDto current,
    String tool,
    String decisionWireName,
  ) {
    final String canonical = AgentConfig.canonicalToolKey(tool);
    return TomlConfigMutator.copyDto(
      current,
      policy: frb_config.ConfigPolicySectionDto(
        classDecisions: current.policy.classDecisions,
        toolOverrides: <frb_config.ConfigPolicyDecisionEntryDto>[
          for (final frb_config.ConfigPolicyDecisionEntryDto entry
              in current.policy.toolOverrides)
            if (entry.key != canonical && entry.key != tool) entry,
          frb_config.ConfigPolicyDecisionEntryDto(
            key: canonical,
            decision: decisionWireName,
          ),
        ],
        allowlistFiles: current.policy.allowlistFiles,
        allowlistDirectories: current.policy.allowlistDirectories,
      ),
    );
  }

  static frb_config.ConfigOverviewDto _applyPolicyAllowlist(
    frb_config.ConfigOverviewDto current, {
    List<String>? files,
    List<String>? directories,
  }) =>
      TomlConfigMutator.copyDto(
        current,
        policy: frb_config.ConfigPolicySectionDto(
          classDecisions: current.policy.classDecisions,
          toolOverrides: current.policy.toolOverrides,
          allowlistFiles: files != null
              ? List<String>.unmodifiable(files)
              : current.policy.allowlistFiles,
          allowlistDirectories: directories != null
              ? List<String>.unmodifiable(directories)
              : current.policy.allowlistDirectories,
        ),
      );

  static frb_config.ConfigOverviewDto _applySandboxAllowLan(
    frb_config.ConfigOverviewDto current,
    bool allowLan,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        sandbox: frb_config.ConfigSandboxSectionDto(
          allowLan: allowLan,
          maxToolMemoryMb: current.sandbox.maxToolMemoryMb,
          maxPythonSuspensions: current.sandbox.maxPythonSuspensions,
          maxTraversalEntries: current.sandbox.maxTraversalEntries,
        ),
      );

  static frb_config.ConfigOverviewDto _applySandboxLimits(
    frb_config.ConfigOverviewDto current,
    SandboxLimitsPatch limits,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        sandbox: frb_config.ConfigSandboxSectionDto(
          allowLan: current.sandbox.allowLan,
          maxToolMemoryMb: BigInt.from(limits.maxToolMemoryMb),
          maxPythonSuspensions: BigInt.from(limits.maxPythonSuspensions),
          maxTraversalEntries: BigInt.from(limits.maxTraversalEntries),
        ),
      );

  static frb_config.ConfigOverviewDto _upsertExtEntry(
    frb_config.ConfigOverviewDto current,
    String key,
    String valueDisplay,
  ) {
    final List<frb_config.ConfigExtEntryDto> nextExt =
        <frb_config.ConfigExtEntryDto>[
      for (final frb_config.ConfigExtEntryDto e in current.extEntries)
        if (e.key != key) e,
      frb_config.ConfigExtEntryDto(
        key: key,
        valueDisplay: valueDisplay,
        isDeclared: true,
      ),
    ];
    final String updatedToml = TomlConfigMutator.upsertSectionKey(
      current.tomlText,
      'ext',
      '"$key"',
      valueDisplay,
    );
    return TomlConfigMutator.copyDto(
      current,
      extEntries: nextExt,
      tomlText: updatedToml,
    );
  }

  static frb_config.ConfigOverviewDto _removeExtEntry(
    frb_config.ConfigOverviewDto current,
    String key,
  ) =>
      TomlConfigMutator.copyDto(
        current,
        extEntries: <frb_config.ConfigExtEntryDto>[
          for (final frb_config.ConfigExtEntryDto e in current.extEntries)
            if (e.key != key) e,
        ],
        tomlText: AgentConfig.sessionEphemeralExtKey == key
            ? AgentConfig.updateSessionEphemeralInToml(current.tomlText, false)
            : TomlConfigMutator.upsertSectionKey(
                current.tomlText,
                'ext',
                '"$key"',
                null,
              ),
      );

  static frb_config.ConfigOverviewDto _applyMemoryBudget(
    frb_config.ConfigOverviewDto current,
    MemoryBudgetSettingsPatch patch,
  ) {
    frb_config.ConfigOverviewDto next = current;
    String nextToml = next.tomlText;
    if (patch.coexistenceMode != null) {
      nextToml = TomlConfigMutator.upsertSectionKey(
        nextToml,
        'memory',
        'mode',
        '"${patch.coexistenceMode!.trim()}"',
      );
    }
    if (patch.clearCustomMaxRamBytes || patch.customMaxRamBytes != null) {
      nextToml = TomlConfigMutator.upsertSectionKey(
        nextToml,
        'memory',
        'max_total_bytes',
        patch.clearCustomMaxRamBytes ? null : '${patch.customMaxRamBytes}',
      );
    }
    next = TomlConfigMutator.copyDto(next, tomlText: nextToml);
    if (patch.maxRssGib != null) {
      next = _upsertExtEntry(next, 'ui.max_rss_gib', '${patch.maxRssGib}');
    }
    if (patch.vramHeadroomMib != null) {
      next = _upsertExtEntry(
        next,
        'ui.vram_headroom_mib',
        '${patch.vramHeadroomMib}',
      );
    }
    if (patch.classSChunkSize != null) {
      next = _upsertExtEntry(
        next,
        'ui.class_s_chunk_size',
        '${patch.classSChunkSize}',
      );
    }
    return next;
  }

  @override
  Future<frb_config.ConfigOverviewDto> handleTierPatch(Object patch) async {
    validateDynamicConfigPatch(patch);
    if (isRealRustLibBridgeReady) {
      return const FrbSettingsConfigGateway().applyPatch(patch);
    }
    if (patch is SettingsPatch) {
      return apply(patch);
    }
    final frb_config.ConfigOverviewDto beforeDto = _loadDto();
    frb_config.ConfigOverviewDto current = beforeDto;
    if (patch is ModelTierSlotActivePatch) {
      final String cleanSlot = patch.slot.trim();
      final String? rawModel = patch.modelId?.trim();
      final String? cleanModel = (rawModel != null && rawModel.isNotEmpty)
          ? _stripCloudPrefix(rawModel)
          : null;
      if (cleanSlot.isNotEmpty) {
        final List<frb_config.ConfigActiveTierEntryDto> nextTiers =
            <frb_config.ConfigActiveTierEntryDto>[
          for (final frb_config.ConfigActiveTierEntryDto entry
              in current.activeModelTiers)
            if (entry.slot != cleanSlot &&
                (cleanModel == null || entry.modelId != cleanModel))
              entry,
          if (cleanModel != null)
            frb_config.ConfigActiveTierEntryDto(
              slot: cleanSlot,
              modelId: cleanModel,
            ),
        ];
        current = TomlConfigMutator.copyDto(
          current,
          activeModelTiers: nextTiers,
        );
      }
    } else if (patch is SubagentRoleTierPatch) {
      final String cleanRole = patch.role.trim();
      final String cleanSlot = patch.slot.trim();
      if (cleanRole.isNotEmpty && cleanSlot.isNotEmpty) {
        final List<frb_config.ConfigSubagentRoleTierDto> nextRoles =
            <frb_config.ConfigSubagentRoleTierDto>[
          for (final frb_config.ConfigSubagentRoleTierDto entry
              in current.subagentRoleTiers)
            if (entry.role != cleanRole) entry,
          frb_config.ConfigSubagentRoleTierDto(
            role: cleanRole,
            slot: cleanSlot,
          ),
        ];
        current = TomlConfigMutator.copyDto(
          current,
          subagentRoleTiers: nextRoles,
        );
      }
    } else if (patch is UpsertRemoteModelPatch) {
      final frb_config.ConfigRemoteModelEntryDto incoming = patch.entry;
      final String cleanId = _stripCloudPrefix(incoming.id);
      if (cleanId.isEmpty) {
        throw ArgumentError.value(
          incoming.id,
          'id',
          'Remote catalogue model ID must not be empty.',
        );
      }
      final frb_config.ConfigRemoteModelEntryDto normalized =
          frb_config.ConfigRemoteModelEntryDto(
        id: cleanId,
        displayName: incoming.displayName.trim().isNotEmpty
            ? incoming.displayName.trim()
            : cleanId,
        preset: incoming.preset,
        endpointUrl: incoming.endpointUrl,
        remoteModelId: incoming.remoteModelId,
        hasApiKey: incoming.hasApiKey,
        contextWindow:
            (incoming.contextWindow != null && incoming.contextWindow! > 0)
                ? incoming.contextWindow
                : null,
        supportsVision: incoming.supportsVision,
        supportsAudio: incoming.supportsAudio,
        supportsVideo: incoming.supportsVideo,
        supportsTools: incoming.supportsTools,
        supportsThinking: incoming.supportsThinking,
        candidateTiers: incoming.candidateTiers,
        useCaseTags: incoming.useCaseTags,
      );
      final List<frb_config.ConfigRemoteModelEntryDto> nextRemote =
          <frb_config.ConfigRemoteModelEntryDto>[
        for (final frb_config.ConfigRemoteModelEntryDto existing
            in current.remoteModels)
          if (existing.id != cleanId) existing,
        normalized,
      ];
      current = TomlConfigMutator.copyDto(current, remoteModels: nextRemote);
    } else if (patch is RemoveRemoteModelPatch) {
      final String cleanId = _stripCloudPrefix(patch.id);
      final List<frb_config.ConfigRemoteModelEntryDto> nextRemote =
          <frb_config.ConfigRemoteModelEntryDto>[
        for (final frb_config.ConfigRemoteModelEntryDto existing
            in current.remoteModels)
          if (existing.id != cleanId) existing,
      ];
      final List<frb_config.ConfigActiveTierEntryDto> nextTiers =
          <frb_config.ConfigActiveTierEntryDto>[
        for (final frb_config.ConfigActiveTierEntryDto entry
            in current.activeModelTiers)
          if (entry.modelId != cleanId) entry,
      ];
      current = TomlConfigMutator.copyDto(
        current,
        remoteModels: nextRemote,
        activeModelTiers: nextTiers,
      );
    } else if (patch is SchedulingLimitsPatch) {
      patch.validate();
      final String nextToml = patch.toDto().applyToTomlText(current.tomlText);
      current = TomlConfigMutator.copyDto(
        current,
        tomlText: nextToml,
        scheduling: frb_config.ConfigSchedulingSectionDto(
          quantumTokens: BigInt.from(patch.quantumTokens),
          interactiveWeight: patch.interactiveWeight,
          backgroundWeight: patch.backgroundWeight,
          bulkWeight: patch.bulkWeight,
          maxConcurrentRuns: patch.maxConcurrentRuns != null
              ? BigInt.from(patch.maxConcurrentRuns!)
              : null,
        ),
      );
    } else if (patch is EngineMoePatch) {
      patch.validate();
      final String nextToml = patch.toDto().applyToTomlText(current.tomlText);
      current = TomlConfigMutator.copyDto(
        current,
        tomlText: nextToml,
        engineMoe: frb_config.ConfigEngineMoeDto(
          minK: BigInt.from(patch.minK),
          maxK: BigInt.from(patch.maxK),
          topPExperts: patch.topPExperts,
          localityBiasDelta: patch.localityBiasDelta,
          maxColdExpertsPerLayer: BigInt.from(patch.maxColdExpertsPerLayer),
          singletonMissWeightFloor: patch.singletonMissWeightFloor,
        ),
      );
    } else if (patch is AgentTunablesPatch) {
      patch.validate();
      final String nextToml = patch.toDto().applyToTomlText(current.tomlText);
      current = TomlConfigMutator.copyDto(
        current,
        tomlText: nextToml,
        agentTunables: frb_config.ConfigAgentTunablesDto(
          maxTurnSteps: BigInt.from(patch.maxTurnSteps),
          toolTimeoutSecs: BigInt.from(patch.toolTimeoutSecs),
          asyncUpgradeThresholdMs: BigInt.from(patch.asyncUpgradeThresholdMs),
        ),
      );
    } else if (patch is NotificationSettingsPatch) {
      current = TomlConfigMutator.copyDto(
        current,
        tomlText: patch.toDto().applyToTomlText(current.tomlText),
      );
    } else if (patch is KeybindingsConfigPatch) {
      patch.validate();
      current = TomlConfigMutator.copyDto(
        current,
        tomlText: patch.toDto().applyToTomlText(current.tomlText),
      );
    } else {
      final String? updatedToml = tryApplyDynamicPatchToToml(patch, current);
      if (updatedToml == null) {
        throw ArgumentError('Unsupported patch type: ${patch.runtimeType}');
      }
      current = TomlConfigMutator.copyDto(
        current,
        tomlText: updatedToml,
        temperature: patch is SamplingDefaultsPatch ? patch.temperature : null,
        topP: patch is SamplingDefaultsPatch ? patch.topP : null,
        maxOutputTokens:
            patch is SamplingDefaultsPatch ? patch.maxTokens : null,
      );
    }
    _saveDto(current);
    _sendWorkerEntries(
      tierOrAdvancedPatchToWorkerEntries(patch, current: beforeDto),
    );
    if (!_updatesController.isClosed) {
      _updatesController.add(current);
    }
    return current;
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() {
    if (isRealRustLibBridgeReady) {
      return const FrbSettingsConfigGateway().updates();
    }
    return _updatesController.stream;
  }
}
