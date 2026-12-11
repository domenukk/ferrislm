import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../../rust/api/catalogue.dart' as frb_catalogue;
import '../../../rust/api/config.dart' as frb_config;
import '../../../rust/api/mirror/errors.dart';
import '../../../rust/frb_generated.dart';
import '../models/agent_config.dart';
import 'settings_config_error.dart';
import 'settings_config_gateway.dart';
import 'settings_patch.dart';
import 'storage_retention_config_dto.dart';

/// [SettingsConfigGateway] backed by the `flm-ffi` bridge (`L181.D` strongly-typed SSOT).
final class FrbSettingsConfigGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  const FrbSettingsConfigGateway();

  static const String _bridgeNotInitialisedReason =
      'local configuration storage is not connected in this session';
  static const String _cloudIdPrefix = 'cloud:';

  static String _stripCloudPrefix(String rawId) {
    final String trimmed = rawId.trim();
    return trimmed.startsWith(_cloudIdPrefix)
        ? trimmed.substring(_cloudIdPrefix.length)
        : trimmed;
  }

  void _requireBridge() {
    if (!isRealRustLibBridgeReady) {
      throw const ConfigStoreUnavailable(reason: _bridgeNotInitialisedReason);
    }
  }

  frb_config.ConfigOverviewDto _toDto(frb_config.ConfigOverviewSnapshot raw) {
    try {
      return frb_config.snapshotToDto(snapshot: raw);
    } on ChatError catch (error, stackTrace) {
      debugPrint(
        '[FrbSettingsConfigGateway] snapshotToDto failed: $error\n$stackTrace',
      );
      throw ConfigStoreFailure(error: error);
    }
  }

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async {
    _requireBridge();
    try {
      return _toDto(await frb_config.configSnapshot());
    } on ChatError catch (error, stackTrace) {
      debugPrint(
        '[FrbSettingsConfigGateway] configSnapshot failed: $error\n$stackTrace',
      );
      throw ConfigStoreFailure(error: error);
    }
  }

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    patch.validate();
    _requireBridge();
    try {
      final frb_config.ConfigPatch rustPatch = _toRustPatch(patch);
      return _toDto(await frb_config.configApply(patch: rustPatch));
    } on ChatError catch (error, stackTrace) {
      debugPrint(
        '[FrbSettingsConfigGateway] configApply failed: $error\n$stackTrace',
      );
      throw ConfigStoreFailure(error: error);
    }
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() {
    _requireBridge();
    return frb_config.configStream().map(_toDto);
  }

  @override
  Future<frb_config.ConfigOverviewDto> handleTierPatch(Object patch) async {
    validateDynamicConfigPatch(patch);
    if (patch is SettingsPatch) {
      return apply(patch);
    }
    _requireBridge();
    try {
      if (patch is UpsertRemoteModelPatch) {
        final frb_config.ConfigRemoteModelEntryDto incoming = patch.entry;
        final String cleanId = _stripCloudPrefix(incoming.id);
        if (cleanId.isEmpty) {
          throw ArgumentError.value(
            incoming.id,
            'id',
            'Remote catalogue model ID must not be empty.',
          );
        }
        final String cleanRemoteModelId = incoming.remoteModelId.trim();
        if (cleanRemoteModelId.isEmpty) {
          throw ArgumentError.value(
            incoming.remoteModelId,
            'remoteModelId',
            'Remote model identifier must not be empty.',
          );
        }
        final frb_catalogue.RemoteModelRegistrationDto dto =
            frb_catalogue.RemoteModelRegistrationDto(
          preset: incoming.preset,
          endpointUrl: incoming.endpointUrl,
          remoteModelId: cleanRemoteModelId,
          displayName: incoming.displayName.trim().isNotEmpty
              ? incoming.displayName.trim()
              : null,
          apiKey: null,
          contextWindow:
              (incoming.contextWindow != null && incoming.contextWindow! > 0)
                  ? incoming.contextWindow
                  : null,
          supportsVision: incoming.supportsVision,
          supportsAudio: incoming.supportsAudio,
          supportsVideo: incoming.supportsVideo,
          supportsTools: incoming.supportsTools,
          supportsThinking: incoming.supportsThinking,
          assignActiveTier: null,
          useCaseTags: incoming.useCaseTags,
        );
        await frb_catalogue.addRemoteCatalogueModel(dto: dto);
        return await snapshot();
      }
      if (patch is RemoveRemoteModelPatch) {
        final String cleanId = _stripCloudPrefix(patch.id);
        if (cleanId.isEmpty) {
          throw ArgumentError.value(
            patch.id,
            'id',
            'Remote catalogue model ID must not be empty.',
          );
        }
        await frb_catalogue.removeRemoteCatalogueModel(id: cleanId);
        return await snapshot();
      }
      if (patch is ModelTierSlotActivePatch) {
        final String? rawModel = patch.modelId?.trim();
        final String? cleanModel = (rawModel != null && rawModel.isNotEmpty)
            ? _stripCloudPrefix(rawModel)
            : null;
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchModelTierSlotActive(
              slot: patch.slot.trim(),
              modelId: cleanModel,
            ),
          ),
        );
      }
      if (patch is SubagentRoleTierPatch) {
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchSubagentRoleTier(
              role: patch.role.trim(),
              slot: patch.slot.trim(),
            ),
          ),
        );
      }
      if (patch is SchedulingLimitsPatch) {
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchSchedulingLimits(
              quantumTokens: BigInt.from(patch.quantumTokens),
              interactiveWeight: patch.interactiveWeight,
              backgroundWeight: patch.backgroundWeight,
              bulkWeight: patch.bulkWeight,
              maxConcurrentRuns: patch.maxConcurrentRuns != null
                  ? BigInt.from(patch.maxConcurrentRuns!)
                  : null,
            ),
          ),
        );
      }
      if (patch is EngineMoePatch) {
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchEngineMoe(
              minK: BigInt.from(patch.minK),
              maxK: BigInt.from(patch.maxK),
              topPExperts: patch.topPExperts,
              localityBiasDelta: patch.localityBiasDelta,
              maxColdExpertsPerLayer: BigInt.from(patch.maxColdExpertsPerLayer),
              singletonMissWeightFloor: patch.singletonMissWeightFloor,
            ),
          ),
        );
      }
      if (patch is AgentTunablesPatch) {
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchAgentTunables(
              maxTurnSteps: BigInt.from(patch.maxTurnSteps),
              toolTimeoutSecs: BigInt.from(patch.toolTimeoutSecs),
              asyncUpgradeThresholdMs:
                  BigInt.from(patch.asyncUpgradeThresholdMs),
            ),
          ),
        );
      }
      if (patch is NotificationSettingsPatch) {
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchNotificationSettings(
              systemNotifications: patch.systemNotifications,
              sound: patch.sound,
              attentionBanner: patch.attentionBanner,
            ),
          ),
        );
      }
      if (patch is KeybindingsConfigPatch) {
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchKeybindings(
              vimMode: patch.vimMode,
              leaderKey: patch.leaderKey.trim(),
            ),
          ),
        );
      }
      if (patch is HubSettingsPatch) {
        final String? cleanEp = patch.endpoint?.trim();
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchHubSettings(
              endpoint:
                  (cleanEp != null && cleanEp.isNotEmpty) ? cleanEp : null,
              maxParallelFiles: patch.maxParallelFiles != null
                  ? BigInt.from(patch.maxParallelFiles!)
                  : null,
              token: patch.token?.trim(),
            ),
          ),
        );
      }
      if (patch is StorageRetentionConfigPatch) {
        final int? effectiveRetention =
            (patch.retentionDays != null && patch.retentionDays! > 0)
                ? patch.retentionDays
                : null;
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchStorageRetention(
              retentionDays: effectiveRetention,
              snapshotIntervalTurns: patch.snapshotIntervalTurns != null
                  ? BigInt.from(patch.snapshotIntervalTurns!)
                  : null,
            ),
          ),
        );
      }
      if (patch is SamplingDefaultsPatch) {
        return _toDto(
          await frb_config.configApply(
            patch: frb_config.patchSamplingDefaults(
              temperature: patch.temperature,
              topP: patch.topP,
              topK: patch.topK != null ? BigInt.from(patch.topK!) : null,
              maxTokens: patch.maxTokens != null
                  ? BigInt.from(patch.maxTokens!)
                  : null,
            ),
          ),
        );
      }
      final frb_config.ConfigOverviewDto? currentSnapshot =
          patch is HooksConfigPatch ? await snapshot() : null;
      final String structuredJson = encodeStructuredConfigPatchJson(
        patch,
        current: currentSnapshot,
      );
      return _toDto(
        await frb_config.configApply(
          patch: frb_config.patchRawToml(toml: structuredJson),
        ),
      );
    } on ChatError catch (error, stackTrace) {
      debugPrint(
        '[FrbSettingsConfigGateway] handleTierPatch failed: $error\n$stackTrace',
      );
      throw ConfigStoreFailure(error: error);
    }
  }

  frb_config.ConfigPatch _toRustPatch(SettingsPatch patch) => switch (patch) {
        ThemeModePatch(:final mode) =>
          frb_config.patchThemeMode(themeMode: mode.wireName),
        AutoresumePatch(:final policy) =>
          frb_config.patchAutoresume(policy: policy.wireName),
        TtsResponseModePatch(:final mode) =>
          frb_config.patchTtsResponseMode(mode: mode.wireName),
        final DefaultBackendPatch backendPatch => frb_config
            .patchDefaultBackend(backend: backendPatch.effectiveRoutingTarget),
        RemoteEndpointPatch(:final endpoint) =>
          frb_config.patchRemoteEndpoint(endpoint: endpoint),
        RemoteDefaultModelPatch(:final model) =>
          frb_config.patchRemoteDefaultModel(model: model),
        RemoteProviderPatch(:final provider) =>
          frb_config.patchRemoteProvider(provider: provider),
        LocalModelPathPatch() => frb_config.patchRawToml(
            toml: encodeStructuredConfigPatchJson(patch),
          ),
        LocalMaxContextPatch(:final tokens) =>
          frb_config.patchLocalMaxContext(maxContext: tokens),
        SamplingTemperaturePatch(:final value) =>
          frb_config.patchSamplingTemperature(temperature: value),
        SamplingTopPPatch(:final value) =>
          frb_config.patchSamplingTopP(topP: value),
        SamplingMaxOutputTokensPatch(:final tokens) =>
          frb_config.patchSamplingMaxOutputTokens(maxOutputTokens: tokens),
        SamplingSeedPatch(:final seed) => frb_config.patchSamplingSeed(
            seed: seed == null ? null : BigInt.from(seed),
          ),
        ActivePresetPatch(:final presetId) =>
          frb_config.patchActivePreset(preset: presetId),
        AllowedModelsPatch(:final models) =>
          frb_config.patchAllowedModels(models: models),
        AllowAgentConfigEditPatch(:final allow) =>
          frb_config.patchAllowAgentConfigEdit(allow: allow),
        ToolEnabledPatch(:final tool, :final enabled) =>
          frb_config.patchToolEnabled(tool: tool, enabled: enabled),
        McpServerEnabledPatch(:final serverId, :final enabled) => frb_config
            .patchMcpServerEnabled(serverId: serverId, enabled: enabled),
        ImportMcpJsonPatch(:final json) =>
          frb_config.patchImportMcpJson(json: json),
        McpServerExposureScopePatch() => frb_config.patchRawToml(
            toml: encodeStructuredConfigPatchJson(patch),
          ),
        McpServerAuthTokenPatch() => frb_config.patchRawToml(
            toml: encodeStructuredConfigPatchJson(patch),
          ),
        OnboardingCompletedPatch(:final completed) =>
          frb_config.patchOnboardingCompleted(completed: completed),
        MicrophonePermissionPatch(:final granted) =>
          frb_config.patchMicrophonePermissionGranted(granted: granted),
        BackgroundServicePermissionPatch(:final granted) =>
          frb_config.patchBackgroundServicePermissionGranted(granted: granted),
        RedactSecretsInLogsPatch() => frb_config.patchRawToml(
            toml: encodeStructuredConfigPatchJson(patch),
          ),
        SessionEphemeralPatch() => frb_config.patchRawToml(
            toml: encodeStructuredConfigPatchJson(patch),
          ),
        DefaultSessionModePatch(:final mode) =>
          frb_config.patchDefaultSessionMode(mode: mode.configSessionMode),
        SettingsLastCategoryPatch(:final category) =>
          frb_config.patchSettingsLastCategory(category: category.name),
        final TrajectoryMaintenancePatch maint =>
          _toTrajectoryMaintenancePatch(maint),
        final PythonToolsSandboxPatch sandbox =>
          _toPythonToolsSandboxPatch(sandbox),
        ShellUseInternalShellPatch(:final useInternalShell) =>
          frb_config.patchShellUseInternalShell(enabled: useInternalShell),
        ShellEnabledOnMobilePatch() => frb_config.patchRawToml(
            toml: encodeStructuredConfigPatchJson(patch),
          ),
        ShellTermuxBridgeEnabledPatch() => frb_config.patchRawToml(
            toml: encodeStructuredConfigPatchJson(patch),
          ),
        ShellDefaultEnginePatch() => frb_config.patchRawToml(
            toml: encodeStructuredConfigPatchJson(patch),
          ),
        ShellCommandPatternsPatch(:final patterns) =>
          frb_config.patchShellCommandPatterns(patterns: patterns),
        PolicyClassDecisionPatch(:final className, :final decision) =>
          frb_config.patchPolicyClassDecision(
            className: className,
            decision: decision.wireName,
          ),
        PolicyToolOverridePatch(:final tool, :final decision) =>
          frb_config.patchPolicyToolOverride(
            tool: AgentConfig.canonicalToolKey(tool),
            decision: decision.wireName,
          ),
        PolicyAllowlistFilesPatch(:final files) =>
          frb_config.patchPolicyAllowlistFiles(files: files),
        PolicyAllowlistDirectoriesPatch(:final directories) =>
          frb_config.patchPolicyAllowlistDirectories(directories: directories),
        SandboxAllowLanPatch(:final allowLan) =>
          frb_config.patchSandboxAllowLan(allowLan: allowLan),
        final SandboxLimitsPatch limits => _toSandboxLimitsPatch(limits),
        MemoryBudgetSettingsPatch() => frb_config.patchRawToml(
            toml: encodeStructuredConfigPatchJson(patch),
          ),
        OrchestratorSubagentModePatch(:final mode) =>
          frb_config.patchOrchestratorSubagentMode(mode: mode.wireName),
        WgpuShaderBoundsPatch(:final policy) =>
          frb_config.patchWgpuShaderBounds(policy: policy.wireName),
        RawTomlPatch(:final toml) => frb_config.patchRawToml(toml: toml),
      };

  static frb_config.ConfigPatch _toTrajectoryMaintenancePatch(
    TrajectoryMaintenancePatch patch,
  ) =>
      frb_config.patchRawToml(toml: encodeStructuredConfigPatchJson(patch));

  static frb_config.ConfigPatch _toPythonToolsSandboxPatch(
    PythonToolsSandboxPatch patch,
  ) =>
      frb_config.patchRawToml(toml: encodeStructuredConfigPatchJson(patch));

  static frb_config.ConfigPatch _toSandboxLimitsPatch(
    SandboxLimitsPatch limits,
  ) =>
      frb_config.patchSandboxLimits(
        maxToolMemoryMb: BigInt.from(limits.maxToolMemoryMb),
        maxPythonSuspensions: BigInt.from(limits.maxPythonSuspensions),
        maxTraversalEntries: BigInt.from(limits.maxTraversalEntries),
      );
}
