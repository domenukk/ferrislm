import 'dart:async';

import 'package:flutter/foundation.dart' show debugPrint, kDebugMode, kIsWeb;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/platform/web_adapter.dart';
import '../../../core/services/secure_token_platform_stub.dart'
    if (dart.library.io) '../../../core/services/secure_token_platform_io.dart'
    if (dart.library.js_interop) '../../../core/services/secure_token_platform_web.dart'
    as token_platform;
import '../../../core/services/secure_token_storage.dart';
import '../../../core/services/tts_service.dart';
import '../../../core/theme/app_theme_mode.dart';
import '../../../core/utils/platform_utils.dart';
import '../../../rust/api/config.dart';
import '../../../rust/api/mirror/errors.dart';
import '../../../rust/api/storage.dart' as frb_storage;
import '../../../rust/frb_generated.dart' show isRealRustLibBridgeReady;
import '../data/autoresume_policy.dart';
import '../data/settings_config_error.dart';
import '../data/settings_config_gateway.dart';
import '../data/settings_patch.dart';
import '../data/tune_assistant_toml_codec.dart';
import '../models/agent_config.dart';
import '../models/builtin_tool_name.dart';
import '../models/settings_category.dart';
import '../models/settings_state.dart';
import '../presentation/backend_picker.dart';
import '../../model/presentation/cloud_tier_models.dart'
    show CloudProviderPresetOption;
import 'mcp_server_config_coordinator.dart';
import 'settings_load_state.dart';
import 'settings_permissions_coordinator.dart';
import 'settings_trajectory_maintenance_coordinator.dart';

export 'mcp_server_config_coordinator.dart';
export 'settings_permissions_coordinator.dart';
export 'settings_trajectory_maintenance_coordinator.dart';

/// Projection of the Rust-owned configuration (`agent.toml`) for the Flutter UI.
///
/// The Rust config service is the single store of record: the initial [SettingsState] is built
/// from `config_snapshot`, every setter goes through `config_apply` and re-projects the snapshot
/// Rust returns, and `config_stream` keeps the projection live when the CLI, the agent or an
/// external editor changes the file. Load/apply failures are surfaced through [loadState];
/// nothing is ever replaced by a Dart-side default.
///
/// Only two values never touch `agent.toml`: the bearer token (secure storage, by reference) and
/// the debug-only demo-mode flag (process lifetime only).
class ConfigProjectionNotifier extends StateNotifier<SettingsState> {
  ConfigProjectionNotifier({
    SettingsConfigGateway gateway = const FrbSettingsConfigGateway(),
    WebPlatformAdapter webAdapter = const WebPlatformAdapter(),
    SecureTokenStorage? secureTokenStorage,
    void Function(TtsResponseMode)? onSyncTtsMode,
  })  : _gateway = gateway,
        _webAdapter = webAdapter,
        _secureTokenStorage = secureTokenStorage ??
            KeystoreSecureTokenStorage(
              forceVolatileTestMode: PlatformUtils.isTestEnvironment,
            ),
        _onSyncTtsMode = onSyncTtsMode,
        super(_preSnapshotPlaceholder(webAdapter)) {
    _initialLoad = _runInitializeSerialized();
  }

  /// Query parameter (`?demo=true`) that enables demo mode on debug web builds.
  static const String _demoQueryParam = 'demo';

  /// Environment variable (`FLM_DEMO_MODE=1`) that enables demo mode on debug native builds.
  static const String _demoEnvVar = 'FLM_DEMO_MODE';

  /// Pre-completed root-zone sentinel returned by `StreamSubscription.cancel()` when no async
  /// `onCancel` callback is registered (`Future._nullFuture`). Skipping `await` on this exact
  /// sentinel keeps `reload()` inside `FakeAsync` widget zones while still awaiting real async
  /// `onCancel` futures.
  static final Future<void> _syncCancelledSubscriptionSentinel = Zone.root.run(
    () => StreamController<void>.broadcast().stream.listen(null).cancel(),
  );

  final SettingsConfigGateway _gateway;
  final WebPlatformAdapter _webAdapter;
  final SecureTokenStorage _secureTokenStorage;
  final void Function(TtsResponseMode)? _onSyncTtsMode;
  final McpServerConfigCoordinator _mcpCoordinator =
      const McpServerConfigCoordinator();

  /// Loading / ready / failed lifecycle of the snapshot, rendered by the Settings screen.
  final SettingsLoadStateNotifier loadState = SettingsLoadStateNotifier();

  StreamSubscription<ConfigOverviewDto>? _subscription;
  ConfigOverviewDto? _lastProjectedDto;
  SettingsState? _preOptimisticState;
  Future<void>? _applyQueue;
  int _applySequence = 0;
  int _pendingApplies = 0;
  int _tokenOpGeneration = 0;
  bool _initInFlight = false;
  bool _needsReloadAfterInit = false;
  bool _hydratedWithRealRustBridge = false;
  late Future<void> _initialLoad;

  /// Completes when the first snapshot read (or its failure) has been recorded in [loadState].
  Future<void> get initialLoad => _initialLoad;

  /// Whether the active projection hydrated while [isRealRustLibBridgeReady] was true.
  bool get hydratedWithRealRustBridge => _hydratedWithRealRustBridge;

  /// Whether [reload] should run after bootstrap because hydration occurred before `RustLib.init()`.
  bool get needsPostBootstrapBridgeReload =>
      !_hydratedWithRealRustBridge && isRealRustLibBridgeReady;

  /// Exposes the underlying [SecureTokenStorage] service.
  SecureTokenStorage get secureTokenStorage => _secureTokenStorage;

  /// Effective current settings state snapshot for extensions and coordinators.
  SettingsState get currentState => state;

  /// State shown until the first snapshot arrives; the Settings screen renders [SettingsLoading]
  /// or [SettingsLoadFailed] on top of it, so these values are never presented as persisted.
  static SettingsState _preSnapshotPlaceholder(WebPlatformAdapter webAdapter) {
    final bool hasLocalOrWebGpu =
        webAdapter.allowsLocalEngine || webAdapter.allowsWebGpuEngine;
    return SettingsState(
      isRemoteBackend: !hasLocalOrWebGpu,
      backendMode: webAdapter.allowsWebGpuEngine
          ? InferenceBackendMode.webGpuBrowser
          : (webAdapter.allowsLocalEngine
              ? InferenceBackendMode.localOnDevice
              : InferenceBackendMode.remoteServer),
      remoteUrl: SettingsState.defaultRemoteUrl,
      demoMode: _demoModeRequestedAtLaunch(),
    );
  }

  static const String _demoTrueLiteral = 'true';
  static const String _demoEnabledEnvValue = '1';

  /// Demo mode is a developer & E2E testing aid activated via `?demo=true` on Web or debug env vars.
  static bool _demoModeRequestedAtLaunch() {
    final bool rawDemoFlag =
        Uri.base.queryParameters[_demoQueryParam] == _demoTrueLiteral ||
            (!kIsWeb &&
                token_platform.readHostEnvironmentVariable(_demoEnvVar) ==
                    _demoEnabledEnvValue);
    final bool isDemoMode = (kDebugMode || kIsWeb) && rawDemoFlag;
    return isDemoMode;
  }

  Future<void> _runInitializeSerialized() async {
    if (!mounted) {
      return;
    }
    _initInFlight = true;
    try {
      do {
        _needsReloadAfterInit = false;
        final StreamSubscription<ConfigOverviewDto>? activeSub = _subscription;
        _subscription = null;
        if (activeSub != null) {
          final Future<void> cancelFuture = activeSub.cancel();
          if (!identical(cancelFuture, _syncCancelledSubscriptionSentinel)) {
            await cancelFuture;
          }
        }
        if (!mounted) {
          return;
        }
        await _initializeOnce();
        if (!mounted) {
          return;
        }
      } while (_needsReloadAfterInit && mounted);
    } finally {
      _initInFlight = false;
    }
  }

  Future<void> _hydrateProviderBearerTokenForCurrentState(
    int initTokenGen,
  ) async {
    if (!mounted) {
      return;
    }
    final CloudProviderPresetOption initialPreset =
        _resolvePresetForState(state, fallbackToken: '');
    final bool allowLegacy =
        VaultSecretWireKeys.allowsLegacyBearerFallback(initialPreset.slug);
    final String? providerToken = await _secureTokenStorage.readProviderToken(
      initialPreset.slug,
      allowLegacyFallback: allowLegacy,
    );
    if (!mounted) {
      return;
    }
    if (initTokenGen == _tokenOpGeneration) {
      state = state.copyWith(bearerToken: providerToken ?? '');
    }
  }

  Future<void> _initializeOnce() async {
    if (!mounted) {
      return;
    }
    _hydratedWithRealRustBridge = false;
    loadState.markLoading();
    final int initTokenGen = _tokenOpGeneration;
    try {
      final bool bridgeReadyBeforeSnapshot = isRealRustLibBridgeReady;
      final ConfigOverviewDto dto = await _gateway.snapshot();
      if (!mounted) {
        return;
      }
      _project(dto);
      await _hydrateProviderBearerTokenForCurrentState(initTokenGen);
      if (!mounted) {
        return;
      }
      _hydratedWithRealRustBridge =
          bridgeReadyBeforeSnapshot && isRealRustLibBridgeReady;
      loadState.markReady(dto);
      _subscribe();
    } on StateError catch (error, stackTrace) {
      debugPrint(
        '[SettingsProvider] _initialize vault/bridge unavailable: $error\n$stackTrace',
      );
      if (mounted) {
        loadState.markFailed(ConfigStoreUnavailable(reason: error.message));
      }
    } on ConfigStoreUnavailable catch (error) {
      debugPrint(
        '[SettingsProvider] _initialize store unavailable (in-memory fallback): $error',
      );
      await _hydrateProviderBearerTokenForCurrentState(initTokenGen);
      if (mounted) {
        loadState.markFailed(error);
      }
    } on SettingsConfigError catch (error, stackTrace) {
      debugPrint(
        '[SettingsProvider] _initialize snapshot failed: $error\n$stackTrace',
      );
      await _hydrateProviderBearerTokenForCurrentState(initTokenGen);
      if (mounted) {
        loadState.markFailed(error);
      }
    }
  }

  /// Re-reads the snapshot after a failure (the "Retry" action of the error card).
  Future<void> reload() {
    if (_initInFlight) {
      _needsReloadAfterInit = true;
      return _initialLoad;
    }
    _initialLoad = _runInitializeSerialized();
    return _initialLoad;
  }

  void _subscribe() {
    _subscription = _gateway.updates().listen(
      (ConfigOverviewDto dto) {
        // While our own patches are in flight their responses carry the newest state; an
        // intermediate broadcast would briefly roll a text field back to an older value.
        if (_pendingApplies > 0 || !mounted) {
          return;
        }
        try {
          _project(dto);
          loadState.markReady(dto);
        } on ConfigSnapshotInvalid catch (error, stackTrace) {
          debugPrint(
            '[SettingsProvider] _subscribe projection failed: $error\n$stackTrace',
          );
          loadState.markApplyFailed(error);
        }
      },
      onError: (Object error, StackTrace stackTrace) {
        debugPrint(
          '[SettingsProvider] updates stream onError: $error\n$stackTrace',
        );
        if (error is SettingsConfigError && mounted) {
          loadState.markApplyFailed(error);
          return;
        }
        Error.throwWithStackTrace(error, stackTrace);
      },
    );
  }

  /// Replaces the projection with [dto], keeping the two values Rust does not own.
  void _project(ConfigOverviewDto dto) {
    final TtsResponseMode previousTtsMode = state.ttsResponseMode;
    state = SettingsState.fromDto(
      dto,
      bearerToken: state.bearerToken,
      demoMode: state.demoMode,
      fallbackState: state,
    );
    _lastProjectedDto = dto;
    if (state.ttsResponseMode != previousTtsMode) {
      _onSyncTtsMode?.call(state.ttsResponseMode);
    }
  }

  /// Applies [patch] through Rust after an optimistic local update.
  ///
  /// Patches are serialised so Rust sees them in issue order; only the newest response is
  /// projected. A rejected patch rolls the projection back to the last snapshot and records the
  /// error; an unavailable store keeps the in-memory value and records that nothing persists.
  /// Resolves to `null` once Rust accepted the patch, otherwise to the recorded error so callers
  /// owning derived state can roll it back too.
  Future<T> _enqueueApply<T>(Future<T> Function() action) async {
    final Future<void>? previous = _applyQueue;
    final Completer<void> gate = Completer<void>();
    final Future<void> currentBarrier = gate.future;
    _applyQueue = currentBarrier;
    try {
      if (previous != null) {
        await previous;
      }
      return await action();
    } finally {
      if (identical(_applyQueue, currentBarrier)) {
        _applyQueue = null;
      }
      gate.complete();
    }
  }

  Future<SettingsConfigError?> _apply(
    SettingsPatch patch,
    SettingsState Function(SettingsState current) optimistic,
  ) {
    if (_pendingApplies == 0) {
      _preOptimisticState = state;
    }
    state = optimistic(state);
    final int sequence = ++_applySequence;
    _pendingApplies++;
    return _enqueueApply(() => _applyQueued(patch, sequence));
  }

  Future<SettingsConfigError?> _applyQueued(
    SettingsPatch patch,
    int sequence,
  ) async {
    bool pendingDecremented = false;
    void finishPending() {
      if (!pendingDecremented) {
        pendingDecremented = true;
        _pendingApplies--;
      }
    }

    try {
      final ConfigOverviewDto dto = await _gateway.apply(patch);
      finishPending();
      if (!mounted) {
        return null;
      }
      _lastProjectedDto = dto;
      if (sequence == _applySequence) {
        _project(dto);
        loadState.markReady(dto);
      }
      return null;
    } on ConfigStoreUnavailable catch (error) {
      finishPending();
      debugPrint(
        '[SettingsProvider] _applyQueued store unavailable (in-memory only): $error',
      );
      if (mounted) {
        loadState.markFailed(error);
      }
      return error;
    } on SettingsConfigError catch (error, stackTrace) {
      finishPending();
      debugPrint('[SettingsProvider] _applyQueued failed: $error\n$stackTrace');
      if (!mounted) {
        return error;
      }
      final ConfigOverviewDto? rollback = _lastProjectedDto;
      if (rollback != null &&
          _pendingApplies == 0 &&
          sequence == _applySequence) {
        _project(rollback);
      }
      loadState.markApplyFailed(error);
      return error;
    } on Object catch (error, stackTrace) {
      finishPending();
      debugPrint(
        '[SettingsProvider] _applyQueued unexpected error: $error\n$stackTrace',
      );
      if (mounted && _pendingApplies == 0 && sequence == _applySequence) {
        final ConfigOverviewDto? rollback = _lastProjectedDto;
        if (rollback != null) {
          _project(rollback);
        } else if (_preOptimisticState != null) {
          state = _preOptimisticState!;
        }
      }
      rethrow;
    } finally {
      finishPending();
      if (_pendingApplies == 0) {
        _preOptimisticState = null;
      }
    }
  }

  /// Sets the mode every new session starts in (`[execution].default_mode`).
  ///
  /// The projection has no field of its own for this value; [AgentConfigNotifier] owns the UI
  /// state and rolls back when the returned error is non-null.
  Future<SettingsConfigError?> setDefaultSessionMode(
    SessionExecutionMode mode,
  ) =>
      _apply(DefaultSessionModePatch(mode), (current) => current);

  /// Remembers the Settings page to reopen on (`[ext] ui.settings.last_category`).
  Future<SettingsConfigError?> setSettingsLastCategory(
    SettingsCategory category,
  ) =>
      _apply(SettingsLastCategoryPatch(category), (current) => current);

  /// Sets the spoken response policy (`voice.tts_response_mode`) and syncs the TTS engine.
  ///
  /// Only the typed value is updated optimistically; the TOML rendering and provenance are
  /// projected from the snapshot Rust returns.
  Future<void> setTtsResponseMode(TtsResponseMode mode) {
    _onSyncTtsMode?.call(mode);
    return _apply(
      TtsResponseModePatch(mode),
      (current) => current.copyWith(ttsResponseMode: mode),
    );
  }

  /// Sets the theme (`[ext] ui.theme_mode`).
  Future<void> setThemeMode(AppThemeMode mode) => _apply(
        ThemeModePatch(mode),
        (current) => current.copyWith(themeMode: mode),
      );

  /// Sets what is restored after a reload, quit or crash (`[session].autoresume`).
  Future<void> setAutoresumePolicy(AutoresumePolicy policy) => _apply(
        AutoresumePatch(policy),
        (current) => current.copyWith(autoresumePolicy: policy),
      );

  /// Sets `[model_tiers].orchestrator_subagent_mode` (`L194.B`).
  Future<SettingsConfigError?> setOrchestratorSubagentMode(
    OrchestratorSubagentModeOption mode,
  ) =>
      _apply(
        OrchestratorSubagentModePatch(mode),
        (current) => current.copyWith(orchestratorSubagentMode: mode),
      );

  /// Sets `[engine].wgpu_shader_bounds` (`L192.B`).
  Future<SettingsConfigError?> setWgpuShaderBounds(
    WgpuShaderBoundsOption policy,
  ) =>
      _apply(
        WgpuShaderBoundsPatch(policy),
        (current) => current.copyWith(wgpuShaderBounds: policy),
      );

  /// Updates `[session]` trajectory compression, artifact cleanup, and retention settings.
  Future<void> setTrajectoryMaintenance(TrajectoryMaintenanceConfig config) =>
      _apply(
        TrajectoryMaintenancePatch(config),
        (current) => current.copyWith(trajectoryMaintenance: config),
      );

  /// Trajectory compression and retention convenience setters are coordinated via
  /// [SettingsTrajectoryMaintenanceCoordinator].

  /// Toggles the debug-only demo backend; not reachable in release builds.
  void toggleDemoMode(bool enabled) {
    if (!kDebugMode) {
      throw StateError('Demo mode is only available in debug builds');
    }
    state = state.copyWith(demoMode: enabled);
  }

  /// Sets the active [InferenceBackendMode] (`routing.default`), preserving any configured `[[backends.remote]]` `id`.
  Future<void> setBackendMode(InferenceBackendMode mode) => _apply(
        DefaultBackendPatch(
          mode,
          remoteBackendId: state.remoteBackendId,
        ),
        (current) => current.copyWith(
          backendMode: mode,
          isRemoteBackend: mode == InferenceBackendMode.remoteServer,
        ),
      );

  /// Toggles between Local/WebGPU and Remote backend mode without clamping Web to remote.
  Future<void> toggleRemoteBackend(bool isRemote) {
    if (isRemote) {
      return setBackendMode(InferenceBackendMode.remoteServer);
    }
    if (_webAdapter.allowsWebGpuEngine) {
      return setBackendMode(InferenceBackendMode.webGpuBrowser);
    }
    return setBackendMode(InferenceBackendMode.localOnDevice);
  }

  /// Sets the remote backend endpoint (`[backends.remote[0]].endpoint`).
  Future<void> setRemoteUrl(String url) => _apply(
        RemoteEndpointPatch(url),
        (current) => current.copyWith(remoteUrl: url),
      );

  /// Sets or clears `[backends.remote[0]].default_model` via `patchRemoteDefaultModel`.
  Future<SettingsConfigError?> setRemoteDefaultModel(String? model) {
    final String? normalized =
        (model != null && model.trim().isNotEmpty) ? model.trim() : null;
    return _apply(
      RemoteDefaultModelPatch(normalized),
      (current) => current.copyWith(remoteDefaultModel: normalized ?? ''),
    );
  }

  CloudProviderPresetOption _resolvePresetForState(
    SettingsState current, {
    String? fallbackToken,
  }) {
    final CloudProviderPresetOption? explicit =
        CloudProviderPresetOption.tryFromRemoteProviderWire(
      current.remoteProvider,
    );
    if (explicit != null) {
      return explicit;
    }
    return CloudProviderPresetOption.detectFromUrlAndToken(
      url: current.remoteUrl,
      token: fallbackToken ?? current.bearerToken,
    );
  }

  /// Sets or clears `[backends.remote[0]].provider` via `patchRemoteProvider` and loads that preset's vault token.
  ///
  /// Updates `remoteProvider` and clears `bearerToken` synchronously at entry, then serializes
  /// vault hydration and patch application on [_enqueueApply] guarded by [_tokenOpGeneration]
  /// so an immediate `setBearerToken` paste writes to the new provider slot and is never clobbered.
  Future<SettingsConfigError?> setRemoteProvider(String? provider) {
    final String? normalized = (provider != null && provider.trim().isNotEmpty)
        ? provider.trim()
        : null;
    final int tokenGen = ++_tokenOpGeneration;
    if (_pendingApplies == 0) {
      _preOptimisticState = state;
    }
    state = state.copyWith(
      remoteProvider: normalized,
      clearRemoteProvider: normalized == null,
      bearerToken: '',
    );
    final int sequence = ++_applySequence;
    _pendingApplies++;
    final CloudProviderPresetOption? targetPreset =
        CloudProviderPresetOption.tryFromRemoteProviderWire(normalized);
    return _enqueueApply(() async {
      if (targetPreset != null) {
        final String? savedPresetToken = await _secureTokenStorage
            .readProviderToken(targetPreset.slug, allowLegacyFallback: false);
        if (mounted && tokenGen == _tokenOpGeneration) {
          final String nextBearerToken = savedPresetToken ?? '';
          state = state.copyWith(bearerToken: nextBearerToken);
          if (nextBearerToken.isEmpty) {
            await _secureTokenStorage.deleteBearerToken();
          } else if (VaultSecretWireKeys.allowsLegacyBearerFallback(
            targetPreset.slug,
          )) {
            await _secureTokenStorage.writeBearerToken(nextBearerToken);
          }
        }
      }
      if (!mounted) {
        _pendingApplies--;
        if (_pendingApplies == 0) {
          _preOptimisticState = null;
        }
        return null;
      }
      return _applyQueued(RemoteProviderPatch(normalized), sequence);
    });
  }

  /// Sets the remote bearer token; persisted per-provider via [SecureTokenStorage] on [_enqueueApply].
  ///
  /// The plaintext token is never written to `agent.toml`.
  Future<void> setBearerToken(String token) {
    final int tokenGen = ++_tokenOpGeneration;
    final CloudProviderPresetOption activePreset =
        _resolvePresetForState(state, fallbackToken: token);
    state = state.copyWith(bearerToken: token);
    return _enqueueApply(() async {
      await _secureTokenStorage.writeProviderToken(activePreset.slug, token);
      if (tokenGen == _tokenOpGeneration) {
        if (token.isEmpty) {
          await _secureTokenStorage.deleteBearerToken();
        } else if (VaultSecretWireKeys.allowsLegacyBearerFallback(
          activePreset.slug,
        )) {
          await _secureTokenStorage.writeBearerToken(token);
        }
      }
    });
  }

  /// Changes the system prompt preset new conversations start with.
  Future<void> setActivePreset(String preset) => _apply(
        ActivePresetPatch(preset),
        (current) => current.copyWith(activePreset: preset),
      );

  /// Sets the local context budget in tokens (`[backends.local].max_context`).
  Future<void> setMaxContextLength(int length) => _apply(
        LocalMaxContextPatch(length),
        (current) => current.copyWith(maxContextLength: length),
      );

  /// Sets `sampling.temperature`.
  Future<void> setTemperature(double value) => _apply(
        SamplingTemperaturePatch(value),
        (current) => current.copyWith(
          temperature: value,
          rustConfigToml: TomlConfigMutator.upsertSectionKey(
            current.rustConfigToml,
            'sampling',
            'temperature',
            value.toStringAsFixed(2),
          ),
        ),
      );

  /// Sets `sampling.top_p`.
  Future<void> setTopP(double value) => _apply(
        SamplingTopPPatch(value),
        (current) => current.copyWith(
          topP: value,
          rustConfigToml: TomlConfigMutator.upsertSectionKey(
            current.rustConfigToml,
            'sampling',
            'top_p',
            value.toStringAsFixed(2),
          ),
        ),
      );

  /// Sets `sampling.max_output_tokens`.
  Future<void> setMaxOutputTokens(int value) => _apply(
        SamplingMaxOutputTokensPatch(value),
        (current) => current.copyWith(
          maxOutputTokens: value,
          rustConfigToml: TomlConfigMutator.upsertSectionKey(
            current.rustConfigToml,
            'sampling',
            'max_output_tokens',
            '$value',
          ),
        ),
      );

  /// Pins (`value`) or clears (`null`) `sampling.seed`.
  Future<void> setSeed(int? value) => _apply(
        SamplingSeedPatch(value),
        (current) => current.copyWith(
          seed: value,
          clearSeed: value == null,
          rustConfigToml: TomlConfigMutator.upsertSectionKey(
            current.rustConfigToml,
            'sampling',
            'seed',
            value == null ? null : '$value',
          ),
        ),
      );

  /// Toggles whether a model is allowed for per-message overrides and sub-agents.
  ///
  /// At least one model always stays allowed.
  Future<void> toggleAllowedModel(
    String modelId,
    bool isAllowed, {
    List<String> catalogueModelIds = const <String>[],
  }) {
    final List<String> updated = List<String>.from(state.allowedModels);
    if (isAllowed) {
      if (!updated.contains(modelId)) {
        updated.add(modelId);
      }
    } else {
      updated.remove(modelId);
    }
    return _apply(
      AllowedModelsPatch(updated),
      (current) => current.copyWith(allowedModels: updated),
    );
  }

  /// Clears local cache and resets storage gauge.
  Future<void> clearCache() async {
    final int previousUsageBytes = state.storageUsageBytes;
    state = state.copyWith(storageUsageBytes: 0);
    if (!frb_storage.StorageAnalyzerFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    try {
      await (
        frb_storage.pruneColdPrefixCaches(),
        frb_storage.pruneOrphanedStorage(),
      ).wait;
    } catch (err, st) {
      debugPrint(
        '[ConfigProjectionNotifier] clearCache failed: $err\n$st',
      );
      if (mounted) {
        state = state.copyWith(storageUsageBytes: previousUsageBytes);
        loadState.markApplyFailed(
          ConfigStoreFailure(
            error: ChatError.internal(details: err.toString()),
          ),
        );
      }
    }
  }

  /// Marks the onboarding wizard as completed (`[ext] ui.onboarding_completed`).
  Future<void> completeOnboarding() => _apply(
        const OnboardingCompletedPatch(true),
        (current) => current.copyWith(hasCompletedOnboarding: true),
      );

  /// Records the microphone / voice dictation permission decision.
  Future<void> setMicrophonePermissionGranted(bool granted) => _apply(
        MicrophonePermissionPatch(granted),
        (current) => current.copyWith(microphonePermissionGranted: granted),
      );

  /// Records the background inference service / wake-lock permission decision.
  Future<void> setBackgroundServicePermissionGranted(bool granted) => _apply(
        BackgroundServicePermissionPatch(granted),
        (current) =>
            current.copyWith(backgroundServicePermissionGranted: granted),
      );

  /// Applies a pre-configured [SettingsPermissionsPosture] (recommended, strictReadOnly, autonomousDeveloper).
  Future<void> applyPermissionsPosture(
      SettingsPermissionsPosture posture) async {
    if (!mounted) return;
    state = posture.applyOptimistic(state);
    await setMicrophonePermissionGranted(posture.microphoneGranted);
    if (!mounted) return;
    await setBackgroundServicePermissionGranted(
        posture.backgroundServiceGranted);
    if (!mounted) return;
    for (final BuiltinToolName tool in BuiltinToolName.values) {
      await toggleTool(tool.wireName, posture.isToolPermitted(tool));
      if (!mounted) return;
    }
    await togglePythonEnableVfs(posture.pythonEnableVfs);
    if (!mounted) return;
    await togglePythonEnableRequests(posture.pythonEnableRequests);
    if (!mounted) return;
    await setShellUseInternalShell(posture.shellUseInternalShell);
    if (!mounted) return;
    await setAllowAgentConfigEdit(posture.allowAgentConfigEdit);
  }

  /// Grants all recommended device and workspace permissions during onboarding.
  Future<void> grantRecommendedPermissions() =>
      applyPermissionsPosture(SettingsPermissionsPosture.recommended);

  /// Applies the strict read-only sandbox posture during permissions onboarding.
  Future<void> applyStrictReadOnlyPermissions() =>
      applyPermissionsPosture(SettingsPermissionsPosture.strictReadOnly);

  /// Applies the full autonomous developer posture during permissions onboarding.
  Future<void> applyAutonomousDeveloperPermissions() =>
      applyPermissionsPosture(SettingsPermissionsPosture.autonomousDeveloper);

  /// Toggles `[shell].use_internal_shell` (virtual Rust shell vs host OS shell).
  Future<void> setShellUseInternalShell(bool useInternalShell) => _apply(
        ShellUseInternalShellPatch(useInternalShell),
        (current) => current.copyWith(shellUseInternalShell: useInternalShell),
      );

  /// Toggles whether agents may edit `agent.toml` / `mcp.json` themselves.
  Future<void> setAllowAgentConfigEdit(bool allow) => _apply(
        AllowAgentConfigEditPatch(allow),
        (current) => current.copyWith(allowAgentConfigEdit: allow),
      );

  /// Updates `[tools]` Python sandbox configuration (`python_enable_requests`, `python_enable_vfs`, `[tools.python_enabled_tools]`).
  Future<void> setPythonToolsSandbox(PythonToolsSandboxConfig config) => _apply(
        PythonToolsSandboxPatch(config),
        (current) => current.copyWith(pythonToolsSandbox: config),
      );

  /// Toggles `[tools].python_enable_requests` (virtual `import requests` HTTP client inside Python).
  Future<void> togglePythonEnableRequests(bool enabled) =>
      setPythonToolsSandbox(
        state.pythonToolsSandbox.copyWith(pythonEnableRequests: enabled),
      );

  /// Toggles `[tools].python_enable_vfs` (virtual `open`, `os.path.*`, and `replace_file_content` inside Python).
  Future<void> togglePythonEnableVfs(bool enabled) => setPythonToolsSandbox(
        state.pythonToolsSandbox.copyWith(pythonEnableVfs: enabled),
      );

  /// Toggles one tool specifically inside the Python sandbox (`[tools.python_enabled_tools]`).
  Future<void> togglePythonTool(String toolName, bool enabled) {
    final Map<String, bool> updated = Map<String, bool>.from(
      state.pythonToolsSandbox.pythonEnabledTools,
    )..[toolName] = enabled;
    return setPythonToolsSandbox(
      state.pythonToolsSandbox.copyWith(pythonEnabledTools: updated),
    );
  }

  /// Toggles one built-in or MCP tool in `[tools.enabled_tools]`.
  Future<void> toggleTool(String toolName, bool enabled) {
    final Map<String, bool> updated = Map<String, bool>.from(state.enabledTools)
      ..[toolName] = enabled;
    return _apply(
      ToolEnabledPatch(tool: toolName, enabled: enabled),
      (current) => current.copyWith(enabledTools: updated),
    );
  }

  /// Legacy permission-policy switch; the permission map is the tool enablement map.
  Future<void> toggleToolPermission(String tool, bool allowed) =>
      toggleTool(tool, allowed);

  /// Imports a standard `mcp.json` document.
  ///
  /// Rust parses and validates the document; the merged server list is projected from the
  /// snapshot it returns, so no MCP JSON parsing happens on the Dart side.
  Future<void> importMcpJson(String jsonText) => _apply(
        ImportMcpJsonPatch(jsonText),
        (current) => current.copyWith(
          mcpJsonText: jsonText,
          mcpServers: _mcpCoordinator.parseServersFromJson(
            jsonText,
            existingEnabled: <String, bool>{
              for (final MapEntry<String, McpServerUiModel> e
                  in current.mcpServers.entries)
                e.key: e.value.enabled,
            },
          ),
        ),
      );

  /// Toggles a configured MCP server.
  Future<void> toggleMcpServer(String serverId, bool enabled) {
    final Map<String, McpServerUiModel>? updated = _mcpCoordinator.toggleServer(
      currentServers: state.mcpServers,
      serverId: serverId,
      enabled: enabled,
    );
    if (updated == null) {
      return Future<void>.value();
    }
    return _apply(
      McpServerEnabledPatch(serverId: serverId, enabled: enabled),
      (current) => current.copyWith(mcpServers: updated),
    );
  }

  /// Sets `[mcp].server_exposure_scope` and syncs `expose_builtin_tools_as_server`.
  Future<void> setMcpServerExposureScope(McpServerExposureScopeUi scope) =>
      _apply(
        McpServerExposureScopePatch(scope),
        (current) => current.copyWith(mcpServerExposureScope: scope),
      );

  /// Sets or clears `[mcp].server_auth_token`.
  Future<void> setMcpServerAuthToken(String token) {
    final String trimmed = token.trim();
    return _apply(
      McpServerAuthTokenPatch(trimmed.isEmpty ? null : trimmed),
      (current) => current.copyWith(mcpServerAuthToken: trimmed),
    );
  }

  /// Toggles `[mcp].expose_builtin_tools_as_server` (`POST /mcp` & `flm mcp serve`).
  Future<void> setExposeBuiltinToolsAsServer(bool expose) =>
      setMcpServerExposureScope(
        expose
            ? McpServerExposureScopeUi.loopbackOnly
            : McpServerExposureScopeUi.disabled,
      );

  /// Clears explicit global `[sampling]` slider overrides from `agent.toml` so
  /// active preset/checkpoint defaults take effect again.
  Future<SettingsConfigError?> resetGlobalSamplingDefaults() {
    final String updatedToml =
        TuneAssistantTomlCodec.removeGlobalSampling(state.rustConfigToml);
    final ConfigOverviewDto defaults = TomlConfigMutator.defaultDto();
    return _apply(
      RawTomlPatch(updatedToml),
      (current) => current.copyWith(
        rustConfigToml: updatedToml,
        temperature: defaults.temperature,
        topP: defaults.topP,
        maxOutputTokens: defaults.maxOutputTokens,
        clearSeed: true,
        availablePresets: TomlConfigMutator.extractPresetIdsFromToml(
          updatedToml,
        ),
      ),
    );
  }

  /// Applies a full `agent.toml` document update through the canonical Rust config gateway.
  Future<SettingsConfigError?> applyRawToml(String updatedToml) => _apply(
        RawTomlPatch(updatedToml),
        (current) => current.copyWith(
          rustConfigToml: updatedToml,
          availablePresets: TomlConfigMutator.extractPresetIdsFromToml(
            updatedToml,
          ),
        ),
      );

  /// Applies a typed `[policy]` or `[sandbox]` [SettingsPatch] through the canonical Rust config gateway.
  Future<SettingsConfigError?> applyPolicyOrSandboxPatch(SettingsPatch patch) =>
      _apply(patch, (current) => current);

  /// Persists `[backends.local].model_path` via strongly-typed [LocalModelPathPatch] (`L181.D`).
  Future<SettingsConfigError?> setLocalModelPath(String path) {
    final String trimmed = path.trim();
    return _apply(
      LocalModelPathPatch(trimmed),
      (current) => current.copyWith(
        rustConfigToml: TomlConfigMutator.upsertSectionKey(
          current.rustConfigToml,
          'backends.local',
          'model_path',
          '"$trimmed"',
        ),
      ),
    );
  }

  /// Updates `[ext].ui.redact_secrets_in_logs` and persists to `agent.toml` (`L181.D`).
  Future<SettingsConfigError?> setRedactSecretsInLogs(bool redact) => _apply(
        RedactSecretsInLogsPatch(redact),
        (current) => current.copyWith(redactSecretsInLogs: redact),
      );

  /// Sets (`"true"`) or removes `[ext]."session.ephemeral"` to keep orthogonal
  /// privacy mode 1:1 in sync with the Rust backend.
  Future<SettingsConfigError?> setSessionEphemeral(bool ephemeral) => _apply(
        SessionEphemeralPatch(ephemeral),
        (current) => current.copyWith(
          rustConfigToml: AgentConfig.updateSessionEphemeralInToml(
            current.rustConfigToml,
            ephemeral,
          ),
          extEntries: <ConfigExtEntryUiModel>[
            for (final ConfigExtEntryUiModel e in current.extEntries)
              if (e.key != AgentConfig.sessionEphemeralExtKey) e,
            if (ephemeral)
              const ConfigExtEntryUiModel(
                key: AgentConfig.sessionEphemeralExtKey,
                valueDisplay: AgentConfig.sessionEphemeralTrueLiteral,
                isDeclared: true,
              ),
          ],
        ),
      );

  /// Updates `[shell].enabled_on_mobile` and persists to `agent.toml` (`L181.D`).
  Future<SettingsConfigError?> setShellEnabledOnMobile(bool enabled) => _apply(
        ShellEnabledOnMobilePatch(enabled),
        (current) => current.copyWith(shellEnabledOnMobile: enabled),
      );

  /// Updates `[shell].termux_bridge_enabled` and persists to `agent.toml` (`L181.D`).
  Future<SettingsConfigError?> setShellTermuxBridgeEnabled(bool enabled) =>
      _apply(
        ShellTermuxBridgeEnabledPatch(enabled),
        (current) => current.copyWith(shellTermuxBridgeEnabled: enabled),
      );

  /// Updates `[shell].default_engine` and persists to `agent.toml` (`L181.D`).
  Future<SettingsConfigError?> setShellDefaultEngine(String engine) {
    final String trimmed = engine.trim();
    return _apply(
      ShellDefaultEnginePatch(trimmed),
      (current) => current.copyWith(shellDefaultEngine: trimmed),
    );
  }

  /// Updates `[memory].mode` and persists to `agent.toml` (`L181.D`).
  Future<SettingsConfigError?> setMemoryCoexistenceMode(String mode) {
    final String trimmed = mode.trim();
    return _apply(
      MemoryBudgetSettingsPatch(coexistenceMode: trimmed),
      (current) => current.copyWith(memoryCoexistenceMode: trimmed),
    );
  }

  /// Updates `[memory].max_total_bytes` and persists to `agent.toml` (`L181.D`).
  Future<SettingsConfigError?> setCustomMaxRamBytes(int? bytes) => _apply(
        MemoryBudgetSettingsPatch(
          customMaxRamBytes: bytes,
          clearCustomMaxRamBytes: bytes == null,
        ),
        (current) => current.copyWith(
          customMaxRamBytes: bytes,
          clearCustomMaxRamBytes: bytes == null,
        ),
      );

  /// Updates `[ext].ui.max_rss_gib` and persists to `agent.toml` (`L181.D`).
  Future<SettingsConfigError?> setMaxRssGib(int maxRssGib) => _apply(
        MemoryBudgetSettingsPatch(maxRssGib: maxRssGib),
        (current) => current.copyWith(maxRssGib: maxRssGib),
      );

  /// Updates `[ext].ui.vram_headroom_mib` and persists to `agent.toml` (`L181.D`).
  Future<SettingsConfigError?> setVramHeadroomMib(int vramHeadroomMib) =>
      _apply(
        MemoryBudgetSettingsPatch(vramHeadroomMib: vramHeadroomMib),
        (current) => current.copyWith(vramHeadroomMib: vramHeadroomMib),
      );

  /// Updates `[ext].ui.class_s_chunk_size` and persists to `agent.toml` (`L181.D`).
  Future<SettingsConfigError?> setClassSChunkSize(int classSChunkSize) =>
      _apply(
        MemoryBudgetSettingsPatch(classSChunkSize: classSChunkSize),
        (current) => current.copyWith(classSChunkSize: classSChunkSize),
      );

  /// Adds or updates a configured MCP server (`stdio` or `http`) and persists `mcp.json`.
  Future<void> addMcpServer({
    required String id,
    required String transport,
    required String endpoint,
    List<String> args = const <String>[],
    String? authToken,
  }) {
    final McpServerAddResult? result = _mcpCoordinator.prepareAddServer(
      currentServers: state.mcpServers,
      currentMcpJsonText: state.mcpJsonText,
      id: id,
      transport: transport,
      endpoint: endpoint,
      args: args,
      authToken: authToken,
    );
    if (result == null) {
      return Future<void>.value();
    }
    return _apply(
      ImportMcpJsonPatch(result.updatedJson),
      (current) => current.copyWith(
        mcpServers: result.updatedServers,
        mcpJsonText: result.updatedJson,
      ),
    );
  }

  /// Removes a configured MCP server by `serverId` and persists `mcp.json`.
  Future<void> removeMcpServer(String serverId) {
    final McpServerRemoveResult result = _mcpCoordinator.prepareRemoveServer(
      currentServers: state.mcpServers,
      currentMcpJsonText: state.mcpJsonText,
      serverId: serverId,
    );
    return _apply(
      ImportMcpJsonPatch(result.updatedJson),
      (current) => current.copyWith(
        mcpServers: result.updatedServers,
        mcpJsonText: result.updatedJson,
      ),
    );
  }

  @override
  void dispose() {
    unawaited(_subscription?.cancel());
    super.dispose();
  }
}

/// Backwards compatibility alias for [ConfigProjectionNotifier].
typedef SettingsNotifier = ConfigProjectionNotifier;

/// Global provider for the application settings projection.
final settingsProvider =
    StateNotifierProvider<ConfigProjectionNotifier, SettingsState>((ref) {
  return ConfigProjectionNotifier(
    gateway: ref.watch(settingsConfigGatewayProvider),
    secureTokenStorage: ref.watch(secureTokenStorageProvider),
    onSyncTtsMode: (TtsResponseMode mode) {
      ref.read(ttsProvider.notifier).setResponseMode(mode);
    },
  );
});
