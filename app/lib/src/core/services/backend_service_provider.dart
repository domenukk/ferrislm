import 'dart:async';

import 'package:flutter/foundation.dart'
    show debugPrint, immutable, mapEquals, setEquals;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../features/composer/providers/composer_provider.dart';
import '../../features/model/presentation/cloud_tier_controls.dart';
import '../../features/model/providers/model_manager_provider.dart';
import '../../features/settings/data/agent_tunables_config_patches.dart';
import '../../features/settings/data/settings_config_gateway.dart'
    show
        ConfigOverviewDtoHubExtension,
        SettingsConfigGateway,
        settingsConfigGatewayProvider;
import '../../features/settings/models/agent_config.dart';
import '../../features/settings/models/settings_state.dart';
import '../../features/settings/presentation/backend_picker.dart';
import '../../features/settings/providers/agent_config_provider.dart';
import '../../features/settings/providers/settings_provider.dart';
import '../../rust/api/app.dart' as frb_app;
import '../../rust/api/config.dart' as frb_config;
import '../../rust/api/dto.dart';
import '../../rust/api/mirror/models.dart' hide SessionExecutionMode;
import '../../rust/frb_generated.dart' show RustLib;
import '../platform/platform_detector.dart';
import '../startup/app_startup_controller.dart';
import '../utils/platform_utils.dart';
import 'backend_service.dart';
import 'frb_backend_service.dart';
import 'remote_backend_service.dart';
import 'secure_token_storage.dart';
import 'turn_event.dart';
import 'webgpu_worker_backend_service.dart';

export 'backend_service.dart' show SandboxCapableBackendService;
export 'sampling_parameters.dart';

export 'webgpu_worker_backend_service.dart'
    show
        BrowserModelVerdict,
        BrowserModelVerdictStatus,
        HfBrowserDownloadNotifier,
        WorkerRequestMessage,
        WorkerResponseMessage,
        HfBrowserDownloadState,
        HfBrowserDownloadStatus,
        KnownHubAlias,
        KnownHubAliases,
        WebGpuWorkerBackendService,
        hfBrowserDownloadProvider,
        webGpuWorkerBackendServiceProvider,
        webWorkerRpcTransportProvider;

/// Configuration hook allowing test suites (`app/test/helpers/`) to register a test [BackendService] factory (`L168.A.1`).
abstract final class BackendServiceProviderConfig {
  static BackendService Function()? defaultTestBackendFactory;
}

/// Single-flight FFI [BackendService] deduplicating `initApp` and serializing two-way `configureBackend` transitions.
class FfiBackendService extends FrbBackendService {
  final Future<void> Function(AppConfig cfg)? _initRunnerOverride;

  const FfiBackendService({
    Future<void> Function(AppConfig cfg)? initRunnerOverride,
  }) : _initRunnerOverride = initRunnerOverride;

  static Future<void>? _initAppInFlight;
  static String? _initializedModelsDir;
  static FfiBackendConfig? _desiredBackendConfig;
  static FfiBackendConfig? _lastAppliedBackendConfig;
  static Future<void>? _configureBackendQueue;

  /// Directory path most recently initialized by [init] / [initApp] / [ensureAppInitialized].
  static String? get initializedModelsDir => _initializedModelsDir;

  /// Latest requested [FfiBackendConfig] target synchronously recorded before async queue drain.
  static FfiBackendConfig? get desiredBackendConfig => _desiredBackendConfig;

  /// Most recently applied [FfiBackendConfig], if any.
  static FfiBackendConfig? get lastAppliedBackendConfig =>
      _lastAppliedBackendConfig;

  /// Whether an `initApp` call is currently in-flight.
  static bool get hasInFlightInit => _initAppInFlight != null;

  /// Resets cached single-flight state between unit tests.
  static void resetForTesting() {
    _initAppInFlight = null;
    _initializedModelsDir = null;
    _desiredBackendConfig = null;
    _lastAppliedBackendConfig = null;
    _configureBackendQueue = null;
  }

  /// Serializes `frb_app.configureBackend` calls in FIFO order so rapid `Local <-> Remote`
  /// transitions always converge on [_desiredBackendConfig] and never race `send()`/`getCapabilities()`.
  static Future<void> ensureBackendConfigured(FfiBackendConfig desired) {
    _desiredBackendConfig = desired;
    if (_lastAppliedBackendConfig == desired &&
        _configureBackendQueue == null) {
      return Future<void>.value();
    }
    final Future<void>? prev = _configureBackendQueue;
    final Completer<void> gate = Completer<void>();
    final Future<void> current = gate.future;
    _configureBackendQueue = current;
    return () async {
      try {
        if (prev != null) {
          await prev;
        }
        final FfiBackendConfig? target = _desiredBackendConfig;
        if (target == null || _lastAppliedBackendConfig == target) {
          return;
        }
        await frb_app.configureBackend(config: target);
        _lastAppliedBackendConfig = target;
      } on Object catch (err, st) {
        debugPrint(
          '[FfiBackendService] configureBackend($desired) failed: $err\n$st',
        );
      } finally {
        if (identical(_configureBackendQueue, current)) {
          _configureBackendQueue = null;
        }
        gate.complete();
      }
    }();
  }

  /// Waits for any in-flight `configureBackend` transition before executing a turn or capability probe.
  static Future<void> waitPendingConfiguration() {
    final Future<void>? pending = _configureBackendQueue;
    return pending ?? Future<void>.value();
  }

  /// Deduplicates `initApp` across concurrent startup callers.
  static Future<void> ensureAppInitialized({
    required AppConfig cfg,
    Future<void> Function(AppConfig cfg)? initRunner,
  }) {
    final String normalizedDir = cfg.storeDir.trim();
    if (_initializedModelsDir == normalizedDir &&
        normalizedDir.isNotEmpty &&
        _initAppInFlight == null) {
      return Future<void>.value();
    }
    final Future<void>? inFlight = _initAppInFlight;
    if (inFlight != null) {
      return inFlight;
    }
    final Future<void> Function(AppConfig) runner = initRunner ??
        (AppConfig c) async {
          await frb_app.initApp(cfg: c);
          await FrbBackendService.syncAndStartDeviceBridge();
        };
    late final Future<void> future;
    future = () async {
      try {
        await runner(cfg);
        _initializedModelsDir = normalizedDir;
      } finally {
        if (identical(_initAppInFlight, future)) {
          _initAppInFlight = null;
        }
      }
    }();
    _initAppInFlight = future;
    return future;
  }

  /// Convenience single-flight entrypoint accepting [modelsDir] directly (`L171.B.2`).
  Future<void> initApp({
    required String modelsDir,
    int maxConversations = 200,
    bool autoTitle = true,
  }) =>
      init(
        AppConfig(
          storeDir: modelsDir,
          maxConversations: BigInt.from(maxConversations),
          autoTitle: autoTitle,
        ),
      );

  @override
  Future<void> init(AppConfig config) => ensureAppInitialized(
        cfg: config,
        initRunner: _initRunnerOverride,
      );

  @override
  Future<BackendCaps> getCapabilities() async {
    await waitPendingConfiguration();
    return super.getCapabilities();
  }

  @override
  Stream<TurnEvent> send(String conv, UserInput input) async* {
    await waitPendingConfiguration();
    yield* super.send(conv, input);
  }

  @override
  Stream<TurnEvent> regenerate(String conv, String msg) async* {
    await waitPendingConfiguration();
    yield* super.regenerate(conv, msg);
  }

  @override
  Stream<TurnEvent> editAndBranch(
    String conv,
    String msg,
    String text,
  ) async* {
    await waitPendingConfiguration();
    yield* super.editAndBranch(conv, msg, text);
  }
}

/// Provider exposing the active [PlatformDetector] for runtime target classification.
final platformDetectorProvider = Provider<PlatformDetector>((ref) {
  return const DefaultPlatformDetector();
});

/// Retained stateful [RemoteBackendService] per [ProviderContainer] so settings mutations never wipe chats.
final retainedRemoteBackendServiceProvider =
    Provider<RemoteBackendService>((ref) {
  final RemoteBackendService service = RemoteBackendService(baseUrl: '');
  ref.onDispose(service.dispose);
  return service;
});

String _stripCloudPrefix(String rawId) {
  final String trimmed = rawId.trim();
  return trimmed.startsWith('cloud:') ? trimmed.substring(6).trim() : trimmed;
}

CloudProviderPresetOption? _inferPresetFromCloudId(String rawCloudId) {
  final String clean = _stripCloudPrefix(rawCloudId);
  final int slash = clean.indexOf('/');
  if (slash <= 0) return null;
  return CloudProviderPresetOption.tryFromRemoteProviderWire(
    clean.substring(0, slash),
  );
}

String? _nonEmpty(String? value) =>
    (value != null && value.trim().isNotEmpty) ? value.trim() : null;

const String _kHttpsSchemePrefix = 'https://';

bool _endpointHostMatchesPresetDefault(
  String endpointUrl,
  CloudProviderPresetOption preset,
) {
  final String trimmedEndpoint = endpointUrl.trim();
  if (!trimmedEndpoint.toLowerCase().startsWith(_kHttpsSchemePrefix)) {
    return false;
  }
  final String? configuredHost = extractCanonicalRemoteEndpointHost(
    trimmedEndpoint,
  );
  final String? defaultHost = extractCanonicalRemoteEndpointHost(
    preset.defaultEndpointUrl,
  );
  return configuredHost != null &&
      defaultHost != null &&
      configuredHost.toLowerCase() == defaultHost.toLowerCase();
}

@immutable
final class _CloudTierRoutingSlice {
  final Map<String, String> cloudModelPresets;
  final Map<String, String> cloudModelEndpoints;

  const _CloudTierRoutingSlice({
    required this.cloudModelPresets,
    required this.cloudModelEndpoints,
  });

  factory _CloudTierRoutingSlice.fromState(UnifiedTierCatalogueState state) =>
      _CloudTierRoutingSlice(
        cloudModelPresets: state.cloudModelPresets,
        cloudModelEndpoints: state.cloudModelEndpoints,
      );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is _CloudTierRoutingSlice &&
          mapEquals(other.cloudModelPresets, cloudModelPresets) &&
          mapEquals(other.cloudModelEndpoints, cloudModelEndpoints);

  @override
  int get hashCode => Object.hash(
        Object.hashAllUnordered(cloudModelPresets.entries),
        Object.hashAllUnordered(cloudModelEndpoints.entries),
      );
}

@immutable
final class _BackendSettingsSlice {
  final bool isRemoteBackend;
  final InferenceBackendMode backendMode;
  final String remoteUrl;
  final String bearerToken;
  final String? remoteProvider;
  final String remoteDefaultModel;
  final int? maxContextLength;
  final int? maxTurnSteps;
  final String? hubEndpoint;
  final EffectiveTurnProfileConfig profileConfig;
  final Set<String>? enabledTools;

  const _BackendSettingsSlice({
    required this.isRemoteBackend,
    required this.backendMode,
    required this.remoteUrl,
    required this.bearerToken,
    required this.remoteProvider,
    required this.remoteDefaultModel,
    required this.maxContextLength,
    required this.maxTurnSteps,
    required this.hubEndpoint,
    required this.profileConfig,
    required this.enabledTools,
  });

  factory _BackendSettingsSlice.fromState(SettingsState s) =>
      _BackendSettingsSlice(
        isRemoteBackend: s.isRemoteBackend,
        backendMode: s.backendMode,
        remoteUrl: s.remoteUrl,
        bearerToken: s.bearerToken,
        remoteProvider: s.remoteProvider,
        remoteDefaultModel: s.remoteDefaultModel,
        maxContextLength: s.maxContextLength,
        maxTurnSteps: s.overviewDto?.agentTunables.maxTurnSteps.toInt(),
        hubEndpoint: s.overviewDto?.hub.endpoint,
        profileConfig: EffectiveTurnProfileConfig.fromSettingsState(s),
        enabledTools: EffectiveToolFilter.fromConfigMap(s.enabledTools),
      );

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is _BackendSettingsSlice &&
          other.isRemoteBackend == isRemoteBackend &&
          other.backendMode == backendMode &&
          other.remoteUrl == remoteUrl &&
          other.bearerToken == bearerToken &&
          other.remoteProvider == remoteProvider &&
          other.remoteDefaultModel == remoteDefaultModel &&
          other.maxContextLength == maxContextLength &&
          other.maxTurnSteps == maxTurnSteps &&
          other.hubEndpoint == hubEndpoint &&
          other.profileConfig == profileConfig &&
          setEquals(other.enabledTools, enabledTools);

  @override
  int get hashCode => Object.hash(
        isRemoteBackend,
        backendMode,
        remoteUrl,
        bearerToken,
        remoteProvider,
        remoteDefaultModel,
        maxContextLength,
        maxTurnSteps,
        hubEndpoint,
        profileConfig,
        enabledTools == null ? null : Object.hashAllUnordered(enabledTools!),
      );
}

CloudModelCredentialResolver _buildCloudCredentialResolver({
  required _CloudTierRoutingSlice tierState,
  required SecureTokenStorage vault,
}) {
  return (String rawModelId) async {
    final String uiId = rawModelId.trim().startsWith('cloud:')
        ? rawModelId.trim()
        : 'cloud:${rawModelId.trim()}';
    final String canonicalId = _stripCloudPrefix(uiId);
    final CloudProviderPresetOption? preset =
        CloudProviderPresetOption.tryFromRemoteProviderWire(
                tierState.cloudModelPresets[uiId]) ??
            _inferPresetFromCloudId(uiId);
    final String endpointUrl = _nonEmpty(tierState.cloudModelEndpoints[uiId]) ??
        _nonEmpty(preset?.defaultEndpointUrl) ??
        '';
    if (endpointUrl.isEmpty) {
      return null;
    }
    String? apiKey = _nonEmpty(await vault.readRemoteModelApiKey(canonicalId));
    if (apiKey == null &&
        preset != null &&
        preset.slug != 'custom' &&
        preset.slug != 'flm_serve' &&
        _endpointHostMatchesPresetDefault(endpointUrl, preset)) {
      apiKey = _nonEmpty(
        await vault.readProviderToken(
          preset.slug,
          allowLegacyFallback: false,
        ),
      );
    }
    return (
      endpointUrl: endpointUrl,
      apiKey: apiKey ?? '',
      providerWire: preset?.remoteBackendProviderWire,
    );
  };
}

/// Retained test backend instance per [ProviderContainer] so settings/tier updates never
/// recreate the test [BackendService] or wipe [ChatNotifier] state mid-session.
final retainedTestBackendServiceProvider = Provider<BackendService?>((ref) {
  return BackendServiceProviderConfig.defaultTestBackendFactory?.call();
});

/// Monotonic version counter bumped whenever Hugging Face Hub mirror URL or
/// bearer token credentials are updated in-app so [HubExplorerPanel] re-queries.
final hubCredentialsVersionProvider = StateProvider<int>((ref) => 0);

final class _WebGpuHubSyncState {
  bool hydrated = false;
  String? lastOverviewEndpoint;
}

final Expando<_WebGpuHubSyncState> _webGpuHubSyncStateByService =
    Expando<_WebGpuHubSyncState>('webGpuHubSyncState');

/// Awaits startup Hugging Face Hub credential hydration for [webGpuService].
Future<void> ensureHubCredentialsHydrated(
  WebGpuWorkerBackendService webGpuService,
) =>
    webGpuService.ensureHubCredentialsHydrated();

Future<void> _hydrateWebGpuHubCredentials({
  required WebGpuWorkerBackendService webGpuService,
  required SecureTokenStorage vault,
  required SettingsConfigGateway gateway,
}) async {
  final int startEndpointRevision = webGpuService.hubEndpointRevision;
  final int startTokenRevision = webGpuService.hubTokenRevision;
  String? savedMirrorUrl;
  String? savedHfToken;
  String? gatewayHubEndpoint;
  try {
    savedMirrorUrl = await vault.readHfMirrorUrl();
    savedHfToken = await vault.readHfBearerToken();
  } on Object catch (err, st) {
    debugPrint(
      '[backendServiceProvider] Failed reading Hub credentials from SecureTokenStorage: $err\n$st',
    );
  }
  try {
    final frb_config.ConfigOverviewDto snapshot = await gateway.snapshot();
    gatewayHubEndpoint = snapshot.hub.endpoint;
  } on Object catch (err, st) {
    debugPrint(
      '[backendServiceProvider] Hub config snapshot unavailable during WebGPU hydration: $err\n$st',
    );
  }
  final bool canUpdateEndpoint =
      webGpuService.hubEndpointRevision == startEndpointRevision;
  final bool canUpdateToken =
      webGpuService.hubTokenRevision == startTokenRevision;
  final String? effectiveEndpoint =
      _nonEmpty(gatewayHubEndpoint) ?? _nonEmpty(savedMirrorUrl);
  final String? effectiveToken = _nonEmpty(savedHfToken);
  final bool applyEndpoint = canUpdateEndpoint &&
      effectiveEndpoint != null &&
      _nonEmpty(webGpuService.configuredHubEndpoint) == null;
  final bool applyToken = canUpdateToken &&
      effectiveToken != null &&
      _nonEmpty(webGpuService.configuredHfToken) == null;
  if (applyEndpoint || applyToken) {
    webGpuService.updateHubCredentials(
      endpoint: effectiveEndpoint,
      hfToken: effectiveToken,
      updateEndpoint: applyEndpoint,
      updateHfToken: applyToken,
    );
  }
}

/// Immediately synchronizes updated Hugging Face Hub endpoint and/or bearer token
/// into any active [WebGpuWorkerBackendService] in [ref]'s container.
void syncActiveWebGpuHubCredentials(
  WidgetRef ref, {
  String? endpoint,
  String? hfToken,
  bool updateEndpoint = true,
  bool updateHfToken = true,
}) {
  final Set<WebGpuWorkerBackendService> targets =
      <WebGpuWorkerBackendService>{};
  if (ref.exists(backendServiceProvider)) {
    final BackendService backend = ref.read(backendServiceProvider);
    if (backend is WebGpuWorkerBackendService) {
      targets.add(backend);
    }
  }
  if (ref.exists(webGpuWorkerBackendServiceProvider)) {
    targets.add(ref.read(webGpuWorkerBackendServiceProvider));
  }
  for (final WebGpuWorkerBackendService webGpu in targets) {
    webGpu.updateHubCredentials(
      endpoint: endpoint,
      hfToken: hfToken,
      updateEndpoint: updateEndpoint,
      updateHfToken: updateHfToken,
    );
  }
  ref.read(hubCredentialsVersionProvider.notifier).state++;
}

WebGpuWorkerBackendService _configureWebGpuService({
  required WebGpuWorkerBackendService webGpuService,
  required _BackendSettingsSlice settings,
  required SessionExecutionMode execMode,
  required RemoteBackendService cloudDelegate,
  required SecureTokenStorage vault,
  required SettingsConfigGateway gateway,
}) {
  webGpuService.sampling = settings.profileConfig.toDefaultSamplingParameters();
  webGpuService.profileConfig = settings.profileConfig;
  webGpuService.enabledTools = settings.enabledTools;
  webGpuService.configuredTargetMaxContextLength = settings.maxContextLength;
  webGpuService.autoApproveAllTools = execMode == SessionExecutionMode.yolo;
  webGpuService.maxAgenticToolSteps =
      (settings.maxTurnSteps ?? ClientAgenticRunHelper.defaultMaxSteps).clamp(
    ConfigAgentTunablesDto.minMaxTurnSteps,
    ConfigAgentTunablesDto.maxSchemaMaxTurnSteps,
  );
  webGpuService.cloudTurnDelegate = cloudDelegate;
  final _WebGpuHubSyncState syncState =
      _webGpuHubSyncStateByService[webGpuService] ??= _WebGpuHubSyncState();
  final String? overviewHubEndpoint = _nonEmpty(settings.hubEndpoint);
  if (overviewHubEndpoint != syncState.lastOverviewEndpoint) {
    final String? previousOverviewEndpoint = syncState.lastOverviewEndpoint;
    syncState.lastOverviewEndpoint = overviewHubEndpoint;
    if (overviewHubEndpoint != null || previousOverviewEndpoint != null) {
      webGpuService.updateHubCredentials(
        endpoint: overviewHubEndpoint,
        updateHfToken: false,
      );
    }
  }
  if (!syncState.hydrated) {
    syncState.hydrated = true;
    webGpuService.attachHubCredentialsHydrationLoader(
      () => _hydrateWebGpuHubCredentials(
        webGpuService: webGpuService,
        vault: vault,
        gateway: gateway,
      ),
    );
  }
  return webGpuService;
}

/// Provider exposing the active [BackendService] implementation.
final backendServiceProvider = Provider<BackendService>((ref) {
  final bool isBootstrapComplete =
      ref.watch(appStartupProvider.select((s) => s.isBootstrapComplete));
  final _BackendSettingsSlice settings = ref.watch(
    settingsProvider.select(_BackendSettingsSlice.fromState),
  );
  final detector = ref.watch(platformDetectorProvider);
  final SessionExecutionMode execMode = ref.watch(
    agentConfigProvider.select((s) => s.activeExecutionMode),
  );

  final RemoteBackendService retainedRemote =
      ref.watch(retainedRemoteBackendServiceProvider);
  final _CloudTierRoutingSlice cloudRouting = ref.watch(
    unifiedTierCatalogueProvider.select(_CloudTierRoutingSlice.fromState),
  );
  final SecureTokenStorage vault = ref.watch(secureTokenStorageProvider);
  final SettingsConfigGateway gateway =
      ref.watch(settingsConfigGatewayProvider);

  retainedRemote.updateConfiguration(
    baseUrl: settings.remoteUrl,
    bearerToken: settings.bearerToken,
    providerWire: settings.remoteProvider,
    defaultModel: settings.remoteDefaultModel,
    sampling: settings.profileConfig.toDefaultSamplingParameters(),
    profileConfig: settings.profileConfig,
    enabledTools: settings.enabledTools,
    updateEnabledTools: true,
    requireToolApproval: execMode != SessionExecutionMode.yolo,
    maxAgenticToolSteps: settings.maxTurnSteps,
    cloudModelCredentialResolver: _buildCloudCredentialResolver(
      tierState: cloudRouting,
      vault: vault,
    ),
  );

  final bool isExplicitRemote = settings.isRemoteBackend ||
      settings.backendMode == InferenceBackendMode.remoteServer;

  if (detector.isWeb) {
    if (isExplicitRemote) {
      return retainedRemote;
    }
    return _configureWebGpuService(
      webGpuService: ref.watch(webGpuWorkerBackendServiceProvider),
      settings: settings,
      execMode: execMode,
      cloudDelegate: retainedRemote,
      vault: vault,
      gateway: gateway,
    );
  }

  if (settings.backendMode == InferenceBackendMode.webGpuBrowser) {
    return _configureWebGpuService(
      webGpuService: ref.watch(webGpuWorkerBackendServiceProvider),
      settings: settings,
      execMode: execMode,
      cloudDelegate: retainedRemote,
      vault: vault,
      gateway: gateway,
    );
  }

  if (isExplicitRemote) {
    if (RustLib.instance.initialized && isBootstrapComplete) {
      unawaited(
        FfiBackendService.ensureBackendConfigured(
          FfiBackendConfig.remote(
            url: settings.remoteUrl,
            authToken:
                settings.bearerToken.isEmpty ? null : settings.bearerToken,
          ),
        ),
      );
      return const FfiBackendService();
    }
    if (!isBootstrapComplete && !PlatformUtils.isTestEnvironment) {
      return const FfiBackendService();
    }
    return retainedRemote;
  }

  if (RustLib.instance.initialized && isBootstrapComplete) {
    unawaited(
      FfiBackendService.ensureBackendConfigured(
        const FfiBackendConfig.local(modelDir: ''),
      ),
    );
  }

  if (!RustLib.instance.initialized && PlatformUtils.isTestEnvironment) {
    final BackendService? testBackend =
        ref.watch(retainedTestBackendServiceProvider);
    if (testBackend != null) {
      return testBackend;
    }
  }

  return const FfiBackendService();
});

/// FutureProvider querying active backend capabilities and execution path.
final backendCapsProvider = FutureProvider<BackendCaps>((ref) {
  final backend = ref.watch(backendServiceProvider);
  final (bool isBootstrapComplete, AppStartupPhase startupPhase) = ref.watch(
    appStartupProvider.select(
      (AppStartupState s) => (s.isBootstrapComplete, s.phase),
    ),
  );
  ref.watch(modelManagerProvider.select((s) => s.activeModelId));
  final String? selectedOverride = ref.watch(
    composerProvider.select((s) => s.selectedModelOverride),
  );
  if (backend is FfiBackendService &&
      !isBootstrapComplete &&
      startupPhase != AppStartupPhase.failed &&
      !PlatformUtils.isTestEnvironment) {
    return Completer<BackendCaps>().future;
  }
  if (backend is WebGpuWorkerBackendService &&
      selectedOverride != null &&
      selectedOverride.trim().startsWith('cloud:')) {
    return Future<BackendCaps>.value(
      const BackendCaps(
        supportsReasoning: true,
        supportsTools: true,
        maxContextLength: RemoteBackendProtocol.fallbackCloudContextWindow,
        executionPath: ExecutionPath.remote,
      ),
    );
  }
  if (backend is WebGpuWorkerBackendService) {
    ref.watch(
      hfBrowserDownloadProvider.select(
        (HfBrowserDownloadState s) => s.verdict.status,
      ),
    );
  }
  return backend.getCapabilities();
});
