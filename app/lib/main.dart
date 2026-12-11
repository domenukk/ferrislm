import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart'
    show kDebugMode, kIsWeb, kReleaseMode, visibleForTesting;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'src/app.dart';
import 'src/core/constants/app_constants.dart';
import 'src/core/platform/android_service.dart';
import 'src/core/platform/desktop_lifecycle.dart';
import 'src/core/platform/ios_lifecycle.dart';
import 'src/core/platform/platform_detector.dart';
import 'src/core/services/backend_service_provider.dart';
import 'src/core/services/frb_backend_service.dart';
import 'src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'src/core/services/frb_chat_event_ffi_io.dart';
import 'src/core/startup/app_startup_controller.dart';
import 'src/core/startup/store_dir.dart';
import 'src/core/startup/test_action_runner.dart';
import 'src/features/chat/providers/chat_provider.dart';
import 'src/features/model/providers/model_manager_provider.dart';
import 'src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'src/rust/api/app.dart' as frb_app;
import 'src/rust/api/dto.dart';
import 'src/rust/api/log.dart' as frb_log;
import 'src/rust/frb_generated.dart';
import 'src/services/deeplink_service.dart';

String _activeStoreDir = '';
DesktopLifecycleManager? _activeDesktopLifecycle;
AppLifecycleListener? _activeDesktopLifecycleListener;
IosLifecycleHandler? _activeIosLifecycleHandler;
AppLifecycleListener? _activeIosLifecycleListener;
StreamSubscription<LogRecord>? _activeRustLogSubscription;

const int _kTrimMemoryUiHiddenLevel = 20;
const int _kTrimMemoryBackgroundLevel = 40;
const String _kRustLogLevelTrace = 'TRACE';
const String _kRustLogLevelDebug = 'DEBUG';

const String _kEnvDemoMode = 'FLM_DEMO_MODE';
const String _kQueryParamDemo = 'demo';
const String _kQueryValueTrue = 'true';
const String _kEnvEnableTestHarness = 'FLM_ENABLE_TEST_HARNESS';
const String _kEnvAutoPrompt = 'FLM_AUTO_PROMPT';
const String _kEnvShowNerdStats = 'FLM_SHOW_NERD_STATS';
const String _kEnvAutoDownloadTest = 'FLM_AUTO_DOWNLOAD_TEST';
const String _kEnvInitialDeepLink = 'FLM_INITIAL_DEEPLINK';
const String _kFlagTrue = '1';
const String _kFileTestPrompt = 'test_prompt.txt';
const String _kFileTestDownload = 'test_download.txt';
const String _kFileTestNerdStats = 'test_nerd_stats.txt';
const String _kFileTestDeepLink = 'test_deeplink.txt';
const Duration _kHarnessActionDelay = Duration(seconds: 3);
const Duration _kHarnessPollInterval = Duration(milliseconds: 1000);

/// Build-time opt-in for the trigger-file test harness in release builds
/// (`flutter build ... --dart-define=FLM_ENABLE_TEST_HARNESS=true`).
const bool kTestHarnessCompiledIn =
    bool.fromEnvironment('FLM_ENABLE_TEST_HARNESS');

/// Test harness wrapper responding to environment variables, `flm://` deep links, and trigger files in automated/simulator test runs.
class FlmAutoTestHarness extends ConsumerStatefulWidget {
  final Widget child;
  final String? initialDeepLinkUri;

  const FlmAutoTestHarness({
    super.key,
    required this.child,
    this.initialDeepLinkUri,
  });

  static bool _hasAnyTriggerFile(String storeDir) {
    if (storeDir.isEmpty) {
      return false;
    }
    const List<String> triggerFiles = <String>[
      _kFileTestPrompt,
      _kFileTestDownload,
      _kFileTestNerdStats,
      _kFileTestDeepLink,
      'test_action.json',
      'flm_test_trigger.json',
    ];
    for (final String name in triggerFiles) {
      if (File('$storeDir/$name').existsSync()) {
        return true;
      }
    }
    return false;
  }

  /// Returns `true` when 1 Hz trigger-file polling should run.
  ///
  /// Trigger-file polling is disabled on Web and in release builds unless the
  /// harness is explicitly enabled, either at build time
  /// (`--dart-define=FLM_ENABLE_TEST_HARNESS=true`, which works on iOS where
  /// release-signed apps do not receive launch environment variables) or via a
  /// test-harness environment variable.
  static bool shouldPollTriggerFiles({
    required bool isWeb,
    required bool isReleaseMode,
    required Map<String, String> environment,
    bool compiledIn = kTestHarnessCompiledIn,
    String? storeDir,
  }) {
    if (isWeb) {
      return false;
    }
    final bool hasExplicitHarnessEnv = compiledIn ||
        environment[_kEnvEnableTestHarness] == _kFlagTrue ||
        environment[_kEnvShowNerdStats] == _kFlagTrue ||
        (environment[_kEnvAutoPrompt]?.isNotEmpty ?? false) ||
        (environment[_kEnvAutoDownloadTest]?.isNotEmpty ?? false) ||
        environment.keys.any(
          (String k) => k.startsWith('FLM_TEST_') || k.startsWith('FLM_AUTO_'),
        );
    if (hasExplicitHarnessEnv) {
      return true;
    }
    if (isReleaseMode) {
      return false;
    }
    if (storeDir != null) {
      return _hasAnyTriggerFile(storeDir);
    }
    return true;
  }

  @override
  ConsumerState<FlmAutoTestHarness> createState() => _FlmAutoTestHarnessState();
}

class _FlmAutoTestHarnessState extends ConsumerState<FlmAutoTestHarness> {
  Timer? _pollTimer;

  @override
  void initState() {
    super.initState();
    final DeepLinkService deepLinkService = ref.read(
      deepLinkServiceProvider.notifier,
    );
    // `Platform.environment` throws on the web target; the harness is native-only.
    final Map<String, String> env =
        kIsWeb ? const <String, String>{} : Platform.environment;
    final String? autoPrompt = env[_kEnvAutoPrompt];
    final String? autoModel = env['FLM_AUTO_MODEL'];
    final bool showNerdStats = env[_kEnvShowNerdStats] == _kFlagTrue;
    final String? autoDownload = env[_kEnvAutoDownloadTest];
    final String defaultRoute =
        WidgetsBinding.instance.platformDispatcher.defaultRouteName;
    final String? initialDeepLink = widget.initialDeepLinkUri ??
        env[_kEnvInitialDeepLink] ??
        (defaultRoute.startsWith('$kFlmDeepLinkScheme://')
            ? defaultRoute
            : null);

    if (initialDeepLink != null && initialDeepLink.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) async {
        if (!mounted) return;
        try {
          await deepLinkService.handleOrQueueInboundUri(initialDeepLink);
        } on DeepLinkFormatException catch (err, stackTrace) {
          debugPrint(
            '[FLM_DEEPLINK] Rejected initial deep link: $err\n$stackTrace',
          );
        }
      });
    }

    if (showNerdStats) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        ref.read(nerdStatsEnabledProvider.notifier).state = true;
      });
    }

    if (autoModel != null && autoModel.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        debugPrint('[FLM_TEST_HARNESS] Pre-selecting auto-model: $autoModel');
        ref.read(modelManagerProvider.notifier).selectActiveModel(autoModel);
      });
    }

    if (autoPrompt != null && autoPrompt.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        Future<void>.delayed(_kHarnessActionDelay, () async {
          if (!mounted) return;
          debugPrint(
            '[FLM_TEST_HARNESS] Harness starting. AutoModel: $autoModel, AutoPrompt: $autoPrompt',
          );
          for (int i = 0; i < 20; i++) {
            final catState = ref.read(modelManagerProvider).catalogueState;
            if (catState == ModelCatalogueLoadState.loaded) break;
            await Future<void>.delayed(const Duration(milliseconds: 250));
          }
          final availableModels = ref
              .read(modelManagerProvider)
              .models
              .map((m) => '${m.id}(ready:${m.isReady})')
              .join(', ');
          debugPrint('[FLM_TEST_HARNESS] Available models: $availableModels');
          if (autoModel != null && autoModel.isNotEmpty) {
            debugPrint('[FLM_TEST_HARNESS] Selecting auto-model: $autoModel');
            ref
                .read(modelManagerProvider.notifier)
                .selectActiveModel(autoModel);
            await Future<void>.delayed(const Duration(milliseconds: 800));
          }
          final activeModel = ref.read(modelManagerProvider).activeModelId;
          debugPrint(
              '[FLM_TEST_HARNESS] Active model before send: $activeModel');
          debugPrint('[FLM_TEST_HARNESS] Triggering auto-prompt: $autoPrompt');
          await ref
              .read(chatProvider.notifier)
              .sendMessage(autoPrompt, const []);
        });
      });
    }

    if (autoDownload != null && autoDownload.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        Future<void>.delayed(_kHarnessActionDelay, () async {
          if (!mounted) return;
          debugPrint(
            '[FLM_TEST_HARNESS] Triggering auto-download: $autoDownload',
          );
          ref.read(modelManagerProvider.notifier).downloadModel(autoDownload);
        });
      });
    }

    if (FlmAutoTestHarness.shouldPollTriggerFiles(
      isWeb: kIsWeb,
      isReleaseMode: kReleaseMode,
      environment: env,
      storeDir: _activeStoreDir,
    )) {
      _startHarnessPolling();
    }
  }

  @override
  void dispose() {
    _pollTimer?.cancel();
    super.dispose();
  }

  void _startHarnessPolling() {
    _pollTimer?.cancel();
    _pollTimer = FlmTestActionRunner.startTriggerFileWatcher(
      interval: _kHarnessPollInterval,
      onTick: () {
        if (!mounted) return;
        _checkTriggerFiles();
      },
    );
  }

  void _checkTriggerFiles() {
    final storeDir = _activeStoreDir;
    if (storeDir.isEmpty) return;

    try {
      final String? nerdTrigger =
          FlmTestActionRunner.consumeTriggerFileAtomically(
        File('$storeDir/$_kFileTestNerdStats'),
      );
      if (nerdTrigger != null) {
        debugPrint(
          '[FLM_TEST_HARNESS] Enabling Nerd Stats HUD from trigger file',
        );
        ref.read(nerdStatsEnabledProvider.notifier).state = true;
      }

      final String? prompt = FlmTestActionRunner.consumeTriggerFileAtomically(
        File('$storeDir/$_kFileTestPrompt'),
      );
      if (prompt != null && prompt.isNotEmpty) {
        debugPrint('[FLM_TEST_HARNESS] Found test prompt trigger: $prompt');
        ref.read(chatProvider.notifier).sendMessage(prompt, const []);
      }

      final String? modelId = FlmTestActionRunner.consumeTriggerFileAtomically(
        File('$storeDir/$_kFileTestDownload'),
      );
      if (modelId != null && modelId.isNotEmpty) {
        debugPrint(
          '[FLM_TEST_HARNESS] Found test download trigger: $modelId',
        );
        ref.read(modelManagerProvider.notifier).downloadModel(modelId);
      }

      final String? deepLinkUri =
          FlmTestActionRunner.consumeTriggerFileAtomically(
        File('$storeDir/$_kFileTestDeepLink'),
      );
      if (deepLinkUri != null && deepLinkUri.isNotEmpty) {
        debugPrint(
          '[FLM_TEST_HARNESS] Found test deep-link trigger: $deepLinkUri',
        );
        ref.read(deepLinkServiceProvider.notifier).handleUri(deepLinkUri);
      }

      unawaited(FlmTestActionRunner.checkAndRun(storeDir: storeDir, ref: ref));
    } catch (err, stackTrace) {
      debugPrint(
        '[FLM_TEST_HARNESS] Error checking triggers: $err\n$stackTrace',
      );
    }
  }

  @override
  Widget build(BuildContext context) => widget.child;
}

/// Retained desktop lifecycle manager for testing GC-retention and shutdown wiring (`L177.D.1`).
@visibleForTesting
DesktopLifecycleManager? get activeDesktopLifecycleForTesting =>
    _activeDesktopLifecycle;

/// Retained desktop [AppLifecycleListener] for testing GC-retention (`L177.D.1`).
@visibleForTesting
AppLifecycleListener? get activeDesktopLifecycleListenerForTesting =>
    _activeDesktopLifecycleListener;

/// Retained iOS lifecycle handler for testing GC-retention and trim wiring (`L177.D.1`).
@visibleForTesting
IosLifecycleHandler? get activeIosLifecycleHandlerForTesting =>
    _activeIosLifecycleHandler;

/// Retained iOS [AppLifecycleListener] for testing GC-retention (`L177.D.1`).
@visibleForTesting
AppLifecycleListener? get activeIosLifecycleListenerForTesting =>
    _activeIosLifecycleListener;

/// Retained Rust `logStream` subscription for testing leak-free teardown (`[S-04]`).
@visibleForTesting
StreamSubscription<LogRecord>? get activeRustLogSubscriptionForTesting =>
    _activeRustLogSubscription;

void _disposeRetainedRustLogSubscription() {
  final StreamSubscription<LogRecord>? sub = _activeRustLogSubscription;
  _activeRustLogSubscription = null;
  if (sub != null) {
    unawaited(sub.cancel());
  }
}

/// Attaches the Rust `logStream` listener, cancelling any previously retained subscription (`[S-04]`).
@visibleForTesting
StreamSubscription<LogRecord> attachRustLogSubscription({
  Stream<LogRecord> Function()? streamFactory,
  void Function(String message)? logPrinter,
}) {
  _disposeRetainedRustLogSubscription();
  final Stream<LogRecord> stream = (streamFactory ?? frb_log.logStream)();
  final void Function(String message) emit = logPrinter ?? debugPrint;
  final StreamSubscription<LogRecord> sub = stream.listen(
    (LogRecord record) {
      if (record.level == _kRustLogLevelTrace ||
          record.level == _kRustLogLevelDebug) {
        return;
      }
      emit('[FLM-RUST ${record.level}] ${record.target}: ${record.message}');
    },
    onError: (Object err, StackTrace stackTrace) {
      emit('[FLM-RUST ERROR] logStream listener error: $err\n$stackTrace');
    },
  );
  _activeRustLogSubscription = sub;
  return sub;
}

/// Evaluates whether demo mode is permitted at launch (`[D-07]`).
@visibleForTesting
bool resolveLaunchDemoMode({
  required bool isDebugMode,
  required bool isWeb,
  required Uri baseUri,
  required Map<String, String> environment,
}) {
  final bool rawDemoFlag =
      baseUri.queryParameters[_kQueryParamDemo] == _kQueryValueTrue ||
          (!isWeb && environment[_kEnvDemoMode] == _kFlagTrue);
  final bool isDemoMode = (isDebugMode || isWeb) && rawDemoFlag;
  return isDemoMode;
}

void _disposeRetainedDesktopLifecycle() {
  final AppLifecycleListener? ownedListener =
      _activeDesktopLifecycle?.lifecycleListener;
  _activeDesktopLifecycle?.disposeLifecycleListener();
  if (_activeDesktopLifecycleListener != null &&
      !identical(_activeDesktopLifecycleListener, ownedListener)) {
    _activeDesktopLifecycleListener?.dispose();
  }
  _activeDesktopLifecycle = null;
  _activeDesktopLifecycleListener = null;
}

void _disposeRetainedIosLifecycle() {
  final AppLifecycleListener? ownedListener =
      _activeIosLifecycleHandler?.lifecycleListener;
  _activeIosLifecycleHandler?.disposeLifecycleListener();
  if (_activeIosLifecycleListener != null &&
      !identical(_activeIosLifecycleListener, ownedListener)) {
    _activeIosLifecycleListener?.dispose();
  }
  _activeIosLifecycleHandler = null;
  _activeIosLifecycleListener = null;
}

/// Disposes and clears top-level lifecycle hooks between unit/widget tests (`L177.D.1`).
@visibleForTesting
void resetMainLifecycleForTesting() {
  _disposeRetainedRustLogSubscription();
  _disposeRetainedDesktopLifecycle();
  _disposeRetainedIosLifecycle();
}

/// Initializes [DesktopLifecycleManager] after `RustLib.init()`, retains top-level references,
/// and binds `AppLifecycleListener.onExitRequested` to `frb_app.shutdownApp()` (`L177.D.1`).
@visibleForTesting
Future<DesktopLifecycleManager?> configureDesktopLifecycle({
  required PlatformDetector detector,
  bool Function()? isRustInitialized,
  Future<void> Function()? shutdownAppFn,
}) async {
  if (!detector.isDesktop) {
    return null;
  }
  _disposeRetainedDesktopLifecycle();

  final DesktopLifecycleManager desktopLifecycle = DesktopLifecycleManager(
    detector: detector,
    onFlushState: () async {
      _disposeRetainedRustLogSubscription();
      final bool initialized =
          (isRustInitialized ?? () => RustLib.instance.initialized)();
      if (!initialized) {
        return;
      }
      try {
        await (shutdownAppFn ?? frb_app.shutdownApp)();
      } catch (err, stackTrace) {
        debugPrint(
          '[DesktopLifecycle] shutdownApp failed during exit: $err\n$stackTrace',
        );
      }
    },
  );
  _activeDesktopLifecycle = desktopLifecycle;
  _activeDesktopLifecycleListener = desktopLifecycle.attachLifecycleListener();
  final bool backendReady = await desktopLifecycle.initializeLocalBackend();
  if (!backendReady) {
    debugPrint(
      '[DesktopLifecycle] Local Vulkan compute unavailable: ${desktopLifecycle.lastError}',
    );
  }
  return desktopLifecycle;
}

/// Attaches [IosLifecycleHandler] + [AppLifecycleListener] to top-level references and wires
/// background GPU drain / checkpoint callbacks to `onAndroidTrimMemory` over FFI (`L177.D.1`).
@visibleForTesting
IosLifecycleHandler? configureIosLifecycle({
  required PlatformDetector detector,
  bool Function()? isRustInitialized,
  Future<String> Function({required int level})? trimMemoryFn,
}) {
  if (detector.currentPlatform != TargetPlatformType.ios) {
    return null;
  }
  _disposeRetainedIosLifecycle();

  Future<void> invokeTrim(int level, String stageLabel) async {
    debugPrint('[IosLifecycle] $stageLabel (level=$level)');
    final bool initialized =
        (isRustInitialized ?? () => RustLib.instance.initialized)();
    if (!initialized) {
      return;
    }
    try {
      final String report =
          await (trimMemoryFn ?? frb_app.onAndroidTrimMemory)(level: level);
      debugPrint('[IosLifecycle] FFI trim report (level=$level): $report');
    } catch (err, stackTrace) {
      debugPrint(
        '[IosLifecycle] onAndroidTrimMemory($level) failed: $err\n$stackTrace',
      );
    }
  }

  final IosLifecycleHandler iosHandler = IosLifecycleHandler(
    detector: detector,
    onSuspendGpuDrain: () => invokeTrim(
      _kTrimMemoryUiHiddenLevel,
      'Draining in-flight Metal GPU work before background suspend',
    ),
    onBackgroundCheckpoint: () => invokeTrim(
      _kTrimMemoryBackgroundLevel,
      'Flushing background conversation state checkpoint',
    ),
  );
  _activeIosLifecycleHandler = iosHandler;
  _activeIosLifecycleListener = iosHandler.attachLifecycleListener(
    onSuspendGpuDrain: iosHandler.onSuspendGpuDrain,
    onBackgroundCheckpoint: iosHandler.onBackgroundCheckpoint,
  );
  return iosHandler;
}

Future<void> _bootstrapNativeRuntime({
  required DefaultPlatformDetector detector,
  required bool isDemoMode,
  required AppStartupStageCallback onStage,
}) async {
  onStage(AppStartupPhase.initializingRuntime);

  try {
    await RustLib.init(externalLibrary: resolveNativeFlmFfiExternalLibrary());
    FrbBackendService.initializeDefaultFrbBindings();
    if (detector.isDesktop) {
      await configureDesktopLifecycle(detector: detector);
    }
    attachRustLogSubscription();
    onStage(AppStartupPhase.openingWorkspace);
    final String storeDir = preparePersistentStoreDir(detector.currentPlatform);
    _activeStoreDir = storeDir;
    await FfiBackendService.ensureAppInitialized(
      cfg: AppConfig(
        storeDir: storeDir,
        maxConversations: BigInt.from(AppConstants.defaultMaxConversations),
        autoTitle: true,
      ),
    );
    await DeepLinkService.flushAllPendingRawDeepLinks();
  } catch (err, stackTrace) {
    debugPrint(
      'Error initializing native Rust FFI backend: $err\n$stackTrace',
    );
    if (!isDemoMode) {
      rethrow;
    }
  }
}

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  const DefaultPlatformDetector detector = DefaultPlatformDetector();

  if (detector.currentPlatform == TargetPlatformType.android) {
    const AndroidVulkanLaunchGate gate = AndroidVulkanLaunchGate();
    gate.verifyOrExit(detector);
  }

  if (detector.currentPlatform == TargetPlatformType.ios) {
    configureIosLifecycle(detector: detector);
  }

  final bool isDemoMode = resolveLaunchDemoMode(
    isDebugMode: kDebugMode,
    isWeb: detector.isWeb,
    baseUri: Uri.base,
    environment:
        detector.isWeb ? const <String, String>{} : Platform.environment,
  );

  runApp(
    ProviderScope(
      overrides: <Override>[
        if (!detector.isWeb)
          appStartupProvider.overrideWith(
            (Ref ref) => AppStartupController.bootstrapping(
              bootstrapTask: (AppStartupStageCallback onStage) =>
                  _bootstrapNativeRuntime(
                detector: detector,
                isDemoMode: isDemoMode,
                onStage: onStage,
              ),
            ),
          ),
      ],
      child: const FlmAutoTestHarness(child: FlmApp()),
    ),
  );
}
