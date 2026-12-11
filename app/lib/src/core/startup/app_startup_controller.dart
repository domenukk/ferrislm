import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../constants/app_constants.dart';
import '../constants/string_constants.dart';

/// Callback invoked by the startup bootstrap runner as it advances through phases.
typedef AppStartupStageCallback = void Function(AppStartupPhase phase);

/// Asynchronous bootstrap function executed while the startup screen is visible.
typedef AppStartupBootstrapTask = Future<void> Function(
  AppStartupStageCallback onStage,
);

/// Strongly-typed lifecycle phases for application cold start.
enum AppStartupPhase {
  /// Loading native FFI library or initializing platform runtime bridges.
  initializingRuntime(
    wireName: StudioAndAttachmentStrings.startupPhaseInitializingWire,
    statusLabel: StudioAndAttachmentStrings.startupInitializingRuntime,
    progressFraction: AppConstants.startupProgressInitializingRuntime,
  ),

  /// Opening the local trajectory store and workspace configuration.
  openingWorkspace(
    wireName: StudioAndAttachmentStrings.startupPhaseOpeningWorkspaceWire,
    statusLabel: StudioAndAttachmentStrings.startupOpeningWorkspace,
    progressFraction: AppConstants.startupProgressOpeningWorkspace,
  ),

  /// Essential startup completed; main workspace shell is active.
  ready(
    wireName: StudioAndAttachmentStrings.startupPhaseReadyWire,
    statusLabel: StudioAndAttachmentStrings.startupReady,
    progressFraction: AppConstants.startupProgressReady,
  ),

  /// Startup encountered an unrecoverable initialization error.
  failed(
    wireName: StudioAndAttachmentStrings.startupPhaseFailedWire,
    statusLabel: StudioAndAttachmentStrings.startupFailedTitle,
    progressFraction: AppConstants.startupProgressOpeningWorkspace,
  );

  /// Stable wire identifier for diagnostics and telemetry.
  final String wireName;

  /// Human-readable status label displayed on the startup loading screen.
  final String statusLabel;

  /// Determinate progress fraction (`0.0` to `1.0`) for the startup progress bar.
  final double progressFraction;

  const AppStartupPhase({
    required this.wireName,
    required this.statusLabel,
    required this.progressFraction,
  });

  /// Whether the startup gate should display the main application workspace.
  bool get isReady => this == AppStartupPhase.ready;
}

/// Immutable state of the application startup coordinator.
@immutable
class AppStartupState {
  /// Current startup lifecycle phase.
  final AppStartupPhase phase;

  /// Concrete error message when [phase] is [AppStartupPhase.failed].
  final String? errorMessage;

  /// Whether the splash screen was released early by the maximum duration guard.
  final bool releasedByDeadline;

  /// Whether the underlying asynchronous bootstrap task has completed.
  final bool isBootstrapComplete;

  const AppStartupState({
    required this.phase,
    this.errorMessage,
    this.releasedByDeadline = false,
    this.isBootstrapComplete = false,
  });

  /// Default ready state used when no asynchronous bootstrap is pending.
  const AppStartupState.ready()
      : phase = AppStartupPhase.ready,
        errorMessage = null,
        releasedByDeadline = false,
        isBootstrapComplete = true;

  /// Initial state when an asynchronous bootstrap sequence starts.
  const AppStartupState.initializing()
      : phase = AppStartupPhase.initializingRuntime,
        errorMessage = null,
        releasedByDeadline = false,
        isBootstrapComplete = false;

  /// Returns a copy with updated fields.
  AppStartupState copyWith({
    AppStartupPhase? phase,
    String? errorMessage,
    bool clearError = false,
    bool? releasedByDeadline,
    bool? isBootstrapComplete,
  }) {
    return AppStartupState(
      phase: phase ?? this.phase,
      errorMessage: clearError ? null : (errorMessage ?? this.errorMessage),
      releasedByDeadline: releasedByDeadline ?? this.releasedByDeadline,
      isBootstrapComplete: isBootstrapComplete ?? this.isBootstrapComplete,
    );
  }
}

/// Coordinates non-blocking cold-start initialization with a strict upper bound
/// on loading screen duration (`AppConstants.startupMaxSplashDurationMs`).
class AppStartupController extends StateNotifier<AppStartupState> {
  final AppStartupBootstrapTask? _bootstrapTask;
  final Duration _maxSplashDuration;
  Timer? _deadlineTimer;
  Future<void>? _initFuture;
  int _runGeneration = 0;

  /// Creates an already-ready startup controller (default for widget tests).
  AppStartupController.ready()
      : _bootstrapTask = null,
        _maxSplashDuration = const Duration(
          milliseconds: AppConstants.startupMaxSplashDurationMs,
        ),
        super(const AppStartupState.ready());

  /// Creates a startup controller that executes [bootstrapTask] immediately
  /// while enforcing [maxSplashDuration] as a hard ceiling on splash visibility.
  AppStartupController.bootstrapping({
    required AppStartupBootstrapTask bootstrapTask,
    Duration maxSplashDuration = const Duration(
      milliseconds: AppConstants.startupMaxSplashDurationMs,
    ),
  })  : _bootstrapTask = bootstrapTask,
        _maxSplashDuration = maxSplashDuration,
        super(const AppStartupState.initializing()) {
    unawaited(runBootstrap());
  }

  /// Ensures cold-start initialization has run, sharing [_initFuture] across
  /// overlapping callers before [AppStartupPhase.ready] (`L171.B.2`).
  Future<void> initialize() {
    if (state.phase == AppStartupPhase.ready && state.isBootstrapComplete) {
      return Future<void>.value();
    }
    return runBootstrap();
  }

  /// Executes the configured bootstrap task and transitions to [AppStartupPhase.ready].
  ///
  /// Overlapping calls while [_initFuture] is in-flight share the active startup Future (`L171.B.2`).
  Future<void> runBootstrap() {
    final Future<void>? inFlight = _initFuture;
    if (inFlight != null) {
      return inFlight;
    }
    final Future<void> future = _executeBootstrap();
    _initFuture = future;
    return future;
  }

  Future<void> _executeBootstrap() async {
    try {
      final AppStartupBootstrapTask? task = _bootstrapTask;
      if (task == null) {
        state = const AppStartupState.ready();
        return;
      }

      final int generation = ++_runGeneration;
      _deadlineTimer?.cancel();
      state = const AppStartupState.initializing();

      _deadlineTimer = Timer(_maxSplashDuration, () {
        if (!mounted || generation != _runGeneration) {
          return;
        }
        if (!state.phase.isReady) {
          debugPrint(
            '[AppStartupController] Max splash duration (${_maxSplashDuration.inMilliseconds}ms) '
            'elapsed during ${state.phase.wireName}; releasing UI shell while bootstrap finishes in background.',
          );
          state = state.copyWith(
            phase: AppStartupPhase.ready,
            releasedByDeadline: true,
            clearError: true,
          );
        }
      });

      try {
        await task((AppStartupPhase nextPhase) {
          if (!mounted || generation != _runGeneration || state.phase.isReady) {
            return;
          }
          state = state.copyWith(phase: nextPhase, clearError: true);
        });
        _deadlineTimer?.cancel();
        if (!mounted || generation != _runGeneration) {
          return;
        }
        state = state.copyWith(
          phase: AppStartupPhase.ready,
          isBootstrapComplete: true,
          clearError: true,
        );
      } catch (err, stackTrace) {
        _deadlineTimer?.cancel();
        debugPrint(
          '[AppStartupController] Startup bootstrap failed: $err\n$stackTrace',
        );
        if (!mounted || generation != _runGeneration) {
          return;
        }
        if (state.releasedByDeadline) {
          state = state.copyWith(isBootstrapComplete: true);
          return;
        }
        state = AppStartupState(
          phase: AppStartupPhase.failed,
          errorMessage: err.toString(),
        );
      }
    } finally {
      _initFuture = null;
    }
  }

  /// Allows the user to proceed to the workspace shell even if startup reported an error.
  void continueToWorkspace() {
    _deadlineTimer?.cancel();
    state = state.copyWith(
      phase: AppStartupPhase.ready,
      isBootstrapComplete: true,
      clearError: true,
    );
  }

  @override
  void dispose() {
    _deadlineTimer?.cancel();
    super.dispose();
  }
}

/// Global provider for the application startup state and controller.
final StateNotifierProvider<AppStartupController, AppStartupState>
    appStartupProvider =
    StateNotifierProvider<AppStartupController, AppStartupState>(
  (Ref ref) => AppStartupController.ready(),
);
