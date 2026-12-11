import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/benchmark_constants.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/utils/safe_async_helpers.dart';
import '../models/model_benchmark_report.dart';

/// High-level lifecycle phase for an in-app model benchmark session (`L115.B.2`).
enum BenchmarkRunPhase {
  idle,
  running,
  completed,
  cancelled,
  failed,
}

/// Live state for the In-App Model Benchmark Studio (`L115.B.2`).
@immutable
class ModelBenchmarkSessionState {
  final String modelId;
  final ModelBenchmarkPresetKind selectedPreset;
  final int promptTokens;
  final int decodeTokens;
  final bool isRunning;
  final bool isCancelled;
  final String currentPhaseLabel;
  final int completedDecodeTokens;
  final int totalDecodeTokens;
  final String liveTokenStreamPreview;
  final List<double> instantaneousTokPerSHistory;
  final int liveRssBytes;
  final int rssBudgetBytes;
  final int liveVramBytes;
  final int vramBudgetBytes;
  final ModelBenchmarkReport? completedReport;
  final String? errorMessage;

  const ModelBenchmarkSessionState({
    this.modelId = BenchmarkConstants.defaultModelId,
    this.selectedPreset = ModelBenchmarkPresetKind.quick16TokenProbe,
    this.promptTokens = BenchmarkConstants.defaultPromptTokens,
    this.decodeTokens = BenchmarkConstants.defaultDecodeTokens,
    this.isRunning = false,
    this.isCancelled = false,
    this.currentPhaseLabel = BenchmarkConstants.idlePhaseLabel,
    this.completedDecodeTokens = 0,
    this.totalDecodeTokens = BenchmarkConstants.defaultDecodeTokens,
    this.liveTokenStreamPreview = '',
    this.instantaneousTokPerSHistory = const <double>[],
    this.liveRssBytes = 0,
    this.rssBudgetBytes = 0,
    this.liveVramBytes = 0,
    this.vramBudgetBytes = 0,
    this.completedReport,
    this.errorMessage,
  });

  /// Authoritative lifecycle phase derived from [isRunning], [isCancelled], [completedReport], and [errorMessage].
  BenchmarkRunPhase get phase {
    if (isRunning) return BenchmarkRunPhase.running;
    if (errorMessage != null && errorMessage!.isNotEmpty) {
      return BenchmarkRunPhase.failed;
    }
    if (isCancelled) return BenchmarkRunPhase.cancelled;
    if (completedReport != null) return BenchmarkRunPhase.completed;
    return BenchmarkRunPhase.idle;
  }

  ModelBenchmarkSessionState copyWith({
    String? modelId,
    ModelBenchmarkPresetKind? selectedPreset,
    int? promptTokens,
    int? decodeTokens,
    bool? isRunning,
    bool? isCancelled,
    String? currentPhaseLabel,
    int? completedDecodeTokens,
    int? totalDecodeTokens,
    String? liveTokenStreamPreview,
    List<double>? instantaneousTokPerSHistory,
    int? liveRssBytes,
    int? rssBudgetBytes,
    int? liveVramBytes,
    int? vramBudgetBytes,
    ModelBenchmarkReport? completedReport,
    bool clearCompletedReport = false,
    String? errorMessage,
    bool clearErrorMessage = false,
  }) {
    return ModelBenchmarkSessionState(
      modelId: modelId ?? this.modelId,
      selectedPreset: selectedPreset ?? this.selectedPreset,
      promptTokens: promptTokens ?? this.promptTokens,
      decodeTokens: decodeTokens ?? this.decodeTokens,
      isRunning: isRunning ?? this.isRunning,
      isCancelled: isCancelled ?? this.isCancelled,
      currentPhaseLabel: currentPhaseLabel ?? this.currentPhaseLabel,
      completedDecodeTokens:
          completedDecodeTokens ?? this.completedDecodeTokens,
      totalDecodeTokens: totalDecodeTokens ?? this.totalDecodeTokens,
      liveTokenStreamPreview:
          liveTokenStreamPreview ?? this.liveTokenStreamPreview,
      instantaneousTokPerSHistory:
          instantaneousTokPerSHistory ?? this.instantaneousTokPerSHistory,
      liveRssBytes: liveRssBytes ?? this.liveRssBytes,
      rssBudgetBytes: rssBudgetBytes ?? this.rssBudgetBytes,
      liveVramBytes: liveVramBytes ?? this.liveVramBytes,
      vramBudgetBytes: vramBudgetBytes ?? this.vramBudgetBytes,
      completedReport: clearCompletedReport
          ? null
          : (completedReport ?? this.completedReport),
      errorMessage:
          clearErrorMessage ? null : (errorMessage ?? this.errorMessage),
    );
  }
}

/// Controller driving `BackendService.runModelBenchmark` and `cancelModelBenchmark` (`L115.B.2`).
class ModelBenchmarkNotifier extends Notifier<ModelBenchmarkSessionState> {
  StreamSubscription<ModelBenchmarkEvent>? _subscription;

  @override
  ModelBenchmarkSessionState build() {
    ref.onDispose(() {
      _subscription?.cancel();
    });
    return const ModelBenchmarkSessionState();
  }

  void setModelId(String modelId) {
    final String trimmed = modelId.trim();
    if (trimmed.isEmpty || state.modelId == trimmed) return;
    if (state.phase == BenchmarkRunPhase.running) {
      unawaited(ref.read(backendServiceProvider).cancelModelBenchmark());
    }
    _subscription?.cancel();
    _subscription = null;
    state = state.copyWith(
      modelId: trimmed,
      isRunning: false,
      isCancelled: false,
      currentPhaseLabel: BenchmarkConstants.idlePhaseLabel,
      completedDecodeTokens: 0,
      liveTokenStreamPreview: '',
      instantaneousTokPerSHistory: const <double>[],
      liveRssBytes: 0,
      rssBudgetBytes: 0,
      liveVramBytes: 0,
      vramBudgetBytes: 0,
      clearCompletedReport: true,
      clearErrorMessage: true,
    );
  }

  void selectPreset(ModelBenchmarkPresetKind preset) {
    state = state.copyWith(
      selectedPreset: preset,
      promptTokens: preset.defaultPromptTokens,
      decodeTokens: preset.defaultDecodeTokens,
      totalDecodeTokens: preset.defaultDecodeTokens,
      completedDecodeTokens: 0,
      clearCompletedReport: true,
    );
  }

  void setPromptTokens(int tokens) {
    state = state.copyWith(
      promptTokens: tokens.clamp(
        BenchmarkConstants.minPromptTokens,
        BenchmarkConstants.maxPromptTokens,
      ),
    );
  }

  void setDecodeTokens(int tokens) {
    final int clamped = tokens.clamp(
      BenchmarkConstants.minDecodeTokens,
      BenchmarkConstants.maxDecodeTokens,
    );
    state = state.copyWith(
      decodeTokens: clamped,
      totalDecodeTokens: clamped,
    );
  }

  Future<void> startBenchmark({String? modelIdOverride}) async {
    final StreamSubscription<ModelBenchmarkEvent>? previousSub = _subscription;
    _subscription = null;
    final String activeModelId = modelIdOverride ?? state.modelId;
    final ModelBenchmarkConfig config = ModelBenchmarkConfig(
      modelId: activeModelId,
      presetName: state.selectedPreset.label,
      promptTokens: state.promptTokens,
      decodeTokens: state.decodeTokens,
      warmupTokens: state.selectedPreset.defaultWarmupTokens,
    );

    state = state.copyWith(
      modelId: activeModelId,
      isRunning: true,
      isCancelled: false,
      currentPhaseLabel: BenchmarkConstants.startingWarmupPhaseLabel,
      completedDecodeTokens: 0,
      totalDecodeTokens: config.decodeTokens,
      liveTokenStreamPreview: '',
      instantaneousTokPerSHistory: const <double>[],
      liveRssBytes: 0,
      rssBudgetBytes: 0,
      liveVramBytes: 0,
      vramBudgetBytes: 0,
      clearCompletedReport: true,
      clearErrorMessage: true,
    );
    if (previousSub != null) {
      unawaited(previousSub.cancel());
    }

    final BackendService backend = ref.read(backendServiceProvider);
    final Stream<ModelBenchmarkEvent> stream =
        backend.runModelBenchmark(config);

    final Completer<void> done = Completer<void>();
    _subscription = stream.listen(
      _handleBenchmarkEvent,
      onError: (Object err) {
        state = state.copyWith(
          isRunning: false,
          currentPhaseLabel: BenchmarkConstants.failedPhaseLabel,
          errorMessage: err.toString(),
        );
        if (!done.isCompleted) done.complete();
      },
      onDone: () {
        if (state.isRunning) {
          final bool missingTerminalEvent = state.completedReport == null &&
              !state.isCancelled &&
              state.errorMessage == null;
          state = state.copyWith(
            isRunning: false,
            currentPhaseLabel: missingTerminalEvent
                ? BenchmarkConstants.backendUnavailablePhaseLabel
                : state.currentPhaseLabel,
            errorMessage: missingTerminalEvent
                ? BenchmarkConstants.backendUnavailableErrorMessage
                : state.errorMessage,
          );
        }
        if (!done.isCompleted) done.complete();
      },
    );
    await done.future;
  }

  void _handleBenchmarkEvent(ModelBenchmarkEvent event) {
    switch (event) {
      case ModelBenchmarkWarmupEvent(:final progress):
        state = state.copyWith(
          currentPhaseLabel: progress.statusMessage,
        );
      case ModelBenchmarkPrefillEvent(:final progress):
        state = state.copyWith(
          currentPhaseLabel: progress.statusMessage,
        );
      case ModelBenchmarkDecodeTokenEvent(
          :final index,
          :final total,
          :final tokenText,
          :final instantaneousTokPerS,
          :final rssBytes,
          :final vramBytes,
        ):
        final List<double> updatedHistory = <double>[
          ...state.instantaneousTokPerSHistory,
          instantaneousTokPerS,
        ];
        state = state.copyWith(
          currentPhaseLabel: BenchmarkConstants.decodingPhaseLabel(
            index,
            total,
          ),
          completedDecodeTokens: index,
          totalDecodeTokens: total,
          liveTokenStreamPreview: state.liveTokenStreamPreview + tokenText,
          instantaneousTokPerSHistory: updatedHistory,
          liveRssBytes:
              rssBytes > state.liveRssBytes ? rssBytes : state.liveRssBytes,
          liveVramBytes:
              vramBytes > state.liveVramBytes ? vramBytes : state.liveVramBytes,
        );
      case ModelBenchmarkCompletedEvent(:final report):
        state = state.copyWith(
          isRunning: false,
          currentPhaseLabel: BenchmarkConstants.completedPhaseLabel,
          completedDecodeTokens: report.decodeTokens,
          totalDecodeTokens: report.decodeTokens,
          liveRssBytes: report.peakRssBytes,
          rssBudgetBytes: report.residencyReceipt.rssBudgetBytes,
          liveVramBytes: report.peakVramBytes,
          vramBudgetBytes: report.residencyReceipt.vramBudgetBytes,
          liveTokenStreamPreview: report.generatedPreview.isNotEmpty
              ? report.generatedPreview
              : state.liveTokenStreamPreview,
          completedReport: report,
        );
      case ModelBenchmarkCancelledEvent(:final completedTokens):
        state = state.copyWith(
          isRunning: false,
          isCancelled: true,
          currentPhaseLabel: BenchmarkConstants.cancelledPhaseLabel(
            completedTokens,
          ),
          completedDecodeTokens: completedTokens,
        );
    }
  }

  Future<void> cancelBenchmark() async {
    final StreamSubscription<ModelBenchmarkEvent>? sub = _subscription;
    _subscription = null;
    final BackendService backend = ref.read(backendServiceProvider);
    final Future<bool> cancelFuture = backend.cancelModelBenchmark();
    state = state.copyWith(
      isRunning: false,
      isCancelled: true,
      currentPhaseLabel: BenchmarkConstants.cancelledPhaseLabel(
        state.completedDecodeTokens,
      ),
    );
    await cancelSubscriptionSafely(sub, tag: 'ModelBenchmarkNotifier');
    await cancelFuture;
  }
}

final NotifierProvider<ModelBenchmarkNotifier, ModelBenchmarkSessionState>
    modelBenchmarkProvider =
    NotifierProvider<ModelBenchmarkNotifier, ModelBenchmarkSessionState>(
  ModelBenchmarkNotifier.new,
);
