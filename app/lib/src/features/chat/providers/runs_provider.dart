import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/chat_screen_constants.dart';
import '../../../core/services/backend_service.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../rust/api/mirror/models.dart';

/// State of active and historical agent runs managed by the supervisor.
class RunsState {
  final List<RunSnapshot> runs;
  final SwarmActivitySummary? summary;
  final bool isSwarmCardExpanded;

  const RunsState({
    this.runs = const <RunSnapshot>[],
    this.summary,
    this.isSwarmCardExpanded = false,
  });

  /// Canonical swarm activity summary. Uses backend-provided summary when available,
  /// or derives one directly from [runs].
  SwarmActivitySummary get swarmSummary {
    if (summary != null) {
      return summary!;
    }
    int activeRuns = 0;
    int queuedRuns = 0;
    double aggregateTokPerSec = 0.0;
    for (final r in runs) {
      final inFlight = r.status.map(
        queued: (_) => true,
        running: (_) => true,
        yielded: (_) => true,
        completed: (_) => false,
        stopped: (_) => false,
        failed: (_) => false,
      );
      if (inFlight) activeRuns++;
      if (r.status is RunStatus_Queued) queuedRuns++;
      if (r.status is RunStatus_Running &&
          r.tokPerSec != null &&
          r.tokPerSec! > 0.0) {
        aggregateTokPerSec += r.tokPerSec!;
      }
    }
    final String agentLabel =
        ChatScreenConstants.countedNoun(activeRuns, 'agent', 'agents');
    final String displayLabel = aggregateTokPerSec > 0.0
        ? '$agentLabel · ${aggregateTokPerSec.toStringAsFixed(1)} tok/s'
        : (activeRuns > 0 ? '$agentLabel · active' : agentLabel);

    return SwarmActivitySummary(
      activeRuns: activeRuns,
      queuedRuns: queuedRuns,
      aggregateTokPerSec: aggregateTokPerSec,
      displayLabel: displayLabel,
    );
  }

  int get activeRunsCount => swarmSummary.activeRuns;

  int get queuedRunsCount => swarmSummary.queuedRuns;

  bool get hasActiveRuns => activeRunsCount > 0;

  /// True when multi-agent concurrency or queued backlog warrants surfacing
  /// the inline AppBar swarm pill (avoiding a stale single-turn `"1 agent"` pill).
  bool get hasMultiAgentOrQueuedSwarm =>
      activeRunsCount > 1 || queuedRunsCount > 0;

  static bool _isRunInFlight(RunStatus status) => status.map(
        queued: (_) => true,
        running: (_) => true,
        yielded: (_) => true,
        completed: (_) => false,
        stopped: (_) => false,
        failed: (_) => false,
      );

  bool get hasSwarmActivity =>
      hasMultiAgentOrQueuedSwarm ||
      runs.any(
        (r) =>
            _isRunInFlight(r.status) &&
            (r.spec.parent != null ||
                r.spec.priority != RunPriority.interactive),
      );

  RunsState copyWith({
    List<RunSnapshot>? runs,
    SwarmActivitySummary? summary,
    bool? isSwarmCardExpanded,
  }) {
    return RunsState(
      runs: runs ?? this.runs,
      summary: summary ?? this.summary,
      isSwarmCardExpanded: isSwarmCardExpanded ?? this.isSwarmCardExpanded,
    );
  }
}

/// Provider for managing agent runs and swarm UI telemetry.
final StateNotifierProvider<RunsNotifier, RunsState> runsProvider =
    StateNotifierProvider<RunsNotifier, RunsState>((Ref ref) {
  final BackendService backend = ref.watch(backendServiceProvider);
  return RunsNotifier(backend);
});

/// Notifier managing run observation, cancellation, and periodic telemetry refresh.
class RunsNotifier extends StateNotifier<RunsState> {
  final BackendService _backend;
  Timer? _pollTimer;
  bool _isRefreshing = false;
  int _idlePollCount = 0;

  RunsNotifier(this._backend, [RunsState? initialState])
      : super(initialState ?? const RunsState()) {
    if (initialState == null) {
      refresh();
    }
  }

  /// Toggles expansion of the collapsible Swarm UI card.
  void toggleSwarmCard() {
    state = state.copyWith(isSwarmCardExpanded: !state.isSwarmCardExpanded);
  }

  /// Sets expansion state of the Swarm UI card.
  void setSwarmCardExpanded({required bool expanded}) {
    if (state.isSwarmCardExpanded == expanded) return;
    state = state.copyWith(isSwarmCardExpanded: expanded);
  }

  static bool _summaryEquals(SwarmActivitySummary? a, SwarmActivitySummary? b) {
    if (identical(a, b)) return true;
    if (a == null || b == null) return false;
    return a.activeRuns == b.activeRuns &&
        a.queuedRuns == b.queuedRuns &&
        a.displayLabel == b.displayLabel &&
        (a.aggregateTokPerSec - b.aggregateTokPerSec).abs() < 0.05;
  }

  static bool _runsEquals(List<RunSnapshot> a, List<RunSnapshot> b) {
    if (identical(a, b)) return true;
    if (a.length != b.length) return false;
    for (int i = 0; i < a.length; i++) {
      if (a[i] != b[i]) {
        return false;
      }
    }
    return true;
  }

  /// Refreshes run snapshots from backend.
  Future<void> refresh() async {
    if (_isRefreshing) return;
    _isRefreshing = true;
    try {
      final (List<RunSnapshot> snapshots, SwarmActivitySummary summary) =
          await (_backend.getRuns(), _backend.getSwarmActivitySummary()).wait;
      if (!mounted) return;
      final bool changed = !_runsEquals(state.runs, snapshots) ||
          !_summaryEquals(state.summary, summary);
      if (changed) {
        state = state.copyWith(runs: snapshots, summary: summary);
      }
      if (summary.activeRuns == 0 && summary.queuedRuns == 0) {
        _idlePollCount++;
        if (_idlePollCount >= 3 && _pollTimer != null) {
          stopPolling();
        }
      } else {
        _idlePollCount = 0;
      }
    } catch (err, stackTrace) {
      debugPrint('Failed to refresh agent runs: $err\n$stackTrace');
    } finally {
      _isRefreshing = false;
    }
  }

  /// Cancels an in-flight run.
  Future<void> cancelRun(String runId) async {
    try {
      await _backend.stopRun(runId);
      await refresh();
    } catch (err, stackTrace) {
      debugPrint('Failed to cancel run $runId: $err\n$stackTrace');
    }
  }

  /// Starts polling for active run updates.
  void startPolling() {
    _idlePollCount = 0;
    _pollTimer ??= Timer.periodic(
      const Duration(milliseconds: 750),
      (_) => refresh(),
    );
  }

  /// Stops polling.
  void stopPolling() {
    _pollTimer?.cancel();
    _pollTimer = null;
  }

  @override
  void dispose() {
    stopPolling();
    super.dispose();
  }
}
