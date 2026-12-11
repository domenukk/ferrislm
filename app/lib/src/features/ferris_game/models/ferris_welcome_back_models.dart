import 'package:flutter/foundation.dart';

import '../../chat/models/chat_state.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_reef_simulator.dart';
import 'ferris_daily_quests.dart';

/// Centralized constants and bounds for welcome back reports, anti-exploit
/// timestamp sanitization, and offline catchup rewards (`L156.F.3`).
abstract final class FerrisWelcomeBackConstants {
  const FerrisWelcomeBackConstants._();

  /// Maximum wall-clock offline catchup duration (8 hours = 28,800,000 ms).
  static const int kMaxOfflineCatchupMs = 8 * 3600 * 1000;

  /// Number of streamed tokens required to earn 1 Shell while waiting.
  static const int kTokensPerShellWaited = 50;

  /// Maximum Shells cap for streamed token wait rewards.
  static const int kMaxWaitedShells = 100;

  /// Number of seconds streamed required to earn 1 Spark while waiting.
  static const int kSecondsPerSparkWaited = 10;

  /// Maximum Sparks cap for streamed seconds wait rewards.
  static const int kMaxWaitedSparks = 25;

  /// Threshold of offline absence required to trigger the welcome back card (15 minutes).
  static const int kWelcomeBackAbsenceThresholdMs = 15 * 60 * 1000;

  static const int millisPerMinute = 60 * 1000;
  static const int secondsPerMinute = 60;
  static const double maxEnergy = 1.0;
  static const double minEnergy = 0.0;

  /// Calculates Shells earned from streamed tokens while waiting.
  static int calculateWaitedShellsReward(int tokensWaited) {
    if (tokensWaited <= 0) return 0;
    final int shells = tokensWaited ~/ kTokensPerShellWaited;
    return shells.clamp(0, kMaxWaitedShells);
  }

  /// Calculates Sparks earned from seconds waited while streaming.
  static int calculateWaitedSparksReward(int secondsWaited) {
    if (secondsWaited <= 0) return 0;
    final int sparks = secondsWaited ~/ kSecondsPerSparkWaited;
    return sparks.clamp(0, kMaxWaitedSparks);
  }

  /// Calculates energy restored during wall-clock offline absence.
  static double calculateEnergyRefilled({
    required int elapsedMs,
    required double currentEnergy,
  }) {
    if (elapsedMs <= 0) return 0.0;
    final double elapsedMinutes = elapsedMs / millisPerMinute;
    final double rawRefill =
        elapsedMinutes * FerrisGameConstants.energyRegenPerMinute;
    final double maxPossibleRefill =
        (maxEnergy - currentEnergy).clamp(minEnergy, maxEnergy);
    return rawRefill.clamp(minEnergy, maxPossibleRefill);
  }
}

/// Sanitizes the elapsed wall-clock duration between [nowMs] and [baselineMs].
///
/// Anti-exploit guarantees:
/// 1. Backwards clock jump (`nowMs < baselineMs`): delta is 0, baseline resets to `nowMs`.
/// 2. Future clock tampering (`nowMs - baselineMs > kMaxOfflineCatchupMs`): clamped to 8 hours.
int sanitizeElapsedDelta(int nowMs, int baselineMs) {
  if (nowMs < baselineMs) {
    return 0;
  }
  final int rawDeltaMs = nowMs - baselineMs;
  if (rawDeltaMs > FerrisWelcomeBackConstants.kMaxOfflineCatchupMs) {
    return FerrisWelcomeBackConstants.kMaxOfflineCatchupMs;
  }
  return rawDeltaMs;
}

/// Immutable summary of rewards and sanctuary status generated upon returning
/// from absence or active inference (`L156.F.3`).
@immutable
class WelcomeBackReport {
  final Duration offlineElapsed;
  final double energyRefilled;
  final bool dailyTideReady;
  final bool dailyQuestsReady;
  final int streakDays;
  final int streakBonusSparks;
  final int streamTokensWaited;
  final int streamSecondsWaited;
  final int waitedShellsReward;
  final int waitedSparksReward;
  final int metroShellsReward;
  final int metroSparksReward;
  final int totalShellsEarned;
  final int totalSparksEarned;

  const WelcomeBackReport({
    required this.offlineElapsed,
    required this.energyRefilled,
    required this.dailyTideReady,
    required this.dailyQuestsReady,
    required this.streakDays,
    required this.streakBonusSparks,
    required this.streamTokensWaited,
    required this.streamSecondsWaited,
    required this.waitedShellsReward,
    required this.waitedSparksReward,
    required this.metroShellsReward,
    required this.metroSparksReward,
    required this.totalShellsEarned,
    required this.totalSparksEarned,
  });

  /// Factory constructing a report and computing the derived reward values.
  factory WelcomeBackReport.create({
    required Duration offlineElapsed,
    required double energyRefilled,
    required bool dailyTideReady,
    required bool dailyQuestsReady,
    required int streakDays,
    required int streakBonusSparks,
    required int streamTokensWaited,
    required int streamSecondsWaited,
    required int metroShellsReward,
    required int metroSparksReward,
  }) {
    final int waitedShells =
        FerrisWelcomeBackConstants.calculateWaitedShellsReward(
      streamTokensWaited,
    );
    final int waitedSparks =
        FerrisWelcomeBackConstants.calculateWaitedSparksReward(
      streamSecondsWaited,
    );
    return WelcomeBackReport(
      offlineElapsed: offlineElapsed,
      energyRefilled: energyRefilled,
      dailyTideReady: dailyTideReady,
      dailyQuestsReady: dailyQuestsReady,
      streakDays: streakDays,
      streakBonusSparks: streakBonusSparks,
      streamTokensWaited: streamTokensWaited,
      streamSecondsWaited: streamSecondsWaited,
      waitedShellsReward: waitedShells,
      waitedSparksReward: waitedSparks,
      metroShellsReward: metroShellsReward,
      metroSparksReward: metroSparksReward,
      totalShellsEarned: waitedShells + metroShellsReward,
      totalSparksEarned: waitedSparks + metroSparksReward,
    );
  }

  @override
  bool operator ==(Object other) {
    if (identical(this, other)) return true;
    return other is WelcomeBackReport &&
        other.offlineElapsed == offlineElapsed &&
        other.energyRefilled == energyRefilled &&
        other.dailyTideReady == dailyTideReady &&
        other.dailyQuestsReady == dailyQuestsReady &&
        other.streakDays == streakDays &&
        other.streakBonusSparks == streakBonusSparks &&
        other.streamTokensWaited == streamTokensWaited &&
        other.streamSecondsWaited == streamSecondsWaited &&
        other.waitedShellsReward == waitedShellsReward &&
        other.waitedSparksReward == waitedSparksReward &&
        other.metroShellsReward == metroShellsReward &&
        other.metroSparksReward == metroSparksReward &&
        other.totalShellsEarned == totalShellsEarned &&
        other.totalSparksEarned == totalSparksEarned;
  }

  @override
  int get hashCode => Object.hash(
        offlineElapsed,
        energyRefilled,
        dailyTideReady,
        dailyQuestsReady,
        streakDays,
        streakBonusSparks,
        streamTokensWaited,
        streamSecondsWaited,
        waitedShellsReward,
        waitedSparksReward,
        metroShellsReward,
        metroSparksReward,
        totalShellsEarned,
        totalSparksEarned,
      );

  @override
  String toString() =>
      'WelcomeBackReport(offlineElapsed: $offlineElapsed, energyRefilled: $energyRefilled, '
      'dailyTideReady: $dailyTideReady, dailyQuestsReady: $dailyQuestsReady, '
      'streakDays: $streakDays, streakBonusSparks: $streakBonusSparks, '
      'streamTokensWaited: $streamTokensWaited, streamSecondsWaited: $streamSecondsWaited, '
      'waitedShellsReward: $waitedShellsReward, waitedSparksReward: $waitedSparksReward, '
      'metroShellsReward: $metroShellsReward, metroSparksReward: $metroSparksReward, '
      'totalShellsEarned: $totalShellsEarned, totalSparksEarned: $totalSparksEarned)';
}

/// Result of offline catchup computation for the MoE Reef Foundry (`L156.F.3`).
@immutable
class FerrisOfflineCatchupResult {
  final int earnedPearls;
  final int earnedSparks;
  final int earnedXp;
  final int equivalentTicks;
  final int pearlsPerMinuteRate;
  final int refinedPacketsCount;
  final int effectiveDeltaMs;
  final String statusMessage;

  const FerrisOfflineCatchupResult({
    required this.earnedPearls,
    required this.earnedSparks,
    required this.earnedXp,
    required this.equivalentTicks,
    required this.pearlsPerMinuteRate,
    required this.refinedPacketsCount,
    required this.effectiveDeltaMs,
    required this.statusMessage,
  });

  const FerrisOfflineCatchupResult.zero({
    required this.pearlsPerMinuteRate,
    this.effectiveDeltaMs = 0,
  })  : earnedPearls = 0,
        earnedSparks = 0,
        earnedXp = 0,
        equivalentTicks = 0,
        refinedPacketsCount = 0,
        statusMessage = '';

  ({
    int earnedPearls,
    int earnedSparks,
    int earnedXp,
    int equivalentTicks,
    int pearlsPerMinuteRate,
  }) toRecord() => (
        earnedPearls: earnedPearls,
        earnedSparks: earnedSparks,
        earnedXp: earnedXp,
        equivalentTicks: equivalentTicks,
        pearlsPerMinuteRate: pearlsPerMinuteRate,
      );
}

/// Bounds check verifying (col, row) is within the Reef Foundry grid dimensions.
bool isGridCoordinateValid(int col, int row) {
  return col >= 0 &&
      col < FerrisGameConstants.gridCols &&
      row >= 0 &&
      row < FerrisGameConstants.gridRows;
}

/// Pure computation helper for Coral Reef Foundry offline passive production catchup.
FerrisOfflineCatchupResult computeOfflineCatchup({
  required List<ReefTile> gridTiles,
  required double effectiveFoundryMultiplier,
  required int nowMs,
  required int baselineMs,
}) {
  final int effectiveDeltaMs = sanitizeElapsedDelta(nowMs, baselineMs);
  if (effectiveDeltaMs <= 0) {
    final rates = FerrisReefSimulator.computePearlsPerMinute(
      gridTiles,
      moodMultiplier: effectiveFoundryMultiplier,
    );
    return FerrisOfflineCatchupResult.zero(
      pearlsPerMinuteRate: rates.pearlsPerMinute.round(),
      effectiveDeltaMs: 0,
    );
  }

  final yieldResult = FerrisReefSimulator.computeConstructedPassiveYield(
    gridTiles,
    elapsed: Duration(milliseconds: effectiveDeltaMs),
    moodMultiplier: effectiveFoundryMultiplier,
  );

  final String sparksSuffix = yieldResult.earnedSparks > 0
      ? ' & +${yieldResult.earnedSparks} Sparks'
      : '';
  return FerrisOfflineCatchupResult(
    earnedPearls: yieldResult.earnedPearls,
    earnedSparks: yieldResult.earnedSparks,
    earnedXp: yieldResult.earnedXp,
    equivalentTicks: yieldResult.equivalentTicks,
    pearlsPerMinuteRate: yieldResult.pearlsPerMinuteRate,
    refinedPacketsCount: yieldResult.refinedPacketsCount,
    effectiveDeltaMs: effectiveDeltaMs,
    statusMessage:
        'Your Reef produced +${yieldResult.earnedPearls} Shells$sparksSuffix (${yieldResult.pearlsPerMinuteRate}/min)!',
  );
}

/// Helper tracking chat streaming activity and duration while the game overlay is inactive.
class InactiveChatTracker {
  int tokensStreamed = 0;
  int streamSeconds = 0;
  int? lastObservedTokens;
  String? lastConversationId;
  bool _hasSeededConversation = false;
  DateTime? lastStreamingTickTime;
  bool hasPendingReport = false;

  void seed(ChatState chat) {
    _hasSeededConversation = true;
    lastConversationId = chat.conversationId;
    lastObservedTokens = chat.totalTokens;
    lastStreamingTickTime = null;
  }

  void observe(
    ChatState next, {
    required bool isGameInactive,
    required DateTime Function() clock,
  }) {
    final int currentTokens = next.totalTokens;
    final DateTime now = clock();

    if (!_hasSeededConversation || next.conversationId != lastConversationId) {
      _hasSeededConversation = true;
      lastConversationId = next.conversationId;
      lastObservedTokens = currentTokens;
      lastStreamingTickTime = (isGameInactive && next.isStreaming) ? now : null;
      return;
    }

    if (isGameInactive) {
      if (lastObservedTokens != null && currentTokens > lastObservedTokens!) {
        final int delta = currentTokens - lastObservedTokens!;
        tokensStreamed += delta;
        hasPendingReport = true;
      }

      if (next.isStreaming) {
        if (lastStreamingTickTime != null) {
          final int deltaSeconds =
              now.difference(lastStreamingTickTime!).inSeconds;
          if (deltaSeconds > 0) {
            streamSeconds += deltaSeconds;
            lastStreamingTickTime = now;
            hasPendingReport = true;
          }
        } else {
          lastStreamingTickTime = now;
        }
      } else {
        if (lastStreamingTickTime != null) {
          final int deltaSeconds =
              now.difference(lastStreamingTickTime!).inSeconds;
          if (deltaSeconds > 0) {
            streamSeconds += deltaSeconds;
            hasPendingReport = true;
          }
          lastStreamingTickTime = null;
        }
      }
    } else {
      lastStreamingTickTime = null;
    }

    lastObservedTokens = currentTokens;
  }

  void record({required int tokens, required int durationSeconds}) {
    if (tokens > 0) tokensStreamed += tokens;
    if (durationSeconds > 0) streamSeconds += durationSeconds;
    if (tokensStreamed > 0 || streamSeconds > 0) {
      hasPendingReport = true;
    }
  }

  void reset() {
    tokensStreamed = 0;
    streamSeconds = 0;
    lastStreamingTickTime = null;
    hasPendingReport = false;
  }
}

/// Pure builder helper constructing a [WelcomeBackReport] from game state snapshots.
WelcomeBackReport buildWelcomeBackReport({
  required FerrisGameState state,
  required int effectiveDeltaMs,
  required int catchUpPearls,
  required int catchUpSparks,
  required List<DailyQuest> dailyQuests,
  required DailyStreakState dailyStreak,
  required int tokensStreamed,
  required int streamSeconds,
}) {
  final energyRefilled = FerrisWelcomeBackConstants.calculateEnergyRefilled(
    elapsedMs: effectiveDeltaMs,
    currentEnergy: state.energy,
  );
  return WelcomeBackReport.create(
    offlineElapsed: Duration(milliseconds: effectiveDeltaMs),
    energyRefilled: energyRefilled,
    dailyTideReady: true,
    dailyQuestsReady: dailyQuests.any((q) => !q.isClaimed),
    streakDays: dailyStreak.streakDays,
    streakBonusSparks: dailyStreak.streakBonusSparks,
    streamTokensWaited: tokensStreamed,
    streamSecondsWaited: streamSeconds,
    metroShellsReward: catchUpPearls,
    metroSparksReward: catchUpSparks,
  );
}
