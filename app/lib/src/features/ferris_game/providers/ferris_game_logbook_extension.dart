part of 'ferris_game_provider.dart';

/// Extension providing logbook achievement derivation and reward claiming on [FerrisGameNotifier].
extension FerrisGameNotifierLogbook on FerrisGameNotifier {
  /// Live logbook achievements with dynamic progress derivation (`L156.F.2`).
  List<LogbookAchievement> get logbookAchievements {
    _syncLogbookFromStorage();
    return LogbookCatalog.buildAchievements(
      _currentState,
      streakState: _dailyStreak,
      claimedIds: _claimedLogbookAchievements,
    );
  }

  /// Claims rewards (Sparks and optional cosmetic hat) for a completed logbook achievement (`L156.F.2`).
  bool claimLogbookReward(String achievementId) {
    _syncLogbookFromStorage();
    final achievement = logbookAchievements.firstWhere(
      (a) => a.id == achievementId,
      orElse: () => const LogbookAchievement.empty(),
    );
    if (!achievement.canClaim) {
      return false;
    }

    _claimedLogbookAchievements.add(achievementId);
    final updatedPocket =
        Map<String, Object?>.from(_currentState.pocketRpgState)
          ..[FerrisLogbookConstants.jsonKeyClaimedLogbookAchievements] =
              _claimedLogbookAchievements.toList(growable: false);
    final nextHats = achievement.rewardCosmeticHat != null
        ? (Set<FerrisHatVariant>.from(_currentState.unlockedHats)
          ..add(achievement.rewardCosmeticHat!))
        : null;
    _currentState = _currentState.copyWith(
      pocketRpgState: updatedPocket,
      unlockedHats: nextHats ?? _currentState.unlockedHats,
    );

    _playSound(
      FerrisSoundCue.pocketEvolutionFanfare,
      impact: FerrisSoundImpact.celebration,
    );
    _awardRewards(
      sparksDelta: achievement.rewardSparks,
      statusMessage:
          '${FerrisLogbookConstants.logbookClaimStatusPrefix}${achievement.title}! (+${achievement.rewardSparks} ${FerrisLogbookConstants.sparksLabel})',
      persistImmediately: true,
    );
    return true;
  }

  void _syncLogbookFromStorage() {
    final raw = _currentState.pocketRpgState[
        FerrisLogbookConstants.jsonKeyClaimedLogbookAchievements];
    if (raw is List) {
      _claimedLogbookAchievements = Set<String>.from(raw.whereType<String>());
    } else {
      _claimedLogbookAchievements = <String>{};
    }
  }
}
