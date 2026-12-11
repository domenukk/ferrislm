part of 'ferris_game_provider.dart';

/// Extension providing daily quest progression, consecutive streak tracking,
/// welcome-back report generation, and offline elapsed-time yield on [FerrisGameNotifier] (`L156.F.1`, `L156.C.3`).
extension FerrisGameNotifierQuests on FerrisGameNotifier {
  static const double _idleCatchupHappinessBonus = 0.02;

  /// Purely time-based (O(1) analytical Δt, 0% CPU) background production catch-up.
  /// Inspects the player's constructed Reef Foundry stations and currents and
  /// awards the exact Shells, Sparks, and XP generated over the elapsed duration.
  ({
    int earnedPearls,
    int earnedSparks,
    int earnedXp,
    int equivalentTicks,
    int pearlsPerMinuteRate,
  }) applyElapsedTimeYield({
    DateTime? nowOverride,
    Duration minFloorDuration = Duration.zero,
  }) {
    final DateTime now = nowOverride ?? _clock();
    final int nowMs = now.millisecondsSinceEpoch;
    final int baselineMs = _leftGameAt?.millisecondsSinceEpoch ??
        (_currentState.lastActiveEpochMs > 0
            ? _currentState.lastActiveEpochMs
            : nowMs);
    _leftGameAt = null;

    final double effectiveMult = _currentState.effectiveFoundryMultiplier *
        _currentState.coveDeliveryMultiplier;
    final catchup = computeOfflineCatchup(
      gridTiles: _currentState.gridTiles,
      effectiveFoundryMultiplier: effectiveMult,
      nowMs: nowMs,
      baselineMs: baselineMs,
    );

    if (nowMs < baselineMs) {
      _currentState = _currentState.copyWith(
        lastActiveEpochMs: nowMs,
        careReadyAtEpochMs: _currentState.clampFutureCareCooldowns(nowMs),
      );
    }

    if (catchup.effectiveDeltaMs <= 0) {
      _currentState = _currentState.copyWith(lastActiveEpochMs: nowMs);
      return catchup.toRecord();
    }

    _currentState = _currentState
        .copyWith(lastActiveEpochMs: baselineMs)
        .applyWallClockVitals(
            nowEpochMs: baselineMs + catchup.effectiveDeltaMs);

    final String sparksSuffix =
        catchup.earnedSparks > 0 ? ' & +${catchup.earnedSparks} Sparks' : '';
    final String cleanMessage =
        'Reef earned +${catchup.earnedPearls} Shells$sparksSuffix (${catchup.pearlsPerMinuteRate}/min)!';
    final bool hasGenuineIdleMoodBoost = catchup.earnedPearls > 0 &&
        catchup.effectiveDeltaMs >= FerrisWelcomeBackConstants.millisPerMinute;

    _awardRewards(
      source: FerrisXpSource.unspecified,
      tokensDelta: catchup.earnedPearls,
      sparksDelta: catchup.earnedSparks,
      happinessDelta:
          hasGenuineIdleMoodBoost ? _idleCatchupHappinessBonus : 0.0,
      statusMessage: (catchup.earnedPearls > 0 || catchup.earnedSparks > 0)
          ? cleanMessage
          : null,
      persistImmediately: false,
    );
    _currentState = _currentState.copyWith(
      simulationTick: _currentState.simulationTick + catchup.equivalentTicks,
      totalTokensRefined:
          _currentState.totalTokensRefined + catchup.refinedPacketsCount,
      lastActiveEpochMs: nowMs,
    );
    _storage.writeAutosave(_currentState);
    return catchup.toRecord();
  }

  void _generateWelcomeBackReport({
    required int effectiveDeltaMs,
    required int catchUpPearls,
    required int catchUpSparks,
    double? energyRefilledOverride,
  }) {
    _ensureDailyQuestsForDate();
    final String todayStr = DailyQuestGenerator.formatDate(_clock());
    final String? lastTideDate = safeJsonString(
      _currentState
          .pocketRpgState[FerrisLogbookConstants.keyLastDailyTidePlayedDate],
    );
    final bool dailyTideReady = lastTideDate != todayStr;
    final double boostedRefill;
    if (energyRefilledOverride != null) {
      boostedRefill = energyRefilledOverride.clamp(
        FerrisWelcomeBackConstants.minEnergy,
        FerrisWelcomeBackConstants.maxEnergy,
      );
    } else {
      final double baseRefill =
          FerrisWelcomeBackConstants.calculateEnergyRefilled(
        elapsedMs: effectiveDeltaMs,
        currentEnergy: _currentState.energy,
      );
      boostedRefill = (baseRefill * _currentState.energyRegenMultiplier).clamp(
        FerrisWelcomeBackConstants.minEnergy,
        (FerrisWelcomeBackConstants.maxEnergy - _currentState.energy).clamp(
          FerrisWelcomeBackConstants.minEnergy,
          FerrisWelcomeBackConstants.maxEnergy,
        ),
      );
    }
    _pendingWelcomeReport = WelcomeBackReport.create(
      offlineElapsed: Duration(milliseconds: effectiveDeltaMs),
      energyRefilled: boostedRefill,
      dailyTideReady: dailyTideReady,
      dailyQuestsReady: _dailyQuests.any((q) => !q.isClaimed),
      streakDays: _dailyStreak.streakDays,
      streakBonusSparks: _dailyStreak.streakBonusSparks,
      streamTokensWaited: _inactiveChatTracker.tokensStreamed,
      streamSecondsWaited: _inactiveChatTracker.streamSeconds,
      metroShellsReward: catchUpPearls,
      metroSparksReward: catchUpSparks,
    );
  }

  void dismissWelcomeBackReport() {
    final report = _pendingWelcomeReport;
    if (report == null) return;
    _pendingWelcomeReport = null;
    _inactiveChatTracker.reset();

    if (report.waitedShellsReward > 0 || report.waitedSparksReward > 0) {
      _awardRewards(
        source: FerrisXpSource.unspecified,
        tokensDelta: report.waitedShellsReward,
        sparksDelta: report.waitedSparksReward,
        statusMessage:
            'Claimed +${report.waitedShellsReward} Shells & +${report.waitedSparksReward} Sparks while waiting!',
        persistImmediately: true,
      );
    } else {
      _currentState = _currentState.copyWith();
    }
  }

  /// Active daily quests for today (`L156.F.1`).
  List<DailyQuest> get dailyQuests {
    _ensureDailyQuestsForDate(persistStateSynchronously: false);
    return List<DailyQuest>.unmodifiable(_dailyQuests);
  }

  /// Current consecutive play streak status (`L156.F.1`).
  DailyStreakState get streakState {
    _ensureDailyQuestsForDate(persistStateSynchronously: false);
    return _dailyStreak;
  }

  /// Records progress toward daily quests. When [eventKind] is provided, only
  /// quests matching that exact objective template are updated (using high-water
  /// marks for score/combo quests).
  void recordQuestProgress(
    DailyQuestCategory category,
    int delta, {
    DailyQuestEventKind? eventKind,
  }) {
    if (delta <= 0) return;
    _ensureDailyQuestsForDate();
    bool matches(DailyQuest q) {
      if (q.isCompleted) return false;
      if (eventKind != null) {
        return q.matchesEvent(eventKind);
      }
      return q.category == category;
    }

    final bool anyChanged = _dailyQuests.any(matches);
    if (!anyChanged) return;
    bool actuallyUpdated = false;
    _dailyQuests = <DailyQuest>[
      for (final q in _dailyQuests)
        if (matches(q))
          () {
            final int nextCount = (eventKind?.isHighWaterMark ?? false)
                ? math.max(q.currentCount, delta)
                : q.currentCount + delta;
            if (nextCount != q.currentCount) {
              actuallyUpdated = true;
              return q.copyWith(currentCount: nextCount);
            }
            return q;
          }()
        else
          q,
    ];
    if (!actuallyUpdated) return;
    _persistDailyQuestsSnapshot();
    _currentState = _currentState.copyWith();
  }

  /// Claims the Sparks reward for a completed daily quest (`L156.F.1`).
  bool claimQuestReward(String questId) {
    _ensureDailyQuestsForDate();
    final index = _dailyQuests.indexWhere((q) => q.id == questId);
    if (index < 0 || !_dailyQuests[index].canClaim) return false;

    final quest = _dailyQuests[index];
    _dailyQuests = List<DailyQuest>.from(_dailyQuests)
      ..[index] = quest.copyWith(isClaimed: true);
    _persistDailyQuestsSnapshot();
    _playSound(FerrisSoundCue.pearlChime,
        impact: FerrisSoundImpact.interactive);
    _awardRewards(
      sparksDelta: quest.rewardSparks,
      statusMessage:
          '${FerrisDailyQuestConstants.questCompleteStatusPrefix}${quest.title}! (+${quest.rewardSparks} ${FerrisDailyQuestConstants.sparksLabel})',
      persistImmediately: true,
    );
    return true;
  }

  /// Claims the daily consecutive streak bonus paid in Sparks (`L156.F.1`).
  bool claimDailyStreakBonus() {
    _ensureDailyQuestsForDate();
    if (_dailyStreak.isBonusClaimedToday) return false;

    final bonusSparks = _dailyStreak.streakBonusSparks;
    _dailyStreak = _dailyStreak.claimBonus();
    _persistDailyQuestsSnapshot();
    _playSound(FerrisSoundCue.pocketEvolutionFanfare,
        impact: FerrisSoundImpact.celebration);
    _awardRewards(
      sparksDelta: bonusSparks,
      statusMessage:
          '${FerrisDailyQuestConstants.streakBonusStatusPrefix}${_dailyStreak.streakDays}${FerrisDailyQuestConstants.streakBonusStatusSuffix} (+$bonusSparks ${FerrisDailyQuestConstants.sparksLabel})',
      persistImmediately: true,
    );
    return true;
  }

  void _ensureDailyQuestsForDate({
    DateTime? nowOverride,
    bool persistStateSynchronously = true,
  }) {
    final now = nowOverride ?? _clock();
    final todayStr = DailyQuestGenerator.formatDate(now);
    if (_dailyQuestsDate != todayStr) {
      _dailyQuestsDate = todayStr;
      _dailyQuests = DailyQuestGenerator.generateForDate(now);
      _dailyStreak = _dailyStreak.advanceToDate(now);
      if (persistStateSynchronously || _isInitializing) {
        _persistDailyQuestsSnapshot();
      } else {
        Future<void>.microtask(() {
          if (mounted) {
            _persistDailyQuestsSnapshot();
          }
        });
      }
    }
  }

  void _syncDailyQuestsFromStorage() {
    final now = _clock();
    final todayStr = DailyQuestGenerator.formatDate(now);
    final rawPocket = _currentState
        .pocketRpgState[FerrisDailyQuestConstants.jsonKeyDailyQuestsData];
    if (rawPocket is Map) {
      final Object? rawSavedDate =
          rawPocket[FerrisDailyQuestConstants.jsonKeyDate];
      final String? savedDate = rawSavedDate is String ? rawSavedDate : null;
      final savedStreak = rawPocket[FerrisDailyQuestConstants.jsonKeyStreak];
      if (savedStreak is Map) {
        _dailyStreak =
            DailyStreakState.fromJson(savedStreak.cast<String, Object?>());
      }
      if (savedDate == todayStr) {
        _dailyQuestsDate = todayStr;
        final rawQuests = rawPocket[FerrisDailyQuestConstants.jsonKeyQuests];
        if (rawQuests is List) {
          final loaded = [
            for (final item in rawQuests)
              if (item is Map)
                DailyQuest.fromJson(item.cast<String, Object?>()),
          ];
          if (loaded.length == FerrisDailyQuestConstants.questsPerDay) {
            _dailyQuests = loaded;
            return;
          }
        }
      }
    }
    _ensureDailyQuestsForDate(nowOverride: now);
  }

  void _persistDailyQuestsSnapshot() {
    final todayStr =
        _dailyQuestsDate ?? DailyQuestGenerator.formatDate(_clock());
    final snapshot = <String, Object?>{
      FerrisDailyQuestConstants.jsonKeyDate: todayStr,
      FerrisDailyQuestConstants.jsonKeyQuests:
          _dailyQuests.map((q) => q.toJson()).toList(growable: false),
      FerrisDailyQuestConstants.jsonKeyStreak: _dailyStreak.toJson(),
    };
    final updatedPocket =
        Map<String, Object?>.from(_currentState.pocketRpgState)
          ..[FerrisDailyQuestConstants.jsonKeyDailyQuestsData] = snapshot;
    _currentState = _currentState.copyWith(pocketRpgState: updatedPocket);
    if (!_isInitializing) {
      _storage.writeAutosave(_currentState);
    }
  }
}
