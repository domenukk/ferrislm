part of 'ferris_game_provider.dart';

extension FerrisGameSimulationExt on FerrisGameNotifier {
  static const String _pocketFieldPotionsKey = 'fieldPotions';

  void toggleAutoPilotRule(AutoPilotRuleKind rule) {
    if (rule.unlockLevel > _currentState.level) return;
    final updated = Set<AutoPilotRuleKind>.from(_currentState.enabledAutoRules);
    if (!updated.remove(rule)) updated.add(rule);
    _currentState = _currentState.copyWith(
        enabledAutoRules: updated,
        statusTickerMessage: 'Updated Auto-Pilot Rule: ${rule.title}');
    _storage.writeAutosave(_currentState);
  }

  bool get _hasActiveTideRunInProgress {
    final Object? raw =
        _currentState.pocketRpgState[FerrisGameState.jsonKeyActiveTideRun];
    if (raw is! Map) return false;
    final String? outcomeName = safeJsonString(raw['outcome']);
    return outcomeName != TideRunOutcome.flooded.name &&
        outcomeName != TideRunOutcome.completed.name;
  }

  /// Previews the Astral Surge first-of-day bonus Sparks eligible for the next
  /// Tide Run finish today (`0` if already claimed today or perk rank is `0`).
  int previewAstralSurgeBonusSparks() {
    final String todayStr = DailyQuestGenerator.formatDate(_clock());
    final String? lastDailyBonusDate = safeJsonString(
      _currentState
          .pocketRpgState[FerrisLogbookConstants.keyLastDailyTideBonusDate],
    );
    return lastDailyBonusDate != todayStr
        ? _currentState.dailyTideBonusSparks
        : 0;
  }

  void stepSimulation({bool forceWhenPaused = false}) {
    if (_currentState.isPaused && !forceWhenPaused) return;
    if (!forceWhenPaused && _hasActiveTideRunInProgress) return;
    final int nextTick = _currentState.simulationTick + 1;
    final gridStep = FerrisReefSimulator.stepReefGrid(
        state: _currentState,
        nextTick: nextTick,
        initialPacketId: _nextPacketId);
    _nextPacketId = gridStep.nextPacketId;

    int tokensEarned = gridStep.tokensEarned;
    final int sparksEarned = gridStep.sparksEarned;
    final int refinedCountDelta = gridStep.refinedCountDelta;
    final int bugsZappedDelta = gridStep.bugsZappedDelta;
    double happinessDelta = gridStep.happinessDelta;
    double energyDelta = gridStep.energyDelta;

    if (bugsZappedDelta > 0) {
      _playSound(FerrisSoundCue.urchinZap);
    } else if (refinedCountDelta > 0) {
      _playSound(FerrisSoundCue.pearlChime);
    }

    final double rawProjectedEnergy = _currentState.energy + energyDelta;
    final double projectedEnergy =
        (rawProjectedEnergy.isFinite ? rawProjectedEnergy : 0.85)
            .clamp(0.10, 1.0);
    if (_currentState.enabledAutoRules
            .contains(AutoPilotRuleKind.autoFeedTreat) &&
        projectedEnergy < FerrisGameConstants.autoFeedEnergyThreshold &&
        (_currentState.computeTokens + tokensEarned) >=
            FerrisGameConstants.autoFeedTokenCost) {
      tokensEarned -= FerrisGameConstants.autoFeedTokenCost;
      energyDelta += 0.28;
      happinessDelta += 0.12;
    }

    List<FallingArcadeItem> nextFalling = _currentState.fallingItems;
    int nextCatcherScore = _currentState.catcherScore,
        nextCatcherCombo = _currentState.catcherCombo,
        nextHighCatcher = _currentState.highScoreCatcher,
        nextPearlsCaughtThisRun = _currentState.arcadePearlsCaughtThisRun;

    if ((_isTestEnvironment || forceWhenPaused) &&
        _currentState.activeTab == FerrisSanctuaryTab.arcade) {
      final stepped = FerrisReefSimulator.stepTokenCatcher(
        currentItems: _currentState.fallingItems,
        catcherX: _currentState.catcherX,
        tick: nextTick,
        nextItemId: _nextFallingItemId,
        equippedHat: _currentState.equippedCosmetics.hat,
      );
      _nextFallingItemId = stepped.nextId;
      nextFalling = stepped.items;
      if (stepped.hitHazard) {
        _playSound(FerrisSoundCue.urchinZap);
      } else if (stepped.caughtCount > 0) {
        _playSound(stepped.scoreDelta >= 28
            ? FerrisSoundCue.pearlChime
            : FerrisSoundCue.bubblePop);
      }
      if (stepped.scoreDelta != 0 || stepped.caughtCount > 0) {
        final int combo = stepped.hitHazard
            ? 0
            : _currentState.catcherCombo + stepped.caughtCount;
        final double comboMult =
            combo >= 20 ? 3.0 : (combo >= 10 ? 2.0 : (combo >= 5 ? 1.5 : 1.0));
        final int scaledTokens = (stepped.scoreDelta * comboMult).round();
        nextCatcherScore = math.max(0, nextCatcherScore + scaledTokens);
        nextCatcherCombo = combo;
        nextHighCatcher = math.max(nextHighCatcher, nextCatcherScore);
        if (!stepped.hitHazard && stepped.caughtCount > 0) {
          nextPearlsCaughtThisRun += stepped.caughtCount;
        }
        tokensEarned += math.max(0, scaledTokens);
        happinessDelta += stepped.happinessDelta;
        if (combo == 10 || combo == 20) {
          _triggerMascotCelebration(FerrisSecretMode.crabRave);
        }
      }
    }

    if (nextPearlsCaughtThisRun != _currentState.arcadePearlsCaughtThisRun) {
      _currentState = _currentState.copyWith(
        arcadePearlsCaughtThisRun: nextPearlsCaughtThisRun,
      );
    }

    _awardRewards(
      source: FerrisXpSource.unspecified,
      tokensDelta: tokensEarned,
      sparksDelta: sparksEarned,
      happinessDelta: happinessDelta,
      energyDelta: energyDelta,
      overclockTicks: gridStep.nextOverclock,
      simulationTickOverride: nextTick,
      gridTilesOverride: gridStep.grid,
      packetsOverride: gridStep.packets,
      totalTokensRefinedDelta: refinedCountDelta,
      totalBugsZappedDelta: bugsZappedDelta,
      fallingItemsOverride: nextFalling,
      catcherScoreOverride: nextCatcherScore,
      catcherComboOverride: nextCatcherCombo,
      highScoreCatcherOverride: nextHighCatcher,
      statusMessage: gridStep.eventMessage,
      persistImmediately: nextTick % 12 == 0,
    );
  }

  /// Records the outcome of a Reef Tide Run, awarding legitimate XP, Sparks,
  /// and first-of-day Astral Surge (`dailyTideBonusSparks`) Research bonus (`L156.C.3`).
  void recordTideRunResults(TideRunResults results) {
    final String todayStr = DailyQuestGenerator.formatDate(_clock());
    final int runs = safeJsonInt(
      _currentState.pocketRpgState[FerrisLogbookConstants.keyTideRunsCount],
      0,
    );
    final int maxWeeks = math.max(
      safeJsonInt(
        _currentState
            .pocketRpgState[FerrisLogbookConstants.keyTideRunsMaxWeeks],
        0,
      ),
      results.weeksSurvived,
    );
    final int pearls = safeJsonInt(
          _currentState.pocketRpgState[
              FerrisLogbookConstants.keyTideRunsPearlsDelivered],
          0,
        ) +
        (math.max(0, results.score) ~/ TideRunConstants.packetDeliveryScore);

    final String? lastDailyBonusDate = safeJsonString(
      _currentState
          .pocketRpgState[FerrisLogbookConstants.keyLastDailyTideBonusDate],
    );
    final int astralBonus =
        lastDailyBonusDate != todayStr ? _currentState.dailyTideBonusSparks : 0;
    final int totalSparks = results.sparksEarned + astralBonus;

    final updatedPocket =
        Map<String, Object?>.from(_currentState.pocketRpgState)
          ..[FerrisLogbookConstants.keyTideRunsCount] = runs + 1
          ..[FerrisLogbookConstants.keyTideRunsMaxWeeks] = maxWeeks
          ..[FerrisLogbookConstants.keyTideRunsPearlsDelivered] = pearls
          ..[FerrisLogbookConstants.keyLastDailyTidePlayedDate] = todayStr;
    if (astralBonus > 0) {
      updatedPocket[FerrisLogbookConstants.keyLastDailyTideBonusDate] =
          todayStr;
    }
    _currentState = _currentState.copyWith(pocketRpgState: updatedPocket);

    final String astralSuffix =
        astralBonus > 0 ? ' (incl. +$astralBonus Astral Surge)' : '';
    _awardRewards(
      source: FerrisXpSource.runResult,
      sparksDelta: totalSparks,
      xpDelta: results.xpEarned,
      statusMessage:
          'Tide Run finished: ${results.score} pts, survived ${results.weeksSurvived} weeks! (+${results.xpEarned} XP, +$totalSparks Sparks$astralSuffix)',
      persistImmediately: true,
    );
    recordQuestProgress(
      DailyQuestCategory.reef,
      1,
      eventKind: DailyQuestEventKind.reefTideRunCompleted,
    );
  }

  void _awardRewards({
    FerrisXpSource source = FerrisXpSource.unspecified,
    int tokensDelta = 0,
    int sparksDelta = 0,
    int xpDelta = 0,
    double happinessDelta = 0.0,
    double energyDelta = 0.0,
    double resonanceDelta = 0.0,
    int? overclockTicks,
    int? simulationTickOverride,
    List<ReefTile>? gridTilesOverride,
    List<PacketEntity>? packetsOverride,
    int totalTokensRefinedDelta = 0,
    int totalBugsZappedDelta = 0,
    List<FallingArcadeItem>? fallingItemsOverride,
    int? catcherScoreOverride,
    int? catcherComboOverride,
    int? highScoreCatcherOverride,
    String? statusMessage,
    bool persistImmediately = true,
  }) {
    final applied = FerrisCompanionMechanics.applyRewardDeltas(
      _currentState,
      xpSource: source,
      tokensDelta: tokensDelta,
      sparksDelta: sparksDelta,
      xpDelta: xpDelta,
      happinessDelta: happinessDelta,
      energyDelta: energyDelta,
      resonanceDelta: resonanceDelta,
      overclockTicks: overclockTicks,
      simulationTickOverride: simulationTickOverride,
      gridTilesOverride: gridTilesOverride,
      packetsOverride: packetsOverride,
      totalTokensRefinedDelta: totalTokensRefinedDelta,
      totalBugsZappedDelta: totalBugsZappedDelta,
      fallingItemsOverride: fallingItemsOverride,
      catcherScoreOverride: catcherScoreOverride,
      catcherComboOverride: catcherComboOverride,
      highScoreCatcherOverride: highScoreCatcherOverride,
      statusMessage: statusMessage,
    );
    FerrisGameState nextState = applied.nextState;
    if (applied.leveledUp && applied.earnedRewards.isNotEmpty) {
      int levelBonusShells = 0;
      int levelBonusSparks = 0;
      for (final FerrisLevelReward reward in applied.earnedRewards) {
        levelBonusShells += reward.bonusShells;
        levelBonusSparks += reward.bonusSparks;
      }
      if (levelBonusShells > 0 || levelBonusSparks > 0) {
        nextState = nextState.copyWith(
          computeTokens: (nextState.computeTokens + levelBonusShells)
              .clamp(0, FerrisGameConstants.maxAccountTokens),
          goldenSparks: (nextState.goldenSparks + levelBonusSparks)
              .clamp(0, FerrisGameConstants.maxAccountSparks),
        );
      }
    }
    _currentState = nextState;

    if (totalTokensRefinedDelta > 0) {
      recordQuestProgress(
        DailyQuestCategory.reef,
        totalTokensRefinedDelta,
        eventKind: DailyQuestEventKind.reefPearlsRefined,
      );
    }
    if (totalBugsZappedDelta > 0) {
      recordQuestProgress(
        DailyQuestCategory.reef,
        totalBugsZappedDelta,
        eventKind: DailyQuestEventKind.reefBugsZapped,
      );
    }
    if (applied.leveledUp) {
      _triggerMascotCelebration(FerrisSecretMode.supernovaOrb);
    }
    if (persistImmediately || applied.leveledUp) {
      _storage.writeAutosave(_currentState);
    }
  }

  /// Purchase or upgrade a permanent Reef Research perk using Sparks (`L156.C.2`).
  bool purchaseResearchPerk(ReefResearchPerk perk) {
    final int currentRank = _currentState.researchRank(perk);
    if (perk.isMaxed(currentRank)) return false;
    final int cost = perk.costForRank(currentRank);
    if (cost < 0 || _currentState.goldenSparks < cost) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Need $cost Sparks to research ${perk.displayName}.',
      );
      return false;
    }

    final updated =
        Map<ReefResearchPerk, int>.from(_currentState.researchLevels);
    updated[perk] = currentRank + 1;

    Map<String, Object?>? updatedPocket;
    if (perk == ReefResearchPerk.pocketFieldPotions) {
      updatedPocket = Map<String, Object?>.from(_currentState.pocketRpgState);
      final int currentPotions = safeJsonInt(
        updatedPocket[_pocketFieldPotionsKey],
        2,
        min: 0,
        max: 9999,
      );
      updatedPocket[_pocketFieldPotionsKey] = currentPotions + 1;
    }

    _currentState = _currentState.copyWith(
      goldenSparks: _currentState.goldenSparks - cost,
      researchLevels: updated,
      pocketRpgState: updatedPocket ?? _currentState.pocketRpgState,
      statusTickerMessage:
          'Researched ${perk.displayName} (Rank ${currentRank + 1}/${perk.maxRank})! (-$cost Sparks)',
    );
    _playSound(FerrisSoundCue.pocketEvolutionFanfare);
    _storage.writeAutosave(_currentState);
    return true;
  }
}
