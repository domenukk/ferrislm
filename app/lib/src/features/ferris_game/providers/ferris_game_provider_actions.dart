part of 'ferris_game_provider.dart';

/// Arcade mini-game, cosmetic wardrobe, and session-slot actions on [FerrisGameNotifier].
extension FerrisGameNotifierActions on FerrisGameNotifier {
  static const String _recaughtWildStatusPrefix = 'Re-caught ';

  void commitArcadeCatcherOutcome({
    required int rawScoreDelta,
    required int caughtCount,
    required int xpDelta,
    required double happinessDelta,
    required bool hitHazard,
    required List<FallingArcadeItem> liveItems,
    required double liveCatcherX,
    int starfishCaughtDelta = 0,
    bool feverActivated = false,
    bool missedPearl = false,
  }) {
    final bool comboBroken = hitHazard || missedPearl;
    final int prevHigh = _currentState.highScoreCatcher;
    final int prevCombo = _currentState.catcherCombo;
    final int combo = comboBroken ? 0 : prevCombo + caughtCount;
    final double comboMult = FerrisArcadeSimulator.comboMultiplierFor(combo);
    final int effectiveRawDelta =
        hitHazard ? math.max(0, rawScoreDelta) : rawScoreDelta;
    final int scaledTokens = (effectiveRawDelta * comboMult).round();
    final int nextScore = math.max(
      _currentState.catcherScore,
      _currentState.catcherScore + scaledTokens,
    );
    final int runStartBest = _arcadeRunStartBest ??=
        (_currentState.arcadeRunStartBest > 0
            ? _currentState.arcadeRunStartBest
            : prevHigh);
    final int nextHigh = math.max(prevHigh, nextScore);
    final bool beatHighScore =
        !_arcadeBestCelebrated && runStartBest > 0 && nextScore > runStartBest;
    if (beatHighScore) _arcadeBestCelebrated = true;

    if (hitHazard) {
      _playSound(FerrisSoundCue.urchinZap,
          impact: FerrisSoundImpact.interactive);
    } else if (beatHighScore) {
      _playSound(FerrisSoundCue.tideSurge);
    } else if (caughtCount > 0) {
      _playSound(
          rawScoreDelta >= 28
              ? FerrisSoundCue.pearlChime
              : FerrisSoundCue.bubblePop,
          impact: FerrisSoundImpact.interactive);
    }

    if (combo == 10 || combo == 20 || beatHighScore) {
      _triggerMascotCelebration(FerrisSecretMode.crabRave);
    }

    final bool crossedComboFever = !comboBroken &&
        prevCombo < FerrisArcadeConstants.feverComboThreshold &&
        combo >= FerrisArcadeConstants.feverComboThreshold;
    final bool logFever = feverActivated || crossedComboFever;
    int catchMilestoneSparks = 0;
    Map<String, Object?>? updatedPocket;
    if (caughtCount > 0 || starfishCaughtDelta > 0 || logFever) {
      updatedPocket = Map<String, Object?>.from(_currentState.pocketRpgState);
      if (caughtCount > 0) {
        final int prevCaught = safeJsonInt(
          updatedPocket[FerrisLogbookConstants.keyArcadeTotalTokensCaught],
          0,
        );
        final int nextCaught = prevCaught + caughtCount;
        updatedPocket[FerrisLogbookConstants.keyArcadeTotalTokensCaught] =
            nextCaught;
        if (!hitHazard) {
          catchMilestoneSparks =
              (nextCaught ~/ FerrisArcadeConstants.catchesPerBonusSpark) -
                  (prevCaught ~/ FerrisArcadeConstants.catchesPerBonusSpark);
        }
      }
      if (starfishCaughtDelta > 0) {
        final int prevStars = safeJsonInt(
          updatedPocket[FerrisLogbookConstants.keyArcadeStarfishCaught],
          0,
        );
        updatedPocket[FerrisLogbookConstants.keyArcadeStarfishCaught] =
            prevStars + starfishCaughtDelta;
      }
      if (logFever) {
        final int prevFevers = safeJsonInt(
          updatedPocket[FerrisLogbookConstants.keyArcadeFeverModesCount],
          0,
        );
        updatedPocket[FerrisLogbookConstants.keyArcadeFeverModesCount] =
            prevFevers + 1;
      }
    }

    final int earnedSparks =
        (!hitHazard ? math.max(0, starfishCaughtDelta) : 0) +
            math.max(0, catchMilestoneSparks);

    final double safeCatcherX =
        liveCatcherX.isFinite ? liveCatcherX : _currentState.catcherX;
    final int nextPearlsCaughtThisRun =
        _currentState.arcadePearlsCaughtThisRun +
            (!hitHazard && caughtCount > 0 ? caughtCount : 0);
    _currentState = _currentState.copyWith(
      catcherX: safeCatcherX.clamp(0.08, 0.92),
      arcadeRunStartBest: runStartBest,
      arcadePearlsCaughtThisRun: nextPearlsCaughtThisRun,
      pocketRpgState: updatedPocket ?? _currentState.pocketRpgState,
    );
    _awardRewards(
      source: FerrisXpSource.arcadeRun,
      tokensDelta: math.max(0, scaledTokens),
      sparksDelta: earnedSparks,
      xpDelta: (xpDelta * (combo >= 10 ? 1.5 : 1.0)).round(),
      happinessDelta: happinessDelta,
      fallingItemsOverride: liveItems,
      catcherScoreOverride: nextScore,
      catcherComboOverride: combo,
      highScoreCatcherOverride: nextHigh,
      statusMessage: beatHighScore
          ? 'NEW HIGH SCORE: $nextHigh!'
          : (hitHazard ? 'Urchin sting! Combo reset.' : null),
      persistImmediately:
          beatHighScore || combo % 5 == 0 || starfishCaughtDelta > 0,
    );
    if (caughtCount > 0) {
      recordQuestProgress(
        DailyQuestCategory.arcade,
        caughtCount,
        eventKind: DailyQuestEventKind.arcadePearlsCaught,
      );
    }
    if (nextScore > 0) {
      recordQuestProgress(
        DailyQuestCategory.arcade,
        nextScore,
        eventKind: DailyQuestEventKind.arcadeScoreReached,
      );
    }
    if (combo > 0) {
      recordQuestProgress(
        DailyQuestCategory.arcade,
        combo,
        eventKind: DailyQuestEventKind.arcadeComboReached,
      );
    }
  }

  /// Persists newly reached Arcade wave milestones into game state and awards
  /// first-time milestone Sparks once per account (eliminating reload exploits).
  void awardArcadeRunEndMilestones(ArcadeRunPayout payout) {
    if (payout.newMilestones.isEmpty && payout.sparksAwarded <= 0) {
      return;
    }
    final Set<int> merged = <int>{
      ..._currentState.achievedArcadeMilestones,
      ...payout.newMilestones,
    };
    final List<int> sorted = merged.toList()..sort();
    final Map<String, Object?> updatedPocket =
        Map<String, Object?>.from(_currentState.pocketRpgState)
          ..[FerrisArcadeConstants.jsonKeyAchievedMilestones] = sorted;
    _currentState = _currentState.copyWith(pocketRpgState: updatedPocket);
    if (payout.sparksAwarded > 0) {
      _awardRewards(
        source: FerrisXpSource.arcadeRun,
        sparksDelta: payout.sparksAwarded,
        statusMessage:
            'Wave Milestone Reached! Wave ${payout.finalWave} (+${payout.sparksAwarded} Sparks)!',
        persistImmediately: true,
      );
    } else if (!_isInitializing) {
      _storage.writeAutosave(_currentState);
    }
  }

  /// Awards bonus Shells, score, and Sparks for defeating an Arcade Wave Mini-Boss.
  void awardArcadeBossDefeat({
    required int waveNumber,
    required int shellsBonus,
    required int sparksBonus,
  }) {
    final int nextScore = _currentState.catcherScore + shellsBonus;
    final int nextHigh = math.max(_currentState.highScoreCatcher, nextScore);
    _playSound(FerrisSoundCue.pocketEvolutionFanfare,
        impact: FerrisSoundImpact.celebration);
    _triggerMascotCelebration(FerrisSecretMode.crabRave);
    _awardRewards(
      source: FerrisXpSource.arcadeRun,
      tokensDelta: math.max(0, shellsBonus),
      sparksDelta: math.max(0, sparksBonus),
      xpDelta: 45,
      happinessDelta: 0.12,
      catcherScoreOverride: nextScore,
      highScoreCatcherOverride: nextHigh,
      statusMessage:
          'Abyssal Urchin King defeated (Wave $waveNumber)! +$shellsBonus Shells & +$sparksBonus Sparks!',
      persistImmediately: true,
    );
    recordQuestProgress(
      DailyQuestCategory.arcade,
      nextScore,
      eventKind: DailyQuestEventKind.arcadeScoreReached,
    );
  }

  /// Dedicated Pocket Crabs Battle reward & Shell Mart transaction handler
  /// so battle victories and shop purchases never corrupt Arcade state.
  void awardPocketBattleOutcome({
    required int pearlsDelta,
    int sparksDelta = 0,
    required int xpDelta,
    required double happinessDelta,
    String? statusMessage,
    FerrisHatVariant? unlockHat,
    bool isBattleVictory = true,
    bool isWildCapture = false,
  }) {
    final int scaledShells = pearlsDelta > 0
        ? (pearlsDelta * _currentState.pocketWildShellsMultiplier).round()
        : pearlsDelta;
    if (unlockHat != null && !_currentState.unlockedHats.contains(unlockHat)) {
      _currentState = _currentState.copyWith(
        unlockedHats: <FerrisHatVariant>{
          ..._currentState.unlockedHats,
          unlockHat,
        },
      );
    }
    if (scaledShells > 0) {
      _playSound(
        scaledShells >= 28
            ? FerrisSoundCue.pearlChime
            : FerrisSoundCue.bubblePop,
        impact: FerrisSoundImpact.interactive,
      );
    }
    _awardRewards(
      source: FerrisXpSource.trainerWin,
      tokensDelta: scaledShells,
      sparksDelta: sparksDelta,
      xpDelta: xpDelta,
      happinessDelta: happinessDelta,
      statusMessage: statusMessage,
      persistImmediately: true,
    );
    if (isBattleVictory && xpDelta > 0) {
      recordQuestProgress(
        DailyQuestCategory.pocket,
        1,
        eventKind: DailyQuestEventKind.pocketBattleWon,
      );
    }
    final bool isRecaughtWild = !isWildCapture &&
        statusMessage != null &&
        statusMessage.startsWith(_recaughtWildStatusPrefix);
    if (isWildCapture || isRecaughtWild) {
      recordPocketWildCapture();
    }
  }

  /// Records a Pocket Crabs wild capture toward the `Wild Crab Capture` daily
  /// quest even when the player's 12/12 Crabdex is already complete.
  void recordPocketWildCapture({int count = 1}) {
    if (count <= 0) return;
    recordQuestProgress(
      DailyQuestCategory.pocket,
      count,
      eventKind: DailyQuestEventKind.pocketWildCaught,
    );
  }

  /// Persists the player's Pocket Crabs RPG progression across tab switches,
  /// overlay minimize/resume, and disk session slots without clobbering
  /// non-Battle metadata (Daily Quests, Logbook, Arcade milestones, Tide Runs).
  void savePocketRpgState(
    Map<String, Object?> snapshot, {
    int wildCapturesDelta = 0,
  }) {
    final List<Object?> prevRoster = _currentState
            .pocketRpgState[FerrisLogbookConstants.keyCaughtRoster] is List
        ? _currentState.pocketRpgState[FerrisLogbookConstants.keyCaughtRoster]!
            as List
        : const <Object?>[];
    final int prevTotalCaptures = safeJsonInt(
      _currentState.pocketRpgState[FerrisLogbookConstants.keyTotalWildCaptures],
      prevRoster.length,
    );
    final Map<String, Object?> sanitized = sanitizeJsonEncodableMap(snapshot);
    final Map<String, Object?> merged = <String, Object?>{
      ..._currentState.pocketRpgState,
      ...sanitized,
    };
    final List<Object?> nextRoster =
        merged[FerrisLogbookConstants.keyCaughtRoster] is List
            ? merged[FerrisLogbookConstants.keyCaughtRoster]! as List
            : const <Object?>[];
    final int nextTotalCaptures = safeJsonInt(
      merged[FerrisLogbookConstants.keyTotalWildCaptures],
      nextRoster.length,
    );
    _currentState = _currentState.copyWith(pocketRpgState: merged);
    final int rosterDelta = math.max(0, nextRoster.length - prevRoster.length);
    final int counterDelta = math.max(0, nextTotalCaptures - prevTotalCaptures);
    final int effectiveCaptureDelta = math.max(
      wildCapturesDelta,
      math.max(rosterDelta, counterDelta),
    );
    if (effectiveCaptureDelta > 0) {
      recordPocketWildCapture(count: effectiveCaptureDelta);
    }
    _storage.writeAutosave(_currentState);
  }

  /// Persists the active Reef Tide Run state and best score to session storage
  /// so Tide Runs survive tab switches, minimize-to-chat, and app restarts.
  void saveActiveTideRunState(TideRunState? tideRun, {int? bestScore}) {
    final Map<String, Object?> updatedPocket =
        Map<String, Object?>.from(_currentState.pocketRpgState);
    if (tideRun != null) {
      updatedPocket[FerrisGameState.jsonKeyActiveTideRun] = tideRun.toJson();
    } else {
      updatedPocket.remove(FerrisGameState.jsonKeyActiveTideRun);
    }
    if (bestScore != null && bestScore > 0) {
      final int existingBest = safeJsonInt(
        updatedPocket[FerrisGameState.jsonKeyTideRunBestScore],
        0,
      );
      if (bestScore > existingBest) {
        updatedPocket[FerrisGameState.jsonKeyTideRunBestScore] = bestScore;
      }
    }
    _currentState = _currentState.copyWith(pocketRpgState: updatedPocket);
    if (!_isInitializing) {
      _storage.writeAutosave(_currentState);
    }
  }

  /// Restores any persisted active [TideRunState] from [FerrisGameState.pocketRpgState].
  TideRunState? restoreActiveTideRunState() {
    final Object? raw =
        _currentState.pocketRpgState[FerrisGameState.jsonKeyActiveTideRun];
    if (raw is Map) {
      return TideRunState.tryFromJson(raw.cast<String, Object?>());
    }
    return null;
  }

  /// Returns the persisted personal best Tide Run score.
  int get persistedTideRunBestScore => safeJsonInt(
        _currentState.pocketRpgState[FerrisGameState.jsonKeyTideRunBestScore],
        0,
        min: 0,
      );

  void resetArcadeCatcherRun() {
    _arcadeRunStartBest = _currentState.highScoreCatcher;
    _arcadeBestCelebrated = false;
    final int maxLivesWithBonus = _currentState.arcadeMaxLivesWithResearch;
    _currentState = _currentState.copyWith(
      catcherX: FerrisGameConstants.catcherInitialX,
      catcherScore: 0,
      catcherCombo: 0,
      fallingItems: const <FallingArcadeItem>[],
      arcadeLives: maxLivesWithBonus,
      arcadeMissedPearls: 0,
      arcadePearlsCaughtThisRun: 0,
      arcadeIsGameOver: false,
      arcadeRunStartBest: _currentState.highScoreCatcher,
      statusTickerMessage:
          'Fresh arcade run! Beat ${_currentState.highScoreCatcher}.',
    );
    _playSound(FerrisSoundCue.bubblePop);
    if (!_isInitializing) {
      _storage.writeAutosave(_currentState);
    }
  }

  void updateArcadeRunVitalState({
    required int lives,
    required int missedPearls,
    required bool isGameOver,
    List<FallingArcadeItem>? liveItems,
  }) {
    final bool justGameOver = !_currentState.arcadeIsGameOver && isGameOver;
    final int maxLivesWithBonus = _currentState.arcadeMaxLivesWithResearch;
    final int clampedLives = lives.clamp(0, maxLivesWithBonus);
    final int clampedMissed = math.max(0, missedPearls);
    final bool vitalsChanged = clampedLives != _currentState.arcadeLives ||
        clampedMissed != _currentState.arcadeMissedPearls ||
        isGameOver != _currentState.arcadeIsGameOver;
    _currentState = _currentState.copyWith(
      arcadeLives: clampedLives,
      arcadeMissedPearls: clampedMissed,
      arcadeIsGameOver: isGameOver,
      fallingItems: liveItems ?? _currentState.fallingItems,
    );
    if (justGameOver) {
      _checkAndAwardArcadeGameOverRewards();
    } else if (vitalsChanged && !_isInitializing) {
      _storage.writeAutosave(_currentState);
    }
  }

  void _checkAndAwardArcadeGameOverRewards() {
    _awardRewards(
      source: FerrisXpSource.arcadeRun,
      persistImmediately: true,
    );
  }

  void setCatcherPosition(double normalizedX) {
    if (!normalizedX.isFinite) return;
    _currentState = _currentState.copyWith(
      catcherX: normalizedX.clamp(0.08, 0.92),
    );
  }

  void nudgeCatcher(double deltaX) {
    if (!deltaX.isFinite) return;
    setCatcherPosition(_currentState.catcherX + deltaX);
  }

  int _resolveCosmeticUnlockTokens({
    required int unlockLevel,
    required bool isAlreadyUnlocked,
    bool isLevelGatedOnly = true,
    int? altThreshold,
    int? altCount,
  }) {
    if (isAlreadyUnlocked || _currentState.level >= unlockLevel) {
      return _currentState.computeTokens;
    }
    if (altThreshold != null && altCount != null && altCount >= altThreshold) {
      return _currentState.computeTokens;
    }
    if (isLevelGatedOnly &&
        _currentState.computeTokens >=
            FerrisGameConstants.cosmeticTokenUnlockCost) {
      return _currentState.computeTokens -
          FerrisGameConstants.cosmeticTokenUnlockCost;
    }
    return -1;
  }

  void _updateCosmeticLoadoutAndSave({
    required int tokens,
    required FerrisCosmeticLoadout loadout,
    required FerrisSecretMode celebration,
    Set<FerrisHatVariant>? unlockedHats,
    Set<FerrisHairVariant>? unlockedHair,
    Set<FerrisAccessoryVariant>? unlockedAccessories,
    Set<FerrisShellColorVariant>? unlockedShellColors,
    String? statusMessage,
  }) {
    _currentState = _currentState.copyWith(
      computeTokens: tokens,
      unlockedHats: unlockedHats ?? _currentState.unlockedHats,
      unlockedHair: unlockedHair ?? _currentState.unlockedHair,
      unlockedAccessories:
          unlockedAccessories ?? _currentState.unlockedAccessories,
      unlockedShellColors:
          unlockedShellColors ?? _currentState.unlockedShellColors,
      equippedCosmetics: loadout,
      statusTickerMessage: statusMessage ?? _currentState.statusTickerMessage,
    );
    _syncCosmeticsToMainMascot(loadout);
    _triggerMascotCelebration(celebration);
    _storage.writeAutosave(_currentState);
  }

  void selectOrUnlockHat(FerrisHatVariant hat) {
    final unlocked = Set<FerrisHatVariant>.from(_currentState.unlockedHats);
    final bool wasUnlocked =
        unlocked.contains(hat) || _currentState.level >= hat.unlockLevel;
    final tokens = _resolveCosmeticUnlockTokens(
      unlockLevel: hat.unlockLevel,
      isAlreadyUnlocked: unlocked.contains(hat),
      isLevelGatedOnly: true,
    );
    if (tokens < 0) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Reach Lv.${hat.unlockLevel} or spend ${FerrisGameConstants.cosmeticTokenUnlockCost} Shells to unlock!',
      );
      return;
    }
    unlocked.add(hat);
    _updateCosmeticLoadoutAndSave(
      tokens: tokens,
      unlockedHats: unlocked,
      loadout: _currentState.equippedCosmetics.copyWith(hat: hat),
      celebration: FerrisSecretMode.supernovaOrb,
      statusMessage: !wasUnlocked
          ? 'Unlocked ${hat.displayName} (-${FerrisGameConstants.cosmeticTokenUnlockCost} Shells)!'
          : null,
    );
  }

  void selectOrUnlockHair(FerrisHairVariant hair) {
    final unlocked = Set<FerrisHairVariant>.from(_currentState.unlockedHair);
    final bool wasUnlocked =
        unlocked.contains(hair) || _currentState.level >= hair.unlockLevel;
    final tokens = _resolveCosmeticUnlockTokens(
      unlockLevel: hair.unlockLevel,
      isAlreadyUnlocked: unlocked.contains(hair),
      isLevelGatedOnly: true,
    );
    if (tokens < 0) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Reach Lv.${hair.unlockLevel} or spend ${FerrisGameConstants.cosmeticTokenUnlockCost} Shells to unlock!',
      );
      return;
    }
    unlocked.add(hair);
    _updateCosmeticLoadoutAndSave(
      tokens: tokens,
      unlockedHair: unlocked,
      loadout: _currentState.equippedCosmetics.copyWith(hair: hair),
      celebration: FerrisSecretMode.slinkyCascade,
      statusMessage: !wasUnlocked
          ? 'Unlocked ${hair.displayName} (-${FerrisGameConstants.cosmeticTokenUnlockCost} Shells)!'
          : null,
    );
  }

  void selectOrUnlockAccessory(FerrisAccessoryVariant accessory) {
    final unlocked =
        Set<FerrisAccessoryVariant>.from(_currentState.unlockedAccessories);
    final bool wasUnlocked = unlocked.contains(accessory) ||
        _currentState.level >= accessory.unlockLevel;
    final tokens = _resolveCosmeticUnlockTokens(
      unlockLevel: accessory.unlockLevel,
      isAlreadyUnlocked: unlocked.contains(accessory),
      isLevelGatedOnly: true,
    );
    if (tokens < 0) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Reach Lv.${accessory.unlockLevel} or spend ${FerrisGameConstants.cosmeticTokenUnlockCost} Shells to unlock!',
      );
      return;
    }
    unlocked.add(accessory);
    _updateCosmeticLoadoutAndSave(
      tokens: tokens,
      unlockedAccessories: unlocked,
      loadout: _currentState.equippedCosmetics.copyWith(accessory: accessory),
      celebration: FerrisSecretMode.crabRave,
      statusMessage: !wasUnlocked
          ? 'Unlocked ${accessory.displayName} (-${FerrisGameConstants.cosmeticTokenUnlockCost} Shells)!'
          : null,
    );
  }

  void selectOrUnlockShellColor(FerrisShellColorVariant shellColor) {
    final unlocked =
        Set<FerrisShellColorVariant>.from(_currentState.unlockedShellColors);
    final tokens = _resolveCosmeticUnlockTokens(
      unlockLevel: shellColor.unlockLevel,
      isAlreadyUnlocked: unlocked.contains(shellColor),
      isLevelGatedOnly: false,
      altThreshold: shellColor.petUnlockThreshold,
      altCount: _currentState.petInteractionsCount,
    );
    if (tokens < 0) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Reach Lv.${shellColor.unlockLevel} or ${shellColor.petUnlockThreshold} Cozy Den care actions to unlock ${shellColor.shortLabel}!',
      );
      return;
    }
    unlocked.add(shellColor);
    _updateCosmeticLoadoutAndSave(
      tokens: tokens,
      unlockedShellColors: unlocked,
      loadout: _currentState.equippedCosmetics.copyWith(shellColor: shellColor),
      celebration: FerrisSecretMode.supernovaOrb,
    );
  }

  /// Resets Ferris's hat, hair, accessory, and shell tint back to pure unadorned crab.
  void resetCosmeticsToNothing() {
    final FerrisCompanionPose preservedPose =
        _currentState.equippedCosmetics.activePose == FerrisCompanionPose.still
            ? FerrisCompanionPose.still
            : FerrisCompanionPose.chill;
    final FerrisCosmeticLoadout resetLoadout = FerrisCosmeticLoadout(
      hat: FerrisHatVariant.none,
      hair: FerrisHairVariant.none,
      accessory: FerrisAccessoryVariant.none,
      shellColor: FerrisShellColorVariant.classicRust,
      activePose: preservedPose,
    );
    _currentState = _currentState.copyWith(
      equippedCosmetics: resetLoadout,
      statusTickerMessage: 'Returned Ferris to classic unadorned look!',
    );
    _syncCosmeticsToMainMascot(resetLoadout);
    _storage.writeAutosave(_currentState);
  }

  /// Toggles Ferris between still ('No Dancing') and chill idle pose.
  void toggleNoDancing() {
    final bool isCurrentlyStill =
        _currentState.equippedCosmetics.activePose == FerrisCompanionPose.still;
    final FerrisCompanionPose nextPose = isCurrentlyStill
        ? FerrisCompanionPose.chill
        : FerrisCompanionPose.still;
    final FerrisCosmeticLoadout nextLoadout =
        _currentState.equippedCosmetics.copyWith(activePose: nextPose);
    _currentState = _currentState.copyWith(
      equippedCosmetics: nextLoadout,
      statusTickerMessage: nextPose == FerrisCompanionPose.still
          ? 'No Dancing enabled — Ferris is staying calm and still.'
          : 'Dance preview re-enabled!',
    );
    _syncCosmeticsToMainMascot(nextLoadout);
    _storage.writeAutosave(_currentState);
  }

  FerrisSaveSlotSummary saveSessionSlot(String customName) {
    final String hatLabel =
        _currentState.equippedCosmetics.hat == FerrisHatVariant.none
            ? 'Classic'
            : _currentState.equippedCosmetics.hat.displayName;
    final String cleanName = customName.trim().isEmpty
        ? 'Level ${_currentState.level} Reef ($hatLabel)'
        : customName.trim();
    final String slotId =
        'slot_${DateTime.now().millisecondsSinceEpoch}_${cleanName.toLowerCase().replaceAll(RegExp(r'[^a-z0-9]'), '_')}';
    final summary = _storage.saveNamedSlot(
      slotId: slotId,
      displayName: cleanName,
      gameState: _currentState,
    );
    _storage.writeAutosave(_currentState);
    _currentState = _currentState.copyWith(
      savedSessions: _storage.listSavedSlots(),
      statusTickerMessage: 'Saved slot "$cleanName"!',
    );
    return summary;
  }

  void loadSessionSlot(FerrisSaveSlotSummary slot) {
    _hydrationSupersededByExplicitReset = true;
    _isDiskHydrationComplete = true;
    _hasDeferredAutosave = false;
    final restored = _currentState.applyPersistentJson(slot.stateSnapshot);
    _suppressGridPlacementTracking = true;
    try {
      _currentState = restored.copyWith(
        savedSessions: _storage.listSavedSlots(),
        statusTickerMessage:
            'Loaded slot "${slot.displayName}" (Level ${restored.level})!',
      );
    } finally {
      _suppressGridPlacementTracking = false;
    }
    _syncCosmeticsToMainMascot(_currentState.equippedCosmetics);
    _storage.writeAutosave(_currentState);
  }

  void deleteSessionSlot(String slotId) {
    _storage.deleteSlot(slotId);
    _currentState = _currentState.copyWith(
      savedSessions: _storage.listSavedSlots(),
      statusTickerMessage: 'Deleted saved slot.',
    );
  }
}
