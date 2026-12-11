part of 'ferris_pocket_battle_view.dart';

/// Extension methods on [_FerrisPocketBattleViewState] for delegated progression & pacing (`L156.E.4`).
extension _PocketBattleAnimatorExt on _FerrisPocketBattleViewState {
  Widget _buildLcdWithOverlays(bool isLandscape) {
    final Widget baseScreen = _buildRecessedLcdScreen(isLandscape);
    final double overlayBottom =
        _mode == PocketBattleScreenMode.battle ? 124.0 : 44.0;
    return Stack(
      children: <Widget>[
        baseScreen,
        if (_activeLevelUp != null)
          Positioned(
            top: 48.0,
            left: 8.0,
            right: 8.0,
            bottom: overlayBottom,
            child: PocketLevelUpDialog(
              key: ValueKey<PocketLevelUpStats>(_activeLevelUp!),
              stats: _activeLevelUp!,
              onDismiss: _dismissLevelUp,
            ),
          ),
        if (_activeEvolution != null)
          Positioned(
            top: 48.0,
            left: 8.0,
            right: 8.0,
            bottom: overlayBottom,
            child: PocketEvolutionScene(
              key: ValueKey<PocketEvolutionEvent>(_activeEvolution!),
              event: _activeEvolution!,
              onDismiss: _dismissEvolution,
            ),
          ),
      ],
    );
  }

  void _gainCreatureXp(
    MultiverseFerrisId id,
    int rawXp, {
    bool isLead = true,
    bool healOnLevelUp = true,
  }) {
    final int mult =
        _unlockedSpecs.contains(PocketSpecNodeId.fieldMagnetPod) ? 2 : 1;
    int xpPool = (_creatureXp[id] ?? 0) + rawXp * mult;
    final int oldLv = _levelFor(id);
    int curLv = oldLv;
    final int oldStage = _stageFor(id);
    final int oldMaxHp = _maxHpFor(id);
    final int oldAtk = id.atkAt(oldLv, oldStage);
    final int oldDef = id.defAt(oldLv, oldStage);
    final int oldSpd = id.spdAt(oldLv, oldStage);

    while (xpPool >= id.xpForNextLevel(curLv) &&
        curLv < PocketBattleAnimationConstants.maxCreatureLevel) {
      xpPool -= id.xpForNextLevel(curLv);
      curLv++;
    }
    _creatureXp[id] = xpPool;

    if (curLv > oldLv) {
      _creatureLevels[id] = curLv;

      int targetStage = oldStage;
      if (curLv >= PocketBattleAnimationConstants.stage3EvolutionLevel ||
          curLv >= id.evolveLv3) {
        targetStage = 3;
      } else if (curLv >= PocketBattleAnimationConstants.stage2EvolutionLevel ||
          curLv >= id.evolveLv2) {
        targetStage = math.max(oldStage, 2);
      }

      if (targetStage > oldStage) {
        _evolutionStages[id] = targetStage;
        _specPoints += 1;
        if (healOnLevelUp) {
          _partyHp[id] = _maxHpFor(id);
        }
        if (isLead) {
          _combatPopupText = '* EVOLVED -> ${id.stageNameFor(targetStage)}!';
        }
        _pendingEvolutions.add(PocketEvolutionEvent(
          species: id,
          oldStage: oldStage,
          newStage: targetStage,
        ));
      } else if (healOnLevelUp) {
        _partyHp[id] = math.min(
          _maxHpFor(id),
          _currentHpFor(id) + PocketBattleAnimationConstants.baseLevelUpHpBoost,
        );
      }

      final int newMaxHp = _maxHpFor(id);
      final int newAtk = id.atkAt(curLv, targetStage);
      final int newDef = id.defAt(curLv, targetStage);
      final int newSpd = id.spdAt(curLv, targetStage);

      _pendingLevelUps.add(PocketLevelUpStats(
        species: id,
        oldLevel: oldLv,
        newLevel: curLv,
        hpDelta: math.max(1, newMaxHp - oldMaxHp),
        atkDelta: math.max(1, newAtk - oldAtk),
        defDelta: math.max(1, newDef - oldDef),
        spdDelta: math.max(1, newSpd - oldSpd),
      ));

      _presentNextPendingOverlay();
    }
  }

  void _awardPartyXp(int leadXp, {bool healOnLevelUp = true}) {
    final MultiverseFerrisId lead = _leadFerris;
    _gainCreatureXp(lead, leadXp, isLead: true, healOnLevelUp: healOnLevelUp);
    final int shareXp =
        math.max(PocketBattleAnimationConstants.minXpShare, leadXp ~/ 2);
    for (final member in _activeParty) {
      if (member != lead && _currentHpFor(member) > 0) {
        _gainCreatureXp(
          member,
          shareXp,
          isLead: false,
          healOnLevelUp: healOnLevelUp,
        );
      }
    }
  }

  void _evolveSpecies(MultiverseFerrisId species) {
    if (!_caughtRoster.contains(species)) {
      _mutate(() {
        _combatPopupText = '! LOCKED!';
        _battleLog = 'CATCH ${species.displayName} BEFORE EVOLVING IN CRABDEX!';
      });
      return;
    }
    final int currentStage = _stageFor(species);
    if (currentStage >= 3) return;
    final int nextStage = currentStage + 1;
    final int requiredLv = nextStage == 2
        ? math.min(
            species.evolveLv2,
            PocketBattleAnimationConstants.stage2EvolutionLevel,
          )
        : math.min(
            species.evolveLv3,
            PocketBattleAnimationConstants.stage3EvolutionLevel,
          );
    final int currentLv = _levelFor(species);
    if (!_isTestEnv && currentLv < requiredLv) {
      _mutate(() {
        _combatPopupText = 'NEED LV.$requiredLv!';
        _battleLog =
            'NEED LV.$requiredLv TO EVOLVE ${species.stageNameFor(currentStage)} (CURRENT LV.$currentLv)!';
      });
      return;
    }
    _mutate(() {
      _evolutionStages[species] = nextStage;
      _partyHp[species] = _maxHpFor(species);
      final String oldName = species.stageNameFor(currentStage);
      final String newName = species.stageNameFor(nextStage);
      _combatPopupText = '* EVOLVED: $newName!';
      _battleLog =
          'WHAT?! $oldName EVOLVED INTO $newName (STAGE $nextStage/3)!';
      _pendingEvolutions.add(PocketEvolutionEvent(
        species: species,
        oldStage: currentStage,
        newStage: nextStage,
      ));
    });
    _presentNextPendingOverlay();
  }

  void _presentNextPendingOverlay() {
    if (_activeLevelUp != null || _activeEvolution != null) return;
    if (_pendingLevelUps.isNotEmpty) {
      _mutate(() {
        _activeLevelUp = _pendingLevelUps.removeAt(0);
      });
      _playCue(FerrisSoundCue.pocketHealChime);
    } else if (_pendingEvolutions.isNotEmpty) {
      _mutate(() {
        _activeEvolution = _pendingEvolutions.removeAt(0);
      });
      _playCue(FerrisSoundCue.pocketEvolutionFanfare);
    }
  }

  void _dismissLevelUp() {
    _mutate(() {
      _activeLevelUp = null;
      _combatFloaters.clear();
    });
    _presentNextPendingOverlay();
  }

  void _dismissEvolution() {
    _mutate(() {
      _activeEvolution = null;
    });
    _presentNextPendingOverlay();
  }

  void _triggerAttackFxPulse() {
    if (_isTestEnv) {
      _attackFxProgress = 0.0;
      return;
    }
    _attackFxController.forward(from: 0.0);
  }

  void _scheduleEnemyCounterTurn() {
    _turnPhase = PocketBattleTurnPhase.turnPause;
    _screenShakeIntensity = 0.0;
    _turnSequenceTimer?.cancel();
    final Duration delay =
        _isTestEnv ? Duration.zero : PocketBattleAnimationConstants.turnDelay;
    _turnSequenceTimer = Timer(delay, () {
      if (!mounted) return;
      _executeEnemyCounterTurn();
    });
  }

  void _schedulePlayerFollowUpTurn(int moveIdx) {
    _turnPhase = PocketBattleTurnPhase.turnPause;
    _screenShakeIntensity = 0.0;
    _turnSequenceTimer?.cancel();
    final Duration delay =
        _isTestEnv ? Duration.zero : PocketBattleAnimationConstants.turnDelay;
    _turnSequenceTimer = Timer(delay, () {
      if (!mounted) return;
      _executePlayerMoveBeat(moveIdx, isSecondBeat: true);
    });
  }

  void _handleWildCaughtSuccess() {
    final bool isFirstCatch = !_caughtRoster.contains(_enemySpecies);
    final Object? rawSavedRoster =
        ref.read(ferrisGameProvider).pocketRpgState['caughtRoster'];
    final bool alreadySavedInProvider = rawSavedRoster is List &&
        rawSavedRoster.contains(_enemySpecies.wireName);
    _seenRoster.add(_enemySpecies);
    _caughtRoster.add(_enemySpecies);
    if (_isCurrentWildShiny) {
      _shinyCaughtSpecies.add(_enemySpecies);
    }
    _isCurrentWildShiny = false;
    _creatureLevels[_enemySpecies] =
        math.max(_levelFor(_enemySpecies), _enemyLevel);
    _evolutionStages[_enemySpecies] =
        math.max(_stageFor(_enemySpecies), _enemyEvolutionStage);
    final bool wasAlreadyInParty = _activeParty.contains(_enemySpecies);
    final bool joinedParty =
        _activeParty.length < PocketBattleConstants.maxActivePartySize &&
            !wasAlreadyInParty;
    if (joinedParty) {
      _activeParty.add(_enemySpecies);
    }
    if (!wasAlreadyInParty) {
      _partyHp[_enemySpecies] = _maxHpFor(_enemySpecies);
    }
    final int bucksDelta = isFirstCatch ? 60 : 0;
    final int rewardShells = isFirstCatch ? 50 : 0;
    final int sparksDelta = isFirstCatch ? 3 : 0;
    final int xpDelta = isFirstCatch ? 45 : 0;

    _shellBucks += bucksDelta;
    if (xpDelta > 0) {
      _awardPartyXp(xpDelta, healOnLevelUp: false);
    }
    _enemyHp = 0;
    _inMoveMenu = false;
    _cursorIndex = 0;
    _awaitingNextMoveChoice = true;
    _combatPopupText = isFirstCatch
        ? '[POD] GOTCHA! +$rewardShells Shells & +$xpDelta XP!'
        : '[POD] RE-CAUGHT! (0 Shells / 0 XP)';
    _battleLog = joinedParty
        ? 'GOTCHA! ${_enemySpecies.displayName} JOINED PARTY${isFirstCatch ? " (+$xpDelta FERRIS XP)" : ""}!'
        : 'GOTCHA! ${_enemySpecies.displayName} SENT TO PC BOX${isFirstCatch ? " (+$xpDelta FERRIS XP)" : ""}!';
    ref.read(ferrisGameProvider.notifier).awardPocketBattleOutcome(
          pearlsDelta: rewardShells,
          sparksDelta: sparksDelta,
          xpDelta: xpDelta,
          happinessDelta: isFirstCatch ? 0.08 : 0.02,
          statusMessage: isFirstCatch
              ? 'Caught ${_enemySpecies.displayName} in Pocket Crabs! (+$rewardShells Shells, +$xpDelta XP)'
              : 'Re-caught ${_enemySpecies.displayName} in Pocket Crabs! (Registered in Dex)',
        );
    // Ensure every wild capture (including repeat catches for 12/12 Crabdex players)
    // progresses the daily wild-catch quest even when caughtRoster.length does not grow.
    if (!isFirstCatch || alreadySavedInProvider) {
      ref.read(ferrisGameProvider.notifier).recordQuestProgress(
            DailyQuestCategory.pocket,
            1,
            eventKind: DailyQuestEventKind.pocketWildCaught,
          );
    }
    _turnSequenceTimer?.cancel();
    _turnSequenceTimer = null;
    _turnPhase = PocketBattleTurnPhase.idle;
    _isPodWobbling = false;
    _podCaptureActive = false;
    _isCombatEngaged = false;
    _attackFxProgress = 0.0;
    _attackFxController.reset();
    _combatFloaters.add(PocketCombatFloater(
      text: '★ GOTCHA! ★',
      color: const Color(0xFFFACC15),
      isPlayerTarget: false,
      scale: 1.35,
    ));
    _playCue(FerrisSoundCue.pocketPodGotcha);
  }

  void _handleWildCaughtEscape() {
    _isPodWobbling = false;
    _podCaptureActive = false;
    _lastPlayerBeatSummary = '${_enemySpecies.displayName} BROKE FREE!';
    _lastEnemyBeatSummary = null;
    _combatPopupText = '! POD BROKE FREE!';
    _battleLog = '${_enemySpecies.displayName} BROKE FREE! WEAKEN IT FIRST!';
    _combatFloaters.add(PocketCombatFloater(
      text: '! BROKE FREE !',
      color: const Color(0xFFDC2626),
      isPlayerTarget: false,
    ));
    _playCue(FerrisSoundCue.pocketErrorThud);
    _turnPhase = PocketBattleTurnPhase.turnPause;
    _executeEnemyCounterTurn();
  }
}
