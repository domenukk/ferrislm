part of 'ferris_pocket_battle_view.dart';

extension _FerrisPocketBattleEnemyTurnExt on _FerrisPocketBattleViewState {
  void _syncEnemyHpToTrainerParty() {
    if (!_isWildEncounter &&
        _trainerCrabIndex >= 0 &&
        _trainerCrabIndex < _trainerPartyHp.length) {
      _trainerPartyHp[_trainerCrabIndex] = _enemyHp;
    }
  }

  void _handleEnemyDefeated() {
    _turnSequenceTimer?.cancel();
    _turnSequenceTimer = null;
    _pendingSecondBeatPlayerMoveIdx = null;
    _turnPhase = PocketBattleTurnPhase.idle;
    _attackFxProgress = 0.0;
    _attackFxController.reset();
    _isCombatEngaged = false;
    final int xpEarned = PocketCombatCalculator.calculateXpEarned(
      baseXpYield: _enemySpecies.baseXpYield,
      enemyLevel: _enemyLevel,
      includeLateGameScaling: true,
    );
    _awardPartyXp(xpEarned);
    if (_activeRouteRival != null) {
      _handleRouteRivalDefeated(_activeRouteRival!, xpEarned);
    } else if (!_isWildEncounter) {
      _handleTrainerEnemyDefeated(xpEarned);
    } else {
      _handleWildEnemyDefeated(xpEarned);
    }
  }

  void _handleRouteRivalDefeated(OverworldRouteRival rival, int xpEarned) {
    PocketBattleStateRegistry.reset();
    final bool firstWin = !_defeatedRivalIds.contains(rival.id);
    final int rewardBucks = firstWin ? 80 : 30;
    _defeatedRivalIds.add(rival.id);
    _activeRouteRival = null;
    _shellBucks += rewardBucks;
    _inMoveMenu = false;
    _inBagMenu = false;
    _cursorIndex = 0;
    _awaitingNextMoveChoice = true;
    _combatPopupText = 'RIVAL BEAT! +\$$rewardBucks & +$xpEarned XP!';
    _battleLog =
        'DEFEATED ${rival.name}! EARNED \$$rewardBucks & +$xpEarned XP!';
    ref.read(ferrisGameProvider.notifier).awardPocketBattleOutcome(
          pearlsDelta: firstWin ? 45 : 15,
          sparksDelta: firstWin ? 2 : 1,
          xpDelta: 40,
          happinessDelta: 0.06,
          statusMessage: 'Defeated Route Rival ${rival.name} in Pocket Crabs!',
        );
    _playCue(FerrisSoundCue.pocketGymVictory);
  }

  List<RivalTrainerSpec> get _activeBattleTrainerLadder => _isRematchBattle
      ? PocketRematchLeague.rematchTrainers
      : RivalTrainerSpec.allTrainers;

  void _handleTrainerEnemyDefeated(int xpEarned) {
    final List<RivalTrainerSpec> ladder = _activeBattleTrainerLadder;
    final RivalTrainerSpec trainer =
        ladder[_trainerIndex.clamp(0, ladder.length - 1)];
    if (_trainerCrabIndex >= 0 && _trainerCrabIndex < _trainerPartyHp.length) {
      _trainerPartyHp[_trainerCrabIndex] = 0;
    }
    // Scan ALL trainer party slots for any surviving crab before awarding victory!
    int nextAliveIdx = -1;
    if (_trainerPartyHp.isNotEmpty) {
      for (int i = 0;
          i < trainer.roster.length && i < _trainerPartyHp.length;
          i++) {
        if (_trainerPartyHp[i] > 0) {
          nextAliveIdx = i;
          break;
        }
      }
    } else if (_trainerCrabIndex + 1 < trainer.roster.length) {
      nextAliveIdx = _trainerCrabIndex + 1;
    }
    if (nextAliveIdx >= 0) {
      _sendNextTrainerEnemy(trainer, nextAliveIdx, xpEarned);
      return;
    }
    PocketBattleStateRegistry.reset();
    final bool isFirstVictory = !_defeatedTrainerIds.contains(trainer.id);
    final int bucksEarned = isFirstVictory ? trainer.rewardBucks : 0;
    final int pearlsDelta = isFirstVictory ? trainer.rewardBucks : 0;
    final int sparksDelta = isFirstVictory ? 4 : 1;
    final int specPointDelta = isFirstVictory ? 1 : 0;
    final int gymsDefeatedDelta = (isFirstVictory && !_isRematchBattle) ? 1 : 0;

    _shellBucks += bucksEarned;
    _gymsDefeated += gymsDefeatedDelta;
    _specPoints += specPointDelta;
    _defeatedTrainerIds.add(trainer.id);
    _inMoveMenu = false;
    _inBagMenu = false;
    _cursorIndex = 0;
    _awaitingNextMoveChoice = true;
    final String shortName = trainer.name.contains(': ')
        ? trainer.name.split(': ').last
        : trainer.name;
    final String defeatedLabel = shortName == trainer.name
        ? trainer.name
        : '$shortName (${trainer.name})';
    _combatPopupText = isFirstVictory
        ? 'WON +\$${trainer.rewardBucks}, +1 SP & ${trainer.badgeName}!'
        : 'REMATCH WON! (0 SP / 0 Shells)';
    _battleLog = isFirstVictory
        ? 'BEAT $defeatedLabel! EARNED \$${trainer.rewardBucks}, +1 SPEC POINT & ${trainer.badgeName}!'
        : 'REMATCH BEAT $defeatedLabel! (First win rewards already claimed)';
    ref.read(ferrisGameProvider.notifier).awardPocketBattleOutcome(
          pearlsDelta: pearlsDelta,
          sparksDelta: sparksDelta,
          xpDelta: 65,
          happinessDelta: isFirstVictory ? 0.12 : 0.04,
          statusMessage: isFirstVictory
              ? 'Defeated ${trainer.name} in Pocket Crabs! (+${trainer.rewardBucks} Shells, +65 XP)'
              : 'Defeated ${trainer.name} in Pocket Crabs rematch! (+65 XP)',
        );
    _playCue(FerrisSoundCue.pocketGymVictory);
  }

  void _sendNextTrainerEnemy(
    RivalTrainerSpec trainer,
    int nextAliveIdx,
    int xpEarned,
  ) {
    _trainerCrabIndex = nextAliveIdx;
    final MultiverseFerrisId nextEnemy = trainer.roster[_trainerCrabIndex];
    _seenRoster.add(nextEnemy);
    _enemySpecies = nextEnemy;
    _enemyMaxHp = _trainerCrabIndex < _trainerPartyMaxHp.length
        ? _trainerPartyMaxHp[_trainerCrabIndex]
        : nextEnemy.baseHp + _enemyLevel * 6 + (_enemyEvolutionStage - 1) * 18;
    _enemyHp = _trainerCrabIndex < _trainerPartyHp.length
        ? _trainerPartyHp[_trainerCrabIndex].clamp(1, _enemyMaxHp)
        : _enemyMaxHp;
    _isCombatEngaged = true;

    // Reset enemy combat stages and status for incoming enemy crab
    _enemyBattleAtkBuff = 0.0;
    _lastEnemyMoveName = null;
    PocketBattleStateRegistry.enemyStatus = null;
    PocketBattleStateRegistry.enemyFreezeTurns = 0;
    PocketBattleStateRegistry.enemyAtkStage = 0;
    PocketBattleStateRegistry.enemyDefStage = 0;
    PocketBattleStateRegistry.enemySpdStage = 0;
    PocketBattleStateRegistry.enemyMutexGuarded = false;

    // eBPF Tracepoint entry hazard (L154.C.2)
    String hazardText = '';
    if (PocketBattleStateRegistry.enemyTracepointHazard) {
      final int hazardDmg =
          PocketCombatCalculator.calculateTracepointHazardDamage(_enemyMaxHp);
      _enemyHp = math.max(1, _enemyHp - hazardDmg);
      _syncEnemyHpToTrainerParty();
      _combatFloaters.add(PocketCombatFloater(
        text: '-$hazardDmg',
        color: const Color(0xFFA855F7),
        badgeText: 'EBPF HAZARD',
        isPlayerTarget: false,
      ));
      hazardText =
          ' EBPF TRACEPOINT TRIPPED! FOE TOOK -$hazardDmg KERNEL DAMAGE!';
    }

    _battleLog =
        '$_battleLog FOE FAINTED (+$xpEarned XP)! ${trainer.name} SENT OUT ${nextEnemy.stageNameFor(_enemyEvolutionStage)}!$hazardText';
  }

  void _handleWildEnemyDefeated(int xpEarned) {
    PocketBattleStateRegistry.reset();
    final int buckReward =
        _unlockedSpecs.contains(PocketSpecNodeId.fieldMagnetPod) ? 68 : 45;
    _shellBucks += buckReward;
    _inMoveMenu = false;
    _cursorIndex = 0;
    _awaitingNextMoveChoice = true;
    _combatPopupText = 'VICTORY! +\$$buckReward & +$xpEarned XP!';
    _battleLog =
        '$_battleLog WILD ${_enemySpecies.displayName} FAINTED (+\$$buckReward & +$xpEarned XP)! WHERE TO NEXT?';
    ref.read(ferrisGameProvider.notifier).awardPocketBattleOutcome(
          pearlsDelta: 35,
          sparksDelta: 2,
          xpDelta: 28,
          happinessDelta: 0.05,
          statusMessage:
              'Won Wild ${_enemySpecies.displayName} battle! (+35 Shells, +28 XP)',
        );
  }

  void _executeEnemyCounterTurn({bool isFirstBeat = false}) {
    if ((!isFirstBeat && _turnPhase == PocketBattleTurnPhase.idle) ||
        _awaitingNextMoveChoice ||
        _enemyHp <= 0) {
      _pendingSecondBeatPlayerMoveIdx = null;
      if (_turnPhase != PocketBattleTurnPhase.idle) {
        _update(() {
          _turnPhase = PocketBattleTurnPhase.idle;
          _attackFxProgress = 0.0;
        });
      }
      return;
    }
    _battleTurnCount++;
    final MultiverseFerrisId defender = _leadFerris;
    final int defLv = _levelFor(defender);
    final int defStage = _stageFor(defender);
    final int maxDefHp = _maxHpFor(defender);

    void finishOrQueuePlayerBeat({bool playerSurvived = true}) {
      final int? pendingMove = _pendingSecondBeatPlayerMoveIdx;
      if (isFirstBeat &&
          playerSurvived &&
          pendingMove != null &&
          !_awaitingNextMoveChoice &&
          _enemyHp > 0) {
        _schedulePlayerFollowUpTurn(pendingMove);
      } else {
        _pendingSecondBeatPlayerMoveIdx = null;
        _scheduleEnemyTurnCompletionTimer();
      }
    }

    void resolveEarlyExitFollowUp() {
      if (isFirstBeat &&
          _pendingSecondBeatPlayerMoveIdx != null &&
          _enemyHp > 0 &&
          !_awaitingNextMoveChoice) {
        _schedulePlayerFollowUpTurn(_pendingSecondBeatPlayerMoveIdx!);
      } else {
        _pendingSecondBeatPlayerMoveIdx = null;
        if (_turnPhase != PocketBattleTurnPhase.idle) {
          _update(() {
            _turnPhase = PocketBattleTurnPhase.idle;
            _attackFxProgress = 0.0;
          });
        }
      }
    }

    // 1. Enemy turn-start status condition checks (L154.C.1)
    if (_checkEnemyStartOfTurnStatus(isFirstBeat: isFirstBeat)) {
      resolveEarlyExitFollowUp();
      return;
    }

    // 2. Smart Gym Master & Top 4 AI (L154.C.3)
    if (_activeRouteRival == null &&
        _tryExecuteTrainerTacticalSwap(defender, isFirstBeat: isFirstBeat)) {
      resolveEarlyExitFollowUp();
      return;
    }

    final List<MultiverseMove> enemyPool =
        _enemySpecies.movesForStage(_enemyEvolutionStage);
    final MultiverseMove enemyMove = PocketBattleAiEngine.selectAiMove(
      enemyPool: enemyPool,
      defender: defender,
      enemyHp: _enemyHp,
      enemyMaxHp: _enemyMaxHp,
      overdriveCharge: _overdriveCharge,
      battleAtkBuff: _battleAtkBuff,
      playerAtkStage: PocketBattleStateRegistry.playerAtkStage,
      playerStatus: PocketBattleStateRegistry.playerStatus,
      battleTurnCount: _battleTurnCount,
      isWildEncounter: _isWildEncounter,
      lastEnemyMoveName: _lastEnemyMoveName,
      playerTracepointHazard: PocketBattleStateRegistry.playerTracepointHazard,
    );
    _lastEnemyMoveName = enemyMove.name;

    // 3. Enemy move execution: Mutex Guard & Support/Heal moves bypass attack damage
    if (enemyMove.isMutexGuard) {
      _executeEnemyMutexGuard(enemyMove, isFirstBeat: isFirstBeat);
      resolveEarlyExitFollowUp();
      return;
    }

    if (enemyMove.category == MoveCategory.support) {
      _executeEnemySupportMove(enemyMove, isFirstBeat: isFirstBeat);
      finishOrQueuePlayerBeat(playerSurvived: true);
      return;
    }

    _applyEnemyMoveStatAndHazardEffects(enemyMove);
    int secondaryHeal = 0;
    if (enemyMove.healPercent > 0) {
      final int prevEnemyHp = _enemyHp;
      final int rawHeal = (_enemyMaxHp * enemyMove.healPercent / 100.0).round();
      _enemyHp = (_enemyHp + rawHeal).clamp(1, _enemyMaxHp);
      secondaryHeal = (_enemyHp - prevEnemyHp).clamp(0, _enemyMaxHp);
      _syncEnemyHpToTrainerParty();
    }
    if (enemyMove.atkBuff > 0) {
      _enemyBattleAtkBuff = (_enemyBattleAtkBuff +
              enemyMove.atkBuff * PocketBattleConstants.atkBuffStepMultiplier)
          .clamp(0.0, PocketBattleConstants.atkBuffCap);
    }

    final double enemyTypeMult =
        enemyMove.type.effectivenessAgainst(defender.type);
    if (enemyTypeMult > PocketBattleAnimationConstants.neutralTypeMultiplier) {
      _playCue(FerrisSoundCue.pocketSuperEffective);
    } else if (enemyTypeMult <
        PocketBattleAnimationConstants.neutralTypeMultiplier) {
      _playCue(FerrisSoundCue.urchinZap);
    } else {
      _playCue(FerrisSoundCue.pocketAttackHit);
    }

    final int enemyDmg = PocketCombatCalculator.calculateEnemyDamage(
      enemyMove: enemyMove,
      enemySpecies: _enemySpecies,
      enemyLevel: _enemyLevel,
      enemyEvolutionStage: _enemyEvolutionStage,
      defender: defender,
      defenderLevel: defLv,
      defenderStage: defStage,
      permDefBonus: _permDefBonus,
      unlockedSpecs: _unlockedSpecs,
      enemyAtkStage: PocketBattleStateRegistry.enemyAtkStage,
      playerDefStage: PocketBattleStateRegistry.playerDefStage,
      enemyStatus: PocketBattleStateRegistry.enemyStatus,
      playerMutexGuarded: PocketBattleStateRegistry.playerMutexGuarded,
      masteryRank: _masteryRankFor(defender.type),
      enemyBattleAtkBuff: _enemyBattleAtkBuff,
    );

    if (PocketBattleStateRegistry.playerMutexGuarded) {
      PocketBattleStateRegistry.playerMutexGuarded = false;
      _combatPopupText = '$_combatPopupText • MUTEX PARRY -50%!';
      _combatFloaters.add(PocketCombatFloater(
        text: 'PARRIED! -50%',
        color: const Color(0xFF38BDF8),
        badgeText: 'MUTEX GUARD',
        isPlayerTarget: true,
      ));
    }

    if (secondaryHeal > 0) {
      _combatFloaters.add(PocketCombatFloater(
        text: '+$secondaryHeal HP',
        color: const Color(0xFF22C55E),
        isPlayerTarget: false,
      ));
    }

    final ({
      int nextHp,
      int appliedDamage,
      int tonicHealed,
      bool tonicUsed,
      bool aegisTriggered,
    }) postHit = _calculatePostHitPlayerHp(defender, maxDefHp, enemyDmg);
    final int nextHp = postHit.nextHp;
    final int appliedDamage = postHit.appliedDamage;
    final String foeStatusText =
        nextHp > 0 ? _resolvePlayerStatusInfliction(enemyMove) : '';

    _mutate(() {
      _applyEnemyAttackStateMutation(
        defender,
        enemyMove,
        appliedDamage,
        nextHp,
        foeStatusText,
        tonicUsed: postHit.tonicUsed,
        aegisTriggered: postHit.aegisTriggered,
        isFirstBeat: isFirstBeat,
      );
    });

    finishOrQueuePlayerBeat(playerSurvived: nextHp > 0);
  }

  void _executeEnemySupportMove(
    MultiverseMove enemyMove, {
    bool isFirstBeat = false,
  }) {
    _applyEnemyMoveStatAndHazardEffects(enemyMove);
    _playCue(FerrisSoundCue.pocketHealChime);

    int healedAmt = 0;
    if (enemyMove.healPercent > 0) {
      final int prevHp = _enemyHp;
      final int rawHeal = (_enemyMaxHp * enemyMove.healPercent / 100.0).round();
      _enemyHp = (_enemyHp + rawHeal).clamp(1, _enemyMaxHp);
      healedAmt = (_enemyHp - prevHp).clamp(0, _enemyMaxHp);
      _syncEnemyHpToTrainerParty();
    }

    int atkGainPct = 0;
    if (enemyMove.atkBuff > 0) {
      _enemyBattleAtkBuff = (_enemyBattleAtkBuff +
              enemyMove.atkBuff * PocketBattleConstants.atkBuffStepMultiplier)
          .clamp(0.0, PocketBattleConstants.atkBuffCap);
      atkGainPct = (enemyMove.atkBuff *
              PocketBattleConstants.atkBuffStepMultiplier *
              100)
          .round();
    }

    final List<String> effectParts = <String>[];
    if (healedAmt > 0) effectParts.add('+$healedAmt HP');
    if (atkGainPct > 0) effectParts.add('+$atkGainPct% ATK');
    final String effectSummary =
        effectParts.isEmpty ? 'BOOSTED STATS' : effectParts.join(' & ');
    final String enemyLine = 'FOE USED ${enemyMove.name} ($effectSummary)';
    if (isFirstBeat) {
      _lastEnemyBeatSummary = enemyLine;
    }

    _mutate(() {
      _turnPhase = PocketBattleTurnPhase.enemyAttack;
      _attackFromPlayer = false;
      _activeAnimStyle = enemyMove.animStyle;
      _triggerAttackFxPulse();
      _combatFloaters.add(PocketCombatFloater(
        text: healedAmt > 0 ? '+$healedAmt HP' : '+$atkGainPct% ATK',
        color:
            healedAmt > 0 ? const Color(0xFF22C55E) : const Color(0xFFFACC15),
        badgeText: enemyMove.name,
        isPlayerTarget: false,
      ));
      _combatPopupText = '$enemyLine!';
      final String playerPrefix =
          (!isFirstBeat && _lastPlayerBeatSummary != null)
              ? '$_lastPlayerBeatSummary • '
              : '';
      _battleLog = '$playerPrefix$enemyLine!';
    });
  }

  void _executeEnemyMutexGuard(
    MultiverseMove enemyMove, {
    bool isFirstBeat = false,
  }) {
    PocketBattleStateRegistry.enemyMutexGuarded = true;
    final int healAmt = PocketCombatCalculator.calculateMutexGuardHeal(
      _enemyMaxHp,
      enemyMove.healPercent,
    );
    _enemyHp = (_enemyHp + healAmt).clamp(1, _enemyMaxHp);
    _syncEnemyHpToTrainerParty();
    final String enemyLine = 'FOE USED ${enemyMove.name} (+$healAmt HP, PARRY)';
    if (isFirstBeat) {
      _lastEnemyBeatSummary = enemyLine;
    }
    _mutate(() {
      _combatPopupText = 'FOE MUTEX PARRY!';
      final String playerPrefix =
          (!isFirstBeat && _lastPlayerBeatSummary != null)
              ? '$_lastPlayerBeatSummary • '
              : '';
      _battleLog = '$playerPrefix$enemyLine!';
      if (!isFirstBeat) {
        _turnPhase = PocketBattleTurnPhase.idle;
      }
      _attackFxProgress = 0.0;
    });
  }

  void _scheduleEnemyTurnCompletionTimer() {
    final Duration completionDelay = _isTestEnv
        ? Duration.zero
        : PocketBattleAnimationConstants.turnCompletionDelay;
    _turnSequenceTimer?.cancel();
    _turnSequenceTimer = Timer(completionDelay, () {
      if (!mounted) return;
      _mutate(() {
        _turnPhase = PocketBattleTurnPhase.idle;
        _attackFxProgress = 0.0;
        _attackFxController.reset();
        _screenShakeIntensity = 0.0;
      });
    });
  }

  bool _checkEnemyStartOfTurnStatus({bool isFirstBeat = false}) {
    const double enemyConfusionChance = 0.33;
    const double enemyLockupChance = 0.25;
    final String playerPrefix = (!isFirstBeat && _lastPlayerBeatSummary != null)
        ? '$_lastPlayerBeatSummary • '
        : '';
    if (PocketBattleStateRegistry.enemyStatus == PocketStatusCondition.frozen) {
      PocketBattleStateRegistry.enemyFreezeTurns++;
      if (PocketBattleStateRegistry.enemyFreezeTurns >=
          PocketStatusCondition.freezeDurationTurns) {
        PocketBattleStateRegistry.enemyStatus = null;
        PocketBattleStateRegistry.enemyFreezeTurns = 0;
        _battleLog = '${playerPrefix}FOE THAWED OUT FROM ZERO-KELVIN FREEZE!';
      } else {
        final String freezeLine =
            'FOE FROZEN (${PocketBattleStateRegistry.enemyFreezeTurns}/${PocketStatusCondition.freezeDurationTurns})';
        if (isFirstBeat) _lastEnemyBeatSummary = freezeLine;
        _mutate(() {
          _battleLog = '$playerPrefix$freezeLine!';
          if (!isFirstBeat) {
            _turnPhase = PocketBattleTurnPhase.idle;
          }
          _attackFxProgress = 0.0;
        });
        return true;
      }
    }

    if (PocketBattleStateRegistry.enemyStatus ==
        PocketStatusCondition.thermal) {
      final int burnDmg =
          PocketCombatCalculator.calculateBurnDamage(_enemyMaxHp);
      _enemyHp = math.max(0, _enemyHp - burnDmg);
      _syncEnemyHpToTrainerParty();
      _combatFloaters.add(PocketCombatFloater(
        text: '-$burnDmg',
        color: const Color(0xFFEF4444),
        badgeText: '[BRN]',
        isPlayerTarget: false,
      ));
      if (_enemyHp <= 0) {
        _mutate(() {
          _battleLog = '${playerPrefix}FOE FAINTED FROM GPU OVERHEAT BURN!';
          _turnPhase = PocketBattleTurnPhase.idle;
          _attackFxProgress = 0.0;
        });
        _handleEnemyDefeated();
        return true;
      }
    }

    if (PocketBattleStateRegistry.enemyStatus == PocketStatusCondition.panic) {
      if (_rng.nextDouble() < enemyConfusionChance) {
        final int selfDmg = PocketCombatCalculator.calculateConfusionSelfDamage(
          _enemySpecies.atkAt(_enemyLevel, _enemyEvolutionStage),
        );
        _enemyHp = math.max(0, _enemyHp - selfDmg);
        _syncEnemyHpToTrainerParty();
        final String cnfLine = 'FOE CONFUSED (-$selfDmg HP)';
        if (isFirstBeat) _lastEnemyBeatSummary = cnfLine;
        _mutate(() {
          _combatFloaters.add(PocketCombatFloater(
            text: '-$selfDmg',
            color: const Color(0xFFC084FC),
            badgeText: '[CNF]',
            isPlayerTarget: false,
          ));
          _battleLog = '$playerPrefix$cnfLine!';
          if (!isFirstBeat || _enemyHp <= 0) {
            _turnPhase = PocketBattleTurnPhase.idle;
          }
          _attackFxProgress = 0.0;
        });
        if (_enemyHp <= 0) {
          _handleEnemyDefeated();
        }
        return true;
      }
    }

    if (PocketBattleStateRegistry.enemyStatus == PocketStatusCondition.lockup) {
      if (_rng.nextDouble() < enemyLockupChance) {
        const String parLine = 'FOE PARALYZED [PAR]';
        if (isFirstBeat) _lastEnemyBeatSummary = parLine;
        _mutate(() {
          _battleLog = '$playerPrefix$parLine!';
          if (!isFirstBeat) {
            _turnPhase = PocketBattleTurnPhase.idle;
          }
          _attackFxProgress = 0.0;
        });
        return true;
      }
    }
    return false;
  }

  bool _tryExecuteTrainerTacticalSwap(
    MultiverseFerrisId defender, {
    bool isFirstBeat = false,
  }) {
    if (_isWildEncounter) {
      return false;
    }
    final List<RivalTrainerSpec> ladder = _activeBattleTrainerLadder;
    final RivalTrainerSpec trainer =
        ladder[_trainerIndex.clamp(0, ladder.length - 1)];

    final PocketAiSwapDecision? swapDecision =
        PocketBattleAiEngine.evaluateTacticalSwap(
      defender: defender,
      enemySpecies: _enemySpecies,
      enemyHp: _enemyHp,
      enemyMaxHp: _enemyMaxHp,
      trainer: trainer,
      trainerPartyHp: _trainerPartyHp,
      trainerCrabIndex: _trainerCrabIndex,
      aiHasSwitchedThisBattle: _aiHasSwitchedThisBattle,
      lastAiSwapTurn: _lastAiSwapTurn,
      battleTurnCount: _battleTurnCount,
    );

    if (swapDecision == null) {
      return false;
    }
    _aiHasSwitchedThisBattle = true;
    _lastAiSwapTurn = _battleTurnCount;
    _syncEnemyHpToTrainerParty();
    _trainerCrabIndex = swapDecision.swapIndex;
    final MultiverseFerrisId swappedCrab = swapDecision.swappedCrab;
    _seenRoster.add(swappedCrab);
    _enemySpecies = swappedCrab;
    _enemyMaxHp = _trainerPartyMaxHp.length > swapDecision.swapIndex
        ? _trainerPartyMaxHp[swapDecision.swapIndex]
        : swappedCrab.baseHp +
            _enemyLevel * 6 +
            (_enemyEvolutionStage - 1) * 18;
    _enemyHp = _trainerPartyHp.length > swapDecision.swapIndex
        ? _trainerPartyHp[swapDecision.swapIndex]
        : _enemyMaxHp;
    _enemyBattleAtkBuff = 0.0;
    _lastEnemyMoveName = null;
    PocketBattleStateRegistry.enemyStatus = null;
    PocketBattleStateRegistry.enemyFreezeTurns = 0;
    PocketBattleStateRegistry.enemyAtkStage = 0;
    PocketBattleStateRegistry.enemyDefStage = 0;
    PocketBattleStateRegistry.enemySpdStage = 0;
    PocketBattleStateRegistry.enemyMutexGuarded = false;

    String hazardText = '';
    if (PocketBattleStateRegistry.enemyTracepointHazard) {
      final int hazardDmg =
          PocketCombatCalculator.calculateTracepointHazardDamage(_enemyMaxHp);
      _enemyHp = math.max(1, _enemyHp - hazardDmg);
      _syncEnemyHpToTrainerParty();
      _combatFloaters.add(PocketCombatFloater(
        text: '-$hazardDmg',
        color: const Color(0xFFA855F7),
        badgeText: 'EBPF HAZARD',
        isPlayerTarget: false,
      ));
      hazardText = ' EBPF HAZARD -$hazardDmg HP!';
    }
    final String swapLine =
        '${trainer.name} SWAPPED TO ${swappedCrab.stageNameFor(_enemyEvolutionStage)}!$hazardText';
    if (isFirstBeat) {
      _lastEnemyBeatSummary = swapLine;
    }
    _mutate(() {
      _combatPopupText = 'TACTICAL SWAP!';
      final String playerPrefix =
          (!isFirstBeat && _lastPlayerBeatSummary != null)
              ? '$_lastPlayerBeatSummary • '
              : '';
      _battleLog = '$playerPrefix$swapLine';
      if (!isFirstBeat) {
        _turnPhase = PocketBattleTurnPhase.idle;
      }
      _attackFxProgress = 0.0;
    });
    return true;
  }

  void _applyEnemyMoveStatAndHazardEffects(MultiverseMove enemyMove) {
    if (enemyMove.setsTracepoint) {
      PocketBattleStateRegistry.playerTracepointHazard = true;
    }
    if (enemyMove.atkStageDelta != 0) {
      PocketBattleStateRegistry.enemyAtkStage =
          (PocketBattleStateRegistry.enemyAtkStage + enemyMove.atkStageDelta)
              .clamp(PocketBattleConstants.minStatStage,
                  PocketBattleConstants.maxStatStage);
    }
    if (enemyMove.defStageDelta != 0) {
      PocketBattleStateRegistry.enemyDefStage =
          (PocketBattleStateRegistry.enemyDefStage + enemyMove.defStageDelta)
              .clamp(PocketBattleConstants.minStatStage,
                  PocketBattleConstants.maxStatStage);
    }
    if (enemyMove.spdStageDelta != 0) {
      PocketBattleStateRegistry.enemySpdStage =
          (PocketBattleStateRegistry.enemySpdStage + enemyMove.spdStageDelta)
              .clamp(PocketBattleConstants.minStatStage,
                  PocketBattleConstants.maxStatStage);
    }
  }

  String _resolvePlayerStatusInfliction(MultiverseMove enemyMove) {
    String foeStatusText = '';
    if (enemyMove.statusEffect != null &&
        PocketBattleStateRegistry.playerStatus == null) {
      if (enemyMove.statusChance >= 1.0 ||
          _rng.nextDouble() < enemyMove.statusChance) {
        PocketBattleStateRegistry.playerStatus = enemyMove.statusEffect;
        PocketBattleStateRegistry.playerFreezeTurns = 0;
        foeStatusText =
            ' • PLAYER AFFLICTED WITH ${enemyMove.statusEffect!.badgeLabel}!';
      }
    }
    if (enemyMove.type == MultiverseSpecialtyType.volcanicForge &&
        PocketBattleStateRegistry.playerStatus ==
            PocketStatusCondition.frozen) {
      PocketBattleStateRegistry.playerStatus = null;
      foeStatusText = ' • THAWED BY MAGMA!';
    }
    return foeStatusText;
  }

  ({
    int nextHp,
    int appliedDamage,
    int tonicHealed,
    bool tonicUsed,
    bool aegisTriggered,
  }) _calculatePostHitPlayerHp(
    MultiverseFerrisId defender,
    int maxDefHp,
    int enemyDmg,
  ) {
    final int prevHp = _currentHpFor(defender);
    int hpAfterHit = math.max(0, prevHp - enemyDmg);
    bool tonicUsed = false;
    bool aegisTriggered = false;
    int tonicHealed = 0;

    // Drop Aegis spec node: survive lethal hit at 1 HP once per battle and reflect 25% damage
    if (hpAfterHit <= 0 &&
        prevHp > 1 &&
        !_aegisDropGuardConsumedThisBattle &&
        _unlockedSpecs.contains(PocketSpecNodeId.aegisDropGuard)) {
      _aegisDropGuardConsumedThisBattle = true;
      aegisTriggered = true;
      hpAfterHit = 1;
      final int reflectDmg = math.max(
        1,
        (enemyDmg * PocketBattleStateRegistry.aegisDropReflectFraction).round(),
      );
      _enemyHp = math.max(1, _enemyHp - reflectDmg);
      _syncEnemyHpToTrainerParty();
      _combatFloaters.add(PocketCombatFloater(
        text: '-$reflectDmg',
        color: const Color(0xFF16A34A),
        badgeText: 'AEGIS THORNS',
        isPlayerTarget: false,
      ));
    }

    // Compute true hit damage BEFORE auto-tonic healing so narration never logs "-0 HP! • TONIC SAVE!".
    final int appliedDamage = (prevHp - hpAfterHit).clamp(0, prevHp);
    int nextHp = hpAfterHit;

    // Kelp Tonic auto-saves low-HP lead crabs in combat!
    if (nextHp > 0 &&
        nextHp <=
            (maxDefHp * PocketBattleConstants.tonicEmergencyHpThreshold)
                .round() &&
        _fieldPotions > 0) {
      _fieldPotions--;
      tonicUsed = true;
      final int healedTarget = (nextHp +
              (maxDefHp * PocketBattleConstants.tonicHealFraction).round())
          .clamp(1, maxDefHp);
      tonicHealed = (healedTarget - nextHp).clamp(0, maxDefHp);
      nextHp = healedTarget;
    }
    return (
      nextHp: nextHp,
      appliedDamage: appliedDamage,
      tonicHealed: tonicHealed,
      tonicUsed: tonicUsed,
      aegisTriggered: aegisTriggered,
    );
  }

  void _applyEnemyAttackStateMutation(
    MultiverseFerrisId defender,
    MultiverseMove enemyMove,
    int appliedDamage,
    int nextHp,
    String foeStatusText, {
    bool tonicUsed = false,
    bool aegisTriggered = false,
    bool isFirstBeat = false,
  }) {
    _turnPhase = PocketBattleTurnPhase.enemyAttack;
    _attackFromPlayer = false;
    _activeAnimStyle = enemyMove.animStyle;
    _triggerAttackFxPulse();
    _partyHp[defender] = nextHp;
    _screenShakeIntensity = 0.55;
    final String aegisTag = aegisTriggered ? ' • AEGIS 1HP!' : '';
    final String tonicTag = tonicUsed ? ' • TONIC SAVE!' : '';
    _combatFloaters.add(PocketCombatFloater(
      text: '-$appliedDamage',
      color: const Color(0xFFEF4444),
      badgeText: nextHp <= 0
          ? 'FAINTED!'
          : (aegisTriggered
              ? 'AEGIS GUARD!'
              : (tonicUsed ? 'TONIC SAVE!' : null)),
      isPlayerTarget: true,
    ));
    if (nextHp <= 0) {
      PocketBattleStateRegistry.playerStatus = null;
      PocketBattleStateRegistry.playerAtkStage = 0;
      PocketBattleStateRegistry.playerDefStage = 0;
      PocketBattleStateRegistry.playerSpdStage = 0;
      PocketBattleStateRegistry.playerMutexGuarded = false;
      final int aliveIdx =
          _activeParty.indexWhere((id) => _currentHpFor(id) > 0);
      if (aliveIdx >= 0) {
        _activeLeadIdx = aliveIdx;
        final String hazardText = _applyPlayerSwitchIn(_leadFerris);
        _combatPopupText = 'FOE USED ${enemyMove.name}! -$appliedDamage HP!';
        _battleLog =
            'FOE USED ${enemyMove.name} (-$appliedDamage HP)! ${defender.displayName} FAINTED! GO ${_leadFerris.displayName}!$hazardText';
      } else {
        PocketBattleStateRegistry.reset();
        final int lostBucks = math.max(15, _shellBucks ~/ 2);
        _shellBucks = math.max(0, _shellBucks - lostBucks);
        _resetAllPartyHp();
        _awaitingNextMoveChoice = true;
        _isCombatEngaged = false;
        _activeRouteRival = null;
        _combatPopupText = 'BLACKED OUT! -\$$lostBucks!';
        _battleLog =
            'FOE USED ${enemyMove.name} (-$appliedDamage HP)! PARTY WIPED! LOST \$$lostBucks & HEALED AT CENTER!';
      }
    } else {
      final String foeBeatText =
          'FOE USED ${enemyMove.name} (-$appliedDamage HP)$aegisTag$tonicTag$foeStatusText';
      if (isFirstBeat) {
        _lastEnemyBeatSummary = foeBeatText;
      }
      _combatPopupText =
          'FOE USED ${enemyMove.name}! -$appliedDamage HP!$aegisTag$tonicTag';
      final String playerPrefix =
          (!isFirstBeat && _lastPlayerBeatSummary != null)
              ? '$_lastPlayerBeatSummary • '
              : '';
      _battleLog = isFirstBeat
          ? 'FOE ${_enemySpecies.displayName} STRUCK FIRST: ${enemyMove.name} (-$appliedDamage HP)!$aegisTag$tonicTag$foeStatusText'
          : '$playerPrefix$foeBeatText!';
    }
  }
}
