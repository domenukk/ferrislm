part of 'ferris_pocket_battle_view.dart';

extension _FerrisPocketBattleCombatExt on _FerrisPocketBattleViewState {
  static const double _confusionSelfHitChance = 0.33;
  static const double _paralysisLockupChance = 0.25;

  /// Resets active player combat stages/status on switch-in and applies
  /// active `playerTracepointHazard` entry damage consistently with the enemy hazard.
  String _applyPlayerSwitchIn(MultiverseFerrisId nextLead) {
    if (_lastActivePlayerSpecies == nextLead) return '';
    _lastActivePlayerSpecies = nextLead;
    PocketBattleStateRegistry.playerStatus = null;
    PocketBattleStateRegistry.playerFreezeTurns = 0;
    PocketBattleStateRegistry.playerAtkStage = 0;
    PocketBattleStateRegistry.playerDefStage = 0;
    PocketBattleStateRegistry.playerSpdStage = 0;
    PocketBattleStateRegistry.playerMutexGuarded = false;
    if (!PocketBattleStateRegistry.playerTracepointHazard) return '';
    final int maxH = _maxHpFor(nextLead);
    final int curH = _currentHpFor(nextLead);
    if (curH <= 1) return '';
    final int hazardDmg =
        PocketCombatCalculator.calculateTracepointHazardDamage(maxH);
    final int nextHp = math.max(1, curH - hazardDmg);
    final int applied = (curH - nextHp).clamp(0, curH);
    _partyHp[nextLead] = nextHp;
    _combatFloaters.add(
      PocketCombatFloater(
        text: '-$applied',
        color: const Color(0xFFA855F7),
        badgeText: 'EBPF HAZARD',
        isPlayerTarget: true,
      ),
    );
    return ' EBPF TRACEPOINT TRIPPED! TOOK -$applied KERNEL DAMAGE!';
  }

  void _executePlayerMove(int moveIdx) {
    if (_turnPhase != PocketBattleTurnPhase.idle ||
        _isPodWobbling ||
        _awaitingNextMoveChoice ||
        _enemyHp <= 0 ||
        _currentHpFor(_leadFerris) <= 0) {
      return;
    }
    _combatFloaters.clear();
    _lastPlayerBeatSummary = null;
    _lastEnemyBeatSummary = null;
    _isCombatEngaged = true;
    final MultiverseFerrisId attacker = _leadFerris;
    if (_lastActivePlayerSpecies != attacker) {
      _applyPlayerSwitchIn(attacker);
    }

    final int stage = _stageFor(attacker);
    final int cLv = _levelFor(attacker);
    final List<MultiverseMove> moves = _leadMoves;
    final MultiverseMove move = moves[moveIdx.clamp(0, moves.length - 1)];

    // Mutex Guard has priority (parry stance always goes first).
    final bool isPriorityGuard =
        move.isMutexGuard || move.name.contains('MUTEX GUARD');
    final bool playerFirst =
        isPriorityGuard || _isPlayerFaster(attacker, cLv, stage);

    if (!playerFirst) {
      // True speed order: faster enemy attacks FIRST (Beat 1), then player acts (Beat 2).
      _pendingSecondBeatPlayerMoveIdx = moveIdx;
      _mutate(() {
        _inMoveMenu = false;
        _inBagMenu = false;
        _turnPhase = PocketBattleTurnPhase.enemyAttack;
      });
      _executeEnemyCounterTurn(isFirstBeat: true);
      return;
    }

    _executePlayerMoveBeat(moveIdx, isSecondBeat: false);
  }

  void _executePlayerMoveBeat(int moveIdx, {required bool isSecondBeat}) {
    if (_awaitingNextMoveChoice || _enemyHp <= 0) {
      _pendingSecondBeatPlayerMoveIdx = null;
      if (_turnPhase != PocketBattleTurnPhase.idle) {
        _update(() {
          _turnPhase = PocketBattleTurnPhase.idle;
          _attackFxProgress = 0.0;
        });
      }
      return;
    }
    final MultiverseFerrisId attacker = _leadFerris;
    if (_currentHpFor(attacker) <= 0) {
      _pendingSecondBeatPlayerMoveIdx = null;
      if (_turnPhase != PocketBattleTurnPhase.idle) {
        _update(() {
          _turnPhase = PocketBattleTurnPhase.idle;
          _attackFxProgress = 0.0;
        });
      }
      return;
    }

    final mainGame = ref.read(ferrisGameProvider);
    final double happyMoodBonus =
        mainGame.happiness >= 0.75 ? PocketBattleConstants.happyMoodBonus : 1.0;
    final int stage = _stageFor(attacker);
    final int cLv = _levelFor(attacker);
    final List<MultiverseMove> moves = _leadMoves;
    final MultiverseMove move = moves[moveIdx.clamp(0, moves.length - 1)];
    final int maxH = _maxHpFor(attacker);

    // 1. Turn-start status condition checks for player (L154.C.1)
    if (_checkPlayerStartOfTurnStatus(
      attacker,
      stage,
      cLv,
      maxH,
      move,
      isSecondBeat: isSecondBeat,
    )) {
      return;
    }

    // 2. Mutex Guard 1-turn parry stance support move (L154.C.2)
    if (move.isMutexGuard || move.name.contains('MUTEX GUARD')) {
      _executeMutexGuardMove(attacker, stage, maxH, move,
          isSecondBeat: isSecondBeat);
      return;
    }

    // 3. Normal attack / support move execution
    _applyPlayerStatStageDeltas(move);

    final int dmg = PocketCombatCalculator.calculatePlayerDamage(
      move: move,
      attacker: attacker,
      attackerLevel: cLv,
      attackerStage: stage,
      defender: _enemySpecies,
      defenderLevel: _enemyLevel,
      defenderStage: _enemyEvolutionStage,
      permAtkBonus: _permAtkBonus,
      battleAtkBuff: _battleAtkBuff,
      unlockedSpecs: _unlockedSpecs,
      playerAtkStage: PocketBattleStateRegistry.playerAtkStage,
      enemyDefStage: PocketBattleStateRegistry.enemyDefStage,
      playerStatus: PocketBattleStateRegistry.playerStatus,
      enemyMutexGuarded: PocketBattleStateRegistry.enemyMutexGuarded,
      happyMoodBonus: happyMoodBonus,
      overdriveCharge: _overdriveCharge,
      masteryRank: _masteryRankFor(move.type),
      hasThermalHeatsink: _hasHeldGear(
        attacker,
        PocketHeldGearItem.thermalHeatsink,
      ),
    );

    if (PocketBattleStateRegistry.enemyMutexGuarded) {
      PocketBattleStateRegistry.enemyMutexGuarded = false;
    }

    final bool isSpecialMove = move.category == MoveCategory.special;
    final bool isSupportMove =
        move.category == MoveCategory.support && move.power == 0;
    final bool isOverdriveHit = _overdriveCharge >= 0.99 && !isSupportMove;
    final double typeMult = move.type.effectivenessAgainst(_enemySpecies.type);

    _playMoveSoundCue(move, isOverdriveHit, isSupportMove, typeMult);

    _mutate(() {
      _applyPlayerAttackStateMutation(
        attacker: attacker,
        stage: stage,
        maxH: maxH,
        move: move,
        dmg: dmg,
        isSpecialMove: isSpecialMove,
        isSupportMove: isSupportMove,
        isOverdriveHit: isOverdriveHit,
        typeMult: typeMult,
        isSecondBeat: isSecondBeat,
      );
    });
    if (!isSupportMove &&
        dmg > 0 &&
        typeMult > PocketBattleConstants.superEffectiveThreshold) {
      ref.read(ferrisGameProvider.notifier).recordQuestProgress(
            DailyQuestCategory.pocket,
            1,
            eventKind: DailyQuestEventKind.pocketSuperEffective,
          );
    }
    if (_enemyHp > 0) {
      if (isSecondBeat) {
        _pendingSecondBeatPlayerMoveIdx = null;
        _scheduleEnemyTurnCompletionTimer();
      } else {
        _scheduleEnemyCounterTurn();
      }
    }
  }

  bool _checkPlayerStartOfTurnStatus(
    MultiverseFerrisId attacker,
    int stage,
    int cLv,
    int maxH,
    MultiverseMove move, {
    required bool isSecondBeat,
  }) {
    void advanceAfterLock() {
      if (isSecondBeat) {
        _pendingSecondBeatPlayerMoveIdx = null;
        _scheduleEnemyTurnCompletionTimer();
      } else {
        _scheduleEnemyCounterTurn();
      }
    }

    if (PocketBattleStateRegistry.playerStatus ==
        PocketStatusCondition.frozen) {
      PocketBattleStateRegistry.playerFreezeTurns++;
      if (PocketBattleStateRegistry.playerFreezeTurns >=
              PocketStatusCondition.freezeDurationTurns ||
          move.type == MultiverseSpecialtyType.volcanicForge) {
        PocketBattleStateRegistry.playerStatus = null;
        PocketBattleStateRegistry.playerFreezeTurns = 0;
        _battleLog =
            '${attacker.stageNameFor(stage)} THAWED OUT FROM ZERO-KELVIN FREEZE!';
      } else {
        final String frozenMsg =
            '${attacker.stageNameFor(stage)} IS FROZEN SOLID (${PocketBattleStateRegistry.playerFreezeTurns}/${PocketStatusCondition.freezeDurationTurns})!';
        _lastPlayerBeatSummary = frozenMsg;
        _mutate(() {
          _battleLog = isSecondBeat && _lastEnemyBeatSummary != null
              ? '$_lastEnemyBeatSummary • $frozenMsg'
              : frozenMsg;
        });
        advanceAfterLock();
        return true;
      }
    }

    if (PocketBattleStateRegistry.playerStatus ==
        PocketStatusCondition.thermal) {
      final int burnDmg = PocketCombatCalculator.calculateBurnDamage(
        maxH,
        hasThermalHeatsink: _hasHeldGear(
          attacker,
          PocketHeldGearItem.thermalHeatsink,
        ),
      );
      _partyHp[attacker] = math.max(1, _currentHpFor(attacker) - burnDmg);
      _combatPopupText = '-$burnDmg HP [BRN]';
    }

    if (PocketBattleStateRegistry.playerStatus == PocketStatusCondition.panic) {
      if (_hasHeldGear(attacker, PocketHeldGearItem.borrowCheckerAmulet) &&
          !_borrowAmuletConsumedThisBattle) {
        _borrowAmuletConsumedThisBattle = true;
        PocketBattleStateRegistry.playerStatus = null;
        _combatPopupText = 'AMULET SAVED!';
        _battleLog =
            '${attacker.stageNameFor(stage)}\'S BORROW AMULET CONSUMED! CLEARED PANIC CONFUSION!';
      } else if (_rng.nextDouble() < _confusionSelfHitChance) {
        final int selfDmg = PocketCombatCalculator.calculateConfusionSelfDamage(
          attacker.atkAt(cLv, stage),
        );
        final String cnfMsg =
            '${attacker.stageNameFor(stage)} CONFUSED (-$selfDmg HP)!';
        _lastPlayerBeatSummary = cnfMsg;
        _mutate(() {
          _partyHp[attacker] = math.max(1, _currentHpFor(attacker) - selfDmg);
          _combatPopupText = '-$selfDmg HP [CNF]';
          _battleLog = isSecondBeat && _lastEnemyBeatSummary != null
              ? '$_lastEnemyBeatSummary • $cnfMsg'
              : '${attacker.stageNameFor(stage)} IS BORROW-CONFUSED! PINCHED ITSELF FOR -$selfDmg HP!';
        });
        advanceAfterLock();
        return true;
      }
    }

    if (PocketBattleStateRegistry.playerStatus ==
        PocketStatusCondition.lockup) {
      if (_rng.nextDouble() < _paralysisLockupChance) {
        final String parMsg =
            '${attacker.stageNameFor(stage)} PARALYZED [PAR]!';
        _lastPlayerBeatSummary = parMsg;
        _mutate(() {
          _combatPopupText = 'LOCKUP! [PAR]';
          _battleLog = isSecondBeat && _lastEnemyBeatSummary != null
              ? '$_lastEnemyBeatSummary • $parMsg'
              : '${attacker.stageNameFor(stage)} IS IN DEADLOCK LOCKUP! PARALYZED AND CANNOT MOVE!';
        });
        advanceAfterLock();
        return true;
      }
    }
    return false;
  }

  void _executeMutexGuardMove(
    MultiverseFerrisId attacker,
    int stage,
    int maxH,
    MultiverseMove move, {
    required bool isSecondBeat,
  }) {
    _playCue(FerrisSoundCue.pocketHealChime);
    _mutate(() {
      _turnPhase = PocketBattleTurnPhase.playerAttack;
      _inMoveMenu = false;
      _inBagMenu = false;
      _attackFromPlayer = true;
      _activeAnimStyle = move.animStyle;
      _podCaptureActive = false;
      _triggerAttackFxPulse();
      PocketBattleStateRegistry.playerMutexGuarded = true;
      _overdriveCharge = (_overdriveCharge +
              PocketBattleStateRegistry.mutexGuardOverdriveCharge)
          .clamp(0.0, 1.0);
      final int healAmt = PocketCombatCalculator.calculateMutexGuardHeal(
          maxH, move.healPercent);
      _partyHp[attacker] = (_currentHpFor(attacker) + healAmt).clamp(1, maxH);
      _lastPlayerBeatSummary =
          '${attacker.stageNameFor(stage)} USED ${move.name} (+$healAmt HP)';
      _combatPopupText = 'MUTEX PARRY! +$healAmt HP & +50% OVERDRIVE!';
      _battleLog = isSecondBeat && _lastEnemyBeatSummary != null
          ? '$_lastEnemyBeatSummary • $_lastPlayerBeatSummary!'
          : '${attacker.stageNameFor(stage)} ADOPTED MUTEX GUARD PARRY STANCE! HALVES INCOMING DAMAGE & +50% SPC!';
    });
    if (isSecondBeat) {
      _pendingSecondBeatPlayerMoveIdx = null;
      _scheduleEnemyTurnCompletionTimer();
    } else {
      _scheduleEnemyCounterTurn();
    }
  }

  void _applyPlayerStatStageDeltas(MultiverseMove move) {
    if (move.atkStageDelta != 0) {
      PocketBattleStateRegistry.playerAtkStage =
          (PocketBattleStateRegistry.playerAtkStage + move.atkStageDelta).clamp(
              PocketBattleConstants.minStatStage,
              PocketBattleConstants.maxStatStage);
    }
    if (move.defStageDelta != 0) {
      PocketBattleStateRegistry.playerDefStage =
          (PocketBattleStateRegistry.playerDefStage + move.defStageDelta).clamp(
              PocketBattleConstants.minStatStage,
              PocketBattleConstants.maxStatStage);
    }
    if (move.spdStageDelta != 0) {
      PocketBattleStateRegistry.playerSpdStage =
          (PocketBattleStateRegistry.playerSpdStage + move.spdStageDelta).clamp(
              PocketBattleConstants.minStatStage,
              PocketBattleConstants.maxStatStage);
    }
  }

  bool _isPlayerFaster(MultiverseFerrisId attacker, int cLv, int stage) {
    final double playerSpdMult = PocketStatStages.multiplierFor(
            PocketBattleStateRegistry.playerSpdStage) *
        (PocketBattleStateRegistry.playerStatus == PocketStatusCondition.lockup
            ? (1.0 - PocketStatusCondition.paralysisSpeedPenalty)
            : 1.0);
    final double enemySpdMult = PocketStatStages.multiplierFor(
            PocketBattleStateRegistry.enemySpdStage) *
        (PocketBattleStateRegistry.enemyStatus == PocketStatusCondition.lockup
            ? (1.0 - PocketStatusCondition.paralysisSpeedPenalty)
            : 1.0);
    return (attacker.spdAt(cLv, stage) * playerSpdMult) >=
        (_enemySpecies.spdAt(_enemyLevel, _enemyEvolutionStage) * enemySpdMult);
  }

  void _playMoveSoundCue(
    MultiverseMove move,
    bool isOverdriveHit,
    bool isSupportMove,
    double typeMult,
  ) {
    if (isOverdriveHit) {
      _playCue(FerrisSoundCue.pocketCritCrunch);
    } else if (isSupportMove || (move.healPercent > 0 && move.power < 20)) {
      _playCue(FerrisSoundCue.pocketHealChime);
    } else if (typeMult >
        PocketBattleAnimationConstants.neutralTypeMultiplier) {
      _playCue(FerrisSoundCue.pocketSuperEffective);
    } else if (typeMult <
        PocketBattleAnimationConstants.neutralTypeMultiplier) {
      _playCue(FerrisSoundCue.urchinZap);
    } else {
      _playCue(FerrisSoundCue.pocketAttackHit);
    }
  }

  void _applyPlayerAttackStateMutation({
    required MultiverseFerrisId attacker,
    required int stage,
    required int maxH,
    required MultiverseMove move,
    required int dmg,
    required bool isSpecialMove,
    required bool isSupportMove,
    required bool isOverdriveHit,
    required double typeMult,
    required bool isSecondBeat,
  }) {
    _turnPhase = PocketBattleTurnPhase.playerAttack;
    _inMoveMenu = false;
    _inBagMenu = false;
    _attackFromPlayer = true;
    _activeAnimStyle = move.animStyle;
    _podCaptureActive = false;
    _triggerAttackFxPulse();
    _screenShakeIntensity = isOverdriveHit
        ? 1.0
        : (typeMult > PocketBattleConstants.superEffectiveThreshold
            ? 0.75
            : 0.45);

    // eBPF Tracepoint hazard placement
    if (move.setsTracepoint) {
      PocketBattleStateRegistry.enemyTracepointHazard = true;
    }

    if (isOverdriveHit) {
      _overdriveCharge = 0.0;
      _shellBucks += PocketBattleConstants.overdriveShellBucksReward;
      _partyHp[attacker] = (_currentHpFor(attacker) +
              PocketCombatCalculator.calculateOverdriveHpRestoration(maxH))
          .clamp(1, maxH);
    } else {
      final double odStep = PocketCombatCalculator.calculateOverdriveStep(
        isStrikerCrit:
            _unlockedSpecs.contains(PocketSpecNodeId.strikerFlashCrit),
        typeMult: typeMult,
      );
      _overdriveCharge = (_overdriveCharge + odStep).clamp(0.0, 1.0);
    }

    final int healedHp = PocketCombatCalculator.calculateHealedHp(
      maxHp: maxH,
      healPercent: move.healPercent,
      hasAegisCarapace: _unlockedSpecs.contains(PocketSpecNodeId.aegisCarapace),
    );
    if (healedHp > 0) {
      _partyHp[attacker] = (_currentHpFor(attacker) + healedHp).clamp(1, maxH);
    }

    if (move.atkBuff > 0) {
      _battleAtkBuff = (_battleAtkBuff +
              move.atkBuff * PocketBattleConstants.atkBuffStepMultiplier)
          .clamp(0.0, PocketBattleConstants.atkBuffCap);
    }
    final int prevEnemyHp = _enemyHp;
    _enemyHp = math.max(0, _enemyHp - dmg);
    final int appliedDmg = (prevEnemyHp - _enemyHp).clamp(0, prevEnemyHp);
    if (!_isWildEncounter && _trainerCrabIndex < _trainerPartyHp.length) {
      _trainerPartyHp[_trainerCrabIndex] = _enemyHp;
    }

    final String statusAfflictText = _resolveEnemyStatusInfliction(move);
    _recordPlayerMoveOutcome(
      attacker: attacker,
      stage: stage,
      move: move,
      dmg: appliedDmg,
      healedHp: healedHp,
      isSupportMove: isSupportMove,
      isSpecialMove: isSpecialMove,
      isOverdriveHit: isOverdriveHit,
      typeMult: typeMult,
      statusAfflictText: statusAfflictText,
      isSecondBeat: isSecondBeat,
    );

    if (_enemyHp <= 0) {
      _pendingSecondBeatPlayerMoveIdx = null;
      _turnPhase = PocketBattleTurnPhase.idle;
      _screenShakeIntensity = 0.0;
      _attackFxProgress = 0.0;
      _attackFxController.reset();
      _handleEnemyDefeated();
    }
  }

  String _resolveEnemyStatusInfliction(MultiverseMove move) {
    String statusAfflictText = '';
    if (move.statusEffect != null &&
        PocketBattleStateRegistry.enemyStatus == null) {
      if (move.statusChance >= 1.0 || _rng.nextDouble() < move.statusChance) {
        PocketBattleStateRegistry.enemyStatus = move.statusEffect;
        PocketBattleStateRegistry.enemyFreezeTurns = 0;
        statusAfflictText =
            ' • FOE AFFLICTED WITH ${move.statusEffect!.badgeLabel}!';
      }
    }
    if (move.type == MultiverseSpecialtyType.volcanicForge &&
        PocketBattleStateRegistry.enemyStatus == PocketStatusCondition.frozen) {
      PocketBattleStateRegistry.enemyStatus = null;
      statusAfflictText = ' • FOE THAWED BY MAGMA!';
    }
    return statusAfflictText;
  }

  void _recordPlayerMoveOutcome({
    required MultiverseFerrisId attacker,
    required int stage,
    required MultiverseMove move,
    required int dmg,
    required int healedHp,
    required bool isSupportMove,
    required bool isSpecialMove,
    required bool isOverdriveHit,
    required double typeMult,
    required String statusAfflictText,
    required bool isSecondBeat,
  }) {
    final String enemyPrefix = isSecondBeat && _lastEnemyBeatSummary != null
        ? '$_lastEnemyBeatSummary • '
        : '';
    if (isSupportMove) {
      final int effectiveAtkBuffPct =
          (move.atkBuff * PocketBattleConstants.atkBuffStepMultiplier * 100)
              .round();
      final String atkTag =
          effectiveAtkBuffPct > 0 ? ' • +$effectiveAtkBuffPct% ATK!' : '';
      _combatFloaters.add(PocketCombatFloater(
        text: '+$healedHp HP',
        color: const Color(0xFF22C55E),
        isPlayerTarget: true,
      ));
      _lastPlayerBeatSummary =
          '${attacker.stageNameFor(stage)} USED ${move.name} (+$healedHp HP$atkTag)';
      _combatPopupText = '+$healedHp HP$atkTag';
      _battleLog =
          '$enemyPrefix${attacker.stageNameFor(stage)} USED ${move.name}! RESTORED +$healedHp HP$atkTag$statusAfflictText';
      return;
    }

    _combatFloaters.add(PocketCombatFloater(
      text: '-$dmg',
      color: isOverdriveHit
          ? const Color(0xFFFACC15)
          : (typeMult > PocketBattleConstants.superEffectiveThreshold
              ? const Color(0xFFF97316)
              : (typeMult < PocketBattleConstants.notVeryEffectiveThreshold
                  ? const Color(0xFF94A3B8)
                  : const Color(0xFFEF4444))),
      badgeText: isOverdriveHit
          ? '★ CRIT!'
          : (typeMult > PocketBattleConstants.superEffectiveThreshold
              ? 'SUPER EFFECTIVE!'
              : (typeMult < PocketBattleConstants.notVeryEffectiveThreshold
                  ? 'RESISTED'
                  : null)),
      isPlayerTarget: false,
      scale: isOverdriveHit
          ? 1.35
          : (typeMult > PocketBattleConstants.superEffectiveThreshold
              ? 1.2
              : 1.0),
    ));
    final String effText = isOverdriveHit
        ? ' OVERDRIVE CRIT!'
        : (typeMult > PocketBattleConstants.superEffectiveThreshold
            ? ' IT\'S SUPER EFFECTIVE (2x)!'
            : (typeMult < PocketBattleConstants.notVeryEffectiveThreshold
                ? ' NOT VERY EFFECTIVE (½x).'
                : ''));
    final String spcTag = isSpecialMove ? '[SPECIAL] ' : '';
    final String shortEffTag = isOverdriveHit
        ? ' CRIT'
        : (typeMult > PocketBattleConstants.superEffectiveThreshold
            ? ' 2x'
            : (typeMult < PocketBattleConstants.notVeryEffectiveThreshold
                ? ' ½x'
                : ''));
    _lastPlayerBeatSummary =
        '$spcTag${attacker.stageNameFor(stage)} USED ${move.name} (-$dmg HP$shortEffTag)';
    _combatPopupText = isOverdriveHit
        ? '* SPC OVERDRIVE! -$dmg HP!'
        : '-$dmg HP${typeMult > PocketBattleConstants.superEffectiveThreshold ? ' • 2x SUPER!' : (typeMult < PocketBattleConstants.notVeryEffectiveThreshold ? ' • ½x RESIST' : '')}';
    _battleLog = isSecondBeat && _lastEnemyBeatSummary != null
        ? '$enemyPrefix$_lastPlayerBeatSummary!$statusAfflictText'
        : '$spcTag${attacker.stageNameFor(stage)} USED ${move.name}! -$dmg HP!$effText$statusAfflictText';
  }
}
