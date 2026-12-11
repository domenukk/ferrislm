part of 'ferris_pocket_battle_view.dart';

extension _FerrisPocketBattleShopAndCaptureExt on _FerrisPocketBattleViewState {
  static const double _catchBaseFullHp = 0.18;
  static const double _catchMissingHpScale = 0.68;
  static const double _catchStatusBonus = 0.15;
  static const double _catchHappinessBonus = 0.06;
  static const double _catchSpecMagnetBonus =
      PocketBattleConstants.specMagnetCatchBonus;
  static const double _catchMinClamp = 0.12;
  static const double _catchMaxClamp = 0.95;
  static const double _maxShopCatchBonus = 0.35;
  static const double _kelpTonicHealFraction = 0.60;
  static const double _kelpTonicOverdriveGain = 0.25;

  double _computeLiveCatchRate() {
    final double hpRatio =
        (_enemyHp / math.max(1, _enemyMaxHp)).clamp(0.0, 1.0);
    final double missingHpFrac = 1.0 - hpRatio;
    final FerrisGameState game = ref.read(ferrisGameProvider);
    final double statusBonus =
        PocketBattleStateRegistry.enemyStatus != null ? _catchStatusBonus : 0.0;
    final double happyCatchBoost =
        game.happiness >= 0.75 ? _catchHappinessBonus : 0.0;
    final double specCatchBoost =
        _unlockedSpecs.contains(PocketSpecNodeId.fieldMagnetPod)
            ? _catchSpecMagnetBonus
            : 0.0;
    final double researchCatchBonus = ReefResearchCatalog.catchRateBonus(
      game.researchRank(ReefResearchPerk.pocketCatchBonus),
    );
    final double rawRate = _catchBaseFullHp +
        (missingHpFrac * _catchMissingHpScale) +
        statusBonus +
        _catchBonus.clamp(0.0, _maxShopCatchBonus) +
        happyCatchBoost +
        specCatchBoost +
        researchCatchBonus;
    return rawRate.clamp(_catchMinClamp, _catchMaxClamp);
  }

  int computeLiveCatchPercent() => (_computeLiveCatchRate() * 100.0).round();

  void _useKelpTonicInBattle() {
    if (_isPodWobbling || _turnPhase != PocketBattleTurnPhase.idle) return;
    if (_fieldPotions <= 0) {
      _playCue(FerrisSoundCue.pocketErrorThud);
      _mutate(() {
        _combatPopupText = '! NO TONICS !';
        _battleLog = 'OUT OF KELP TONICS! VISIT SHELL MART TO RESTOCK!';
      });
      return;
    }
    final int maxH = _maxHpFor(_leadFerris);
    final int curH = _currentHpFor(_leadFerris);
    if (curH >= maxH && _overdriveCharge >= 0.99) {
      _playCue(FerrisSoundCue.pocketErrorThud);
      _mutate(() {
        _combatPopupText = 'HP ALREADY FULL!';
        _battleLog =
            '${_leadFerris.stageNameFor(_stageFor(_leadFerris))} IS ALREADY AT FULL HP!';
      });
      return;
    }
    _playCue(FerrisSoundCue.pocketHealChime);
    _mutate(() {
      _turnPhase = PocketBattleTurnPhase.playerAttack;
      _isCombatEngaged = true;
      _inBagMenu = false;
      _inMoveMenu = false;
      _cursorIndex = 0;
      _fieldPotions--;
      final int healAmt = (maxH * _kelpTonicHealFraction).round();
      _partyHp[_leadFerris] = (curH + healAmt).clamp(1, maxH);
      _overdriveCharge =
          (_overdriveCharge + _kelpTonicOverdriveGain).clamp(0.0, 1.0);
      _activeAnimStyle = MoveAnimStyle.healPulse;
      _attackFromPlayer = true;
      _triggerAttackFxPulse();
      _lastPlayerBeatSummary = 'USED KELP TONIC! (+$healAmt HP)';
      _lastEnemyBeatSummary = null;
      _combatPopupText = 'KELP TONIC! +$healAmt HP & +25% SPC!';
      _battleLog =
          'USED KELP TONIC! RESTORED +$healAmt HP ($_fieldPotions TONIC LEFT)!';
    });
    if (_enemyHp > 0 && !_awaitingNextMoveChoice) {
      _scheduleEnemyCounterTurn();
    } else {
      _turnPhase = PocketBattleTurnPhase.idle;
    }
  }

  void _attemptCatchWildFerris() {
    if (_isPodWobbling || _turnPhase != PocketBattleTurnPhase.idle) return;
    if (!_isWildEncounter) {
      _playCue(FerrisSoundCue.pocketErrorThud);
      _mutate(() {
        _combatPopupText = '! CANNOT CATCH !';
        _battleLog = "TRAINER BLOCKED THE POD! YOU CAN'T STEAL A GYM CRAB!";
      });
      return;
    }
    if (_crabPods <= 0) {
      _playCue(FerrisSoundCue.pocketErrorThud);
      _mutate(() => _battleLog = 'OUT OF CRAB-PODS! VISIT SHELL MART!');
      return;
    }
    _playCue(FerrisSoundCue.pocketPodThrow);
    _mutate(() {
      _inBagMenu = false;
      _inMoveMenu = false;
      _cursorIndex = 0;
      _crabPods--;
      _isCombatEngaged = true;
      _podCaptureActive = true;
      _attackFxProgress = 0.0;
      final double catchRate = _computeLiveCatchRate();
      final bool willSucceed = _rng.nextDouble() < catchRate;
      if (_isTestEnv) {
        if (willSucceed) {
          _handleWildCaughtSuccess();
        } else {
          _handleWildCaughtEscape();
        }
      } else {
        _isPodWobbling = true;
        _podWobbleSuccess = willSucceed;
        _combatPopupText = 'THROWING POD (${(catchRate * 100).round()}%)...';
        _battleLog = 'THREW A CRAB-POD AT ${_enemySpecies.displayName}!';
      }
    });
  }

  int _shopCostForItem(BattleShopItemKind item) {
    if (item == BattleShopItemKind.zeroCostPlating) {
      return BattleShopItemKind.zeroCostPlating.costForStep(_defUpgradeSteps);
    }
    if (item == BattleShopItemKind.simdOverclockChip) {
      return BattleShopItemKind.simdOverclockChip.costForStep(_atkUpgradeSteps);
    }
    return item.costBucks;
  }

  bool _isShopItemCapped(BattleShopItemKind item) {
    if (item == BattleShopItemKind.zeroCostPlating) {
      return _defUpgradeSteps >= BattleShopItemKind.maxStatUpgradeSteps;
    }
    if (item == BattleShopItemKind.simdOverclockChip) {
      return _atkUpgradeSteps >= BattleShopItemKind.maxStatUpgradeSteps;
    }
    return false;
  }

  void _buyShopItem(BattleShopItemKind item) {
    if (_isShopItemCapped(item)) {
      _playCue(FerrisSoundCue.pocketErrorThud);
      _mutate(() => _battleLog =
          '${item.name} IS ALREADY AT MAX RANK (${BattleShopItemKind.maxStatUpgradeSteps}/${BattleShopItemKind.maxStatUpgradeSteps})!');
      return;
    }
    final int effectiveCost = _shopCostForItem(item);
    final int sharedShells = ref.read(ferrisGameProvider).computeTokens;
    if (_shellBucks + sharedShells < effectiveCost) {
      _playCue(FerrisSoundCue.pocketErrorThud);
      _mutate(() =>
          _battleLog = 'NEED \$$effectiveCost BUCKS/SHELLS FOR ${item.name}!');
      return;
    }
    int pearlRemainder = 0;
    _mutate(() {
      if (_shellBucks >= effectiveCost) {
        _shellBucks -= effectiveCost;
      } else {
        pearlRemainder = effectiveCost - _shellBucks;
        _shellBucks = 0;
      }
      switch (item) {
        case BattleShopItemKind.kelpPotion:
          final int gainedPotions =
              PocketBattleConstants.kelpTonicBasePackQuantity +
                  ref.read(ferrisGameProvider).pocketExtraPotionUses;
          _fieldPotions += gainedPotions;
          _resetAllPartyHp();
          _playCue(FerrisSoundCue.pocketHealChime);
          _battleLog =
              'TEAM HP 100% RESTORED WITH KELP POTION! (+$gainedPotions TONIC IN BAG)';
        case BattleShopItemKind.masterCrabPod:
          _crabPods += 3;
          _catchBonus = (_catchBonus + 0.12).clamp(0.0, _maxShopCatchBonus);
          _playCue(FerrisSoundCue.pocketPodThrow);
          _battleLog =
              'BOUGHT +3 MASTER PODS (+${(_catchBonus * 100).round()}% CATCH BONUS)!';
        case BattleShopItemKind.zeroCostPlating:
          final double defStepDelta =
              item.bonusIncrementForStep(_defUpgradeSteps);
          _permDefBonus = (_permDefBonus + defStepDelta)
              .clamp(0.0, BattleShopItemKind.maxPermDefBonus);
          _resetAllPartyHp();
          _playCue(FerrisSoundCue.pocketHealChime);
          final int defPct = (defStepDelta * 100).round();
          _battleLog =
              'CARAPACE PLATING EQUIPPED (+$defPct% HP/DEF • $_defUpgradeSteps/${BattleShopItemKind.maxStatUpgradeSteps})!';
        case BattleShopItemKind.simdOverclockChip:
          final double atkStepDelta =
              item.bonusIncrementForStep(_atkUpgradeSteps);
          _permAtkBonus = (_permAtkBonus + atkStepDelta)
              .clamp(0.0, BattleShopItemKind.maxPermAtkBonus);
          _specPoints += 1;
          _playCue(FerrisSoundCue.pocketEvolutionFanfare);
          final int atkPct = (atkStepDelta * 100).round();
          _battleLog =
              'SIMD OVERCLOCK INSTALLED (+$atkPct% ATK & +1 SPEC POINT • $_atkUpgradeSteps/${BattleShopItemKind.maxStatUpgradeSteps})!';
      }
    });
    if (pearlRemainder > 0) {
      ref.read(ferrisGameProvider.notifier).awardPocketBattleOutcome(
            pearlsDelta: -pearlRemainder,
            xpDelta: 0,
            happinessDelta: 0.02,
            statusMessage:
                'Purchased ${item.name} at Shell Mart (-$pearlRemainder Shells)',
          );
    }
  }

  void _buyHeldGearItem(PocketHeldGearItem item) {
    if (_ownedHeldGear.contains(item)) {
      if (_equippedHeldGear[_leadFerris] == item) {
        _playCue(FerrisSoundCue.pocketErrorThud);
        _mutate(() => _battleLog =
            '${item.name} IS ALREADY OWNED & EQUIPPED ON ${_leadFerris.displayName}!');
        return;
      }
      _mutate(() {
        _equippedHeldGear[_leadFerris] = item;
        _playCue(FerrisSoundCue.pocketHealChime);
        _battleLog =
            'EQUIPPED OWNED ${item.name} TO ${_leadFerris.displayName} (FREE)!';
      });
      return;
    }
    final int sharedShells = ref.read(ferrisGameProvider).computeTokens;
    if (_shellBucks + sharedShells < item.costBucks) {
      _mutate(() => _battleLog =
          'NEED \$${item.costBucks} BUCKS/SHELLS FOR ${item.name}!');
      return;
    }
    int pearlRemainder = 0;
    _mutate(() {
      if (_shellBucks >= item.costBucks) {
        _shellBucks -= item.costBucks;
      } else {
        pearlRemainder = item.costBucks - _shellBucks;
        _shellBucks = 0;
      }
      _ownedHeldGear.add(item);
      _equippedHeldGear[_leadFerris] = item;
      _playCue(FerrisSoundCue.pocketEvolutionFanfare);
      _battleLog =
          'PURCHASED & EQUIPPED ${item.name} TO ${_leadFerris.displayName}!';
    });
    if (pearlRemainder > 0) {
      ref.read(ferrisGameProvider.notifier).awardPocketBattleOutcome(
            pearlsDelta: -pearlRemainder,
            xpDelta: 0,
            happinessDelta: 0.02,
            statusMessage:
                'Purchased ${item.name} at Shell Mart (-$pearlRemainder Shells)',
          );
    }
  }
}
