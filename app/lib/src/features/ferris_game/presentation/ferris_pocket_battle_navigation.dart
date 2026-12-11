part of 'ferris_pocket_battle_view.dart';

extension _FerrisPocketBattleNavigationExt on _FerrisPocketBattleViewState {
  void _onPressStart() {
    _update(() {
      _isStartMenuOpen = !_isStartMenuOpen;
      if (_isStartMenuOpen) {
        _startMenuCursorIndex = 0;
      }
    });
    _playSelectBeep();
  }

  void _onPressSelect() {
    if (_isStartMenuOpen) return;
    _playSelectBeep();
    _update(() {
      switch (_mode) {
        case PocketBattleScreenMode.crabdex:
          _dexSubTabIndex = (_dexSubTabIndex == 0) ? 1 : 0;
          _battleLog = _dexSubTabIndex == 0
              ? 'DEX SUB-TAB: [EVO & BIO] (EVOLUTION PATH & LORE)'
              : 'DEX SUB-TAB: [STATS & MOVES] (OFFENSE, DEFENSE & ATTACKS)';
        case PocketBattleScreenMode.specTree:
          _specsSubTabIndex = (_specsSubTabIndex == 0) ? 1 : 0;
          _battleLog = _specsSubTabIndex == 0
              ? 'SPECS SUB-TAB: [TALENTS] (SPEC NODES & PERKS)'
              : 'SPECS SUB-TAB: [LEAGUE] (GYM LEADERS & TOP 4)';
        case PocketBattleScreenMode.battle:
          _isTypeChartOpen = !_isTypeChartOpen;
          _battleLog = _isTypeChartOpen
              ? 'TYPE CHART: [ON] (8-TYPE MATCHUP CHEAT SHEET)'
              : 'TYPE CHART: [OFF]';
        case PocketBattleScreenMode.wildExplore:
          _showMapOverlay = !_showMapOverlay;
          _battleLog = _showMapOverlay
              ? 'MAP OVERLAY: [ON] (GRID COORDS & LANDMARKS)'
              : 'MAP OVERLAY: [OFF]';
        case PocketBattleScreenMode.teamRoster:
          _battleLog = 'CRAB CENTER: SELECT A CREATURE TO DEPLOY AS LEAD!';
        case PocketBattleScreenMode.powerupMart:
          _battleLog = 'SHELL MART: SELECT AN ITEM TO PURCHASE!';
      }
    });
  }

  void _onDpadDirection(int dx, int dy) {
    if (_activeEvolution != null) {
      _dismissEvolution();
      return;
    }
    if (_activeLevelUp != null) {
      _dismissLevelUp();
      return;
    }
    if (_isStarterModalOpen) {
      _starterModalKey.currentState?.handleDirection(dx, dy);
      return;
    }
    final int prevX = _wildPlayerX;
    final int prevY = _wildPlayerY;
    final int prevSteps = _stepCount;
    final PocketBattleScreenMode prevMode = _mode;
    final int prevBucks = _shellBucks;
    final int prevPods = _crabPods;
    final int prevPotions = _fieldPotions;
    final int prevEnemyHp = _enemyHp;
    _update(() => _applyDpadDirection(dx, dy));
    // Avoid disk autosave on cursor-only arrow-key moves; persist only when
    // overworld position, step count, screen mode, resources, or combat state changed.
    if (_wildPlayerX != prevX ||
        _wildPlayerY != prevY ||
        _stepCount != prevSteps ||
        _mode != prevMode ||
        _shellBucks != prevBucks ||
        _crabPods != prevPods ||
        _fieldPotions != prevPotions ||
        _enemyHp != prevEnemyHp) {
      _syncPocketState();
    }
  }

  void _applyDpadDirection(int dx, int dy) {
    if (_isStartMenuOpen) {
      if (dy != 0) {
        _startMenuCursorIndex =
            ((_startMenuCursorIndex + dy) % PocketStartMenuItem.values.length +
                    PocketStartMenuItem.values.length) %
                PocketStartMenuItem.values.length;
        _playSelectBeep();
      }
      return;
    }
    switch (_mode) {
      case PocketBattleScreenMode.wildExplore:
        _dpadWildExplore(dx, dy);
      case PocketBattleScreenMode.crabdex:
        final int total = MultiverseFerrisId.values.length;
        final int delta = dx != 0 ? dx : (dy * 4);
        final int nextIdx =
            ((_selectedDexSpecies.index + delta) % total + total) % total;
        _selectedDexSpecies = MultiverseFerrisId.values[nextIdx];
        _cursorIndex = nextIdx;
        _battleLog =
            'CRABDEX #${nextIdx + 1}: ${_selectedDexSpecies.stageNameFor(_stageFor(_selectedDexSpecies))} (${_selectedDexSpecies.type.matchupSummary})';
        _playSelectBeep();
      case PocketBattleScreenMode.battle:
        int row = _cursorIndex ~/ 2;
        int col = _cursorIndex % 2;
        if (dx != 0) {
          col = (col + dx) % 2;
          if (col < 0) col += 2;
        }
        if (dy != 0) {
          row = (row + dy) % 2;
          if (row < 0) row += 2;
        }
        _cursorIndex = row * 2 + col;
        _playSelectBeep();
      case PocketBattleScreenMode.specTree:
        _dpadSpecTree(dx, dy);
      case PocketBattleScreenMode.teamRoster:
        _dpadTeamRoster(dx, dy);
      case PocketBattleScreenMode.powerupMart:
        final int total =
            BattleShopItemKind.values.length + PocketHeldGearItem.values.length;
        final int delta = dx != 0 ? dx : (dy * 2);
        _cursorIndex = ((_cursorIndex + delta) % total + total) % total;
        if (_cursorIndex < BattleShopItemKind.values.length) {
          final BattleShopItemKind item =
              BattleShopItemKind.values[_cursorIndex];
          _battleLog =
              '${item.name}: \$${item.costBucks} BUCKS • ${item.shortEffect}';
        } else {
          final PocketHeldGearItem gear = PocketHeldGearItem
              .values[_cursorIndex - BattleShopItemKind.values.length];
          _battleLog =
              '${gear.name}: \$${gear.costBucks} BUCKS • ${gear.shortEffect}';
        }
        _playSelectBeep();
    }
  }

  void _enterOverworldLandmark(OverworldLandmarkKind landmark) {
    final int badges = RivalTrainerSpec.defeatedCount(_defeatedTrainerIds);
    if (!landmark.isUnlocked(badges)) {
      _battleLog =
          'LOCKED! ${landmark.name} REQUIRES ${landmark.requiredBadges} GYM BADGES!';
      _playCue(FerrisSoundCue.urchinZap);
      return;
    }
    switch (landmark) {
      case OverworldLandmarkKind.center:
        _resetAllPartyHp();
        _playCue(FerrisSoundCue.pocketHealChime);
        _mode = PocketBattleScreenMode.teamRoster;
        _battleLog = 'ENTERED CRAB CENTER! PARTY HEALED TO 100% HP!';
      case OverworldLandmarkKind.mart:
        _mode = PocketBattleScreenMode.powerupMart;
        _cursorIndex = 0;
        _battleLog = 'ENTERED SHELL MART! BUY PODS, TONICS & UPGRADES!';
      case OverworldLandmarkKind.dexLab:
        _mode = PocketBattleScreenMode.crabdex;
        _battleLog = 'ENTERED PROFESSOR FERRIS CRABDEX LAB!';
      case OverworldLandmarkKind.specs:
        _mode = PocketBattleScreenMode.specTree;
        _specsSubTabIndex = 1;
        _battleLog = 'ENTERED TOP 4 SILICON LEAGUE & TALENT TREE!';
      case OverworldLandmarkKind.gym:
      case OverworldLandmarkKind.abyssGym:
      case OverworldLandmarkKind.volcanicGym:
        final int minIdx = landmark.trainerMinIndex ?? 0;
        final int maxIdx = landmark.trainerMaxIndex ?? minIdx;
        int chosenIdx = minIdx;
        for (int i = minIdx; i <= maxIdx; i++) {
          if (!_defeatedTrainerIds
              .contains(RivalTrainerSpec.allTrainers[i].id)) {
            chosenIdx = i;
            break;
          }
        }
        _startTrainerDuel(chosenIdx);
    }
  }

  void _dpadWildExplore(int dx, int dy) {
    if (dx != 0 || dy != 0) {
      _wildFacingX = dx.clamp(-1, 1);
      _wildFacingY = dy.clamp(-1, 1);
    }
    final (int prevChestX, int prevChestY) = _chestCoords;
    final bool wasChestAvailable = _isOverworldChestAvailable;
    final int targetX = (_wildPlayerX + dx).clamp(0, 6);
    final int targetY = (_wildPlayerY + dy).clamp(0, 3);
    final int badges = RivalTrainerSpec.defeatedCount(_defeatedTrainerIds);
    if (!PocketOverworldLayout.isTileUnlocked(targetX, targetY, badges)) {
      final OverworldLandmarkKind? lockedLandmark =
          OverworldLandmarkKind.findAt(targetX, targetY);
      final PocketOverworldBiome targetBiome =
          PocketOverworldBiome.fromCoordinates(targetX, targetY);
      final int req =
          lockedLandmark != null && !lockedLandmark.isUnlocked(badges)
              ? lockedLandmark.requiredBadges
              : targetBiome.requiredBadges;
      final String targetName =
          lockedLandmark != null && !lockedLandmark.isUnlocked(badges)
              ? lockedLandmark.name
              : targetBiome.name;
      _battleLog =
          'BRIDGE GATE: $targetName REQUIRES $req ${req == 1 ? "BADGE" : "BADGES"}!';
      _playCue(FerrisSoundCue.urchinZap);
      return;
    }

    final bool tappedSameTile =
        targetX == _wildPlayerX && targetY == _wildPlayerY;
    _wildPlayerX = targetX;
    _wildPlayerY = targetY;
    if (!tappedSameTile) {
      _stepCount++;
    }
    _playSelectBeep();

    final OverworldLandmarkKind? landmark =
        OverworldLandmarkKind.findAt(_wildPlayerX, _wildPlayerY);
    if (landmark != null && !tappedSameTile) {
      _enterOverworldLandmark(landmark);
      return;
    }

    if (wasChestAvailable &&
        _wildPlayerX == prevChestX &&
        _wildPlayerY == prevChestY) {
      _claimOverworldTreasureChest();
      return;
    }

    final OverworldRouteRival? rival =
        OverworldRouteRival.findAt(_wildPlayerX, _wildPlayerY);
    if (rival != null &&
        !_defeatedRivalIds.contains(rival.id) &&
        (dx.abs() > 1 || dy.abs() > 1 || tappedSameTile)) {
      _startRouteRivalDuel(rival);
      return;
    }

    // Wild encounters trigger ONLY on Tall Kelp tiles (never on safe town cobblestone roads!)
    if (PocketOverworldLayout.isKelpAt(_wildPlayerX, _wildPlayerY)) {
      if (_isTestEnv
          ? ((_wildPlayerX + _wildPlayerY + _stepCount) % 2 == 0)
          : (_rng.nextDouble() < 0.45)) {
        _spawnWildEncounter();
        return;
      }
      _battleLog =
          'RUSTLING THROUGH TALL KELP ($_wildPlayerX,$_wildPlayerY)...';
    } else {
      final PocketOverworldBiome biome =
          PocketOverworldBiome.fromCoordinates(_wildPlayerX, _wildPlayerY);
      _battleLog = rival != null && !_defeatedRivalIds.contains(rival.id)
          ? '${rival.name} IS HERE! PRESS [A] TO CHALLENGE!'
          : '${biome.name}: WALK INTO TALL KELP OR ENTER A BUILDING!';
    }
  }

  void _interactOverworldAtOrFaced() {
    final int facedX = (_wildPlayerX + _wildFacingX).clamp(0, 6);
    final int facedY = (_wildPlayerY + _wildFacingY).clamp(0, 3);
    final (int cx, int cy) = _chestCoords;

    // 1. Faced landmark or current landmark
    final OverworldLandmarkKind? landmark =
        OverworldLandmarkKind.findAt(facedX, facedY) ??
            OverworldLandmarkKind.findAt(_wildPlayerX, _wildPlayerY);
    if (landmark != null) {
      _mutate(() => _enterOverworldLandmark(landmark));
      return;
    }

    // 2. Faced treasure chest or current treasure chest
    if (_isOverworldChestAvailable &&
        ((facedX == cx && facedY == cy) ||
            (_wildPlayerX == cx && _wildPlayerY == cy))) {
      _mutate(_claimOverworldTreasureChest);
      return;
    }

    // 3. Faced or current undefeated Route Rival NPC
    final OverworldRouteRival? rawFacedRival =
        OverworldRouteRival.findAt(facedX, facedY);
    final OverworldRouteRival? rawOnRival =
        OverworldRouteRival.findAt(_wildPlayerX, _wildPlayerY);
    final OverworldRouteRival? rival = (rawFacedRival != null &&
            !_defeatedRivalIds.contains(rawFacedRival.id))
        ? rawFacedRival
        : ((rawOnRival != null && !_defeatedRivalIds.contains(rawOnRival.id))
            ? rawOnRival
            : null);
    if (rival != null) {
      _startRouteRivalDuel(rival);
      return;
    }

    // 4. Standing in Tall Kelp -> actively search for a wild crab!
    if (PocketOverworldLayout.isKelpAt(_wildPlayerX, _wildPlayerY)) {
      _spawnWildEncounter();
      return;
    }

    // 5. Safe cobblestone town road -> helpful guidance (never spawns wild monster on road!)
    _mutate(() {
      _battleLog =
          'Walk into Tall Kelp to battle & catch, or face a building & press [A]!';
    });
  }

  void _dpadSpecTree(int dx, int dy) {
    final int maxItems = _specsSubTabIndex == 0
        ? PocketSpecNodeId.values.length
        : RivalTrainerSpec.allTrainers.length;
    final int delta = dx != 0 ? dx : (dy * 2);
    _cursorIndex = ((_cursorIndex + delta) % maxItems + maxItems) % maxItems;
    if (_specsSubTabIndex == 1) {
      final RivalTrainerSpec trainer = RivalTrainerSpec
          .allTrainers[_cursorIndex % RivalTrainerSpec.allTrainers.length];
      _battleLog =
          'TRAINER ${_cursorIndex + 1}/8: ${trainer.name} (${trainer.badgeName})';
    } else {
      final PocketSpecNodeId node = PocketSpecNodeId
          .values[_cursorIndex % PocketSpecNodeId.values.length];
      _battleLog = 'SPEC NODE: ${node.title} (${node.shortEffect})';
    }
    _playSelectBeep();
  }

  void _dpadTeamRoster(int dx, int dy) {
    final int total = MultiverseFerrisId.values.length;
    final int delta = dx != 0 ? dx : (dy * 3);
    _cursorIndex = ((_cursorIndex + delta) % total + total) % total;
    final MultiverseFerrisId picked = MultiverseFerrisId.values[_cursorIndex];
    final bool isCaught = _caughtRoster.contains(picked);
    final int hp = _currentHpFor(picked);
    final int maxHp = _maxHpFor(picked);
    _battleLog = isCaught
        ? '${picked.displayName}: HP $hp/$maxHp (LV.${_levelFor(picked)})'
        : '${picked.displayName}: NOT CAUGHT YET';
    _playSelectBeep();
  }

  void _onPressA() {
    if (_activeEvolution != null) {
      _dismissEvolution();
      return;
    }
    if (_activeLevelUp != null) {
      _dismissLevelUp();
      return;
    }
    if (_isStarterModalOpen) {
      _starterModalKey.currentState?.handlePressA();
      return;
    }
    if (_isStartMenuOpen) {
      _handleStartMenuSelection();
      return;
    }
    if (_mode == PocketBattleScreenMode.battle &&
        _turnPhase != PocketBattleTurnPhase.idle) {
      return;
    }

    switch (_mode) {
      case PocketBattleScreenMode.battle:
        _handleBattlePressA();
      case PocketBattleScreenMode.wildExplore:
        _interactOverworldAtOrFaced();
      case PocketBattleScreenMode.crabdex:
        _evolveSpecies(_selectedDexSpecies);
      case PocketBattleScreenMode.specTree:
        if (_specsSubTabIndex == 0) {
          _unlockSpecNode(PocketSpecNodeId
              .values[_cursorIndex % PocketSpecNodeId.values.length]);
        } else {
          _startTrainerDuel(_cursorIndex % RivalTrainerSpec.allTrainers.length);
        }
      case PocketBattleScreenMode.teamRoster:
        _handleTeamRosterPressA();
      case PocketBattleScreenMode.powerupMart:
        final int total =
            BattleShopItemKind.values.length + PocketHeldGearItem.values.length;
        final int idx = ((_cursorIndex % total) + total) % total;
        if (idx < BattleShopItemKind.values.length) {
          _buyShopItem(BattleShopItemKind.values[idx]);
        } else {
          _buyHeldGearItem(
            PocketHeldGearItem.values[idx - BattleShopItemKind.values.length],
          );
        }
    }
  }

  void _handleStartMenuSelection() {
    _playSelectBeep();
    _update(() {
      _isStartMenuOpen = false;
      final PocketStartMenuItem item = PocketStartMenuItem
          .values[_startMenuCursorIndex % PocketStartMenuItem.values.length];
      if ((_isLockedInTrainerBattle || _isCombatEngaged) &&
          item != PocketStartMenuItem.party &&
          item != PocketStartMenuItem.bag &&
          item != PocketStartMenuItem.close) {
        _combatPopupText = '! LOCKED IN BATTLE!';
        _battleLog = _isWildEncounter
            ? "CANNOT LEAVE MID-BATTLE! USE [RUN] TO FLEE OR FINISH THE FIGHT!"
            : "NO RUNNING FROM A TRAINER BATTLE! WIN OR SWITCH PARTY CRAB!";
        _playCue(FerrisSoundCue.pocketErrorThud);
        return;
      }
      switch (item) {
        case PocketStartMenuItem.party:
          _mode = PocketBattleScreenMode.teamRoster;
          _battleLog = _inActiveBattle
              ? 'BATTLE PARTY: TAP A CONSCIOUS CRAB TO TAG IN!'
              : 'CRAB CENTER: SWAP PARTY OR HEAL FREE!';
        case PocketStartMenuItem.bag:
          if (_mode == PocketBattleScreenMode.battle && _inActiveBattle) {
            _inBagMenu = true;
            _inMoveMenu = false;
            _cursorIndex = 0;
            _battleLog =
                'BAG: CRAB PODS ($_crabPods) • KELP TONICS ($_fieldPotions)';
          } else {
            _mode = PocketBattleScreenMode.powerupMart;
            _cursorIndex = 0;
            _battleLog = 'SHELL MART & BAG: BUY PODS, TONICS & HELD GEAR!';
          }
        case PocketStartMenuItem.crabdex:
          _mode = PocketBattleScreenMode.crabdex;
          _battleLog = 'CRABDEX: INSPECT 12 REEF SPECIES & EVOLVE.';
        case PocketStartMenuItem.badgesTalents:
          _mode = PocketBattleScreenMode.specTree;
          _specsSubTabIndex = 0;
          _battleLog = 'BADGES & TALENTS: SPEND SP OR CHALLENGE LEAGUE GYMS.';
        case PocketStartMenuItem.newJourney:
          _isStarterModalOpen = true;
        case PocketStartMenuItem.close:
          break;
      }
    });
    _syncPocketState();
  }

  void _handleBattlePressA() {
    if (_awaitingNextMoveChoice || _enemyHp <= 0) {
      switch (_cursorIndex % 4) {
        case 0:
          _update(() {
            _awaitingNextMoveChoice = false;
            _mode = PocketBattleScreenMode.wildExplore;
          });
        case 1:
          _update(() {
            _awaitingNextMoveChoice = false;
            _mode = PocketBattleScreenMode.powerupMart;
            _cursorIndex = 0;
            _battleLog = 'WELCOME TO THE SHELL MART! BUY TONICS, PODS & GEAR!';
          });
        case 2:
          _startTrainerDuel();
        case 3:
          _spawnWildEncounter();
      }
      return;
    }
    if (_inMoveMenu) {
      final int slot = _cursorIndex % 4;
      if (slot >= _displayedBattleMoves.length) {
        _closeMoveMenu();
        return;
      }
      _executePlayerMove(_rawMoveIndexForDisplayedSlot(slot));
      return;
    }
    if (_inBagMenu) {
      switch (_cursorIndex % 4) {
        case 0:
          _attemptCatchWildFerris();
        case 1:
          _useKelpTonicInBattle();
        case 2:
          _mutate(() {
            _inBagMenu = false;
            _mode = PocketBattleScreenMode.teamRoster;
            _battleLog = _inActiveBattle
                ? 'BATTLE PARTY: TAG IN A CONSCIOUS PARTY CRAB!'
                : 'CRAB CENTER: SWAP PARTY OR HEAL FREE!';
          });
        case 3:
          _mutate(() {
            _inBagMenu = false;
            _cursorIndex = 1;
            _battleLog =
                'WHAT WILL ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} DO?';
          });
      }
      return;
    }
    switch (_cursorIndex % 4) {
      case 0:
        _update(() {
          _inMoveMenu = true;
          _inBagMenu = false;
          _cursorIndex = 0;
          _battleLog =
              'CHOOSE A MOVE FOR ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} (${_leadFerris.type.label})!';
        });
      case 1:
        _update(() {
          _inBagMenu = true;
          _inMoveMenu = false;
          _cursorIndex = 0;
          _battleLog = _isWildEncounter
              ? 'BAG: CRAB POD (${computeLiveCatchPercent()}%) OR KELP TONIC (+60% HP)!'
              : 'BAG: KELP TONIC (+60% HP) AVAILABLE!';
        });
      case 2:
        _update(() {
          _mode = PocketBattleScreenMode.teamRoster;
          _battleLog = _inActiveBattle
              ? 'BATTLE PARTY: SELECT A LIVING CRAB TO TAG IN!'
              : 'CRAB CENTER PC: SWAP PARTY CRABS OR HEAL FREE!';
        });
      case 3:
        _fleeWildEncounter();
    }
  }

  void _handleTeamRosterPressA() {
    final MultiverseFerrisId picked = MultiverseFerrisId
        .values[_cursorIndex % MultiverseFerrisId.values.length];
    if (!_caughtRoster.contains(picked)) {
      return;
    }
    if (_currentHpFor(picked) <= 0) {
      _update(() {
        _battleLog =
            '${picked.displayName} HAS 0 HP! CHOOSE A CONSCIOUS PARTY CRAB!';
      });
      return;
    }
    final MultiverseFerrisId prevLead = _leadFerris;
    bool didSwitchInBattle = false;
    _update(() {
      if (!_activeParty.contains(picked)) {
        if (_isLockedInTrainerBattle) {
          _battleLog =
              "CAN'T ACCESS PC STORAGE MID-TRAINER DUEL! PICK AN ACTIVE PARTY CRAB!";
          _playCue(FerrisSoundCue.pocketErrorThud);
          return;
        }
        if (_activeParty.length >= PocketBattleConstants.maxActivePartySize) {
          _activeParty[_activeLeadIdx] = picked;
        } else {
          _activeParty.add(picked);
        }
      }
      _activeLeadIdx = _activeParty.indexOf(picked);
      final bool switched = _leadFerris != prevLead;
      final String hazardText =
          _inActiveBattle && switched ? _applyPlayerSwitchIn(_leadFerris) : '';
      if (_inActiveBattle && switched) {
        _isCombatEngaged = true;
        didSwitchInBattle = true;
        _lastPlayerBeatSummary =
            'TAGGED IN ${picked.stageNameFor(_stageFor(picked))}!$hazardText';
        _lastEnemyBeatSummary = null;
      }
      _battleLog = _inActiveBattle
          ? 'GO ${picked.stageNameFor(_stageFor(picked))}! TAGGED INTO BATTLE!$hazardText'
          : '${picked.displayName} SET AS LEAD FIGHTER!$hazardText';
      _mode = _inActiveBattle
          ? PocketBattleScreenMode.battle
          : PocketBattleScreenMode.wildExplore;
    });
    _syncPocketState();
    if (didSwitchInBattle) {
      _scheduleEnemyCounterTurn();
    }
  }

  void _onPressB() {
    if (_activeEvolution != null) {
      _dismissEvolution();
      return;
    }
    if (_activeLevelUp != null) {
      _dismissLevelUp();
      return;
    }
    if (_isStarterModalOpen) {
      _starterModalKey.currentState?.handlePressB();
      return;
    }
    _update(() {
      if (_isStartMenuOpen) {
        _isStartMenuOpen = false;
        _playSelectBeep();
        return;
      }
      if (_isTypeChartOpen) {
        _isTypeChartOpen = false;
        _playSelectBeep();
        return;
      }
      if (_showMapOverlay) {
        _showMapOverlay = false;
        _playSelectBeep();
        return;
      }
      if (_inMoveMenu || _inBagMenu) {
        _inMoveMenu = false;
        _inBagMenu = false;
        _cursorIndex = 0;
        _playSelectBeep();
        _battleLog =
            'WHAT WILL ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} DO?';
      } else if (_mode != PocketBattleScreenMode.battle) {
        if (_inActiveBattle || _isCombatEngaged || _isLockedInTrainerBattle) {
          _mode = PocketBattleScreenMode.battle;
          _battleLog = _isWildEncounter
              ? 'WILD ${_enemySpecies.stageNameFor(_enemyEvolutionStage)}! WHAT WILL ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} DO?'
              : 'TRAINER DUEL VS ${_enemySpecies.stageNameFor(_enemyEvolutionStage)}! CHOOSE YOUR ACTION!';
        } else {
          _mode = PocketBattleScreenMode.wildExplore;
          _battleLog =
              'Walk into Tall Kelp to battle & catch, or visit Gym #1!';
        }
      } else if (_inActiveBattle) {
        // Authentic Pokémon rule: pressing B/Escape on root battle menu moves cursor to RUN (never instant-flees!).
        _cursorIndex = 3;
        _playSelectBeep();
        _battleLog = _isWildEncounter
            ? 'CURSOR ON [RUN] — PRESS [A] TO FLEE!'
            : "NO RUNNING FROM A TRAINER BATTLE! FIGHT OR SWITCH CRAB!";
      }
    });
  }

  void _startNewJourneyWithStarter(MultiverseFerrisId starter) {
    _update(() {
      _hasChosenStarter = true;
      _isStarterModalOpen = false;
      _isStartMenuOpen = false;
      _showMapOverlay = false;
      _isPodWobbling = false;
      _podCaptureActive = false;
      _isCombatEngaged = false;
      _awaitingNextMoveChoice = false;
      _inMoveMenu = false;
      _inBagMenu = false;
      _isTypeChartOpen = false;
      _attackFxProgress = 0.0;
      _attackFxController.reset();
      _screenShakeIntensity = 0.0;
      _combatPopupText = null;
      _combatFloaters.clear();
      _activeRouteRival = null;
      _isRematchBattle = false;
      _isWildEncounter = true;
      _trainerIndex = -1;
      _trainerCrabIndex = 0;
      _trainerPartyHp.clear();
      _trainerPartyMaxHp.clear();
      _pendingSecondBeatPlayerMoveIdx = null;
      _activeLevelUp = null;
      _activeEvolution = null;
      _pendingLevelUps.clear();
      _pendingEvolutions.clear();
      _aiHasSwitchedThisBattle = false;
      _borrowAmuletConsumedThisBattle = false;
      _aegisDropGuardConsumedThisBattle = false;
      _battleAtkBuff = 0.0;
      _enemyBattleAtkBuff = 0.0;
      _battleTurnCount = 0;
      _lastEnemyMoveName = null;
      _lastPlayerBeatSummary = null;
      _lastEnemyBeatSummary = null;
      _isCurrentWildShiny = false;
      _wildEncounterCounter = 0;
      _lastAiSwapTurn = -1;
      _shellBucks = PocketJourneyConstants.initialShellBucks;
      _crabPods = PocketJourneyConstants.initialCrabPods;
      _fieldPotions = PocketJourneyConstants.initialFieldPotions;
      _specPoints = PocketJourneyConstants.initialSpecPoints;
      _gymsDefeated = 0;
      _defeatedTrainerIds.clear();
      _defeatedRivalIds.clear();
      _shinyCaughtSpecies.clear();
      _claimedMilestones.clear();
      _unlockedSpecs.clear();
      _elementalMasteryRank = 0;
      _elementalMasteryRanks.clear();
      _ownedHeldGear.clear();
      _equippedHeldGear.clear();
      _permAtkBonus = 0.0;
      _permDefBonus = 0.0;
      _catchBonus = 0.0;
      _wildPlayerX = PocketJourneyConstants.initialPlayerX;
      _wildPlayerY = PocketJourneyConstants.initialPlayerY;
      _wildFacingX = 0;
      _wildFacingY = 1;
      _stepCount = 0;
      _lastChestClaimedStep = null;
      _enemyHp = 0;
      _turnSequenceTimer?.cancel();
      _turnSequenceTimer = null;
      _turnPhase = PocketBattleTurnPhase.idle;
      _activeParty
        ..clear()
        ..add(starter);
      _activeLeadIdx = 0;
      _selectedDexSpecies = starter;
      _caughtRoster
        ..clear()
        ..add(starter);
      _seenRoster
        ..clear()
        ..add(starter);
      for (final s in MultiverseFerrisId.values) {
        _evolutionStages[s] = 1;
        _creatureLevels[s] = PocketJourneyConstants.starterLevel;
        _creatureXp[s] = 0;
      }
      PocketBattleStateRegistry.reset(seededRandom: widget.random);
      _resetAllPartyHp();
      _lastActivePlayerSpecies = starter;
      _overdriveCharge = 0.0;
      _mode = PocketBattleScreenMode.wildExplore;
      _battleLog = 'Walk into Tall Kelp to battle & catch, or visit Gym #1!';
    });
    _syncPocketState();
    _playCue(FerrisSoundCue.pocketEvolutionFanfare);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) _focusNode.requestFocus();
    });
  }

  bool get _isAtRootWildExploreWithNoOverlay =>
      _mode == PocketBattleScreenMode.wildExplore &&
      _activeEvolution == null &&
      _activeLevelUp == null &&
      !_isStarterModalOpen &&
      !_isStartMenuOpen &&
      !_isTypeChartOpen &&
      !_showMapOverlay;

  KeyEventResult _handleKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return KeyEventResult.ignored;
    }
    final key = event.logicalKey;
    if (key == LogicalKeyboardKey.arrowLeft || key == LogicalKeyboardKey.keyA) {
      _onDpadDirection(-1, 0);
    } else if (key == LogicalKeyboardKey.arrowRight ||
        key == LogicalKeyboardKey.keyD) {
      _onDpadDirection(1, 0);
    } else if (key == LogicalKeyboardKey.arrowUp ||
        key == LogicalKeyboardKey.keyW) {
      _onDpadDirection(0, -1);
    } else if (key == LogicalKeyboardKey.arrowDown ||
        key == LogicalKeyboardKey.keyS) {
      _onDpadDirection(0, 1);
    } else if (key == LogicalKeyboardKey.enter ||
        key == LogicalKeyboardKey.space ||
        key == LogicalKeyboardKey.keyZ) {
      _onPressA();
    } else if (key == LogicalKeyboardKey.escape ||
        key == LogicalKeyboardKey.backspace ||
        key == LogicalKeyboardKey.keyX) {
      if (key == LogicalKeyboardKey.escape &&
          _isAtRootWildExploreWithNoOverlay) {
        return KeyEventResult.ignored;
      }
      _onPressB();
    } else if (key == LogicalKeyboardKey.tab ||
        key == LogicalKeyboardKey.keyC) {
      _onPressSelect();
    } else if (key == LogicalKeyboardKey.keyV ||
        key == LogicalKeyboardKey.keyP ||
        key == LogicalKeyboardKey.keyM ||
        key == LogicalKeyboardKey.shiftRight) {
      _onPressStart();
    } else {
      return KeyEventResult.ignored;
    }
    return KeyEventResult.handled;
  }
}
