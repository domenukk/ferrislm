part of 'ferris_pocket_battle_view.dart';

extension _FerrisPocketBattleStateAndEncountersExt
    on _FerrisPocketBattleViewState {
  static const List<String> _pocketRpgKeys = <String>[
    'hasChosenStarter',
    'shellBucks',
    'crabPods',
    'fieldPotions',
    'specPoints',
    'gymsDefeated',
    'activeLeadIdx',
    'wildPlayerX',
    'wildPlayerY',
    'overworldStepCount',
    'chestCooldownStepsRemaining',
    'permAtkBonus',
    'permDefBonus',
    'catchBonus',
    'elementalMasteryRank',
    'elementalMasteryRanks',
    'ownedHeldGear',
    'equippedHeldGear',
    'caughtRoster',
    'seenRoster',
    'activeParty',
    'evolutionStages',
    'creatureLevels',
    'creatureXp',
    'partyHp',
    'unlockedSpecs',
    'defeatedTrainerIds',
    'defeatedRivalIds',
    'shinyCaughtSpecies',
    'claimedMilestones',
  ];

  Object? _canonicalizeForFingerprint(Object? value) {
    if (value is Map) {
      final List<String> keys = value.keys.map((Object? k) => '$k').toList()
        ..sort();
      return <String, Object?>{
        for (final String k in keys) k: _canonicalizeForFingerprint(value[k]),
      };
    }
    if (value is List) {
      return value.map(_canonicalizeForFingerprint).toList(growable: false);
    }
    return value;
  }

  String _pocketRpgFingerprint(Map<String, Object?> snap) {
    final Map<String, Object?> subset = <String, Object?>{};
    for (final String key in _pocketRpgKeys) {
      if (snap.containsKey(key)) {
        subset[key] = _canonicalizeForFingerprint(snap[key]);
      }
    }
    return jsonEncode(subset);
  }

  void _resetPocketRuntimeStateToDefaults() {
    _turnSequenceTimer?.cancel();
    _turnSequenceTimer = null;
    _attackFxController.reset();
    _modeVal = PocketBattleScreenMode.wildExplore;
    _hasChosenStarter = false;
    _inMoveMenu = false;
    _inBagMenu = false;
    _cursorIndex = 0;
    _isStartMenuOpen = false;
    _startMenuCursorIndex = 0;
    _dexSubTabIndex = 0;
    _specsSubTabIndex = 0;
    _isTypeChartOpen = false;
    _showMapOverlay = false;
    _shellBucks = PocketJourneyConstants.initialShellBucks;
    _crabPods = PocketJourneyConstants.initialCrabPods;
    _fieldPotions = PocketJourneyConstants.initialFieldPotions;
    _specPoints = PocketJourneyConstants.initialSpecPoints;
    _permAtkBonus = 0.0;
    _permDefBonus = 0.0;
    _catchBonus = 0.0;
    _battleAtkBuff = 0.0;
    _elementalMasteryRank = 0;
    _elementalMasteryRanks.clear();
    _ownedHeldGear.clear();
    _equippedHeldGear.clear();
    _seenRoster
      ..clear()
      ..add(MultiverseFerrisId.primeFerris);
    _caughtRoster
      ..clear()
      ..add(MultiverseFerrisId.primeFerris);
    _activeParty
      ..clear()
      ..add(MultiverseFerrisId.primeFerris);
    _activeLeadIdx = 0;
    _selectedDexSpecies = MultiverseFerrisId.primeFerris;
    _isStarterModalOpen = false;
    _partyHp.clear();
    for (final s in MultiverseFerrisId.values) {
      _evolutionStages[s] = 1;
      _creatureLevels[s] = PocketJourneyConstants.starterLevel;
      _creatureXp[s] = 0;
    }
    _unlockedSpecs.clear();
    _defeatedTrainerIds.clear();
    _defeatedRivalIds.clear();
    _shinyCaughtSpecies.clear();
    _claimedMilestones.clear();
    _activeRouteRival = null;
    _isRematchBattle = false;
    _pendingSecondBeatPlayerMoveIdx = null;
    _turnPhase = PocketBattleTurnPhase.idle;
    _activeLevelUp = null;
    _activeEvolution = null;
    _pendingLevelUps.clear();
    _pendingEvolutions.clear();
    _aiHasSwitchedThisBattle = false;
    _borrowAmuletConsumedThisBattle = false;
    _aegisDropGuardConsumedThisBattle = false;
    _enemyBattleAtkBuff = 0.0;
    _battleTurnCount = 0;
    _lastEnemyMoveName = null;
    _lastPlayerBeatSummary = null;
    _lastEnemyBeatSummary = null;
    _isCurrentWildShiny = false;
    _wildEncounterCounter = 0;
    _lastAiSwapTurn = -1;
    _trainerPartyHp.clear();
    _trainerPartyMaxHp.clear();
    _isWildEncounter = true;
    _trainerIndex = -1;
    _trainerCrabIndex = 0;
    _enemySpecies = MultiverseFerrisId.unsafeFerris;
    _enemyHp = 0;
    _enemyMaxHp = 88;
    _enemyLevel = PocketJourneyConstants.starterLevel;
    _enemyEvolutionStage = 1;
    _overdriveCharge = 0.0;
    _attackFxProgress = 0.0;
    _attackFromPlayer = true;
    _activeAnimStyle = MoveAnimStyle.rustClawSlash;
    _podCaptureActive = false;
    _awaitingNextMoveChoice = false;
    _isCombatEngaged = false;
    _gymsDefeated = 0;
    _screenShakeIntensity = 0.0;
    _combatFloaters.clear();
    _isPodWobbling = false;
    _podWobbleSuccess = false;
    _combatPopupText = null;
    _battleLog = 'Walk into Tall Kelp to battle & catch, or visit Gym #1!';
    _wildPlayerX = PocketJourneyConstants.initialPlayerX;
    _wildPlayerY = PocketJourneyConstants.initialPlayerY;
    _wildFacingX = 0;
    _wildFacingY = 1;
    _stepCount = 0;
    _lastChestClaimedStep = null;
    PocketBattleStateRegistry.reset(seededRandom: widget.random);
    _resetAllPartyHp();
  }

  void _resetAndHydratePocketState(Map<String, Object?> snap) {
    _resetPocketRuntimeStateToDefaults();
    _hydratePocketState(snap);
    if (!_hasChosenStarter &&
        _activeParty.length == 1 &&
        _activeParty.first == MultiverseFerrisId.primeFerris &&
        _caughtRoster.length == 1 &&
        _defeatedTrainerIds.isEmpty) {
      _modeVal = PocketBattleScreenMode.wildExplore;
      _isStarterModalOpen = true;
    }
    _lastActivePlayerSpecies = _leadFerris;
    _overdriveCharge = _startingOverdriveForLead;
  }

  void _hydratePocketState(Map<String, Object?> snap) {
    if (snap.isEmpty) return;
    final Object? rawChosen = snap['hasChosenStarter'];
    if (rawChosen is bool) {
      _hasChosenStarter = rawChosen;
    } else {
      // Other tabs (Daily Quests, Sanctuary, Logbook) store metadata inside
      // pocketRpgState before Pocket Crabs is ever opened; only treat as an
      // existing legacy Pocket journey when actual Pocket RPG keys are saved.
      final bool hasLegacyPocketSave = snap.containsKey('activeParty') ||
          snap.containsKey('caughtRoster') ||
          snap.containsKey('shellBucks') ||
          snap.containsKey('gymsDefeated');
      _hasChosenStarter = hasLegacyPocketSave;
    }
    _shellBucks =
        safeJsonInt(snap['shellBucks'], _shellBucks, min: 0, max: 9999999);
    _crabPods = safeJsonInt(snap['crabPods'], _crabPods, min: 0, max: 9999);
    _fieldPotions =
        safeJsonInt(snap['fieldPotions'], _fieldPotions, min: 0, max: 9999);
    _specPoints =
        safeJsonInt(snap['specPoints'], _specPoints, min: 0, max: 999);
    _gymsDefeated =
        safeJsonInt(snap['gymsDefeated'], _gymsDefeated, min: 0, max: 8);
    _activeLeadIdx =
        safeJsonInt(snap['activeLeadIdx'], _activeLeadIdx, min: 0, max: 99);
    _wildPlayerX =
        safeJsonInt(snap['wildPlayerX'], _wildPlayerX, min: 0, max: 6);
    _wildPlayerY =
        safeJsonInt(snap['wildPlayerY'], _wildPlayerY, min: 0, max: 3);
    _stepCount = safeJsonInt(snap['overworldStepCount'], _stepCount,
        min: 0, max: 9999999);
    final int chestCooldown = safeJsonInt(
      snap['chestCooldownStepsRemaining'],
      0,
      min: 0,
      max: _FerrisPocketBattleViewState.chestRespawnCooldownSteps,
    );
    _lastChestClaimedStep = chestCooldown > 0
        ? _stepCount -
            (_FerrisPocketBattleViewState.chestRespawnCooldownSteps -
                chestCooldown)
        : null;
    _permAtkBonus = safeJsonDouble(
      snap['permAtkBonus'],
      _permAtkBonus,
      min: 0.0,
      max: BattleShopItemKind.maxPermAtkBonus,
    );
    _permDefBonus = safeJsonDouble(
      snap['permDefBonus'],
      _permDefBonus,
      min: 0.0,
      max: BattleShopItemKind.maxPermDefBonus,
    );
    _catchBonus = safeJsonDouble(
      snap['catchBonus'],
      _catchBonus,
      min: 0.0,
      max: 0.35,
    );
    _elementalMasteryRank = safeJsonInt(
      snap['elementalMasteryRank'],
      _elementalMasteryRank,
      min: 0,
      max: _FerrisPocketBattleViewState.maxElementalMasteryRank,
    );

    _hydrateRostersAndCreatureMaps(snap);
    _hydrateSpecsMasteryAndGear(snap);

    final int hydratedBadges =
        RivalTrainerSpec.defeatedCount(_defeatedTrainerIds);
    if (!PocketOverworldLayout.isTileUnlocked(
      _wildPlayerX,
      _wildPlayerY,
      hydratedBadges,
    )) {
      _wildPlayerX = PocketJourneyConstants.initialPlayerX;
      _wildPlayerY = PocketJourneyConstants.initialPlayerY;
    }

    _resetAllPartyHp();
    final rawPartyHp = snap['partyHp'];
    if (rawPartyHp is Map) {
      for (final s in MultiverseFerrisId.values) {
        final v = rawPartyHp[s.wireName];
        if (v != null) {
          _partyHp[s] = safeJsonInt(
            v,
            _maxHpFor(s),
            min: 0,
            max: _maxHpFor(s),
          );
        }
      }
    }
    _activeLeadIdx = _activeLeadIdx.clamp(0, _activeParty.length - 1);
    if (_currentHpFor(_leadFerris) <= 0) {
      final int aliveIdx =
          _activeParty.indexWhere((id) => _currentHpFor(id) > 0);
      if (aliveIdx >= 0) {
        _activeLeadIdx = aliveIdx;
      } else {
        _partyHp[_leadFerris] = _maxHpFor(_leadFerris);
      }
    }
  }

  void _hydrateRostersAndCreatureMaps(Map<String, Object?> snap) {
    final rawCaught = snap['caughtRoster'];
    if (rawCaught is List) {
      final Set<MultiverseFerrisId> parsedCaught = <MultiverseFerrisId>{};
      for (final Object? entry in rawCaught) {
        if (entry is String) {
          final MultiverseFerrisId? parsed =
              MultiverseFerrisId.tryParseWireName(entry);
          if (parsed != null) {
            parsedCaught.add(parsed);
          }
        }
      }
      if (parsedCaught.isNotEmpty) {
        _caughtRoster
          ..clear()
          ..addAll(parsedCaught);
      }
    }
    final rawSeen = snap['seenRoster'];
    if (rawSeen is List) {
      final Set<MultiverseFerrisId> parsedSeen = <MultiverseFerrisId>{};
      for (final Object? entry in rawSeen) {
        if (entry is String) {
          final MultiverseFerrisId? parsed =
              MultiverseFerrisId.tryParseWireName(entry);
          if (parsed != null) {
            parsedSeen.add(parsed);
          }
        }
      }
      if (parsedSeen.isNotEmpty) {
        _seenRoster
          ..clear()
          ..addAll(parsedSeen);
      }
    }
    final rawParty = snap['activeParty'];
    if (rawParty is List && rawParty.isNotEmpty) {
      final List<MultiverseFerrisId> parsedParty = <MultiverseFerrisId>[];
      final Set<MultiverseFerrisId> seenInParty = <MultiverseFerrisId>{};
      for (final Object? entry in rawParty) {
        if (parsedParty.length >= PocketBattleConstants.maxActivePartySize) {
          break;
        }
        if (entry is String) {
          final MultiverseFerrisId? parsed =
              MultiverseFerrisId.tryParseWireName(entry);
          if (parsed != null && seenInParty.add(parsed)) {
            parsedParty.add(parsed);
          }
        }
      }
      if (parsedParty.isNotEmpty) {
        _activeParty
          ..clear()
          ..addAll(parsedParty);
        _caughtRoster.addAll(parsedParty);
        _seenRoster.addAll(parsedParty);
      } else if (_caughtRoster.isNotEmpty) {
        _activeParty
          ..clear()
          ..add(_caughtRoster.first);
      }
    }
    final rawEvo = snap['evolutionStages'];
    if (rawEvo is Map) {
      for (final s in MultiverseFerrisId.values) {
        final v = rawEvo[s.wireName];
        if (v != null) {
          _evolutionStages[s] = safeJsonInt(v, 1, min: 1, max: 3);
        }
      }
    }
    final rawLv = snap['creatureLevels'];
    if (rawLv is Map) {
      for (final s in MultiverseFerrisId.values) {
        final v = rawLv[s.wireName];
        if (v != null) {
          _creatureLevels[s] = safeJsonInt(v, 5, min: 1, max: 99);
        }
      }
    }
    final rawXp = snap['creatureXp'];
    if (rawXp is Map) {
      for (final s in MultiverseFerrisId.values) {
        final v = rawXp[s.wireName];
        if (v != null) {
          _creatureXp[s] = safeJsonInt(v, 0, min: 0, max: 99999);
        }
      }
    }
  }

  void _hydrateSpecsMasteryAndGear(Map<String, Object?> snap) {
    final rawSpecs = snap['unlockedSpecs'];
    if (rawSpecs is List) {
      _unlockedSpecs.clear();
      for (final Object? entry in rawSpecs) {
        if (entry is String) {
          final PocketSpecNodeId? parsed = PocketSpecNodeId.tryParseName(entry);
          if (parsed != null) {
            _unlockedSpecs.add(parsed);
          }
        }
      }
    }
    final rawTrainers = snap['defeatedTrainerIds'];
    if (rawTrainers is List) {
      _defeatedTrainerIds
        ..clear()
        ..addAll(rawTrainers.whereType<String>());
    }
    final rawRivals = snap['defeatedRivalIds'];
    if (rawRivals is List) {
      _defeatedRivalIds
        ..clear()
        ..addAll(rawRivals.whereType<String>());
    }
    final rawShinies = snap['shinyCaughtSpecies'];
    if (rawShinies is List) {
      _shinyCaughtSpecies.clear();
      for (final Object? entry in rawShinies) {
        if (entry is String) {
          final MultiverseFerrisId? parsed =
              MultiverseFerrisId.tryParseWireName(entry);
          if (parsed != null) {
            _shinyCaughtSpecies.add(parsed);
          }
        }
      }
    }
    final rawMilestones = snap['claimedMilestones'];
    if (rawMilestones is List) {
      _claimedMilestones.clear();
      for (final Object? entry in rawMilestones) {
        if (entry is String) {
          final CrabdexMilestoneTier? parsed =
              CrabdexMilestoneTier.tryParseName(entry);
          if (parsed != null) {
            _claimedMilestones.add(parsed);
          }
        }
      }
    }
    final rawMasteryMap = snap['elementalMasteryRanks'];
    if (rawMasteryMap is Map) {
      for (final t in MultiverseSpecialtyType.values) {
        final v = rawMasteryMap[t.name];
        if (v is num) {
          _elementalMasteryRanks[t] = v
              .toInt()
              .clamp(0, _FerrisPocketBattleViewState.maxElementalMasteryRank);
        }
      }
    }
    final rawGear = snap['ownedHeldGear'];
    if (rawGear is List) {
      _ownedHeldGear.clear();
      for (final Object? entry in rawGear) {
        if (entry is String) {
          final PocketHeldGearItem? parsed =
              PocketHeldGearItem.tryParseId(entry);
          if (parsed != null) {
            _ownedHeldGear.add(parsed);
          }
        }
      }
    }
    final rawEquipped = snap['equippedHeldGear'];
    if (rawEquipped is Map) {
      _equippedHeldGear.clear();
      for (final s in MultiverseFerrisId.values) {
        final v = rawEquipped[s.wireName];
        if (v is String) {
          final PocketHeldGearItem? parsed = PocketHeldGearItem.tryParseId(v);
          if (parsed != null) {
            _equippedHeldGear[s] = parsed;
          }
        }
      }
    }
  }

  void _syncPocketState() {
    if (!mounted) return;
    final Map<String, Object?> snap = <String, Object?>{
      'hasChosenStarter': _hasChosenStarter,
      'shellBucks': _shellBucks,
      'crabPods': _crabPods,
      'fieldPotions': _fieldPotions,
      'specPoints': _specPoints,
      'gymsDefeated': _gymsDefeated,
      'activeLeadIdx': _activeLeadIdx,
      'wildPlayerX': _wildPlayerX,
      'wildPlayerY': _wildPlayerY,
      'overworldStepCount': _stepCount,
      'chestCooldownStepsRemaining': _chestStepsRemaining,
      'permAtkBonus': _permAtkBonus,
      'permDefBonus': _permDefBonus,
      'catchBonus': _catchBonus,
      'elementalMasteryRank': _elementalMasteryRank,
      'elementalMasteryRanks': <String, int>{
        for (final e in _elementalMasteryRanks.entries) e.key.name: e.value,
      },
      'ownedHeldGear': _ownedHeldGear.map((g) => g.id).toList(),
      'equippedHeldGear': <String, String>{
        for (final e in _equippedHeldGear.entries) e.key.wireName: e.value.id,
      },
      'caughtRoster': _caughtRoster.map((s) => s.wireName).toList(),
      'seenRoster': _seenRoster.map((s) => s.wireName).toList(),
      'activeParty': _activeParty.map((s) => s.wireName).toList(),
      'evolutionStages': <String, int>{
        for (final e in _evolutionStages.entries) e.key.wireName: e.value,
      },
      'creatureLevels': <String, int>{
        for (final e in _creatureLevels.entries) e.key.wireName: e.value,
      },
      'creatureXp': <String, int>{
        for (final e in _creatureXp.entries) e.key.wireName: e.value,
      },
      'partyHp': <String, int>{
        for (final e in _partyHp.entries) e.key.wireName: e.value,
      },
      'unlockedSpecs': _unlockedSpecs.map((s) => s.name).toList(),
      'defeatedTrainerIds': _defeatedTrainerIds.toList(),
      'defeatedRivalIds': _defeatedRivalIds.toList(),
      'shinyCaughtSpecies': _shinyCaughtSpecies.map((s) => s.wireName).toList(),
      'claimedMilestones': _claimedMilestones.map((m) => m.name).toList(),
    };
    _isSyncingPocketState = true;
    try {
      ref.read(ferrisGameProvider.notifier).savePocketRpgState(snap);
      _lastObservedPocketFingerprint =
          _pocketRpgFingerprint(ref.read(ferrisGameProvider).pocketRpgState);
    } finally {
      _isSyncingPocketState = false;
    }
  }

  void _unlockSpecNode(PocketSpecNodeId node) {
    if (_unlockedSpecs.contains(node)) return;
    final PocketSpecNodeId? prereq = node.prerequisite;
    if (prereq != null && !_unlockedSpecs.contains(prereq)) {
      _update(() {
        _battleLog =
            'LOCKED! UNLOCK T1 ${prereq.title} BEFORE T2 ${node.title}!';
      });
      return;
    }
    if (!_isTestEnv && _specPoints < node.costSp) {
      _update(() {
        _battleLog =
            'NEED ${node.costSp} SP TO UNLOCK ${node.title}! WIN GYMS OR LEVEL UP!';
      });
      return;
    }
    _mutate(() {
      _specPoints = math.max(0, _specPoints - node.costSp);
      _unlockedSpecs.add(node);
      if (node == PocketSpecNodeId.fieldSovereignEvolve) {
        for (final s in _caughtRoster) {
          final int prevStage = _stageFor(s);
          final int nextStage = (prevStage + 1).clamp(1, 3);
          if (nextStage > prevStage) {
            _evolutionStages[s] = nextStage;
            _specPoints += 1;
            _partyHp[s] = _maxHpFor(s);
          }
        }
      }
      _combatPopupText = '* SPEC UNLOCKED: ${node.title}!';
      _battleLog = 'SPEC TREE: UNLOCKED ${node.title} (${node.shortEffect})!';
    });
    _playCue(FerrisSoundCue.pocketEvolutionFanfare);
  }

  void _trainElementalMastery() {
    if (_elementalMasteryRank >=
        _FerrisPocketBattleViewState.maxElementalMasteryRank) {
      _update(() {
        _battleLog =
            'ELEMENTAL MASTERY ALREADY AT MAX RANK (${_FerrisPocketBattleViewState.maxElementalMasteryRank}/${_FerrisPocketBattleViewState.maxElementalMasteryRank})!';
      });
      return;
    }
    if (!_isTestEnv &&
        _specPoints < _FerrisPocketBattleViewState.elementalMasteryCostSp) {
      _update(() {
        _battleLog =
            'NEED ${_FerrisPocketBattleViewState.elementalMasteryCostSp} SP TO TRAIN ELEMENTAL MASTERY!';
      });
      return;
    }
    _mutate(() {
      _specPoints = math.max(
          0, _specPoints - _FerrisPocketBattleViewState.elementalMasteryCostSp);
      _elementalMasteryRank = (_elementalMasteryRank + 1)
          .clamp(0, _FerrisPocketBattleViewState.maxElementalMasteryRank);
      for (final t in MultiverseSpecialtyType.values) {
        _elementalMasteryRanks[t] = _elementalMasteryRank;
      }
      final int bonusPct = _elementalMasteryRank *
          _FerrisPocketBattleViewState.elementalMasteryBonusPctPerRank;
      _combatPopupText = '* MASTERY RANK $_elementalMasteryRank (+$bonusPct%)!';
      _battleLog =
          'TRAINED ELEMENTAL MASTERY RANK $_elementalMasteryRank/${_FerrisPocketBattleViewState.maxElementalMasteryRank} (+$bonusPct% ALL-TYPE ATK/DEF)!';
    });
    _playCue(FerrisSoundCue.pocketEvolutionFanfare);
  }

  void _spawnWildEncounter([MultiverseFerrisId? forced]) {
    if (_isLockedInTrainerBattle) {
      _update(() {
        _battleLog =
            "NO RUNNING FROM A TRAINER BATTLE! DEFEAT ${RivalTrainerSpec.allTrainers[_trainerIndex.clamp(0, 7)].name} FIRST!";
      });
      return;
    }
    final PocketOverworldBiome biome =
        PocketOverworldBiome.fromCoordinates(_wildPlayerX, _wildPlayerY);
    final MultiverseFerrisId next =
        forced ?? biome.wildPool[_rng.nextInt(biome.wildPool.length)];
    final int wildLevelOffset =
        ref.read(ferrisGameProvider).pocketWildLevelOffset;
    final int lv =
        (biome.wildLevelForParty(_partyAverageLevel) + wildLevelOffset)
            .clamp(biome.minWildLevel, PocketBattleConstants.maxCreatureLevel);
    final int stage = lv >= next.evolveLv3 ? 3 : (lv >= next.evolveLv2 ? 2 : 1);
    final int maxHp = next.baseHp + lv * 5 + (stage - 1) * 14;
    PocketBattleStateRegistry.reset(seededRandom: widget.random);
    _lastActivePlayerSpecies = _leadFerris;
    _aiHasSwitchedThisBattle = false;
    _borrowAmuletConsumedThisBattle = false;
    _aegisDropGuardConsumedThisBattle = false;
    _enemyBattleAtkBuff = 0.0;
    _battleTurnCount = 0;
    _lastEnemyMoveName = null;
    _lastPlayerBeatSummary = null;
    _lastEnemyBeatSummary = null;
    _wildEncounterCounter++;
    final int shinySeed = _rng.nextInt(0x7FFFFFFF);
    _isCurrentWildShiny = PocketShinyHelper.isShinyEncounter(
      shinySeed,
      next,
      _wildEncounterCounter,
    );
    _activeRouteRival = null;
    _isRematchBattle = false;
    _pendingSecondBeatPlayerMoveIdx = null;
    _trainerPartyHp.clear();
    _trainerPartyMaxHp.clear();
    _combatFloaters.clear();
    _attackFxController.reset();
    _update(() {
      _seenRoster.add(next);
      _selectedDexSpecies = next;
      _mode = PocketBattleScreenMode.battle;
      _inMoveMenu = false;
      _awaitingNextMoveChoice = false;
      _cursorIndex = 0;
      _isWildEncounter = true;
      _enemySpecies = next;
      _enemyLevel = lv;
      _enemyEvolutionStage = stage;
      _enemyMaxHp = maxHp;
      _enemyHp = maxHp;
      _battleAtkBuff = 0.0;
      _overdriveCharge = _startingOverdriveForLead;
      _podCaptureActive = false;
      _isPodWobbling = false;
      _inBagMenu = false;
      _attackFxProgress = 0.0;
      final double mult = _leadFerris.type.effectivenessAgainst(next.type);
      if (_isCurrentWildShiny) {
        _combatFloaters.add(PocketCombatFloater(
          text: '★ SHINY! ★',
          color: PocketPostgameConstants.shinyGold,
          badgeText: 'RARE VARIANT',
          isPlayerTarget: false,
          scale: 1.25,
        ));
        _combatPopupText = '★ SHINY WILD ${next.realityCode}! ★';
        _battleLog =
            '★ A SHINY WILD ${next.stageNameFor(stage)} APPEARED! WHAT WILL ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} DO?';
      } else {
        _combatPopupText =
            mult > 1.2 ? '* 2x TYPE ADVANTAGE!' : 'WILD ${next.realityCode}!';
        _battleLog =
            'WILD ${next.stageNameFor(stage)} APPEARED! WHAT WILL ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} DO?';
      }
    });
  }

  void _fleeWildEncounter() {
    if (!_isWildEncounter) {
      _update(() {
        _combatPopupText = '! NO RUNNING!';
        _battleLog =
            "NO! THERE'S NO RUNNING FROM A TRAINER BATTLE! FIGHT OR SWITCH CRAB!";
      });
      return;
    }
    _mutate(() {
      _inMoveMenu = false;
      _inBagMenu = false;
      _cursorIndex = 0;
      _enemyHp = 0;
      _awaitingNextMoveChoice = true;
      _isCombatEngaged = false;
      _podCaptureActive = false;
      _isPodWobbling = false;
      _attackFxProgress = 0.0;
      _attackFxController.reset();
      _pendingSecondBeatPlayerMoveIdx = null;
      _activeRouteRival = null;
      _isRematchBattle = false;
      _turnSequenceTimer?.cancel();
      _turnSequenceTimer = null;
      _turnPhase = PocketBattleTurnPhase.idle;
      _combatPopupText = 'GOT AWAY SAFELY!';
      _battleLog =
          'GOT AWAY SAFELY FROM WILD ${_enemySpecies.displayName}! CHOOSE NEXT ACTION:';
    });
  }

  void _startTrainerDuel([int? indexOverride]) {
    int idx;
    if (indexOverride != null) {
      idx = indexOverride.clamp(0, RivalTrainerSpec.allTrainers.length - 1);
      if (!RivalTrainerSpec.isTrainerUnlocked(idx, _defeatedTrainerIds)) {
        _update(() {
          _combatPopupText = '! LOCKED !';
          _battleLog =
              'LOCKED! DEFEAT PRECEDING BOSSES IN THE SILICON LEAGUE FIRST!';
        });
        _playCue(FerrisSoundCue.pocketErrorThud);
        return;
      }
    } else {
      idx = RivalTrainerSpec.nextUndefeatedIndex(_defeatedTrainerIds);
    }
    final RivalTrainerSpec trainer = RivalTrainerSpec.allTrainers[idx];
    final MultiverseFerrisId first = trainer.roster.first;
    final int lv = trainer.baseLevel;
    final int enemyStage = trainer.isTopFour
        ? (idx >= 6 ? 3 : 2)
        : (lv >= first.evolveLv2 ? 2 : 1);
    PocketBattleStateRegistry.reset(seededRandom: widget.random);
    _lastActivePlayerSpecies = _leadFerris;
    _aiHasSwitchedThisBattle = false;
    _borrowAmuletConsumedThisBattle = false;
    _aegisDropGuardConsumedThisBattle = false;
    _enemyBattleAtkBuff = 0.0;
    _battleTurnCount = 0;
    _lastEnemyMoveName = null;
    _lastPlayerBeatSummary = null;
    _lastEnemyBeatSummary = null;
    _isCurrentWildShiny = false;
    _activeRouteRival = null;
    _isRematchBattle = false;
    _pendingSecondBeatPlayerMoveIdx = null;
    _trainerPartyHp.clear();
    _trainerPartyMaxHp.clear();
    _combatFloaters.clear();
    _attackFxController.reset();
    for (final s in trainer.roster) {
      final int sStage =
          trainer.isTopFour ? (idx >= 6 ? 3 : 2) : (lv >= s.evolveLv2 ? 2 : 1);
      final int sMaxHp = s.baseHp + lv * 6 + (sStage - 1) * 18;
      _trainerPartyMaxHp.add(sMaxHp);
      _trainerPartyHp.add(sMaxHp);
    }
    final int maxHp = _trainerPartyMaxHp.first;
    _update(() {
      _seenRoster.addAll(trainer.roster);
      _mode = PocketBattleScreenMode.battle;
      _inMoveMenu = false;
      _awaitingNextMoveChoice = false;
      _isCombatEngaged = true;
      _cursorIndex = 0;
      _isWildEncounter = false;
      _trainerIndex = idx;
      _trainerCrabIndex = 0;
      _enemySpecies = first;
      _enemyLevel = lv;
      _enemyEvolutionStage = enemyStage;
      _enemyMaxHp = maxHp;
      _enemyHp = maxHp;
      _battleAtkBuff = 0.0;
      _overdriveCharge = _startingOverdriveForLead;
      _podCaptureActive = false;
      _isPodWobbling = false;
      _inBagMenu = false;
      _attackFxProgress = 0.0;
      final String tierTag = trainer.isTopFour ? '[TOP 4]' : '[GYM]';
      final bool isRematch = _defeatedTrainerIds.contains(trainer.id);
      _combatPopupText = isRematch
          ? '$tierTag ${trainer.name} (REMATCH)'
          : '$tierTag ${trainer.name} (\$${trainer.rewardBucks})';
      _battleLog =
          '${trainer.name}: "${trainer.introQuote}" SENT OUT ${first.stageNameFor(enemyStage)}!';
    });
  }

  void _startRouteRivalDuel(OverworldRouteRival rival) {
    final MultiverseFerrisId foe = rival.species;
    final int lv = (_partyAverageLevel + rival.levelOffset).clamp(4, 22);
    final int enemyStage =
        lv >= foe.evolveLv3 ? 3 : (lv >= foe.evolveLv2 ? 2 : 1);
    final int maxHp = foe.baseHp + lv * 5 + (enemyStage - 1) * 14;
    PocketBattleStateRegistry.reset(seededRandom: widget.random);
    _lastActivePlayerSpecies = _leadFerris;
    _aiHasSwitchedThisBattle = false;
    _borrowAmuletConsumedThisBattle = false;
    _aegisDropGuardConsumedThisBattle = false;
    _enemyBattleAtkBuff = 0.0;
    _battleTurnCount = 0;
    _lastEnemyMoveName = null;
    _lastPlayerBeatSummary = null;
    _lastEnemyBeatSummary = null;
    _isCurrentWildShiny = false;
    _pendingSecondBeatPlayerMoveIdx = null;
    _trainerPartyHp
      ..clear()
      ..add(maxHp);
    _trainerPartyMaxHp
      ..clear()
      ..add(maxHp);
    _combatFloaters.clear();
    _attackFxController.reset();
    _update(() {
      _seenRoster.add(foe);
      _activeRouteRival = rival;
      _mode = PocketBattleScreenMode.battle;
      _inMoveMenu = false;
      _inBagMenu = false;
      _awaitingNextMoveChoice = false;
      _isCombatEngaged = true;
      _cursorIndex = 0;
      _isWildEncounter = false;
      _trainerIndex = 0;
      _trainerCrabIndex = 0;
      _enemySpecies = foe;
      _enemyLevel = lv;
      _enemyEvolutionStage = enemyStage;
      _enemyMaxHp = maxHp;
      _enemyHp = maxHp;
      _battleAtkBuff = 0.0;
      _overdriveCharge = _startingOverdriveForLead;
      _podCaptureActive = false;
      _isPodWobbling = false;
      _attackFxProgress = 0.0;
      _combatPopupText = '[RIVAL] ${rival.name}';
      _battleLog = '${rival.name}: "${rival.quote}"';
    });
  }

  void _startRematchTrainerDuel(int index) {
    if (!PocketRematchLeague.isTrainerUnlocked(index, _defeatedTrainerIds)) {
      _update(() {
        _combatPopupText = '! LOCKED !';
        _battleLog =
            'LOCKED! DEFEAT THE SILICON LEAGUE CHAMPION & PREVIOUS REMATCH BOSSES FIRST!';
      });
      _playCue(FerrisSoundCue.pocketErrorThud);
      return;
    }
    final int idx =
        index.clamp(0, PocketRematchLeague.rematchTrainers.length - 1);
    final RivalTrainerSpec trainer = PocketRematchLeague.rematchTrainers[idx];
    final MultiverseFerrisId first = trainer.roster.first;
    final int lv = trainer.baseLevel;
    final int enemyStage = 3;
    PocketBattleStateRegistry.reset(seededRandom: widget.random);
    _lastActivePlayerSpecies = _leadFerris;
    _aiHasSwitchedThisBattle = false;
    _borrowAmuletConsumedThisBattle = false;
    _aegisDropGuardConsumedThisBattle = false;
    _enemyBattleAtkBuff = 0.0;
    _battleTurnCount = 0;
    _lastEnemyMoveName = null;
    _lastPlayerBeatSummary = null;
    _lastEnemyBeatSummary = null;
    _isCurrentWildShiny = false;
    _activeRouteRival = null;
    _isRematchBattle = true;
    _pendingSecondBeatPlayerMoveIdx = null;
    _trainerPartyHp.clear();
    _trainerPartyMaxHp.clear();
    _combatFloaters.clear();
    _attackFxController.reset();
    for (final s in trainer.roster) {
      final int sMaxHp = s.baseHp + lv * 6 + (enemyStage - 1) * 18;
      _trainerPartyMaxHp.add(sMaxHp);
      _trainerPartyHp.add(sMaxHp);
    }
    final int maxHp = _trainerPartyMaxHp.first;
    _update(() {
      _seenRoster.addAll(trainer.roster);
      _mode = PocketBattleScreenMode.battle;
      _inMoveMenu = false;
      _inBagMenu = false;
      _awaitingNextMoveChoice = false;
      _isCombatEngaged = true;
      _cursorIndex = 0;
      _isWildEncounter = false;
      _trainerIndex = idx;
      _trainerCrabIndex = 0;
      _enemySpecies = first;
      _enemyLevel = lv;
      _enemyEvolutionStage = enemyStage;
      _enemyMaxHp = maxHp;
      _enemyHp = maxHp;
      _battleAtkBuff = 0.0;
      _overdriveCharge = _startingOverdriveForLead;
      _podCaptureActive = false;
      _isPodWobbling = false;
      _attackFxProgress = 0.0;
      _combatPopupText = '[REMATCH+] ${trainer.name}';
      _battleLog =
          '${trainer.name}: "${trainer.introQuote}" SENT OUT ${first.stageNameFor(enemyStage)}!';
    });
  }

  void _claimPostgameMilestone(CrabdexMilestoneTier tier) {
    if (_claimedMilestones.contains(tier)) return;
    if (!tier.isEligible(_caughtRoster.length)) {
      _playCue(FerrisSoundCue.pocketErrorThud);
      _mutate(() => _battleLog =
          'CATCH ${tier.requiredCaught} SPECIES TO CLAIM ${tier.title}!');
      return;
    }
    _mutate(() {
      _claimedMilestones.add(tier);
      _shellBucks += tier.sparksAwarded;
      _combatPopupText = 'MILESTONE! +${tier.sparksAwarded} SPARKS!';
      _battleLog = 'CLAIMED ${tier.title}: ${tier.rewardSummary}!';
    });
    ref.read(ferrisGameProvider.notifier).awardPocketBattleOutcome(
          pearlsDelta: 0,
          sparksDelta: tier.sparksAwarded,
          xpDelta: 50,
          happinessDelta: 0.08,
          statusMessage: 'Claimed Crabdex Milestone ${tier.title}!',
          unlockHat: tier.hatVariant,
          isBattleVictory: false,
        );
    _playCue(FerrisSoundCue.pocketEvolutionFanfare);
  }
}
