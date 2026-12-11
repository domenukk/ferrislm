part of 'ferris_pocket_battle_view.dart';

extension _FerrisPocketBattleViewRenderExt on _FerrisPocketBattleViewState {
  Widget _buildRecessedLcdScreen(bool isLandscape) {
    const Color ink = Color(0xFF101810);
    return Container(
      padding: const EdgeInsets.fromLTRB(7.0, 5.0, 7.0, 6.0),
      decoration: BoxDecoration(
        color: const Color(0xFF474658),
        borderRadius: const BorderRadius.only(
          topLeft: Radius.circular(10.0),
          topRight: Radius.circular(10.0),
          bottomLeft: Radius.circular(10.0),
          bottomRight: Radius.circular(22.0),
        ),
        border: Border.all(color: ink, width: 3.0),
      ),
      child: Column(
        children: <Widget>[
          _buildRecessedLcdBezelHeader(isLandscape),
          Expanded(
            child: Container(
              decoration: BoxDecoration(
                color: const Color(0xFFEFF8E0),
                border: Border.all(color: ink, width: 3.0),
              ),
              child: Stack(
                children: <Widget>[
                  ExcludeSemantics(
                    excluding: _isStarterModalOpen,
                    child: ExcludeFocus(
                      excluding: _isStarterModalOpen,
                      child: IgnorePointer(
                        ignoring: _isStarterModalOpen,
                        child: Column(
                          children: <Widget>[
                            _buildLcdTopModeBar(isLandscape),
                            Expanded(child: _buildLcdActiveScreenBody()),
                            _buildLcdBottomCommandBar(),
                          ],
                        ),
                      ),
                    ),
                  ),
                  if (!_isStarterModalOpen &&
                      _isTypeChartOpen &&
                      _mode == PocketBattleScreenMode.battle)
                    _buildTypeChartOverlay(),
                  if (!_isStarterModalOpen &&
                      _showMapOverlay &&
                      _mode == PocketBattleScreenMode.wildExplore)
                    _buildMapLegendOverlay(),
                  if (!_isStarterModalOpen && _isStartMenuOpen)
                    _buildStartMenuModal(),
                  if (_isStarterModalOpen)
                    Positioned.fill(
                      child: FerrisPocketStarterModal(
                        key: _starterModalKey,
                        initialStarter: _activeParty.firstOrNull,
                        isRestart: _hasChosenStarter,
                        onStarterChosen: (MultiverseFerrisId starter) {
                          _startNewJourneyWithStarter(starter);
                        },
                        onCancel: () {
                          _mutate(() {
                            _hasChosenStarter = true;
                            _isStarterModalOpen = false;
                          });
                          WidgetsBinding.instance.addPostFrameCallback((_) {
                            if (mounted) _focusNode.requestFocus();
                          });
                        },
                      ),
                    ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildRecessedLcdBezelHeader(bool isLandscape) {
    const String bezelText = 'POCKET CRABS • DOT MATRIX';
    const String kbLegend = 'WASD/Arrows · Z/Enter=A · X=B · M=Menu';
    return Padding(
      padding: const EdgeInsets.only(bottom: 4.0),
      child: Row(
        children: <Widget>[
          if (!isLandscape) ...<Widget>[
            Container(
              width: 7.0,
              height: 7.0,
              decoration: const BoxDecoration(
                shape: BoxShape.circle,
                color: Color(0xFFE11D48),
              ),
            ),
            const SizedBox(width: 6.0),
          ],
          Expanded(
            child: FittedBox(
              fit: BoxFit.scaleDown,
              alignment: Alignment.centerLeft,
              child: Text(
                bezelText,
                style: const TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 9.0,
                  fontWeight: FontWeight.w800,
                  color: Color(0xFFCBD5E1),
                  letterSpacing: 0.8,
                ),
              ),
            ),
          ),
          if (isLandscape) ...<Widget>[
            const SizedBox(width: 8.0),
            const Text(
              kbLegend,
              style: TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 9.0,
                fontWeight: FontWeight.w700,
                color: Color(0xFF94A3B8),
                letterSpacing: 0.3,
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildLcdActiveScreenBody() => switch (_mode) {
        PocketBattleScreenMode.battle => _buildBattleStageLcd(),
        PocketBattleScreenMode.wildExplore => _buildWildExploreLcd(),
        PocketBattleScreenMode.crabdex => _buildCrabdexLcd(),
        PocketBattleScreenMode.specTree => _buildSpecTreeLcd(),
        PocketBattleScreenMode.teamRoster => _buildTeamRosterLcd(),
        PocketBattleScreenMode.powerupMart => _buildPowerupMartLcd(),
      };

  String _currentHudLocationLabel() {
    return switch (_mode) {
      PocketBattleScreenMode.wildExplore =>
        PocketOverworldBiome.fromCoordinates(_wildPlayerX, _wildPlayerY).tag,
      PocketBattleScreenMode.battle =>
        _isWildEncounter ? 'WILD ARENA' : 'GYM ARENA',
      PocketBattleScreenMode.crabdex => 'DEX LAB',
      PocketBattleScreenMode.specTree => 'LEAGUE',
      PocketBattleScreenMode.teamRoster => 'CENTER',
      PocketBattleScreenMode.powerupMart => 'SHELL MART',
    };
  }

  Widget _buildHudBadgeSlots() {
    final int earnedRegionalBadges = RivalTrainerSpec.allTrainers
        .take(4)
        .where((RivalTrainerSpec t) => _defeatedTrainerIds.contains(t.id))
        .length;
    return FittedBox(
      fit: BoxFit.scaleDown,
      alignment: Alignment.centerLeft,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: List<Widget>.generate(4, (int idx) {
          final bool earned = idx < earnedRegionalBadges;
          return Container(
            key: Key('pocket_hud_badge_slot_$idx'),
            width: 10.0,
            height: 10.0,
            margin: const EdgeInsets.only(right: 2.5),
            decoration: BoxDecoration(
              color: earned
                  ? RivalTrainerSpec.allTrainers[idx].accentColor
                  : const Color(0xFF1E293B),
              border: Border.all(
                color:
                    earned ? const Color(0xFFFACC15) : const Color(0xFF475569),
                width: 1.2,
              ),
              borderRadius: BorderRadius.circular(2.0),
            ),
          );
        }),
      ),
    );
  }

  Widget _buildHudQuickButton({
    required Key buttonKey,
    required String label,
    required bool isActive,
    required bool isDisabled,
    required VoidCallback onTap,
  }) {
    return Semantics(
      button: true,
      enabled: !isDisabled,
      onTap: onTap,
      child: GestureDetector(
        key: buttonKey,
        behavior: HitTestBehavior.opaque,
        onTap: onTap,
        child: ConstrainedBox(
          constraints: const BoxConstraints(minHeight: 44.0, minWidth: 44.0),
          child: Center(
            child: Opacity(
              opacity: isDisabled ? 0.42 : 1.0,
              child: Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 8.0,
                  vertical: 6.0,
                ),
                decoration: BoxDecoration(
                  color: isActive
                      ? const Color(0xFFFACC15)
                      : (isDisabled
                          ? const Color(0xFF1E293B)
                          : const Color(0xFF273449)),
                  border: Border.all(
                    color: isActive
                        ? const Color(0xFFFEF08A)
                        : (isDisabled
                            ? const Color(0xFF334155)
                            : const Color(0xFF64748B)),
                    width: 1.2,
                  ),
                  borderRadius: BorderRadius.circular(3.0),
                ),
                child: Text(
                  label,
                  style: TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 10.5,
                    fontWeight: FontWeight.w900,
                    height: 1.0,
                    color: isActive
                        ? const Color(0xFF101810)
                        : (isDisabled
                            ? const Color(0xFF64748B)
                            : const Color(0xFFF8FCEF)),
                  ),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildLcdTopModeBar(bool isLandscape) {
    const Color ink = Color(0xFF101810);
    final int totalSpecies = MultiverseFerrisId.values.length;
    final bool mapLocked = _isLockedInTrainerBattle || _isCombatEngaged;
    final String statsText =
        '\$$_shellBucks · $_crabPods Pods · ${_caughtRoster.length}/$totalSpecies Dex';

    return Container(
      height: 46.0,
      padding: const EdgeInsets.symmetric(horizontal: 6.0),
      decoration: const BoxDecoration(
        color: ink,
        border: Border(
          bottom: BorderSide(color: Color(0xFFFACC15), width: 2.0),
        ),
      ),
      child: Row(
        children: <Widget>[
          Flexible(
            flex: 3,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Flexible(
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      FittedBox(
                        fit: BoxFit.scaleDown,
                        alignment: Alignment.centerLeft,
                        child: Text(
                          _currentHudLocationLabel(),
                          style: const TextStyle(
                            fontFamily: ThemeConstants.monospaceFontFamily,
                            fontFamilyFallback:
                                ThemeConstants.monospaceFontFallback,
                            fontSize: 10.0,
                            fontWeight: FontWeight.w900,
                            height: 1.05,
                            color: Color(0xFFF8FCEF),
                          ),
                        ),
                      ),
                      const SizedBox(height: 2.5),
                      _buildHudBadgeSlots(),
                    ],
                  ),
                ),
                const SizedBox(width: 6.0),
                _buildHudQuickButton(
                  buttonKey: const Key('pocket_hud_map_btn'),
                  label: 'MAP',
                  isActive: _mode == PocketBattleScreenMode.wildExplore,
                  isDisabled: mapLocked,
                  onTap: () => _mutate(
                    () =>
                        _onSelectTopModeTab(PocketBattleScreenMode.wildExplore),
                  ),
                ),
                const SizedBox(width: 4.0),
                _buildHudQuickButton(
                  buttonKey: const Key('pocket_hud_menu_btn'),
                  label: 'MENU',
                  isActive: _isStartMenuOpen,
                  isDisabled: false,
                  onTap: _onPressStart,
                ),
              ],
            ),
          ),
          const SizedBox(width: 6.0),
          Expanded(
            flex: 2,
            child: Align(
              alignment: Alignment.centerRight,
              child: FittedBox(
                fit: BoxFit.scaleDown,
                alignment: Alignment.centerRight,
                child: Text(
                  statsText,
                  style: const TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 11.2,
                    fontWeight: FontWeight.w900,
                    height: 1.0,
                    color: Color(0xFFFACC15),
                    fontFeatures: <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  void _onSelectTopModeTab(PocketBattleScreenMode m) {
    if ((_isLockedInTrainerBattle || _isCombatEngaged) &&
        m != PocketBattleScreenMode.battle &&
        m != PocketBattleScreenMode.teamRoster) {
      _mode = PocketBattleScreenMode.battle;
      _inMoveMenu = false;
      _combatPopupText = '! LOCKED IN BATTLE!';
      _battleLog = _isWildEncounter
          ? "CANNOT LEAVE MID-BATTLE! USE [RUN] TO FLEE OR FINISH THE FIGHT!"
          : "NO RUNNING FROM A TRAINER BATTLE! WIN OR SWITCH PARTY CRAB!";
      _playCue(FerrisSoundCue.pocketErrorThud);
      return;
    }
    _mode = m;
    _inMoveMenu = false;
    if (m == PocketBattleScreenMode.powerupMart) {
      _cursorIndex = 0;
    }
    _battleLog = switch (m) {
      PocketBattleScreenMode.wildExplore =>
        'COVE MAP ($wildPlayerXLabel): STEP IN KELP OR TAP A BUILDING.',
      PocketBattleScreenMode.crabdex =>
        'TIDEPOOL DEX: INSPECT 12 REEF SPECIES & EVOLVE.',
      PocketBattleScreenMode.specTree =>
        'COVE TALENTS & LEAGUE: SPEND SP OR CHALLENGE GYMS.',
      PocketBattleScreenMode.teamRoster => _inActiveBattle
          ? 'BATTLE PARTY: TAP A CONSCIOUS CRAB TO TAG IN!'
          : 'TIDEPOOL CLINIC: TAP ANY CAUGHT FRIEND TO SWAP PARTY.',
      PocketBattleScreenMode.powerupMart =>
        'SHELL MART: BUY TONICS, PODS, SHIELDS & CHIPS.',
      PocketBattleScreenMode.battle => _isWildEncounter
          ? 'WILD ${_enemySpecies.stageNameFor(_enemyEvolutionStage)}! CHOOSE ACTION!'
          : 'TRAINER DUEL VS ${_enemySpecies.stageNameFor(_enemyEvolutionStage)}!',
    };
  }

  Widget _buildBattleStageLcd() {
    final MultiverseFerrisId playerCrab = _leadFerris;
    final MultiverseFerrisId? nextCrab = _activeParty.length > 1
        ? _activeParty[(_activeLeadIdx + 1) % _activeParty.length]
        : null;
    final List<RivalTrainerSpec> trainerLadder = _isRematchBattle
        ? PocketRematchLeague.rematchTrainers
        : RivalTrainerSpec.allTrainers;
    final RivalTrainerSpec? activeTrainer =
        (!_isWildEncounter && _activeRouteRival == null)
            ? trainerLadder[_trainerIndex.clamp(0, trainerLadder.length - 1)]
            : null;
    final int? aliveTrainerCrabs = activeTrainer == null
        ? null
        : (_trainerPartyHp.isNotEmpty
            ? _trainerPartyHp.where((int hp) => hp > 0).length.clamp(
                  0,
                  activeTrainer.roster.length,
                )
            : (activeTrainer.roster.length - _trainerCrabIndex)
                .clamp(1, activeTrainer.roster.length));
    return PocketBattleStageView(
      animation: _lcdAnimController,
      enemySpecies: _enemySpecies,
      enemySubtitle: _isWildEncounter
          ? 'WILD • ${_enemySpecies.type.label}'
          : (_activeRouteRival != null
              ? 'RIVAL • ${_activeRouteRival!.name}'
              : '${activeTrainer!.isTopFour ? "TOP 4" : "GYM"} • ${activeTrainer.name}'),
      enemyLevel: _enemyLevel,
      enemyHp: _enemyHp,
      enemyMaxHp: _enemyMaxHp,
      enemyEvolutionStage: _enemyEvolutionStage,
      enemyPartyCount: aliveTrainerCrabs,
      enemyMaxPartyCount: activeTrainer?.roster.length ?? 2,
      activeTrainer: activeTrainer,
      playerCrab: playerCrab,
      playerLevel: _levelFor(playerCrab),
      playerHp: _currentHpFor(playerCrab),
      playerMaxHp: _maxHpFor(playerCrab),
      playerEvolutionStage: _stageFor(playerCrab),
      partyCount: _livingPartyCount,
      maxPartyCount: _activeParty.length,
      overdriveCharge: _overdriveCharge,
      playerXpRatio: _xpRatioFor(playerCrab),
      attackFxProgress: _attackFxProgress,
      attackFromPlayer: _attackFromPlayer,
      attackAnimStyle: _activeAnimStyle,
      podCaptureActive: _podCaptureActive,
      combatPopupText: (_activeLevelUp != null || _activeEvolution != null)
          ? null
          : _combatPopupText,
      screenShakeIntensity: _screenShakeIntensity,
      floaters: _combatFloaters,
      isPodWobbling: _isPodWobbling,
      podWobbleSuccess: _podWobbleSuccess,
      soundEnabled: ref.read(ferrisGameProvider).soundEnabled,
      isEnemyShiny: _isWildEncounter && _isCurrentWildShiny,
      onPodWobbleFinished: () => _mutate(() {
        _isPodWobbling = false;
        if (_podWobbleSuccess) {
          _handleWildCaughtSuccess();
        } else {
          _handleWildCaughtEscape();
        }
      }),
      nextPartyCrabName: nextCrab?.stageNameFor(_stageFor(nextCrab)),
      onTapEnemySprite: () {
        if (_turnPhase != PocketBattleTurnPhase.idle || _isPodWobbling) {
          return;
        }
        if (_awaitingNextMoveChoice || _enemyHp <= 0) {
          _mutate(() {
            _awaitingNextMoveChoice = false;
            _mode = PocketBattleScreenMode.wildExplore;
          });
        } else if (_inMoveMenu) {
          final int slot = _cursorIndex % 4;
          if (slot >= _displayedBattleMoves.length) {
            _closeMoveMenu();
            return;
          }
          _executePlayerMove(_rawMoveIndexForDisplayedSlot(slot));
        } else {
          _mutate(() {
            _inMoveMenu = true;
            _inBagMenu = false;
            _cursorIndex = 0;
            _battleLog =
                'CHOOSE A MOVE FOR ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} (${_leadFerris.type.label})!';
          });
        }
      },
      onSwitchPartyCrab: _activeParty.length <= 1
          ? null
          : () {
              if (_turnPhase != PocketBattleTurnPhase.idle || _isPodWobbling) {
                return;
              }
              final MultiverseFerrisId prevLead = _leadFerris;
              bool didSwitch = false;
              _mutate(() {
                for (int step = 1; step <= _activeParty.length; step++) {
                  final int candIdx =
                      (_activeLeadIdx + step) % _activeParty.length;
                  if (_currentHpFor(_activeParty[candIdx]) > 0) {
                    _activeLeadIdx = candIdx;
                    break;
                  }
                }
                if (_leadFerris == prevLead) {
                  return;
                }
                didSwitch = true;
                final String hazardText =
                    _inActiveBattle ? _applyPlayerSwitchIn(_leadFerris) : '';
                if (_inActiveBattle) {
                  _isCombatEngaged = true;
                }
                _podCaptureActive = false;
                _lastPlayerBeatSummary =
                    'TAGGED IN ${_leadFerris.stageNameFor(_stageFor(_leadFerris))}!$hazardText';
                _lastEnemyBeatSummary = null;
                _combatPopupText =
                    '[TAG] GO ${_leadFerris.stageNameFor(_stageFor(_leadFerris))}!';
                _battleLog =
                    'TAG-TEAM! GO ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} (${_leadFerris.type.label})!$hazardText';
              });
              if (didSwitch && _inActiveBattle) {
                _scheduleEnemyCounterTurn();
              }
            },
    );
  }

  Widget _buildWildExploreLcd() {
    final (int cx, int cy) = _chestCoords;
    final bool chestVisible = _isOverworldChestAvailable;
    return PocketWildExploreGrid(
      wildPlayerX: _wildPlayerX,
      wildPlayerY: _wildPlayerY,
      facingX: _wildFacingX,
      facingY: _wildFacingY,
      chestX: chestVisible ? cx : -1,
      chestY: chestVisible ? cy : -1,
      leadFerris: _leadFerris,
      badgeCount: RivalTrainerSpec.defeatedCount(_defeatedTrainerIds),
      defeatedRivalIds: _defeatedRivalIds,
      objectiveBanner: _defeatedTrainerIds.isEmpty
          ? 'Walk into Tall Kelp to battle & catch, or visit Gym #1!'
          : null,
      onDpadDirection: _onDpadDirection,
    );
  }

  Widget _buildCrabdexLcd() => PocketCrabdexView(
        selectedSpecies: _selectedDexSpecies,
        seenSpecies: _seenRoster,
        caughtSpecies: _caughtRoster,
        shinyCaughtSpecies: _shinyCaughtSpecies,
        claimedMilestones:
            Set<CrabdexMilestoneTier>.unmodifiable(_claimedMilestones),
        onClaimMilestone: _claimPostgameMilestone,
        initialSubTabIndex: _dexSubTabIndex,
        evolutionStages: _evolutionStages,
        creatureLevels: _creatureLevels,
        permAtkBonus: _permAtkBonus,
        permDefBonus: _permDefBonus,
        unlockedSpecs: _unlockedSpecs,
        onSelectSpecies: (s) => _update(() {
          _selectedDexSpecies = s;
          _battleLog =
              'CRABDEX #${s.index + 1}: ${s.stageNameFor(_stageFor(s))} (${s.type.matchupSummary})';
        }),
        onEvolveSpecies: _evolveSpecies,
        onDeployAsLead: () {
          final MultiverseFerrisId prevLead = _leadFerris;
          bool didSwitchInBattle = false;
          _mutate(() {
            if (_caughtRoster.contains(_selectedDexSpecies)) {
              if (_currentHpFor(_selectedDexSpecies) <= 0) {
                _battleLog =
                    '${_selectedDexSpecies.displayName} FAINTED (0 HP)! HEAL AT CRAB CENTER FIRST!';
                return;
              }
              if (!_activeParty.contains(_selectedDexSpecies)) {
                if (_activeParty.length <
                    PocketBattleConstants.maxActivePartySize) {
                  _activeParty.add(_selectedDexSpecies);
                } else {
                  _activeParty[_activeLeadIdx] = _selectedDexSpecies;
                }
              }
              _activeLeadIdx = _activeParty.indexOf(_selectedDexSpecies);
              final bool switched = _leadFerris != prevLead;
              final String hazardText = _inActiveBattle && switched
                  ? _applyPlayerSwitchIn(_leadFerris)
                  : '';
              if (_inActiveBattle && switched) {
                _isCombatEngaged = true;
                didSwitchInBattle = true;
                _lastPlayerBeatSummary =
                    'DEPLOYED ${_selectedDexSpecies.stageNameFor(_stageFor(_selectedDexSpecies))}!$hazardText';
                _lastEnemyBeatSummary = null;
              }
              _mode = _inActiveBattle
                  ? PocketBattleScreenMode.battle
                  : PocketBattleScreenMode.wildExplore;
              _battleLog =
                  'DEPLOYED ${_selectedDexSpecies.stageNameFor(_stageFor(_selectedDexSpecies))} AS LEAD!$hazardText';
            }
          });
          if (didSwitchInBattle) {
            _scheduleEnemyCounterTurn();
          }
        },
      );
  Widget _buildSpecTreeLcd() => PocketSpecAndLeagueView(
        specPoints: _specPoints,
        unlockedSpecs: _unlockedSpecs,
        defeatedTrainerIds: _defeatedTrainerIds,
        selectedTrainerIndex:
            _cursorIndex % RivalTrainerSpec.allTrainers.length,
        initialSubTabIndex: _specsSubTabIndex,
        permAtkBonus: _permAtkBonus,
        permDefBonus: _permDefBonus,
        catchBonus: _catchBonus,
        elementalMasteryRank: _elementalMasteryRank,
        onUnlockSpec: _unlockSpecNode,
        onChallengeTrainer: _startTrainerDuel,
        onChallengeRematchTrainer: _startRematchTrainerDuel,
        onTrainElementalMastery: _trainElementalMastery,
      );
  Widget _buildTeamRosterLcd() => PocketTeamRosterGrid(
        caughtRoster: _caughtRoster,
        activeParty: _activeParty,
        leadFerris: _leadFerris,
        partyHp: _partyHp,
        evolutionStages: _evolutionStages,
        creatureLevels: _creatureLevels,
        maxHpFor: _maxHpFor,
        sanctuaryMood: ref.read(ferrisGameProvider).happiness,
        onHealParty: _inActiveBattle
            ? null
            : () => _mutate(() {
                  _resetAllPartyHp();
                  _playCue(FerrisSoundCue.pocketHealChime);
                  _battleLog =
                      'CRAB CENTER HEALED ALL PARTY CREATURES TO 100% HP!';
                }),
        onSelect: (s) {
          final MultiverseFerrisId prevLead = _leadFerris;
          bool didSwitchInBattle = false;
          _mutate(() {
            if (_currentHpFor(s) <= 0) {
              _battleLog =
                  '${s.displayName} FAINTED! SELECT A CONSCIOUS PARTY CRAB!';
              return;
            }
            if (!_activeParty.contains(s)) {
              if (_isLockedInTrainerBattle) {
                _battleLog =
                    "CAN'T ACCESS PC STORAGE MID-TRAINER DUEL! PICK AN ACTIVE PARTY CRAB!";
                _playCue(FerrisSoundCue.pocketErrorThud);
                return;
              }
              if (_activeParty.length <
                  PocketBattleConstants.maxActivePartySize) {
                _activeParty.add(s);
              } else {
                _activeParty[_activeLeadIdx] = s;
              }
            }
            _activeLeadIdx = _activeParty.indexOf(s);
            final bool switched = _leadFerris != prevLead;
            final String hazardText = _inActiveBattle && switched
                ? _applyPlayerSwitchIn(_leadFerris)
                : '';
            if (_inActiveBattle && switched) {
              _isCombatEngaged = true;
              didSwitchInBattle = true;
              _lastPlayerBeatSummary =
                  'TAGGED IN ${s.stageNameFor(_stageFor(s))}!$hazardText';
              _lastEnemyBeatSummary = null;
            }
            _battleLog = _inActiveBattle
                ? 'GO ${s.stageNameFor(_stageFor(s))}! TAGGED INTO BATTLE!$hazardText'
                : 'WITHDREW ${s.displayName} FROM PC BOX AS LEAD FIGHTER!$hazardText';
            _mode = _inActiveBattle
                ? PocketBattleScreenMode.battle
                : PocketBattleScreenMode.wildExplore;
          });
          if (didSwitchInBattle) {
            _scheduleEnemyCounterTurn();
          }
        },
      );
  Widget _buildPowerupMartLcd() => PocketPowerupMartList(
        items: BattleShopItemKind.values,
        selectedIndex: _cursorIndex,
        onSelectIndex: (int idx) => _update(() => _cursorIndex = idx),
        shellBucks: _shellBucks,
        crabPods: _crabPods,
        fieldPotions: _fieldPotions,
        catchBonusPct: _catchBonus * 100.0,
        atkBonusPct: _permAtkBonus * 100.0,
        defBonusPct: _permDefBonus * 100.0,
        atkUpgradeSteps: _atkUpgradeSteps,
        defUpgradeSteps: _defUpgradeSteps,
        ownedHeldGear: _ownedHeldGear,
        equippedHeldGearForLead: _equippedHeldGear[_leadFerris],
        computeTokens: ref.read(ferrisGameProvider).computeTokens,
        sanctuaryMood: ref.read(ferrisGameProvider).happiness,
        onHealAtCenter: null,
        onBuy: _buyShopItem,
        onBuyHeldGear: _buyHeldGearItem,
      );

  String get wildPlayerXLabel => '$_wildPlayerX,$_wildPlayerY';
}
