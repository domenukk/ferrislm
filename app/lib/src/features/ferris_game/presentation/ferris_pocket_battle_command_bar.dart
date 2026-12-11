part of 'ferris_pocket_battle_view.dart';

extension _FerrisPocketBattleCommandBarExt on _FerrisPocketBattleViewState {
  int get _chestStepsRemaining {
    final int? lastClaim = _lastChestClaimedStep;
    if (lastClaim == null) return 0;
    final int elapsed = _stepCount - lastClaim;
    return math.max(
      0,
      _FerrisPocketBattleViewState.chestRespawnCooldownSteps - elapsed,
    );
  }

  bool get _isOverworldChestAvailable => _chestStepsRemaining == 0;

  (int, int) get _chestCoords {
    final List<(int, int)> candidates =
        PocketOverworldLayout.unlockedChestCandidates(
      RivalTrainerSpec.defeatedCount(_defeatedTrainerIds),
    );
    for (int i = 0; i < candidates.length; i++) {
      final (int cx, int cy) = candidates[(_stepCount + i) % candidates.length];
      if (cx != _wildPlayerX || cy != _wildPlayerY) {
        return (cx, cy);
      }
    }
    return candidates.first;
  }

  void _claimOverworldTreasureChest() {
    final int remaining = _chestStepsRemaining;
    if (remaining > 0) {
      _playCue(FerrisSoundCue.pocketErrorThud);
      _battleLog =
          'TIDEPOOL CHEST EMPTY! NEW CHEST WASHES ASHORE IN $remaining ${remaining == 1 ? "STEP" : "STEPS"}!';
      return;
    }
    _lastChestClaimedStep = _stepCount;
    _playCue(FerrisSoundCue.pocketPodGotcha);
    final bool podBonus = _stepCount.isEven;
    _shellBucks += 75;
    if (podBonus) {
      _crabPods += 1;
    } else {
      _fieldPotions += 1;
    }
    _awardPartyXp(35);
    _battleLog = podBonus
        ? 'OPENED TIDEPOOL CHEST! +\$75 BUCKS, +1 CRAB-POD & +35 PARTY XP!'
        : 'OPENED TIDEPOOL CHEST! +\$75 BUCKS, +1 KELP TONIC & +35 PARTY XP!';
  }

  List<MultiverseMove> get _displayedBattleMoves {
    final List<MultiverseMove> all = _leadMoves;
    if (all.length <= 3) return all;
    // Render all 4 moves in the 2x2 grid (slot 2 highlights the awakened ultimate,
    // slot 3 preserves the 3rd base move instead of dropping it).
    return <MultiverseMove>[all[0], all[1], all[3], all[2]];
  }

  int _rawMoveIndexForDisplayedSlot(int slot) {
    final List<MultiverseMove> all = _leadMoves;
    if (all.length > 3) {
      if (slot == 2) return 3;
      if (slot == 3) return 2;
    }
    return slot.clamp(0, all.length - 1);
  }

  void _closeMoveMenu() {
    _mutate(() {
      _inMoveMenu = false;
      _cursorIndex = 0;
      _battleLog =
          'WHAT WILL ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} DO?';
    });
  }

  PocketCommandItem _buildMoveCommandItem(MultiverseMove move, int slot) {
    final bool isPureBuff =
        move.category == MoveCategory.support && move.power == 0;
    final double eff = move.type.effectivenessAgainst(_enemySpecies.type);
    final String? effLabel;
    final Color? effColor;
    if (isPureBuff) {
      effLabel = 'BUFF';
      effColor = const Color(0xFF0284C7);
    } else if (eff > 1.2) {
      effLabel = '2× SUPER';
      effColor = const Color(0xFF15803D);
    } else if (eff < 0.8) {
      effLabel = '0.5× WEAK';
      effColor = const Color(0xFFB91C1C);
    } else {
      effLabel = null;
      effColor = null;
    }

    return PocketCommandItem(
      label: move.name,
      key: Key('pocket_move_$slot'),
      typeLabel: move.type.label,
      typeColor: move.type.badgeColor,
      typeTextColor: move.type.badgeTextColor,
      categorySymbol: move.category.symbol,
      categoryIcon: move.category.icon,
      powerLabel: move.power > 0 ? 'PWR ${move.power}' : move.effectTag,
      badgeLabel: effLabel,
      badgeBgColor: effColor,
      badgeTextColor: Colors.white,
      onTap: () => _executePlayerMove(_rawMoveIndexForDisplayedSlot(slot)),
    );
  }

  Widget _buildLcdBottomCommandBar() {
    final bool isSuper =
        _leadFerris.type.effectivenessAgainst(_enemySpecies.type) > 1.0;
    final String effectiveLog = _battleLog;
    final List<MultiverseMove> moves = _displayedBattleMoves;
    final List<PocketCommandItem> commands = switch (_mode) {
      PocketBattleScreenMode.wildExplore ||
      PocketBattleScreenMode.crabdex ||
      PocketBattleScreenMode.specTree ||
      PocketBattleScreenMode.teamRoster ||
      PocketBattleScreenMode.powerupMart =>
        const <PocketCommandItem>[],
      PocketBattleScreenMode.battle => _awaitingNextMoveChoice
          ? _buildPostBattleCommands()
          : _inMoveMenu
              ? _buildMoveMenuCommands(moves)
              : _inBagMenu
                  ? _buildBagMenuCommands()
                  : _buildActiveBattleCommands(),
    };
    final bool isInputLocked = _turnPhase.isTurnInProgress || _isPodWobbling;
    final bool showHeaderBackStrip = _mode == PocketBattleScreenMode.battle &&
        !_awaitingNextMoveChoice &&
        _inMoveMenu &&
        moves.length >= 4;
    final Widget commandBar = PocketLcdBottomCommandBar(
      battleLog: effectiveLog,
      leadFerrisTypeLabel: _leadFerris.type.label,
      isSuper: isSuper,
      commands: commands,
      cursorIndex: _cursorIndex,
      onSelectCursor: (idx) => _update(() => _cursorIndex = idx),
      showTypeChartButton:
          _mode == PocketBattleScreenMode.battle && !_awaitingNextMoveChoice,
      isInputLocked: isInputLocked,
      onTapTypeChart: () => _update(() {
        _isTypeChartOpen = !_isTypeChartOpen;
        _playSelectBeep();
      }),
    );
    if (!showHeaderBackStrip) {
      return commandBar;
    }
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        _buildMoveMenuBackStrip(isInputLocked: isInputLocked),
        commandBar,
      ],
    );
  }

  Widget _buildMoveMenuBackStrip({required bool isInputLocked}) {
    const Color ink = Color(0xFF101810);
    return IgnorePointer(
      ignoring: isInputLocked,
      child: AnimatedOpacity(
        duration: const Duration(milliseconds: 120),
        opacity: isInputLocked ? 0.45 : 1.0,
        child: Container(
          color: ink,
          padding: const EdgeInsets.fromLTRB(6.0, 3.0, 6.0, 1.0),
          child: Row(
            children: <Widget>[
              Text(
                'MOVES (${_displayedBattleMoves.length}/4)',
                style: const TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 9.0,
                  fontWeight: FontWeight.w900,
                  color: Color(0xFFF8FCEF),
                  letterSpacing: 0.4,
                ),
              ),
              const Spacer(),
              GestureDetector(
                key: const Key('pocket_move_back'),
                behavior: HitTestBehavior.opaque,
                onTap: _closeMoveMenu,
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8.0,
                    vertical: 2.5,
                  ),
                  decoration: BoxDecoration(
                    color: const Color(0xFF273449),
                    border: Border.all(
                      color: const Color(0xFFFACC15),
                      width: 1.2,
                    ),
                    borderRadius: BorderRadius.circular(2.0),
                  ),
                  child: const Row(
                    mainAxisSize: MainAxisSize.min,
                    children: <Widget>[
                      Icon(
                        Icons.arrow_back_rounded,
                        size: 11.0,
                        color: Color(0xFFFACC15),
                      ),
                      SizedBox(width: 3.0),
                      Text(
                        'BACK [B]',
                        style: TextStyle(
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                          fontSize: 9.5,
                          fontWeight: FontWeight.w900,
                          color: Color(0xFFFACC15),
                          height: 1.0,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  List<PocketCommandItem> _buildMoveMenuCommands(List<MultiverseMove> moves) {
    if (moves.length >= 4) {
      return <PocketCommandItem>[
        for (int m = 0; m < 4; m++) _buildMoveCommandItem(moves[m], m),
      ];
    }
    return <PocketCommandItem>[
      for (int m = 0; m < moves.length; m++) _buildMoveCommandItem(moves[m], m),
      PocketCommandItem(
        label: 'BACK',
        leadingIcon: Icons.arrow_back_rounded,
        key: const Key('pocket_move_back'),
        onTap: _closeMoveMenu,
      ),
    ];
  }

  List<PocketCommandItem> _buildBagMenuCommands() {
    final int catchPct = computeLiveCatchPercent();
    return <PocketCommandItem>[
      PocketCommandItem(
        label: _isWildEncounter
            ? 'CRAB POD ($_crabPods) · $catchPct%'
            : 'CRAB POD (LOCKED)',
        key: const Key('pocket_cmd_catch'),
        badgeLabel: _isWildEncounter ? '$catchPct%' : 'GYM',
        badgeBgColor: _isWildEncounter
            ? (catchPct >= 65
                ? const Color(0xFF15803D)
                : const Color(0xFFD97706))
            : const Color(0xFF64748B),
        badgeTextColor: Colors.white,
        onTap: _attemptCatchWildFerris,
      ),
      PocketCommandItem(
        label: 'KELP TONIC ($_fieldPotions)',
        key: const Key('pocket_cmd_tonic'),
        badgeLabel: '+60% HP',
        badgeBgColor: _fieldPotions > 0
            ? const Color(0xFF16A34A)
            : const Color(0xFF64748B),
        badgeTextColor: Colors.white,
        onTap: _useKelpTonicInBattle,
      ),
      PocketCommandItem(
        label: 'PARTY ($_livingPartyCount/${_activeParty.length})',
        key: const Key('pocket_cmd_bag_party'),
        onTap: () => _mutate(() {
          _inBagMenu = false;
          _mode = PocketBattleScreenMode.teamRoster;
          _battleLog = _inActiveBattle
              ? 'BATTLE PARTY: TAG IN A CONSCIOUS PARTY CRAB!'
              : 'CRAB CENTER: SWAP PARTY CRABS OR HEAL FREE!';
        }),
      ),
      PocketCommandItem(
        label: 'BACK',
        leadingIcon: Icons.arrow_back_rounded,
        key: const Key('pocket_cmd_bag_back'),
        onTap: () => _mutate(() {
          _inBagMenu = false;
          _cursorIndex = 1;
          _battleLog =
              'WHAT WILL ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} DO?';
        }),
      ),
    ];
  }

  List<PocketCommandItem> _buildPostBattleCommands() => <PocketCommandItem>[
        PocketCommandItem(
          label: 'EXPLORE MAP',
          onTap: () => _mutate(() {
            _awaitingNextMoveChoice = false;
            _mode = PocketBattleScreenMode.wildExplore;
          }),
          key: const Key('pocket_cmd_wild'),
        ),
        PocketCommandItem(
          label: 'VISIT SHELL MART',
          onTap: () => _mutate(() {
            _awaitingNextMoveChoice = false;
            _mode = PocketBattleScreenMode.powerupMart;
            _battleLog = 'WELCOME TO THE SHELL MART! BUY TONICS, PODS & GEAR!';
          }),
          key: const Key('pocket_cmd_catch'),
        ),
        PocketCommandItem(
          label: 'CHALLENGE GYM',
          onTap: _startTrainerDuel,
          key: const Key('pocket_cmd_trainer'),
        ),
        PocketCommandItem(
          label: 'WILD ENCOUNTER',
          onTap: _spawnWildEncounter,
          key: const Key('pocket_cmd_fight'),
        ),
      ];

  List<PocketCommandItem> _buildActiveBattleCommands() {
    final int catchPct = computeLiveCatchPercent();
    return <PocketCommandItem>[
      PocketCommandItem(
        label: _overdriveCharge >= 0.99 ? 'FIGHT (MAX!)' : 'FIGHT',
        leadingIcon: _overdriveCharge >= 0.99 ? Icons.bolt_rounded : null,
        onTap: () => _mutate(() {
          _inMoveMenu = true;
          _inBagMenu = false;
          _cursorIndex = 0;
          _battleLog =
              'CHOOSE A MOVE FOR ${_leadFerris.stageNameFor(_stageFor(_leadFerris))} (${_leadFerris.type.label})!';
        }),
        key: const Key('pocket_cmd_fight'),
      ),
      PocketCommandItem(
        label: _isWildEncounter
            ? 'BAG (POD $catchPct%)'
            : 'BAG (TONIC $_fieldPotions)',
        onTap: () => _mutate(() {
          _inBagMenu = true;
          _inMoveMenu = false;
          _cursorIndex = 0;
          _battleLog = _isWildEncounter
              ? 'BAG: THROW CRAB POD ($catchPct% CATCH) OR DRINK KELP TONIC!'
              : 'BAG: DRINK KELP TONIC (+60% HP) TO STAY IN THE DUEL!';
        }),
        key: const Key('pocket_cmd_bag'),
      ),
      PocketCommandItem(
        label: 'PARTY ($_livingPartyCount/${_activeParty.length})',
        onTap: () => _mutate(() {
          _mode = PocketBattleScreenMode.teamRoster;
          _battleLog = _inActiveBattle
              ? 'BATTLE PARTY: TAG IN A CONSCIOUS PARTY CRAB!'
              : 'CRAB CENTER PC: SWAP PARTY CRABS OR HEAL FREE!';
        }),
        key: const Key('pocket_cmd_wild'),
      ),
      PocketCommandItem(
        label: _isWildEncounter ? 'RUN' : 'RUN (LOCKED)',
        onTap: _fleeWildEncounter,
        key: const Key('pocket_cmd_trainer'),
      ),
    ];
  }
}
