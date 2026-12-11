part of 'ferris_reef_foundry_view.dart';

/// Tide Run lifecycle, persistence, end-of-run payout, and keyboard routing
/// extension for [_FerrisReefFoundryViewState].
extension _FerrisReefTideControllerExt on _FerrisReefFoundryViewState {
  TideRunState _createInitialTideRunState({
    bool autoConnect = false,
    TideMapLayout? mapLayout,
    int? seedOverride,
  }) {
    final FerrisGameState game = ref.read(ferrisGameProvider);
    final TideRunState initial = TideRunState.initial(
      seed:
          seedOverride ?? (DateTime.now().millisecondsSinceEpoch & 0x7FFFFFFF),
      mapLayout: mapLayout ?? _selectedTideMap,
      bonusStreams: ReefResearchCatalog.bonusStartingStreams(
        game.researchRank(ReefResearchPerk.reefStartStreams),
      ),
      bonusQueueCapacity: ReefResearchCatalog.bonusQueueCapacity(
        game.researchRank(ReefResearchPerk.reefQueueCapacity),
      ),
      hasFourthDraftCard: ReefResearchCatalog.hasFourthDraftCard(
        game.researchRank(ReefResearchPerk.reefFourthDraftCard),
      ),
      coveDeliveryMultiplier: ReefResearchCatalog.coveDeliveryMultiplier(
        game.researchRank(ReefResearchPerk.coveDeliveryBonus),
      ),
    );
    return autoConnect ? initial.autoConnectHarvesters() : initial;
  }

  void _launchTideRun(TideMapLayout mapLayout, {int? seedOverride}) {
    if (ref.read(ferrisGameProvider).isPaused) {
      _gameNotifier.togglePauseInGame();
    }
    _updateView(() {
      _cursorCol = -1;
      _cursorRow = -1;
      _hoverCol = -1;
      _hoverRow = -1;
      _selectedTideMap = mapLayout;
      _selectedTideCard = null;
      _tideEraseMode = false;
      _showingEndCard = false;
      if (_simSpeed == ReefSimSpeed.paused) {
        _simSpeed = ReefSimSpeed.normal;
      }
      _tideRunState = _createInitialTideRunState(
        autoConnect: true,
        mapLayout: mapLayout,
        seedOverride: seedOverride,
      );
    });
    _persistTideRunState();
    _syncDriveTimer();
  }

  void _finishAndCashOutTideRun() {
    final TideRunState? current = _tideRunState;
    if (current == null || _showingEndCard) return;
    _updateView(() {
      _tideRunState = current.finishAndCashOut();
    });
    _syncDriveTimer();
    _checkTideRunEndDialog();
  }

  void _requestExitTideRunToSandbox(FerrisGameThemePalette palette) {
    final TideRunState? current = _tideRunState;
    if (current == null) return;
    if (current.outcome == TideRunOutcome.flooded ||
        current.outcome == TideRunOutcome.completed) {
      _exitTideRunToSandbox();
      return;
    }
    unawaited(
      showReefTideExitConfirmDialog(
        context: context,
        palette: palette,
        week: current.week,
        score: current.score,
        onFinishAndCashOut: _finishAndCashOutTideRun,
        onConfirmAbort: _exitTideRunToSandbox,
      ),
    );
  }

  void _exitTideRunToSandbox() {
    _updateView(() {
      _cursorCol = -1;
      _cursorRow = -1;
      _hoverCol = -1;
      _hoverRow = -1;
      _showingEndCard = false;
      _selectedTideCard = null;
      _tideEraseMode = false;
      _tideRunState = null;
    });
    _persistTideRunState();
    _syncDriveTimer();
  }

  void _stepTideRun({
    bool autoConnectFirst = false,
    bool persistImmediately = false,
  }) {
    final TideRunState? current = _tideRunState;
    if (current == null) return;
    final TideRunState base =
        autoConnectFirst ? current.autoConnectHarvesters() : current;
    final TideRunState next = base.step();
    _updateView(() {
      _tideRunState = next;
    });
    _scheduleThrottledTidePersist(
      forceImmediate: persistImmediately || autoConnectFirst,
    );
    if (next.outcome != TideRunOutcome.inProgress) {
      _syncDriveTimer();
    }
    _checkTideRunEndDialog();
  }

  void _placeTideStream(
    int col,
    int row,
    GridDirection direction,
  ) {
    final TideRunState? current = _tideRunState;
    if (current == null) return;
    final TideRunState? next = current.placeStream(col, row, direction);
    if (next == null) return;
    _updateView(() {
      _tideRunState = next;
    });
    _persistTideRunState();
  }

  bool _applySelectedTideCard(int col, int row) {
    final TideRunState? current = _tideRunState;
    final DraftCardKind? card = _selectedTideCard;
    if (current == null || card == null) return false;
    final TideRunState? next = current.placeCardOnTile(
      card,
      col,
      row,
      preferredDirection: _tidePlaceDirection,
    );
    if (next == null) return false;
    final int remaining = next.ownedCards[card] ?? 0;
    _updateView(() {
      _tideRunState = next;
      if (remaining <= 0) {
        _selectedTideCard = null;
      }
    });
    _spawnBoardBurst(
      col,
      row,
      card.nodeKind?.accentColor ?? ReefFoundryConstants.goldHighlightColor,
    );
    _persistTideRunState();
    return true;
  }

  void _handleTideTileTap(int col, int row, {required bool isSecondTap}) {
    final TideRunState? current = _tideRunState;
    if (current == null) return;

    if (_selectedTideCard != null) {
      _applySelectedTideCard(col, row);
      return;
    }

    if (_tideEraseMode) {
      final TideRunState? reclaimed = current.removeStream(col, row);
      if (reclaimed != null) {
        _updateView(() => _tideRunState = reclaimed);
        _spawnBoardBurst(col, row, ReefFoundryConstants.warningRoseColor);
        _persistTideRunState();
      }
      return;
    }

    final TideRunState? zapped = current.zapUrchinAt(col, row);
    if (zapped != null) {
      _updateView(() => _tideRunState = zapped);
      _spawnBoardBurst(col, row, ReefFoundryConstants.warningRoseColor);
      _persistTideRunState();
      return;
    }

    final ReefTile tile = current.grid[row][col];
    if (tile.kind == ReefNodeKind.empty) {
      _placeTideStream(col, row, _tidePlaceDirection);
      _spawnBoardBurst(col, row, ReefFoundryConstants.tealLineColor);
    } else if (isSecondTap && tile.kind.isBuildablePaletteItem) {
      _updateView(() {
        _tideRunState = current.rotateTile(col, row);
      });
      _spawnBoardBurst(col, row, tile.kind.accentColor);
      _persistTideRunState();
    }
  }

  void _connectTideTiles(int fromCol, int fromRow, int toCol, int toRow) {
    final TideRunState? current = _tideRunState;
    if (current == null) return;
    _updateView(() {
      _tideRunState = current.connectTiles(fromCol, fromRow, toCol, toRow);
    });
    _persistTideRunState();
  }

  void _selectTideDraftCard(int index) {
    final TideRunState? current = _tideRunState;
    if (current == null) return;
    _updateView(() {
      _tideRunState = current.selectDraftCard(index);
    });
    _persistTideRunState();
  }

  void _confirmTideDraftCard() {
    final TideRunState? current = _tideRunState;
    if (current == null) return;
    _updateView(() {
      _tideRunState = current.confirmDraftCard();
    });
    _persistTideRunState();
    _syncDriveTimer();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) _focusNode.requestFocus();
    });
  }

  void _upgradeTideStation(int col, int row) {
    final TideRunState? current = _tideRunState;
    if (current == null) return;
    final TideRunState? next = current.upgradeStation(col, row);
    if (next == null) return;
    _updateView(() {
      _tideRunState = next;
      if (_selectedTideCard == DraftCardKind.upgrade &&
          !next.canPlaceCard(DraftCardKind.upgrade)) {
        _selectedTideCard = null;
      }
    });
    _persistTideRunState();
  }

  int _computeEarnedTideStars(FerrisGameState game) {
    final int maxWeeks = safeJsonInt(
      game.pocketRpgState[FerrisLogbookConstants.keyTideRunsMaxWeeks],
      0,
    );
    final int best = math.max(_tideBestScore, maxWeeks * 45);
    int stars = 0;
    if (maxWeeks >= 2 || best >= 50) stars += 2;
    if (maxWeeks >= 4 || best >= 150) stars += 2;
    if (maxWeeks >= 6 || best >= 300) stars += 2;
    return stars;
  }

  void _checkTideRunEndDialog() {
    final TideRunState? state = _tideRunState;
    if (state == null || _showingEndCard) return;
    if (state.outcome == TideRunOutcome.flooded ||
        state.outcome == TideRunOutcome.completed) {
      _showingEndCard = true;
      final int previousBestScore =
          math.max(_tideBestScore, _gameNotifier.persistedTideRunBestScore);
      final int astralBonusSparks =
          _gameNotifier.previewAstralSurgeBonusSparks();
      final TideRunResults results = TideRunResults.fromRun(
        state: state,
        previousBestScore: previousBestScore,
        astralBonusSparks: astralBonusSparks,
      );
      if (results.bestScore > _tideBestScore) {
        _tideBestScore = results.bestScore;
      }
      _tidePersistTimer?.cancel();
      _tidePersistTimer = null;
      _tideRunDirtyForPersist = false;
      _isPersistingOwnTideState = true;
      try {
        _gameNotifier.recordTideRunResults(results);
        _gameNotifier.saveActiveTideRunState(
          null,
          bestScore: _tideBestScore,
        );
        _lastObservedRawActiveTide = ref
            .read(ferrisGameProvider)
            .pocketRpgState[FerrisGameState.jsonKeyActiveTideRun];
        _lastObservedPersistedBest = _gameNotifier.persistedTideRunBestScore;
      } finally {
        _isPersistingOwnTideState = false;
      }
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (!mounted) return;
        ModalGate.show<void>(
          context: context,
          barrierDismissible: false,
          builder: (BuildContext dialogCtx) => ReefTideRunEndCard(
            results: results,
            onPlayAgain: () {
              Navigator.of(dialogCtx).pop();
              _launchTideRun(_selectedTideMap);
            },
            onClose: () {
              Navigator.of(dialogCtx).pop();
              _exitTideRunToSandbox();
            },
          ),
        );
      });
    }
  }

  KeyEventResult _handleReefKeyEvent(
    FocusNode node,
    KeyEvent event,
    FerrisGameState game,
    FerrisGameNotifier notifier,
  ) {
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return KeyEventResult.ignored;
    }
    final int baseCol = _cursorCol < 0 ? 1 : _cursorCol;
    final int baseRow = _cursorRow < 0 ? 1 : _cursorRow;
    final LogicalKeyboardKey key = event.logicalKey;
    if (key == LogicalKeyboardKey.arrowLeft || key == LogicalKeyboardKey.keyA) {
      _updateFocusedCursor(baseCol - 1, baseRow);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.arrowRight ||
        key == LogicalKeyboardKey.keyD) {
      _updateFocusedCursor(baseCol + 1, baseRow);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.arrowUp || key == LogicalKeyboardKey.keyW) {
      _updateFocusedCursor(baseCol, baseRow - 1);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.arrowDown || key == LogicalKeyboardKey.keyS) {
      _updateFocusedCursor(baseCol, baseRow + 1);
      return KeyEventResult.handled;
    }

    // Strict Dual-State Isolation: during Tide Run, ZERO key events touch Sandbox notifier!
    final TideRunState? tideRun = _tideRunState;
    if (tideRun != null) {
      if (key == LogicalKeyboardKey.space || key == LogicalKeyboardKey.enter) {
        _updateFocusedCursor(baseCol, baseRow);
        _handleTideTileTap(baseCol, baseRow, isSecondTap: true);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.keyR) {
        if (_cursorCol >= 0 &&
            _cursorRow >= 0 &&
            tideRun.grid[_cursorRow][_cursorCol].kind.isBuildablePaletteItem) {
          _updateView(() {
            _tideRunState = tideRun.rotateTile(_cursorCol, _cursorRow);
          });
          _persistTideRunState();
        } else {
          _updateView(() {
            _tidePlaceDirection = _tidePlaceDirection.rotatedClockwise;
          });
        }
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.keyU) {
        _updateFocusedCursor(baseCol, baseRow);
        _upgradeTideStation(baseCol, baseRow);
        return KeyEventResult.handled;
      }
      return KeyEventResult.ignored;
    }

    if (key == LogicalKeyboardKey.space || key == LogicalKeyboardKey.enter) {
      _updateFocusedCursor(baseCol, baseRow);
      notifier.onGridTileTapped(baseCol, baseRow);
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.keyR) {
      if (_cursorCol >= 0 &&
          _cursorRow >= 0 &&
          game.tileAt(_cursorCol, _cursorRow).kind.isBuildablePaletteItem) {
        notifier.rotateGridTile(_cursorCol, _cursorRow);
      }
      notifier.rotateBuildDirection();
      return KeyEventResult.handled;
    }
    if (key == LogicalKeyboardKey.keyU) {
      _updateFocusedCursor(baseCol, baseRow);
      notifier.upgradeGridTile(baseCol, baseRow);
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }
}
