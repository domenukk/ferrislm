part of 'ferris_game_provider.dart';

/// Extension providing Reef Foundry 6x4 tile grid interactions, building placement,
/// drag-to-connect current pathfinding, node rotation, and station upgrades on [FerrisGameNotifier].
extension FerrisGameNotifierGrid on FerrisGameNotifier {
  static const String _keyAutoFeedUserOptIn = 'reefAutoFeedUserOptIn';

  /// Ensures `autoFeedTreat` defaults OFF when opening Reef Foundry unless the
  /// player explicitly opted in via the Auto-Pilot popover.
  void ensureAutoFeedDefaultOffUntilOptIn() {
    final Object? optedIn = _currentState.pocketRpgState[_keyAutoFeedUserOptIn];
    if (optedIn == true) return;
    if (!_currentState.enabledAutoRules
        .contains(AutoPilotRuleKind.autoFeedTreat)) {
      return;
    }
    final Set<AutoPilotRuleKind> nextRules =
        Set<AutoPilotRuleKind>.from(_currentState.enabledAutoRules)
          ..remove(AutoPilotRuleKind.autoFeedTreat);
    final Map<String, Object?> nextPocket =
        Map<String, Object?>.from(_currentState.pocketRpgState)
          ..[_keyAutoFeedUserOptIn] = false;
    _currentState = _currentState.copyWith(
      enabledAutoRules: nextRules,
      pocketRpgState: nextPocket,
    );
    if (!_isInitializing) {
      _storage.writeAutosave(_currentState);
    }
  }

  /// Toggles an Auto-Pilot rule and records explicit opt-in for `autoFeedTreat`.
  void toggleAutoPilotRuleWithOptIn(AutoPilotRuleKind rule) {
    if (rule == AutoPilotRuleKind.autoFeedTreat) {
      final bool willEnable = !_currentState.enabledAutoRules.contains(rule);
      final Map<String, Object?> nextPocket =
          Map<String, Object?>.from(_currentState.pocketRpgState)
            ..[_keyAutoFeedUserOptIn] = willEnable;
      _currentState = _currentState.copyWith(pocketRpgState: nextPocket);
    }
    toggleAutoPilotRule(rule);
  }

  void rotateBuildDirection() {
    _currentState = _currentState.copyWith(
      selectedBuildDirection:
          _currentState.selectedBuildDirection.rotatedClockwise,
    );
    _storage.writeAutosave(_currentState);
  }

  static GridDirection _resolveSmartPlaceDirection(
    int col,
    int row,
    GridDirection preferred,
  ) {
    if (col == FerrisGameConstants.coreNestCol && row > 0) {
      return GridDirection.north;
    }
    if (row == FerrisGameConstants.coreNestRow &&
        col == FerrisGameConstants.coreNestCol - 1) {
      return GridDirection.east;
    }
    final int tc = col + preferred.dx;
    final int tr = row + preferred.dy;
    final bool inBounds = tc >= 0 &&
        tc < FerrisGameConstants.gridCols &&
        tr >= 0 &&
        tr < FerrisGameConstants.gridRows;
    if (inBounds) {
      return preferred;
    }
    return col < FerrisGameConstants.coreNestCol
        ? GridDirection.east
        : GridDirection.north;
  }

  static void _autoLinkStrandedNeighborsInto(
    List<ReefTile> grid,
    int placedCol,
    int placedRow,
  ) {
    for (final GridDirection dir in GridDirection.values) {
      final int nc = placedCol - dir.dx;
      final int nr = placedRow - dir.dy;
      if (nc < 0 ||
          nc >= FerrisGameConstants.gridCols ||
          nr < 0 ||
          nr >= FerrisGameConstants.gridRows) {
        continue;
      }
      final int nIdx = nr * FerrisGameConstants.gridCols + nc;
      final ReefTile neighbor = grid[nIdx];
      if (!neighbor.kind.isBuildablePaletteItem) continue;
      final int curOutC = nc + neighbor.direction.dx;
      final int curOutR = nr + neighbor.direction.dy;
      final bool pointsOutOfBounds = curOutC < 0 ||
          curOutC >= FerrisGameConstants.gridCols ||
          curOutR < 0 ||
          curOutR >= FerrisGameConstants.gridRows;
      if (pointsOutOfBounds) {
        grid[nIdx] = neighbor.copyWith(direction: dir);
      }
    }
  }

  /// Automatically orients any unlinked or wall-facing stations toward adjacent
  /// active stations or Ferris Cove so dead-ends are effortlessly resolved.
  void autoConnectUnlinkedReefStations() {
    final List<ReefTile> updated = List<ReefTile>.from(_currentState.gridTiles);
    bool changed = false;
    for (int i = 0; i < updated.length; i++) {
      final ReefTile tile = updated[i];
      if (!tile.kind.isBuildablePaletteItem) continue;
      final int tc = tile.col + tile.direction.dx;
      final int tr = tile.row + tile.direction.dy;
      final bool inBounds = tc >= 0 &&
          tc < FerrisGameConstants.gridCols &&
          tr >= 0 &&
          tr < FerrisGameConstants.gridRows;
      final bool connected = inBounds &&
          updated[tr * FerrisGameConstants.gridCols + tc].kind !=
              ReefNodeKind.empty &&
          updated[tr * FerrisGameConstants.gridCols + tc].kind !=
              ReefNodeKind.harvester;
      if (connected) continue;
      for (final GridDirection candidate in <GridDirection>[
        GridDirection.east,
        GridDirection.north,
        GridDirection.south,
        GridDirection.west,
      ]) {
        final int nc = tile.col + candidate.dx;
        final int nr = tile.row + candidate.dy;
        if (nc < 0 ||
            nc >= FerrisGameConstants.gridCols ||
            nr < 0 ||
            nr >= FerrisGameConstants.gridRows) {
          continue;
        }
        final ReefTile dest = updated[nr * FerrisGameConstants.gridCols + nc];
        if (dest.kind != ReefNodeKind.empty &&
            dest.kind != ReefNodeKind.harvester) {
          updated[i] = tile.copyWith(direction: candidate);
          changed = true;
          break;
        }
      }
    }
    if (changed) {
      _currentState = _currentState.copyWith(gridTiles: updated);
      _storage.writeAutosave(_currentState);
    }
  }

  bool hasBugNearTile(int col, int row) {
    return _currentState.packets.any(
      (p) => p.isBug && ((p.col - col).abs() + (p.row - row).abs() <= 1),
    );
  }

  void inspectOccupiedTile(int col, int row) {
    if (!isGridCoordinateValid(col, row)) return;
    final List<ReefTile> grid = ensureFullReefGrid(_currentState.gridTiles);
    final int idx = row * FerrisGameConstants.gridCols + col;
    final ReefTile existing = grid[idx];
    if (existing.kind == ReefNodeKind.empty) return;
    if (existing.kind == ReefNodeKind.coreNest) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Ferris Cove terminal — route streams here to deliver Shells.',
      );
      return;
    }
    _currentState = _currentState.copyWith(
      statusTickerMessage:
          'Selected ${existing.kind.displayName} Lv.${existing.level} (${existing.direction.arrowSymbol}) at ($col, $row) — tap again or press R to rotate.',
    );
  }

  void rotateGridTile(int col, int row) {
    if (!isGridCoordinateValid(col, row)) return;
    final List<ReefTile> grid = ensureFullReefGrid(_currentState.gridTiles);
    final int idx = row * FerrisGameConstants.gridCols + col;
    final ReefTile existing = grid[idx];
    if (!existing.kind.isBuildablePaletteItem) return;
    final GridDirection rotatedDir = existing.direction.rotatedClockwise;
    final List<ReefTile> updated = List<ReefTile>.from(grid)
      ..[idx] = existing.copyWith(direction: rotatedDir);
    _currentState = _currentState.copyWith(
      gridTiles: updated,
      statusTickerMessage:
          'Rotated ${existing.kind.displayName} at ($col, $row) to ${rotatedDir.arrowSymbol}.',
    );
    _playSound(
      FerrisSoundCue.coralPlant,
      impact: FerrisSoundImpact.interactive,
    );
    _storage.writeAutosave(_currentState);
  }

  void onGridTileTapped(int col, int row) {
    if (!isGridCoordinateValid(col, row)) return;
    if (_tryZapBugAt(col, row)) return;

    final List<ReefTile> grid = ensureFullReefGrid(_currentState.gridTiles);
    final int idx = row * FerrisGameConstants.gridCols + col;
    final ReefTile existing = grid[idx];

    if (existing.kind == ReefNodeKind.coreNest) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Ferris Cove terminal — route streams here to deliver Shells.',
      );
      return;
    }

    final ReefNodeKind buildKind = _currentState.selectedBuildKind;

    if (buildKind == ReefNodeKind.empty) {
      _recycleGridTileIfOccupied(col, row, idx, existing);
      return;
    }

    if (existing.kind != ReefNodeKind.empty) {
      _interactWithOccupiedTile(col, row, idx, existing);
      return;
    }

    if (buildKind.unlockLevel > _currentState.level ||
        _currentState.computeTokens < buildKind.tokenCost) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Need Level ${buildKind.unlockLevel} & ${buildKind.tokenCost} Shells for ${buildKind.displayName}!',
      );
      return;
    }

    final GridDirection placeDir = _resolveSmartPlaceDirection(
      col,
      row,
      _currentState.selectedBuildDirection,
    );
    final updated = List<ReefTile>.from(grid)
      ..[idx] = ReefTile(
          col: col, row: row, kind: buildKind, direction: placeDir, level: 1);
    if (buildKind != ReefNodeKind.harvester) {
      _autoLinkStrandedNeighborsInto(updated, col, row);
    }
    _playSound(FerrisSoundCue.coralPlant);
    _awardRewards(
      source: FerrisXpSource.unspecified,
      tokensDelta: -buildKind.tokenCost,
      xpDelta: 0,
      happinessDelta: 0.03,
      gridTilesOverride: updated,
      statusMessage:
          'Placed ${buildKind.displayName} (${placeDir.arrowSymbol}) at ($col, $row)!',
    );
  }

  bool _tryZapBugAt(int col, int row) {
    int bugIndex = _currentState.packets
        .indexWhere((p) => p.col == col && p.row == row && p.isBug);
    if (bugIndex == -1) {
      bugIndex = _currentState.packets.indexWhere(
        (p) => p.isBug && ((p.col - col).abs() + (p.row - row).abs() <= 1),
      );
    }
    if (bugIndex == -1) return false;

    final updatedPackets = List<PacketEntity>.from(_currentState.packets)
      ..removeAt(bugIndex);
    _currentState = _currentState.copyWith(
      packets: updatedPackets,
      totalBugsZapped: _currentState.totalBugsZapped + 1,
    );
    _playSound(
      FerrisSoundCue.urchinZap,
      impact: FerrisSoundImpact.interactive,
    );
    _awardRewards(
      source: FerrisXpSource.unspecified,
      tokensDelta: 16,
      sparksDelta: FerrisGameConstants.turretZapBonusSparks,
      xpDelta: 0,
      happinessDelta: 0.06,
      statusMessage:
          'Anemone sweep cleared a Sea Urchin! (+${FerrisGameConstants.turretZapBonusSparks} Sparks)',
    );
    return true;
  }

  void _recycleGridTileIfOccupied(
    int col,
    int row,
    int idx,
    ReefTile existing,
  ) {
    if (existing.kind == ReefNodeKind.empty) return;
    final updated = List<ReefTile>.from(_currentState.gridTiles)
      ..[idx] = ReefTile(col: col, row: row);
    _currentState = _currentState.copyWith(
      gridTiles: updated,
      computeTokens:
          (_currentState.computeTokens + (existing.kind.tokenCost ~/ 2))
              .clamp(0, FerrisGameConstants.maxAccountTokens),
      statusTickerMessage:
          'Recycled ${existing.kind.displayName} (+${existing.kind.tokenCost ~/ 2} Shells).',
    );
    _playSound(FerrisSoundCue.bubblePop);
    _storage.writeAutosave(_currentState);
  }

  void _interactWithOccupiedTile(
    int col,
    int row,
    int idx,
    ReefTile existing,
  ) {
    if (existing.kind == ReefNodeKind.capacitor &&
        existing.charge >= FerrisGameConstants.capacitorReadyChargeThreshold) {
      final updated = List<ReefTile>.from(_currentState.gridTiles)
        ..[idx] = existing.copyWith(charge: 0.0);
      final int surgeTicks =
          math.max(_currentState.overclockTicksRemaining, 24);
      final bool wasOverclocked = _currentState.overclockTicksRemaining > 0;
      _playSound(FerrisSoundCue.tideSurge);
      _triggerMascotCelebration(FerrisSecretMode.supernovaOrb);
      _awardRewards(
        source: FerrisXpSource.unspecified,
        sparksDelta: 0,
        xpDelta: 0,
        happinessDelta: wasOverclocked ? 0.0 : 0.04,
        overclockTicks: surgeTicks,
        gridTilesOverride: updated,
        statusMessage:
            'Tidal Geyser triggered! 2× Tidal Surge active ($surgeTicks ticks)!',
      );
      return;
    }

    rotateGridTile(col, row);
  }

  /// Fluid drag-to-connect gesture: aims `(fromCol, fromRow)` directly into
  /// `(toCol, toRow)` and automatically lays down a Current (`conveyor`) if
  /// `(toCol, toRow)` is empty.
  void dragConnectTiles(int fromCol, int fromRow, int toCol, int toRow) {
    if (fromCol == toCol && fromRow == toRow) return;
    if ((toCol - fromCol).abs() + (toRow - fromRow).abs() > 1) {
      int curC = fromCol, curR = fromRow;
      while (curC != toCol || curR != toRow) {
        final stepC = curC != toCol ? curC + (toCol - curC).sign : curC;
        final stepR = curC != toCol ? curR : (curR + (toRow - curR).sign);
        dragConnectTiles(curC, curR, stepC, stepR);
        curC = stepC;
        curR = stepR;
      }
      return;
    }
    final nextState = FerrisCompanionMechanics.connectAdjacentMetroTiles(
      _currentState,
      fromCol: fromCol,
      fromRow: fromRow,
      toCol: toCol,
      toRow: toRow,
    );
    if (nextState == null) return;
    _currentState = nextState;
    _storage.writeAutosave(_currentState);
  }

  void upgradeGridTile(int col, int row) {
    if (!isGridCoordinateValid(col, row)) return;
    final List<ReefTile> grid = ensureFullReefGrid(_currentState.gridTiles);
    final int idx = row * FerrisGameConstants.gridCols + col;
    if (idx < 0 || idx >= grid.length) return;
    final tile = grid[idx];
    if (!tile.kind.isUpgradeableStation) {
      if (tile.kind != ReefNodeKind.empty) {
        _currentState = _currentState.copyWith(
          statusTickerMessage: '${tile.kind.displayName} cannot be upgraded.',
        );
      }
      return;
    }
    if (tile.level >= FerrisGameConstants.maxStationLevel) {
      _currentState = _currentState.copyWith(
          statusTickerMessage:
              '${tile.kind.displayName} is already max level.');
      return;
    }
    final int cost = FerrisGameConstants.manualUpgradeCostStep * tile.level;
    if (_currentState.computeTokens < cost) return;

    final updated = List<ReefTile>.from(grid)
      ..[idx] = tile.copyWith(level: tile.level + 1);
    _playSound(FerrisSoundCue.coralPlant);
    _awardRewards(
      source: FerrisXpSource.unspecified,
      tokensDelta: -cost,
      happinessDelta: 0.05,
      gridTilesOverride: updated,
      statusMessage:
          'Upgraded ${tile.kind.displayName} at ($col, $row) to Level ${tile.level + 1}!',
    );
  }

  void upgradeBestPlacedNode() {
    int bestIdx = -1, lowestLv = 99;
    for (int i = 0; i < _currentState.gridTiles.length; i++) {
      final t = _currentState.gridTiles[i];
      if (t.kind.isUpgradeableStation &&
          t.level < FerrisGameConstants.maxStationLevel &&
          t.level < lowestLv) {
        lowestLv = t.level;
        bestIdx = i;
      }
    }
    if (bestIdx != -1) {
      upgradeGridTile(_currentState.gridTiles[bestIdx].col,
          _currentState.gridTiles[bestIdx].row);
    }
  }

  static const int _starterBlueprintUnlockLevel = 1;
  static const int _quantizerBlueprintUnlockLevel = 4;
  static const int _fortressBlueprintUnlockLevel = 6;

  /// Required companion level before [preset] can be loaded in Sandbox mode.
  static int blueprintUnlockLevel(FoundryBlueprintPreset preset) =>
      switch (preset) {
        FoundryBlueprintPreset.starterPipeline => _starterBlueprintUnlockLevel,
        FoundryBlueprintPreset.quantizerLoop => _quantizerBlueprintUnlockLevel,
        FoundryBlueprintPreset.moeTurretFortress =>
          _fortressBlueprintUnlockLevel,
      };

  static int _stationUpgradeInvestedCost(int fromLevel, int toLevel) {
    int cost = 0;
    for (int lv = fromLevel; lv < toLevel; lv++) {
      cost += FerrisGameConstants.manualUpgradeCostStep * lv;
    }
    return cost;
  }

  /// Computes the non-negative net Shell cost to reconfigure [currentGrid]
  /// into [targetGrid], reusing matching owned stations, crediting surplus
  /// stations at their standard 50% recycle value, and charging full build
  /// plus upgrade deltas for any additional stations or higher levels.
  static int computeBlueprintNetCost({
    required List<ReefTile> currentGrid,
    required List<ReefTile> targetGrid,
  }) {
    final Map<ReefNodeKind, List<int>> ownedByKind =
        <ReefNodeKind, List<int>>{};
    for (final ReefTile tile in currentGrid) {
      if (!tile.kind.isBuildablePaletteItem) continue;
      ownedByKind.putIfAbsent(tile.kind, () => <int>[]).add(tile.level);
    }
    final Map<ReefNodeKind, List<int>> targetByKind =
        <ReefNodeKind, List<int>>{};
    for (final ReefTile tile in targetGrid) {
      if (!tile.kind.isBuildablePaletteItem) continue;
      targetByKind.putIfAbsent(tile.kind, () => <int>[]).add(tile.level);
    }

    int buildAndUpgradeCost = 0;
    int surplusRecycleCredit = 0;
    for (final ReefNodeKind kind in ReefNodeKind.values) {
      if (!kind.isBuildablePaletteItem) continue;
      final List<int> owned = List<int>.from(ownedByKind[kind] ?? const <int>[])
        ..sort((int a, int b) => b.compareTo(a));
      final List<int> needed =
          List<int>.from(targetByKind[kind] ?? const <int>[])
            ..sort((int a, int b) => b.compareTo(a));
      final int reused = math.min(owned.length, needed.length);
      for (int i = 0; i < reused; i++) {
        if (needed[i] > owned[i]) {
          buildAndUpgradeCost += _stationUpgradeInvestedCost(
            owned[i],
            needed[i],
          );
        }
      }
      for (int i = reused; i < needed.length; i++) {
        buildAndUpgradeCost +=
            kind.tokenCost + _stationUpgradeInvestedCost(1, needed[i]);
      }
      for (int i = reused; i < owned.length; i++) {
        surplusRecycleCredit += kind.tokenCost ~/ 2;
      }
    }
    return math.max(0, buildAndUpgradeCost - surplusRecycleCredit);
  }

  static bool _gridsMatch(List<ReefTile> a, List<ReefTile> b) {
    if (a.length != b.length) return false;
    for (int i = 0; i < a.length; i++) {
      if (a[i].kind != b[i].kind ||
          a[i].direction != b[i].direction ||
          a[i].level != b[i].level) {
        return false;
      }
    }
    return true;
  }

  void applyBlueprint(FoundryBlueprintPreset preset) {
    final String label = FerrisReefBlueprints.blueprintLabel(preset);
    final int requiredLevel = blueprintUnlockLevel(preset);
    if (_currentState.level < requiredLevel) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Reach Level $requiredLevel to unlock "$label" blueprint!',
      );
      return;
    }

    final List<ReefTile> currentGrid = ensureFullReefGrid(
      _currentState.gridTiles,
    );
    final List<ReefTile> targetGrid =
        FerrisReefSimulator.buildBlueprintGrid(preset);
    if (_gridsMatch(currentGrid, targetGrid)) {
      _currentState = _currentState.copyWith(
        statusTickerMessage: '"$label" is already active on the Reef Lagoon!',
      );
      return;
    }

    final int netCost = computeBlueprintNetCost(
      currentGrid: currentGrid,
      targetGrid: targetGrid,
    );
    if (_currentState.computeTokens < netCost) {
      _currentState = _currentState.copyWith(
        statusTickerMessage:
            'Need $netCost Shells to build "$label" (have ${_currentState.computeTokens})!',
      );
      return;
    }

    final List<PacketEntity> nextPackets;
    if (netCost == 0 && _currentState.packets.isNotEmpty) {
      nextPackets = _currentState.packets.where((PacketEntity p) {
        final int idx = p.row * FerrisGameConstants.gridCols + p.col;
        return idx >= 0 &&
            idx < targetGrid.length &&
            targetGrid[idx].kind != ReefNodeKind.empty;
      }).toList(growable: false);
    } else {
      nextPackets = preset == FoundryBlueprintPreset.starterPipeline
          ? <PacketEntity>[
              PacketEntity(
                id: _nextPacketId++,
                col: 3,
                row: 0,
                progress: 0.35,
                valueMultiplier: 1.0,
                colorIndex: 0,
              ),
              PacketEntity(
                id: _nextPacketId++,
                col: 4,
                row: 0,
                progress: 0.55,
                valueMultiplier: 3.5,
                colorIndex: 2,
              ),
            ]
          : <PacketEntity>[
              PacketEntity(
                id: _nextPacketId++,
                col: 2,
                row: 1,
                progress: 0.1,
                valueMultiplier: 2.5,
                colorIndex: 1,
              ),
              PacketEntity(
                id: _nextPacketId++,
                col: 4,
                row: 1,
                progress: 0.6,
                valueMultiplier: 6.25,
                colorIndex: 3,
              ),
              PacketEntity(
                id: _nextPacketId++,
                col: 1,
                row: 2,
                progress: 0.2,
                isBug: true,
                colorIndex: 5,
              ),
            ];
    }

    final String costSuffix = netCost > 0 ? ' (-$netCost Shells)' : '';
    _suppressBlueprintPlacementTracking = true;
    try {
      _currentState = _currentState.copyWith(
        computeTokens: (_currentState.computeTokens - netCost)
            .clamp(0, FerrisGameConstants.maxAccountTokens),
        gridTiles: targetGrid,
        packets: nextPackets,
        statusTickerMessage: 'Loaded "$label" onto the Reef Lagoon!$costSuffix',
      );
    } finally {
      _suppressBlueprintPlacementTracking = false;
    }
    _playSound(FerrisSoundCue.tideSurge);
    _storage.writeAutosave(_currentState);
  }
}
