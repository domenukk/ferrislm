part of 'reef_tide_run.dart';

/// Card placement, rock dredging, urchin sweeping, and stream removal actions
/// for an active [TideRunState].
extension TideRunCardActions on TideRunState {
  /// Places or applies a drafted [card] onto `(col, row)`, consuming 1 copy
  /// via [TideRunState.consumeCardForPlacement] when the target tile is valid.
  TideRunState? placeCardOnTile(
    DraftCardKind card,
    int col,
    int row, {
    GridDirection preferredDirection = GridDirection.east,
  }) {
    if (col < 0 ||
        col >= FerrisGameConstants.gridCols ||
        row < 0 ||
        row >= FerrisGameConstants.gridRows) {
      return null;
    }
    if (card == DraftCardKind.streams) {
      return placeStream(col, row, preferredDirection);
    }
    if (!canPlaceCard(card)) return null;

    if (card == DraftCardKind.upgrade) {
      return upgradeStation(col, row);
    }
    if (card == DraftCardKind.dredge) {
      return _applyDredgeCard(col, row);
    }

    final ReefNodeKind? targetKind = card.nodeKind;
    if (targetKind == null || isRockAt(col, row)) return null;

    final ReefTile existing = grid[row][col];
    final bool canReplace = existing.kind == ReefNodeKind.empty ||
        existing.kind == ReefNodeKind.conveyor;
    if (!canReplace) return null;

    final TideRunState? consumed = consumeCardForPlacement(card);
    if (consumed == null) return null;

    final List<List<ReefTile>> nextGrid =
        consumed.grid.map((r) => List<ReefTile>.from(r)).toList();
    final GridDirection effectiveDir = TideRunState._resolveSmartDirection(
      nextGrid,
      col,
      row,
      existing.kind == ReefNodeKind.conveyor
          ? existing.direction
          : preferredDirection,
    );
    nextGrid[row][col] = ReefTile(
      col: col,
      row: row,
      kind: targetKind,
      direction: effectiveDir,
      level: 1,
    );
    TideRunState._autoOrientAdjacentHarvesters(nextGrid, col, row);

    final int nextStreamsUsed = existing.kind == ReefNodeKind.conveyor
        ? math.max(0, consumed.streamsUsed - 1)
        : consumed.streamsUsed;

    List<TideRunPacket> nextPackets = consumed.packets;
    int bonusScore = 0;
    int zappedDelta = 0;
    if (targetKind == ReefNodeKind.turret) {
      final List<TideRunPacket> filtered = <TideRunPacket>[];
      for (final TideRunPacket p in consumed.packets) {
        if (p.isHazard &&
            (p.col - col).abs() <= 1 &&
            (p.row - row).abs() <= 1) {
          bonusScore += TideRunConstants.urchinZapBonusScore;
          zappedDelta += 1;
        } else {
          filtered.add(p);
        }
      }
      nextPackets = filtered;
    }

    return consumed.copyWith(
      grid: nextGrid,
      streamsUsed: nextStreamsUsed,
      packets: nextPackets,
      score: consumed.score + bonusScore,
      urchinsZapped: consumed.urchinsZapped + zappedDelta,
    );
  }

  TideRunState? _applyDredgeCard(int col, int row) {
    final String key = TideRunState.queueKey(col, row);
    // 1. Clear a coral boulder obstacle on Kelp Maze / Vent Ridge
    if (isRockAt(col, row)) {
      final TideRunState? consumed =
          consumeCardForPlacement(DraftCardKind.dredge);
      if (consumed == null) return null;
      final Set<String> nextCleared = Set<String>.from(consumed.clearedRocks)
        ..add(key);
      return consumed.copyWith(
        clearedRocks: nextCleared,
        score: consumed.score + TideRunConstants.dredgeClearBonusScore,
      );
    }

    // 2. Cleanse Sea Urchin hazard(s) at or adjacent to (col, row)
    final bool hasNearbyUrchin = packets.any(
      (p) => p.isHazard && (p.col - col).abs() + (p.row - row).abs() <= 1,
    );
    if (hasNearbyUrchin) {
      final TideRunState? consumed =
          consumeCardForPlacement(DraftCardKind.dredge);
      if (consumed == null) return null;
      int cleared = 0;
      final List<TideRunPacket> remaining = <TideRunPacket>[];
      for (final TideRunPacket p in consumed.packets) {
        if (p.isHazard && (p.col - col).abs() + (p.row - row).abs() <= 1) {
          cleared += 1;
        } else {
          remaining.add(p);
        }
      }
      return consumed.copyWith(
        packets: remaining,
        score:
            consumed.score + cleared * TideRunConstants.dredgeClearBonusScore,
        urchinsZapped: consumed.urchinsZapped + cleared,
      );
    }

    // 3. Flush a jammed/overflowing station queue
    final StationQueueState? q = stationQueues[key];
    if (q != null && (q.queueCount > 0 || q.overflowSeconds > 0.0)) {
      final TideRunState? consumed =
          consumeCardForPlacement(DraftCardKind.dredge);
      if (consumed == null) return null;
      final Map<String, StationQueueState> nextQueues =
          Map<String, StationQueueState>.from(consumed.stationQueues);
      nextQueues[key] = q.copyWith(
        queueCount: q.queueCount ~/ 2,
        overflowSeconds: 0.0,
      );
      return consumed.copyWith(stationQueues: nextQueues);
    }

    return null;
  }

  /// Removes a placed Current (`conveyor`) in Erase mode, refunding 1 stream.
  TideRunState? removeStream(int col, int row) {
    if (col < 0 ||
        col >= FerrisGameConstants.gridCols ||
        row < 0 ||
        row >= FerrisGameConstants.gridRows) {
      return null;
    }
    final ReefTile existing = grid[row][col];
    if (existing.kind != ReefNodeKind.conveyor) return null;
    final List<List<ReefTile>> nextGrid =
        grid.map((r) => List<ReefTile>.from(r)).toList();
    nextGrid[row][col] = ReefTile(col: col, row: row);
    return copyWith(
      grid: nextGrid,
      streamsUsed: math.max(0, streamsUsed - 1),
    );
  }

  /// Lets the player directly tap a Sea Urchin in Tide Run to knock it away.
  TideRunState? zapUrchinAt(int col, int row) {
    final int idx = packets.indexWhere(
      (p) => p.isHazard && (p.col - col).abs() + (p.row - row).abs() <= 1,
    );
    if (idx < 0) return null;
    final List<TideRunPacket> nextPackets = List<TideRunPacket>.from(packets)
      ..removeAt(idx);
    return copyWith(
      packets: nextPackets,
      score: score + TideRunConstants.urchinManualZapScore,
      urchinsZapped: urchinsZapped + 1,
    );
  }
}

Map<String, Object?> _tideRunStateToJson(TideRunState state) =>
    <String, Object?>{
      'seed': state.seed,
      'week': state.week,
      'tick': state.tick,
      'streamBudget': state.streamBudget,
      'streamsUsed': state.streamsUsed,
      'score': state.score,
      'outcome': state.outcome.name,
      'grid': <List<Map<String, Object?>>>[
        for (final List<ReefTile> row in state.grid)
          <Map<String, Object?>>[for (final ReefTile t in row) t.toJson()],
      ],
      'stationQueues': <String, Object?>{
        for (final MapEntry<String, StationQueueState> e
            in state.stationQueues.entries)
          e.key: e.value.toJson(),
      },
      'packets': <Map<String, Object?>>[
        for (final TideRunPacket p in state.packets) p.toJson(),
      ],
      'nextPacketId': state.nextPacketId,
      'ownedCards': <String, Object?>{
        for (final MapEntry<DraftCardKind, int> e in state.ownedCards.entries)
          e.key.id: e.value,
      },
      'currentDraftOptions': <String>[
        for (final DraftCardKind c in state.currentDraftOptions) c.id,
      ],
      'selectedDraftIndex': state.selectedDraftIndex,
      'mapLayout': state.mapLayout.id,
      if (state.clearedRocks.isNotEmpty)
        'clearedRocks': state.clearedRocks.toList(),
      if (state.urchinsZapped > 0) 'urchinsZapped': state.urchinsZapped,
      'bonusQueueCapacity': state.bonusQueueCapacity,
      'hasFourthDraftCard': state.hasFourthDraftCard,
      'coveDeliveryMultiplier': state.coveDeliveryMultiplier,
    };

TideRunState? _tideRunStateTryFromJson(Map<String, Object?>? json) {
  if (json == null || json.isEmpty) return null;
  try {
    final Object? rawGrid = json['grid'];
    if (rawGrid is! List || rawGrid.length != FerrisGameConstants.gridRows) {
      return null;
    }
    final List<List<ReefTile>> parsedGrid = <List<ReefTile>>[];
    for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
      final Object? rowObj = rawGrid[r];
      if (rowObj is! List || rowObj.length != FerrisGameConstants.gridCols) {
        return null;
      }
      final List<ReefTile> parsedRow = <ReefTile>[];
      for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
        final Object? cellObj = rowObj[c];
        if (cellObj is Map) {
          final ReefTile parsed = ReefTile.fromJson(
            cellObj.cast<String, Object?>(),
          );
          parsedRow.add(
            ReefTile(
              col: c,
              row: r,
              kind: parsed.kind,
              direction: parsed.direction,
              level: parsed.level,
              charge: parsed.charge,
            ),
          );
        } else {
          parsedRow.add(ReefTile(col: c, row: r));
        }
      }
      parsedGrid.add(parsedRow);
    }
    final Map<String, StationQueueState> parsedQueues =
        <String, StationQueueState>{};
    final Object? rawQueues = json['stationQueues'];
    if (rawQueues is Map) {
      for (final MapEntry<Object?, Object?> entry in rawQueues.entries) {
        if (entry.value is Map) {
          parsedQueues[entry.key.toString()] = StationQueueState.fromJson(
            (entry.value! as Map).cast<String, Object?>(),
          );
        }
      }
    }
    final List<TideRunPacket> parsedPackets = <TideRunPacket>[];
    final Object? rawPackets = json['packets'];
    if (rawPackets is List) {
      for (final Object? p in rawPackets) {
        if (p is Map) {
          parsedPackets.add(
            TideRunPacket.fromJson(p.cast<String, Object?>()),
          );
        }
      }
    }
    final Map<DraftCardKind, int> parsedOwned = <DraftCardKind, int>{};
    final Object? rawOwned = json['ownedCards'];
    if (rawOwned is Map) {
      for (final MapEntry<Object?, Object?> entry in rawOwned.entries) {
        final DraftCardKind? kind = DraftCardKind.values
            .where((DraftCardKind k) => k.id == entry.key.toString())
            .firstOrNull;
        final int count = safeJsonInt(entry.value, 0, min: 0, max: 999);
        if (kind != null && count > 0) {
          parsedOwned[kind] = count;
        }
      }
    }
    final List<DraftCardKind> parsedOptions = <DraftCardKind>[];
    final Object? rawOptions = json['currentDraftOptions'];
    if (rawOptions is List) {
      for (final Object? item in rawOptions) {
        final DraftCardKind? kind = DraftCardKind.values
            .where((DraftCardKind k) => k.id == item.toString())
            .firstOrNull;
        if (kind != null) parsedOptions.add(kind);
      }
    }
    final String? outcomeName = safeJsonString(json['outcome']);
    final TideRunOutcome parsedOutcome = TideRunOutcome.values
            .where((TideRunOutcome o) => o.name == outcomeName)
            .firstOrNull ??
        TideRunOutcome.inProgress;
    final TideRunOutcome effectiveOutcome =
        (parsedOutcome == TideRunOutcome.pausedForDraft &&
                parsedOptions.isEmpty)
            ? TideRunOutcome.inProgress
            : parsedOutcome;
    final int maxDraftIdx =
        parsedOptions.isEmpty ? 0 : parsedOptions.length - 1;
    final String? layoutId = safeJsonString(json['mapLayout']);
    final TideMapLayout parsedLayout = TideMapLayout.values
            .where((TideMapLayout l) => l.id == layoutId)
            .firstOrNull ??
        TideMapLayout.openLagoon;
    final Set<String> parsedClearedRocks = <String>{};
    final Object? rawCleared = json['clearedRocks'];
    if (rawCleared is List) {
      for (final Object? item in rawCleared) {
        if (item is String && item.isNotEmpty) {
          parsedClearedRocks.add(item);
        }
      }
    }
    return TideRunState(
      seed: safeJsonInt(json['seed'], 42),
      week: safeJsonInt(json['week'], 1, min: 1, max: 999),
      tick: safeJsonInt(json['tick'], 0, min: 0, max: 10000000),
      streamBudget: safeJsonInt(json['streamBudget'], 12, min: 0, max: 9999),
      streamsUsed: safeJsonInt(json['streamsUsed'], 0, min: 0, max: 9999),
      score: safeJsonInt(json['score'], 0, min: 0, max: 100000000),
      outcome: effectiveOutcome,
      grid: parsedGrid,
      stationQueues: parsedQueues,
      packets: parsedPackets,
      nextPacketId:
          safeJsonInt(json['nextPacketId'], 1, min: 1, max: 100000000),
      ownedCards: parsedOwned,
      currentDraftOptions: parsedOptions,
      selectedDraftIndex: safeJsonInt(
        json['selectedDraftIndex'],
        0,
        min: 0,
        max: maxDraftIdx,
      ),
      mapLayout: parsedLayout,
      clearedRocks: parsedClearedRocks,
      urchinsZapped: safeJsonInt(json['urchinsZapped'], 0, min: 0, max: 99999),
      bonusQueueCapacity: safeJsonInt(
        json['bonusQueueCapacity'],
        0,
        min: 0,
        max: 99,
      ),
      hasFourthDraftCard: safeJsonBool(json['hasFourthDraftCard'], false),
      coveDeliveryMultiplier: safeJsonDouble(
        json['coveDeliveryMultiplier'],
        1.0,
        min: 0.5,
        max: 10.0,
      ),
    );
  } on Object catch (err, st) {
    debugPrint('[TideRunState] tryFromJson failed: $err\n$st');
    return null;
  }
}

/// Bounded shortest-path BFS (at most 24 grid cells) from `(startCol, startRow)`
/// to Ferris Cove or any existing station/stream that already reaches Ferris Cove.
List<math.Point<int>>? _findShortestPathToCove(
  TideRunState state,
  int startCol,
  int startRow,
) {
  const int cols = FerrisGameConstants.gridCols;
  const int rows = FerrisGameConstants.gridRows;
  const int maxNodes = cols * rows;
  final int startIdx = startRow * cols + startCol;
  final List<int> queue = <int>[startIdx];
  final Set<int> visited = <int>{startIdx};
  final Map<int, int> parentByIdx = <int, int>{};

  int head = 0;
  int? goalIdx;
  while (head < queue.length && visited.length <= maxNodes) {
    final int curIdx = queue[head++];
    final int curCol = curIdx % cols;
    final int curRow = curIdx ~/ cols;

    for (final GridDirection dir in const <GridDirection>[
      GridDirection.east,
      GridDirection.north,
      GridDirection.south,
      GridDirection.west,
    ]) {
      final int nc = curCol + dir.dx;
      final int nr = curRow + dir.dy;
      if (nc < 0 || nc >= cols || nr < 0 || nr >= rows) continue;
      if (state.isRockAt(nc, nr)) continue;

      final int nIdx = nr * cols + nc;
      if (visited.contains(nIdx)) continue;

      final ReefTile neighbor = state.grid[nr][nc];
      if (neighbor.kind == ReefNodeKind.harvester) continue;

      final bool isCove = neighbor.kind == ReefNodeKind.coreNest ||
          (nc == FerrisGameConstants.coreNestCol &&
              nr == FerrisGameConstants.coreNestRow);
      final bool leadsToCove = !isCove &&
          neighbor.kind != ReefNodeKind.empty &&
          TideRunState._reachesCoveFromGrid(state.grid, nc, nr);
      if (isCove || leadsToCove) {
        parentByIdx[nIdx] = curIdx;
        goalIdx = nIdx;
        break;
      }

      // Only traverse cells where a Current can legally be placed/re-routed.
      if (neighbor.kind != ReefNodeKind.empty &&
          neighbor.kind != ReefNodeKind.conveyor) {
        continue;
      }
      visited.add(nIdx);
      parentByIdx[nIdx] = curIdx;
      queue.add(nIdx);
    }
    if (goalIdx != null) break;
  }

  if (goalIdx == null) return null;
  final List<math.Point<int>> reversed = <math.Point<int>>[];
  int? cursor = goalIdx;
  for (int hops = 0; cursor != null && hops <= maxNodes; hops++) {
    reversed.add(math.Point<int>(cursor % cols, cursor ~/ cols));
    if (cursor == startIdx) break;
    cursor = parentByIdx[cursor];
  }
  return reversed.reversed.toList(growable: false);
}

GridDirection _directionBetweenPoints(
  math.Point<int> from,
  math.Point<int> to,
) {
  final int dx = to.x - from.x;
  final int dy = to.y - from.y;
  if (dx > 0) return GridDirection.east;
  if (dx < 0) return GridDirection.west;
  if (dy > 0) return GridDirection.south;
  return GridDirection.north;
}

bool _tideGridReachesCoveDfs(
  List<List<ReefTile>> grid,
  int col,
  int row,
  Set<int> visited,
) {
  if (col < 0 ||
      col >= FerrisGameConstants.gridCols ||
      row < 0 ||
      row >= FerrisGameConstants.gridRows) {
    return false;
  }
  final ReefTile tile = grid[row][col];
  if (tile.kind == ReefNodeKind.coreNest ||
      (col == FerrisGameConstants.coreNestCol &&
          row == FerrisGameConstants.coreNestRow)) {
    return true;
  }
  if (tile.kind == ReefNodeKind.empty) return false;
  final int idx = row * FerrisGameConstants.gridCols + col;
  if (!visited.add(idx)) return false;

  final int nextCol = col + tile.direction.dx;
  final int nextRow = row + tile.direction.dy;
  if (_tideGridReachesCoveDfs(grid, nextCol, nextRow, visited)) {
    visited.remove(idx);
    return true;
  }
  if (tile.kind == ReefNodeKind.splitter ||
      tile.kind == ReefNodeKind.moeRouter) {
    final GridDirection? branch = TideRunState._resolveTideSecondaryBranch(
      grid,
      col,
      row,
      tile.direction,
    );
    if (branch != null &&
        _tideGridReachesCoveDfs(
            grid, col + branch.dx, row + branch.dy, visited)) {
      visited.remove(idx);
      return true;
    }
  }
  visited.remove(idx);
  return false;
}

TideRunState _connectTideRunTiles(
  TideRunState state,
  int fromCol,
  int fromRow,
  int toCol,
  int toRow,
) {
  if (fromCol == toCol && fromRow == toRow) return state;
  if (fromCol < 0 ||
      fromCol >= FerrisGameConstants.gridCols ||
      fromRow < 0 ||
      fromRow >= FerrisGameConstants.gridRows ||
      toCol < 0 ||
      toCol >= FerrisGameConstants.gridCols ||
      toRow < 0 ||
      toRow >= FerrisGameConstants.gridRows) {
    return state;
  }
  final int manhattan = (toCol - fromCol).abs() + (toRow - fromRow).abs();
  if (manhattan > 1) {
    TideRunState current = state;
    int curC = fromCol;
    int curR = fromRow;
    for (int step = 0;
        step < manhattan && (curC != toCol || curR != toRow);
        step++) {
      int nextC = curC;
      int nextR = curR;
      if (curC != toCol && curR != toRow) {
        final int candHC = curC + (toCol - curC).sign;
        final int candVR = curR + (toRow - curR).sign;
        if (current.isRockAt(candHC, curR) && !current.isRockAt(curC, candVR)) {
          nextR = candVR;
        } else {
          nextC = candHC;
        }
      } else if (curC != toCol) {
        nextC = curC + (toCol - curC).sign;
      } else {
        nextR = curR + (toRow - curR).sign;
      }
      current = _connectTideRunTiles(current, curC, curR, nextC, nextR);
      curC = nextC;
      curR = nextR;
    }
    return current;
  }

  if (state.isRockAt(fromCol, fromRow) || state.isRockAt(toCol, toRow)) {
    return state;
  }
  final GridDirection linkDir =
      switch (((toCol - fromCol).sign, (toRow - fromRow).sign)) {
    (1, 0) => GridDirection.east,
    (-1, 0) => GridDirection.west,
    (0, 1) => GridDirection.south,
    _ => GridDirection.north,
  };
  TideRunState current = state;
  final ReefTile fromTile = current.grid[fromRow][fromCol];
  if (fromTile.kind == ReefNodeKind.empty) {
    current = current.placeStream(fromCol, fromRow, linkDir) ?? current;
  } else if (fromTile.kind != ReefNodeKind.coreNest) {
    final List<List<ReefTile>> nextGrid =
        current.grid.map((r) => List<ReefTile>.from(r)).toList();
    nextGrid[fromRow][fromCol] = fromTile.copyWith(direction: linkDir);
    current = current.copyWith(grid: nextGrid);
  }
  final ReefTile toTile = current.grid[toRow][toCol];
  if (toTile.kind == ReefNodeKind.empty) {
    current = current.placeStream(toCol, toRow, linkDir) ?? current;
  }
  return current;
}

TideRunState _autoConnectTideHarvesters(TideRunState state) {
  TideRunState current = state;
  for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
    for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
      if (current.grid[r][c].kind != ReefNodeKind.harvester) continue;
      if (TideRunState._hasConnectedOutgoingStream(
        current.grid,
        c,
        r,
        current.grid[r][c].direction,
      )) {
        continue;
      }

      bool linkedNeighbor = false;
      for (final GridDirection dir in GridDirection.values) {
        if (TideRunState._hasConnectedOutgoingStream(current.grid, c, r, dir)) {
          final List<List<ReefTile>> nextGrid =
              current.grid.map((row) => List<ReefTile>.from(row)).toList();
          nextGrid[r][c] = current.grid[r][c].copyWith(direction: dir);
          current = current.copyWith(grid: nextGrid);
          linkedNeighbor = true;
          break;
        }
      }
      if (linkedNeighbor) continue;

      final List<math.Point<int>>? path =
          _findShortestPathToCove(current, c, r);
      if (path == null || path.length < 2) continue;

      for (int i = 0; i < path.length - 1; i++) {
        final math.Point<int> from = path[i];
        final math.Point<int> to = path[i + 1];
        final GridDirection stepDir = _directionBetweenPoints(from, to);
        if (i == 0) {
          final bool needsStream =
              current.grid[to.y][to.x].kind == ReefNodeKind.empty;
          if (needsStream && !current.canPlaceStream()) break;
          final List<List<ReefTile>> nextGrid =
              current.grid.map((row) => List<ReefTile>.from(row)).toList();
          nextGrid[from.y][from.x] =
              current.grid[from.y][from.x].copyWith(direction: stepDir);
          current = current.copyWith(grid: nextGrid);
        }
        if (i + 1 < path.length - 1) {
          final GridDirection nextDir =
              _directionBetweenPoints(to, path[i + 2]);
          final TideRunState? placed = current.placeStream(to.x, to.y, nextDir);
          if (placed == null) break;
          current = placed;
        }
      }
    }
  }
  return current;
}
