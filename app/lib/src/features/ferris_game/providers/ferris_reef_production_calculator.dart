import 'dart:math' as math;

import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import 'ferris_reef_synergies.dart';

/// Pure analytical passive production and wall-clock Δt yield calculator
/// for the constructed Ocean Reef Foundry network (0% CPU, zero background timers).
abstract final class FerrisReefProductionCalculator {
  const FerrisReefProductionCalculator._();

  static const double _perRouteScaleExponent = 0.72;
  static const double _perRouteScaleFactor = 2.8;
  static const int _maxTraceHops =
      FerrisGameConstants.gridCols * FerrisGameConstants.gridRows;
  static const int _maxBranchEvaluations = 64;
  static const double _splitterLevelBonus = 0.25;
  static const double _moeRouterLevelBonus = 0.45;
  static const double _turretLevelBonus = 0.20;

  /// Evaluates whether (col, row) is within the surge radius of an adjacent
  /// Geyser (`capacitor`) station.
  static bool isPoweredBySurge(List<ReefTile> grid, int col, int row) {
    final List<ReefTile> fullGrid = ensureFullReefGrid(grid);
    for (final (int dc, int dr) in const <(int, int)>[
      (0, 0),
      (1, 0),
      (-1, 0),
      (0, 1),
      (0, -1),
    ]) {
      final int nc = col + dc;
      final int nr = row + dr;
      if (nc >= 0 &&
          nc < FerrisGameConstants.gridCols &&
          nr >= 0 &&
          nr < FerrisGameConstants.gridRows) {
        final ReefTile n = fullGrid[nr * FerrisGameConstants.gridCols + nc];
        if (n.kind == ReefNodeKind.capacitor) {
          return true;
        }
      }
    }
    return false;
  }

  /// Evaluates whether a station has an adjacent identical station (Reef Cluster).
  static bool hasIndustrialDistrict(
    List<ReefTile> grid,
    int col,
    int row,
    ReefNodeKind kind,
  ) {
    final List<ReefTile> fullGrid = ensureFullReefGrid(grid);
    for (final (int dc, int dr) in const <(int, int)>[
      (1, 0),
      (-1, 0),
      (0, 1),
      (0, -1),
    ]) {
      final int nc = col + dc;
      final int nr = row + dr;
      if (nc >= 0 &&
          nc < FerrisGameConstants.gridCols &&
          nr >= 0 &&
          nr < FerrisGameConstants.gridRows) {
        final ReefTile n = fullGrid[nr * FerrisGameConstants.gridCols + nc];
        if (n.kind == kind) {
          return true;
        }
      }
    }
    return false;
  }

  /// Resolves a valid secondary output direction for Eddy (`splitter`) or
  /// Tide Gate (`moeRouter`) pointing to an adjacent non-empty, non-harvester node.
  /// Prefers forward orthogonal outputs over upstream feeders pointing directly
  /// back into `(col, row)` so side clones never bounce backwards when a valid
  /// downstream outlet (such as Ferris Cove) exists on the opposite side.
  static GridDirection? resolveSecondaryBranchDirection(
    List<ReefTile> grid,
    int col,
    int row,
    GridDirection primaryDir,
  ) {
    final List<ReefTile> fullGrid = ensureFullReefGrid(grid);
    GridDirection? backfeedFallback;
    for (final candidate in <GridDirection>[
      primaryDir.rotatedClockwise,
      primaryDir.rotatedClockwise.rotatedClockwise.rotatedClockwise,
    ]) {
      final int nc = col + candidate.dx;
      final int nr = row + candidate.dy;
      if (nc >= 0 &&
          nc < FerrisGameConstants.gridCols &&
          nr >= 0 &&
          nr < FerrisGameConstants.gridRows) {
        final ReefTile neighbor =
            fullGrid[nr * FerrisGameConstants.gridCols + nc];
        if (neighbor.kind != ReefNodeKind.empty &&
            neighbor.kind != ReefNodeKind.harvester) {
          final bool pointsBackIntoSelf =
              neighbor.kind != ReefNodeKind.coreNest &&
                  (nc + neighbor.direction.dx == col) &&
                  (nr + neighbor.direction.dy == row);
          if (!pointsBackIntoSelf) {
            return candidate;
          }
          backfeedFallback ??= candidate;
        }
      }
    }
    return backfeedFallback;
  }

  static bool _tileReachesCoreNest(
    List<ReefTile> fullGrid,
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
    final int idx = row * FerrisGameConstants.gridCols + col;
    final ReefTile tile = fullGrid[idx];
    if (tile.kind == ReefNodeKind.coreNest ||
        (col == FerrisGameConstants.coreNestCol &&
            row == FerrisGameConstants.coreNestRow)) {
      return true;
    }
    if (tile.kind == ReefNodeKind.empty) {
      return false;
    }
    if (!visited.add(idx)) {
      return false;
    }

    final int nextCol = col + tile.direction.dx;
    final int nextRow = row + tile.direction.dy;
    if (_tileReachesCoreNest(fullGrid, nextCol, nextRow, visited)) {
      visited.remove(idx);
      return true;
    }

    if (tile.kind == ReefNodeKind.splitter ||
        tile.kind == ReefNodeKind.moeRouter) {
      final GridDirection? branch = resolveSecondaryBranchDirection(
        fullGrid,
        col,
        row,
        tile.direction,
      );
      if (branch != null &&
          _tileReachesCoreNest(
            fullGrid,
            col + branch.dx,
            row + branch.dy,
            visited,
          )) {
        visited.remove(idx);
        return true;
      }
    }

    visited.remove(idx);
    return false;
  }

  /// Returns grid indices (`row * gridCols + col`) of placed buildable stations
  /// that terminate at a board border, hit an empty cell, or cycle in an infinite
  /// loop without reaching Ferris Cove.
  static Set<int> findDisconnectedOrLoopingTiles(List<ReefTile> grid) {
    final List<ReefTile> fullGrid = ensureFullReefGrid(grid);
    final Set<int> connected = <int>{};
    for (int i = 0; i < fullGrid.length; i++) {
      final ReefTile tile = fullGrid[i];
      if (tile.kind == ReefNodeKind.coreNest ||
          (tile.kind.isBuildablePaletteItem &&
              _tileReachesCoreNest(fullGrid, tile.col, tile.row, <int>{}))) {
        connected.add(i);
      }
    }

    final Set<int> disconnected = <int>{};
    for (int i = 0; i < fullGrid.length; i++) {
      final ReefTile tile = fullGrid[i];
      if (!tile.kind.isBuildablePaletteItem || connected.contains(i)) {
        continue;
      }
      if (tile.kind == ReefNodeKind.turret) {
        bool guardsConnectedLane = false;
        for (int dr = -1; dr <= 1 && !guardsConnectedLane; dr++) {
          for (int dc = -1; dc <= 1; dc++) {
            final int nc = tile.col + dc;
            final int nr = tile.row + dr;
            if (nc >= 0 &&
                nc < FerrisGameConstants.gridCols &&
                nr >= 0 &&
                nr < FerrisGameConstants.gridRows &&
                connected.contains(nr * FerrisGameConstants.gridCols + nc)) {
              guardsConnectedLane = true;
              break;
            }
          }
        }
        if (guardsConnectedLane) continue;
      } else if (tile.kind == ReefNodeKind.capacitor) {
        bool boostsConnectedLane = false;
        for (final GridDirection d in GridDirection.values) {
          final int nc = tile.col + d.dx;
          final int nr = tile.row + d.dy;
          if (nc >= 0 &&
              nc < FerrisGameConstants.gridCols &&
              nr >= 0 &&
              nr < FerrisGameConstants.gridRows &&
              connected.contains(nr * FerrisGameConstants.gridCols + nc)) {
            boostsConnectedLane = true;
            break;
          }
        }
        if (boostsConnectedLane) continue;
      }
      disconnected.add(i);
    }
    return disconnected;
  }

  /// Detects a clean 1-tile onboarding drag gap from an unlinked Clam across an
  /// empty cell to a connected Coral or Ferris Cove, returning `null` once all
  /// Clams are connected.
  static ({int fromCol, int fromRow, int toCol, int toRow})?
      findStarterOnboardingGap(List<ReefTile> grid) {
    final List<ReefTile> fullGrid = ensureFullReefGrid(grid);
    final Set<int> disconnected = findDisconnectedOrLoopingTiles(fullGrid);
    for (final ReefTile tile in fullGrid) {
      if (tile.kind != ReefNodeKind.harvester) continue;
      final int idx = tile.row * FerrisGameConstants.gridCols + tile.col;
      if (!disconnected.contains(idx)) continue;
      for (final GridDirection dir in <GridDirection>[
        tile.direction,
        GridDirection.east,
        GridDirection.north,
        GridDirection.south,
        GridDirection.west,
      ]) {
        final int midC = tile.col + dir.dx;
        final int midR = tile.row + dir.dy;
        final int endC = midC + dir.dx;
        final int endR = midR + dir.dy;
        if (midC < 0 ||
            midC >= FerrisGameConstants.gridCols ||
            midR < 0 ||
            midR >= FerrisGameConstants.gridRows ||
            endC < 0 ||
            endC >= FerrisGameConstants.gridCols ||
            endR < 0 ||
            endR >= FerrisGameConstants.gridRows) {
          continue;
        }
        final ReefTile midTile =
            fullGrid[midR * FerrisGameConstants.gridCols + midC];
        final ReefTile endTile =
            fullGrid[endR * FerrisGameConstants.gridCols + endC];
        if (midTile.kind == ReefNodeKind.empty &&
            endTile.kind != ReefNodeKind.empty &&
            endTile.kind != ReefNodeKind.harvester &&
            _tileReachesCoreNest(fullGrid, endC, endR, <int>{})) {
          return (
            fromCol: tile.col,
            fromRow: tile.row,
            toCol: endC,
            toRow: endR,
          );
        }
      }
    }
    return null;
  }

  /// Evaluates the constructed Reef Foundry board analytically in O(1) time
  /// (zero simulation loops, zero CPU) to determine the exact passive production rate
  /// (`pearlsPerMinute`, `sparksPerMinute`, `xpPerMinute`) earned purely by elapsed time.
  ///
  /// Board-edge dead ends and closed infinite loops contribute strictly `0/min`.
  static ({
    double pearlsPerMinute,
    double sparksPerMinute,
    double xpPerMinute,
    int connectedRoutes,
  }) computePearlsPerMinute(
    List<ReefTile> grid, {
    double moodMultiplier = 1.0,
    List<PacketEntity>? packets,
  }) {
    final List<ReefTile> fullGrid = ensureFullReefGrid(grid);
    double totalPearlsPerMin = 0.0;
    double totalSparksPerMin = 0.0;
    int connectedRoutes = 0;
    double congestionMultiplier = 1.0;
    if (packets != null && packets.isNotEmpty) {
      final int congested =
          FerrisReefSynergies.inspectNetworkStats(fullGrid, packets)
              .congestedNodeCount;
      if (congested > 0) {
        congestionMultiplier = math.max(0.40, 1.0 - congested * 0.12);
      }
    }

    // 1. Trace every Clam (`harvester`) line across the constructed network
    for (final startTile in fullGrid) {
      if (startTile.kind != ReefNodeKind.harvester) {
        continue;
      }
      final trace = _traceHarvesterLine(fullGrid, startTile);
      if (trace.connected && trace.pearls > 0.0) {
        totalPearlsPerMin += math.pow(trace.pearls, _perRouteScaleExponent) *
            _perRouteScaleFactor;
        totalSparksPerMin += trace.sparks;
        connectedRoutes += 1;
      }
    }

    // 2. Add defensive recycling contributions from active Anemones (`turret`)
    //    only when at least one Clam route is connected to Ferris Cove.
    if (connectedRoutes > 0) {
      for (final tile in fullGrid) {
        if (tile.kind == ReefNodeKind.turret) {
          final int nextCol = tile.col + tile.direction.dx;
          final int nextRow = tile.row + tile.direction.dy;
          final bool inBounds = nextCol >= 0 &&
              nextCol < FerrisGameConstants.gridCols &&
              nextRow >= 0 &&
              nextRow < FerrisGameConstants.gridRows;
          final ReefTile? dest = inBounds
              ? fullGrid[nextRow * FerrisGameConstants.gridCols + nextCol]
              : null;
          final bool recyclesToRefinery = dest != null &&
              (dest.kind == ReefNodeKind.quantizer ||
                  dest.kind == ReefNodeKind.prism ||
                  dest.kind == ReefNodeKind.moeRouter) &&
              _tileReachesCoreNest(fullGrid, nextCol, nextRow, <int>{});
          if (recyclesToRefinery) {
            totalPearlsPerMin += 12.0 * tile.level;
            totalSparksPerMin += 1.6 * tile.level;
          } else {
            totalPearlsPerMin += 5.0 * tile.level;
            totalSparksPerMin += 1.0 * tile.level;
          }
        }
      }
    }

    final double safeMood = moodMultiplier.isFinite ? moodMultiplier : 1.0;
    final double effectiveMood = safeMood.clamp(0.5, 6.0);
    if (connectedRoutes == 0 && totalPearlsPerMin <= 0.0) {
      return (
        pearlsPerMinute: 0.0,
        sparksPerMinute: 0.0,
        xpPerMinute: 0.0,
        connectedRoutes: 0,
      );
    }
    final double finalPearlsPerMin =
        (totalPearlsPerMin * effectiveMood * congestionMultiplier)
            .clamp(0.0, 2500.0);
    final double rawSparks =
        totalSparksPerMin * 0.45 * effectiveMood * congestionMultiplier;
    final double finalSparksPerMin = connectedRoutes > 0
        ? rawSparks.clamp(1.0, 400.0)
        : rawSparks.clamp(0.0, 400.0);
    final double finalXpPerMin = (finalPearlsPerMin * 0.55).clamp(0.0, 1500.0);

    return (
      pearlsPerMinute: finalPearlsPerMin,
      sparksPerMinute: finalSparksPerMin,
      xpPerMinute: finalXpPerMin,
      connectedRoutes: connectedRoutes,
    );
  }

  static ({double pearls, double sparks, bool connected}) _traceHarvesterLine(
    List<ReefTile> grid,
    ReefTile startTile,
  ) {
    double initialRate = 18.0 * startTile.level;
    if (isPoweredBySurge(grid, startTile.col, startTile.row)) {
      initialRate *= 1.55;
    }
    final int startIdx =
        startTile.row * FerrisGameConstants.gridCols + startTile.col;
    final List<int> evalBudget = <int>[_maxBranchEvaluations];
    return _traceBranch(
      grid: grid,
      curCol: startTile.col,
      curRow: startTile.row,
      lineRate: initialRate,
      lineSparks: 0.0,
      visited: <int>{startIdx},
      depth: 0,
      evalBudget: evalBudget,
    );
  }

  static ({double pearls, double sparks, bool connected}) _traceBranch({
    required List<ReefTile> grid,
    required int curCol,
    required int curRow,
    required double lineRate,
    required double lineSparks,
    required Set<int> visited,
    required int depth,
    required List<int> evalBudget,
  }) {
    if (depth >= _maxTraceHops || evalBudget[0] <= 0) {
      return (pearls: 0.0, sparks: 0.0, connected: false);
    }
    evalBudget[0] -= 1;

    final ReefTile curTile =
        grid[curRow * FerrisGameConstants.gridCols + curCol];

    ({double pearls, double sparks, bool connected}) stepInDirection(
      GridDirection dir,
      double rateIn,
      double sparksIn,
    ) {
      final int rawNextCol = curCol + dir.dx;
      final int rawNextRow = curRow + dir.dy;
      if (rawNextCol < 0 ||
          rawNextCol >= FerrisGameConstants.gridCols ||
          rawNextRow < 0 ||
          rawNextRow >= FerrisGameConstants.gridRows) {
        return (pearls: 0.0, sparks: 0.0, connected: false);
      }

      final int nextIdx =
          rawNextRow * FerrisGameConstants.gridCols + rawNextCol;
      final ReefTile nextTile = grid[nextIdx];
      if (nextTile.kind == ReefNodeKind.empty) {
        return (pearls: 0.0, sparks: 0.0, connected: false);
      }

      double nextRate = rateIn;
      final ReefLinkSynergy? synergy =
          FerrisReefSynergies.resolveLinkSynergy(curTile.kind, nextTile.kind);
      if (synergy != null) {
        nextRate *= synergy.bonusMultiplier *
            (1.0 + (synergy.speedMultiplier - 1.0) * 0.5);
      }

      if (nextTile.kind == ReefNodeKind.coreNest ||
          (rawNextCol == FerrisGameConstants.coreNestCol &&
              rawNextRow == FerrisGameConstants.coreNestRow)) {
        return (
          pearls: nextRate * 1.25,
          sparks: sparksIn,
          connected: true,
        );
      }

      if (visited.contains(nextIdx)) {
        return (pearls: 0.0, sparks: 0.0, connected: false);
      }

      final hopEval = _evaluateHopNode(
        grid,
        nextTile,
        rawNextCol,
        rawNextRow,
        curTile.kind,
      );
      return _traceBranch(
        grid: grid,
        curCol: rawNextCol,
        curRow: rawNextRow,
        lineRate: nextRate * hopEval.rateFactor,
        lineSparks: sparksIn + hopEval.sparksDelta,
        visited: <int>{...visited, nextIdx},
        depth: depth + 1,
        evalBudget: evalBudget,
      );
    }

    if (curTile.kind == ReefNodeKind.splitter ||
        curTile.kind == ReefNodeKind.moeRouter) {
      final GridDirection? branchDir = resolveSecondaryBranchDirection(
        grid,
        curCol,
        curRow,
        curTile.direction,
      );
      if (branchDir != null) {
        final double primaryShare =
            curTile.kind == ReefNodeKind.splitter ? 0.5 : 1.0;
        const double secondaryShare = 0.5;
        final primary = stepInDirection(
          curTile.direction,
          lineRate * primaryShare,
          lineSparks * primaryShare,
        );
        final secondary = stepInDirection(
          branchDir,
          lineRate * secondaryShare,
          lineSparks * secondaryShare,
        );
        return (
          pearls: primary.pearls + secondary.pearls,
          sparks: primary.sparks + secondary.sparks,
          connected: primary.connected || secondary.connected,
        );
      }
    }

    return stepInDirection(curTile.direction, lineRate, lineSparks);
  }

  static ({double rateFactor, double sparksDelta}) _evaluateHopNode(
    List<ReefTile> grid,
    ReefTile nextTile,
    int nextCol,
    int nextRow,
    ReefNodeKind prevKind,
  ) {
    final double powerBoost =
        isPoweredBySurge(grid, nextCol, nextRow) ? 1.45 : 1.0;

    switch (nextTile.kind) {
      case ReefNodeKind.quantizer:
        final double districtBoost = hasIndustrialDistrict(
          grid,
          nextCol,
          nextRow,
          ReefNodeKind.quantizer,
        )
            ? 1.20
            : 1.0;
        return (
          rateFactor: (FerrisGameConstants.quantizerMultiplierBase +
                  (nextTile.level - 1) *
                      FerrisGameConstants.quantizerMultiplierPerLevel) *
              districtBoost *
              powerBoost,
          sparksDelta: 0.0,
        );
      case ReefNodeKind.prism:
        final double districtBoost = hasIndustrialDistrict(
          grid,
          nextCol,
          nextRow,
          ReefNodeKind.prism,
        )
            ? 1.20
            : 1.0;
        return (
          rateFactor: (FerrisGameConstants.prismMultiplierBase +
                  (nextTile.level - 1) *
                      FerrisGameConstants.prismMultiplierPerLevel) *
              districtBoost *
              powerBoost,
          sparksDelta: 2.2 * nextTile.level * powerBoost,
        );
      case ReefNodeKind.splitter:
        final GridDirection? branch = resolveSecondaryBranchDirection(
          grid,
          nextCol,
          nextRow,
          nextTile.direction,
        );
        final double baseFactor = (branch != null
                ? 1.75
                : FerrisGameConstants.splitterAdjacentBoost) +
            (nextTile.level - 1) * _splitterLevelBonus;
        return (
          rateFactor: baseFactor * powerBoost,
          sparksDelta: 0.0,
        );
      case ReefNodeKind.moeRouter:
        final bool tripleClone =
            prevKind == ReefNodeKind.capacitor || powerBoost > 1.0;
        final double baseFactor = (FerrisGameConstants.moeRouterMultiplierBase +
                (nextTile.level - 1) * _moeRouterLevelBonus) *
            (tripleClone ? 1.35 : 1.0);
        return (
          rateFactor: baseFactor * powerBoost,
          sparksDelta: 1.8 * nextTile.level,
        );
      case ReefNodeKind.capacitor:
        return (
          rateFactor: 1.6 + (nextTile.level - 1) * 0.25,
          sparksDelta: 0.0,
        );
      case ReefNodeKind.turret:
        return (
          rateFactor:
              (1.25 + (nextTile.level - 1) * _turretLevelBonus) * powerBoost,
          sparksDelta: 1.5 * nextTile.level,
        );
      case ReefNodeKind.conveyor:
        return (
          rateFactor: 1.12 * powerBoost,
          sparksDelta: 0.0,
        );
      case ReefNodeKind.harvester:
      case ReefNodeKind.empty:
      case ReefNodeKind.coreNest:
        return (rateFactor: 1.0, sparksDelta: 0.0);
    }
  }

  /// Pure wall-clock Δt background production calculator (0% CPU, zero background timers).
  /// Computes the exact Shells, Sparks, XP, and equivalent refined ticks earned by the
  /// player's constructed Reef Foundry over [elapsed] wall-clock time.
  static ({
    int earnedPearls,
    int earnedSparks,
    int earnedXp,
    int refinedPacketsCount,
    int equivalentTicks,
    int pearlsPerMinuteRate,
  }) computeConstructedPassiveYield(
    List<ReefTile> grid, {
    required Duration elapsed,
    double moodMultiplier = 1.0,
  }) {
    final int clampedMs = elapsed.inMilliseconds
        .clamp(0, const Duration(hours: 8).inMilliseconds);
    final rates = computePearlsPerMinute(grid, moodMultiplier: moodMultiplier);
    if (clampedMs < FerrisGameConstants.defaultTickIntervalMs ||
        rates.pearlsPerMinute <= 0.0) {
      return (
        earnedPearls: 0,
        earnedSparks: 0,
        earnedXp: 0,
        refinedPacketsCount: 0,
        equivalentTicks: 0,
        pearlsPerMinuteRate: rates.pearlsPerMinute.round(),
      );
    }

    final double minutes = clampedMs / 60000.0;
    final int earnedPearls =
        math.max(1, (rates.pearlsPerMinute * minutes).round());
    final int earnedSparks =
        math.max(0, (rates.sparksPerMinute * minutes).round());
    final int earnedXp = math.max(1, (rates.xpPerMinute * minutes).round());
    final int equivalentTicks = math.max(
      1,
      (clampedMs ~/ FerrisGameConstants.defaultTickIntervalMs),
    );
    final int refinedPacketsCount =
        math.max(1, (rates.connectedRoutes * 6.0 * minutes).round());

    return (
      earnedPearls: earnedPearls,
      earnedSparks: earnedSparks,
      earnedXp: earnedXp,
      refinedPacketsCount: refinedPacketsCount,
      equivalentTicks: equivalentTicks,
      pearlsPerMinuteRate: rates.pearlsPerMinute.round(),
    );
  }
}
