import 'dart:math' as math;
import 'package:flutter/foundation.dart';

import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';

part 'reef_tide_run_types.dart';
part 'reef_tide_run_actions.dart';

/// Pure deterministic state of an Ocean Reef Logistics Tide Run (`L156.B.1`).
@immutable
class TideRunState {
  final int seed;
  final int week;
  final int tick;
  final int streamBudget;
  final int streamsUsed;
  final int score;
  final TideRunOutcome outcome;
  final List<List<ReefTile>> grid;
  final Map<String, StationQueueState> stationQueues;
  final List<TideRunPacket> packets;
  final int nextPacketId;
  final Map<DraftCardKind, int> ownedCards;
  final List<DraftCardKind> currentDraftOptions;
  final int selectedDraftIndex;
  final TideMapLayout mapLayout;
  final Set<String> clearedRocks;
  final int urchinsZapped;
  final int bonusQueueCapacity;
  final bool hasFourthDraftCard;
  final double coveDeliveryMultiplier;

  const TideRunState({
    required this.seed,
    required this.week,
    required this.tick,
    required this.streamBudget,
    required this.streamsUsed,
    required this.score,
    required this.outcome,
    required this.grid,
    required this.stationQueues,
    required this.packets,
    required this.nextPacketId,
    required this.ownedCards,
    required this.currentDraftOptions,
    required this.selectedDraftIndex,
    this.mapLayout = TideMapLayout.openLagoon,
    this.clearedRocks = const <String>{},
    this.urchinsZapped = 0,
    this.bonusQueueCapacity = 0,
    this.hasFourthDraftCard = false,
    this.coveDeliveryMultiplier = 1.0,
  });

  static String queueKey(int col, int row) => '$col,$row';

  /// Number of full weeks survived during this Tide Run.
  int get weeksSurvived => math.max(0, week - 1);

  /// Remaining stream placement budget for this run.
  int get availableStreams => math.max(0, streamBudget - streamsUsed);

  /// Whether `(col, row)` is currently blocked by an undredged coral boulder.
  bool isRockAt(int col, int row) =>
      mapLayout.isRock(col, row) && !clearedRocks.contains(queueKey(col, row));

  /// Ticks remaining before the next Sea Urchin wave in Week 2+ (`-1` in Week 1).
  int get ticksUntilNextUrchinWave {
    if (week < TideRunConstants.urchinFirstWeek) return -1;
    final int interval = _urchinWaveIntervalForWeek(week);
    final int rem = interval - (tick % interval);
    return rem == 0 ? interval : rem;
  }

  /// Whether a Sea Urchin hazard is actively drifting across the lagoon.
  bool get hasActiveUrchins => packets.any((TideRunPacket p) => p.isHazard);

  static int _urchinWaveIntervalForWeek(int week) => math.max(
        TideRunConstants.minUrchinWaveIntervalTicks,
        TideRunConstants.baseUrchinWaveIntervalTicks -
            math.max(0, week - TideRunConstants.urchinFirstWeek) *
                TideRunConstants.urchinWaveReductionPerWeek,
      );

  /// Factory creating a fresh Tide Run with Cove + 2 unlinked Clams + stream budget (no prebuilt grid).
  factory TideRunState.initial({
    int? seed,
    int? initialStreams,
    int bonusStreams = 0,
    int bonusQueueCapacity = 0,
    bool hasFourthDraftCard = false,
    double coveDeliveryMultiplier = 1.0,
    math.Random? random,
    TideMapLayout? mapLayout,
  }) {
    final int runSeed = seed ?? 42;
    final math.Random rng = random ?? math.Random(runSeed);
    final TideMapLayout layout = mapLayout ?? TideMapLayout.openLagoon;

    // Initialize 6x4 empty grid
    final grid = List.generate(
      FerrisGameConstants.gridRows,
      (r) => List.generate(
        FerrisGameConstants.gridCols,
        (c) => ReefTile(col: c, row: r, kind: ReefNodeKind.empty),
      ),
    );

    // Core Nest (Ferris Cove) at (5, 0)
    const int coveCol = FerrisGameConstants.coreNestCol;
    const int coveRow = FerrisGameConstants.coreNestRow;
    grid[coveRow][coveCol] = const ReefTile(
      col: coveCol,
      row: coveRow,
      kind: ReefNodeKind.coreNest,
      direction: GridDirection.west,
    );

    final stationQueues = <String, StationQueueState>{
      queueKey(coveCol, coveRow): StationQueueState(
        col: coveCol,
        row: coveRow,
        bonusCapacity: bonusQueueCapacity,
      ),
    };

    // Spawn 2 initial unlinked Clams on non-rock empty positions
    final List<math.Point<int>> availableTiles = <math.Point<int>>[];
    for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
      for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
        if ((c != coveCol || r != coveRow) && !layout.isRock(c, r)) {
          availableTiles.add(math.Point<int>(c, r));
        }
      }
    }
    availableTiles.shuffle(rng);

    for (int i = 0;
        i < TideRunConstants.startingClamsCount && availableTiles.isNotEmpty;
        i++) {
      final p = availableTiles.removeAt(0);
      grid[p.y][p.x] = ReefTile(
        col: p.x,
        row: p.y,
        kind: ReefNodeKind.harvester,
        direction: GridDirection.east,
      );
      stationQueues[queueKey(p.x, p.y)] = StationQueueState(
        col: p.x,
        row: p.y,
        bonusCapacity: bonusQueueCapacity,
      );
    }

    final int effectiveStreams =
        (initialStreams ?? TideRunConstants.initialStreamCount) + bonusStreams;

    return TideRunState(
      seed: runSeed,
      week: 1,
      tick: 0,
      streamBudget: effectiveStreams,
      streamsUsed: 0,
      score: 0,
      outcome: TideRunOutcome.inProgress,
      grid: grid,
      stationQueues: stationQueues,
      packets: const <TideRunPacket>[],
      nextPacketId: 1,
      ownedCards: const <DraftCardKind, int>{},
      currentDraftOptions: const <DraftCardKind>[],
      selectedDraftIndex: 0,
      mapLayout: layout,
      clearedRocks: const <String>{},
      urchinsZapped: 0,
      bonusQueueCapacity: bonusQueueCapacity,
      hasFourthDraftCard: hasFourthDraftCard,
      coveDeliveryMultiplier: coveDeliveryMultiplier,
    );
  }

  /// Advances the simulation by 1 discrete tick (`dtSeconds`).
  TideRunState step({
    double dtSeconds = TideRunConstants.defaultSecondsPerTick,
    math.Random? random,
  }) {
    if (outcome != TideRunOutcome.inProgress) {
      return this;
    }
    final double safeDt = (dtSeconds.isFinite && dtSeconds >= 0.0)
        ? dtSeconds.clamp(0.0, 60.0)
        : TideRunConstants.defaultSecondsPerTick;

    final math.Random rng = random ?? math.Random(seed ^ (tick + 1));
    final int nextTick = tick + 1;

    // 1. Weekly Draft Check
    if (nextTick > 0 && nextTick % TideRunConstants.defaultTicksPerWeek == 0) {
      final List<DraftCardKind> pool =
          List<DraftCardKind>.from(DraftCardKind.values)..shuffle(rng);
      final int draftCount =
          hasFourthDraftCard ? 4 : TideRunConstants.draftOptionsCount;
      return copyWith(
        tick: nextTick,
        week: week + 1,
        outcome: TideRunOutcome.pausedForDraft,
        currentDraftOptions: pool.take(draftCount).toList(),
        selectedDraftIndex: 0,
      );
    }

    final List<List<ReefTile>> nextGrid =
        grid.map((row) => List<ReefTile>.from(row)).toList();
    final Map<String, StationQueueState> nextQueues =
        Map<String, StationQueueState>.from(stationQueues);

    // 2. Periodic Clam Spawning (interval shortens each week)
    _spawnPeriodicClamIfDue(nextTick, rng, nextGrid, nextQueues);

    // 3 & 4. Station Packet Production, Queue Buffering, Dispensing & Week 2+ Urchin Waves
    final List<TideRunPacket> nextPackets = List<TideRunPacket>.from(packets);
    int currentNextPacketId = _produceAndDispenseStationPackets(
      nextTick: nextTick,
      nextGrid: nextGrid,
      nextQueues: nextQueues,
      nextPackets: nextPackets,
      initialNextPacketId: nextPacketId,
    );
    currentNextPacketId = _spawnUrchinWaveIfDue(
      nextTick: nextTick,
      rng: rng,
      nextGrid: nextGrid,
      nextPackets: nextPackets,
      initialNextPacketId: currentNextPacketId,
    );

    // 5. Advance Packets & Process Deliveries / Anemone Defense
    final packetStep = _advanceTidePackets(
      dtSeconds: safeDt,
      nextTick: nextTick,
      nextGrid: nextGrid,
      nextQueues: nextQueues,
      nextPackets: nextPackets,
      initialNextPacketId: currentNextPacketId,
    );
    currentNextPacketId = packetStep.nextPacketId;

    // 6. Station Queue Overflow & Drain Update
    final TideRunOutcome nextOutcome =
        _updateQueueOverflows(safeDt, nextQueues);

    return copyWith(
      tick: nextTick,
      score: math.max(0, score + packetStep.scoreGained),
      outcome: nextOutcome,
      grid: nextGrid,
      stationQueues: nextQueues,
      packets: packetStep.survivingPackets,
      nextPacketId: currentNextPacketId,
      urchinsZapped: urchinsZapped + packetStep.urchinsZappedDelta,
    );
  }

  void _spawnPeriodicClamIfDue(
    int nextTick,
    math.Random rng,
    List<List<ReefTile>> nextGrid,
    Map<String, StationQueueState> nextQueues,
  ) {
    final int clamSpawnInterval = math.max(
      TideRunConstants.minClamSpawnIntervalTicks,
      TideRunConstants.baseClamSpawnIntervalTicks -
          (week - 1) * TideRunConstants.clamSpawnIntervalReductionPerWeek,
    );
    if (nextTick % clamSpawnInterval != 0) return;

    final List<math.Point<int>> emptyTiles = <math.Point<int>>[];
    for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
      for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
        if (nextGrid[r][c].kind == ReefNodeKind.empty && !isRockAt(c, r)) {
          emptyTiles.add(math.Point<int>(c, r));
        }
      }
    }
    if (emptyTiles.isEmpty) return;

    final math.Point<int> p = emptyTiles[rng.nextInt(emptyTiles.length)];
    nextGrid[p.y][p.x] = ReefTile(
      col: p.x,
      row: p.y,
      kind: ReefNodeKind.harvester,
      direction: GridDirection.east,
    );
    nextQueues[queueKey(p.x, p.y)] = StationQueueState(
      col: p.x,
      row: p.y,
      bonusCapacity: bonusQueueCapacity,
    );
  }

  int _spawnUrchinWaveIfDue({
    required int nextTick,
    required math.Random rng,
    required List<List<ReefTile>> nextGrid,
    required List<TideRunPacket> nextPackets,
    required int initialNextPacketId,
  }) {
    if (week < TideRunConstants.urchinFirstWeek) return initialNextPacketId;
    final int interval = _urchinWaveIntervalForWeek(week);
    if (nextTick % interval != 0) return initialNextPacketId;
    if (nextPackets.length >= FerrisGameConstants.maxPacketsOnGrid) {
      return initialNextPacketId;
    }

    final List<ReefTile> connectedClams = <ReefTile>[];
    for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
      for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
        final ReefTile t = nextGrid[r][c];
        if (t.kind == ReefNodeKind.harvester &&
            _hasConnectedOutgoingStream(nextGrid, c, r, t.direction)) {
          connectedClams.add(t);
        }
      }
    }
    if (connectedClams.isEmpty) return initialNextPacketId;

    final ReefTile origin = connectedClams[rng.nextInt(connectedClams.length)];
    nextPackets.add(
      TideRunPacket(
        id: initialNextPacketId,
        col: origin.col,
        row: origin.row,
        direction: origin.direction,
        isHazard: true,
      ),
    );
    return initialNextPacketId + 1;
  }

  int _produceAndDispenseStationPackets({
    required int nextTick,
    required List<List<ReefTile>> nextGrid,
    required Map<String, StationQueueState> nextQueues,
    required List<TideRunPacket> nextPackets,
    required int initialNextPacketId,
  }) {
    int currentNextPacketId = initialNextPacketId;

    if (nextTick % TideRunConstants.baseClamProductionIntervalTicks == 0) {
      for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
        for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
          if (nextGrid[r][c].kind != ReefNodeKind.harvester) continue;
          final String k = queueKey(c, r);
          final StationQueueState currentQ = nextQueues[k] ??
              StationQueueState(
                col: c,
                row: r,
                bonusCapacity: bonusQueueCapacity,
              );
          final GridDirection dir = nextGrid[r][c].direction;
          if (_hasConnectedOutgoingStream(nextGrid, c, r, dir) &&
              currentQ.queueCount == 0 &&
              nextPackets.length < FerrisGameConstants.maxPacketsOnGrid) {
            nextPackets.add(
              TideRunPacket(
                id: currentNextPacketId++,
                col: c,
                row: r,
                direction: dir,
                visitedMask: PacketEntity.tileBit(c, r),
              ),
            );
          } else {
            nextQueues[k] =
                currentQ.copyWith(queueCount: currentQ.queueCount + 1);
          }
        }
      }
    }

    for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
      for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
        final String k = queueKey(c, r);
        final StationQueueState? q = nextQueues[k];
        if (q == null || q.queueCount <= 0) continue;
        final GridDirection dir = nextGrid[r][c].direction;
        if (_hasConnectedOutgoingStream(nextGrid, c, r, dir) &&
            nextPackets.length < FerrisGameConstants.maxPacketsOnGrid) {
          nextPackets.add(
            TideRunPacket(
              id: currentNextPacketId++,
              col: c,
              row: r,
              direction: dir,
              visitedMask: PacketEntity.tileBit(c, r),
            ),
          );
          nextQueues[k] = q.copyWith(queueCount: q.queueCount - 1);
        }
      }
    }

    return currentNextPacketId;
  }

  static bool _hasAdjacentOutgoingTile(
    List<List<ReefTile>> grid,
    int col,
    int row,
    GridDirection dir,
  ) {
    final int targetCol = col + dir.dx;
    final int targetRow = row + dir.dy;
    if (targetCol < 0 ||
        targetCol >= FerrisGameConstants.gridCols ||
        targetRow < 0 ||
        targetRow >= FerrisGameConstants.gridRows) {
      return false;
    }
    final ReefNodeKind targetKind = grid[targetRow][targetCol].kind;
    return targetKind != ReefNodeKind.empty &&
        targetKind != ReefNodeKind.harvester;
  }

  static bool _reachesCoveFromGrid(
    List<List<ReefTile>> grid,
    int startCol,
    int startRow,
  ) =>
      _tideGridReachesCoveDfs(grid, startCol, startRow, <int>{});

  /// True only when `(col, row)` outputs into a non-empty, non-harvester tile
  /// whose chain actually reaches Ferris Cove (preventing dead-end flood immunity).
  static bool _hasConnectedOutgoingStream(
    List<List<ReefTile>> grid,
    int col,
    int row,
    GridDirection dir,
  ) {
    if (!_hasAdjacentOutgoingTile(grid, col, row, dir)) {
      return false;
    }
    return _reachesCoveFromGrid(grid, col + dir.dx, row + dir.dy);
  }

  static bool _hasAdjacentKind(
    List<List<ReefTile>> grid,
    int col,
    int row,
    ReefNodeKind target, {
    bool includeDiagonals = false,
  }) {
    for (int dr = -1; dr <= 1; dr++) {
      for (int dc = -1; dc <= 1; dc++) {
        if (!includeDiagonals && (dc.abs() + dr.abs() > 1)) continue;
        final int nc = col + dc;
        final int nr = row + dr;
        if (nc >= 0 &&
            nc < FerrisGameConstants.gridCols &&
            nr >= 0 &&
            nr < FerrisGameConstants.gridRows &&
            grid[nr][nc].kind == target) {
          return true;
        }
      }
    }
    return false;
  }

  static GridDirection? _resolveTideSecondaryBranch(
    List<List<ReefTile>> grid,
    int col,
    int row,
    GridDirection primaryDir,
  ) {
    for (final GridDirection candidate in <GridDirection>[
      primaryDir.rotatedClockwise,
      primaryDir.rotatedClockwise.rotatedClockwise.rotatedClockwise,
    ]) {
      final int nc = col + candidate.dx;
      final int nr = row + candidate.dy;
      if (nc >= 0 &&
          nc < FerrisGameConstants.gridCols &&
          nr >= 0 &&
          nr < FerrisGameConstants.gridRows) {
        final ReefNodeKind k = grid[nr][nc].kind;
        if (k != ReefNodeKind.empty && k != ReefNodeKind.harvester) {
          return candidate;
        }
      }
    }
    return null;
  }

  ({
    int scoreGained,
    int urchinsZappedDelta,
    int nextPacketId,
    List<TideRunPacket> survivingPackets,
  }) _advanceTidePackets({
    required double dtSeconds,
    required int nextTick,
    required List<List<ReefTile>> nextGrid,
    required Map<String, StationQueueState> nextQueues,
    required List<TideRunPacket> nextPackets,
    required int initialNextPacketId,
  }) {
    int scoreGained = 0;
    int urchinsZappedDelta = 0;
    int currentNextPacketId = initialNextPacketId;
    final List<TideRunPacket> survivingPackets = <TideRunPacket>[];

    for (final packet in nextPackets) {
      if (packet.isHazard &&
          _hasAdjacentKind(
            nextGrid,
            packet.col,
            packet.row,
            ReefNodeKind.turret,
            includeDiagonals: true,
          )) {
        scoreGained += TideRunConstants.urchinZapBonusScore;
        urchinsZappedDelta += 1;
        survivingPackets.add(
          packet.copyWith(isHazard: false, value: 2.5),
        );
        continue;
      }

      final bool geyserBoosted = _hasAdjacentKind(
        nextGrid,
        packet.col,
        packet.row,
        ReefNodeKind.capacitor,
      );
      final double speedScale = geyserBoosted ? 2.6 : 2.0;
      final double nextProgress = packet.progress + (dtSeconds * speedScale);
      if (nextProgress < 1.0) {
        survivingPackets.add(packet.copyWith(progress: nextProgress));
        continue;
      }

      final int nextCol = packet.col + packet.direction.dx;
      final int nextRow = packet.row + packet.direction.dy;
      if (nextCol < 0 ||
          nextCol >= FerrisGameConstants.gridCols ||
          nextRow < 0 ||
          nextRow >= FerrisGameConstants.gridRows) {
        continue;
      }

      final ReefTile targetTile = nextGrid[nextRow][nextCol];
      if (targetTile.kind == ReefNodeKind.coreNest ||
          (nextCol == FerrisGameConstants.coreNestCol &&
              nextRow == FerrisGameConstants.coreNestRow)) {
        if (packet.isHazard) {
          scoreGained -= TideRunConstants.urchinCoveStingPenalty;
          continue;
        }
        final double safeVal =
            packet.value.isFinite ? packet.value.clamp(0.1, 1024.0) : 1.0;
        final double safeMult = coveDeliveryMultiplier.isFinite
            ? coveDeliveryMultiplier.clamp(0.5, 10.0)
            : 1.0;
        scoreGained +=
            (safeVal * TideRunConstants.packetDeliveryScore * safeMult).round();
        continue;
      }

      if (packet.isHazard) {
        if (targetTile.kind != ReefNodeKind.empty &&
            targetTile.kind != ReefNodeKind.harvester) {
          survivingPackets.add(
            packet.copyWith(
              col: nextCol,
              row: nextRow,
              direction: targetTile.direction,
              progress: 0.0,
            ),
          );
        }
        continue;
      }

      final double ventMultiplier = mapLayout.isThermalVent(nextCol, nextRow)
          ? mapLayout.hotTileMultiplier
          : 1.0;
      final double levelBonus = 1.0 + (targetTile.level - 1) * 0.25;
      final double? nodeMultiplier = switch (targetTile.kind) {
        ReefNodeKind.conveyor => 1.0,
        ReefNodeKind.quantizer =>
          FerrisGameConstants.quantizerMultiplierBase * levelBonus,
        ReefNodeKind.prism =>
          FerrisGameConstants.prismMultiplierBase * levelBonus,
        ReefNodeKind.splitter => 1.4 * levelBonus,
        ReefNodeKind.capacitor => 1.6 * levelBonus,
        ReefNodeKind.turret => 1.4 * levelBonus,
        ReefNodeKind.moeRouter =>
          FerrisGameConstants.moeRouterMultiplierBase * levelBonus,
        _ => null,
      };

      if (nodeMultiplier != null) {
        final bool alreadyVisited = packet.hasVisitedTile(nextCol, nextRow);
        final int nextVisitedMask = packet.withVisitedTile(nextCol, nextRow);
        GridDirection outDir = targetTile.direction;
        if (targetTile.kind == ReefNodeKind.splitter) {
          final GridDirection? branch = _resolveTideSecondaryBranch(
            nextGrid,
            nextCol,
            nextRow,
            targetTile.direction,
          );
          if (branch != null && packet.id.isEven) {
            outDir = branch;
          }
        }
        final double nextVal = alreadyVisited
            ? packet.value.clamp(0.1, 1024.0)
            : (packet.value * nodeMultiplier * ventMultiplier)
                .clamp(0.1, 1024.0);
        survivingPackets.add(
          packet.copyWith(
            col: nextCol,
            row: nextRow,
            direction: outDir,
            progress: 0.0,
            value: nextVal,
            visitedMask: nextVisitedMask,
          ),
        );
        if (!alreadyVisited &&
            targetTile.kind == ReefNodeKind.moeRouter &&
            survivingPackets.length < FerrisGameConstants.maxPacketsOnGrid) {
          final GridDirection? cloneDir = _resolveTideSecondaryBranch(
            nextGrid,
            nextCol,
            nextRow,
            targetTile.direction,
          );
          if (cloneDir != null) {
            survivingPackets.add(
              TideRunPacket(
                id: currentNextPacketId++,
                col: nextCol,
                row: nextRow,
                direction: cloneDir,
                progress: 0.15,
                value: nextVal,
                visitedMask: nextVisitedMask,
              ),
            );
          }
        }
      } else if (targetTile.kind == ReefNodeKind.empty) {
        // Back-pressure mid-flight pearls hitting a disconnected dead-end instead of deleting into void.
        final String curKey = queueKey(packet.col, packet.row);
        if (nextQueues.containsKey(curKey)) {
          final StationQueueState curQ = nextQueues[curKey]!;
          nextQueues[curKey] = curQ.copyWith(queueCount: curQ.queueCount + 1);
        } else if (survivingPackets.length <
            FerrisGameConstants.maxPacketsOnGrid) {
          survivingPackets.add(packet.copyWith(progress: 0.92));
        }
      } else {
        final String k = queueKey(nextCol, nextRow);
        if (nextQueues.containsKey(k)) {
          final StationQueueState q = nextQueues[k]!;
          nextQueues[k] = q.copyWith(queueCount: q.queueCount + 1);
        }
      }
    }

    return (
      scoreGained: scoreGained,
      urchinsZappedDelta: urchinsZappedDelta,
      nextPacketId: currentNextPacketId,
      survivingPackets: survivingPackets,
    );
  }

  TideRunOutcome _updateQueueOverflows(
    double dtSeconds,
    Map<String, StationQueueState> nextQueues,
  ) {
    TideRunOutcome nextOutcome = outcome;
    for (final entry in nextQueues.entries) {
      final StationQueueState q = entry.value;
      if (q.queueCount > q.maxCapacity) {
        final double pressureScale = mapLayout.isThermalVent(q.col, q.row)
            ? mapLayout.hotTileMultiplier
            : 1.0;
        final double nextOverflow =
            q.overflowSeconds + (dtSeconds * pressureScale);
        nextQueues[entry.key] = q.copyWith(overflowSeconds: nextOverflow);
        if (nextOverflow >= TideRunConstants.maxOverflowSeconds) {
          nextOutcome = TideRunOutcome.flooded;
        }
      } else if (q.overflowSeconds > 0.0) {
        final double nextOverflow = math.max(
          0.0,
          q.overflowSeconds - (dtSeconds * TideRunConstants.overflowDrainRate),
        );
        nextQueues[entry.key] = q.copyWith(overflowSeconds: nextOverflow);
      }
    }
    return nextOutcome;
  }

  /// Voluntarily concludes an active Tide Run as [TideRunOutcome.completed] so
  /// the player can bank their score, stars, XP, Sparks, and Daily Quest credit.
  TideRunState finishAndCashOut() {
    if (outcome == TideRunOutcome.flooded ||
        outcome == TideRunOutcome.completed) {
      return this;
    }
    return copyWith(
      outcome: TideRunOutcome.completed,
      currentDraftOptions: const <DraftCardKind>[],
      selectedDraftIndex: 0,
    );
  }

  /// Selects draft option at [index] (0..options.length-1) via D-pad or touch.
  TideRunState selectDraftCard(int index) {
    if (currentDraftOptions.isEmpty) return this;
    return copyWith(
      selectedDraftIndex: index.clamp(0, currentDraftOptions.length - 1),
    );
  }

  /// Confirms draft of the currently selected card and resumes the Tide Run.
  TideRunState confirmDraftCard() {
    if (currentDraftOptions.isEmpty) {
      return outcome == TideRunOutcome.pausedForDraft
          ? copyWith(
              outcome: TideRunOutcome.inProgress,
              selectedDraftIndex: 0,
            )
          : this;
    }
    final int safeIdx =
        selectedDraftIndex.clamp(0, currentDraftOptions.length - 1);
    final DraftCardKind card = currentDraftOptions[safeIdx];
    final Map<DraftCardKind, int> nextCards =
        Map<DraftCardKind, int>.from(ownedCards);
    int nextStreamBudget = streamBudget;

    if (card == DraftCardKind.streams) {
      nextStreamBudget += card.bonusQuantity;
    } else {
      nextCards[card] = (nextCards[card] ?? 0) + card.bonusQuantity;
    }

    return copyWith(
      outcome: TideRunOutcome.inProgress,
      streamBudget: nextStreamBudget,
      ownedCards: nextCards,
      currentDraftOptions: const <DraftCardKind>[],
      selectedDraftIndex: 0,
    );
  }

  /// Verifies whether the player has an owned card available to place.
  bool canPlaceCard(DraftCardKind card) => (ownedCards[card] ?? 0) > 0;

  /// Verifies whether the player has available stream budget.
  bool canPlaceStream() => streamsUsed < streamBudget;

  /// Consumes an owned card to place its node onto the grid.
  TideRunState? consumeCardForPlacement(DraftCardKind card) {
    final int count = ownedCards[card] ?? 0;
    if (count <= 0) return null;

    final Map<DraftCardKind, int> nextCards =
        Map<DraftCardKind, int>.from(ownedCards);
    nextCards[card] = count - 1;
    return copyWith(ownedCards: nextCards);
  }

  static GridDirection _resolveSmartDirection(
    List<List<ReefTile>> grid,
    int col,
    int row,
    GridDirection preferred,
  ) {
    if (col == FerrisGameConstants.coreNestCol &&
        row > FerrisGameConstants.coreNestRow) {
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
    if (col < FerrisGameConstants.coreNestCol) {
      return GridDirection.east;
    }
    if (row > FerrisGameConstants.coreNestRow) {
      return GridDirection.north;
    }
    return GridDirection.south;
  }

  static void _autoOrientAdjacentHarvesters(
    List<List<ReefTile>> nextGrid,
    int placedCol,
    int placedRow,
  ) {
    final bool placedReachesCove =
        _reachesCoveFromGrid(nextGrid, placedCol, placedRow);
    for (final GridDirection dir in GridDirection.values) {
      final int nc = placedCol - dir.dx;
      final int nr = placedRow - dir.dy;
      if (nc < 0 ||
          nc >= FerrisGameConstants.gridCols ||
          nr < 0 ||
          nr >= FerrisGameConstants.gridRows) {
        continue;
      }
      final ReefTile neighbor = nextGrid[nr][nc];
      if (neighbor.kind != ReefNodeKind.harvester) continue;
      if (_hasConnectedOutgoingStream(nextGrid, nc, nr, neighbor.direction)) {
        continue;
      }
      if (!_hasAdjacentOutgoingTile(nextGrid, nc, nr, neighbor.direction) ||
          placedReachesCove) {
        nextGrid[nr][nc] = neighbor.copyWith(direction: dir);
      }
    }
  }

  /// Places a stream on [col], [row] consuming 1 unit of stream budget.
  /// Never overwrites Ferris Cove or drafted stations (Coral, Prism, Anemone, etc.).
  TideRunState? placeStream(int col, int row, GridDirection direction) {
    if (col < 0 ||
        col >= FerrisGameConstants.gridCols ||
        row < 0 ||
        row >= FerrisGameConstants.gridRows) {
      return null;
    }
    if (isRockAt(col, row)) return null;
    final ReefTile existing = grid[row][col];
    if (existing.kind == ReefNodeKind.coreNest) return null;
    if (existing.kind == ReefNodeKind.harvester) {
      final List<List<ReefTile>> rotatedGrid =
          grid.map((r) => List<ReefTile>.from(r)).toList();
      rotatedGrid[row][col] = existing.copyWith(direction: direction);
      return copyWith(grid: rotatedGrid);
    }
    if (existing.kind != ReefNodeKind.empty &&
        existing.kind != ReefNodeKind.conveyor) {
      return null;
    }
    if (!canPlaceStream() && existing.kind != ReefNodeKind.conveyor) {
      return null;
    }

    final List<List<ReefTile>> nextGrid =
        grid.map((r) => List<ReefTile>.from(r)).toList();
    final bool wasStream = existing.kind == ReefNodeKind.conveyor;
    final GridDirection effectiveDir = _resolveSmartDirection(
      nextGrid,
      col,
      row,
      direction,
    );
    nextGrid[row][col] = ReefTile(
      col: col,
      row: row,
      kind: ReefNodeKind.conveyor,
      direction: effectiveDir,
    );
    _autoOrientAdjacentHarvesters(nextGrid, col, row);

    return copyWith(
      grid: nextGrid,
      streamsUsed: wasStream ? streamsUsed : streamsUsed + 1,
    );
  }

  /// Rotates a non-empty, non-cove tile at [col], [row] 90° clockwise.
  TideRunState rotateTile(int col, int row) {
    if (col < 0 ||
        col >= FerrisGameConstants.gridCols ||
        row < 0 ||
        row >= FerrisGameConstants.gridRows) {
      return this;
    }
    final ReefTile existing = grid[row][col];
    if (existing.kind == ReefNodeKind.empty ||
        existing.kind == ReefNodeKind.coreNest) {
      return this;
    }
    final List<List<ReefTile>> nextGrid =
        grid.map((r) => List<ReefTile>.from(r)).toList();
    nextGrid[row][col] = existing.copyWith(
      direction: existing.direction.rotatedClockwise,
    );
    return copyWith(grid: nextGrid);
  }

  /// Connects `(fromCol, fromRow)` into `(toCol, toRow)` during drag gestures,
  /// decomposing diagonal and multi-cell drags into orthogonal unit steps.
  TideRunState connectTiles(int fromCol, int fromRow, int toCol, int toRow) =>
      _connectTideRunTiles(this, fromCol, fromRow, toCol, toRow);

  /// Automatically connects unlinked Clams (`harvester`) toward Ferris Cove via
  /// bounded shortest-path BFS (max 24 cells) using available stream budget.
  TideRunState autoConnectHarvesters() => _autoConnectTideHarvesters(this);

  /// Projects this [TideRunState] onto a [FerrisGameState] so [ReefFoundryLagoonCanvas]
  /// renders the live Tide Run stations, streams, moving pearls, and Sea Urchins.
  FerrisGameState toCanvasGameState(FerrisGameState base) {
    final List<ReefTile> flatTiles = <ReefTile>[
      for (int r = 0; r < FerrisGameConstants.gridRows; r++)
        for (int c = 0; c < FerrisGameConstants.gridCols; c++) grid[r][c],
    ];
    final List<PacketEntity> mappedPackets = <PacketEntity>[
      for (final TideRunPacket p in packets)
        PacketEntity(
          id: p.id,
          col: p.col,
          row: p.row,
          progress: p.progress,
          valueMultiplier: p.value,
          isBug: p.isHazard,
          colorIndex: p.isHazard ? 5 : (p.value >= 2.5 ? 2 : 0),
          visitedMask: p.visitedMask,
          directionOverride: p.direction,
        ),
    ];
    return base.copyWith(
      gridTiles: flatTiles,
      packets: mappedPackets,
      simulationTick: tick,
    );
  }

  Map<String, Object?> toJson() => _tideRunStateToJson(this);

  static TideRunState? tryFromJson(Map<String, Object?>? json) =>
      _tideRunStateTryFromJson(json);

  /// Upgrades an upgradeable station at [col], [row] using an upgrade card.
  /// Rejects Ferris Cove (`coreNest`), Currents (`conveyor`), empty cells,
  /// and stations already at [FerrisGameConstants.maxStationLevel].
  TideRunState? upgradeStation(int col, int row) {
    if (col < 0 ||
        col >= FerrisGameConstants.gridCols ||
        row < 0 ||
        row >= FerrisGameConstants.gridRows) {
      return null;
    }
    final ReefTile tile = grid[row][col];
    if (!tile.kind.isUpgradeableStation) return null;
    final String k = queueKey(col, row);
    final StationQueueState? q = stationQueues[k];
    final int effectiveLevel =
        q != null ? math.max(tile.level, q.level) : tile.level;
    if (effectiveLevel >= FerrisGameConstants.maxStationLevel) return null;
    if (!canPlaceCard(DraftCardKind.upgrade)) return null;

    final consumed = consumeCardForPlacement(DraftCardKind.upgrade);
    if (consumed == null) return null;

    final int nextLevel = effectiveLevel + 1;
    final Map<String, StationQueueState> nextQueues =
        Map<String, StationQueueState>.from(consumed.stationQueues);
    if (q != null) {
      nextQueues[k] = q.copyWith(level: nextLevel);
    }

    final List<List<ReefTile>> nextGrid =
        consumed.grid.map((r) => List<ReefTile>.from(r)).toList();
    nextGrid[row][col] = tile.copyWith(level: nextLevel);

    return consumed.copyWith(grid: nextGrid, stationQueues: nextQueues);
  }

  TideRunState copyWith({
    int? seed,
    int? week,
    int? tick,
    int? streamBudget,
    int? streamsUsed,
    int? score,
    TideRunOutcome? outcome,
    List<List<ReefTile>>? grid,
    Map<String, StationQueueState>? stationQueues,
    List<TideRunPacket>? packets,
    int? nextPacketId,
    Map<DraftCardKind, int>? ownedCards,
    List<DraftCardKind>? currentDraftOptions,
    int? selectedDraftIndex,
    TideMapLayout? mapLayout,
    Set<String>? clearedRocks,
    int? urchinsZapped,
    int? bonusQueueCapacity,
    bool? hasFourthDraftCard,
    double? coveDeliveryMultiplier,
  }) {
    return TideRunState(
      seed: seed ?? this.seed,
      week: week ?? this.week,
      tick: tick ?? this.tick,
      streamBudget: streamBudget ?? this.streamBudget,
      streamsUsed: streamsUsed ?? this.streamsUsed,
      score: score ?? this.score,
      outcome: outcome ?? this.outcome,
      grid: grid ?? this.grid,
      stationQueues: stationQueues ?? this.stationQueues,
      packets: packets ?? this.packets,
      nextPacketId: nextPacketId ?? this.nextPacketId,
      ownedCards: ownedCards ?? this.ownedCards,
      currentDraftOptions: currentDraftOptions ?? this.currentDraftOptions,
      selectedDraftIndex: selectedDraftIndex ?? this.selectedDraftIndex,
      mapLayout: mapLayout ?? this.mapLayout,
      clearedRocks: clearedRocks ?? this.clearedRocks,
      urchinsZapped: urchinsZapped ?? this.urchinsZapped,
      bonusQueueCapacity: bonusQueueCapacity ?? this.bonusQueueCapacity,
      hasFourthDraftCard: hasFourthDraftCard ?? this.hasFourthDraftCard,
      coveDeliveryMultiplier:
          coveDeliveryMultiplier ?? this.coveDeliveryMultiplier,
    );
  }
}
