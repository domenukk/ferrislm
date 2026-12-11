import 'dart:math' as math;

import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import 'ferris_arcade_simulator.dart';
import 'ferris_reef_blueprints.dart';
import 'ferris_reef_production_calculator.dart';
import 'ferris_reef_synergies.dart';

export 'ferris_arcade_simulator.dart';
export 'ferris_reef_blueprints.dart';
export 'ferris_reef_production_calculator.dart';
export 'ferris_reef_synergies.dart';

part 'ferris_reef_simulator_step_helpers.dart';

/// Pure deterministic simulation engine for the 6x4 Ocean Reef Foundry grid,
/// programmable Auto-Pilot rules, and Tidepool Shell Catcher arcade physics.
abstract final class FerrisReefSimulator {
  const FerrisReefSimulator._();

  /// Maximum ticks a packet may stall at a dead-end tile before dissipating so
  /// dead-end lanes never permanently exhaust [FerrisGameConstants.maxPacketsOnGrid].
  static const int maxDeadEndStallTicks = 12;

  /// Maximum simultaneously stalled packets retained on any single dead-end tile.
  static const int maxStalledPacketsPerTile = 2;

  static const double splitterMultiplierPerLevel = 0.25;
  static const double moeRouterMultiplierPerLevel = 0.45;
  static const double turretPassMultiplierPerLevel = 0.20;
  static const double turretZapValuePerLevel = 1.5;
  static const int turretZapBonusShellsPerLevel = 6;

  /// Evaluates whether connecting [source] directly into [target] activates a
  /// discoverable reef station-to-station combo synergy.
  static ReefLinkSynergy? resolveLinkSynergy(
    ReefNodeKind source,
    ReefNodeKind target,
  ) =>
      FerrisReefSynergies.resolveLinkSynergy(source, target);

  /// Computes live lagoon network telemetry for the HUD bar.
  static ({
    int activeSynergyCount,
    int deadEndCount,
    int congestedNodeCount,
    String topSynergyLabel,
  }) inspectNetworkStats(List<ReefTile> grid, List<PacketEntity> packets) =>
      FerrisReefSynergies.inspectNetworkStats(grid, packets);

  /// Evaluates the constructed Reef Foundry board analytically in O(1) time
  /// (zero simulation loops, zero CPU) to determine the exact passive production rate
  /// (`pearlsPerMinute`, `sparksPerMinute`, `xpPerMinute`) earned purely by elapsed time.
  static ({
    double pearlsPerMinute,
    double sparksPerMinute,
    double xpPerMinute,
    int connectedRoutes,
  }) computePearlsPerMinute(
    List<ReefTile> grid, {
    double moodMultiplier = 1.0,
    List<PacketEntity>? packets,
  }) =>
      FerrisReefProductionCalculator.computePearlsPerMinute(
        grid,
        moodMultiplier: moodMultiplier,
        packets: packets,
      );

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
  }) =>
      FerrisReefProductionCalculator.computeConstructedPassiveYield(
        grid,
        elapsed: elapsed,
        moodMultiplier: moodMultiplier,
      );

  /// Default initial pearl stream for the clean starter Reef Foundry line.
  static const List<PacketEntity> defaultStarterPackets = <PacketEntity>[
    PacketEntity(
      id: 100,
      col: 3,
      row: 0,
      progress: 0.45,
      valueMultiplier: 1.0,
      colorIndex: 0,
    ),
    PacketEntity(
      id: 101,
      col: 4,
      row: 0,
      progress: 0.55,
      valueMultiplier: 3.5,
      colorIndex: 2,
    ),
  ];

  /// Resolves a valid secondary output direction for Fork (`splitter`) or `moeRouter`
  /// that points to an adjacent non-empty, non-harvester node.
  static GridDirection? resolveSecondaryBranchDirection(
    List<ReefTile> grid,
    int col,
    int row,
    GridDirection primaryDir,
  ) =>
      FerrisReefProductionCalculator.resolveSecondaryBranchDirection(
        grid,
        col,
        row,
        primaryDir,
      );

  /// Builds a 6x4 Reef Foundry grid for a strategic blueprint preset.
  static List<ReefTile> buildBlueprintGrid(FoundryBlueprintPreset preset) =>
      FerrisReefBlueprints.buildBlueprintGrid(preset);

  /// Steps one tick of the Reef Foundry grid and returns the updated grid, packets, and earned rewards.
  static ({
    List<ReefTile> grid,
    List<PacketEntity> packets,
    int nextPacketId,
    int tokensEarned,
    int sparksEarned,
    int xpEarned,
    int refinedCountDelta,
    int bugsZappedDelta,
    double happinessDelta,
    double energyDelta,
    int nextOverclock,
    String? eventMessage,
    List<({int col, int row})> edgeDroppedCoords,
  }) stepReefGrid({
    required FerrisGameState state,
    required int nextTick,
    required int initialPacketId,
  }) {
    final List<ReefTile> nextGrid =
        List<ReefTile>.from(ensureFullReefGrid(state.gridTiles));
    final int initialOverclock = math.max(0, state.overclockTicksRemaining - 1);

    final packetStep = _stepPackets(
      state: state,
      nextGrid: nextGrid,
      nextTick: nextTick,
      initialPacketId: initialPacketId,
      nextOverclock: initialOverclock,
    );

    final List<PacketEntity> nextPackets = packetStep.packets;
    int nextPacketId = packetStep.nextPacketId;
    int tokensEarned = packetStep.tokensEarned;
    int sparksEarned = packetStep.sparksEarned;
    int xpEarned = packetStep.xpEarned;
    String? eventMessage = packetStep.eventMessage;

    final stationStep = _stepHarvestersAndCapacitors(
      state: state,
      nextGrid: nextGrid,
      nextPackets: nextPackets,
      nextTick: nextTick,
      initialPacketId: nextPacketId,
      initialOverclock: initialOverclock,
    );
    nextPacketId = stationStep.nextPacketId;
    final int nextOverclock = stationStep.nextOverclock;
    sparksEarned += stationStep.sparksDelta;

    final upgradeStep = _tryAutoUpgradeNode(
      state: state,
      nextGrid: nextGrid,
      nextTick: nextTick,
      currentTokensEarned: tokensEarned,
    );
    tokensEarned += upgradeStep.tokensDelta;
    xpEarned += upgradeStep.xpDelta;
    if (upgradeStep.eventMessage != null) {
      eventMessage = upgradeStep.eventMessage;
    }

    if (nextTick % FerrisGameConstants.bugSpawnModuloTicks == 0 &&
        nextPackets.length < FerrisGameConstants.maxPacketsOnGrid) {
      final ReefTile? spawnTile = _selectUrchinSpawnTile(nextGrid, nextTick);
      if (spawnTile != null) {
        nextPackets.add(
          PacketEntity(
            id: nextPacketId++,
            col: spawnTile.col,
            row: spawnTile.row,
            isBug: true,
            colorIndex: 5,
          ),
        );
      }
    }

    return (
      grid: nextGrid,
      packets: nextPackets,
      nextPacketId: nextPacketId,
      tokensEarned: tokensEarned,
      sparksEarned: sparksEarned,
      xpEarned: xpEarned,
      refinedCountDelta: packetStep.refinedCountDelta,
      bugsZappedDelta: packetStep.bugsZappedDelta,
      happinessDelta: packetStep.happinessDelta,
      energyDelta: -0.0008,
      nextOverclock: nextOverclock,
      eventMessage: eventMessage,
      edgeDroppedCoords: packetStep.edgeDroppedCoords,
    );
  }

  static ({
    List<PacketEntity> packets,
    int nextPacketId,
    int tokensEarned,
    int sparksEarned,
    int xpEarned,
    int refinedCountDelta,
    int bugsZappedDelta,
    double happinessDelta,
    String? eventMessage,
    List<({int col, int row})> edgeDroppedCoords,
  }) _stepPackets({
    required FerrisGameState state,
    required List<ReefTile> nextGrid,
    required int nextTick,
    required int initialPacketId,
    required int nextOverclock,
  }) {
    final List<PacketEntity> nextPackets = <PacketEntity>[];
    final List<({int col, int row})> edgeDroppedCoords =
        <({int col, int row})>[];
    final Map<int, int> stalledPerTile = <int, int>{};
    int nextPacketId = initialPacketId;
    int tokensEarned = 0, sparksEarned = 0, xpEarned = 0;
    int refinedCountDelta = 0, bugsZappedDelta = 0;
    double happinessDelta = -0.0005;
    String? eventMessage;
    final bool autoSanitize =
        state.enabledAutoRules.contains(AutoPilotRuleKind.autoRepairBugs);

    for (final rawPacket in state.packets) {
      final int safeCol =
          rawPacket.col.clamp(0, FerrisGameConstants.gridCols - 1);
      final int safeRow =
          rawPacket.row.clamp(0, FerrisGameConstants.gridRows - 1);
      final double safeProgress = rawPacket.progress.isFinite
          ? rawPacket.progress.clamp(0.0, 1.0)
          : 0.0;
      final double safeValueMult = rawPacket.valueMultiplier.isFinite
          ? rawPacket.valueMultiplier.clamp(0.1, 64.0)
          : 1.0;
      final PacketEntity packet = (safeCol == rawPacket.col &&
              safeRow == rawPacket.row &&
              safeProgress == rawPacket.progress &&
              safeValueMult == rawPacket.valueMultiplier)
          ? rawPacket
          : rawPacket.copyWith(
              col: safeCol,
              row: safeRow,
              progress: safeProgress,
              valueMultiplier: safeValueMult,
            );
      final int? zapTurretLevel =
          _resolveZappingTurretLevel(nextGrid, packet, autoSanitize);
      if (zapTurretLevel != null) {
        bugsZappedDelta += 1;
        sparksEarned += FerrisGameConstants.turretZapBonusSparks;
        tokensEarned +=
            12 + (zapTurretLevel - 1) * turretZapBonusShellsPerLevel;
        xpEarned += 14;
        happinessDelta += 0.04;
        eventMessage = _recycleZappedBug(
          packet,
          nextPackets,
          turretLevel: zapTurretLevel,
        );
        continue;
      }

      final ReefTile currentTile =
          nextGrid[packet.row * FerrisGameConstants.gridCols + packet.col];
      final move = _computePacketMove(
        state,
        nextGrid,
        packet,
        currentTile,
        nextTick,
        nextOverclock,
      );

      // Packets drifting off the reef border fizzle for 0 Shells!
      if (move.targetCol == packet.col && move.targetRow == packet.row) {
        if (move.nextProgress < 1.0) {
          nextPackets.add(
            packet.copyWith(progress: move.nextProgress, stalledTicks: 0),
          );
        } else if (!packet.isBug) {
          edgeDroppedCoords.add((col: packet.col, row: packet.row));
          eventMessage ??=
              'Pearl drifted off the reef border — route into Ferris Cove for Shells!';
        }
        continue;
      }

      if (move.destTile.kind == ReefNodeKind.empty) {
        final double clampedProg = math.min(0.92, move.nextProgress);
        final int nextStalledTicks =
            clampedProg >= 0.92 ? packet.stalledTicks + 1 : 0;
        final int tileIdx =
            packet.row * FerrisGameConstants.gridCols + packet.col;
        final int tileStalled = stalledPerTile[tileIdx] ?? 0;
        if (nextStalledTicks <= maxDeadEndStallTicks &&
            tileStalled < maxStalledPacketsPerTile) {
          stalledPerTile[tileIdx] = tileStalled + 1;
          nextPackets.add(
            packet.copyWith(
              progress: clampedProg,
              stalledTicks: nextStalledTicks,
            ),
          );
        }
        continue;
      }

      if (move.nextProgress < 1.0) {
        nextPackets.add(
          packet.copyWith(progress: move.nextProgress, stalledTicks: 0),
        );
        continue;
      }

      if (_isCoreNestDestination(
          move.destTile, move.targetCol, move.targetRow)) {
        final delivery =
            _evaluateCoreNestDelivery(state, packet, move.linkSynergy);
        tokensEarned += delivery.tokensDelta;
        sparksEarned += delivery.sparksDelta;
        xpEarned += delivery.xpDelta;
        refinedCountDelta += delivery.refinedDelta;
        happinessDelta += delivery.happinessDelta;
        eventMessage = delivery.eventMessage ?? eventMessage;
        continue;
      }

      final arrival = _processNodeArrival(
        state,
        nextGrid,
        nextPackets,
        packet,
        move.destTile,
        move.targetCol,
        move.targetRow,
        move.linkSynergy,
        nextPacketId,
      );
      tokensEarned += arrival.tokensDelta;
      sparksEarned += arrival.sparksDelta;
      xpEarned += arrival.xpDelta;
      refinedCountDelta += arrival.refinedDelta;
      happinessDelta += arrival.happinessDelta;
      eventMessage = arrival.eventMessage ?? eventMessage;
      nextPacketId = arrival.nextPacketId;
    }

    return (
      packets: nextPackets,
      nextPacketId: nextPacketId,
      tokensEarned: tokensEarned,
      sparksEarned: sparksEarned,
      xpEarned: xpEarned,
      refinedCountDelta: refinedCountDelta,
      bugsZappedDelta: bugsZappedDelta,
      happinessDelta: happinessDelta,
      eventMessage: eventMessage,
      edgeDroppedCoords: edgeDroppedCoords,
    );
  }

  static ReefTile? _selectUrchinSpawnTile(List<ReefTile> grid, int nextTick) {
    final List<ReefTile> connectedHarvesters = <ReefTile>[];
    final List<ReefTile> connectedStations = <ReefTile>[];
    for (final ReefTile tile in grid) {
      if (!tile.kind.isBuildablePaletteItem) continue;
      final int nc = tile.col + tile.direction.dx;
      final int nr = tile.row + tile.direction.dy;
      if (nc < 0 ||
          nc >= FerrisGameConstants.gridCols ||
          nr < 0 ||
          nr >= FerrisGameConstants.gridRows) {
        continue;
      }
      final ReefTile dest = grid[nr * FerrisGameConstants.gridCols + nc];
      if (dest.kind == ReefNodeKind.empty) continue;
      if (tile.kind == ReefNodeKind.harvester) {
        connectedHarvesters.add(tile);
      } else {
        connectedStations.add(tile);
      }
    }
    final List<ReefTile> pool = connectedHarvesters.isNotEmpty
        ? connectedHarvesters
        : connectedStations;
    if (pool.isEmpty) return null;
    final int waveIdx = nextTick ~/ FerrisGameConstants.bugSpawnModuloTicks;
    return pool[waveIdx % pool.length];
  }

  static String _recycleZappedBug(
    PacketEntity packet,
    List<PacketEntity> nextPackets, {
    int turretLevel = 1,
  }) {
    final double pearlMult =
        (4.0 + (turretLevel - 1) * turretZapValuePerLevel).clamp(4.0, 64.0);
    if (nextPackets.length < FerrisGameConstants.maxPacketsOnGrid) {
      nextPackets.add(
        packet.copyWith(
          isBug: false,
          valueMultiplier: pearlMult,
          colorIndex: 2,
          stalledTicks: 0,
          visitedMask: PacketEntity.tileBit(packet.col, packet.row),
        ),
      );
    }
    return 'Anemone recycled Sea Urchin into ×${pearlMult.toStringAsFixed(pearlMult == pearlMult.roundToDouble() ? 0 : 1)} Golden Pearl! (+${FerrisGameConstants.turretZapBonusSparks} Sparks)';
  }

  static bool _isCoreNestDestination(
    ReefTile destTile,
    int targetCol,
    int targetRow,
  ) =>
      destTile.kind == ReefNodeKind.coreNest ||
      (targetCol == FerrisGameConstants.coreNestCol &&
          targetRow == FerrisGameConstants.coreNestRow);

  static int? _resolveZappingTurretLevel(
    List<ReefTile> nextGrid,
    PacketEntity packet,
    bool autoSanitize,
  ) {
    if (!packet.isBug) return null;
    int bestTurretLevel = 0;
    for (final ReefTile t in nextGrid) {
      if (t.kind == ReefNodeKind.turret &&
          (t.col - packet.col).abs() <= 1 &&
          (t.row - packet.row).abs() <= 1 &&
          t.level > bestTurretLevel) {
        bestTurretLevel = t.level;
      }
    }
    if (bestTurretLevel > 0) return bestTurretLevel;
    return autoSanitize ? 1 : null;
  }

  static ({
    int targetCol,
    int targetRow,
    ReefTile destTile,
    ReefLinkSynergy? linkSynergy,
    double nextProgress,
  }) _computePacketMove(
    FerrisGameState state,
    List<ReefTile> nextGrid,
    PacketEntity packet,
    ReefTile currentTile,
    int nextTick,
    int nextOverclock,
  ) {
    final bool hasAdjacentSurge = hasNeighborOfKind(
      nextGrid,
      packet.col,
      packet.row,
      ReefNodeKind.capacitor,
    );
    final bool hasSplitterBoost = hasNeighborOfKind(
      nextGrid,
      packet.col,
      packet.row,
      ReefNodeKind.splitter,
    );
    final int localTraffic = state.packets
        .where((p) => p.col == packet.col && p.row == packet.row)
        .length;
    final bool isExpressway = currentTile.kind == ReefNodeKind.conveyor ||
        currentTile.kind == ReefNodeKind.splitter ||
        hasAdjacentSurge;
    final double trafficCongestionFactor =
        (!isExpressway && localTraffic >= 3) ? 0.58 : 1.0;

    GridDirection moveDir = currentTile.direction;
    if (currentTile.kind == ReefNodeKind.splitter) {
      final GridDirection? branchDir = resolveSecondaryBranchDirection(
        nextGrid,
        packet.col,
        packet.row,
        currentTile.direction,
      );
      if (branchDir != null && packet.id.isEven) {
        moveDir = branchDir;
      }
    }

    final int targetCol =
        (packet.col + moveDir.dx).clamp(0, FerrisGameConstants.gridCols - 1);
    final int targetRow =
        (packet.row + moveDir.dy).clamp(0, FerrisGameConstants.gridRows - 1);
    final ReefTile destTile =
        nextGrid[targetRow * FerrisGameConstants.gridCols + targetCol];
    final ReefLinkSynergy? linkSynergy =
        resolveLinkSynergy(currentTile.kind, destTile.kind);

    final double cosmeticSpeedBonus = 1.0 +
        state.equippedCosmetics.hat.streamSpeedBonus +
        state.equippedCosmetics.hair.streamSpeedBonus +
        state.equippedCosmetics.accessory.streamSpeedBonus;
    final double speedMult =
        (hasSplitterBoost ? FerrisGameConstants.splitterAdjacentBoost : 1.0) *
            (linkSynergy?.speedMultiplier ?? 1.0) *
            trafficCongestionFactor *
            (nextOverclock > 0 ? 1.35 : 1.0) *
            cosmeticSpeedBonus;
    final double nextProgress =
        packet.progress + FerrisGameConstants.packetStepPerTick * speedMult;

    return (
      targetCol: targetCol,
      targetRow: targetRow,
      destTile: destTile,
      linkSynergy: linkSynergy,
      nextProgress: nextProgress,
    );
  }

  static ({
    int tokensDelta,
    int sparksDelta,
    int xpDelta,
    int refinedDelta,
    double happinessDelta,
    String? eventMessage,
  }) _evaluateCoreNestDelivery(
    FerrisGameState state,
    PacketEntity packet,
    ReefLinkSynergy? linkSynergy,
  ) {
    if (packet.isBug) {
      return (
        tokensDelta: 0,
        sparksDelta: 0,
        xpDelta: 0,
        refinedDelta: 0,
        happinessDelta: -FerrisGameConstants.bugHappinessPenalty,
        eventMessage:
            'Hazard infested Cove! -${(FerrisGameConstants.bugHappinessPenalty * 100).round()}% Happiness!',
      );
    }
    final double deliverySynergy = linkSynergy?.bonusMultiplier ?? 1.0;
    final double combinedMult =
        (packet.valueMultiplier * deliverySynergy).clamp(1.0, 96.0);
    final double coveResearchMult = ReefResearchCatalog.coveDeliveryMultiplier(
      state.researchRank(ReefResearchPerk.coveDeliveryBonus),
    );
    final double foundryFactor =
        0.5 + 0.5 * state.effectiveFoundryMultiplier.clamp(1.0, 6.0);
    final int payout =
        (6.0 * math.pow(combinedMult, 0.42) * foundryFactor * coveResearchMult)
            .round()
            .clamp(6, 120);
    final int sparksDelta =
        (packet.valueMultiplier >= 6.0 && state.totalTokensRefined % 4 == 0)
            ? 1
            : 0;
    const int xpDelta = 3;
    return (
      tokensDelta: payout,
      sparksDelta: sparksDelta,
      xpDelta: xpDelta,
      refinedDelta: 1,
      happinessDelta: 0.035,
      eventMessage: null,
    );
  }

  /// End-of-run payout result containing Shells (computeTokens), milestone Sparks,
  /// and newly achieved wave milestones.
  static const List<int> arcadeWaveMilestones =
      FerrisArcadeSimulator.arcadeWaveMilestones;
  static const int sparksPerWaveMilestone =
      FerrisArcadeSimulator.sparksPerWaveMilestone;
  static const double asymptoticTimeScaleSec =
      FerrisArcadeSimulator.asymptoticTimeScaleSec;
  static const double asymptoticScoreScale =
      FerrisArcadeSimulator.asymptoticScoreScale;
  static const double asymptoticWaveScale =
      FerrisArcadeSimulator.asymptoticWaveScale;
  static const double maxSpeedScaleBoost =
      FerrisArcadeSimulator.maxSpeedScaleBoost;

  /// Resolves wave archetype by cycling endlessly through all known archetypes.
  static TidepoolWaveArchetype resolveWaveArchetype(int waveNumber) =>
      FerrisArcadeSimulator.resolveWaveArchetype(waveNumber);

  /// Calculates asymptotic difficulty progression in [0.0, 1.0).
  static double calculateAsymptoticIntensity({
    required double elapsedSec,
    required int score,
    required int waveNumber,
  }) =>
      FerrisArcadeSimulator.calculateAsymptoticIntensity(
        elapsedSec: elapsedSec,
        score: score,
        waveNumber: waveNumber,
      );

  /// Calculates falling speed scale asymptotically (no hard clamp at score 408).
  static double calculateSpeedScale({
    required double elapsedSec,
    required int score,
    required int waveNumber,
  }) =>
      FerrisArcadeSimulator.calculateSpeedScale(
        elapsedSec: elapsedSec,
        score: score,
        waveNumber: waveNumber,
      );

  /// Selects spawn kind for a wave, cycling archetypes with rising hazard intensity.
  static FallingOrbKind selectSpawnKindForWave({
    required int id,
    required int waveNumber,
    double asymptoticIntensity = 0.0,
  }) =>
      FerrisArcadeSimulator.selectSpawnKindForWave(
        id: id,
        waveNumber: waveNumber,
        asymptoticIntensity: asymptoticIntensity,
      );

  /// Evaluates end-of-run payout:
  /// - Shells proportional to final score (1 Shell per score point)
  /// - Sparks for first-time wave milestones (5, 10, 15, 20).
  static ArcadeRunPayout calculateArcadePayout({
    required int finalScore,
    required Set<int> achievedMilestones,
  }) =>
      FerrisArcadeSimulator.calculateArcadePayout(
        finalScore: finalScore,
        achievedMilestones: achievedMilestones,
      );

  /// Unified step function for the Tidepool Shell Catcher simulation.
  /// Delegates directly to [FerrisArcadeSimulator.simulateArcadeCatchStep].
  static const simulateArcadeCatchStep =
      FerrisArcadeSimulator.simulateArcadeCatchStep;

  /// Backward-compatible alias for [simulateArcadeCatchStep].
  static const stepTokenCatcher = FerrisArcadeSimulator.stepTokenCatcher;

  /// Returns true if `(col, row)` has an orthogonal neighbor of `target` kind.
  static bool hasNeighborOfKind(
    List<ReefTile> grid,
    int col,
    int row,
    ReefNodeKind target,
  ) =>
      FerrisReefSynergies.hasNeighborOfKind(grid, col, row, target);
}
