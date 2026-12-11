part of 'ferris_reef_simulator.dart';

({
  int nextPacketId,
  int tokensDelta,
  int sparksDelta,
  int xpDelta,
  int refinedDelta,
  double happinessDelta,
  String? eventMessage,
}) _spawnMoeRouterClones({
  required FerrisGameState state,
  required List<ReefTile> nextGrid,
  required List<PacketEntity> nextPackets,
  required ReefTile destTile,
  required int targetCol,
  required int targetRow,
  required double nextMult,
  required int visitedMask,
  required ReefLinkSynergy? linkSynergy,
  required int initialPacketId,
}) {
  int nextPacketId = initialPacketId;
  int tokensDelta = 0;
  int sparksDelta = 0;
  int xpDelta = 0;
  int refinedDelta = 0;
  double happinessDelta = 0.0;
  String? eventMessage;

  final GridDirection branchDir =
      FerrisReefSimulator.resolveSecondaryBranchDirection(
            nextGrid,
            targetCol,
            targetRow,
            destTile.direction,
          ) ??
          destTile.direction.rotatedClockwise;
  final int cloneCol =
      (targetCol + branchDir.dx).clamp(0, FerrisGameConstants.gridCols - 1);
  final int cloneRow =
      (targetRow + branchDir.dy).clamp(0, FerrisGameConstants.gridRows - 1);
  final ReefTile cloneDest =
      nextGrid[cloneRow * FerrisGameConstants.gridCols + cloneCol];
  if ((cloneCol != targetCol || cloneRow != targetRow) &&
      cloneDest.kind != ReefNodeKind.empty) {
    final PacketEntity clonePacket = PacketEntity(
      id: nextPacketId++,
      col: cloneCol,
      row: cloneRow,
      progress: 0.25,
      valueMultiplier: nextMult,
      colorIndex: 2,
      visitedMask: visitedMask,
    );
    if (FerrisReefSimulator._isCoreNestDestination(
      cloneDest,
      cloneCol,
      cloneRow,
    )) {
      final ReefLinkSynergy? coveSynergy =
          FerrisReefSimulator.resolveLinkSynergy(
        destTile.kind,
        cloneDest.kind,
      );
      final delivery = FerrisReefSimulator._evaluateCoreNestDelivery(
        state,
        clonePacket,
        coveSynergy,
      );
      tokensDelta += delivery.tokensDelta;
      sparksDelta += delivery.sparksDelta;
      xpDelta += delivery.xpDelta;
      refinedDelta += delivery.refinedDelta;
      happinessDelta += delivery.happinessDelta;
      eventMessage = delivery.eventMessage ?? eventMessage;
    } else if (nextPackets.length < FerrisGameConstants.maxPacketsOnGrid - 1) {
      nextPackets.add(clonePacket);
    }
    if ((linkSynergy?.triplesClone ?? false) &&
        nextPackets.length < FerrisGameConstants.maxPacketsOnGrid - 1) {
      nextPackets.add(
        PacketEntity(
          id: nextPacketId++,
          col: targetCol,
          row: targetRow,
          progress: 0.35,
          valueMultiplier: (nextMult * 1.25).clamp(1.0, 64.0),
          colorIndex: 4,
          visitedMask: visitedMask,
        ),
      );
    }
  }
  return (
    nextPacketId: nextPacketId,
    tokensDelta: tokensDelta,
    sparksDelta: sparksDelta,
    xpDelta: xpDelta,
    refinedDelta: refinedDelta,
    happinessDelta: happinessDelta,
    eventMessage: eventMessage,
  );
}

({int nextPacketId, int nextOverclock, int sparksDelta})
    _stepHarvestersAndCapacitors({
  required FerrisGameState state,
  required List<ReefTile> nextGrid,
  required List<PacketEntity> nextPackets,
  required int nextTick,
  required int initialPacketId,
  required int initialOverclock,
}) {
  int nextPacketId = initialPacketId;
  int nextOverclock = initialOverclock;
  int sparksDelta = 0;

  const int maxLocalPacketsPerHarvester = 3;
  for (int i = 0; i < nextGrid.length; i++) {
    final tile = nextGrid[i];
    if (tile.kind == ReefNodeKind.harvester) {
      final int cadence = math.max(3, 5 - tile.level);
      final int outC = tile.col + tile.direction.dx;
      final int outR = tile.row + tile.direction.dy;
      final bool isDeadEndHarvester = outC < 0 ||
          outC >= FerrisGameConstants.gridCols ||
          outR < 0 ||
          outR >= FerrisGameConstants.gridRows ||
          nextGrid[outR * FerrisGameConstants.gridCols + outC].kind ==
              ReefNodeKind.empty;
      final int localCap = isDeadEndHarvester
          ? FerrisReefSimulator.maxStalledPacketsPerTile
          : maxLocalPacketsPerHarvester;
      final int localBuffered = nextPackets
          .where((p) => !p.isBug && p.col == tile.col && p.row == tile.row)
          .length;
      if (nextTick % cadence == 0 &&
          localBuffered < localCap &&
          nextPackets.length < FerrisGameConstants.maxPacketsOnGrid) {
        nextPackets.add(
          PacketEntity(
            id: nextPacketId++,
            col: tile.col,
            row: tile.row,
            progress: 0.1,
            valueMultiplier: 1.0 + 0.35 * (tile.level - 1),
            colorIndex: (tile.col + tile.row + nextTick) % 8,
            visitedMask: PacketEntity.tileBit(tile.col, tile.row),
          ),
        );
      }
    } else if (tile.kind == ReefNodeKind.capacitor) {
      final double nextCharge =
          (tile.charge + 0.12 * tile.level).clamp(0.0, 1.0);
      if (nextCharge >= 1.0 &&
          state.enabledAutoRules.contains(AutoPilotRuleKind.autoOverclock)) {
        nextGrid[i] = tile.copyWith(charge: 0.0);
        nextOverclock = math.max(nextOverclock, 12);
      } else {
        nextGrid[i] = tile.copyWith(charge: nextCharge);
      }
    }
  }
  return (
    nextPacketId: nextPacketId,
    nextOverclock: nextOverclock,
    sparksDelta: sparksDelta,
  );
}

({int tokensDelta, int xpDelta, String? eventMessage}) _tryAutoUpgradeNode({
  required FerrisGameState state,
  required List<ReefTile> nextGrid,
  required int nextTick,
  required int currentTokensEarned,
}) {
  if (nextTick % 8 != 0 ||
      !state.enabledAutoRules.contains(AutoPilotRuleKind.autoUpgradeNodes) ||
      (state.computeTokens + currentTokensEarned) < 90) {
    return (tokensDelta: 0, xpDelta: 0, eventMessage: null);
  }

  int candidateIdx = -1;
  int lowestLv = 99;
  for (int i = 0; i < nextGrid.length; i++) {
    final t = nextGrid[i];
    if (t.kind.isUpgradeableStation &&
        t.level < FerrisGameConstants.maxStationLevel &&
        t.level < lowestLv) {
      lowestLv = t.level;
      candidateIdx = i;
    }
  }
  if (candidateIdx == -1) {
    return (tokensDelta: 0, xpDelta: 0, eventMessage: null);
  }

  final target = nextGrid[candidateIdx];
  nextGrid[candidateIdx] = target.copyWith(level: target.level + 1);
  return (
    tokensDelta: -FerrisGameConstants.autoUpgradeBaseCost,
    xpDelta: 12,
    eventMessage:
        'Auto-Grow upgraded ${target.kind.displayName} to Lv.${target.level + 1}',
  );
}

({
  int tokensDelta,
  int sparksDelta,
  int xpDelta,
  int refinedDelta,
  double happinessDelta,
  String? eventMessage,
  int nextPacketId,
}) _processNodeArrival(
  FerrisGameState state,
  List<ReefTile> nextGrid,
  List<PacketEntity> nextPackets,
  PacketEntity packet,
  ReefTile destTile,
  int targetCol,
  int targetRow,
  ReefLinkSynergy? linkSynergy,
  int initialPacketId,
) {
  final bool alreadyVisited = packet.hasVisitedTile(targetCol, targetRow);
  final int nextVisitedMask = packet.withVisitedTile(targetCol, targetRow);
  double nextMult = alreadyVisited
      ? packet.valueMultiplier
      : packet.valueMultiplier * (linkSynergy?.bonusMultiplier ?? 1.0);
  int nextColor = packet.colorIndex;
  int tokensDelta = 0;
  int sparksDelta = 0;
  int xpDelta = 0;
  int refinedDelta = 0;
  double happinessDelta = 0.0;
  String? eventMessage;
  int nextPacketId = initialPacketId;

  if (!packet.isBug && !alreadyVisited) {
    final bool hasDistrictTwin = FerrisReefSimulator.hasNeighborOfKind(
      nextGrid,
      targetCol,
      targetRow,
      destTile.kind,
    );
    final double districtBonus = hasDistrictTwin ? 1.20 : 1.0;

    if (destTile.kind == ReefNodeKind.quantizer) {
      final double forgeFactor = (FerrisGameConstants.quantizerMultiplierBase +
              (destTile.level - 1) *
                  FerrisGameConstants.quantizerMultiplierPerLevel) *
          districtBonus;
      nextMult = (nextMult * forgeFactor).clamp(1.0, 64.0);
      nextColor = (nextColor + 2) % 8;
    } else if (destTile.kind == ReefNodeKind.splitter) {
      final double splitterFactor = FerrisGameConstants.splitterAdjacentBoost +
          (destTile.level - 1) * FerrisReefSimulator.splitterMultiplierPerLevel;
      nextMult = (nextMult * splitterFactor).clamp(1.0, 64.0);
    } else if (destTile.kind == ReefNodeKind.prism) {
      final double prismFactor = (FerrisGameConstants.prismMultiplierBase +
              (destTile.level - 1) *
                  FerrisGameConstants.prismMultiplierPerLevel) *
          districtBonus;
      if (packet.valueMultiplier >= 4.0 && packet.id % 3 == 0) {
        sparksDelta += 1;
        xpDelta += 4;
      }
      nextMult = (nextMult * prismFactor).clamp(1.0, 64.0);
      nextColor = 4;
    } else if (destTile.kind == ReefNodeKind.turret && destTile.level > 1) {
      final double turretPolish = 1.0 +
          (destTile.level - 1) *
              FerrisReefSimulator.turretPassMultiplierPerLevel;
      nextMult = (nextMult * turretPolish).clamp(1.0, 64.0);
    } else if (destTile.kind == ReefNodeKind.moeRouter) {
      final double routerFactor = FerrisGameConstants.moeRouterMultiplierBase +
          (destTile.level - 1) *
              FerrisReefSimulator.moeRouterMultiplierPerLevel;
      nextMult = (nextMult * routerFactor).clamp(1.0, 64.0);
      nextColor = 1;
      final cloneStep = _spawnMoeRouterClones(
        state: state,
        nextGrid: nextGrid,
        nextPackets: nextPackets,
        destTile: destTile,
        targetCol: targetCol,
        targetRow: targetRow,
        nextMult: nextMult,
        visitedMask: nextVisitedMask,
        linkSynergy: linkSynergy,
        initialPacketId: nextPacketId,
      );
      nextPacketId = cloneStep.nextPacketId;
      tokensDelta += cloneStep.tokensDelta;
      sparksDelta += cloneStep.sparksDelta;
      xpDelta += cloneStep.xpDelta;
      refinedDelta += cloneStep.refinedDelta;
      happinessDelta += cloneStep.happinessDelta;
      eventMessage = cloneStep.eventMessage ?? eventMessage;
    }
  }

  nextPackets.add(
    packet.copyWith(
      col: targetCol,
      row: targetRow,
      progress: 0.0,
      valueMultiplier: nextMult.clamp(1.0, 64.0),
      colorIndex: nextColor,
      visitedMask: nextVisitedMask,
      stalledTicks: 0,
    ),
  );
  return (
    tokensDelta: tokensDelta,
    sparksDelta: sparksDelta,
    xpDelta: xpDelta,
    refinedDelta: refinedDelta,
    happinessDelta: happinessDelta,
    eventMessage: eventMessage,
    nextPacketId: nextPacketId,
  );
}
