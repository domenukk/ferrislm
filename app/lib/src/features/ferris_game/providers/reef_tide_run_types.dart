part of 'reef_tide_run.dart';

/// Centralized constants for the Reef Foundry "Tide Runs" engine (`L156.B.1`).
abstract final class TideRunConstants {
  const TideRunConstants._();

  static const int defaultTicksPerWeek = 200;
  static const double defaultSecondsPerTick = 0.15;
  static const int initialStreamCount = 12;
  static const int streamsPerDraftCard = 5;
  static const int baseStationCapacity = 4;
  static const double maxOverflowSeconds = 15.0;
  static const double overflowDrainRate = 1.0;
  static const int packetDeliveryScore = 10;
  static const int baseClamProductionIntervalTicks = 30;
  static const int baseClamSpawnIntervalTicks = 120;
  static const int minClamSpawnIntervalTicks = 40;
  static const int clamSpawnIntervalReductionPerWeek = 15;
  static const int startingClamsCount = 2;
  static const int draftOptionsCount = 3;
  static const int urchinFirstWeek = 2;
  static const int baseUrchinWaveIntervalTicks = 85;
  static const int minUrchinWaveIntervalTicks = 55;
  static const int urchinWaveReductionPerWeek = 6;
  static const int urchinTelegraphLeadTicks = 18;
  static const int urchinZapBonusScore = 15;
  static const int urchinManualZapScore = 5;
  static const int urchinCoveStingPenalty = 5;
  static const int dredgeClearBonusScore = 15;
}

/// Lifecycle outcome of an active or terminated Tide Run.
enum TideRunOutcome {
  inProgress,
  pausedForDraft,
  flooded,
  completed,
}

/// Weekly 1-of-3 draft cards for expanding the Reef Foundry network (`L156.B.2`).
enum DraftCardKind {
  streams(
    id: 'streams',
    displayName: '+5 Currents',
    shortTag: '+5 FLOW',
    effectBadge: '+5 Currents',
    description: 'Add +5 current segments to your routing budget.',
    nodeKind: ReefNodeKind.conveyor,
    bonusQuantity: TideRunConstants.streamsPerDraftCard,
  ),
  coral(
    id: 'coral',
    displayName: 'Sun Coral',
    shortTag: 'CORAL',
    effectBadge: 'Coral ×2.5',
    description: 'Place a Sun Coral that multiplies passing pearl value.',
    nodeKind: ReefNodeKind.quantizer,
    bonusQuantity: 1,
  ),
  fork(
    id: 'fork',
    displayName: 'Eddy Splitter',
    shortTag: 'EDDY',
    effectBadge: 'Eddy Split',
    description:
        'Place an Eddy that alternates currents and boosts flow speed.',
    nodeKind: ReefNodeKind.splitter,
    bonusQuantity: 1,
  ),
  guard(
    id: 'guard',
    displayName: 'Sea Anemone',
    shortTag: 'ANEMONE',
    effectBadge: 'Anemone 3×3',
    description:
        'Place an Anemone that zaps Sea Urchins in 3×3 range into bonus pearls.',
    nodeKind: ReefNodeKind.turret,
    bonusQuantity: 1,
  ),
  geyser(
    id: 'geyser',
    displayName: 'Thermal Geyser',
    shortTag: 'GEYSER',
    effectBadge: 'Geyser ×1.6',
    description:
        'Place a Geyser (×1.6) that speeds up adjacent currents by +30%.',
    nodeKind: ReefNodeKind.capacitor,
    bonusQuantity: 1,
  ),
  prism(
    id: 'prism',
    displayName: 'Sea Prism',
    shortTag: 'PRISM',
    effectBadge: 'Prism ×3.2',
    description: 'Place a Sea Prism for high-value crystal pearl synthesis.',
    nodeKind: ReefNodeKind.prism,
    bonusQuantity: 1,
  ),
  moe(
    id: 'moe',
    displayName: 'Tide Gate',
    shortTag: 'GATE',
    effectBadge: 'Tide Gate 2×',
    description: 'Place a Tide Gate that boosts and clones parallel pearls.',
    nodeKind: ReefNodeKind.moeRouter,
    bonusQuantity: 1,
  ),
  upgrade(
    id: 'upgrade',
    displayName: 'Station Upgrade',
    shortTag: 'UPGRADE',
    effectBadge: 'Upgrade +1',
    description:
        'Upgrade an existing station level to expand its queue capacity.',
    nodeKind: null,
    bonusQuantity: 1,
  ),
  dredge(
    id: 'dredge',
    displayName: 'Reef Dredge',
    shortTag: 'DREDGE',
    effectBadge: 'Dredge Rock',
    description:
        'Clear a coral boulder, sweep a Sea Urchin, or flush a jammed station.',
    nodeKind: null,
    bonusQuantity: 1,
  );

  final String id;
  final String displayName;
  final String shortTag;
  final String effectBadge;
  final String description;
  final ReefNodeKind? nodeKind;
  final int bonusQuantity;

  const DraftCardKind({
    required this.id,
    required this.displayName,
    required this.shortTag,
    required this.effectBadge,
    required this.description,
    required this.nodeKind,
    required this.bonusQuantity,
  });
}

/// Prescribed topography and environmental conditions for Tide Runs (`L156.B.4`).
enum TideMapLayout {
  openLagoon(
    id: 'open_lagoon',
    displayName: 'Open Lagoon',
    description: 'Calm, barrier-free waters. High starting flow.',
    requiredTotalStars: 0,
    rockObstacles: <math.Point<int>>[],
    hotTileMultiplier: 1.0,
  ),
  kelpMaze(
    id: 'kelp_maze',
    displayName: 'Kelp Maze',
    description: 'Submerged granite rocks obstruct direct channels.',
    requiredTotalStars: 3,
    rockObstacles: <math.Point<int>>[
      math.Point<int>(2, 1),
      math.Point<int>(2, 2),
      math.Point<int>(4, 2),
    ],
    hotTileMultiplier: 1.0,
  ),
  ventRidge(
    id: 'vent_ridge',
    displayName: 'Vent Ridge',
    description:
        'Geothermal vents double value but speed up pressure build-up.',
    requiredTotalStars: 6,
    rockObstacles: <math.Point<int>>[
      math.Point<int>(1, 1),
      math.Point<int>(4, 1),
    ],
    hotTileMultiplier: 2.0,
  );

  final String id;
  final String displayName;
  final String description;
  final int requiredTotalStars;
  final List<math.Point<int>> rockObstacles;
  final double hotTileMultiplier;

  const TideMapLayout({
    required this.id,
    required this.displayName,
    required this.description,
    required this.requiredTotalStars,
    required this.rockObstacles,
    required this.hotTileMultiplier,
  });

  bool isRock(int col, int row) =>
      rockObstacles.any((pt) => pt.x == col && pt.y == row);

  bool isThermalVent(int col, int row) =>
      this == TideMapLayout.ventRidge &&
      (col == 2 || col == 3) &&
      (row == 1 || row == 2);
}

/// End-of-run summary metrics and reward computation (`L156.B.4`).
@immutable
class TideRunResults {
  final int score;
  final int weeksSurvived;
  final int bestScore;
  final int starsEarned;
  final int xpEarned;
  final int sparksEarned;
  final bool isNewBest;
  final TideRunOutcome outcome;
  final int astralBonusSparks;

  const TideRunResults({
    required this.score,
    required this.weeksSurvived,
    required this.bestScore,
    required this.starsEarned,
    required this.xpEarned,
    required this.sparksEarned,
    required this.isNewBest,
    this.outcome = TideRunOutcome.completed,
    this.astralBonusSparks = 0,
  });

  factory TideRunResults.fromRun({
    required TideRunState state,
    required int previousBestScore,
    int astralBonusSparks = 0,
  }) {
    final bool isNewBest = state.score > previousBestScore;
    final int effectiveBest = math.max(state.score, previousBestScore);

    int stars = 0;
    if (state.weeksSurvived >= 2 || state.score >= 50) stars = 1;
    if (state.weeksSurvived >= 4 || state.score >= 150) stars = 2;
    if (state.weeksSurvived >= 6 || state.score >= 300) stars = 3;

    final int xp = (state.score * 1.5).round() + (state.weeksSurvived * 20);
    final int sparks = (state.score ~/ 25) + (stars * 3);

    return TideRunResults(
      score: state.score,
      weeksSurvived: state.weeksSurvived,
      bestScore: effectiveBest,
      starsEarned: stars,
      xpEarned: xp,
      sparksEarned: sparks,
      isNewBest: isNewBest,
      outcome: state.outcome,
      astralBonusSparks: math.max(0, astralBonusSparks),
    );
  }
}

/// Deterministic date-seeded run generator for the Daily Tide challenge (`L156.B.4`).
abstract final class DailyTide {
  const DailyTide._();

  static int seedForDate(DateTime date) =>
      date.year * 10000 + date.month * 100 + date.day;
}

/// Buffer queue and overflow flood timer state for a specific grid station.
@immutable
class StationQueueState {
  final int col;
  final int row;
  final int queueCount;
  final int level;
  final double overflowSeconds;
  final int bonusCapacity;

  const StationQueueState({
    required this.col,
    required this.row,
    this.queueCount = 0,
    this.level = 1,
    this.overflowSeconds = 0.0,
    this.bonusCapacity = 0,
  });

  int get maxCapacity =>
      level * TideRunConstants.baseStationCapacity + bonusCapacity;
  bool get isOverflowing => queueCount > maxCapacity;
  double get overflowRatio =>
      (overflowSeconds / TideRunConstants.maxOverflowSeconds).clamp(0.0, 1.0);
  bool get isFlooded => overflowSeconds >= TideRunConstants.maxOverflowSeconds;

  StationQueueState copyWith({
    int? queueCount,
    int? level,
    double? overflowSeconds,
    int? bonusCapacity,
  }) {
    return StationQueueState(
      col: col,
      row: row,
      queueCount: queueCount ?? this.queueCount,
      level: level ?? this.level,
      overflowSeconds: overflowSeconds ?? this.overflowSeconds,
      bonusCapacity: bonusCapacity ?? this.bonusCapacity,
    );
  }

  Map<String, Object?> toJson() => <String, Object?>{
        'col': col,
        'row': row,
        'queueCount': queueCount,
        'level': level,
        'overflowSeconds': overflowSeconds,
        'bonusCapacity': bonusCapacity,
      };

  factory StationQueueState.fromJson(Map<String, Object?> json) {
    return StationQueueState(
      col: safeJsonInt(
        json['col'],
        0,
        min: 0,
        max: FerrisGameConstants.gridCols - 1,
      ),
      row: safeJsonInt(
        json['row'],
        0,
        min: 0,
        max: FerrisGameConstants.gridRows - 1,
      ),
      queueCount: safeJsonInt(json['queueCount'], 0, min: 0, max: 999),
      level: safeJsonInt(
        json['level'],
        1,
        min: 1,
        max: FerrisGameConstants.maxStationLevel,
      ),
      overflowSeconds: safeJsonDouble(
        json['overflowSeconds'],
        0.0,
        min: 0.0,
        max: TideRunConstants.maxOverflowSeconds,
      ),
      bonusCapacity: safeJsonInt(json['bonusCapacity'], 0, min: 0, max: 99),
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is StationQueueState &&
          runtimeType == other.runtimeType &&
          col == other.col &&
          row == other.row &&
          queueCount == other.queueCount &&
          level == other.level &&
          overflowSeconds == other.overflowSeconds &&
          bonusCapacity == other.bonusCapacity;

  @override
  int get hashCode => Object.hash(
        col,
        row,
        queueCount,
        level,
        overflowSeconds,
        bonusCapacity,
      );
}

/// Dynamic pearl or sea urchin hazard moving along currents during a Tide Run.
@immutable
class TideRunPacket {
  final int id;
  final int col;
  final int row;
  final GridDirection direction;
  final double progress;
  final double value;
  final bool isHazard;

  /// 24-bit bitmask of grid tiles that have already refined/cloned this pearl.
  final int visitedMask;

  const TideRunPacket({
    required this.id,
    required this.col,
    required this.row,
    required this.direction,
    this.progress = 0.0,
    this.value = 1.0,
    this.isHazard = false,
    this.visitedMask = 0,
  });

  bool hasVisitedTile(int c, int r) =>
      (visitedMask & PacketEntity.tileBit(c, r)) != 0;

  int withVisitedTile(int c, int r) =>
      (visitedMask | PacketEntity.tileBit(c, r)) & PacketEntity.maxVisitedMask;

  TideRunPacket copyWith({
    int? col,
    int? row,
    GridDirection? direction,
    double? progress,
    double? value,
    bool? isHazard,
    int? visitedMask,
  }) {
    return TideRunPacket(
      id: id,
      col: col ?? this.col,
      row: row ?? this.row,
      direction: direction ?? this.direction,
      progress: progress ?? this.progress,
      value: value ?? this.value,
      isHazard: isHazard ?? this.isHazard,
      visitedMask: visitedMask ?? this.visitedMask,
    );
  }

  Map<String, Object?> toJson() => <String, Object?>{
        'id': id,
        'col': col,
        'row': row,
        'direction': direction.wireName,
        'progress': progress,
        'value': value,
        if (isHazard) 'isHazard': true,
        if (visitedMask != 0)
          'visitedMask': visitedMask & PacketEntity.maxVisitedMask,
      };

  factory TideRunPacket.fromJson(Map<String, Object?> json) {
    return TideRunPacket(
      id: safeJsonInt(json['id'], 0, min: 0, max: 1000000000),
      col: safeJsonInt(
        json['col'],
        0,
        min: 0,
        max: FerrisGameConstants.gridCols - 1,
      ),
      row: safeJsonInt(
        json['row'],
        0,
        min: 0,
        max: FerrisGameConstants.gridRows - 1,
      ),
      direction: GridDirection.fromWireName(safeJsonString(json['direction'])),
      progress: safeJsonDouble(json['progress'], 0.0, min: 0.0, max: 1.0),
      value: safeJsonDouble(json['value'], 1.0, min: 0.1, max: 1024.0),
      isHazard: safeJsonBool(json['isHazard'], false),
      visitedMask: safeJsonInt(
        json['visitedMask'],
        0,
        min: 0,
        max: PacketEntity.maxVisitedMask,
      ),
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is TideRunPacket &&
          runtimeType == other.runtimeType &&
          id == other.id &&
          col == other.col &&
          row == other.row &&
          direction == other.direction &&
          progress == other.progress &&
          value == other.value &&
          isHazard == other.isHazard &&
          visitedMask == other.visitedMask;

  @override
  int get hashCode => Object.hash(
        id,
        col,
        row,
        direction,
        progress,
        value,
        isHazard,
        visitedMask,
      );
}
