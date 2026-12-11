import 'package:flutter/foundation.dart';

import '../../../core/utils/safe_json.dart';
import '../constants/ferris_game_constants.dart';
import 'ferris_game_enums.dart';

export '../../../core/utils/safe_json.dart';

/// Single Source of Truth for which reef station kinds support level upgrades.
/// Excludes empty slots, Currents (`conveyor`), and Ferris Cove (`coreNest`).
extension ReefNodeUpgradeSupport on ReefNodeKind {
  bool get isUpgradeableStation =>
      isBuildablePaletteItem && this != ReefNodeKind.conveyor;
}

/// Guarantees a normalized 24-tile (`6×4`) Reef Foundry grid with canonical
/// `(col, row)` coordinates, clamped levels/charges, and Ferris Cove (`coreNest`)
/// anchored at `(coreNestCol, coreNestRow)`.
List<ReefTile> ensureFullReefGrid(List<ReefTile> grid) {
  const int expectedLen =
      FerrisGameConstants.gridCols * FerrisGameConstants.gridRows;
  const int coveIdx =
      FerrisGameConstants.coreNestRow * FerrisGameConstants.gridCols +
          FerrisGameConstants.coreNestCol;
  if (grid.length == expectedLen) {
    bool isNormalized = grid[coveIdx].kind == ReefNodeKind.coreNest;
    for (int idx = 0; idx < expectedLen && isNormalized; idx++) {
      final int col = idx % FerrisGameConstants.gridCols;
      final int row = idx ~/ FerrisGameConstants.gridCols;
      final ReefTile t = grid[idx];
      if (t.col != col ||
          t.row != row ||
          t.level < 1 ||
          t.level > FerrisGameConstants.maxStationLevel ||
          !t.charge.isFinite ||
          t.charge < 0.0 ||
          t.charge > 1.0) {
        isNormalized = false;
      }
    }
    if (isNormalized) {
      return grid;
    }
  }
  return List<ReefTile>.generate(expectedLen, (int idx) {
    final int col = idx % FerrisGameConstants.gridCols;
    final int row = idx ~/ FerrisGameConstants.gridCols;
    if (col == FerrisGameConstants.coreNestCol &&
        row == FerrisGameConstants.coreNestRow) {
      return const ReefTile(
        col: FerrisGameConstants.coreNestCol,
        row: FerrisGameConstants.coreNestRow,
        kind: ReefNodeKind.coreNest,
        direction: GridDirection.west,
      );
    }
    if (idx < grid.length) {
      final ReefTile existing = grid[idx];
      return ReefTile(
        col: col,
        row: row,
        kind: existing.kind,
        direction: existing.direction,
        level: existing.level.clamp(1, FerrisGameConstants.maxStationLevel),
        charge:
            existing.charge.isFinite ? existing.charge.clamp(0.0, 1.0) : 0.0,
      );
    }
    return ReefTile(col: col, row: row);
  }, growable: false);
}

/// Immutable state of a single cell in the 6x4 Ocean Reef Foundry grid.
@immutable
class ReefTile {
  static const String jsonKeyCol = 'col';
  static const String jsonKeyRow = 'row';
  static const String jsonKeyKind = 'kind';
  static const String jsonKeyDir = 'dir';
  static const String jsonKeyLevel = 'level';
  static const String jsonKeyCharge = 'charge';

  final int col;
  final int row;
  final ReefNodeKind kind;
  final GridDirection direction;
  final int level;
  final double charge;

  const ReefTile({
    required this.col,
    required this.row,
    this.kind = ReefNodeKind.empty,
    this.direction = GridDirection.east,
    this.level = 1,
    this.charge = 0.0,
  });

  ReefTile copyWith({
    ReefNodeKind? kind,
    GridDirection? direction,
    int? level,
    double? charge,
  }) {
    return ReefTile(
      col: col,
      row: row,
      kind: kind ?? this.kind,
      direction: direction ?? this.direction,
      level: level ?? this.level,
      charge: charge ?? this.charge,
    );
  }

  Map<String, Object?> toJson() => <String, Object?>{
        jsonKeyCol: col,
        jsonKeyRow: row,
        jsonKeyKind: kind.wireName,
        jsonKeyDir: direction.wireName,
        jsonKeyLevel: level,
        jsonKeyCharge: charge,
      };

  factory ReefTile.fromJson(Map<String, Object?> json) {
    return ReefTile(
      col: safeJsonInt(
        json[jsonKeyCol],
        0,
        min: 0,
        max: FerrisGameConstants.gridCols - 1,
      ),
      row: safeJsonInt(
        json[jsonKeyRow],
        0,
        min: 0,
        max: FerrisGameConstants.gridRows - 1,
      ),
      kind: ReefNodeKind.fromWireName(safeJsonString(json[jsonKeyKind])),
      direction: GridDirection.fromWireName(safeJsonString(json[jsonKeyDir])),
      level: safeJsonInt(
        json[jsonKeyLevel],
        1,
        min: 1,
        max: FerrisGameConstants.maxStationLevel,
      ),
      charge: safeJsonDouble(json[jsonKeyCharge], 0.0, min: 0.0, max: 1.0),
    );
  }
}

/// Moving pearl or sea urchin hazard on the 6x4 Reef Foundry board.
@immutable
class PacketEntity {
  static const String jsonKeyId = 'id';
  static const String jsonKeyCol = 'col';
  static const String jsonKeyRow = 'row';
  static const String jsonKeyProgress = 'progress';
  static const String jsonKeyValueMultiplier = 'valueMultiplier';
  static const String jsonKeyIsBug = 'isBug';
  static const String jsonKeyColorIndex = 'colorIndex';
  static const String jsonKeyVisitedMask = 'visitedMask';
  static const String jsonKeyStalledTicks = 'stalledTicks';
  static const String jsonKeyDirectionOverride = 'directionOverride';

  /// 24-bit bitmask ceiling covering all 6×4 Reef Foundry grid cells.
  static const int maxVisitedMask =
      (1 << (FerrisGameConstants.gridCols * FerrisGameConstants.gridRows)) - 1;

  final int id;
  final int col;
  final int row;
  final double progress;
  final double valueMultiplier;
  final bool isBug;
  final int colorIndex;

  /// 24-bit bitmask of grid tiles that have already refined/cloned this pearl.
  final int visitedMask;

  /// Consecutive ticks this packet has been stalled at a dead-end tile.
  final int stalledTicks;

  /// Explicit travel direction used by Tide Run projections (e.g. Tide Gate clones).
  final GridDirection? directionOverride;

  const PacketEntity({
    required this.id,
    required this.col,
    required this.row,
    this.progress = 0.0,
    this.valueMultiplier = 1.0,
    this.isBug = false,
    this.colorIndex = 0,
    this.visitedMask = 0,
    this.stalledTicks = 0,
    this.directionOverride,
  });

  /// Returns the single-bit mask for `(col, row)`, or `0` if out of bounds.
  static int tileBit(int col, int row) {
    if (col < 0 ||
        col >= FerrisGameConstants.gridCols ||
        row < 0 ||
        row >= FerrisGameConstants.gridRows) {
      return 0;
    }
    return 1 << (row * FerrisGameConstants.gridCols + col);
  }

  bool hasVisitedTile(int col, int row) =>
      (visitedMask & tileBit(col, row)) != 0;

  int withVisitedTile(int col, int row) =>
      (visitedMask | tileBit(col, row)) & maxVisitedMask;

  PacketEntity copyWith({
    int? col,
    int? row,
    double? progress,
    double? valueMultiplier,
    bool? isBug,
    int? colorIndex,
    int? visitedMask,
    int? stalledTicks,
    GridDirection? directionOverride,
  }) {
    return PacketEntity(
      id: id,
      col: col ?? this.col,
      row: row ?? this.row,
      progress: progress ?? this.progress,
      valueMultiplier: valueMultiplier ?? this.valueMultiplier,
      isBug: isBug ?? this.isBug,
      colorIndex: colorIndex ?? this.colorIndex,
      visitedMask: visitedMask ?? this.visitedMask,
      stalledTicks: stalledTicks ?? this.stalledTicks,
      directionOverride: directionOverride ?? this.directionOverride,
    );
  }

  Map<String, Object?> toJson() => <String, Object?>{
        jsonKeyId: id,
        jsonKeyCol: col,
        jsonKeyRow: row,
        jsonKeyProgress: progress,
        jsonKeyValueMultiplier: valueMultiplier,
        jsonKeyIsBug: isBug,
        jsonKeyColorIndex: colorIndex,
        if (visitedMask != 0) jsonKeyVisitedMask: visitedMask & maxVisitedMask,
        if (stalledTicks != 0) jsonKeyStalledTicks: stalledTicks,
        if (directionOverride != null)
          jsonKeyDirectionOverride: directionOverride!.wireName,
      };

  factory PacketEntity.fromJson(Map<String, Object?> json) {
    final String? rawDir = safeJsonString(json[jsonKeyDirectionOverride]);
    return PacketEntity(
      id: safeJsonInt(json[jsonKeyId], 0, min: 0, max: 1000000000),
      col: safeJsonInt(
        json[jsonKeyCol],
        0,
        min: 0,
        max: FerrisGameConstants.gridCols - 1,
      ),
      row: safeJsonInt(
        json[jsonKeyRow],
        0,
        min: 0,
        max: FerrisGameConstants.gridRows - 1,
      ),
      progress: safeJsonDouble(json[jsonKeyProgress], 0.0, min: 0.0, max: 1.0),
      valueMultiplier: safeJsonDouble(
        json[jsonKeyValueMultiplier],
        1.0,
        min: 0.1,
        max: 64.0,
      ),
      isBug: safeJsonBool(json[jsonKeyIsBug], false),
      colorIndex: safeJsonInt(json[jsonKeyColorIndex], 0, min: 0, max: 7),
      visitedMask: safeJsonInt(
        json[jsonKeyVisitedMask],
        0,
        min: 0,
        max: maxVisitedMask,
      ),
      stalledTicks: safeJsonInt(json[jsonKeyStalledTicks], 0, min: 0, max: 999),
      directionOverride:
          rawDir != null ? GridDirection.fromWireName(rawDir) : null,
    );
  }
}
