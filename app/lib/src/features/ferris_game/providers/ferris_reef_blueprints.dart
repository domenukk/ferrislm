import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';

/// Predefined strategic layout blueprints for the 6x4 Ocean Reef Foundry grid.
abstract final class FerrisReefBlueprints {
  const FerrisReefBlueprints._();

  /// Display title for each blueprint preset inside the Blueprints picker.
  static String blueprintLabel(FoundryBlueprintPreset preset) =>
      switch (preset) {
        FoundryBlueprintPreset.starterPipeline => 'Starter Line',
        FoundryBlueprintPreset.quantizerLoop => 'Twin Refiner',
        FoundryBlueprintPreset.moeTurretFortress => 'Fortress Ring',
      };

  /// Concise 1-line summary for each blueprint preset.
  static String blueprintSummary(FoundryBlueprintPreset preset) =>
      switch (preset) {
        FoundryBlueprintPreset.starterPipeline =>
          'Clean Clam → Coral → Ferris Cove starter with an open expansion gap',
        FoundryBlueprintPreset.quantizerLoop =>
          'Dual parallel Coral & Eddy channels boosted by a central Geyser',
        FoundryBlueprintPreset.moeTurretFortress =>
          'Anemone defense ring with Prism, Geyser & Tide Gate express lanes',
      };

  /// Builds a 6x4 Reef Foundry grid for a strategic blueprint preset.
  static List<ReefTile> buildBlueprintGrid(FoundryBlueprintPreset preset) {
    final tiles = List<ReefTile>.generate(
      FerrisGameConstants.gridCols * FerrisGameConstants.gridRows,
      (index) {
        final col = index % FerrisGameConstants.gridCols;
        final row = index ~/ FerrisGameConstants.gridCols;
        if (col == FerrisGameConstants.coreNestCol &&
            row == FerrisGameConstants.coreNestRow) {
          return ReefTile(
            col: col,
            row: row,
            kind: ReefNodeKind.coreNest,
            direction: GridDirection.west,
          );
        }
        return ReefTile(col: col, row: row);
      },
      growable: false,
    );

    switch (preset) {
      case FoundryBlueprintPreset.starterPipeline:
        _applyStarterPipeline(tiles);
      case FoundryBlueprintPreset.quantizerLoop:
        _applyQuantizerLoop(tiles);
      case FoundryBlueprintPreset.moeTurretFortress:
        _applyFortressRing(tiles);
    }

    return tiles;
  }

  static void _setCell(
    List<ReefTile> tiles,
    int col,
    int row,
    ReefNodeKind kind, [
    GridDirection dir = GridDirection.east,
    int level = 1,
  ]) {
    final idx = row * FerrisGameConstants.gridCols + col;
    tiles[idx] = ReefTile(
      col: col,
      row: row,
      kind: kind,
      direction: dir,
      level: level,
    );
  }

  /// Clean minimal starter lagoon:
  /// - Top live example (3 tiles): Clam (3,0) -> Coral (4,0) -> Ferris Cove (5,0)
  /// - 1-tile onboarding puzzle right below: Clam (2,1) ... [open (3,1)] ... Coral (4,1) -> (4,0)
  static void _applyStarterPipeline(List<ReefTile> tiles) {
    _setCell(tiles, 3, 0, ReefNodeKind.harvester, GridDirection.east);
    _setCell(tiles, 4, 0, ReefNodeKind.quantizer, GridDirection.east);
    _setCell(tiles, 2, 1, ReefNodeKind.harvester, GridDirection.east);
    _setCell(tiles, 4, 1, ReefNodeKind.quantizer, GridDirection.north);
  }

  /// Twin Refiner: two parallel Coral & Geyser lanes feeding Ferris Cove.
  static void _applyQuantizerLoop(List<ReefTile> tiles) {
    // Row 0: Upper Surge Channel -> (5,0) Ferris Cove
    _setCell(tiles, 0, 0, ReefNodeKind.harvester, GridDirection.east, 2);
    _setCell(tiles, 1, 0, ReefNodeKind.quantizer, GridDirection.east, 2);
    _setCell(tiles, 2, 0, ReefNodeKind.splitter, GridDirection.east, 2);
    _setCell(tiles, 3, 0, ReefNodeKind.capacitor, GridDirection.east, 2);
    _setCell(tiles, 4, 0, ReefNodeKind.quantizer, GridDirection.east, 2);
    // Row 1: Central Twin Channel -> (5,1) -> (5,0) Ferris Cove
    _setCell(tiles, 0, 1, ReefNodeKind.harvester, GridDirection.east, 2);
    _setCell(tiles, 1, 1, ReefNodeKind.turret, GridDirection.east);
    _setCell(tiles, 2, 1, ReefNodeKind.quantizer, GridDirection.east, 2);
    _setCell(tiles, 3, 1, ReefNodeKind.splitter, GridDirection.east, 2);
    _setCell(tiles, 4, 1, ReefNodeKind.capacitor, GridDirection.east, 2);
    _setCell(tiles, 5, 1, ReefNodeKind.conveyor, GridDirection.north);
    // Row 2: Southern Tributary -> (5,2) -> (5,1) -> (5,0) Ferris Cove
    _setCell(tiles, 1, 2, ReefNodeKind.harvester, GridDirection.east);
    _setCell(tiles, 2, 2, ReefNodeKind.quantizer, GridDirection.east, 2);
    _setCell(tiles, 3, 2, ReefNodeKind.turret, GridDirection.east);
    _setCell(tiles, 4, 2, ReefNodeKind.quantizer, GridDirection.east, 2);
    _setCell(tiles, 5, 2, ReefNodeKind.conveyor, GridDirection.north);
  }

  /// Fortress Ring: Anemone defense perimeter with Prism & Tide Gate channels.
  static void _applyFortressRing(List<ReefTile> tiles) {
    // Row 0: Upper Tide Gate & Prism Channel -> (4,0) -> (5,0) Ferris Cove
    _setCell(tiles, 0, 0, ReefNodeKind.harvester, GridDirection.east, 2);
    _setCell(tiles, 1, 0, ReefNodeKind.quantizer, GridDirection.east, 2);
    _setCell(tiles, 2, 0, ReefNodeKind.moeRouter, GridDirection.east, 2);
    _setCell(tiles, 3, 0, ReefNodeKind.prism, GridDirection.east, 2);
    _setCell(tiles, 4, 0, ReefNodeKind.capacitor, GridDirection.east, 2);
    // Row 1: Central Clone & Synthesis Channel -> (5,1) -> (5,0) Ferris Cove
    _setCell(tiles, 0, 1, ReefNodeKind.harvester, GridDirection.east, 2);
    _setCell(tiles, 1, 1, ReefNodeKind.splitter, GridDirection.east, 2);
    _setCell(tiles, 2, 1, ReefNodeKind.quantizer, GridDirection.east, 2);
    _setCell(tiles, 3, 1, ReefNodeKind.moeRouter, GridDirection.east, 2);
    _setCell(tiles, 4, 1, ReefNodeKind.prism, GridDirection.east, 2);
    _setCell(tiles, 5, 1, ReefNodeKind.conveyor, GridDirection.north);
    // Row 2: Southern Anemone Defense & Prism Channel -> (5,2) -> (5,1) -> (5,0) Ferris Cove
    _setCell(tiles, 0, 2, ReefNodeKind.harvester, GridDirection.east, 2);
    _setCell(tiles, 1, 2, ReefNodeKind.turret, GridDirection.east, 2);
    _setCell(tiles, 2, 2, ReefNodeKind.conveyor, GridDirection.east);
    _setCell(tiles, 3, 2, ReefNodeKind.quantizer, GridDirection.east, 2);
    _setCell(tiles, 4, 2, ReefNodeKind.turret, GridDirection.east, 2);
    _setCell(tiles, 5, 2, ReefNodeKind.prism, GridDirection.north, 2);
    // Row 3: Deep Trench Feeder -> merges North into Row 2
    _setCell(tiles, 2, 3, ReefNodeKind.harvester, GridDirection.east, 2);
    _setCell(tiles, 3, 3, ReefNodeKind.quantizer, GridDirection.east, 2);
    _setCell(tiles, 4, 3, ReefNodeKind.capacitor, GridDirection.north, 2);
  }
}
