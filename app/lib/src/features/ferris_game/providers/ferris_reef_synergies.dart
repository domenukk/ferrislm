import 'dart:ui';

import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../presentation/ferris_hud_kit.dart';

/// Emergent reef logistics connection synergy when [source] routes directly into [target].
class ReefLinkSynergy {
  final String tag;
  final String summary;
  final double bonusMultiplier;
  final double speedMultiplier;
  final bool triplesClone;

  const ReefLinkSynergy({
    required this.tag,
    required this.summary,
    this.bonusMultiplier = 1.0,
    this.speedMultiplier = 1.0,
    this.triplesClone = false,
  });

  String get title => summary;
  double get multiplier => bonusMultiplier;
  Color get badgeColor => FerrisHudAccents.amber;
}

/// Evaluates node synergies, network statistics, and topology queries for the Reef Foundry.
abstract final class FerrisReefSynergies {
  const FerrisReefSynergies._();

  /// Evaluates whether connecting [source] directly into [target] activates a
  /// discoverable reef station-to-station combo synergy.
  static ReefLinkSynergy? resolveLinkSynergy(
    ReefNodeKind source,
    ReefNodeKind target,
  ) {
    if (source == ReefNodeKind.empty || target == ReefNodeKind.empty) {
      return null;
    }
    if (source == ReefNodeKind.harvester && target == ReefNodeKind.quantizer) {
      return const ReefLinkSynergy(
        tag: '+3.5×',
        summary: 'Clam + Coral: Reef Bloom (×3.5 Value)',
        bonusMultiplier: 1.40,
        speedMultiplier: 1.15,
      );
    }
    if (source == ReefNodeKind.quantizer && target == ReefNodeKind.prism) {
      return const ReefLinkSynergy(
        tag: '+4.5×',
        summary: 'Coral + Prism: Crystal Sheen (×4.5 Value)',
        bonusMultiplier: 1.45,
        speedMultiplier: 1.20,
      );
    }
    if (source == ReefNodeKind.capacitor && target == ReefNodeKind.moeRouter) {
      return const ReefLinkSynergy(
        tag: '3×CLONE',
        summary: 'Geyser + Tide Gate: Triple Surge (3× Pearl Clone)',
        bonusMultiplier: 1.35,
        speedMultiplier: 1.40,
        triplesClone: true,
      );
    }
    if (source == ReefNodeKind.conveyor &&
        (target == ReefNodeKind.quantizer ||
            target == ReefNodeKind.prism ||
            target == ReefNodeKind.moeRouter)) {
      return const ReefLinkSynergy(
        tag: '1.6×SPD',
        summary: 'Current + Refiner: Riptide Express (+60% Speed, +25% Value)',
        bonusMultiplier: 1.25,
        speedMultiplier: 1.60,
      );
    }
    if (source == ReefNodeKind.splitter &&
        (target == ReefNodeKind.quantizer ||
            target == ReefNodeKind.prism ||
            target == ReefNodeKind.turret)) {
      return const ReefLinkSynergy(
        tag: '+WAVE',
        summary: 'Eddy + Lane: Twin Current (+45% Speed, ×1.5 Value)',
        bonusMultiplier: 1.35,
        speedMultiplier: 1.45,
      );
    }
    if (source == ReefNodeKind.turret &&
        (target == ReefNodeKind.quantizer ||
            target == ReefNodeKind.prism ||
            target == ReefNodeKind.moeRouter)) {
      return const ReefLinkSynergy(
        tag: '4×GOLD',
        summary: 'Anemone + Refiner: Urchin Alchemist (Urchins → ×4 Pearls)',
        bonusMultiplier: 1.30,
        speedMultiplier: 1.20,
      );
    }
    if (target == ReefNodeKind.coreNest) {
      return const ReefLinkSynergy(
        tag: '+COVE',
        summary: 'Direct Delivery into Ferris Cove',
        bonusMultiplier: 1.15,
        speedMultiplier: 1.25,
      );
    }
    return null;
  }

  static const String _defaultSynergyPrompt =
      'Connect Clam → Coral → Prism → Ferris Cove for 15× Combo';

  /// Computes live lagoon network telemetry for the HUD bar.
  static ({
    int activeSynergyCount,
    int deadEndCount,
    int congestedNodeCount,
    String topSynergyLabel,
  }) inspectNetworkStats(List<ReefTile> grid, List<PacketEntity> packets) {
    final List<ReefTile> fullGrid = ensureFullReefGrid(grid);
    int synergies = 0;
    int deadEnds = 0;
    String topLabel = _defaultSynergyPrompt;

    for (final tile in fullGrid) {
      if (!tile.kind.isBuildablePaletteItem) continue;
      final int nc = (tile.col + tile.direction.dx)
          .clamp(0, FerrisGameConstants.gridCols - 1);
      final int nr = (tile.row + tile.direction.dy)
          .clamp(0, FerrisGameConstants.gridRows - 1);
      if (nc == tile.col && nr == tile.row) {
        deadEnds += 1;
        continue;
      }
      final ReefTile dest = fullGrid[nr * FerrisGameConstants.gridCols + nc];
      if (dest.kind == ReefNodeKind.empty) {
        deadEnds += 1;
        continue;
      }
      final ReefLinkSynergy? syn = resolveLinkSynergy(tile.kind, dest.kind);
      if (syn != null) {
        synergies += 1;
        if (tile.kind == ReefNodeKind.quantizer &&
            dest.kind == ReefNodeKind.prism) {
          topLabel = syn.summary;
        } else if (tile.kind == ReefNodeKind.capacitor &&
            dest.kind == ReefNodeKind.moeRouter) {
          topLabel = syn.summary;
        } else if (topLabel == _defaultSynergyPrompt) {
          topLabel = syn.summary;
        }
      }
    }

    int congested = 0;
    for (final tile in fullGrid) {
      if (!tile.kind.isBuildablePaletteItem) continue;
      final int countOnTile =
          packets.where((p) => p.col == tile.col && p.row == tile.row).length;
      if (countOnTile >= 3 &&
          tile.kind != ReefNodeKind.conveyor &&
          tile.kind != ReefNodeKind.splitter) {
        congested += 1;
      }
    }

    return (
      activeSynergyCount: synergies,
      deadEndCount: deadEnds,
      congestedNodeCount: congested,
      topSynergyLabel: topLabel,
    );
  }

  /// Returns true if `(col, row)` has an orthogonal neighbor of `target` kind.
  static bool hasNeighborOfKind(
    List<ReefTile> grid,
    int col,
    int row,
    ReefNodeKind target,
  ) {
    final List<ReefTile> fullGrid = ensureFullReefGrid(grid);
    for (final dir in GridDirection.values) {
      final nc = col + dir.dx;
      final nr = row + dir.dy;
      if (nc >= 0 &&
          nc < FerrisGameConstants.gridCols &&
          nr >= 0 &&
          nr < FerrisGameConstants.gridRows) {
        if (fullGrid[nr * FerrisGameConstants.gridCols + nc].kind == target) {
          return true;
        }
      }
    }
    return false;
  }
}
