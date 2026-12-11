import 'package:flutter/foundation.dart';

import '../../../core/models/ferris_cosmetics.dart';
import 'ferris_reef_models.dart';

/// Metadata + serialized payload for a named save slot in the session directory.
@immutable
class FerrisSaveSlotSummary {
  static const String jsonKeySlotId = 'slotId';
  static const String jsonKeyDisplayName = 'displayName';
  static const String jsonKeySavedAtIso = 'savedAtIso';
  static const String jsonKeyLevel = 'level';
  static const String jsonKeyXp = 'xp';
  static const String jsonKeyComputeTokens = 'computeTokens';
  static const String jsonKeyGoldenSparks = 'goldenSparks';
  static const String jsonKeyHappiness = 'happiness';
  static const String jsonKeyEnergy = 'energy';
  static const String jsonKeyResonance = 'resonance';
  static const String jsonKeyCosmetics = 'cosmetics';
  static const String jsonKeyFilePath = 'filePath';
  static const String jsonKeyStateSnapshot = 'stateSnapshot';

  final String slotId;
  final String displayName;
  final String savedAtIso;
  final int level;
  final int xp;
  final int computeTokens;
  final int goldenSparks;
  final double happiness;
  final double energy;
  final double resonance;
  final FerrisCosmeticLoadout cosmetics;
  final String filePath;
  final Map<String, Object?> stateSnapshot;

  const FerrisSaveSlotSummary({
    required this.slotId,
    required this.displayName,
    required this.savedAtIso,
    required this.level,
    required this.xp,
    required this.computeTokens,
    required this.goldenSparks,
    required this.happiness,
    required this.energy,
    required this.resonance,
    required this.cosmetics,
    required this.filePath,
    required this.stateSnapshot,
  });

  Map<String, Object?> toJson() => <String, Object?>{
        jsonKeySlotId: slotId,
        jsonKeyDisplayName: displayName,
        jsonKeySavedAtIso: savedAtIso,
        jsonKeyLevel: level,
        jsonKeyXp: xp,
        jsonKeyComputeTokens: computeTokens,
        jsonKeyGoldenSparks: goldenSparks,
        jsonKeyHappiness: happiness,
        jsonKeyEnergy: energy,
        jsonKeyResonance: resonance,
        jsonKeyCosmetics: cosmetics.toJson(),
        jsonKeyFilePath: filePath,
        jsonKeyStateSnapshot: stateSnapshot,
      };

  factory FerrisSaveSlotSummary.fromJson(
    Map<String, Object?> json, {
    String? resolvedFilePath,
  }) {
    final rawCosmetics = json[jsonKeyCosmetics];
    final rawSnapshot = json[jsonKeyStateSnapshot];
    return FerrisSaveSlotSummary(
      slotId: safeJsonString(json[jsonKeySlotId]) ?? 'slot_default',
      displayName: safeJsonString(json[jsonKeyDisplayName]) ?? 'Saved Session',
      savedAtIso: safeJsonString(json[jsonKeySavedAtIso]) ??
          DateTime.now().toUtc().toIso8601String(),
      level: safeJsonInt(json[jsonKeyLevel], 1, min: 1, max: 99),
      xp: safeJsonInt(json[jsonKeyXp], 0, min: 0, max: 1000000),
      computeTokens: safeJsonInt(
        json[jsonKeyComputeTokens],
        0,
        min: 0,
        max: 10000000,
      ),
      goldenSparks: safeJsonInt(
        json[jsonKeyGoldenSparks],
        0,
        min: 0,
        max: 10000000,
      ),
      happiness: safeJsonDouble(
        json[jsonKeyHappiness],
        0.85,
        min: 0.0,
        max: 1.0,
      ),
      energy: safeJsonDouble(json[jsonKeyEnergy], 0.85, min: 0.0, max: 1.0),
      resonance: safeJsonDouble(
        json[jsonKeyResonance],
        0.80,
        min: 0.0,
        max: 1.0,
      ),
      cosmetics: rawCosmetics is Map
          ? FerrisCosmeticLoadout.fromJson(rawCosmetics.cast<String, Object?>())
          : const FerrisCosmeticLoadout(),
      filePath: resolvedFilePath ??
          (safeJsonString(json[jsonKeyFilePath]) ??
              'session_dir/ferris_save.json'),
      stateSnapshot: rawSnapshot is Map
          ? rawSnapshot.cast<String, Object?>()
          : const <String, Object?>{},
    );
  }
}
