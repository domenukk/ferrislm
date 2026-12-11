part of 'ferris_game_models.dart';

Set<FerrisHatVariant> _restoreUnlockedHats(
  Map<String, Object?> json,
  int restoredLevel,
  FerrisHatVariant equippedHat,
) {
  final catalog = FerrisCosmeticsModelCatalog(
    playerLevel: restoredLevel,
    petInteractionsCount: 0,
  );
  final Set<FerrisHatVariant> restoredHats = <FerrisHatVariant>{
    FerrisHatVariant.none,
    ...catalog.unlockedHats,
  };
  final rawHats = json[FerrisGameState.jsonKeyUnlockedHats];
  if (rawHats is List) {
    for (final item in rawHats) {
      if (item is String) {
        restoredHats.add(FerrisHatVariant.fromWireName(item));
      }
    }
  }
  restoredHats.add(equippedHat);
  return restoredHats;
}

Set<FerrisHairVariant> _restoreUnlockedHair(
  Map<String, Object?> json,
  int restoredLevel,
  FerrisHairVariant equippedHair,
) {
  final catalog = FerrisCosmeticsModelCatalog(
    playerLevel: restoredLevel,
    petInteractionsCount: 0,
  );
  final Set<FerrisHairVariant> restoredHair = <FerrisHairVariant>{
    FerrisHairVariant.none,
    ...catalog.unlockedHair,
  };
  final rawHair = json[FerrisGameState.jsonKeyUnlockedHair];
  if (rawHair is List) {
    for (final item in rawHair) {
      if (item is String) {
        restoredHair.add(FerrisHairVariant.fromWireName(item));
      }
    }
  }
  restoredHair.add(equippedHair);
  return restoredHair;
}

Set<FerrisAccessoryVariant> _restoreUnlockedAccessories(
  Map<String, Object?> json,
  int restoredLevel,
  FerrisAccessoryVariant equippedAccessory,
) {
  final catalog = FerrisCosmeticsModelCatalog(
    playerLevel: restoredLevel,
    petInteractionsCount: 0,
  );
  final Set<FerrisAccessoryVariant> restoredAcc = <FerrisAccessoryVariant>{
    FerrisAccessoryVariant.none,
    ...catalog.unlockedAccessories,
  };
  final rawAcc = json[FerrisGameState.jsonKeyUnlockedAccessories];
  if (rawAcc is List) {
    for (final item in rawAcc) {
      if (item is String) {
        restoredAcc.add(FerrisAccessoryVariant.fromWireName(item));
      }
    }
  }
  restoredAcc.add(equippedAccessory);
  return restoredAcc;
}

Set<FerrisShellColorVariant> _restoreUnlockedShellColors(
  Map<String, Object?> json,
  int restoredLevel,
  int restoredPetCount,
  FerrisShellColorVariant equippedShellColor,
) {
  final catalog = FerrisCosmeticsModelCatalog(
    playerLevel: restoredLevel,
    petInteractionsCount: restoredPetCount,
  );
  final Set<FerrisShellColorVariant> restoredColors = <FerrisShellColorVariant>{
    FerrisShellColorVariant.classicRust,
    ...catalog.unlockedShellColors,
  };
  final rawColors = json[FerrisGameState.jsonKeyUnlockedShellColors];
  if (rawColors is List) {
    for (final item in rawColors) {
      if (item is String) {
        restoredColors.add(FerrisShellColorVariant.fromWireName(item));
      }
    }
  }
  restoredColors.add(equippedShellColor);
  return restoredColors;
}

extension _FerrisGameStateRestoreExt on FerrisGameState {
  Set<AutoPilotRuleKind> _restoreAutoRules(Map<String, Object?> json) {
    final Set<AutoPilotRuleKind> restoredRules = <AutoPilotRuleKind>{};
    final rawRules = json[FerrisGameState.jsonKeyEnabledAutoRules];
    if (rawRules is List) {
      for (final item in rawRules) {
        if (item is String) {
          final parsed = AutoPilotRuleKind.fromWireName(item);
          if (parsed != null) restoredRules.add(parsed);
        }
      }
    } else {
      restoredRules.addAll(enabledAutoRules);
    }
    return restoredRules;
  }

  List<ReefTile> _restoreGridTiles(Map<String, Object?> json) {
    final rawTiles = json[FerrisGameState.jsonKeyGridTiles];
    const int expectedLen =
        FerrisGameConstants.gridCols * FerrisGameConstants.gridRows;
    if (rawTiles is List) {
      final parsedTiles = <ReefTile>[];
      for (final item in rawTiles) {
        if (item is Map) {
          parsedTiles.add(ReefTile.fromJson(item.cast<String, Object?>()));
        }
      }
      if (parsedTiles.length == expectedLen) {
        return parsedTiles;
      }
      if (parsedTiles.isNotEmpty) {
        final List<ReefTile> base = List<ReefTile>.from(
          ensureFullReefGrid(gridTiles),
        );
        for (final ReefTile tile in parsedTiles) {
          final int idx = tile.row * FerrisGameConstants.gridCols + tile.col;
          if (idx >= 0 && idx < base.length) {
            base[idx] = tile;
          }
        }
        return base;
      }
    }
    return ensureFullReefGrid(gridTiles);
  }

  List<PacketEntity> _restorePackets(Map<String, Object?> json) {
    final rawPackets = json[FerrisGameState.jsonKeyPackets];
    if (rawPackets is List) {
      final parsedPackets = <PacketEntity>[];
      for (final item in rawPackets) {
        if (item is Map) {
          parsedPackets.add(
            PacketEntity.fromJson(item.cast<String, Object?>()),
          );
        }
      }
      return parsedPackets;
    }
    return packets;
  }

  Map<ReefResearchPerk, int> _restoreResearchLevels(
    Map<String, Object?> json,
  ) {
    final Map<ReefResearchPerk, int> restoredResearch =
        <ReefResearchPerk, int>{};
    final rawResearch = json[FerrisGameState.jsonKeyResearchLevels];
    if (rawResearch is Map) {
      for (final entry in rawResearch.entries) {
        final perk = ReefResearchPerk.fromId(entry.key.toString());
        final int rank = safeJsonInt(entry.value, 0);
        if (perk != null && rank > 0) {
          restoredResearch[perk] = rank.clamp(0, perk.maxRank);
        }
      }
    }
    return restoredResearch;
  }

  Map<FerrisCompanionAction, int> _restoreCareReadyAtEpochMs(
    Map<String, Object?> json,
  ) {
    final rawReady = json[FerrisGameState.jsonKeyCareReadyAtEpochMs];
    if (rawReady is! Map) return const <FerrisCompanionAction, int>{};
    final map = <FerrisCompanionAction, int>{};
    for (final entry in rawReady.entries) {
      final action = FerrisCompanionAction.fromWireName(entry.key.toString());
      final int ready = safeJsonInt(entry.value, -1);
      if (action != null && ready >= 0) {
        map[action] = ready;
      }
    }
    return map;
  }
}

/// Abstract interface for handling interactive user actions from the
/// Reef Foundry Construction Dock and Controls Bar.
abstract interface class ReefFoundryActionHandler {
  /// Selects the station/node kind to construct or configure.
  void selectBuildNodeKind(ReefNodeKind kind);
}
