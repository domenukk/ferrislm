import 'package:flutter/foundation.dart';

import '../../../core/models/ferris_cosmetics.dart';

export '../../../core/models/ferris_cosmetics.dart';

/// Feature-level cosmetic catalog and loadout verification surface (`L165.G.1`)
/// bridging [`FerrisCosmeticLoadout`] and [`FerrisAccessoryVariant`] for the
/// Ferris Companion Sanctuary and Wardrobe views.
@immutable
class FerrisCosmeticsModelCatalog {
  final int playerLevel;
  final int petInteractionsCount;

  const FerrisCosmeticsModelCatalog({
    required this.playerLevel,
    required this.petInteractionsCount,
  });

  /// Returns all hat variants unlocked at [playerLevel].
  List<FerrisHatVariant> get unlockedHats => FerrisHatVariant.values
      .where((v) => v.unlockLevel <= playerLevel)
      .toList(growable: false);

  /// Returns all hair variants unlocked at [playerLevel].
  List<FerrisHairVariant> get unlockedHair => FerrisHairVariant.values
      .where((v) => v.unlockLevel <= playerLevel)
      .toList(growable: false);

  /// Returns all accessory variants unlocked at [playerLevel].
  List<FerrisAccessoryVariant> get unlockedAccessories =>
      FerrisAccessoryVariant.values
          .where((v) => v.unlockLevel <= playerLevel)
          .toList(growable: false);

  /// Returns all shell color variants unlocked via either [playerLevel] or [petInteractionsCount].
  List<FerrisShellColorVariant> get unlockedShellColors =>
      FerrisShellColorVariant.values
          .where(
            (v) =>
                v.unlockLevel <= playerLevel ||
                v.petUnlockThreshold <= petInteractionsCount,
          )
          .toList(growable: false);

  /// Verifies that every equipped slot in [loadout] is unlocked and strictly neutral
  /// (`1.0x` pearl multiplier, `0.0` stream speed bonus).
  bool isLoadoutUnlockedAndNeutral(FerrisCosmeticLoadout loadout) {
    final hatUnlocked = unlockedHats.contains(loadout.hat);
    final hairUnlocked = unlockedHair.contains(loadout.hair);
    final accessoryUnlocked = unlockedAccessories.contains(loadout.accessory);
    final shellUnlocked = unlockedShellColors.contains(loadout.shellColor);
    final isNeutral = loadout.hat.pearlValueMultiplier ==
            FerrisCosmeticConstants.neutralMultiplier &&
        loadout.hair.pearlValueMultiplier ==
            FerrisCosmeticConstants.neutralMultiplier &&
        loadout.accessory.pearlValueMultiplier ==
            FerrisCosmeticConstants.neutralMultiplier &&
        loadout.hat.streamSpeedBonus == FerrisCosmeticConstants.neutralBonus &&
        loadout.hair.streamSpeedBonus == FerrisCosmeticConstants.neutralBonus &&
        loadout.accessory.streamSpeedBonus ==
            FerrisCosmeticConstants.neutralBonus;
    return hatUnlocked &&
        hairUnlocked &&
        accessoryUnlocked &&
        shellUnlocked &&
        isNeutral;
  }

  /// Sanitizes [loadout] by falling back any locked slot to its level-1 default.
  FerrisCosmeticLoadout sanitizeLoadout(FerrisCosmeticLoadout loadout) {
    return FerrisCosmeticLoadout(
      hat: unlockedHats.contains(loadout.hat)
          ? loadout.hat
          : FerrisHatVariant.none,
      hair: unlockedHair.contains(loadout.hair)
          ? loadout.hair
          : FerrisHairVariant.none,
      accessory: unlockedAccessories.contains(loadout.accessory)
          ? loadout.accessory
          : FerrisAccessoryVariant.classicChain,
      shellColor: unlockedShellColors.contains(loadout.shellColor)
          ? loadout.shellColor
          : FerrisShellColorVariant.classicRust,
      activePose: loadout.activePose,
    );
  }
}
