import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('L165.G.1 FerrisCosmeticsModelCatalog & Barrel Parity', () {
    test(
      'level 1 catalog unlocks only level-1 cosmetics and keeps multipliers strictly neutral',
      () {
        const state = FerrisGameState(
          level: 1,
          petInteractionsCount: 0,
          gridTiles: <ReefTile>[],
        );
        final catalog = state.cosmeticsCatalog;

        expect(catalog.unlockedHats,
            equals(<FerrisHatVariant>[FerrisHatVariant.none]));
        expect(catalog.unlockedHair,
            equals(<FerrisHairVariant>[FerrisHairVariant.none]));
        expect(
          catalog.unlockedAccessories,
          containsAll(<FerrisAccessoryVariant>[
            FerrisAccessoryVariant.none,
            FerrisAccessoryVariant.classicChain,
          ]),
        );
        expect(
          catalog.unlockedShellColors,
          equals(
              <FerrisShellColorVariant>[FerrisShellColorVariant.classicRust]),
        );

        const defaultLoadout = FerrisCosmeticLoadout();
        expect(catalog.isLoadoutUnlockedAndNeutral(defaultLoadout), isTrue);

        const lockedLoadout = FerrisCosmeticLoadout(
          hat: FerrisHatVariant.propellerBeanie,
          hair: FerrisHairVariant.royalLocks,
          accessory: FerrisAccessoryVariant.tensorWings,
          shellColor: FerrisShellColorVariant.goldenKing,
          activePose: FerrisCompanionPose.rave,
        );
        expect(catalog.isLoadoutUnlockedAndNeutral(lockedLoadout), isFalse);

        final sanitized = catalog.sanitizeLoadout(lockedLoadout);
        expect(sanitized.hat, equals(FerrisHatVariant.none));
        expect(sanitized.hair, equals(FerrisHairVariant.none));
        expect(
            sanitized.accessory, equals(FerrisAccessoryVariant.classicChain));
        expect(
            sanitized.shellColor, equals(FerrisShellColorVariant.classicRust));
        expect(sanitized.activePose, equals(FerrisCompanionPose.rave));
        expect(catalog.isLoadoutUnlockedAndNeutral(sanitized), isTrue);
      },
    );

    test(
      'pet interaction thresholds unlock shell colors independently of player level',
      () {
        const catalog = FerrisCosmeticsModelCatalog(
          playerLevel: 1,
          petInteractionsCount: 10,
        );
        expect(
          catalog.unlockedShellColors,
          containsAll(<FerrisShellColorVariant>[
            FerrisShellColorVariant.classicRust,
            FerrisShellColorVariant.sakuraCoral,
            FerrisShellColorVariant.lagoonCyan,
            FerrisShellColorVariant.royalAmethyst,
          ]),
        );
        expect(
          catalog.unlockedShellColors
              .contains(FerrisShellColorVariant.emeraldJade),
          isFalse,
        );
      },
    );
  });
}
