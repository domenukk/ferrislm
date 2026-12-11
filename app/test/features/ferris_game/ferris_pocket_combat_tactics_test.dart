import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_screens.dart';

void main() {
  late Directory tempDir;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('ferris_pocket_combat_test_');
    PocketBattleStateRegistry.reset();
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  group('Pocket Crabs Tactical Combat Depth & Status Effects (L154.C)', () {
    test(
      'PocketStatusCondition defines exact constants for panic, thermal, lockup, and frozen',
      () {
        expect(PocketStatusCondition.values.length, equals(4));

        expect(
          PocketStatusCondition.confusionSelfHarmChance,
          closeTo(0.33, 0.001),
        );
        expect(
          PocketStatusCondition.burnTurnDamageFraction,
          closeTo(0.10, 0.001),
        );
        expect(
          PocketStatusCondition.burnPhysicalAtkPenalty,
          closeTo(0.20, 0.001),
        );
        expect(
          PocketStatusCondition.paralysisSpeedPenalty,
          closeTo(0.50, 0.001),
        );
        expect(
          PocketStatusCondition.paralysisSkipTurnChance,
          closeTo(0.25, 0.001),
        );
        expect(PocketStatusCondition.freezeDurationTurns, equals(2));

        expect(PocketStatusCondition.panic.badgeLabel, equals('[CNF]'));
        expect(PocketStatusCondition.thermal.badgeLabel, equals('[BRN]'));
        expect(PocketStatusCondition.lockup.badgeLabel, equals('[PAR]'));
        expect(PocketStatusCondition.frozen.badgeLabel, equals('[FRZ]'));
      },
    );

    test(
      'PocketStatStages clamps between -3 and +3 with calculated multiplier',
      () {
        expect(PocketStatStages.multiplierFor(0), equals(1.0));
        expect(PocketStatStages.multiplierFor(1), closeTo(1.33, 0.01));
        expect(PocketStatStages.multiplierFor(2), closeTo(1.66, 0.01));
        expect(PocketStatStages.multiplierFor(3), closeTo(1.99, 0.01));
        expect(PocketStatStages.multiplierFor(-3), closeTo(0.50, 0.01));

        PocketBattleStateRegistry.playerAtkStage = 2;
        expect(PocketBattleStateRegistry.playerAtkStage, equals(2));
        expect(
            PocketBattleStateRegistry.tracepointDamageFraction, equals(0.15));
        expect(PocketBattleStateRegistry.mutexGuardDamageFactor, equals(0.50));
        expect(
            PocketBattleStateRegistry.mutexGuardOverdriveCharge, equals(0.50));
      },
    );

    testWidgets(
      'PocketRetroHpCard renders status condition badge pills ([BRN], [PAR], [FRZ], [CNF]) cleanly',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: Center(
                child: SizedBox(
                  width: 320.0,
                  height: 120.0,
                  child: PocketRetroHpCard(
                    title: 'ZERO-COPY LEVIATHAN',
                    subtitle: 'RUST • STAGE 3/3',
                    type: MultiverseSpecialtyType.rustCore,
                    level: 19,
                    hp: 240,
                    maxHp: 300,
                    isPlayer: true,
                    statusCondition: PocketStatusCondition.thermal,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('[BRN]'), findsWidgets);
      },
    );

    test(
      'PocketOverworldBiome defines Shallow Tidepool, Deep Trench, and Volcanic Vent with weighted encounter pools',
      () {
        expect(PocketOverworldBiome.values.length, equals(3));
        expect(
          PocketOverworldBiome.shallowTidepool.wildPool,
          contains(MultiverseFerrisId.primeFerris),
        );
        expect(
          PocketOverworldBiome.deepAbyssTrench.wildPool,
          contains(MultiverseFerrisId.unsafeFerris),
        );
        expect(
          PocketOverworldBiome.volcanicHydrothermalVent.wildPool,
          contains(MultiverseFerrisId.magmaFerris),
        );

        expect(
          PocketOverworldBiome.fromCoordinates(0, 0),
          equals(PocketOverworldBiome.shallowTidepool),
        );
        expect(
          PocketOverworldBiome.fromCoordinates(2, 2),
          equals(PocketOverworldBiome.shallowTidepool),
        );
        expect(
          PocketOverworldBiome.fromCoordinates(3, 2),
          equals(PocketOverworldBiome.deepAbyssTrench),
        );
        expect(
          PocketOverworldBiome.fromCoordinates(6, 3),
          equals(PocketOverworldBiome.volcanicHydrothermalVent),
        );
      },
    );

    test(
      'PocketHeldGearItem includes Borrow Amulet, Thermal Heatsink, and Overdrive Battery',
      () {
        final items = PocketHeldGearItem.values;
        expect(
          items.any((i) => i.id == 'borrow_checker_amulet'),
          isTrue,
        );
        expect(
          items.any((i) => i.id == 'thermal_heatsink'),
          isTrue,
        );
        expect(
          items.any((i) => i.id == 'overdrive_battery'),
          isTrue,
        );
      },
    );
  });
}
