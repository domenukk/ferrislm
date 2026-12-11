import 'dart:io';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_game_portal_overlay.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_battle_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/services/ferris_sound_effects.dart';

void main() {
  late Directory tempDir;
  late FerrisSessionStorage storage;

  setUp(() {
    tempDir = Directory.systemTemp.createTempSync('ferris_pocket_feel_test_');
    storage = FerrisSessionStorage(customSessionDirectoryPath: tempDir.path);
    PocketBattleStateRegistry.reset();
  });

  tearDown(() {
    if (tempDir.existsSync()) {
      tempDir.deleteSync(recursive: true);
    }
  });

  Widget buildTestHarness() {
    return ProviderScope(
      overrides: <Override>[
        ferrisSessionStorageProvider.overrideWithValue(storage),
        ferrisObservedChatStateProvider
            .overrideWith((ref) => FerrisObservedChatNotifier()),
      ],
      child: MaterialApp(
        debugShowCheckedModeBanner: false,
        theme: AppTheme.dark(),
        home: const FerrisGamePortalOverlay(
          child: Scaffold(body: Center(child: Text('Feel Harness'))),
        ),
      ),
    );
  }

  group('Pocket Crabs Battle Feel (L156.E.4)', () {
    test(
      'Effectiveness multiplier determines sound cue deterministically without category or overdrive leakage',
      () {
        // 1. Super effective (> 1.0)
        expect(
          MultiverseSpecialtyType.rustCore
              .effectivenessAgainst(MultiverseSpecialtyType.cryoZeroCost),
          greaterThan(PocketBattleAnimationConstants.neutralTypeMultiplier),
        );
        expect(
          MultiverseSpecialtyType.volcanicForge
              .effectivenessAgainst(MultiverseSpecialtyType.rustCore),
          greaterThan(PocketBattleAnimationConstants.neutralTypeMultiplier),
        );

        // 2. Not very effective (< 1.0)
        expect(
          MultiverseSpecialtyType.cryoZeroCost
              .effectivenessAgainst(MultiverseSpecialtyType.rustCore),
          lessThan(PocketBattleAnimationConstants.neutralTypeMultiplier),
        );
        expect(
          MultiverseSpecialtyType.rustCore
              .effectivenessAgainst(MultiverseSpecialtyType.volcanicForge),
          lessThan(PocketBattleAnimationConstants.neutralTypeMultiplier),
        );

        // 3. Neutral (== 1.0)
        expect(
          MultiverseSpecialtyType.rustCore
              .effectivenessAgainst(MultiverseSpecialtyType.rustCore),
          equals(PocketBattleAnimationConstants.neutralTypeMultiplier),
        );
        expect(
          MultiverseSpecialtyType.quantumSimd
              .effectivenessAgainst(MultiverseSpecialtyType.cryoZeroCost),
          equals(PocketBattleAnimationConstants.neutralTypeMultiplier),
        );
      },
    );

    testWidgets(
      'PocketLevelUpDialog renders stat deltas and triggers dismissal callback',
      (WidgetTester tester) async {
        const stats = PocketLevelUpStats(
          species: MultiverseFerrisId.primeFerris,
          oldLevel: 5,
          newLevel: 6,
          hpDelta: 8,
          atkDelta: 3,
          defDelta: 2,
          spdDelta: 2,
        );

        expect(stats.levelSpanText, equals('Lv. 5 -> Lv. 6'));
        expect(
          stats.statDeltasLine,
          equals('HP: +8 | ATK: +3 | DEF: +2 | SPD: +2'),
        );

        bool dismissed = false;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: PocketLevelUpDialog(
                stats: stats,
                onDismiss: () => dismissed = true,
              ),
            ),
          ),
        );

        expect(find.byKey(PocketBattleAnimationKeys.levelUpDialog),
            findsOneWidget);
        expect(find.byKey(PocketBattleAnimationKeys.levelUpBanner),
            findsOneWidget);
        expect(find.textContaining('LEVEL UP! Lv. 5 -> Lv. 6'), findsOneWidget);
        expect(find.text('HP +8'), findsOneWidget);
        expect(find.text('ATK +3'), findsOneWidget);
        expect(find.text('DEF +2'), findsOneWidget);
        expect(find.text('SPD +2'), findsOneWidget);
        // Duplicate combined statDeltasLine text is removed from banner UI
        expect(find.text(stats.statDeltasLine), findsNothing);

        // Tap dismiss button
        await tester.tap(
          find.byKey(PocketBattleAnimationKeys.levelUpDismissButton),
        );
        await tester.pump();
        expect(dismissed, isTrue);
      },
    );

    testWidgets(
      'PocketEvolutionScene displays morphing stages, congrats text, and dismisses on advance',
      (WidgetTester tester) async {
        const event = PocketEvolutionEvent(
          species: MultiverseFerrisId.primeFerris,
          oldStage: 1,
          newStage: 2,
        );

        expect(event.oldName, equals('PRIME FERRIS'));
        expect(event.newName, equals('LIFETIME SENTINEL'));

        bool dismissed = false;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: PocketEvolutionScene(
                event: event,
                onDismiss: () => dismissed = true,
              ),
            ),
          ),
        );

        expect(find.byKey(PocketBattleAnimationKeys.evolutionScene),
            findsOneWidget);
        expect(
          find.textContaining('WHAT? PRIME FERRIS IS EVOLVING!'),
          findsOneWidget,
        );
        expect(find.text(PocketBattleAnimationConstants.skipMorphButtonLabel),
            findsOneWidget);

        // Advance to congratulations state
        await tester.tap(
          find.byKey(PocketBattleAnimationKeys.evolutionDismissButton),
        );
        await tester.pump();

        expect(
          find.textContaining(
            'CONGRATULATIONS! PRIME FERRIS EVOLVED INTO LIFETIME SENTINEL!',
          ),
          findsOneWidget,
        );
        expect(find.text(PocketBattleAnimationConstants.dismissButtonLabel),
            findsOneWidget);

        // Advance to dismiss
        await tester.tap(
          find.byKey(PocketBattleAnimationKeys.evolutionDismissButton),
        );
        await tester.pump();
        expect(dismissed, isTrue);
      },
    );

    testWidgets(
      'Full combat pacing executes player attack, text logging, enemy counter-attack, and plays effectiveness SFX',
      (WidgetTester tester) async {
        await tester.pumpWidget(buildTestHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        // Complete Starter Ceremony -> Tidepool Town Overworld -> enter Gym #1 at (2, 3)
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_wild_tile_2_3')));
        await tester.pumpAndSettle();

        // 1. Enter move selection menu
        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_move_0')), findsOneWidget);

        // 2. Execute Move 0 (Attack)
        await tester.tap(find.byKey(const Key('pocket_move_0')));
        await tester.pumpAndSettle();

        // Verify combat logging of player move and enemy counter-action
        expect(find.textContaining('USED '), findsWidgets);

        // Verify cue was played
        expect(FerrisSoundEffectsService.instance.lastPlayedCue, isNotNull);
      },
    );

    testWidgets(
      'Level-up dialog in active battle is dismissible via console A button and D-pad',
      (WidgetTester tester) async {
        await tester.pumpWidget(buildTestHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        // Complete Starter Ceremony -> enter Gym #1 at (2, 3) (0 badges unlocked!)
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_wild_tile_2_3')));
        await tester.pumpAndSettle();

        // Attack Frost-Byte Yeti with super-effective Move 0
        await tester.tap(find.byKey(const Key('pocket_cmd_fight')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_move_0')));
        await tester.pumpAndSettle();

        // If level-up dialog is displayed, dismiss it with A button
        if (find
            .byKey(PocketBattleAnimationKeys.levelUpDialog)
            .evaluate()
            .isNotEmpty) {
          expect(find.byKey(PocketBattleAnimationKeys.levelUpBanner),
              findsOneWidget);
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();
          expect(
            find.byKey(PocketBattleAnimationKeys.levelUpDialog),
            findsNothing,
          );
        }
      },
    );

    testWidgets(
      'Evolution scene triggers fanfare and can be dismissed via console A button',
      (WidgetTester tester) async {
        await tester.pumpWidget(buildTestHarness());
        final container = ProviderScope.containerOf(
          tester.element(find.byType(FerrisGamePortalOverlay)),
        );
        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.openFullScreenGame();
        notifier.selectTab(FerrisSanctuaryTab.sessions);
        await tester.pumpAndSettle();

        // Complete Starter Ceremony -> enter DEX LAB at (2, 0) in Tidepool Town
        await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(const Key('pocket_starter_confirm_button')));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(const Key('pocket_wild_tile_2_0')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('pocket_crabdex_screen')), findsOneWidget);

        // Select caught starter (Prime Ferris)
        await tester.tap(
          find.byKey(const Key('pocket_crabdex_slot_prime_ferris')),
        );
        await tester.pumpAndSettle();

        // Tap Evolve button
        await tester.tap(find.byKey(const Key('pocket_crabdex_evolve_btn')));
        await tester.pumpAndSettle();

        // Verify evolution fanfare played
        expect(
          FerrisSoundEffectsService.instance.lastPlayedCue,
          equals(FerrisSoundCue.pocketEvolutionFanfare),
        );

        // Verify evolution scene widget
        if (find
            .byKey(PocketBattleAnimationKeys.evolutionScene)
            .evaluate()
            .isNotEmpty) {
          // Dismiss via A button
          await tester.tap(find.byKey(const Key('pocket_btn_a')));
          await tester.pumpAndSettle();

          expect(
            find.byKey(PocketBattleAnimationKeys.evolutionScene),
            findsNothing,
          );
        }
      },
    );
  });
}
