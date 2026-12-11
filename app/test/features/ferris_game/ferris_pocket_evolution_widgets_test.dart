import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_evolution_widgets.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('PocketLevelUpStats & PocketEvolutionEvent unit tests', () {
    test('computes level span and stat deltas formatting correctly', () {
      const PocketLevelUpStats stats = PocketLevelUpStats(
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
    });

    test('resolves evolution stage names correctly for species', () {
      const PocketEvolutionEvent event = PocketEvolutionEvent(
        species: MultiverseFerrisId.primeFerris,
        oldStage: 1,
        newStage: 2,
      );

      expect(event.oldName, equals('PRIME FERRIS'));
      expect(event.newName, equals('LIFETIME SENTINEL'));
    });

    test('validates PocketBattleTurnPhase progression', () {
      expect(PocketBattleTurnPhase.idle.isTurnInProgress, isFalse);
      expect(PocketBattleTurnPhase.playerAttack.isTurnInProgress, isTrue);
      expect(PocketBattleTurnPhase.turnPause.isTurnInProgress, isTrue);
      expect(PocketBattleTurnPhase.enemyAttack.isTurnInProgress, isTrue);
    });

    test('validates accessible touch target and layout constants', () {
      expect(
        PocketBattleAnimationConstants.minTouchTargetHeight,
        greaterThanOrEqualTo(36.0),
      );
      expect(
        PocketBattleAnimationConstants.dismissButtonMinWidth,
        greaterThanOrEqualTo(100.0),
      );
      expect(
        PocketBattleAnimationConstants.dialogBorderWidth,
        equals(3.0),
      );
    });
  });

  group('PocketLevelUpBanner & PocketLevelUpDialog widget tests', () {
    testWidgets('renders banner with stat chips and level text',
        (tester) async {
      const PocketLevelUpStats stats = PocketLevelUpStats(
        species: MultiverseFerrisId.primeFerris,
        oldLevel: 9,
        newLevel: 10,
        hpDelta: 12,
        atkDelta: 4,
        defDelta: 4,
        spdDelta: 3,
      );

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: Center(
              child: PocketLevelUpBanner(stats: stats),
            ),
          ),
        ),
      );

      expect(
          find.byKey(PocketBattleAnimationKeys.levelUpBanner), findsOneWidget);
      expect(find.text('LEVEL UP! Lv. 9 -> Lv. 10'), findsOneWidget);
      expect(find.text('HP +12'), findsOneWidget);
      expect(find.text('ATK +4'), findsOneWidget);
      expect(find.text('DEF +4'), findsOneWidget);
      expect(find.text('SPD +3'), findsOneWidget);
    });

    testWidgets('renders dialog and responds to dismiss taps', (tester) async {
      int dismissCount = 0;
      const PocketLevelUpStats stats = PocketLevelUpStats(
        species: MultiverseFerrisId.primeFerris,
        oldLevel: 14,
        newLevel: 15,
        hpDelta: 10,
        atkDelta: 3,
        defDelta: 3,
        spdDelta: 2,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: PocketLevelUpDialog(
              stats: stats,
              onDismiss: () {
                dismissCount++;
              },
            ),
          ),
        ),
      );

      expect(
          find.byKey(PocketBattleAnimationKeys.levelUpDialog), findsOneWidget);
      expect(
        find.byKey(PocketBattleAnimationKeys.levelUpDismissButton),
        findsOneWidget,
      );
      expect(find.text(PocketBattleAnimationConstants.dismissButtonLabel),
          findsOneWidget);

      // Tap dismiss button
      await tester
          .tap(find.byKey(PocketBattleAnimationKeys.levelUpDismissButton));
      await tester.pump();
      expect(dismissCount, equals(1));

      // Tap outside background
      await tester.tapAt(const Offset(10.0, 10.0));
      await tester.pump();
      expect(dismissCount, equals(2));
    });
  });

  group('PocketEvolutionScene widget tests', () {
    testWidgets('renders pre-morph and advances to evolved state on tap',
        (tester) async {
      int dismissCount = 0;
      const PocketEvolutionEvent event = PocketEvolutionEvent(
        species: MultiverseFerrisId.primeFerris,
        oldStage: 1,
        newStage: 2,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 500.0,
              height: 600.0,
              child: PocketEvolutionScene(
                event: event,
                onDismiss: () {
                  dismissCount++;
                },
              ),
            ),
          ),
        ),
      );

      expect(
          find.byKey(PocketBattleAnimationKeys.evolutionScene), findsOneWidget);
      expect(
        find.text('WHAT? PRIME FERRIS IS EVOLVING!'),
        findsOneWidget,
      );
      expect(
        find.text(PocketBattleAnimationConstants.skipMorphButtonLabel),
        findsOneWidget,
      );

      // Tap once to advance morph immediately to evolved state
      await tester
          .tap(find.byKey(PocketBattleAnimationKeys.evolutionDismissButton));
      await tester.pump();

      expect(
        find.text(
          'CONGRATULATIONS! PRIME FERRIS EVOLVED INTO LIFETIME SENTINEL!',
        ),
        findsOneWidget,
      );
      expect(
        find.text(PocketBattleAnimationConstants.dismissButtonLabel),
        findsOneWidget,
      );
      expect(dismissCount, equals(0));

      // Tap again to dismiss
      await tester
          .tap(find.byKey(PocketBattleAnimationKeys.evolutionDismissButton));
      await tester.pump();
      expect(dismissCount, equals(1));
    });
  });
}
