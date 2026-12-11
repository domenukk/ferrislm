import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_multiverse_svg_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_starter_modal.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('PocketJourneyConstants & Enum Submodule Tests', () {
    test('PocketBattleScreenMode has 6 canonical screen modes', () {
      expect(PocketBattleScreenMode.values.length, 6);
      expect(PocketBattleScreenMode.battle.label, 'ARENA');
      expect(PocketBattleScreenMode.wildExplore.label, 'MAP');
      expect(PocketBattleScreenMode.crabdex.label, 'DEX');
      expect(PocketBattleScreenMode.specTree.label, 'SPECS');
      expect(PocketBattleScreenMode.teamRoster.label, 'CENTER');
      expect(PocketBattleScreenMode.powerupMart.label, 'MART');
    });

    test('PocketStartMenuItem has 6 clean Pokémon-style pause menu items', () {
      expect(PocketStartMenuItem.values.length, 6);
      expect(PocketStartMenuItem.party.label, 'PARTY');
      expect(PocketStartMenuItem.bag.label, 'BAG');
      expect(PocketStartMenuItem.crabdex.label, 'CRABDEX');
      expect(PocketStartMenuItem.badgesTalents.label, 'BADGES & TALENTS');
      expect(PocketStartMenuItem.newJourney.label, 'NEW JOURNEY');
      expect(PocketStartMenuItem.close.label, 'CLOSE');
    });

    test('PocketJourneyConstants provides authentic initial game parameters',
        () {
      expect(PocketJourneyConstants.initialShellBucks, 150);
      expect(PocketJourneyConstants.initialCrabPods, 5);
      expect(PocketJourneyConstants.initialFieldPotions, 2);
      expect(PocketJourneyConstants.initialSpecPoints, 0);
      expect(PocketJourneyConstants.starterLevel, 5);
      expect(PocketJourneyConstants.initialPlayerX, 1);
      expect(PocketJourneyConstants.initialPlayerY, 1);

      expect(PocketJourneyConstants.starters.length, 3);
      expect(PocketJourneyConstants.starters,
          contains(MultiverseFerrisId.primeFerris));
      expect(PocketJourneyConstants.starters,
          contains(MultiverseFerrisId.mechaFerris));
      expect(PocketJourneyConstants.starters,
          contains(MultiverseFerrisId.chronoFerris));

      for (final MultiverseFerrisId starter
          in PocketJourneyConstants.starters) {
        expect(PocketJourneyConstants.starterDescriptions.containsKey(starter),
            isTrue);
        expect(PocketJourneyConstants.starterDescriptions[starter]!.isNotEmpty,
            isTrue);
      }
    });

    test('StarterModalTokens verifies layout tokens and color schemes', () {
      expect(StarterModalTokens.modalPadding, 8.0);
      expect(StarterModalTokens.cardPadding, 6.0);
      expect(StarterModalTokens.spriteSize, 58.0);
      expect(StarterModalTokens.miniSpriteSize, 32.0);
      expect(StarterModalTokens.borderWidthThick, 2.4);
      expect(StarterModalTokens.borderWidthThin, 1.6);
      expect(StarterModalTokens.shadowOffset, 2.0);
      expect(StarterModalTokens.fontTitle, 12.0);
      expect(StarterModalTokens.fontSubtitle, 9.5);
    });
  });

  group('Starter Sub-Widgets Unit & Widget Tests', () {
    testWidgets('StarterMiniCard renders and fires onSelected callback',
        (WidgetTester tester) async {
      int selectedIdx = -1;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: StarterMiniCard(
              species: MultiverseFerrisId.primeFerris,
              isSelected: true,
              index: 0,
              onSelected: (int idx) => selectedIdx = idx,
            ),
          ),
        ),
      );

      expect(find.byKey(const Key('pocket_starter_card_prime_ferris')),
          findsOneWidget);
      expect(find.text('PRIME FERRIS'), findsOneWidget);

      await tester
          .tap(find.byKey(const Key('pocket_starter_card_prime_ferris')));
      await tester.pump();
      expect(selectedIdx, 0);
    });

    testWidgets(
        'StarterDetailCard displays focused starter lore and attributes',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: StarterDetailCard(
              starter: MultiverseFerrisId.mechaFerris,
              description:
                  'Impeller Titan • Steel-plated attack power & fast SIMD compute.',
            ),
          ),
        ),
      );

      expect(
          find.text(MultiverseFerrisId.mechaFerris.displayName.toUpperCase()),
          findsOneWidget);
      final int expectedLv5Hp = MultiverseFerrisId.mechaFerris.baseHp +
          PocketJourneyConstants.starterLevel * 6;
      expect(find.text('HP'), findsOneWidget);
      expect(find.text('$expectedLv5Hp'), findsOneWidget);
      expect(find.text('ATK'), findsOneWidget);
      expect(find.text('DEF'), findsOneWidget);
      expect(find.text('SPD'), findsOneWidget);
      expect(find.textContaining('Strong vs:'), findsOneWidget);
      expect(find.textContaining('Weak vs:'), findsOneWidget);
      expect(
          find.text(
              'Impeller Titan • Steel-plated attack power & fast SIMD compute.'),
          findsOneWidget);
      expect(find.byType(CustomPaint), findsWidgets);
    });

    testWidgets(
        'StarterConfirmOverlay renders restart warning and confirms action',
        (WidgetTester tester) async {
      MultiverseFerrisId? chosen;
      bool cancelled = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Stack(
              children: <Widget>[
                StarterConfirmOverlay(
                  starter: MultiverseFerrisId.chronoFerris,
                  isRestart: true,
                  confirmChoiceIndex: 0,
                  onConfirm: (MultiverseFerrisId species) => chosen = species,
                  onCancel: () => cancelled = true,
                ),
              ],
            ),
          ),
        ),
      );

      expect(find.text('RESTART POCKET CRABS JOURNEY?'), findsOneWidget);
      expect(
          find.text('WARNING: ALL PROGRESS, BADGES, AND TALENTS WILL RESET!'),
          findsOneWidget);
      expect(find.byKey(const Key('pocket_starter_confirm_button')),
          findsOneWidget);
      expect(find.byKey(const Key('pocket_starter_cancel_button')),
          findsOneWidget);

      await tester.tap(find.byKey(const Key('pocket_starter_confirm_button')));
      await tester.pump();
      expect(chosen, MultiverseFerrisId.chronoFerris);

      await tester.tap(find.byKey(const Key('pocket_starter_cancel_button')));
      await tester.pump();
      expect(cancelled, isTrue);
    });

    testWidgets(
        'FerrisPocketStarterModal navigates and selects starter partner',
        (WidgetTester tester) async {
      MultiverseFerrisId? selectedPartner;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: FerrisPocketStarterModal(
              initialStarter: MultiverseFerrisId.primeFerris,
              onStarterChosen: (MultiverseFerrisId species) =>
                  selectedPartner = species,
            ),
          ),
        ),
      );

      // Verify header and 3 mini cards
      expect(
          find.byKey(const Key('ferris_pocket_starter_modal')), findsOneWidget);
      expect(find.text('PROFESSOR FERRIS LAB • PICK STARTER'), findsOneWidget);
      expect(find.byKey(const Key('pocket_starter_card_prime_ferris')),
          findsOneWidget);
      expect(find.byKey(const Key('pocket_starter_card_mecha_ferris')),
          findsOneWidget);
      expect(find.byKey(const Key('pocket_starter_card_chrono_ferris')),
          findsOneWidget);

      // Tap Next to navigate to Mecha Ferris
      await tester.tap(find.byKey(const Key('pocket_starter_next')));
      await tester.pump();
      expect(
          find.text(MultiverseFerrisId.mechaFerris.displayName.toUpperCase()),
          findsNWidgets(2));

      // Tap Choose button to open confirmation dialog
      await tester.tap(find.byKey(const Key('pocket_starter_choose_button')));
      await tester.pump();

      expect(find.byKey(const Key('pocket_starter_confirm_dialog')),
          findsOneWidget);
      expect(
          find.text(
              'BEGIN WITH ${MultiverseFerrisId.mechaFerris.displayName.toUpperCase()}?'),
          findsOneWidget);

      // Confirm
      await tester.tap(find.byKey(const Key('pocket_starter_confirm_button')));
      await tester.pump();

      expect(selectedPartner, MultiverseFerrisId.mechaFerris);
    });
  });
}
