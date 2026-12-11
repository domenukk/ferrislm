import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_multiverse_svg_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_crabdex_dossier.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Pocket Crabdex Evolution Card Unit Tests', () {
    testWidgets('renders 3-stage evolution chain preview and trait',
        (WidgetTester tester) async {
      MultiverseFerrisId? evolvedSpecies;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 400.0,
              height: 300.0,
              child: PocketCrabdexEvolutionCard(
                species: MultiverseFerrisId.primeFerris,
                isCaught: true,
                stage: 1,
                level: 5,
                nextEvoLv: 7,
                onEvolveSpecies: (MultiverseFerrisId id) => evolvedSpecies = id,
              ),
            ),
          ),
        ),
      );

      // Verify 3 stage previews exist
      expect(find.text('S1: PRIME FERRIS'), findsOneWidget);
      expect(find.text('S2: LIFETIME SENTINEL'), findsOneWidget);
      expect(find.text('S3: ZERO-COPY LEVIATHAN'), findsOneWidget);

      // Verify lore and trait are displayed
      expect(find.text(MultiverseFerrisId.primeFerris.lore), findsOneWidget);
      expect(find.textContaining('TRAIT:'), findsOneWidget);

      // Level 5 < 7, so cannot evolve yet
      expect(find.text('NEED LV.7 (S2)'), findsOneWidget);
      expect(evolvedSpecies, isNull);
    });

    testWidgets('triggers evolution callback when level requirement is met',
        (WidgetTester tester) async {
      MultiverseFerrisId? evolvedSpecies;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 400.0,
              height: 300.0,
              child: PocketCrabdexEvolutionCard(
                species: MultiverseFerrisId.mechaFerris,
                isCaught: true,
                stage: 1,
                level: 8,
                nextEvoLv: 7,
                onEvolveSpecies: (MultiverseFerrisId id) => evolvedSpecies = id,
              ),
            ),
          ),
        ),
      );

      final Finder evolveBtn = find.text('>EVOLVE S2 (LV.7)');
      expect(evolveBtn, findsOneWidget);

      await tester.tap(evolveBtn);
      await tester.pump();

      expect(evolvedSpecies, equals(MultiverseFerrisId.mechaFerris));
    });

    testWidgets('shows MAX EVO at stage 3 and NOT CAUGHT when uncaught',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 400.0,
              height: 300.0,
              child: PocketCrabdexEvolutionCard(
                species: MultiverseFerrisId.primeFerris,
                isCaught: true,
                stage: 3,
                level: 50,
                nextEvoLv: 12,
                onEvolveSpecies: (_) {},
              ),
            ),
          ),
        ),
      );

      expect(find.text('MAX EVO'), findsOneWidget);

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 400.0,
              height: 300.0,
              child: PocketCrabdexEvolutionCard(
                species: MultiverseFerrisId.primeFerris,
                isCaught: false,
                stage: 1,
                level: 5,
                nextEvoLv: 7,
                onEvolveSpecies: (_) {},
              ),
            ),
          ),
        ),
      );

      expect(find.text('NOT CAUGHT'), findsOneWidget);
    });
  });

  group('Pocket Crabdex Stats Card Unit Tests', () {
    testWidgets('calculates stats and renders 2x2 move grid',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 400.0,
              height: 300.0,
              child: PocketCrabdexStatsCard(
                species: MultiverseFerrisId.primeFerris,
                stage: 2,
                level: 25,
                unlockedSpecs: <PocketSpecNodeId>{
                  PocketSpecNodeId.aegisCarapace,
                  PocketSpecNodeId.strikerFlashCrit,
                },
                permAtkBonus: 0.10,
                permDefBonus: 0.10,
              ),
            ),
          ),
        ),
      );

      // Verify stat bars are rendered with battle-parity Max HP (baseHp + level*6 + (stage-1)*18) + SPD
      final int expectedBaseHp =
          MultiverseFerrisId.primeFerris.baseHp + 25 * 6 + (2 - 1) * 18;
      final int expectedHp = (expectedBaseHp * (1.0 + 0.10 + 0.25)).round();
      expect(find.text('HP'), findsOneWidget);
      expect(find.text('$expectedHp'), findsOneWidget);
      expect(find.text('ATK'), findsOneWidget);
      expect(find.text('DEF'), findsOneWidget);
      expect(find.text('SPD'), findsOneWidget);
      expect(find.text('SPC'), findsOneWidget);

      // Prime Ferris moves
      expect(find.byType(PocketCrabdexMoveCard), findsNWidgets(4));
    });
  });

  group('Pocket Crabdex Dossier View Coordinator Tests', () {
    testWidgets('toggles sub-pages and displays shiny badge',
        (WidgetTester tester) async {
      MultiverseFerrisId? selectedSpecies;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 480.0,
              height: 500.0,
              child: PocketCrabdexDossierView(
                species: MultiverseFerrisId.mechaFerris,
                isCaught: true,
                stage: 1,
                level: 20,
                isWide: true,
                shinyCaughtSpecies: const <MultiverseFerrisId>{
                  MultiverseFerrisId.mechaFerris,
                },
                onEvolveSpecies: (_) {},
                onSelectSpecies: (MultiverseFerrisId id) =>
                    selectedSpecies = id,
              ),
            ),
          ),
        ),
      );

      // Shiny badge present
      expect(
        find.byKey(const Key('pocket_crabdex_dossier_shiny_badge')),
        findsOneWidget,
      );

      // Subpage 0 (BIO & EVO) active by default
      expect(find.byType(PocketCrabdexEvolutionCard), findsOneWidget);
      expect(find.byType(PocketCrabdexStatsCard), findsNothing);

      // Tap STATS & MOVES tab
      await tester.tap(find.byKey(const Key('pocket_crabdex_subtab_1')));
      await tester.pump();

      expect(find.byType(PocketCrabdexEvolutionCard), findsNothing);
      expect(find.byType(PocketCrabdexStatsCard), findsOneWidget);

      // Tap SELECT button to toggle back to BIO & EVO
      await tester
          .tap(find.byKey(const Key('pocket_crabdex_select_toggle_btn')));
      await tester.pump();

      expect(find.byType(PocketCrabdexEvolutionCard), findsOneWidget);
      expect(find.byType(PocketCrabdexStatsCard), findsNothing);
      expect(selectedSpecies, isNull);
    });
  });
}
