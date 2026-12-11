import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_multiverse_svg_painter.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_crabdex_stats_card.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_mart_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_spec_tree_view.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Pocket Crabs Screens Parity & D-Pad Sync Tests', () {
    testWidgets(
      'PocketCrabdexStatsCard Max HP matches battle _maxHpFor formula (baseHp + level * 6 + (stage - 1) * 18)',
      (WidgetTester tester) async {
        const MultiverseFerrisId species = MultiverseFerrisId.primeFerris;
        const int level = 10;
        const int stage = 2;
        const double permDefBonus = 0.20;
        const Set<PocketSpecNodeId> unlockedSpecs = <PocketSpecNodeId>{
          PocketSpecNodeId.aegisCarapace,
        };

        final int expectedBaseHp =
            species.baseHp + (level * 6) + (stage - 1) * 18;
        final int expectedMaxHp =
            (expectedBaseHp * (1.0 + permDefBonus + 0.25)).round();

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 400.0,
                height: 300.0,
                child: PocketCrabdexStatsCard(
                  species: species,
                  stage: stage,
                  level: level,
                  permDefBonus: permDefBonus,
                  unlockedSpecs: unlockedSpecs,
                ),
              ),
            ),
          ),
        );

        expect(find.text('HP'), findsOneWidget);
        expect(find.text('$expectedMaxHp'), findsOneWidget);
        expect(find.text('SPD'), findsOneWidget);
      },
    );

    testWidgets(
      'PocketSpecAndLeagueView syncs focused boss index on didUpdateWidget',
      (WidgetTester tester) async {
        int selectedTrainerIndex = 0;

        await tester.pumpWidget(
          StatefulBuilder(
            builder: (BuildContext context, StateSetter setState) {
              return MaterialApp(
                home: Scaffold(
                  body: Column(
                    children: <Widget>[
                      ElevatedButton(
                        key: const Key('advance_trainer_btn'),
                        onPressed: () =>
                            setState(() => selectedTrainerIndex = 2),
                        child: const Text('Next'),
                      ),
                      Expanded(
                        child: SizedBox(
                          width: 800.0,
                          height: 500.0,
                          child: PocketSpecAndLeagueView(
                            specPoints: 2,
                            unlockedSpecs: const <PocketSpecNodeId>{},
                            defeatedTrainerIds: const <String>{
                              'trainer_bea',
                              'trainer_kaito',
                            },
                            selectedTrainerIndex: selectedTrainerIndex,
                            onUnlockSpec: (_) {},
                            onChallengeTrainer: (_) {},
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              );
            },
          ),
        );

        expect(
          find.textContaining(RivalTrainerSpec.allTrainers[0].name),
          findsWidgets,
        );

        await tester.tap(find.byKey(const Key('advance_trainer_btn')));
        await tester.pump();

        expect(
          find.textContaining(RivalTrainerSpec.allTrainers[2].name),
          findsWidgets,
        );
      },
    );

    testWidgets(
      'PocketPowerupMartList syncs selectedIndex on didUpdateWidget and labels computeTokens as Shells',
      (WidgetTester tester) async {
        int selectedIdx = 0;

        await tester.pumpWidget(
          StatefulBuilder(
            builder: (BuildContext context, StateSetter setState) {
              return MaterialApp(
                home: Scaffold(
                  body: Column(
                    children: <Widget>[
                      ElevatedButton(
                        key: const Key('select_item_2_btn'),
                        onPressed: () => setState(() => selectedIdx = 2),
                        child: const Text('Select 2'),
                      ),
                      Expanded(
                        child: SizedBox(
                          width: 800.0,
                          height: 500.0,
                          child: PocketPowerupMartList(
                            items: BattleShopItemKind.values,
                            selectedIndex: selectedIdx,
                            computeTokens: 45,
                            onBuy: (_) {},
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              );
            },
          ),
        );

        expect(find.text('• 45 Shells'), findsOneWidget);
        expect(find.text('• 45 Sparks'), findsNothing);
        expect(
          find.textContaining('> ${BattleShopItemKind.values[0].name}:'),
          findsOneWidget,
        );

        await tester.tap(find.byKey(const Key('select_item_2_btn')));
        await tester.pump();

        expect(
          find.textContaining('> ${BattleShopItemKind.values[2].name}:'),
          findsOneWidget,
        );
      },
    );
  });
}
