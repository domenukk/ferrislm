import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/models/ferris_cosmetics.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_crabdex_view.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_postgame_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_spec_tree_view.dart';

Widget _buildPostgameTestApp({
  required Widget child,
  double width = 800,
  double height = 600,
}) {
  return MaterialApp(
    home: Scaffold(
      body: Center(
        child: SizedBox(
          width: width,
          height: height,
          child: child,
        ),
      ),
    ),
  );
}

void main() {
  group('L156.E.3: Champion Rematch League (+8 Levels & Rebuilt Rosters)', () {
    test('Rematch league unlock condition requires defeating champion Sammy',
        () {
      final Set<String> emptyDefeated = <String>{};
      expect(PocketRematchLeague.isUnlocked(emptyDefeated), isFalse);

      final Set<String> gymOnlyDefeated = <String>{
        'trainer_bea',
        'trainer_kaito',
        'trainer_sora',
        'trainer_graydon',
      };
      expect(PocketRematchLeague.isUnlocked(gymOnlyDefeated), isFalse);

      final Set<String> championDefeated = <String>{
        PocketRematchLeague.championTrainerId,
      };
      expect(PocketRematchLeague.isUnlocked(championDefeated), isTrue);
    });

    test(
        'Each of the 8 rematch trainers has exactly +8 levels over standard base level',
        () {
      const List<RivalTrainerSpec> standard = RivalTrainerSpec.allTrainers;
      const List<RivalTrainerSpec> rematch =
          PocketRematchLeague.rematchTrainers;

      expect(rematch.length, equals(standard.length));
      expect(rematch.length, equals(8));

      // Verify level scaling +8
      const List<int> expectedRematchLevels = <int>[
        14,
        16,
        18,
        20,
        22,
        23,
        24,
        26
      ];

      for (int i = 0; i < rematch.length; i++) {
        final RivalTrainerSpec std = standard[i];
        final RivalTrainerSpec rem = rematch[i];

        expect(
          rem.baseLevel,
          equals(std.baseLevel + PocketPostgameConstants.rematchLevelOffset),
          reason: 'Trainer $i (${rem.name}) level should be standard + 8',
        );
        expect(rem.baseLevel, equals(expectedRematchLevels[i]));
      }
    });

    test(
        'Rematch rosters feature rebuilt evolved teams and increased bounty rewards',
        () {
      const List<RivalTrainerSpec> standard = RivalTrainerSpec.allTrainers;
      const List<RivalTrainerSpec> rematch =
          PocketRematchLeague.rematchTrainers;

      for (int i = 0; i < rematch.length; i++) {
        final RivalTrainerSpec std = standard[i];
        final RivalTrainerSpec rem = rematch[i];

        // Rematch roster size should be at least as large as standard
        expect(rem.roster.length, greaterThanOrEqualTo(std.roster.length));
        // Rematch reward bucks are significantly higher than standard
        expect(rem.rewardBucks, greaterThan(std.rewardBucks));
        // Rematch id begins with rematch_
        expect(rem.id.startsWith('rematch_'), isTrue);
      }

      // Check Champion Sammy rematch has 5 rebuilt members
      final RivalTrainerSpec champRematch = rematch.last;
      expect(champRematch.id, equals('rematch_top4_sammy'));
      expect(champRematch.baseLevel, equals(26));
      expect(champRematch.roster.length, equals(5));
      expect(champRematch.roster, contains(MultiverseFerrisId.primeFerris));
    });

    test('Rematch ladder progression verifies step-by-step unlock order', () {
      final Set<String> defeated = <String>{
        PocketRematchLeague.championTrainerId,
      };

      // Initially, only rematch trainer 0 (Gym 1 rematch) is unlocked
      expect(PocketRematchLeague.isTrainerUnlocked(0, defeated), isTrue);
      expect(PocketRematchLeague.isTrainerUnlocked(1, defeated), isFalse);
      expect(PocketRematchLeague.nextUndefeatedIndex(defeated), equals(0));

      // Defeating rematch trainer 0 unlocks rematch trainer 1
      defeated.add(PocketRematchLeague.rematchTrainers[0].id);
      expect(PocketRematchLeague.isTrainerUnlocked(1, defeated), isTrue);
      expect(PocketRematchLeague.isTrainerUnlocked(2, defeated), isFalse);
      expect(PocketRematchLeague.nextUndefeatedIndex(defeated), equals(1));
      expect(PocketRematchLeague.defeatedCount(defeated), equals(1));
    });

    testWidgets(
        'PocketSpecAndLeagueView displays rematch toggle when champion defeated (Wide & Compact)',
        (WidgetTester tester) async {
      int challengedIndex = -1;
      int challengedRematchIndex = -1;

      // 1. Undefeated champion in wide mode -> no rematch toggle button
      await tester.pumpWidget(
        _buildPostgameTestApp(
          width: 800,
          height: 600,
          child: PocketSpecAndLeagueView(
            specPoints: 3,
            unlockedSpecs: const <PocketSpecNodeId>{},
            defeatedTrainerIds: const <String>{'trainer_bea'},
            selectedTrainerIndex: 0,
            onUnlockSpec: (_) {},
            onChallengeTrainer: (idx) => challengedIndex = idx,
            onChallengeRematchTrainer: (idx) => challengedRematchIndex = idx,
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('pocket_league_rematch_toggle_btn')),
          findsNothing);
      expect(find.textContaining('GYM LEAGUE & TOP 4'), findsOneWidget);

      // 2. Defeated champion -> rematch toggle button appears in wide mode
      final Set<String> beatenAll = <String>{
        'trainer_bea',
        'trainer_kaito',
        'trainer_sora',
        'trainer_graydon',
        'top4_jens',
        'top4_dario',
        'top4_demis',
        'top4_sammy',
      };

      await tester.pumpWidget(
        _buildPostgameTestApp(
          width: 800,
          height: 600,
          child: PocketSpecAndLeagueView(
            specPoints: 3,
            unlockedSpecs: const <PocketSpecNodeId>{},
            defeatedTrainerIds: beatenAll,
            selectedTrainerIndex: 0,
            onUnlockSpec: (_) {},
            onChallengeTrainer: (idx) => challengedIndex = idx,
            onChallengeRematchTrainer: (idx) => challengedRematchIndex = idx,
          ),
        ),
      );
      await tester.pumpAndSettle();

      final Finder toggleBtn =
          find.byKey(const Key('pocket_league_rematch_toggle_btn'));
      expect(toggleBtn, findsOneWidget);
      expect(find.text('STANDARD'), findsOneWidget);

      // Toggle to REMATCH (+8) mode
      await tester.tap(toggleBtn);
      await tester.pumpAndSettle();

      expect(find.text('REMATCH'), findsOneWidget);
      expect(find.textContaining('REMATCH LEAGUE (+8)'), findsOneWidget);
      expect(find.text('R-G#1'), findsOneWidget);

      // Tap to challenge rematch trainer 0
      final Finder challengeCardBtn =
          find.byKey(const Key('pocket_challenge_focused_rematch_trainer_bea'));
      expect(challengeCardBtn, findsOneWidget);
      await tester.tap(challengeCardBtn);
      await tester.pumpAndSettle();

      expect(challengedRematchIndex, equals(0));
      expect(challengedIndex, equals(-1));

      // 3. Compact mode: Subtab switching works
      await tester.pumpWidget(
        _buildPostgameTestApp(
          width: 360,
          height: 600,
          child: PocketSpecAndLeagueView(
            specPoints: 3,
            unlockedSpecs: const <PocketSpecNodeId>{},
            defeatedTrainerIds: beatenAll,
            selectedTrainerIndex: 0,
            onUnlockSpec: (_) {},
            onChallengeTrainer: (idx) => challengedIndex = idx,
            onChallengeRematchTrainer: (idx) => challengedRematchIndex = idx,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Subtab league button exists in compact mode
      final Finder subtabLeague =
          find.byKey(const Key('pocket_spec_subtab_league'));
      expect(subtabLeague, findsOneWidget);
      await tester.tap(subtabLeague);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('pocket_league_rematch_toggle_btn')),
          findsOneWidget);
    });
  });

  group('L156.E.3: Crabdex Completion Rewards (6 / 9 / 12 caught)', () {
    test('Milestone tiers have defined caught thresholds and spark rewards',
        () {
      expect(CrabdexMilestoneTier.sixCaught.requiredCaught, equals(6));
      expect(CrabdexMilestoneTier.sixCaught.sparksAwarded, equals(50));
      expect(CrabdexMilestoneTier.sixCaught.cosmeticRewardTitle, isNull);

      expect(CrabdexMilestoneTier.nineCaught.requiredCaught, equals(9));
      expect(CrabdexMilestoneTier.nineCaught.sparksAwarded, equals(100));
      expect(CrabdexMilestoneTier.nineCaught.cosmeticRewardTitle, isNull);

      expect(CrabdexMilestoneTier.twelveCaught.requiredCaught, equals(12));
      expect(CrabdexMilestoneTier.twelveCaught.sparksAwarded, equals(250));
      expect(
        CrabdexMilestoneTier.twelveCaught.cosmeticRewardTitle,
        equals('Crabdex Master Crown'),
      );
      expect(
        CrabdexMilestoneTier.twelveCaught.hatVariant,
        equals(FerrisHatVariant.rustCrown),
      );
    });

    test('Milestone eligibility tracks caught counts correctly', () {
      expect(CrabdexMilestoneTier.sixCaught.isEligible(5), isFalse);
      expect(CrabdexMilestoneTier.sixCaught.isEligible(6), isTrue);
      expect(CrabdexMilestoneTier.sixCaught.isEligible(12), isTrue);

      expect(CrabdexMilestoneTier.nineCaught.isEligible(8), isFalse);
      expect(CrabdexMilestoneTier.nineCaught.isEligible(9), isTrue);

      expect(CrabdexMilestoneTier.twelveCaught.isEligible(11), isFalse);
      expect(CrabdexMilestoneTier.twelveCaught.isEligible(12), isTrue);
    });

    testWidgets(
        'PocketCrabdexView renders milestone cards and triggers claim callbacks',
        (WidgetTester tester) async {
      CrabdexMilestoneTier? claimedTier;

      // 6 caught species
      final Set<MultiverseFerrisId> caught6 = <MultiverseFerrisId>{
        MultiverseFerrisId.primeFerris,
        MultiverseFerrisId.mechaFerris,
        MultiverseFerrisId.unsafeFerris,
        MultiverseFerrisId.chronoFerris,
        MultiverseFerrisId.magmaFerris,
        MultiverseFerrisId.cryoFerris,
      };

      await tester.pumpWidget(
        _buildPostgameTestApp(
          child: PocketCrabdexView(
            selectedSpecies: MultiverseFerrisId.primeFerris,
            seenSpecies: caught6,
            caughtSpecies: caught6,
            evolutionStages: const <MultiverseFerrisId, int>{},
            creatureLevels: const <MultiverseFerrisId, int>{},
            onSelectSpecies: (_) {},
            onEvolveSpecies: (_) {},
            onClaimMilestone: (tier) => claimedTier = tier,
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Check milestones row exists
      expect(find.byType(PocketCrabdexMilestonesRow), findsOneWidget);
      expect(
          find.byKey(const Key('pocket_crabdex_milestone_6')), findsOneWidget);
      expect(
          find.byKey(const Key('pocket_crabdex_milestone_9')), findsOneWidget);
      expect(
          find.byKey(const Key('pocket_crabdex_milestone_12')), findsOneWidget);

      // Milestone 6 is eligible -> claim button exists
      final Finder claim6Btn = find.byKey(const Key('pocket_crabdex_claim_6'));
      expect(claim6Btn, findsOneWidget);

      // Milestone 9 & 12 are not yet eligible -> no claim button
      expect(find.byKey(const Key('pocket_crabdex_claim_9')), findsNothing);
      expect(find.byKey(const Key('pocket_crabdex_claim_12')), findsNothing);

      // Tap claim 6
      await tester.tap(claim6Btn);
      await tester.pumpAndSettle();

      expect(claimedTier, equals(CrabdexMilestoneTier.sixCaught));
      // After claim, should show claimed status
      expect(find.text('✓ CLAIMED'), findsOneWidget);

      // Now test complete 12 caught Crabdex
      final Set<MultiverseFerrisId> all12 = MultiverseFerrisId.values.toSet();
      CrabdexMilestoneTier? claimed12Tier;

      await tester.pumpWidget(
        _buildPostgameTestApp(
          child: PocketCrabdexView(
            selectedSpecies: MultiverseFerrisId.primeFerris,
            seenSpecies: all12,
            caughtSpecies: all12,
            claimedMilestones: const <CrabdexMilestoneTier>{
              CrabdexMilestoneTier.sixCaught,
              CrabdexMilestoneTier.nineCaught,
            },
            evolutionStages: const <MultiverseFerrisId, int>{},
            creatureLevels: const <MultiverseFerrisId, int>{},
            onSelectSpecies: (_) {},
            onEvolveSpecies: (_) {},
            onClaimMilestone: (tier) => claimed12Tier = tier,
          ),
        ),
      );
      await tester.pumpAndSettle();

      final Finder claim12Btn =
          find.byKey(const Key('pocket_crabdex_claim_12'));
      expect(claim12Btn, findsOneWidget);

      await tester.tap(claim12Btn);
      await tester.pumpAndSettle();

      expect(claimed12Tier, equals(CrabdexMilestoneTier.twelveCaught));
      expect(
        claimed12Tier?.cosmeticRewardTitle,
        equals('Crabdex Master Crown'),
      );
      expect(claimed12Tier?.sparksAwarded, equals(250));
    });
  });

  group('L156.E.3: Seeded Shiny Variant & Crabdex Gold Star Mark', () {
    test('PocketShinyHelper computes deterministic encounter hashes', () {
      const int seed = 42;
      const MultiverseFerrisId species = MultiverseFerrisId.primeFerris;
      const int encounter = 10;

      final int hash1 =
          PocketShinyHelper.computeShinyHash(seed, species, encounter);
      final int hash2 =
          PocketShinyHelper.computeShinyHash(seed, species, encounter);
      expect(hash1, equals(hash2));

      final int diffEncounterHash =
          PocketShinyHelper.computeShinyHash(seed, species, encounter + 1);
      expect(hash1, isNot(equals(diffEncounterHash)));
    });

    test('PocketShinyHelper produces both true and false deterministically',
        () {
      int shinyCount = 0;
      const int totalTrials = 128;
      const int seed = 1337;

      for (int i = 0; i < totalTrials; i++) {
        if (PocketShinyHelper.isShinyEncounter(
          seed,
          MultiverseFerrisId.primeFerris,
          i,
          probabilityDenominator: 16,
        )) {
          shinyCount++;
        }
      }

      // Over 128 trials with 1/16 rate, we expect roughly 4 to 12 shinies
      expect(shinyCount, greaterThan(0));
      expect(shinyCount, lessThan(totalTrials));
    });

    testWidgets(
        'PocketCrabdexView renders shiny mark on preview, list row, and dossier (Wide & Compact)',
        (WidgetTester tester) async {
      const species = MultiverseFerrisId.primeFerris;
      final Set<MultiverseFerrisId> caught = <MultiverseFerrisId>{species};
      final Set<MultiverseFerrisId> shinySet = <MultiverseFerrisId>{species};

      // 1. Wide mode with shiny species: Preview, List Row, and Dossier are all visible
      await tester.pumpWidget(
        _buildPostgameTestApp(
          width: 800,
          height: 600,
          child: PocketCrabdexView(
            selectedSpecies: species,
            seenSpecies: caught,
            caughtSpecies: caught,
            shinyCaughtSpecies: shinySet,
            evolutionStages: const <MultiverseFerrisId, int>{},
            creatureLevels: const <MultiverseFerrisId, int>{},
            onSelectSpecies: (_) {},
            onEvolveSpecies: (_) {},
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verify preview banner shiny mark
      expect(find.byKey(const Key('pocket_crabdex_preview_shiny_mark')),
          findsOneWidget);

      // Verify list row tile shiny mark
      expect(
        find.byKey(Key('pocket_crabdex_shiny_mark_${species.wireName}')),
        findsOneWidget,
      );

      // Verify dossier shiny badge (visible immediately in wide mode)
      expect(find.byKey(const Key('pocket_crabdex_dossier_shiny_badge')),
          findsOneWidget);
      expect(find.text(PocketShinyHelper.shinyBadgeLabel), findsOneWidget);

      // 2. Compact mode: Open dossier button opens full dossier with shiny badge
      await tester.pumpWidget(
        _buildPostgameTestApp(
          width: 360,
          height: 600,
          child: PocketCrabdexView(
            selectedSpecies: species,
            seenSpecies: caught,
            caughtSpecies: caught,
            shinyCaughtSpecies: shinySet,
            evolutionStages: const <MultiverseFerrisId, int>{},
            creatureLevels: const <MultiverseFerrisId, int>{},
            onSelectSpecies: (_) {},
            onEvolveSpecies: (_) {},
          ),
        ),
      );
      await tester.pumpAndSettle();

      final Finder openDossierBtn =
          find.byKey(const Key('pocket_crabdex_open_dossier_btn'));
      expect(openDossierBtn, findsOneWidget);
      await tester.tap(openDossierBtn);
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('pocket_crabdex_dossier_shiny_badge')),
          findsOneWidget);

      // Tap back button
      final Finder backBtn = find.byKey(const Key('pocket_crabdex_back_btn'));
      expect(backBtn, findsOneWidget);
      await tester.tap(backBtn);
      await tester.pumpAndSettle();

      // 3. Without shiny
      await tester.pumpWidget(
        _buildPostgameTestApp(
          width: 800,
          height: 600,
          child: PocketCrabdexView(
            selectedSpecies: species,
            seenSpecies: caught,
            caughtSpecies: caught,
            shinyCaughtSpecies: const <MultiverseFerrisId>{},
            evolutionStages: const <MultiverseFerrisId, int>{},
            creatureLevels: const <MultiverseFerrisId, int>{},
            onSelectSpecies: (_) {},
            onEvolveSpecies: (_) {},
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('pocket_crabdex_dossier_shiny_badge')),
          findsNothing);
      expect(find.byKey(const Key('pocket_crabdex_preview_shiny_mark')),
          findsNothing);
    });
  });
}
