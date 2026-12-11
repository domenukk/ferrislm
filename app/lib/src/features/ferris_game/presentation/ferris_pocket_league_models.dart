import 'package:flutter/material.dart';

import 'ferris_pocket_models.dart';

/// League tier distinguishing Regional Gyms (#1-#4) from The Top 4 Silicon Pantheon (#5-#8).
enum TrainerLeagueTier {
  regionalGym(label: 'REGIONAL GYM'),
  topFour(label: 'THE TOP 4'),
  champion(label: 'TOP 4 CHAMPION');

  final String label;
  const TrainerLeagueTier({required this.label});
}

/// Custom 8-bit portrait & parody crest style for Gym Masters and The Top 4.
enum TrainerPortraitKind {
  vaswaniDash,
  wauwobotTux,
  daoLlamaHerder,
  graydonArch,
  jensLeatherJacket,
  darioConstitutional,
  demisAlphaKnight,
  sammyWorldOrb,
}

/// Gym Master or Top-4 Silicon Pantheon Founder definition.
@immutable
class RivalTrainerSpec {
  final String id;
  final String name;
  final String title;
  final String badgeName;
  final String introQuote;
  final TrainerLeagueTier tier;
  final TrainerPortraitKind portrait;
  final Color accentColor;
  final int baseLevel;
  final int rewardBucks;
  final List<MultiverseFerrisId> roster;

  const RivalTrainerSpec({
    required this.id,
    required this.name,
    required this.title,
    required this.badgeName,
    required this.introQuote,
    required this.tier,
    required this.portrait,
    required this.accentColor,
    required this.baseLevel,
    required this.rewardBucks,
    required this.roster,
  });

  bool get isTopFour =>
      tier == TrainerLeagueTier.topFour || tier == TrainerLeagueTier.champion;

  /// Returns true if this boss encounter is unlocked based on preceding bosses defeated.
  bool isUnlocked(Set<String> defeatedTrainerIds) {
    final int myIndex =
        allTrainers.indexWhere((RivalTrainerSpec t) => t.id == id);
    if (myIndex <= 0) return true;
    for (int i = 0; i < myIndex; i++) {
      if (!defeatedTrainerIds.contains(allTrainers[i].id)) {
        return false;
      }
    }
    return true;
  }

  /// Returns true if this boss has already been defeated.
  bool isDefeated(Set<String> defeatedTrainerIds) =>
      defeatedTrainerIds.contains(id);

  /// Helper verifying whether trainer at [index] is unlocked in the boss ladder.
  static bool isTrainerUnlocked(int index, Set<String> defeatedTrainerIds) {
    if (index <= 0) return true;
    final int clamped = index.clamp(0, allTrainers.length - 1);
    for (int i = 0; i < clamped; i++) {
      if (!defeatedTrainerIds.contains(allTrainers[i].id)) {
        return false;
      }
    }
    return true;
  }

  /// Number of defeated standard Silicon League bosses (Gyms #1-#4 + Top 4).
  static int defeatedCount(Set<String> defeatedTrainerIds) {
    int count = 0;
    for (final RivalTrainerSpec t in allTrainers) {
      if (defeatedTrainerIds.contains(t.id)) {
        count++;
      }
    }
    return count;
  }

  /// Finds the next undefeated unlocked trainer index on the ladder.
  static int nextUndefeatedIndex(Set<String> defeatedTrainerIds) {
    for (int i = 0; i < allTrainers.length; i++) {
      if (!defeatedTrainerIds.contains(allTrainers[i].id)) {
        return i;
      }
    }
    return allTrainers.length - 1;
  }

  static const List<RivalTrainerSpec> allTrainers = <RivalTrainerSpec>[
    // === 4 REGIONAL GYM MASTERS ===
    RivalTrainerSpec(
      id: 'trainer_bea',
      name: 'VASWANI & DASH',
      title: 'GYM 1 • Attention & Flutter Dojo',
      badgeName: 'IMPELLER BADGE',
      introQuote:
          'ATTENTION IS ALL YOU NEED! CAN YOUR CRAB KEEP UP WITH 120FPS DART?',
      tier: TrainerLeagueTier.regionalGym,
      portrait: TrainerPortraitKind.vaswaniDash,
      accentColor: Color(0xFF38BDF8),
      baseLevel: 6,
      rewardBucks: 110,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.cryoFerris,
        MultiverseFerrisId.dartRaptor,
      ],
    ),
    RivalTrainerSpec(
      id: 'trainer_kaito',
      name: 'WAUWOBOT & TUX',
      title: 'GYM 2 • 38C3 & eBPF Ring-0 Sanctum',
      badgeName: 'BLINKEN BADGE',
      introQuote:
          'ALL CREATURES WELCOME IN RING-0! MY EBPF TUX-EMPEROR VERIFIES EVERY MOVE!',
      tier: TrainerLeagueTier.regionalGym,
      portrait: TrainerPortraitKind.wauwobotTux,
      accentColor: Color(0xFFA855F7),
      baseLevel: 8,
      rewardBucks: 155,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.unsafeFerris,
        MultiverseFerrisId.kernelPenguin,
      ],
    ),
    RivalTrainerSpec(
      id: 'trainer_sora',
      name: 'DAO & HERDER GEORGI',
      title: 'GYM 3 • 4-Bit GGUF Alpaca Ranch',
      badgeName: 'GGUF-ROPE BADGE',
      introQuote:
          'WE QUANTIZED A 70B TENSOR LLAMA INTO 4-BIT RAM! WATCH FOR THE SPIT BEAM!',
      tier: TrainerLeagueTier.regionalGym,
      portrait: TrainerPortraitKind.daoLlamaHerder,
      accentColor: Color(0xFFF59E0B),
      baseLevel: 10,
      rewardBucks: 210,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.tensorLlama,
        MultiverseFerrisId.shogunFerris,
      ],
    ),
    RivalTrainerSpec(
      id: 'trainer_graydon',
      name: 'SAGE GRAYDON',
      title: 'GYM 4 • Arch-Compiler Sanctum',
      badgeName: 'BORROW BADGE',
      introQuote:
          'FEARLESS CONCURRENCY MEETS ZERO-COST ABSTRACTIONS! PROVE YOUR LIFETIMES!',
      tier: TrainerLeagueTier.regionalGym,
      portrait: TrainerPortraitKind.graydonArch,
      accentColor: Color(0xFFFF6B35),
      baseLevel: 12,
      rewardBucks: 280,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.channelGopher,
        MultiverseFerrisId.magmaFerris,
        MultiverseFerrisId.primeFerris,
      ],
    ),

    // === THE TOP 4: SILICON PANTHEON (Affectionate Tech/AI Founder Parodies) ===
    RivalTrainerSpec(
      id: 'top4_jens',
      name: 'FORGEFATHER JENS',
      title: 'TOP 4 #1 • Leather-Jacket Wafer Titan',
      badgeName: 'SPATULA-DIE CREST',
      introQuote:
          'THE MORE PEARLS YOU SPEND, THE MORE YOU SAVE! PULLED FRESH FROM MY KITCHEN OVEN!',
      tier: TrainerLeagueTier.topFour,
      portrait: TrainerPortraitKind.jensLeatherJacket,
      accentColor: Color(0xFF84CC16),
      baseLevel: 14,
      rewardBucks: 380,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.mechaFerris,
        MultiverseFerrisId.magmaFerris,
        MultiverseFerrisId.channelGopher,
      ],
    ),
    RivalTrainerSpec(
      id: 'top4_dario',
      name: 'ABBOT DARIO',
      title: 'TOP 4 #2 • Constitutional Scroll Monk',
      badgeName: 'SUNBURST SCROLL',
      introQuote:
          'OUR CONSTITUTIONAL LLAMA IS HELPFUL, HONEST & REFUSES TO LOSE THIS DUEL!',
      tier: TrainerLeagueTier.topFour,
      portrait: TrainerPortraitKind.darioConstitutional,
      accentColor: Color(0xFFD97757),
      baseLevel: 15,
      rewardBucks: 440,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.tensorLlama,
        MultiverseFerrisId.chronoFerris,
        MultiverseFerrisId.kernelPenguin,
      ],
    ),
    RivalTrainerSpec(
      id: 'top4_demis',
      name: 'SIR DEMIS',
      title: 'TOP 4 #3 • Alpha-Knight Polymath',
      badgeName: 'HELIX-GO CREST',
      introQuote:
          'FIRST SOLVE POCKET CRABS, THEN FOLD EVERY PROTEIN IN THE REEF! MOVE 37!',
      tier: TrainerLeagueTier.topFour,
      portrait: TrainerPortraitKind.demisAlphaKnight,
      accentColor: Color(0xFF3B82F6),
      baseLevel: 16,
      rewardBucks: 520,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.dartRaptor,
        MultiverseFerrisId.astralFerris,
        MultiverseFerrisId.cryoFerris,
      ],
    ),
    RivalTrainerSpec(
      id: 'top4_sammy',
      name: 'CHAIRMAN SAMMY',
      title: 'TOP 4 CHAMPION • Chrome World-Orb',
      badgeName: 'WORLD-ORB CROWN',
      introQuote:
          'FEEL THE AGI! GAZE INTO MY CHROME ORB AND RAISE 7 TRILLION TIDE PEARLS!',
      tier: TrainerLeagueTier.champion,
      portrait: TrainerPortraitKind.sammyWorldOrb,
      accentColor: Color(0xFF10B981),
      baseLevel: 18,
      rewardBucks: 700,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.tensorLlama,
        MultiverseFerrisId.unsafeFerris,
        MultiverseFerrisId.dartRaptor,
        MultiverseFerrisId.astralFerris,
      ],
    ),
  ];
}

/// 3-Branch Talent / Specialization Tree for Pocket Crabs progression.
enum PocketSpecBranch {
  borrowAegis(
    label: 'BORROW AEGIS',
    subtitle: 'Defense • Regen • Last Stand',
    color: Color(0xFF16A34A),
  ),
  tensorStriker(
    label: 'SIMD STRIKER',
    subtitle: 'Crit • Overdrive • Special Move',
    color: Color(0xFFEA580C),
  ),
  fieldResearch(
    label: 'QUANT FIELD',
    subtitle: 'Catch • 2x XP • Evolution',
    color: Color(0xFF2563EB),
  );

  final String label;
  final String subtitle;
  final Color color;
  const PocketSpecBranch({
    required this.label,
    required this.subtitle,
    required this.color,
  });
}

/// Unlockable Spec Tree Talent Nodes (3 branches × 2 tiers = 6 high-impact nodes).
enum PocketSpecNodeId {
  aegisCarapace(
    branch: PocketSpecBranch.borrowAegis,
    tier: 1,
    costSp: 1,
    title: 'LIFETIME SHIELD (&T)',
    shortEffect: '+25% Max HP & DEF + 10% Regen',
  ),
  aegisDropGuard(
    branch: PocketSpecBranch.borrowAegis,
    tier: 2,
    costSp: 2,
    title: 'DROP(&MUT) AEGIS',
    shortEffect: 'Survive lethal hit at 1 HP & reflect 25%',
  ),
  strikerFlashCrit(
    branch: PocketSpecBranch.tensorStriker,
    tier: 1,
    costSp: 1,
    title: 'FLASH-ATTN CRIT',
    shortEffect: '+28% Attack Power & +55% Overdrive/hit',
  ),
  strikerUltimateAwaken(
    branch: PocketSpecBranch.tensorStriker,
    tier: 2,
    costSp: 2,
    title: 'MOE ULTIMATE AWAKEN',
    shortEffect: 'Unlocks 4th Special Move on all!',
  ),
  fieldMagnetPod(
    branch: PocketSpecBranch.fieldResearch,
    tier: 1,
    costSp: 1,
    title: 'FAIRYDUST LORA MAGNET',
    shortEffect: '+12% Catch Rate, 2x XP & +50% Bucks',
  ),
  fieldSovereignEvolve(
    branch: PocketSpecBranch.fieldResearch,
    tier: 2,
    costSp: 2,
    title: 'SOVEREIGN EVOLUTION',
    shortEffect: 'Evolves all caught creatures +1 Stage!',
  );

  final PocketSpecBranch branch;
  final int tier;
  final int costSp;
  final String title;
  final String shortEffect;

  const PocketSpecNodeId({
    required this.branch,
    required this.tier,
    required this.costSp,
    required this.title,
    required this.shortEffect,
  });

  /// Returns the Tier-1 prerequisite node for a Tier-2 talent, or `null` for Tier-1 nodes.
  PocketSpecNodeId? get prerequisite {
    if (tier <= 1) return null;
    for (final PocketSpecNodeId candidate in PocketSpecNodeId.values) {
      if (candidate.branch == branch && candidate.tier == tier - 1) {
        return candidate;
      }
    }
    return null;
  }

  /// Nullable lookup by enum name for safe save hydration.
  static PocketSpecNodeId? tryParseName(String name) {
    for (final PocketSpecNodeId node in PocketSpecNodeId.values) {
      if (node.name == name) {
        return node;
      }
    }
    return null;
  }
}

/// Powerup Shop item purchasable with Shell-Bucks (`$B`) won from battles.
enum BattleShopItemKind {
  kelpPotion(
    id: 'kelp_potion',
    name: 'KELP TONIC',
    costBucks: 40,
    shortEffect: '100% Party HP + 2 Field Tonics',
  ),
  masterCrabPod(
    id: 'master_pod',
    name: 'FAIRYDUST ROCKET POD',
    costBucks: 65,
    shortEffect: '+3 Pods & +12% Catch Rate (Max +35%)',
  ),
  zeroCostPlating(
    id: 'zero_cost_armor',
    name: 'BLINKENLIGHTS SHIELD',
    costBucks: 110,
    shortEffect: 'Permanent DEF & Max HP (Max +60%, 5 Ranks)',
  ),
  simdOverclockChip(
    id: 'simd_overclock',
    name: 'FOCUS PRISM CHIP',
    costBucks: 130,
    shortEffect: 'Permanent ATK & +1 SP (Max +80%, 5 Ranks)',
  );

  static const int maxStatUpgradeSteps = 5;
  static const double atkBonusStep = 0.25;
  static const double defBonusStep = 0.20;
  static const double maxPermAtkBonus = 0.80;
  static const double maxPermDefBonus = 0.60;
  static const double statUpgradeEscalationRate = 0.50;
  static const double _stepComparisonEpsilon = 1e-6;

  static const List<double> atkStepIncrements = <double>[
    0.25,
    0.20,
    0.15,
    0.10,
    0.10,
  ];
  static const List<double> defStepIncrements = <double>[
    0.20,
    0.15,
    0.12,
    0.08,
    0.05,
  ];

  final String id;
  final String name;
  final int costBucks;
  final String shortEffect;

  const BattleShopItemKind({
    required this.id,
    required this.name,
    required this.costBucks,
    required this.shortEffect,
  });

  /// Returns the diminishing stat delta for the next purchase at [stepCount].
  double bonusIncrementForStep(int stepCount) {
    final List<double> increments = switch (this) {
      BattleShopItemKind.simdOverclockChip => atkStepIncrements,
      BattleShopItemKind.zeroCostPlating => defStepIncrements,
      BattleShopItemKind.kelpPotion ||
      BattleShopItemKind.masterCrabPod =>
        const <double>[],
    };
    if (stepCount < 0 || stepCount >= increments.length) {
      return 0.0;
    }
    return increments[stepCount];
  }

  /// Derives completed diminishing upgrade rank from persisted [currentBonus].
  int completedStepsForBonus(double currentBonus) {
    final List<double> increments = switch (this) {
      BattleShopItemKind.simdOverclockChip => atkStepIncrements,
      BattleShopItemKind.zeroCostPlating => defStepIncrements,
      BattleShopItemKind.kelpPotion ||
      BattleShopItemKind.masterCrabPod =>
        const <double>[],
    };
    if (increments.isEmpty || !currentBonus.isFinite || currentBonus <= 0.0) {
      return 0;
    }
    double cumulative = 0.0;
    int steps = 0;
    for (final double inc in increments) {
      cumulative += inc;
      if (currentBonus + _stepComparisonEpsilon >= cumulative) {
        steps++;
      } else {
        break;
      }
    }
    return steps.clamp(0, maxStatUpgradeSteps);
  }

  /// Returns the escalated price for stat upgrade items based on current [stepCount].
  int costForStep(int stepCount) {
    if (this != BattleShopItemKind.zeroCostPlating &&
        this != BattleShopItemKind.simdOverclockChip) {
      return costBucks;
    }
    final int clampedStep = stepCount.clamp(0, maxStatUpgradeSteps);
    return (costBucks * (1.0 + clampedStep * statUpgradeEscalationRate))
        .round();
  }
}

/// Visual lock badge and icon displayed on locked boss ladder entries (`L156.E.2`).
class PocketBossLockBadge extends StatelessWidget {
  final bool isUnlocked;
  final bool isDefeated;
  final Color accentColor;

  const PocketBossLockBadge({
    super.key,
    required this.isUnlocked,
    required this.isDefeated,
    this.accentColor = const Color(0xFFFACC15),
  });

  @override
  Widget build(BuildContext context) {
    if (!isUnlocked) {
      return Container(
        key: const Key('pocket_boss_locked_badge'),
        padding: const EdgeInsets.symmetric(horizontal: 5.0, vertical: 2.0),
        decoration: BoxDecoration(
          color: const Color(0xFF1E293B),
          border: Border.all(color: const Color(0xFFDC2626), width: 1.5),
        ),
        child: const Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(Icons.lock, size: 11.0, color: Color(0xFFFCA5A5)),
            SizedBox(width: 3.5),
            Text(
              'LOCKED',
              style: TextStyle(
                fontSize: 9.0,
                fontWeight: FontWeight.w900,
                color: Color(0xFFFCA5A5),
                letterSpacing: 0.5,
              ),
            ),
          ],
        ),
      );
    }
    if (isDefeated) {
      return Container(
        key: const Key('pocket_boss_defeated_badge'),
        padding: const EdgeInsets.symmetric(horizontal: 5.0, vertical: 2.0),
        decoration: BoxDecoration(
          color: const Color(0xFF16A34A),
          border: Border.all(color: Colors.white, width: 1.2),
        ),
        child: const Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(Icons.check, size: 11.0, color: Colors.white),
            SizedBox(width: 3.5),
            Text(
              'DEFEATED',
              style: TextStyle(
                fontSize: 9.0,
                fontWeight: FontWeight.w900,
                color: Colors.white,
                letterSpacing: 0.5,
              ),
            ),
          ],
        ),
      );
    }
    return Container(
      key: const Key('pocket_boss_ready_badge'),
      padding: const EdgeInsets.symmetric(horizontal: 5.0, vertical: 2.0),
      decoration: BoxDecoration(
        color: accentColor,
        border: Border.all(color: const Color(0xFF101810), width: 1.2),
      ),
      child: const Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(Icons.play_arrow, size: 11.0, color: Color(0xFF101810)),
          SizedBox(width: 3.5),
          Text(
            'CHALLENGE',
            style: TextStyle(
              fontSize: 9.0,
              fontWeight: FontWeight.w900,
              color: Color(0xFF101810),
              letterSpacing: 0.5,
            ),
          ),
        ],
      ),
    );
  }
}

/// Renders an entry in the Boss Ladder (Gym 1..4 -> Top 4 -> Champion).
/// Shows lock icon and locked badge when preceding bosses have not been defeated.
class PocketBossLadderCard extends StatelessWidget {
  final int index;
  final RivalTrainerSpec trainer;
  final bool isUnlocked;
  final bool isDefeated;
  final bool isSelected;
  final VoidCallback? onTap;

  const PocketBossLadderCard({
    super.key,
    required this.index,
    required this.trainer,
    required this.isUnlocked,
    required this.isDefeated,
    this.isSelected = false,
    this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    final String tierTag = trainer.isTopFour
        ? (trainer.tier == TrainerLeagueTier.champion
            ? 'CHAMPION'
            : 'TOP 4 #${index - 3}')
        : 'GYM #${index + 1}';

    return GestureDetector(
      key: Key('pocket_boss_ladder_card_${trainer.id}'),
      behavior: HitTestBehavior.opaque,
      onTap: onTap,
      child: Container(
        margin: const EdgeInsets.symmetric(vertical: 2.5),
        padding: const EdgeInsets.symmetric(horizontal: 7.0, vertical: 4.5),
        decoration: BoxDecoration(
          color: isSelected
              ? const Color(0xFFFEF9C3)
              : (!isUnlocked
                  ? const Color(0xFFE2E8F0)
                  : (isDefeated
                      ? const Color(0xFFE5F2D0)
                      : const Color(0xFFF8FCEF))),
          border: Border.all(
            color: isSelected
                ? const Color(0xFFB45309)
                : (!isUnlocked
                    ? const Color(0xFF94A3B8)
                    : const Color(0xFF101810)),
            width: isSelected ? 2.0 : 1.4,
          ),
        ),
        child: Row(
          children: <Widget>[
            Text(
              tierTag,
              style: TextStyle(
                fontSize: 10.0,
                fontWeight: FontWeight.w900,
                color: !isUnlocked
                    ? const Color(0xFF64748B)
                    : const Color(0xFF101810),
              ),
            ),
            const SizedBox(width: 8.0),
            Expanded(
              child: Text(
                trainer.name,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 11.0,
                  fontWeight: FontWeight.w800,
                  color: !isUnlocked
                      ? const Color(0xFF64748B)
                      : const Color(0xFF101810),
                ),
              ),
            ),
            const SizedBox(width: 6.0),
            PocketBossLockBadge(
              isUnlocked: isUnlocked,
              isDefeated: isDefeated,
              accentColor: trainer.accentColor,
            ),
          ],
        ),
      ),
    );
  }
}
