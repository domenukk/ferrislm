import 'package:flutter/material.dart';

import '../../../core/models/ferris_cosmetics.dart';
import 'ferris_pocket_models.dart';
import 'ferris_pocket_rpg_widgets.dart';

/// Post-game constants for the Champion Rematch League, Crabdex Milestones, and Shiny mechanics.
abstract final class PocketPostgameConstants {
  static const int rematchLevelOffset = 8;
  static const int shinyProbabilityDenominator = 16;
  static const int milestone6Threshold = 6;
  static const int milestone9Threshold = 9;
  static const int milestone12Threshold = 12;

  static const int milestone6Sparks = 50;
  static const int milestone9Sparks = 100;
  static const int milestone12Sparks = 250;

  static const String crabdexCrownTitle = 'Crabdex Master Crown';
  static const String championTrainerId = 'top4_sammy';

  static const Color shinyGold = Color(0xFFFACC15);
  static const Color shinyGoldDeep = Color(0xFFEAB308);
  static const Color rematchPurple = Color(0xFFA855F7);
  static const Color rematchPurpleDark = Color(0xFF7E22CE);
  static const Color milestoneCream = PocketRpgPalette.cream;
  static const Color claimedMint = PocketRpgPalette.caughtMintBg;
}

/// Champion Rematch League data and progression logic (+8 levels and rebuilt rosters).
abstract final class PocketRematchLeague {
  static const String championTrainerId =
      PocketPostgameConstants.championTrainerId;
  static const int levelOffset = PocketPostgameConstants.rematchLevelOffset;

  /// Rematch league unlocks once the Champion (Chairman Sammy) is defeated in the Silicon League.
  static bool isUnlocked(Set<String> defeatedTrainerIds) =>
      defeatedTrainerIds.contains(championTrainerId);

  /// Helper verifying whether rematch trainer at [index] is unlocked in the post-game ladder.
  static bool isTrainerUnlocked(int index, Set<String> defeatedTrainerIds) {
    if (!isUnlocked(defeatedTrainerIds)) return false;
    if (index <= 0) return true;
    final int clamped = index.clamp(0, rematchTrainers.length - 1);
    for (int i = 0; i < clamped; i++) {
      if (!defeatedTrainerIds.contains(rematchTrainers[i].id)) {
        return false;
      }
    }
    return true;
  }

  /// Finds the next undefeated rematch trainer index on the post-game ladder.
  static int nextUndefeatedIndex(Set<String> defeatedTrainerIds) {
    for (int i = 0; i < rematchTrainers.length; i++) {
      if (!defeatedTrainerIds.contains(rematchTrainers[i].id)) {
        return i;
      }
    }
    return rematchTrainers.length - 1;
  }

  /// Number of defeated rematch trainers.
  static int defeatedCount(Set<String> defeatedTrainerIds) {
    int count = 0;
    for (final RivalTrainerSpec t in rematchTrainers) {
      if (defeatedTrainerIds.contains(t.id)) {
        count++;
      }
    }
    return count;
  }

  /// The 8 Champion Rematch League trainers scaled by +8 levels with rebuilt rosters.
  static const List<RivalTrainerSpec> rematchTrainers = <RivalTrainerSpec>[
    // Gym 1 Rematch (6 + 8 = 14)
    RivalTrainerSpec(
      id: 'rematch_trainer_bea',
      name: 'VASWANI & DASH+',
      title: 'REMATCH GYM 1 • Advanced Impeller & Hot-Reload',
      badgeName: 'IMPELLER BADGE+',
      introQuote:
          'ATTENTION IS ALL YOU NEED! AOT DART PIPELINE COMPILED AT FULL 120FPS!',
      tier: TrainerLeagueTier.regionalGym,
      portrait: TrainerPortraitKind.vaswaniDash,
      accentColor: Color(0xFF38BDF8),
      baseLevel: 14,
      rewardBucks: 300,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.cryoFerris,
        MultiverseFerrisId.dartRaptor,
        MultiverseFerrisId.primeFerris,
      ],
    ),
    // Gym 2 Rematch (8 + 8 = 16)
    RivalTrainerSpec(
      id: 'rematch_trainer_kaito',
      name: 'WAUWOBOT & TUX+',
      title: 'REMATCH GYM 2 • Ring-0 JIT & Kernel Overdrive',
      badgeName: 'BLINKEN BADGE+',
      introQuote:
          'EBPF ENGINE RE-COMPILED AT RING-0! MAXIMUM VERIFICATION ENFORCED!',
      tier: TrainerLeagueTier.regionalGym,
      portrait: TrainerPortraitKind.wauwobotTux,
      accentColor: Color(0xFFA855F7),
      baseLevel: 16,
      rewardBucks: 380,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.unsafeFerris,
        MultiverseFerrisId.kernelPenguin,
        MultiverseFerrisId.channelGopher,
      ],
    ),
    // Gym 3 Rematch (10 + 8 = 18)
    RivalTrainerSpec(
      id: 'rematch_trainer_sora',
      name: 'DAO & HERDER GEORGI+',
      title: 'REMATCH GYM 3 • FP16 Unquantized Tensor Alpaca',
      badgeName: 'GGUF-ROPE BADGE+',
      introQuote:
          'UNQUANTIZED 16-BIT TENSORS UNLEASHED! FEEL FULL PRECISION INFERENCE!',
      tier: TrainerLeagueTier.regionalGym,
      portrait: TrainerPortraitKind.daoLlamaHerder,
      accentColor: Color(0xFFF59E0B),
      baseLevel: 18,
      rewardBucks: 480,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.tensorLlama,
        MultiverseFerrisId.shogunFerris,
        MultiverseFerrisId.magmaFerris,
      ],
    ),
    // Gym 4 Rematch (12 + 8 = 20)
    RivalTrainerSpec(
      id: 'rematch_trainer_graydon',
      name: 'SAGE GRAYDON+',
      title: 'REMATCH GYM 4 • Arch-Compiler Supreme',
      badgeName: 'BORROW BADGE+',
      introQuote:
          'FEARLESS CONCURRENCY LEVEL 20: ZERO DRIFT, MAXIMUM RUNTIME ACCELERATION!',
      tier: TrainerLeagueTier.regionalGym,
      portrait: TrainerPortraitKind.graydonArch,
      accentColor: Color(0xFFFF6B35),
      baseLevel: 20,
      rewardBucks: 600,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.channelGopher,
        MultiverseFerrisId.magmaFerris,
        MultiverseFerrisId.primeFerris,
        MultiverseFerrisId.chronoFerris,
      ],
    ),
    // Top 4 #1 Rematch (14 + 8 = 22)
    RivalTrainerSpec(
      id: 'rematch_top4_jens',
      name: 'FORGEFATHER JENS+',
      title: 'REMATCH TOP 4 #1 • Ultra-Dense Silicon Die Titan',
      badgeName: 'SPATULA-DIE CREST+',
      introQuote:
          'NEW DIE ARCHITECTURE SHIPPED! OVERCLOCKED CORES FRESH OFF THE WAFER FAB!',
      tier: TrainerLeagueTier.topFour,
      portrait: TrainerPortraitKind.jensLeatherJacket,
      accentColor: Color(0xFF84CC16),
      baseLevel: 22,
      rewardBucks: 750,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.mechaFerris,
        MultiverseFerrisId.magmaFerris,
        MultiverseFerrisId.channelGopher,
        MultiverseFerrisId.tensorLlama,
      ],
    ),
    // Top 4 #2 Rematch (15 + 8 = 23)
    RivalTrainerSpec(
      id: 'rematch_top4_dario',
      name: 'ABBOT DARIO+',
      title: 'REMATCH TOP 4 #2 • Constitutional Alignment Sage',
      badgeName: 'SUNBURST SCROLL+',
      introQuote:
          'HELPFUL, HONEST, HARMFUL TO YOUR HITPOINTS! OUR CONSTITUTION IS ABSOLUTE!',
      tier: TrainerLeagueTier.topFour,
      portrait: TrainerPortraitKind.darioConstitutional,
      accentColor: Color(0xFFD97757),
      baseLevel: 23,
      rewardBucks: 900,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.tensorLlama,
        MultiverseFerrisId.chronoFerris,
        MultiverseFerrisId.kernelPenguin,
        MultiverseFerrisId.astralFerris,
      ],
    ),
    // Top 4 #3 Rematch (16 + 8 = 24)
    RivalTrainerSpec(
      id: 'rematch_top4_demis',
      name: 'SIR DEMIS+',
      title: 'REMATCH TOP 4 #3 • Alpha-Quantum Grandmaster',
      badgeName: 'HELIX-GO CREST+',
      introQuote:
          'MOVE 37 WAS JUST THE OPENING! MULTIVERSE PROTEIN FOLDING AT PEAK ENERGY!',
      tier: TrainerLeagueTier.topFour,
      portrait: TrainerPortraitKind.demisAlphaKnight,
      accentColor: Color(0xFF3B82F6),
      baseLevel: 24,
      rewardBucks: 1100,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.dartRaptor,
        MultiverseFerrisId.astralFerris,
        MultiverseFerrisId.cryoFerris,
        MultiverseFerrisId.shogunFerris,
      ],
    ),
    // Champion Rematch (18 + 8 = 26)
    RivalTrainerSpec(
      id: 'rematch_top4_sammy',
      name: 'CHAIRMAN SAMMY+',
      title: 'REMATCH CHAMPION • Infinite AGI Chrome Singularity',
      badgeName: 'WORLD-ORB CROWN+',
      introQuote:
          'THE SINGULARITY IS HERE! SEVEN TRILLION SPARKS POWER MY REBUILT SUPREME SQUAD!',
      tier: TrainerLeagueTier.champion,
      portrait: TrainerPortraitKind.sammyWorldOrb,
      accentColor: Color(0xFF10B981),
      baseLevel: 26,
      rewardBucks: 1500,
      roster: <MultiverseFerrisId>[
        MultiverseFerrisId.tensorLlama,
        MultiverseFerrisId.unsafeFerris,
        MultiverseFerrisId.dartRaptor,
        MultiverseFerrisId.astralFerris,
        MultiverseFerrisId.primeFerris,
      ],
    ),
  ];
}

/// Completion milestones for Crabdex progress (6 / 9 / 12 caught).
enum CrabdexMilestoneTier {
  sixCaught(
    requiredCaught: PocketPostgameConstants.milestone6Threshold,
    sparksAwarded: PocketPostgameConstants.milestone6Sparks,
    title: 'HALF-DEX SCHOLAR',
    rewardSummary: '50 SPARKS',
  ),
  nineCaught(
    requiredCaught: PocketPostgameConstants.milestone9Threshold,
    sparksAwarded: PocketPostgameConstants.milestone9Sparks,
    title: 'VANGUARD NATURALIST',
    rewardSummary: '100 SPARKS',
  ),
  twelveCaught(
    requiredCaught: PocketPostgameConstants.milestone12Threshold,
    sparksAwarded: PocketPostgameConstants.milestone12Sparks,
    title: 'MULTIVERSE MASTER',
    rewardSummary: '250 SPARKS + CROWN',
    cosmeticRewardTitle: PocketPostgameConstants.crabdexCrownTitle,
    hatVariant: FerrisHatVariant.rustCrown,
  );

  final int requiredCaught;
  final int sparksAwarded;
  final String title;
  final String rewardSummary;
  final String? cosmeticRewardTitle;
  final FerrisHatVariant? hatVariant;

  const CrabdexMilestoneTier({
    required this.requiredCaught,
    required this.sparksAwarded,
    required this.title,
    required this.rewardSummary,
    this.cosmeticRewardTitle,
    this.hatVariant,
  });

  bool isEligible(int caughtCount) => caughtCount >= requiredCaught;
  bool isClaimed(Set<CrabdexMilestoneTier> claimed) => claimed.contains(this);

  /// Nullable lookup by enum name for safe save hydration.
  static CrabdexMilestoneTier? tryParseName(String name) {
    for (final CrabdexMilestoneTier tier in CrabdexMilestoneTier.values) {
      if (tier.name == name) {
        return tier;
      }
    }
    return null;
  }
}

/// Seeded pseudo-random generator and helper for shiny monster encounters.
abstract final class PocketShinyHelper {
  static const int defaultProbabilityDenominator =
      PocketPostgameConstants.shinyProbabilityDenominator;
  static const String shinyStarMark = '*';
  static const String shinyBadgeLabel = 'SHINY *';
  static const Color shinyGoldColor = PocketPostgameConstants.shinyGold;

  static const int _fnvOffsetBasis32 = 0x811c9dc5;
  static const int _fnvPrime32 = 0x01000193;
  static const int _u16Mask = 0xFFFF;
  static const int _u32Mask = 0xFFFFFFFF;
  static const int _i31Mask = 0x7FFFFFFF;

  /// JS-safe 32-bit unsigned multiplication (never exceeds 2^53 safe integer range).
  static int _mul32(int a, int b) {
    final int aLo = a & _u16Mask;
    final int aHi = (a >>> 16) & _u16Mask;
    final int bLo = b & _u16Mask;
    final int bHi = (b >>> 16) & _u16Mask;
    final int lo = aLo * bLo;
    final int mid = ((aHi * bLo) + (aLo * bHi)) & _u16Mask;
    return (lo + (mid << 16)) & _u32Mask;
  }

  /// Deterministically computes a 32-bit JS-safe FNV-1a hash based on seed, species, and encounter index.
  static int computeShinyHash(
    int seed,
    MultiverseFerrisId species,
    int encounterIndex,
  ) {
    int h = (_fnvOffsetBasis32 ^ (seed & _u32Mask)) & _u32Mask;
    h = _mul32(h ^ (species.index & _u32Mask), _fnvPrime32);
    h = _mul32(h ^ (encounterIndex & _u32Mask), _fnvPrime32);
    return h & _i31Mask;
  }

  /// Determines whether a given encounter is shiny.
  /// Standard rate is 1 in [probabilityDenominator] (default 16).
  static bool isShinyEncounter(
    int seed,
    MultiverseFerrisId species,
    int encounterIndex, {
    int probabilityDenominator = defaultProbabilityDenominator,
  }) {
    if (probabilityDenominator <= 1) return true;
    final int hash = computeShinyHash(seed, species, encounterIndex);
    return (hash % probabilityDenominator) == 0;
  }
}

/// Compact Milestone Cards Row displayed in the Crabdex view.
class PocketCrabdexMilestonesRow extends StatelessWidget {
  final int caughtCount;
  final Set<CrabdexMilestoneTier> claimedMilestones;
  final ValueChanged<CrabdexMilestoneTier> onClaimMilestone;

  const PocketCrabdexMilestonesRow({
    super.key,
    required this.caughtCount,
    required this.claimedMilestones,
    required this.onClaimMilestone,
  });

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 4.0, vertical: 3.0),
      decoration: BoxDecoration(
        color: PocketRpgPalette.meadowMint,
        borderRadius: BorderRadius.circular(4.0),
        border: Border.all(
          color: PocketRpgPalette.ink,
          width: 1.5,
        ),
      ),
      child: Row(
        children: CrabdexMilestoneTier.values.map((CrabdexMilestoneTier tier) {
          final bool isClaimed = tier.isClaimed(claimedMilestones);
          final bool isEligible = tier.isEligible(caughtCount);

          return Expanded(
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 2.0),
              child: _MilestoneChip(
                tier: tier,
                isClaimed: isClaimed,
                isEligible: isEligible,
                caughtCount: caughtCount,
                onClaim: () => onClaimMilestone(tier),
              ),
            ),
          );
        }).toList(),
      ),
    );
  }
}

class _MilestoneChip extends StatelessWidget {
  final CrabdexMilestoneTier tier;
  final bool isClaimed;
  final bool isEligible;
  final int caughtCount;
  final VoidCallback onClaim;

  const _MilestoneChip({
    required this.tier,
    required this.isClaimed,
    required this.isEligible,
    required this.caughtCount,
    required this.onClaim,
  });

  @override
  Widget build(BuildContext context) {
    final Key chipKey = Key('pocket_crabdex_milestone_${tier.requiredCaught}');
    final Key claimKey = Key('pocket_crabdex_claim_${tier.requiredCaught}');

    Color bg;
    String statusText;
    Color textColor = PocketRpgPalette.ink;

    if (isClaimed) {
      bg = PocketPostgameConstants.claimedMint;
      statusText = '✓ CLAIMED';
    } else if (isEligible) {
      bg = PocketPostgameConstants.shinyGold;
      statusText = 'CLAIM!';
    } else {
      bg = PocketRpgPalette.uncaughtOliveBg;
      statusText = '$caughtCount/${tier.requiredCaught}';
      textColor = PocketRpgPalette.darkGreenSubtext;
    }

    return GestureDetector(
      key: chipKey,
      behavior: HitTestBehavior.opaque,
      onTap: (!isClaimed && isEligible) ? onClaim : null,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 3.0, vertical: 2.5),
        decoration: BoxDecoration(
          color: bg,
          borderRadius: BorderRadius.circular(3.0),
          border: Border.all(
            color: isEligible && !isClaimed
                ? PocketPostgameConstants.rematchPurpleDark
                : PocketRpgPalette.ink,
            width: isEligible && !isClaimed ? 1.8 : 1.2,
          ),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              '${tier.requiredCaught} CAUGHT',
              style: PocketRpgPalette.mono(
                size: 11.0,
                weight: FontWeight.w700,
                color: PocketRpgPalette.ink,
              ),
            ),
            const SizedBox(height: 1.0),
            if (!isClaimed && isEligible)
              GestureDetector(
                key: claimKey,
                onTap: onClaim,
                child: Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 4.0,
                    vertical: 1.0,
                  ),
                  decoration: BoxDecoration(
                    color: PocketRpgPalette.ink,
                    borderRadius: BorderRadius.circular(2.0),
                  ),
                  child: Text(
                    statusText,
                    style: PocketRpgPalette.mono(
                      size: 11.0,
                      weight: FontWeight.w800,
                      color: PocketPostgameConstants.shinyGold,
                    ),
                  ),
                ),
              )
            else
              Text(
                statusText,
                style: PocketRpgPalette.mono(
                  size: 10.5,
                  weight: FontWeight.w600,
                  color: textColor,
                ),
              ),
          ],
        ),
      ),
    );
  }
}

/// Display text helpers for pocket spec nodes.
extension PocketSpecNodeDisplay on PocketSpecNodeId {
  String get displayTitle => switch (this) {
        PocketSpecNodeId.aegisCarapace => 'CARAPACE',
        PocketSpecNodeId.aegisDropGuard => 'LAST STAND',
        PocketSpecNodeId.strikerFlashCrit => 'FLASH CRIT',
        PocketSpecNodeId.strikerUltimateAwaken => 'AWAKEN',
        PocketSpecNodeId.fieldMagnetPod => 'MAGNET',
        PocketSpecNodeId.fieldSovereignEvolve => 'SOVEREIGN',
      };

  String get punchyEffect => switch (this) {
        PocketSpecNodeId.aegisCarapace => '+25% MAX HP & DEF • +10% REGEN',
        PocketSpecNodeId.aegisDropGuard => 'SURVIVE AT 1 HP • 25% THORNS',
        PocketSpecNodeId.strikerFlashCrit => '+28% ATK • +55% OD CHARGE',
        PocketSpecNodeId.strikerUltimateAwaken => 'UNLOCKS 4TH SPECIAL MOVE',
        PocketSpecNodeId.fieldMagnetPod => '+12% CATCH • 2x XP • +50% BUCKS',
        PocketSpecNodeId.fieldSovereignEvolve => 'EVOLVES CAUGHT +1 STAGE',
      };
}
