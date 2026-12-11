import 'dart:math' as math;
import 'package:flutter/material.dart';

/// Specialty elemental/compute typing for Pocket Crabs & LLM Companions.
/// Strictly symmetric 8-type chart: every type has 2 strengths (2.0x) and
/// 2 weaknesses (0.5x), with zero contradictions (`A` beats `B` iff `B` is
/// weak to `A`) and a classic starter triangle (`RUST > MECHA > TIME > RUST`).
enum MultiverseSpecialtyType {
  rustCore(
    label: 'RUST',
    badgeColor: Color(0xFFFF6B35),
    strongAgainst: 'CRYO',
    strongAgainstAll: <String>['CRYO', 'MECHA'],
    weakAgainstAll: <String>['MAGMA', 'TIME'],
  ),
  quantumSimd(
    label: 'MECHA',
    badgeColor: Color(0xFF38BDF8),
    strongAgainst: 'TIME',
    strongAgainstAll: <String>['TIME', 'ASTRAL'],
    weakAgainstAll: <String>['RUST', 'VOID'],
  ),
  unsafeAbyss(
    label: 'VOID',
    badgeColor: Color(0xFFA855F7),
    strongAgainst: 'ASTRAL',
    strongAgainstAll: <String>['ASTRAL', 'MECHA'],
    weakAgainstAll: <String>['CRYO', 'BLADE'],
  ),
  chronoBorrow(
    label: 'TIME',
    badgeColor: Color(0xFFFACC15),
    strongAgainst: 'RUST',
    strongAgainstAll: <String>['RUST', 'MAGMA'],
    weakAgainstAll: <String>['MECHA', 'BLADE'],
  ),
  volcanicForge(
    label: 'MAGMA',
    badgeColor: Color(0xFFEF4444),
    strongAgainst: 'RUST',
    strongAgainstAll: <String>['RUST', 'BLADE'],
    weakAgainstAll: <String>['CRYO', 'TIME'],
  ),
  cryoZeroCost(
    label: 'CRYO',
    badgeColor: Color(0xFF2DD4BF),
    strongAgainst: 'MAGMA',
    strongAgainstAll: <String>['MAGMA', 'VOID'],
    weakAgainstAll: <String>['RUST', 'ASTRAL'],
  ),
  bushidoBlade(
    label: 'BLADE',
    badgeColor: Color(0xFFF43F5E),
    strongAgainst: 'VOID',
    strongAgainstAll: <String>['VOID', 'TIME'],
    weakAgainstAll: <String>['MAGMA', 'ASTRAL'],
  ),
  astralMacro(
    label: 'ASTRAL',
    badgeColor: Color(0xFFC084FC),
    strongAgainst: 'BLADE',
    strongAgainstAll: <String>['BLADE', 'CRYO'],
    weakAgainstAll: <String>['VOID', 'MECHA'],
  );

  final String label;
  final Color badgeColor;
  final String strongAgainst;
  final List<String> strongAgainstAll;
  final List<String> weakAgainstAll;

  static const Color _highContrastInk = Color(0xFF101810);
  static const double _darkInkLuminanceThreshold = 0.18;

  const MultiverseSpecialtyType({
    required this.label,
    required this.badgeColor,
    required this.strongAgainst,
    required this.strongAgainstAll,
    required this.weakAgainstAll,
  });

  /// WCAG-compliant badge text color guaranteeing >= 4.5:1 contrast
  /// (critical for bright badges like `chronoBorrow` yellow `#FACC15`).
  Color get badgeTextColor =>
      badgeColor.computeLuminance() > _darkInkLuminanceThreshold
          ? _highContrastInk
          : Colors.white;

  double effectivenessAgainst(MultiverseSpecialtyType defender) {
    if (strongAgainst == defender.label ||
        strongAgainstAll.contains(defender.label)) {
      return 2.0;
    }
    if (defender.strongAgainst == label ||
        defender.strongAgainstAll.contains(label) ||
        weakAgainstAll.contains(defender.label)) {
      return 0.5;
    }
    return 1.0;
  }

  String get matchupSummary =>
      '2x VS ${strongAgainstAll.join("/")} • 0.5x VS ${weakAgainstAll.join("/")}';
}

/// Move category governing stat scaling (Physical ATK vs Special SPC vs Tactical Support).
enum MoveCategory {
  physical(label: 'PHYS', symbol: '⚔', icon: Icons.gavel_rounded),
  special(label: 'SPEC', symbol: '✦', icon: Icons.auto_awesome_rounded),
  support(label: 'SUPP', symbol: '🛡', icon: Icons.shield_outlined);

  final String label;
  final String symbol;
  final IconData icon;
  const MoveCategory({
    required this.label,
    required this.symbol,
    required this.icon,
  });
}

/// Combat status conditions inflicting DoT, action lockup, or stat penalties (`L154.C.1`).
enum PocketStatusCondition {
  panic(
      label: 'CNF',
      badgeLabel: '[CNF]',
      displayName: 'BORROW-CHECK CONFUSION',
      badgeColor: Color(0xFFC084FC)),
  thermal(
      label: 'BRN',
      badgeLabel: '[BRN]',
      displayName: 'GPU OVERHEAT BURN',
      badgeColor: Color(0xFFEF4444)),
  lockup(
      label: 'PAR',
      badgeLabel: '[PAR]',
      displayName: 'DEADLOCK PARALYSIS',
      badgeColor: Color(0xFFFACC15)),
  frozen(
      label: 'FRZ',
      badgeLabel: '[FRZ]',
      displayName: 'ZERO-COST FREEZE',
      badgeColor: Color(0xFF38BDF8));

  final String label;
  final String badgeLabel;
  final String displayName;
  final Color badgeColor;

  const PocketStatusCondition({
    required this.label,
    required this.badgeLabel,
    required this.displayName,
    required this.badgeColor,
  });

  /// Self-pinch harm probability for [panic] confusion (33%).
  static const double confusionSelfHarmChance = 0.33;

  /// Max HP DoT fraction applied at turn start for [thermal] burn (10%).
  static const double burnTurnDamageFraction = 0.10;

  /// Physical Attack reduction multiplier for [thermal] burn (-20%).
  static const double burnPhysicalAtkPenalty = 0.20;

  /// Speed penalty fraction for [lockup] paralysis (-50%).
  static const double paralysisSpeedPenalty = 0.50;

  /// Turn skip probability for [lockup] paralysis (25%).
  static const double paralysisSkipTurnChance = 0.25;

  /// Duration in combat turns for [frozen] freeze before auto-thawing (2 turns).
  static const int freezeDurationTurns = 2;
}

/// Primary combat attributes subject to in-battle stat stage modifiers.
enum PocketStatType {
  atk(label: 'ATK'),
  def(label: 'DEF'),
  spd(label: 'SPD');

  final String label;
  const PocketStatType({required this.label});
}

/// Stat stage modifier calculus for in-battle stat changes between -3 and +3 (`L154.C.2`).
class PocketStatStages {
  static const int minStage = -3;
  static const int maxStage = 3;
  static const double stageStepFraction = 0.33;

  /// Returns stat multiplier for a given stage delta between [-3, 3].
  static double multiplierFor(int stage) {
    final int clamped = stage.clamp(minStage, maxStage);
    if (clamped > 0) {
      return 1.0 + (clamped * stageStepFraction);
    } else if (clamped < 0) {
      return 1.0 / (1.0 + (-clamped * stageStepFraction));
    }
    return 1.0;
  }
}

/// Global runtime registry for active combat status conditions, stat stages, and hazards.
class PocketBattleStateRegistry {
  static math.Random random = math.Random();
  static PocketStatusCondition? playerStatus;
  static PocketStatusCondition? enemyStatus;
  static int playerFreezeTurns = 0;
  static int enemyFreezeTurns = 0;
  static int playerAtkStage = 0;
  static int playerDefStage = 0;
  static int playerSpdStage = 0;
  static int enemyAtkStage = 0;
  static int enemyDefStage = 0;
  static int enemySpdStage = 0;
  static bool playerMutexGuarded = false;
  static bool enemyMutexGuarded = false;
  static bool enemyTracepointHazard = false;
  static bool playerTracepointHazard = false;

  /// Entry hazard damage fraction when switching into an active eBPF Tracepoint (15%).
  static const double tracepointDamageFraction = 0.15;

  /// Parry damage reduction factor during Mutex Guard stance (50% reduction).
  static const double mutexGuardDamageFactor = 0.50;

  /// Overdrive charge bonus awarded when executing Mutex Guard (+50%).
  static const double mutexGuardOverdriveCharge = 0.50;

  /// Damage reflection fraction for Drop Aegis Last Stand survival (25%).
  static const double aegisDropReflectFraction = 0.25;

  static void reset({math.Random? seededRandom}) {
    if (seededRandom != null) {
      random = seededRandom;
    }
    playerStatus = null;
    enemyStatus = null;
    playerFreezeTurns = 0;
    enemyFreezeTurns = 0;
    playerAtkStage = 0;
    playerDefStage = 0;
    playerSpdStage = 0;
    enemyAtkStage = 0;
    enemyDefStage = 0;
    enemySpdStage = 0;
    playerMutexGuarded = false;
    enemyMutexGuarded = false;
    enemyTracepointHazard = false;
    playerTracepointHazard = false;
  }
}

/// Visual projectile/slash animation style for battle moves.
enum MoveAnimStyle {
  rustClawSlash,
  llamaWoolBeam,
  dartFeatherStorm,
  gpuMatrixWave,
  cryoGlacierSpike,
  voidOrbitalStrike,
  healPulse,
}

/// Anatomical family archetype so Crabdex and painters can render Crabs,
/// Andean Tensor LLaMAs, Cobalt Dart Humming-Drakes, eBPF Penguins, and Gophers!
enum CreatureArchetype {
  crab(badgeLabel: 'CRUSTACEAN'),
  llama(badgeLabel: 'WEIGHTS LLAMA'),
  dartBird(badgeLabel: 'DART RAPTOR'),
  penguin(badgeLabel: 'KERNEL TUX'),
  gopher(badgeLabel: 'CHANNEL GOPHER');

  final String badgeLabel;
  const CreatureArchetype({required this.badgeLabel});
}

/// Signature combat move for a Multiverse creature with its own elemental type and category.
@immutable
class MultiverseMove {
  final String name;
  final MultiverseSpecialtyType type;
  final MoveCategory category;
  final int power;
  final double accuracy;
  final int healPercent;
  final double atkBuff;
  final String effectTag;
  final MoveAnimStyle animStyle;
  final PocketStatusCondition? statusEffect;
  final double statusChance;
  final int atkStageDelta;
  final int defStageDelta;
  final int spdStageDelta;
  final bool isMutexGuard;
  final bool setsTracepoint;

  const MultiverseMove({
    required this.name,
    this.type = MultiverseSpecialtyType.rustCore,
    this.category = MoveCategory.physical,
    required this.power,
    this.accuracy = 1.0,
    this.healPercent = 0,
    this.atkBuff = 0.0,
    required this.effectTag,
    this.animStyle = MoveAnimStyle.rustClawSlash,
    this.statusEffect,
    this.statusChance = 0.0,
    this.atkStageDelta = 0,
    this.defStageDelta = 0,
    this.spdStageDelta = 0,
    this.isMutexGuard = false,
    this.setsTracepoint = false,
  });
}
