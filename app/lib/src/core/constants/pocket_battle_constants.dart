import 'package:flutter/material.dart';

/// Centralized layout metrics, keys, combat multipliers, and thresholds
/// for the retro Game Boy styled Pocket Crabs Battle Console and Arena.
@immutable
abstract final class PocketBattleConstants {
  const PocketBattleConstants._();

  // Widget Keys
  static const String consoleShellKey = 'ferris_pocket_battle_console_shell';
  static const String starterModalKey = 'ferris_pocket_starter_modal';
  static const String subtabTalentsKey = 'pocket_spec_subtab_talents';
  static const String subtabLeagueKey = 'pocket_spec_subtab_league';
  static const String crabdexSubtabPrefix = 'pocket_crabdex_subtab_';

  // Console Shell Dimensions & Layout
  static const double consoleShellRadius = 18.0;
  static const double consoleShellBottomRightRadius = 46.0;
  static const double consoleShellBorderWidth = 2.4;
  static const double consoleShellMarginH = 10.0;
  static const double consoleShellMarginV = 4.0;
  static const double consoleShellPadding = 12.0;
  static const double wingWidth = 128.0;
  static const double wingGap = 8.0;
  static const double portraitDeckHeight = 118.0;
  static const double landscapeBreakpoint = 700.0;

  // Recessed LCD Bezel
  static const double lcdBorderWidth = 3.0;
  static const double lcdRadius = 10.0;
  static const double lcdBottomRightRadius = 22.0;
  static const double powerLedSize = 7.0;

  // Combat Mechanics & Multipliers
  static const double happyMoodBonus = 1.15;
  static const double overdriveDamageMultiplier = 1.75;
  static const double strikerSpecCritBonus = 0.28;
  static const double ultAwakenBonus = 1.30;
  static const double baseAttackScalar = 0.62;
  static const double baseDefenseScalar = 0.28;
  static const double minAttackDamage = 8.0;
  static const double defaultAttackFxProgress = 0.68;
  static const double strikerOverdriveStep = 0.55;
  static const double baseOverdriveStep = 0.35;
  static const double superEffectiveOverdriveBonus = 0.20;
  static const double overdriveHpRestorationFraction = 0.18;
  static const double atkBuffCap = 1.4;
  static const double atkBuffStepMultiplier = 0.35;
  static const double superEffectiveThreshold = 1.2;
  static const double notVeryEffectiveThreshold = 0.8;
  static const double tonicEmergencyHpThreshold = 0.30;
  static const double tonicHealFraction = 0.55;
  static const double enemyBaseDmgClamp = 24.0;
  static const double enemyOffenseScalar = 0.45;
  static const double enemyDefenseReductionScalar = 0.22;
  static const int minEnemyDamage = 5;
  static const double aiSevereDisadvantageThreshold = 1.8;
  static const double aiSwapHpThreshold = 0.35;
  static const double confusionSelfDamageScalar = 0.38;
  static const int minConfusionSelfDamage = 6;
  static const int overdriveShellBucksReward = 25;
  static const int leadCreatureXpReward = 16;
  static const int minStatStage = -3;
  static const int maxStatStage = 3;

  // Elemental Mastery Constants
  static const int maxElementalMasteryRank = 5;
  static const int elementalMasteryCostSp = 1;
  static const int elementalMasteryBonusPctPerRank = 5;

  // Held Gear, Shop & Spec Constants
  static const double thermalHeatsinkBurnFactor = 0.50;
  static const double thermalHeatsinkTypeBoost = 1.15;
  static const double specMagnetCatchBonus = 0.12;
  static const int maxCreatureLevel = 99;
  static const int maxActivePartySize = 3;
  static const int kelpTonicBasePackQuantity = 2;

  // XP Scaling Constants
  static const int minXpEarned = 28;
  static const int baseMaxXpEarned = 160;
  static const double lateGameXpSoftCapScale = 9.5;
  static const int maxLateGameXpEarned = 450;

  // AI Scoring Constants
  static const double aiEmergencyHealHpFraction = 0.65;
  static const double aiHighHpSkipHealFraction = 0.85;
  static const double aiRepeatMovePenalty = 35.0;
  static const double aiEmergencyRepeatPenalty = 60.0;
  static const double aiTurnRotationWeight = 1.5;
  static const double aiEmergencyMutexScore = 140.0;
  static const double aiEmergencyHealScore = 120.0;
  static const double aiMidHpHealScore = 55.0;
  static const double aiHighHpHealPenalty = 40.0;
  static const double aiBuffedPlayerStatusScore = 110.0;
  static const double aiBaseStatusScore = 25.0;
  static const double aiSetupBuffScore = 40.0;
  static const double aiTracepointHazardScore = 35.0;

  // LCD Bezel & Title
  static const String bezelText = 'POCKET CRABS • DOT MATRIX';
}
