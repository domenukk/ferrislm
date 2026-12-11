import 'package:flutter/material.dart';

import '../../features/ferris_game/constants/ferris_game_constants.dart';

/// Centralized layout metrics, keys, animation parameters, and copy
/// for the Tamagotchi Cozy Ferris Sanctuary & Petting Care Simulation.
@immutable
abstract final class FerrisSanctuaryCareConstants {
  const FerrisSanctuaryCareConstants._();

  // Widget Keys
  static const String heroMascotTapKey = 'ferris_sanctuary_hero_mascot_tap';
  static const String mascotTouchTargetKey =
      'ferris_sanctuary_mascot_touch_target';
  static const String cooldownWiggleTransformKey =
      'ferris_sanctuary_cooldown_wiggle_transform';
  static const int cooldownWiggleDurationMs = 340;
  static const double cooldownWiggleMaxRadians = 0.14;
  static const double cooldownWiggleScaleAmp = 0.06;
  static const String careActionKeyPrefix = 'ferris_care_action_';
  static const String vitalMoodKey = 'ferris_sanctuary_vital_mood';
  static const String vitalEnergyKey = 'ferris_sanctuary_vital_energy';
  static const String vitalXpKey = 'ferris_sanctuary_vital_xp';
  static const String bondCounterKey = 'ferris_sanctuary_bond_counter';
  static const String comboStreakKey = 'ferris_sanctuary_combo_streak';
  static const String synergyYieldKey = 'ferris_sanctuary_synergy_yield';
  static const String overclockKey = 'ferris_sanctuary_overclock';
  static const String noDancingToggleKey = 'ferris_sanctuary_no_dancing_button';
  static const String noDancingLabel = 'No Dancing';
  static const String dancingOnLabel = 'Dancing';

  // Layout Dimensions & Spacing
  static const int stageLoopDurationMs = 1800;
  static const double testStagePhase = 0.42;

  static const double outerPaddingH = 14.0;
  static const double outerPaddingV = 6.0;
  static const double hudPaddingV = 4.0;
  static const double hudItemGap = 10.0;
  static const double hudRowGap = 6.0;
  static const double vitalCardWidth = 108.0;
  static const double vitalBarHeight = 6.0;
  static const double vitalBarRadius = 3.5;
  static const double vitalIconSize = 12.0;

  static const double sectionGap = 6.0;
  static const double mascotScaleFactor = 0.58;
  static const double mascotMinSize = 72.0;
  static const double mascotMaxSize = 244.0;

  static const double dockHeight = 92.0;
  static const int dockAnimDurationMs = 180;
  static const double dockButtonSelectedSize = 46.0;
  static const double dockButtonIdleSize = 42.0;
  static const double dockIconSelectedSize = 22.0;
  static const double dockIconIdleSize = 20.0;
  static const double dockGlowSelectedAlpha = 0.24;
  static const double dockGlowIdleAlpha = 0.10;
  static const double dockBorderSelectedWidth = 2.0;
  static const double dockBorderIdleWidth = 1.2;
  static const double dockLabelGap = 3.0;
  static const double dockCostFontSize = 9.5;
  static const double dockDimmedAlpha = 0.42;
  static const double dockSublabelDimmedAlpha = 0.78;
  static const Color cooldownSublabelDark = Color(0xFFE6B88A);
  static const Color cooldownSublabelLight = Color(0xFF7A3E1D);

  // Paint Geometry & Rave Lighting Constants
  static const double stageRadiusFactor = 0.46;
  static const double raveBallOffsetFactor = 0.34;
  static const int raveBeamCount = 6;
  static const double ravePhaseSpeed = 1.2;
  static const double raveBeamSpread = 0.095;
  static const double raveBeamLengthFactor = 1.18;
  static const double raveBeamAlpha = 0.16;
  static const int ravePoolCount = 4;
  static const double ravePoolPhaseSpeed = 1.5;
  static const double ravePoolXFactor = 0.52;
  static const double ravePoolYFactor = 0.42;
  static const double ravePoolAlpha = 0.18;
  static const double ravePoolWidth = 82.0;
  static const double ravePoolHeight = 20.0;

  static const double raveAuraAlpha0 = 0.26;
  static const double raveAuraAlpha1 = 0.16;
  static const double raveAuraAlpha2 = 0.08;
  static const double calmAuraDarkAlpha = 0.24;
  static const double calmAuraLightAlpha = 0.14;
  static const double calmAuraSecondaryAlpha = 0.06;

  static const int raveParticleCount = 12;
  static const double particlePhaseSpeed = 0.35;
  static const double particleBaseDist = 0.46;
  static const double particleWaveAmp = 0.22;
  static const double particleWaveStep = 0.9;
  static const double raveParticleBaseR = 5.0;
  static const double raveParticleStepR = 1.8;
  static const int raveParticleMod = 3;
  static const double raveParticleAlpha = 0.68;
  static const double raveParticleCoreR = 2.0;
  static const double raveParticleCoreAlpha = 0.85;

  // Bioluminescent Neon Accents
  static const Color electricCyan = Color(0xFF00F0FF);
  static const Color laserMagenta = Color(0xFFFF2A85);
  static const Color sunburstGold = Color(0xFFFACC15);
  static const Color ultraviolet = Color(0xFFA855F7);
  static const Color seaLimeLaser = Color(0xFF2DD4BF);
  static const Color coralFlame = Color(0xFFFF6B35);
  static const Color napTaupe = Color(0xFF9A7B69);
  static const Color zoomiesTerracotta = Color(0xFFB87352);

  // Tamagotchi Feeding Treat Animation Constants
  static const int treatCrumbCount = 6;
  static const Color treatCrumbColor = Color(0xFFFFB300);
  static const Color treatCrumbBorderColor = Color(0xFFD97706);
  static const Color treatGlintColor = Color(0xFFFFFBEB);
  static const Color treatHeartColor = Color(0xFFFF4D6D);
  static const double treatCrumbGravity = 24.0;

  // Labels & Tooltips
  static const String bondTooltip = 'Pet Bond Count';
  static const String moodTooltip = FerrisGameConstants.companionMoodTooltip;
  static const String energyTooltip =
      FerrisGameConstants.companionEnergyTooltip;
  static const String xpTooltip = FerrisGameConstants.companionXpTooltip;
  static const String yieldTooltip = 'Live Reef Foundry Yield Multiplier';
  static const String overclockTooltip = 'Active 2× Overclock Surge';
  static const String comboStreakTooltip = 'Care Combo Streak';
  static const String freeCost = 'Free';
  static const String activeBadge = 'Active';
  static const String lowEnergy = FerrisGameConstants.lowEnergyCareLabel;

  static String bondValue(int count) => '$count';
  static String moodLabel(double mood) => '${(mood * 100).round()}%';
  static String energyLabel(double energy) => '${(energy * 100).round()}%';
  static String xpLabel(int level, double progress) =>
      'Lv.$level · ${(progress * 100).round()}%';
  static String yieldLabel(double mult) => '${mult.toStringAsFixed(1)}×';
  static String overclockLabel(int ticks) => 'Surge ${ticks}s';
  static String pearlCost(int cost) => '$cost';
  static String cooldownLeft(Duration left) => '${left.inSeconds + 1}s';
}
