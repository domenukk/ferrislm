import 'package:flutter/material.dart';

/// Centralized layout metrics, keys, animation timings, and physics scalars
/// for the 60 FPS Tide Dash & Parry Arcade Mini-Game.
@immutable
abstract final class FerrisArcadeConstants {
  const FerrisArcadeConstants._();

  // Widget Keys
  static const String arenaKey = 'ferris_token_catcher_arena';
  static const String moveLeftButtonKey = 'ferris_catcher_move_left_button';
  static const String moveRightButtonKey = 'ferris_catcher_move_right_button';
  static const String shieldsPillKey = 'ferris_arcade_shields_pill';
  static const String scoreLabelKey = 'ferris_arcade_score_label';
  static const String bestLabelKey = 'ferris_arcade_best_label';
  static const String waveLabelKey = 'ferris_arcade_wave_label';
  static const String comboLabelKey = 'ferris_arcade_combo_label';
  static const String resetRunButtonKey = 'ferris_arcade_reset_run_button';
  static const String snapButtonKey = 'ferris_arcade_snap_button';
  static const String dashButtonKey = 'ferris_arcade_dash_button';
  static const String readyOverlayKey = 'ferris_arcade_ready_overlay';
  static const String diveStartButtonKey = 'ferris_arcade_dive_start_button';
  static const String bossBarKey = 'ferris_arcade_boss_bar';
  static const String gameOverOverlayKey = 'ferris_arcade_game_over_overlay';
  static const String finalScoreLabelKey = 'ferris_arcade_final_score_label';
  static const String playAgainButtonKey = 'ferris_arcade_play_again_button';
  static const String payoutMilestoneBadgeKey =
      'ferris_arcade_payout_milestone_badge';
  static const String payoutRewardPillKey = 'ferris_arcade_payout_reward_pill';
  static const String pausedOverlayKey = 'ferris_arcade_paused_overlay';
  static const String pausedResumeButtonKey =
      'ferris_arcade_paused_resume_button';
  static const String pausedResetButtonKey =
      'ferris_arcade_paused_reset_button';
  static const String resetConfirmOverlayKey =
      'ferris_arcade_reset_confirm_overlay';
  static const String resetConfirmAcceptButtonKey =
      'ferris_arcade_reset_confirm_accept_button';
  static const String resetConfirmCancelButtonKey =
      'ferris_arcade_reset_confirm_cancel_button';

  // Persistence Keys
  static const String jsonKeyAchievedMilestones =
      'arcadeAchievedWaveMilestones';
  static const String jsonKeyLastBossWave = 'arcadeLastSpawnedBossWave';
  static const String jsonKeyLastBossPearls = 'arcadeLastBossPearlsCaught';

  // Layout Dimensions & Breakpoints
  static const double maxArenaWidth = 680.0;
  static const double compactWidthBreakpoint = 580.0;
  static const double touchHintBreakpoint = 600.0;
  static const double ultraCompactHudBreakpoint = 360.0;
  static const double arenaBorderRadius = 22.0;
  static const double mascotDisplaySize = 96.0;
  static const double mascotBottomOffset = 30.0;
  static const double mascotBottomOffsetTouch = 58.0;
  static const double topHudPaddingH = 10.0;
  static const double topHudCompactPaddingH = 6.0;
  static const double topHudPaddingV = 6.0;
  static const double topHudSubtleBorderWidth = 1.0;
  static const double hudActionBtnMinSize = 36.0;
  static const double waveProgressBarCompactWidth = 34.0;
  static const double waveProgressBarStandardWidth = 46.0;
  static const double waveProgressBarHeight = 6.0;
  static const double wavePipDiameter = 8.0;
  static const double wavePipCompactWidth = 5.0;
  static const double shieldIconSizeStandard = 15.0;
  static const double shieldIconSizeCompact = 13.5;
  static const double gracePipDiameter = 5.5;
  static const double directionButtonSize = 18.0;
  static const double directionButtonControlSize = 40.0;
  static const double directionButtonBottom = 8.0;
  static const double directionButtonMarginH = 12.0;
  static const double minNormalizedCatcherMarginMax = 0.45;
  static const double maxNormalizedCatcherMarginMin = 0.55;

  // Timings & Physics
  static const int loopDurationMs = 1600;
  static const double maxFrameDtSec = 1.0 / 20.0;
  static const double burstLifetimeSec = 0.65;
  static const double spawnIntervalSec = 0.52;
  static const double minSpawnIntervalSec = 0.28;
  static const double catchBandTop = 0.73;
  static const double catchBandBottom = 0.90;
  static const double missFloorY = 0.96;
  static const double feverNetBonus = 1.35;
  static const double feverScoreMultiplier = 1.5;
  static const int feverComboThreshold = 10;
  static const double feverDurationSec = 4.5;
  static const double magnetDurationSec = 4.5;
  static const double slowMoDurationSec = 5.0;
  static const double slowMoSpeedMultiplier = 0.50;
  static const double magnetPullSpeed = 0.95;
  static const double magnetActiveHorizontalRadius = 0.28;
  static const double magnetMinPullY = 0.22;
  static const double magnetMaxPullStep = 0.022;
  static const int pearlsPerWave = 10;
  static const int catchesPerBonusSpark = 15;
  static const int maxLives = 3;
  static const int maxDisplayHeartSlots = 12;
  static const int maxWavePipCount = 5;
  static const double minWaveProgressFraction = 0.12;
  static const int missedPearlsPerShieldLoss = 3;
  static const int shieldRecoveryComboStep = 12;
  static const double minCatcherX = 0.08;
  static const double maxCatcherX = 0.92;
  static const double defaultHazardHitRadius = 0.055;
  static const double hazardSpriteHitHalfWidthPx = 32.0;
  static const double minHazardHitRadius = 0.045;
  static const double maxHazardHitRadius = 0.095;
  static const double snapWaveDurationSec = 0.45;
  static const double snapCooldownSec = 2.20;
  static const double snapVacuumRadius = 0.28;
  static const double snapVacuumVerticalRadius = 0.36;
  static const double snapVacuumBonusMultiplier = 1.25;
  static const double snapParryRadius = 0.26;
  static const double snapParryVerticalRadius = 0.34;
  static const int snapParryXpBonus = 18;
  static const double snapParryHappinessBonus = 0.06;
  static const int parryScoreBonus = 30;
  static const int parryBoltShatterBonus = 25;
  static const int parryBossHitBonus = 40;
  static const int bossWaveInterval = 5;
  static const int bossBaseHp = 3;
  static const int bossMaxHp = 6;
  static const double bossHoverY = 0.14;
  static const double bossVolleyIntervalSec = 2.60;
  static const int bossDefeatShellBonus = 150;
  static const int bossDefeatSparkBonus = 5;
  static const double hitStopDurationSec = 0.045;
  static const double screenShakeDurationSec = 0.22;
  static const double screenShakeAmplitudePx = 5.0;
  static const double telegraphDurationSec = 0.60;
  static const double dashCooldownSec = 0.80;
  static const double dashDurationSec = 0.16;
  static const double dashDistanceX = 0.24;
  static const double dashSwipeVelocityPxPerSec = 520.0;
  static const double dashFlickVelocityPxPerSec = 680.0;
  static const int dashFlickMaxDurationMs = 180;
  static const double dashFlickMinDistancePx = 24.0;
  static const double dashFlickMaxDistancePx = 160.0;
  static const double dashTrailLifetimeSec = 0.26;
  static const double homingBoltSpeedY = 1.35;
  static const double homingBoltSteerSpeedX = 2.40;
  static const double feverMissDrainSec = 2.5;
  static const double keyboardInitialNudgeX = 0.045;
  static const double keyboardMoveSpeedPerSec = 0.96;
  static const double hoverTrackSpeedPerSec = 3.20;
  static const double earlyWaveMaxHorizontalStep = 0.34;
  static const double runIntroHintDurationSec = 6.0;

  // Labels & Tooltips
  static const String moveLeftTooltip = 'Move Left';
  static const String moveRightTooltip = 'Move Right';
  static const String resetRunTooltip = 'Reset Arcade Run';
  static const String snapReadyTooltip =
      'Sonic Claw Parry (Space / 2-Finger Tap)';
  static const String snapReadyCompactTooltip =
      'Sonic Claw Parry (2-Finger Tap)';
  static const String snapCooldownTooltip = 'Sonic Claw Parry Recharging';
  static const String dashReadyTooltip = 'Tidal Dash (Shift / Quick Flick)';
  static const String dashReadyCompactTooltip = 'Tidal Dash (Quick Flick)';
  static const String dashCooldownTooltip = 'Tidal Dash Recharging';
  static const String playAgainLabel = 'PLAY AGAIN';
  static const String newBestBadgeLabel = 'NEW BEST!';
  static const String readyTitle = 'Tide Dash & Parry';
  static const String readySubtitleDesktop = 'Tap or Press Space to Dive';
  static const String readySubtitleTouch = 'Tap to Dive';
  static const String readyDiveButtonLabel = 'DIVE IN';
  static const String readyHintCatch = 'Catch Pearls';
  static const String readyHintParry = 'Parry Urchins';
  static const String readyHintCombo = 'Chain Combos';
  static const String desktopControlsHint =
      '← → Move · Shift Dash · Space Parry';
  static const String touchControlsHint =
      'Drag Move · Quick Flick Dash · 2-Finger Parry';
  static const String runIntroHintLabel = desktopControlsHint;
  static const String bossTitle = 'Abyssal Urchin King';
  static const String pausedTitle = 'PAUSED';
  static const String pausedSubtitle = 'Tide Dash & Parry is paused';
  static const String resumeRunLabel = 'RESUME';
  static const String resetConfirmTitle = 'Reset Current Run?';
  static const String resetConfirmAcceptLabel = 'RESET RUN';
  static const String resetConfirmCancelLabel = 'KEEP PLAYING';
}
