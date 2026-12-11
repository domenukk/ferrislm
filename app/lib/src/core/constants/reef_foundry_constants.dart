import 'package:flutter/material.dart';

/// Centralized layout metrics, timing scalars, widget keys, and color constants
/// for the Organic Bioluminescent Coral Reef Foundry (Ocean Reef Logistics &
/// Wave-Defense Strategy Game).
abstract final class ReefFoundryConstants {
  // --- Widget Keys ---
  static const String upgradeNodeButtonKey =
      'ferris_foundry_upgrade_node_button';
  static const String paletteEmptyKey = 'ferris_palette_empty';
  static const String boardTouchKey = 'ferris_foundry_board_touch';
  static const String stepSimulationButtonKey = 'ferris_step_simulation_button';
  static const String tideRunHeaderPillKey = 'ferris_tide_run_header_pill';
  static const String overclockButtonKey = 'ferris_foundry_overclock_button';
  static const String researchButtonKey = 'ferris_foundry_research_button';
  static const String blueprintPickerKey = 'ferris_foundry_blueprint_picker';
  static const String clearBoardKey = 'ferris_foundry_clear_board';
  static const String directionButtonKey = 'ferris_foundry_direction_button';
  static const String stationInspectorKey = 'ferris_station_inspector';
  static const String tilePalettePrefix = 'ferris_palette_';
  static const String modeSandboxButtonKey = 'reef_mode_sandbox_button';
  static const String modeTideRunButtonKey = 'reef_mode_tide_run_button';
  static const String speedToggleButtonKey = 'reef_speed_toggle_button';
  static const String autoPilotButtonKey = 'reef_autopilot_button';
  static const String strategyGuideButtonKey = 'reef_strategy_guide_button';
  static const String dailyTideButtonKey = 'reef_daily_tide_button';
  static const String tideCardKeyPrefix = 'reef_tide_card_';
  static const String onboardingHintKey = 'reef_onboarding_hint_banner';
  static const String tideRunCashOutButtonKey = 'reef_tide_run_cash_out_button';
  static const String tideRunCancelExitKey = 'reef_tide_run_cancel_exit_button';
  static const String tideRunCashOutConfirmKey =
      'reef_tide_run_cash_out_confirm_button';
  static const String tideRunConfirmAbortKey =
      'reef_tide_run_confirm_abort_button';
  static const String portraitDetailStripKey = 'reef_portrait_detail_strip';

  // --- Layout & Viewport Metrics ---
  static const double narrowBreakpoint = 620.0;
  static const double compactControlsBreakpoint = 520.0;
  static const double touchKeyboardHintBreakpoint = 600.0;
  static const double minTouchTargetExtent = 34.0;
  static const double boardAspectRatio = 1.5;
  static const double boardVerticalPadding = 2.0;
  static const double portraitStripGap = 12.0;
  static const double portraitStripBaseHeight = 148.0;
  static const double maxPortraitStripTextScale = 2.0;
  static const double podRadiusFactor = 0.29;
  static const double minPodRadius = 14.0;
  static const double maxPodRadius = 26.0;
  static const double smoothSubTickSpan = 0.36;
  static const double minPacketLerp = 0.22;
  static const double maxPacketLerp = 0.78;
  static const double tier2MultiplierThreshold = 2.2;
  static const double tier3MultiplierThreshold = 8.0;
  static const double overflowWarningPulseThreshold = 0.60;
  static const double overflowCriticalThreshold = 0.85;

  // --- Animation Timings ---
  static const int animDurationMs = 2400;
  static const double testStaticAnimValue = 0.35;
  static const int tideRunTickIntervalMs = 150;
  static const int tideRunFastTickIntervalMs = 75;
  static const int sandboxFastExtraTickIntervalMs = 450;

  // --- Ocean Reef Signature Palette ---
  static const Color coralLineColor = Color(0xFFFF6B5B);
  static const Color amberLineColor = Color(0xFFF5B041);
  static const Color goldHighlightColor = Color(0xFFFFDF73);
  static const Color tealLineColor = Color(0xFF38C6D9);
  static const Color violetLineColor = Color(0xFFA78BFA);
  static const Color warningRoseColor = Color(0xFFE06D85);
  static const Color overflowOrangeColor = Color(0xFFFF6B35);
  static const Color overflowCrimsonColor = Color(0xFFEF4444);
  static const Color thermalVentTealColor = Color(0xFF2DD4BF);
  static const Color thermalVentGoldColor = Color(0xFFFBBF24);
  static const Color boulderSlateColor = Color(0xFF57534E);
  static const Color boulderHighlightColor = Color(0xFF78716C);
  static const Color fizzleSlateColor = Color(0xFF94A3B8);
  static const Color stationCreamFill = Color(0xFFFFFDF9);
  static const Color stationDarkCasing = Color(0xFF19100E);
  static const Color lightLineCasing = Color(0xFFD8CFC8);
  static const Color urchinSpineColor = Color(0xFFC25953);
  static const Color urchinCoreColor = Color(0xFF8C3A34);
  static const Color unlinkedWarningColor = Color(0xFFE06D85);
  static const Color terracottaAccentColor = Color(0xFFD97757);
  static const Color ochreAccentColor = Color(0xFFD49B54);
  static const Color tokenGoldBurst = Color(0xFFFACC15);

  // --- Semantic Labels & Formatters ---
  static const String labelUpgrade = 'Upgrade';
  static const String labelErase = 'Erase';
  static const String labelMax = 'Max';
  static const String labelConnect = 'CONNECT';
  static const String labelForkTrack = 'SPLIT FLOW';
  static const String labelUp = 'Up';
  static const String labelOverclock = 'SURGE';
  static const String labelResearch = 'RESEARCH';
  static const String labelRotate = 'ROTATE';
  static const String labelStep = 'Step';
  static const String labelSandbox = 'Sandbox';
  static const String labelTideRun = 'Tide Run';
  static const String labelDailyTide = 'Daily Tide';
  static const String labelBlueprints = 'Blueprints';
  static const String labelAutoPilot = 'Auto-Pilot';
  static const String labelStrategyGuide = 'Reef Guide';
  static const String labelFinishCashOut = 'Finish & Cash Out';
  static const String labelCashOut = 'Cash Out';
  static const String labelKeepPlaying = 'Keep Playing';
  static const String labelAbortToSandbox = 'Abort to Sandbox';
  static const String onboardingHintText =
      'Drag from Clam → Coral → Ferris Cove to earn Shells!';

  static String incomePerMinute(int pearls) => '+$pearls/m';
  static String upgradeCost(int cost) => '$cost';
}
