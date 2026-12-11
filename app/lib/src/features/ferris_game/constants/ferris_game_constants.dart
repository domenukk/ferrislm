import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';

/// Centralized constants for the Ferris Cozy Den, Coral Reef Foundry
/// strategy & automation game, Tide Dash & Parry Arcade, and session storage.
abstract final class FerrisGameConstants {
  const FerrisGameConstants._();

  // ===========================================================================
  // Session Storage & File Constants
  // ===========================================================================
  static const String sessionSubdirectoryName = 'ferris_sanctuary';
  static const String autosaveFileName = 'ferris_sanctuary_autosave.json';
  static const String saveSlotFilePrefix = 'ferris_save_';
  static const String saveSlotFileExtension = '.json';
  static const String webAutosaveStorageKey =
      'ferrislm.ferris_sanctuary.autosave';
  static const String webSaveSlotsStorageKey =
      'ferrislm.ferris_sanctuary.slots';
  static const String defaultSessionDirEnvVar = 'FLM_SESSION_DIR';
  static const String defaultQuickSaveName = 'Reef Checkpoint';

  // ===========================================================================
  // Grid & Simulation Constants (Coral Reef Foundry)
  // ===========================================================================
  static const int gridCols = 6;
  static const int gridRows = 4;
  static const int coreNestCol = 5;
  static const int coreNestRow = 0;
  static const int defaultTickIntervalMs = 450;
  static const int maxPacketsOnGrid = 28;
  static const double packetStepPerTick = 0.52;
  static const double splitterAdjacentBoost = 1.35;
  static const double quantizerMultiplierBase = 2.5;
  static const double quantizerMultiplierPerLevel = 0.75;
  static const double prismMultiplierBase = 3.2;
  static const double prismMultiplierPerLevel = 0.80;
  static const double moeRouterMultiplierBase = 1.8;
  static const double capacitorOverclockMultiplier = 2.0;
  static const double happyProductionMultiplier = 2.0;
  static const double happyMultiplierThreshold = 0.75;
  static const double autoFeedEnergyThreshold = 0.65;
  static const int autoFeedTokenCost = manualTreatCost;
  static const int autoUpgradeBaseCost = 45;
  static const int baseStationCapacity = 4;
  static const int bugSpawnModuloTicks = 22;
  static const double bugHappinessPenalty = 0.06;
  static const int turretZapBonusSparks = 4;
  static const double capacitorReadyChargeThreshold = 0.35;
  static const String labelRotate = 'Rotate';

  static String idleYieldSummaryWide(int shellsPerMin, int sparksPerMin) =>
      '+$shellsPerMin/m · +$sparksPerMin/m';

  static String idleYieldSummaryNarrow(int shellsPerMin, int sparksPerMin) =>
      '+$shellsPerMin/m · +$sparksPerMin/m';

  // ===========================================================================
  // Companion Vitals & Leveling Curve
  // ===========================================================================
  static const int initialLevel = 1;
  static const int maxLevel = 30;
  static const int baseXpPerLevel = 100;
  static const int xpGrowthPerLevel = 50;
  static const int xpPerOverflowSpark = 25;
  static const int initialComputeTokens = 180;
  static const int initialGoldenSparks = 15;
  static const double initialHappiness = 0.86;
  static const double initialEnergy = 0.84;
  static const double initialResonance = 0.78;
  static const double maxVitalStat = 1.0;
  static const double minVitalStat = 0.10;
  static const double minEnergyVitalStat = 0.0;
  static const double energyRegenPerMinute = 0.05;
  static const double happinessDecayPerTenMinutes = 0.02;

  // Care Action Stamina Costs & Deltas (Energy = Care Stamina)
  static const double petHeadEnergyDelta = -0.05;
  static const double petHeadEnergyCost = 0.05;
  static const double feedTreatEnergyDelta = -0.08;
  static const double feedTreatEnergyCost = 0.08;
  static const double powerNapEnergyDelta = 0.35;
  static const double powerNapEnergyCost = 0.0;
  static const double crabRaveEnergyDelta = -0.15;
  static const double crabRaveEnergyCost = 0.15;
  static const double supernovaEnergyDelta = -0.20;
  static const double supernovaEnergyCost = 0.20;

  // Care HUD & Auto-Pilot Copy
  static const String autoFeedRuleTitle =
      'WHEN Energy < 65% => Feed Kelp Snack';
  static const String autoFeedRuleDescription =
      'Automatically spends 12 Shells on Kelp Snacks to maintain energy and happiness.';
  static const String lowEnergyCareLabel = 'Low NRG';
  static const String companionXpTooltip =
      'Companion Level & XP Progress (Tide Runs & Care)';
  static const String companionEnergyTooltip =
      'Energy Care Stamina (Nap & Wall-Clock Rest Restore)';
  static const String companionMoodTooltip =
      'Mood (Snacks, Petting & Tide Jam Boost)';

  static const int manualTreatCost = 12;
  static const int manualUpgradeCostStep = 30;
  static const int maxStationLevel = 5;
  static const int cosmeticTokenUnlockCost = 50;
  static const int maxDailyCareXpActions = 8;
  static const int maxAccountTokens = 99999999;
  static const int maxAccountSparks = 99999999;
  static const int supernovaOverclockTicks = 28;

  // ===========================================================================
  // Arcade Mini-Game Constants (Tidepool Shell Catcher)
  // ===========================================================================
  static const double catcherInitialX = 0.50;
  static const double catcherCatchRadius = 0.16;
  static const double catcherStepX = 0.10;
  static const double catcherMaxHoverStepPerEvent = 0.14;
  static const int maxFallingItems = 12;
  static const int arcadeMaxLives = 3;
  static const int targetArcadeCatchTokens = 20;
  static const int targetArcade100Tokens = 100;
  static const int targetArcade500TotalTokens = 500;

  // ===========================================================================
  // Semantic & Test Widget Keys
  // ===========================================================================
  static const Key fullScreenOverlayKey = Key('ferris_game_fullscreen_overlay');
  static const Key closeAndPauseButtonKey =
      Key('ferris_game_close_pause_button');
  static const Key resumeFromChatPillKey = Key('ferris_game_resume_chat_pill');
  static const Key inferenceFinishedBannerKey =
      Key('ferris_game_inference_finished_banner');
  static const Key inferenceFinishedReturnButtonKey =
      Key('ferris_game_inference_return_button');
  static const Key inferenceStreamingPillKey =
      Key('ferris_game_inference_streaming_pill');
  static const Key levelUpBannerKey = Key('ferris_level_up_banner');
  static const Key levelUpDismissButtonKey =
      Key('ferris_level_up_dismiss_button');
  static const Key sanctuaryTabKey = Key('ferris_game_tab_sanctuary');
  static const Key foundryTabKey = Key('ferris_game_tab_foundry');
  static const Key arcadeTabKey = Key('ferris_game_tab_arcade');
  static const Key wardrobeTabKey = Key('ferris_game_tab_wardrobe');
  static const Key sessionsTabKey = Key('ferris_game_tab_sessions');
  static const Key foundryGridCanvasKey = Key('ferris_foundry_grid_canvas');
  static const Key stepSimulationButtonKey =
      Key('ferris_foundry_step_sim_button');
  static const Key rotateNodeButtonKey =
      Key('ferris_foundry_rotate_node_button');
  static const Key newGameButtonKey = Key('ferris_new_game_button');
  static const Key saveNewSessionButtonKey =
      Key('ferris_sessions_save_new_button');
  static const Key sessionNameFieldKey = Key('ferris_sessions_name_field');
}

/// Theme-adaptive Rust Oxblood / Warm Terracotta palette for the Ferris Game
/// supporting Dark (Rust Oxblood), Light (Warm Alabaster/Terracotta), and
/// Lights Out (Pitch-Black OLED Oxblood) color schemes.
@immutable
class FerrisGameThemePalette {
  final bool isDark;
  final bool isLightsOut;
  final Color scaffoldBg;
  final Color headerBg;
  final Color cardBg;
  final Color elevatedCardBg;
  final Color boardBg;
  final Color emptyTileBg;
  final Color primaryText;
  final Color secondaryText;
  final Color subtleBorder;
  final Color accentBorder;
  final Color pillUnselectedBg;
  final Color pillSelectedBg;

  const FerrisGameThemePalette({
    required this.isDark,
    required this.isLightsOut,
    required this.scaffoldBg,
    required this.headerBg,
    required this.cardBg,
    required this.elevatedCardBg,
    required this.boardBg,
    required this.emptyTileBg,
    required this.primaryText,
    required this.secondaryText,
    required this.subtleBorder,
    required this.accentBorder,
    required this.pillUnselectedBg,
    required this.pillSelectedBg,
  });

  /// Standard dark palette for tests and previews.
  static const FerrisGameThemePalette dark = FerrisGameThemePalette(
    isDark: true,
    isLightsOut: false,
    scaffoldBg: Color(0xFF110807),
    headerBg: Color(0xFF170B09),
    cardBg: Color(0xFF1E0F0C),
    elevatedCardBg: Color(0xFF281410),
    boardBg: Color(0xFF110807),
    emptyTileBg: Color(0xFF331D17),
    primaryText: Color(0xFFF7ECE8),
    secondaryText: Color(0xFFC7B3AC),
    subtleBorder: Color(0xFF331812),
    accentBorder: Color(0x8CFF5722),
    pillUnselectedBg: Color(0xFF21100C),
    pillSelectedBg: Color(0xFF3B1A14),
  );

  /// Standard light palette for tests and previews.
  static const FerrisGameThemePalette light = FerrisGameThemePalette(
    isDark: false,
    isLightsOut: false,
    scaffoldBg: Color(0xFFFAF6F4),
    headerBg: Color(0xFFFFF9F6),
    cardBg: Color(0xFFFFFFFF),
    elevatedCardBg: Color(0xFFFFF1EB),
    boardBg: Color(0xFFFAF6F4),
    emptyTileBg: Color(0xFFD6C7BE),
    primaryText: Color(0xFF24100C),
    secondaryText: Color(0xFF6E473B),
    subtleBorder: Color(0xFFE6CFC7),
    accentBorder: Color(0x73E64A19),
    pillUnselectedBg: Color(0xFFF5EAE5),
    pillSelectedBg: Color(0xFFFFDDD0),
  );

  factory FerrisGameThemePalette.of(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final bool isDark = scheme.brightness == Brightness.dark;
    final bool isLightsOut =
        isDark && scheme.surface == const Color(0xFF000000);

    if (!isDark) {
      // Light Mode: Calm, seamless warm alabaster canvas
      return FerrisGameThemePalette(
        isDark: false,
        isLightsOut: false,
        scaffoldBg: const Color(0xFFFAF6F4),
        headerBg: const Color(0xFFFFF9F6),
        cardBg: const Color(0xFFFFFFFF),
        elevatedCardBg: const Color(0xFFFFF1EB),
        boardBg: const Color(0xFFFAF6F4),
        emptyTileBg: const Color(0xFFD6C7BE),
        primaryText: const Color(0xFF24100C),
        secondaryText: const Color(0xFF6E473B),
        subtleBorder: const Color(0xFFE6CFC7),
        accentBorder: ThemeConstants.primarySeedColor.withValues(alpha: 0.45),
        pillUnselectedBg: const Color(0xFFF5EAE5),
        pillSelectedBg: const Color(0xFFFFDDD0),
      );
    }

    if (isLightsOut) {
      // Lights Out OLED Mode: True #000000 pitch black
      return FerrisGameThemePalette(
        isDark: true,
        isLightsOut: true,
        scaffoldBg: const Color(0xFF000000),
        headerBg: const Color(0xFF000000),
        cardBg: const Color(0xFF0B0706),
        elevatedCardBg: const Color(0xFF140B09),
        boardBg: const Color(0xFF000000),
        emptyTileBg: const Color(0xFF261814),
        primaryText: const Color(0xFFF7ECE8),
        secondaryText: const Color(0xFFC7B3AC),
        subtleBorder: const Color(0xFF24120E),
        accentBorder: ThemeConstants.rustAccentGlow.withValues(alpha: 0.55),
        pillUnselectedBg: const Color(0xFF120907),
        pillSelectedBg: const Color(0xFF2E150F),
      );
    }

    // Dark Mode: Calm matte dark surface — puts nodes and streams in focus
    return FerrisGameThemePalette(
      isDark: true,
      isLightsOut: false,
      scaffoldBg: const Color(0xFF110807),
      headerBg: const Color(0xFF170B09),
      cardBg: const Color(0xFF1E0F0C),
      elevatedCardBg: const Color(0xFF281410),
      boardBg: const Color(0xFF110807),
      emptyTileBg: const Color(0xFF331D17),
      primaryText: ThemeConstants.darkOnSurface,
      secondaryText: ThemeConstants.darkOnSurfaceVariant,
      subtleBorder: const Color(0xFF331812),
      accentBorder: ThemeConstants.rustAccentGlow.withValues(alpha: 0.55),
      pillUnselectedBg: const Color(0xFF21100C),
      pillSelectedBg: const Color(0xFF3B1A14),
    );
  }
}

/// Custom theme-adaptive Rust Pill Button that replaces Material 3 RawChip /
/// ActionChip / ChoiceChip so text always renders with crisp Roboto glyphs
/// across Mobile and Desktop in Light, Dark, and Lights Out themes.
class FerrisRustPillButton extends StatelessWidget {
  final Key? pillKey;
  final Widget? leading;
  final IconData? icon;
  final Color? iconColor;
  final String label;
  final bool isSelected;
  final VoidCallback onTap;
  final EdgeInsetsGeometry padding;

  const FerrisRustPillButton({
    super.key,
    this.pillKey,
    this.leading,
    this.icon,
    this.iconColor,
    required this.label,
    this.isSelected = false,
    required this.onTap,
    this.padding = const EdgeInsets.symmetric(horizontal: 12.0, vertical: 7.0),
  });

  @override
  Widget build(BuildContext context) {
    final palette = FerrisGameThemePalette.of(context);
    final Color effectiveAccent = iconColor ?? ThemeConstants.rustAccentGlow;
    final Color bg = isSelected
        ? (palette.isDark
            ? effectiveAccent.withValues(alpha: 0.24)
            : palette.pillSelectedBg)
        : palette.pillUnselectedBg;
    final Color borderCol = isSelected
        ? effectiveAccent.withValues(alpha: 0.85)
        : palette.subtleBorder;

    return Material(
      key: pillKey,
      color: Colors.transparent,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(999.0),
        child: Container(
          padding: padding,
          decoration: BoxDecoration(
            color: bg,
            borderRadius: BorderRadius.circular(999.0),
            border: Border.all(
              color: borderCol,
              width: isSelected ? 1.6 : 1.0,
            ),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              if (leading != null) ...<Widget>[
                leading!,
                const SizedBox(width: 6.0),
              ] else if (icon != null) ...<Widget>[
                Icon(icon, size: 15.5, color: effectiveAccent),
                const SizedBox(width: 6.0),
              ],
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontFamily: 'Roboto',
                    color: palette.primaryText,
                    fontWeight: isSelected ? FontWeight.w700 : FontWeight.w600,
                    fontSize: 12.0,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
