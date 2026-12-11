import 'package:flutter/foundation.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for desktop and mobile command palettes, goal setup sheets, and skill consent gates.
@immutable
abstract final class CommandPaletteConstants {
  // Desktop Command Palette Keys
  static const String desktopPaletteDialogKey =
      'desktop_command_palette_dialog';
  static const String desktopPaletteSearchFieldKey =
      'desktop_command_palette_search_field';
  static const String desktopPaletteEscButtonKey =
      'desktop_command_palette_esc_button';
  static const String desktopPaletteListKey = 'desktop_command_palette_list';
  static String desktopCommandItemKey(String id) => 'desktop_command_item_$id';

  // Mobile Command Palette Keys
  static const String mobilePaletteModalKey = 'mobile_command_palette_modal';
  static const String mobilePaletteSearchFieldKey =
      'mobile_command_palette_search_field';
  static String mobileCommandItemKey(String id) => 'mobile_command_item_$id';

  // Goal Setup Sheet Keys
  static const String goalSetupSheetKey = 'goal_setup_sheet';
  static const String goalTokensFieldKey = 'goal_tokens_field';
  static const String goalMinutesFieldKey = 'goal_minutes_field';
  static const String goalConditionsFieldKey = 'goal_conditions_field';
  static const String goalSubmitButtonKey = 'goal_submit_button';

  // Skill Consent Dialog Keys
  static const String skillConsentDialogKey = 'skill_consent_dialog';
  static const String skillConsentDenyButtonKey = 'skill_consent_deny_button';
  static const String skillConsentGrantButtonKey = 'skill_consent_grant_button';

  // Categories
  static const String categoryWorkbench = 'Workbench Panels';
  static const String categoryCommands = 'Agent & Slash Commands';
  static const String categoryModel = 'Model & Inference';
  static const String categoryWorkspace = 'Desktop Workspace';
  static const String categoryNavigation = 'Navigation & Settings';
  static const String categoryActions = 'Quick Actions & Theme';

  // Labels & Identifiers
  static const String escLabel = 'ESC';
  static const String workbenchTitlePrefix = 'Workbench:';
  static const String desktopCommandPaletteHintUltraCompact =
      'Search commands...';
  static const String slashDiffCommandId = 'slash_diff';
  static const String slashAgentsCommandId = 'slash_agents';
  static const String consentRequiresPromptLabel = 'Requires Consent';
  static const String consentGrantedLabel = 'Consented';
  static const String consentDeniedLabel = 'Denied';
  static const String tuneAssistantTitle = 'Tune Assistant';

  static String formatGoalSetSlashCommand({
    required int tokens,
    required int mins,
    required String stop,
  }) =>
      '/goal set --max-tokens $tokens --timeout-mins $mins ${stop.trim()}';

  // Layout Metrics
  static const double dialogMaxWidth = 640.0;
  static const double dialogMaxHeight = 528.0;
  static const double dialogAlignmentY = -0.45;
  static const double dialogElevation = 16.0;
  static const double dialogHorizontalInset = 16.0;
  static const double dialogVerticalInset = 24.0;
  static const double headerIconSize = 20.0;
  static const double itemIconSize = 18.0;
  static const double escFontSize = 10.0;
  static const double categoryBadgeFontSize = 9.5;
  static const double shortcutBadgeFontSize = 10.5;
  static const double itemSubtitleFontSize = 11.5;
  static const double footerFontSize = 11.0;
  static const double mobileAnonymousNoticeFontSize = 12.0;
  static const double mobileDestructiveBadgeFontSize = 10.0;
  static const double mobileDestructiveFillAlpha = 0.12;
  static const double selectedRowFillAlpha = 0.14;
  static const double categoryBadgeFillAlpha = 0.50;
  static const double borderOutlineAlpha = 0.35;
  static const double hintTextAlpha = 0.70;
  static const double goalHandleAlpha = 0.35;
  static const double goalInputFillAlpha = 0.40;
  static const double skillConsentBadgeBorderAlpha = 0.30;
  static const double skillConsentWarningFillAlpha = 0.12;
  static const double skillConsentWarningBorderAlpha = 0.40;
  static const double badgeRadius = 4.0;
  static const double emptyPadding = 32.0;
  static const double itemVerticalPadding = 10.0;
  static const double itemHorizontalPadding = 16.0;
  static const double headerHorizontalPadding = 16.0;
  static const double headerTopPadding = 14.0;
  static const double headerBottomPadding = 10.0;
  static const double footerHorizontalPadding = 16.0;
  static const double footerVerticalPadding = 8.0;
  static const double mobileModalMaxHeight = 400.0;
  static const double narrowBreakpoint = 560.0;
  static const double ultraNarrowBreakpoint = 360.0;
  static const int itemSubtitleMaxLines = 2;
}
