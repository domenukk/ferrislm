import 'package:flutter/material.dart';

/// Theming, color seeds, animation timings, and typography constants.
abstract final class ThemeConstants {
  /// Standard monospace font family name across platforms.
  static const String monospaceFontFamily = 'monospace';

  /// Cross-platform fallback list when the system monospace font family is resolved.
  static const List<String> monospaceFontFallback = <String>[
    'RobotoMono',
    'Consolas',
    'Courier New',
    'Menlo',
    'Roboto',
  ];

  /// Standard sans-serif font family name across platforms.
  static const String sansFontFamily = 'Roboto';

  /// Cross-platform fallback list when the system sans-serif font family is resolved.
  static const List<String> sansFontFallback = <String>[
    'Roboto',
    'Segoe UI',
    'Arial',
    'Helvetica Neue',
    'sans-serif',
  ];

  /// Subtle positive letter spacing for inline code chips and CLI flags so
  /// consecutive hyphens (`--user`, `--suite=mmlu_pro`) never touch or merge.
  static const double inlineCodeLetterSpacing = 0.45;

  /// Primary seed color for Material 3 dynamic color generation (Rust orange-red, WCAG AA >= 4.5:1 with white).
  static const Color primarySeedColor = Color(0xFFCC4718);

  /// Light-mode primary color tuned for WCAG AA (>= 4.5:1) against all light surfaces and white text (6.14:1).
  static const Color lightPrimaryColor = Color(0xFFB0380D);

  /// Vibrant rust accent for glowing highlights and active focus.
  static const Color rustAccentGlow = Color(0xFFF26333);

  /// Warm secondary peach accent for dark theme highlights.
  static const Color rustSecondaryPeach = Color(0xFFFFB48A);

  /// Secondary accent color (Deep rust oxblood).
  static const Color secondarySeedColor = Color(0xFF8B2500);

  /// Tertiary warm accent (Burnt sienna / terracotta).
  static const Color tertiarySeedColor = Color(0xFFA03010);

  /// Dark surface background tint (Deep warm burnt rust-iron).
  static const Color darkSurfaceColor = Color(0xFF140906);

  /// Darkest surface lowest background (Deep charcoal rust-iron).
  static const Color darkSurfaceLowest = Color(0xFF0E0604);

  /// Deep rust-sienna card background.
  static const Color darkCardColor = Color(0xFF1D0D08);

  /// Dark rust terracotta container background.
  static const Color darkContainerColor = Color(0xFF26110A);

  /// High dark rust container background.
  static const Color darkContainerHigh = Color(0xFF32170E);

  /// Highest dark rust container background.
  static const Color darkContainerHighest = Color(0xFF3F1D12);

  /// True pitch black surface for Lights Out theme.
  static const Color lightsOutSurfaceColor = Color(0xFF000000);

  /// True pitch black lowest surface for Lights Out theme.
  static const Color lightsOutSurfaceLowest = Color(0xFF000000);

  /// Deepest charcoal oxblood card background for Lights Out theme.
  static const Color lightsOutCardColor = Color(0xFF0A0403);

  /// Deep dark wine container background for Lights Out theme.
  static const Color lightsOutContainerColor = Color(0xFF140806);

  /// High dark wine container background for Lights Out theme.
  static const Color lightsOutContainerHigh = Color(0xFF1E0C09);

  /// Highest dark wine container background for Lights Out theme.
  static const Color lightsOutContainerHighest = Color(0xFF2A110D);

  /// High-contrast crisp warm on-surface text for dark theme.
  static const Color darkOnSurface = Color(0xFFF7ECE8);

  /// High-contrast warm secondary text for dark theme.
  static const Color darkOnSurfaceVariant = Color(0xFFC7B3AC);

  /// Crisp warm light surface background.
  static const Color lightSurfaceColor = Color(0xFFFAF6F4);

  /// Crisp light card background (Pure white).
  static const Color lightCardColor = Color(0xFFFFFFFF);

  /// Light theme primary container (Soft peach-orange tint for user bubble).
  static const Color lightPrimaryContainer = Color(0xFFFFEDE6);

  /// Light theme on-primary-container text (Rich dark rust-orange, WCAG AAA >= 7:1 against lightPrimaryContainer).
  static const Color lightOnPrimaryContainer = Color(0xFF7C270A);

  /// Warm rust-coral error foreground on dark/OLED surfaces (WCAG AA >= 5.5:1 against darkSurfaceColor).
  static const Color darkErrorColor = Color(0xFFEF6C4D);

  /// Deep oxblood on-error text paired with [darkErrorColor].
  static const Color darkOnErrorColor = Color(0xFF2D0A03);

  /// Rich burnt terracotta/oxblood rust-red error container on dark/OLED surfaces.
  static const Color darkErrorContainerColor = Color(0xFF6B2210);

  /// Crisp warm peach-ivory text on [darkErrorContainerColor] (WCAG AAA >= 8.5:1).
  static const Color darkOnErrorContainerColor = Color(0xFFFFE5DC);

  /// Deep warm rust-crimson error color on light surfaces (WCAG AA >= 5.4:1 against white).
  static const Color lightErrorColor = Color(0xFFB93114);

  /// Crisp white on-error text paired with [lightErrorColor].
  static const Color lightOnErrorColor = Color(0xFFFFFFFF);

  /// Soft warm terracotta-blush error container on light surfaces.
  static const Color lightErrorContainerColor = Color(0xFFFDE6DF);

  /// Rich dark oxblood-rust text on [lightErrorContainerColor] (WCAG AAA >= 9.5:1).
  static const Color lightOnErrorContainerColor = Color(0xFF561405);

  /// Dark theme primary bubble text color (Warm crisp peach-white).
  static const Color darkOnPrimaryBubble = Color(0xFFFFF8F5);

  /// Dark theme primary bubble secondary/bullet text color.
  static const Color darkOnPrimaryBubbleVariant = Color(0xCCFFF8F5);

  /// Inline code background on dark primary bubble.
  static const Color darkPrimaryBubbleCodeBg = Color(0x52090B0E);

  /// Inline code border on dark primary bubble.
  static const Color darkPrimaryBubbleCodeBorder = Color(0x47FFF0E6);

  /// Inline code background in dark theme.
  static const Color darkInlineCodeBg = Color(0xFF24100C);

  /// Inline code background in light theme.
  static const Color lightInlineCodeBg = Color(0xFFF5EBE6);

  /// Inline code border in dark theme.
  static const Color darkInlineCodeBorder = Color(0xFF4A2018);

  /// Inline code border in light theme.
  static const Color lightInlineCodeBorder = Color(0xFFE0CFC6);

  /// Inline code text color in dark theme (Warm peach accent).
  static const Color darkInlineCodeFg = Color(0xFFFFB48A);

  /// Inline code text color in light theme (Deep rust terracotta).
  static const Color lightInlineCodeFg = Color(0xFF9A3412);

  /// Inline code background opacity on light primary bubble.
  static const double lightBubbleCodeBgOpacity = 0.08;

  /// Inline code border opacity on light primary bubble.
  static const double lightBubbleCodeBorderOpacity = 0.20;

  /// Bullet and secondary text opacity on light primary bubble.
  static const double lightBubbleSecondaryOpacity = 0.80;

  /// Execution path warning background tint.
  static const Color executionBannerColor = Color(0xFFFFF3E0);

  /// Execution path warning text color.
  static const Color executionBannerTextColor = Color(0xFFE65100);

  /// Green indicator color for context budget healthy state.
  static const Color budgetGreenColor = Color(0xFF2E7D32);

  /// Amber indicator color for context budget warning state.
  static const Color budgetAmberColor = Color(0xFFF57C00);

  /// Red indicator color for context budget critical state (Warm rust-crimson).
  static const Color budgetRedColor = Color(0xFFC23A1C);

  /// Quick feedback animation duration (100ms).
  static const Duration animationQuick = Duration(milliseconds: 100);

  /// Standard fast animation duration (150ms).
  static const Duration animationFast = Duration(milliseconds: 150);

  /// Smooth transition animation duration (200ms).
  static const Duration animationSmooth = Duration(milliseconds: 200);

  /// Standard medium transition duration (250ms).
  static const Duration animationMedium = Duration(milliseconds: 250);

  /// Extended transition duration for drawers and panels (350ms).
  static const Duration animationSlow = Duration(milliseconds: 350);

  /// Long transition duration (500ms).
  static const Duration animationLong = Duration(milliseconds: 500);

  /// Standard duration for informational feedback snackbars (1500ms).
  static const Duration snackBarDisplayDuration = Duration(milliseconds: 1500);

  /// Hairline border opacity for card and container outlines.
  static const double borderOpacitySubtle = 0.10;

  /// Medium border opacity for secondary card and section outlines.
  static const double borderOpacityMedium = 0.25;

  /// Emphasised border opacity for controls that signal elevated risk.
  static const double borderOpacityStrong = 0.50;

  /// Divider and separator opacity for structural rules between panes.
  static const double dividerOpacity = 0.06;

  /// Background tint opacity for accent badges, chips, and pills.
  static const double tintOpacitySubtle = 0.10;

  /// Highlight background opacity for code blocks and cards.
  static const double codeBlockBgOpacity = 0.08;

  /// Disabled element opacity.
  static const double disabledOpacity = 0.38;

  /// Active pill container alpha.
  static const double pillActiveAlpha = 0.70;

  /// Inactive pill container alpha.
  static const double pillInactiveAlpha = 0.50;

  /// Typing caret width in pixels.
  static const double typingCaretWidth = 2.0;

  /// Typing caret height in pixels.
  static const double typingCaretHeight = 16.0;

  /// Web URL query parameter key for theme selection.
  static const String themeQueryParam = 'theme';

  /// Wire name for system theme mode.
  static const String themeWireSystem = 'system';

  /// Wire name for light theme mode.
  static const String themeWireLight = 'light';

  /// Wire name for dark theme mode.
  static const String themeWireDark = 'dark';

  /// Wire name for lights out theme mode.
  static const String themeWireLightsOut = 'lights_out';

  /// Alternative wire name alias for lights out.
  static const String themeWireLightsOutAlt = 'lightsout';

  /// Alternative wire name alias for black.
  static const String themeWireBlackAlt = 'black';

  // Generated Mascot & Painter Constants
  static const Color ferrisCyanGlow = Color(0xFF00D2FF);
  static const Color ferrisBlueLight = Color(0xFF38BDF8);
  static const Color ferrisIndigo = Color(0xFF6366F1);
  static const Color ferrisPurple = Color(0xFFA855F7);
  static const Color ferrisPink = Color(0xFFEC4899);
  static const Color ferrisRose = Color(0xFFF43F5E);
  static const Color ferrisOrangeLight = Color(0xFFF97316);
  static const Color ferrisAmber = Color(0xFFFBBF24);
  static const Color ferrisIndigoMuted = Color(0xFF818CF8);
  static const Color ferrisCyanLight = Color(0xFFBAF7FF);
  static const Color ferrisBlueDark = Color(0xFF0284C7);
  static const Color ferrisBlueDeep = Color(0xFF034975);
  static const Color ferrisPurpleDark = Color(0xFF9333EA);
  static const Color ferrisPurpleDeep = Color(0xFF6B21A8);
  static const Color ferrisRustDark = Color(0xFFA52B00);
  static const Color ferrisRustDeep = Color(0xFFBD3200);
  static const Color ferrisOrangeGlow = Color(0xFFFF6A26);
  static const Color ferrisOrangeBase = Color(0xFFF74C00);
  static const Color ferrisOrangeBright = Color(0xFFFF5D17);
  static const Color ferrisOrangeShadow = Color(0xFFCD3800);
  static const Color ferrisEyeBlack = Color(0xFF111827);
  static const Color ferrisBlush = Color(0xFFFF8A65);
  static const Color ferrisTongue = Color(0xFFFF7043);

  static const Color githubBgDark = Color(0xFF140806);
  static const Color githubBgLight = Color(0xFFF6F8FA);
  static const Color githubTextDark = Color(0xFFF3E7E3);
  static const Color githubTextLight = Color(0xFF24292F);
  static const Color githubGrayMutedDark = Color(0xFF8C6D64);
  static const Color githubGrayMutedLight = Color(0xFF8C959F);
  static const Color githubAlertGreenDark = Color(0x332EA043);
  static const Color githubAlertGreenLight = Color(0x33DAFBE1);
  static const Color githubTextGreenDark = Color(0xFF7EE787);
  static const Color githubTextGreenLight = Color(0xFF1A7F37);
  static const Color githubAlertRedDark = Color(0x33F85149);
  static const Color githubAlertRedLight = Color(0x33FFEBE9);
  static const Color githubTextRedDark = Color(0xFFFF7B72);
  static const Color githubTextRedLight = Color(0xFFCF222E);
  static const Color githubLineDark = Color(0xFF1B0B08);
  static const Color githubLineLight = Color(0xFFF8F9FB);

  static const Color codeBgDark = Color(0xFF140806);
  static const Color codeBgLight = Color(0xFFF8FAFC);
  static const Color codeKeywordDark = Color(0xFF569CD6);
  static const Color codeKeywordLight = Color(0xFF0000FF);
  static const Color codeStringDark = Color(0xFFCE9178);
  static const Color codeStringLight = Color(0xFFA31515);
  static const Color codeCommentDark = Color(0xFF6A9955);
  static const Color codeCommentLight = Color(0xFF008000);
  static const Color codeTypeDark = Color(0xFFB5CEA8);
  static const Color codeTypeLight = Color(0xFF098658);
  static const Color codeTextDark = Color(0xFFD4D4D4);

  static const Color trajectoryBadgeBlue = Color(0xFF1565C0);
  static const Color trajectoryBadgePurple = Color(0xFF6A1B9A);
  static const Color trajectoryBadgeGreen = Color(0xFF2E7D32);

  /// Semantic success indicator color for light surfaces (emerald green, WCAG AA compliant).
  static const Color rustSuccess = Color(0xFF2E7D32);

  /// Bright mint-emerald success indicator color for dark surfaces (WCAG AAA >= 7:1).
  static const Color rustSuccessDark = Color(0xFF6EE7B7);

  /// Status success color alias for state export/import status indicators.
  static const Color statusSuccessColor = rustSuccess;

  /// Resolves a high-contrast semantic success color for [brightness].
  static Color statusSuccessColorFor(Brightness brightness) =>
      brightness == Brightness.dark ? rustSuccessDark : statusSuccessColor;
  static const Color trajectoryBadgeOrange = Color(0xFFE65100);
  static const Color trajectoryBadgePink = Color(0xFFC2185B);
  static const Color trajectoryBadgeGray = Color(0xFF37474F);

  /// Diff line stats badge teal accent.
  static const Color codeDiffBadgeTeal = Color(0xFF00796B);

  static const Color chatThinkingPurple = Color(0xFFC084FC);

  /// YOLO (auto-approve) mode accent: warm amber that reads as a warning.
  static const Color yoloAmber = Color(0xFFFFC107);

  /// Stronger YOLO amber for filled confirmation buttons.
  static const Color yoloAmberStrong = Color(0xFFFF8F00);

  /// Deep YOLO amber for translucent banner backgrounds.
  static const Color yoloAmberDeep = Color(0xFFFF6F00);

  /// Light YOLO amber for banner text on dark surfaces.
  static const Color yoloAmberLight = Color(0xFFFFD54F);

  /// Warm apricot-amber accent for pending approval/question indicators on dark surfaces.
  static const Color decisionAccentDark = Color(0xFFFFAB66);

  /// Warm burnt-amber accent for pending approval/question indicators on light surfaces.
  static const Color decisionAccentLight = Color(0xFFB54708);

  /// Warm dark terracotta badge container for pending approval/question pills.
  static const Color decisionBadgeBgDark = Color(0xFF3B1D0C);

  /// Crisp warm peach foreground for dark pending approval/question pills.
  static const Color decisionBadgeFgDark = Color(0xFFFFCCA3);

  /// Soft warm amber badge container for light pending approval/question pills.
  static const Color decisionBadgeBgLight = Color(0xFFFFEDD5);

  /// Deep rust-amber foreground for light pending approval/question pills.
  static const Color decisionBadgeFgLight = Color(0xFF9A3412);

  /// Subtle warm terracotta row highlight for awaiting-decision conversations in dark mode.
  static const Color decisionTileTintDark = Color(0x22E57A35);

  /// Subtle warm amber row highlight for awaiting-decision conversations in light mode.
  static const Color decisionTileTintLight = Color(0x16E57A35);

  /// Resolves the pending-decision accent color for [brightness] without M3 olive tertiary drift.
  static Color decisionAccentFor(Brightness brightness) =>
      brightness == Brightness.dark ? decisionAccentDark : decisionAccentLight;

  /// Resolves the pending-decision badge background for [brightness].
  static Color decisionBadgeBgFor(Brightness brightness) =>
      brightness == Brightness.dark
          ? decisionBadgeBgDark
          : decisionBadgeBgLight;

  /// Resolves the pending-decision badge foreground for [brightness].
  static Color decisionBadgeFgFor(Brightness brightness) =>
      brightness == Brightness.dark
          ? decisionBadgeFgDark
          : decisionBadgeFgLight;

  /// Resolves the subtle awaiting-decision tile background tint for [brightness].
  static Color decisionTileTintFor(Brightness brightness) =>
      brightness == Brightness.dark
          ? decisionTileTintDark
          : decisionTileTintLight;
  static const Color chatThinkingBg = Color(0xFF2E1065);
  static const Color chatThinkingBorder = Color(0xFF7C3AED);
  static const Color chatThinkingText = Color(0xFFE9D5FF);

  /// Background surface opacity for ReasoningCard container.
  static const double reasoningCardBgOpacity = 0.50;

  /// Border outline opacity for idle ReasoningCard.
  static const double reasoningCardBorderOpacity = 0.22;

  /// Base alpha for active reasoning pulse glow.
  static const double reasoningPulseBaseAlpha = 0.28;

  /// Shadow glow alpha for active reasoning spinner.
  static const double reasoningPulseGlowAlpha = 0.55;

  /// Background alpha for model fitness verdict badges.
  static const double fitnessBadgeBgAlpha = 0.12;

  /// Text alpha for muted model ID in fitness badge chips.
  static const double fitnessBadgeModelMutedAlpha = 0.85;

  /// Background alpha for prompt history toolbar pill.
  static const double promptHistoryBgAlpha = 0.38;

  /// Border outline alpha for prompt history toolbar pill.
  static const double promptHistoryBorderAlpha = 0.28;

  /// Background alpha for active TTS speaking pill.
  static const double ttsSpeakingBgAlpha = 0.12;

  /// Border outline alpha for active TTS speaking pill.
  static const double ttsSpeakingBorderAlpha = 0.40;

  /// Background alpha for active thinking mode pill override.
  static const double thinkingPillOverrideBgAlpha = 0.14;

  /// Background alpha for default thinking mode pill container.
  static const double thinkingPillDefaultBgAlpha = 0.45;

  /// Border outline alpha for active thinking mode pill override.
  static const double thinkingPillOverrideBorderAlpha = 0.45;

  /// Icon alpha for compact session mode pill in standard mode.
  static const double sessionModeCompactAlpha = 1.0;

  /// Background alpha for elevated context budget indicators.
  static const double budgetElevatedBgAlpha = 0.12;

  /// Background alpha for context budget ring track.
  static const double budgetRingTrackAlpha = 0.18;

  /// Background alpha for context budget backlog badge.
  static const double budgetBacklogBgAlpha = 0.60;

  /// Background alpha for linear context budget bar track.
  static const double budgetTrackAlpha = 0.15;

  /// Background alpha for paused queue pill bar container.
  static const double queuePillPausedBgAlpha = 0.15;

  /// Background alpha for active queue pill bar container.
  static const double queuePillActiveBgAlpha = 0.12;

  /// Border outline alpha for paused queue pill bar.
  static const double queuePillPausedBorderAlpha = 0.50;

  /// Border outline alpha for active queue pill bar.
  static const double queuePillActiveBorderAlpha = 0.35;

  /// Background alpha for paused banner inside QueueBottomSheet.
  static const double queuePausedBannerBgAlpha = 0.12;

  /// Border outline alpha for paused banner inside QueueBottomSheet.
  static const double queuePausedBannerBorderAlpha = 0.50;

  /// Background alpha for next turn badge inside QueueBottomSheet.
  static const double queueBadgeNextTurnBgAlpha = 0.15;

  /// Alpha for modal bottom sheet drag handle pill.
  static const double bottomSheetHandleAlpha = 0.40;

  /// Alpha for empty state illustration icons.
  static const double emptyStateIconAlpha = 0.50;

  /// Background alpha for docked ComposerActionDeck header container.
  static const double actionDeckHeaderAlpha = 0.50;

  /// Background alpha for @ mention autocomplete header banner.
  static const double atMentionHeaderAlpha = 0.45;

  /// Background alpha for selected mention item inside autocomplete list.
  static const double atMentionSelectedAlpha = 0.38;

  /// Background alpha for category badge pills in @ mention list.
  static const double atMentionBadgeBgAlpha = 0.14;

  /// Background alpha for inline shell mode (! SHELL) pill.
  static const double inlineShellBgAlpha = 0.18;

  /// Border outline alpha for inline shell mode (! SHELL) pill.
  static const double inlineShellBorderAlpha = 0.65;

  /// Background alpha for terminal command status badges.
  static const double terminalStatusBadgeBgAlpha = 0.12;

  /// Border outline alpha for terminal command status badges.
  static const double terminalStatusBadgeBorderAlpha = 0.30;

  /// Background alpha for configuration provenance badge.
  static const double configProvenanceAlpha = 0.65;

  /// Background alpha for configuration diff value boxes.
  static const double configBoxBgAlpha = 0.30;

  /// Border outline alpha for configuration diff value boxes.
  static const double configBoxBorderAlpha = 0.40;

  /// Border outline alpha for command approval card payload container.
  static const double commandPayloadBorderAlpha = 0.25;

  /// Background alpha for compact shrunken file pill in ToolCard.
  static const double filePillBgAlpha = 0.45;

  /// Background alpha for inline granular scopes drawer in ApprovalBar.
  static const double granularDrawerBgAlpha = 0.92;

  /// Background alpha for repack progress card container.
  static const double repackCardBgAlpha = 0.30;

  /// Border outline alpha for repack progress card container.
  static const double repackCardBorderAlpha = 0.20;

  /// Track background alpha for repack linear progress indicator.
  static const double repackProgressTrackAlpha = 0.10;

  /// Background alpha for multimodal capability badge pill in ModelCard.
  static const double multimodalBadgeBgAlpha = 0.14;

  /// Border outline alpha for capability check banner.
  static const double capabilityBorderAlpha = 0.20;

  /// Background alpha for capability check banner in dark mode.
  static const double capabilityBgAlphaDark = 0.18;

  /// Background alpha for capability check banner in light mode.
  static const double capabilityBgAlphaLight = 0.10;

  /// Background alpha for OPFS verified local cache badge.
  static const double hfVerifiedBadgeBgAlpha = 0.16;

  /// Border outline alpha for configuration provenance badge.
  static const double configProvenanceBorderAlpha = 0.45;
}
