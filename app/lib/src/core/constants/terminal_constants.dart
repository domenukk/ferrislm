import 'package:flutter/material.dart';

/// Centralized UI keys, breakpoints, labels, and console color palette for the User Terminal & IPython Pane.
@immutable
abstract final class TerminalConstants {
  // --- Widget Keys ---
  static const String paneKey = 'user_terminal_pane';
  static const String searchFieldKey = 'user_terminal_search_field';
  static const String searchClearButtonKey =
      'user_terminal_search_clear_button';
  static const String emptyDeckKey = 'terminal_empty_session_deck';
  static const String promptCursorWidgetKey = 'terminal_prompt_block_cursor';

  // --- Prompt Cursor Geometry ---
  static const double promptCursorWidth = 7.0;
  static const double promptCursorHeight = 15.0;
  static const double idleCursorFillAlpha = 0.18;
  static const double idleCursorBorderAlpha = 0.72;
  static const double idleCursorBorderWidth = 1.2;
  static const double idleHintGapPx = 6.0;

  // --- Empty Session Canvas & Starter Rows ---
  static const String pythonReplBannerPrefix = 'Python 3.12 (monty) · ';
  static const String pythonReplBannerHint =
      'Type expressions, statements, or %whos / %reset.';
  static const String shellBannerPrefix = 'ferrislm · ';
  static const double starterBannerFontSize = 12.0;
  static const double starterBannerLineHeight = 1.45;
  static const double starterHintFontSize = 11.5;
  static const double starterCommandFontSize = 12.0;
  static const double starterDescriptionFontSize = 11.0;
  static const double starterRowRadius = 5.0;
  static const double starterIconSize = 13.0;
  static const double starterCommandMaxWidth = 280.0;
  static const double starterRowVerticalPad = 5.5;
  static const double starterRowHorizontalPad = 6.0;
  static const double starterSectionTopGap = 10.0;
  static const double starterCanvasHorizontalPad = 2.0;
  static const double starterCanvasVerticalPad = 4.0;

  // --- Transcript Cells ---
  static const double compactBlockBreakpoint = 460.0;
  static const double transcriptRailWidth = 2.0;
  static const double transcriptHoverRadius = 4.0;
  static const double pythonTranscriptRailAlpha = 0.24;
  static const double pythonTranscriptRailHoverAlpha = 0.58;
  static const double idleBlockActionOpacity = 0.45;
  static const double touchBlockActionOpacity = 0.68;
  static const double subtleOriginBadgeAlpha = 0.65;
  static const double blockActionMinExtent = 26.0;
  static const double compactBlockActionMinExtent = 22.0;
  static const double blockActionIconSize = 13.5;

  // --- Breakpoints ---
  static const double ultraCompactSearchBreakpoint = 360.0;
  static const double compactHeaderBreakpoint = 420.0;
  static const double compactCommandCardBreakpoint = 420.0;
  static const double stackedQuickCommandBreakpoint = 520.0;

  // --- Header Geometry ---
  static const double headerHeight = 34.0;
  static const double headerIconSize = 15.5;
  static const double headerButtonExtent = 30.0;
  static const double headerButtonCompactExtent = 26.0;
  static const double headerButtonPadding = 5.0;
  static const double headerButtonCompactPadding = 4.0;
  static const double headerEngineHeight = 26.0;
  static const double headerEngineCompactHeight = 24.0;

  // --- Labels & Placeholders ---
  static const String ultraCompactSearchPlaceholder = 'Filter terminal...';
  static const String aiBadgeCompactLabel = 'AI';
  static const String aiBadgeFullLabel = 'AI Tool';
  static const String stopLabel = 'Stop';
  static const String fixLabel = 'Fix';
  static const String askAiLabel = 'Ask AI';
  static const String emptySearchMatchMessage =
      'No commands or output matching your filter.';
  static const String repairPromptPrefilledNotice =
      'Repair prompt added to chat composer';

  // --- Python .venv & Live Loopback Preview ---
  static const String venvBadgeLabel = '.venv';
  static const String createPythonVenvTooltip = 'Create Python .venv';
  static const String activePythonVenvTooltip = 'Python .venv auto-activated';
  static const String createPythonVenvCommand =
      'command -v uv >/dev/null 2>&1 && uv venv .venv || python3 -m venv .venv';
  static const String venvActionKeyPrefix = 'terminal_venv_action_';
  static const String previewPortKeyPrefix = 'terminal_preview_port_';
  static const Color venvActiveAccent = Color(0xFF57C48D);
  static const double ultraNarrowVenvOverflowBreakpoint = 330.0;

  static Key venvActionKey(String sessionId) =>
      Key('$venvActionKeyPrefix$sessionId');

  static Key previewPortKey(int blockId, int port) =>
      Key('$previewPortKeyPrefix${blockId}_$port');

  static String previewPortLabel(int port) => 'Preview :$port';

  static String previewUrlTooltip(String url) => 'Live preview $url in Studio';

  // --- Ghost Text, Swipe-to-Accept & Completion Popup ---
  static const double ghostSwipeMinDistancePx = 32.0;
  static const double ghostSwipeMinVelocityPxPerSec = 280.0;
  static const double ghostTextAlpha = 0.68;
  static const double ghostCueNarrowBreakpoint = 600.0;
  static const double ghostOverlayMinRemainingWidthPx = 12.0;
  static const String ghostCueSwipeLabel = '→';
  static const String ghostCueTabLabel = 'Tab';
  static const String ghostCueAcceptTooltip =
      'Accept suggestion (Tab, →, or swipe right)';
  static const double ghostCueCompactHorizontalPad = 7.0;
  static const double ghostCueWideHorizontalPad = 6.0;

  static const String ghostTextOverlayKeyPrefix = 'terminal_ghost_text_';
  static const String ghostTextCueKeyPrefix = 'terminal_ghost_cue_';
  static const String completionPopupKeyPrefix = 'terminal_completion_popup_';
  static const String completionPopupRowKeyPrefix =
      'terminal_completion_popup_row_';
  static const String completionPopupDismissKeyPrefix =
      'terminal_completion_popup_dismiss_';
  static const String completionPopupToggleKeyPrefix =
      'terminal_completion_hints_toggle_';

  static const double completionPopupRowHeight = 30.0;
  static const double completionPopupVerticalPad = 4.0;
  static const double completionPopupHorizontalMargin = 6.0;
  static const double completionPopupBottomGap = 4.0;
  static const double completionPopupMaxWidth = 400.0;
  static const double completionPopupRadius = 8.0;
  static const double completionPopupElevation = 4.0;
  static const double completionPopupRowHorizontalPad = 10.0;
  static const double completionKindIconSize = 14.0;
  static const int completionPopupMinRows = 1;
  static const int completionPopupMaxRows = 4;
  static const double completionPopupReservedChromePx = 220.0;
  static const String completionPopupDismissTooltip =
      'Dismiss completions (Esc)';
  static const String completionHintsToggleLabel = 'Hints';
  static const String completionHintsShowTooltip = 'Show completion hints';
  static const String completionHintsHideTooltip = 'Hide completion hints';
  static const String completionAcceptArrowGlyph = '→';

  // --- Flush REPL Input Geometry ---
  static const double inputHorizontalPadWide = 12.0;
  static const double inputHorizontalPadCompact = 10.0;
  static const double inputRightPadWide = 6.0;
  static const double inputRightPadCompact = 4.0;
  static const double inputPromptGapWide = 8.0;
  static const double inputPromptGapCompact = 6.0;
  static const double inputTopHairlineAlpha = 0.45;

  // --- Touch Extra-Keys & Symbol Accessory Strip ---
  static const double toolbarHeight = 36.0;
  static const double toolbarKeyCapHeight = 26.0;
  static const double toolbarKeyCapMinWidth = 30.0;
  static const String caretLeftKeyPrefix = 'terminal_caret_left_';
  static const String caretRightKeyPrefix = 'terminal_caret_right_';
  static const String newlineKeyPrefix = 'terminal_newline_key_';
  static const String dedentKeyPrefix = 'terminal_dedent_key_';
  static const String symbolKeyPrefix = 'terminal_symbol_key_';
  static const String caretLeftTooltip = 'Move cursor left';
  static const String caretRightTooltip = 'Move cursor right';
  static const String newlineKeyLabel = '↵';
  static const String newlineKeyTooltip = 'Insert newline (Shift+Enter)';
  static const String dedentKeyLabel = '⇤';
  static const String dedentKeyTooltip = 'Dedent 4 spaces';
  static const String pythonIndentUnit = '    ';
  static const int pythonIndentWidth = 4;

  static Key ghostTextOverlayKey(String sessionId) =>
      Key('$ghostTextOverlayKeyPrefix$sessionId');

  static Key ghostTextCueKey(String sessionId) =>
      Key('$ghostTextCueKeyPrefix$sessionId');

  static Key completionPopupKey(String sessionId) =>
      Key('$completionPopupKeyPrefix$sessionId');

  static Key completionPopupRowKey(String sessionId, int index) =>
      Key('$completionPopupRowKeyPrefix${sessionId}_$index');

  static Key completionPopupDismissKey(String sessionId) =>
      Key('$completionPopupDismissKeyPrefix$sessionId');

  static Key completionPopupToggleKey(String sessionId) =>
      Key('$completionPopupToggleKeyPrefix$sessionId');

  static Key caretLeftKey(String sessionId) =>
      Key('$caretLeftKeyPrefix$sessionId');

  static Key caretRightKey(String sessionId) =>
      Key('$caretRightKeyPrefix$sessionId');

  static Key newlineKey(String sessionId) => Key('$newlineKeyPrefix$sessionId');

  static Key dedentKey(String sessionId) => Key('$dedentKeyPrefix$sessionId');

  static Key symbolKey(String sessionId, String symbolId) =>
      Key('$symbolKeyPrefix${sessionId}_$symbolId');

  // --- Warm Oxblood/Charcoal Console Palette ---
  static const Color canvasBackground = Color(0xFF140907);
  static const Color cellBackground = Color(0xFF190C09);
  static const Color elevatedSurface = Color(0xFF21100C);
  static const Color headerSurface = Color(0xFF25120E);
  static const Color popupSurface = Color(0xFF1E0F0B);
  static const Color popupSelectedSurface = Color(0xFF321913);
  static const Color keyCapSurface = Color(0xFF26130F);
  static const Color reverseSearchSurface = Color(0xFF20100C);
  static const Color bracketMatchBackground = Color(0x40E08E45);
  static const Color borderSubtle = Color(0xFF331B16);
  static const Color borderStrong = Color(0xFF472720);
  static const Color borderRunning = Color(0xFFD96B43);
  static const Color borderFailed = Color(0xFF7A2822);

  static const Color badgeFnColor = Color(0xFFD8B4A0);
  static const Color badgeKeywordColor = Color(0xFFE5735C);
  static const Color badgeMagicColor = Color(0xFFD99B78);
  static const Color badgeFileColor = Color(0xFFE3B341);
  static const Color badgeHistoryColor = Color(0xFFB59F97);
  static const Color badgeCommandColor = Color(0xFFD96B43);
  static const Color badgeVariableColor = Color(0xFFCBB3A9);

  static const Color textPrimary = Color(0xFFF3EAE6);
  static const Color textSecondary = Color(0xFFB59F97);
  static const Color textMuted = Color(0xFF8A756D);

  /// Warm amber/terracotta prompt tones aligned with the ferrisLM theme.
  static const Color ipythonInPrompt = Color(0xFFE08E45);
  static const Color ipythonOutPrompt = Color(0xFFE5735C);

  /// Warm rust prompt and syntax token highlights (zero cold neon blue/purple).
  static const Color shellPrompt = Color(0xFFD96B43);
  static const Color syntaxKeyword = Color(0xFFE5735C);
  static const Color syntaxBuiltin = Color(0xFFD8B4A0);
  static const Color syntaxString = Color(0xFFE3B341);
  static const Color syntaxMagic = Color(0xFFD99B78);
  static const Color syntaxNamespace = Color(0xFFCBB3A9);
  static const Color syntaxComment = Color(0xFF8A756D);
  static const Color stderrRed = Color(0xFFF06255);
  static const Color stderrBackground = Color(0x1AF06255);
  static const Color warningAmber = Color(0xFFD29922);

  /// Warm rust accent distinguishing agent-originated console entries from user input.
  static const Color agentAccent = Color(0xFFD96B43);

  /// Subtle row tints for hovered, running, failed, and agent console entries.
  static const Color hoverSurface = Color(0xFF24120E);
  static const Color runningTint = Color(0x12D96B43);
  static const Color failedTint = Color(0x12F06255);
  static const Color agentTint = Color(0x0FD96B43);

  /// Monospace line height shared by the prompt gutter and the input field so
  /// continuation prompts (`...:` / `>`) line up exactly with each input line.
  static const double inputFontSize = 13.0;
  static const double inputLineHeight = 1.45;

  /// Distance from the bottom (px) within which the scrollback is considered
  /// "pinned" and keeps auto-following new output.
  static const double stickToBottomThreshold = 48.0;

  /// Human-friendly duration label: `840ms`, `3.2s`, `1m 04s`.
  static String formatDuration(int ms) {
    if (ms < 1000) return '${ms}ms';
    if (ms < 60000) {
      final double secs = ms / 1000.0;
      return secs < 10 ? '${secs.toStringAsFixed(1)}s' : '${secs.round()}s';
    }
    final int totalSecs = ms ~/ 1000;
    final int mins = totalSecs ~/ 60;
    final int secs = totalSecs % 60;
    return '${mins}m ${secs.toString().padLeft(2, '0')}s';
  }

  /// Builds a dedicated dark console [ThemeData] preserving [base.platform] so
  /// terminal surfaces always render with an authentic dark console appearance.
  static ThemeData buildConsoleTheme(ThemeData base) {
    final ColorScheme darkScheme = ColorScheme.dark(
      primary: shellPrompt,
      onPrimary: canvasBackground,
      primaryContainer: const Color(0xFF361912),
      onPrimaryContainer: const Color(0xFFFFDBD0),
      secondary: ipythonInPrompt,
      onSecondary: canvasBackground,
      secondaryContainer: const Color(0xFF331F12),
      onSecondaryContainer: const Color(0xFFFFE2C6),
      tertiary: syntaxMagic,
      error: stderrRed,
      onError: Colors.white,
      errorContainer: const Color(0xFF3D1518),
      onErrorContainer: const Color(0xFFFFDCD7),
      surface: cellBackground,
      onSurface: textPrimary,
      onSurfaceVariant: textSecondary,
      surfaceContainerLowest: canvasBackground,
      surfaceContainerLow: elevatedSurface,
      surfaceContainer: headerSurface,
      surfaceContainerHigh: const Color(0xFF2E1712),
      surfaceContainerHighest: const Color(0xFF381C16),
      outline: borderStrong,
      outlineVariant: borderSubtle,
    );
    return ThemeData(
      useMaterial3: true,
      brightness: Brightness.dark,
      platform: base.platform,
      colorScheme: darkScheme,
      scaffoldBackgroundColor: canvasBackground,
      canvasColor: headerSurface,
      cardColor: cellBackground,
      dividerColor: borderSubtle,
      hintColor: textMuted,
      textTheme: base.textTheme.apply(
        bodyColor: textPrimary,
        displayColor: textPrimary,
      ),
      iconTheme: const IconThemeData(color: textSecondary, size: 16),
      chipTheme: ChipThemeData(
        backgroundColor: headerSurface,
        selectedColor: const Color(0xFF381C16),
        disabledColor: canvasBackground,
        side: const BorderSide(color: borderStrong),
        labelStyle: (base.textTheme.labelMedium ?? const TextStyle())
            .copyWith(color: textPrimary, fontSize: 11.5),
        secondaryLabelStyle: (base.textTheme.labelMedium ?? const TextStyle())
            .copyWith(color: ipythonInPrompt, fontSize: 11.5),
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(6)),
      ),
      popupMenuTheme: PopupMenuThemeData(
        color: headerSurface,
        surfaceTintColor: Colors.transparent,
        textStyle: const TextStyle(color: textPrimary, fontSize: 12.5),
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(8),
          side: const BorderSide(color: borderStrong),
        ),
      ),
      inputDecorationTheme: InputDecorationTheme(
        filled: true,
        fillColor: elevatedSurface,
        hintStyle: const TextStyle(color: textMuted, fontSize: 12),
        isDense: true,
        contentPadding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(6),
          borderSide: const BorderSide(color: borderSubtle),
        ),
        enabledBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(6),
          borderSide: const BorderSide(color: borderSubtle),
        ),
        focusedBorder: OutlineInputBorder(
          borderRadius: BorderRadius.circular(6),
          borderSide: const BorderSide(color: shellPrompt, width: 1.2),
        ),
      ),
    );
  }
}
