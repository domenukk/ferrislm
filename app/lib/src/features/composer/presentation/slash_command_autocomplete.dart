import 'dart:math' as math;
import 'dart:ui' show FlutterView;

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/slash_command.dart';
import 'composer_overlay_popups.dart';
import 'slash_command_row.dart';
import 'widgets/composer_popup_dismiss_button.dart';
import 'widgets/swipe_right_to_accept_row.dart';

/// Represents an active `/`, Stage-2 slash option, or `@` trigger token at the current cursor position (`L133.C.1`).
@immutable
class ComposerActiveTriggerToken {
  final ComposerPopupKind kind;
  final String query;
  final int tokenStartOffset;
  final int tokenEndOffset;

  /// Canonical lowercase slash command owning a [ComposerPopupKind.slashOption] trigger (e.g. `"/compact"`).
  final String? parentCommand;

  const ComposerActiveTriggerToken({
    required this.kind,
    required this.query,
    required this.tokenStartOffset,
    required this.tokenEndOffset,
    this.parentCommand,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ComposerActiveTriggerToken &&
          other.kind == kind &&
          other.query == query &&
          other.tokenStartOffset == tokenStartOffset &&
          other.tokenEndOffset == tokenEndOffset &&
          other.parentCommand == parentCommand;

  @override
  int get hashCode =>
      Object.hash(kind, query, tokenStartOffset, tokenEndOffset, parentCommand);
}

/// Interactive `/` slash command autocomplete popup supporting `Focus.onKeyEvent`
/// (`ArrowUp`/`ArrowDown`/`Tab`/`Enter`/`Escape`) keyboard navigation (`L133.C.1`).
class SlashCommandAutocomplete extends StatelessWidget {
  static const Key popupKey = Key('slash_command_autocomplete');

  /// Touch-only header `×` that dismisses the popup without a hardware `Esc` key.
  static const Key dismissButtonKey = Key('slash_command_autocomplete_dismiss');

  /// Tint strength of the highlighted row.
  static const double _selectedRowOpacity = 0.38;

  /// Fixed height of a single slash-command autocomplete row so subtitles never clip.
  static const double rowExtent = 46.0;

  /// Vertical padding above and below the scrollable rows.
  static const double verticalListPadding = LayoutConstants.spacingTiny;

  /// Maximum number of full rows visible without scrolling (never slices a row mid-subtitle).
  static const int maxVisibleRows = 4;

  /// Slim header height for the autocomplete popover.
  static const double headerHeight = 26.0;

  /// Maximum total popup height including header and 4 full rows.
  static const double maxPopupHeight = 224.0;

  final List<SlashCommand> commands;
  final int selectedIndex;
  final ValueChanged<SlashCommand> onSelect;
  final VoidCallback? onDismiss;

  const SlashCommandAutocomplete({
    super.key = popupKey,
    required this.commands,
    required this.selectedIndex,
    required this.onSelect,
    this.onDismiss,
  });

  static const int _charSpace = 0x20;
  static const int _charTab = 0x09;
  static const int _charLineFeed = 0x0A;
  static const int _charCarriageReturn = 0x0D;
  static const int _charDigitZero = 0x30;
  static const int _charDigitNine = 0x39;
  static const String _rewindCommand = '/rewind';

  static bool _isHorizontalSpace(int cu) => cu == _charSpace || cu == _charTab;

  static bool _isAnyWhitespace(int cu) =>
      cu == _charSpace ||
      cu == _charTab ||
      cu == _charLineFeed ||
      cu == _charCarriageReturn;

  static bool _isAsciiDigits(String value) {
    if (value.isEmpty) return false;
    for (int i = 0; i < value.length; i++) {
      final int cu = value.codeUnitAt(i);
      if (cu < _charDigitZero || cu > _charDigitNine) return false;
    }
    return true;
  }

  /// Extracts the active `/`, Stage-2 slash option, or `@` trigger token at `cursorOffset` in `text`.
  static ComposerActiveTriggerToken? extractActiveTriggerToken({
    required String text,
    required int cursorOffset,
  }) {
    if (text.isEmpty) return null;
    final int clampedCursor = cursorOffset.clamp(0, text.length);
    final String prefix = text.substring(0, clampedCursor);
    int tokenStart = 0;
    for (int i = prefix.length - 1; i >= 0; i--) {
      if (_isAnyWhitespace(prefix.codeUnitAt(i))) {
        tokenStart = i + 1;
        break;
      }
    }
    final String token = prefix.substring(tokenStart);
    if (token.contains('\n')) {
      return null;
    }
    if (token.startsWith('/')) {
      return ComposerActiveTriggerToken(
        kind: ComposerPopupKind.slashCommand,
        query: token.substring(1),
        tokenStartOffset: tokenStart,
        tokenEndOffset: clampedCursor,
      );
    }
    if (token.startsWith('@')) {
      return ComposerActiveTriggerToken(
        kind: ComposerPopupKind.atMention,
        query: token.substring(1),
        tokenStartOffset: tokenStart,
        tokenEndOffset: clampedCursor,
      );
    }
    return _extractSlashOptionTrigger(
      prefix: prefix,
      tokenStart: tokenStart,
      clampedCursor: clampedCursor,
      token: token,
    );
  }

  static ComposerActiveTriggerToken? _extractSlashOptionTrigger({
    required String prefix,
    required int tokenStart,
    required int clampedCursor,
    required String token,
  }) {
    if (tokenStart <= 0 ||
        !_isHorizontalSpace(prefix.codeUnitAt(tokenStart - 1))) {
      return null;
    }
    final int prevEnd = tokenStart - 1;
    if (prevEnd <= 0 || _isAnyWhitespace(prefix.codeUnitAt(prevEnd - 1))) {
      return null;
    }
    int prevStart = prevEnd;
    while (
        prevStart > 0 && !_isAnyWhitespace(prefix.codeUnitAt(prevStart - 1))) {
      prevStart--;
    }
    final String prevWord = prefix.substring(prevStart, prevEnd);
    if (prevWord.startsWith('/') &&
        SlashCommandOptionCatalog.hasOptionsFor(prevWord)) {
      return ComposerActiveTriggerToken(
        kind: ComposerPopupKind.slashOption,
        parentCommand: prevWord.toLowerCase(),
        query: token,
        tokenStartOffset: tokenStart,
        tokenEndOffset: clampedCursor,
      );
    }
    if (_isAsciiDigits(prevWord) &&
        prevStart >= 2 &&
        _isHorizontalSpace(prefix.codeUnitAt(prevStart - 1))) {
      final int cmdEnd = prevStart - 1;
      if (cmdEnd > 0 && !_isAnyWhitespace(prefix.codeUnitAt(cmdEnd - 1))) {
        int cmdStart = cmdEnd;
        while (cmdStart > 0 &&
            !_isAnyWhitespace(prefix.codeUnitAt(cmdStart - 1))) {
          cmdStart--;
        }
        final String cmdWord = prefix.substring(cmdStart, cmdEnd).toLowerCase();
        if (cmdWord == _rewindCommand &&
            SlashCommandOptionCatalog.hasOptionsFor(cmdWord)) {
          return ComposerActiveTriggerToken(
            kind: ComposerPopupKind.slashOption,
            parentCommand: cmdWord,
            query: token,
            tokenStartOffset: tokenStart,
            tokenEndOffset: clampedCursor,
          );
        }
      }
    }
    return null;
  }

  /// Replaces `token` in `text` with `replacement` followed by a trailing space
  /// without introducing double spaces when horizontal whitespace already follows.
  static ({String text, int cursorOffset}) replaceTriggerToken({
    required String text,
    required ComposerActiveTriggerToken token,
    required String replacement,
  }) {
    final int start = token.tokenStartOffset.clamp(0, text.length);
    final int end = token.tokenEndOffset.clamp(start, text.length);
    final String before = text.substring(0, start);
    final String after = text.substring(end);
    final String trimmed = replacement.trimRight();
    final bool hasFollowingSpace =
        after.isNotEmpty && _isHorizontalSpace(after.codeUnitAt(0));
    final String inserted = hasFollowingSpace ? trimmed : '$trimmed ';
    final String combined = '$before$inserted$after';
    final int nextCursor = before.length + trimmed.length + 1;
    return (text: combined, cursorOffset: nextCursor);
  }

  /// Filters `catalog` by `query` using case-insensitive prefix and fuzzy subsequence matching.
  static List<SlashCommand> filterCommands(
    List<SlashCommand> catalog,
    String query,
  ) {
    final String q = query.trim().toLowerCase();
    if (q.isEmpty) return catalog;
    final List<({SlashCommand cmd, int score})> scored =
        <({SlashCommand cmd, int score})>[];
    for (final cmd in catalog) {
      final String name = cmd.command.startsWith('/')
          ? cmd.command.substring(1).toLowerCase()
          : cmd.command.toLowerCase();
      final String desc = cmd.description.toLowerCase();
      int score = 0;
      if (name.startsWith(q)) {
        score = 1000 - name.length;
      } else if (name.contains(q)) {
        score = 700 - name.length;
      } else if (desc.contains(q)) {
        score = 400;
      } else if (_isSubsequence(name, q)) {
        score = 200;
      }
      if (score > 0) {
        scored.add((cmd: cmd, score: score));
      }
    }
    scored.sort((a, b) => b.score.compareTo(a.score));
    return scored.map((e) => e.cmd).toList(growable: false);
  }

  static bool _isSubsequence(String haystack, String needle) {
    int idx = 0;
    for (int i = 0; i < haystack.length && idx < needle.length; i++) {
      if (haystack.codeUnitAt(i) == needle.codeUnitAt(idx)) {
        idx++;
      }
    }
    return idx == needle.length;
  }

  static const double _headerIconSize = 13.0;
  static const double _headerIconGap = 6.0;
  static const double _headerBackgroundAlpha = 0.36;
  static const double _headerCountFontSize = 10.5;
  static const double _headerCountAlpha = 0.78;
  static const double _headerTitleAlpha = 0.86;

  Widget _buildHeader(ThemeData theme, double scaledHeaderHeight) {
    final VoidCallback? dismiss = onDismiss;
    final bool showDismiss = dismiss != null &&
        ComposerPopupDismissButton.isTouchPlatform(theme.platform);
    return Container(
      height: scaledHeaderHeight,
      padding: EdgeInsets.only(
        left: LayoutConstants.spacingMedium,
        right: showDismiss ? 0.0 : LayoutConstants.spacingMedium,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: _headerBackgroundAlpha,
        ),
        borderRadius: const BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.slashCommand,
            fallbackIcon: Icons.terminal_rounded,
            size: _headerIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: _headerIconGap),
          Expanded(
            child: Text(
              StringConstants.slashCommandsQuickAccessTitle,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.w600,
                color: theme.colorScheme.onSurface.withValues(
                  alpha: _headerTitleAlpha,
                ),
              ),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Text(
            '${commands.length}',
            maxLines: 1,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: _headerCountFontSize,
              fontWeight: FontWeight.w600,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              color: theme.colorScheme.onSurfaceVariant.withValues(
                alpha: _headerCountAlpha,
              ),
            ),
          ),
          if (showDismiss)
            ComposerPopupDismissButton(
              key: dismissButtonKey,
              onDismiss: dismiss,
              height: scaledHeaderHeight,
            ),
        ],
      ),
    );
  }

  /// Chrome reserved for AppBar, composer toolbar, input capsule, and popup header
  /// so the input field stays visible above soft keyboards on compact/landscape viewports.
  static const double _reservedViewportHeight = 224.0;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    if (commands.isEmpty) return const SizedBox.shrink();
    final int clampedSelected =
        commands.isEmpty ? 0 : selectedIndex.clamp(0, commands.length - 1);
    final FlutterView? flutterView = View.maybeOf(context);
    final double rawViewInsetBottom = flutterView != null
        ? flutterView.viewInsets.bottom / flutterView.devicePixelRatio
        : 0.0;
    final double effectiveKeyboardInset = math.max(
      MediaQuery.viewInsetsOf(context).bottom,
      rawViewInsetBottom,
    );
    final TextScaler textScaler = MediaQuery.textScalerOf(context);
    final double textScale = math.max(1.0, textScaler.scale(13.0) / 13.0);
    final double scaledRowExtent = (rowExtent * textScale).ceilToDouble();
    final double scaledHeaderHeight = (headerHeight * textScale).ceilToDouble();
    final double scaledMaxPopupHeight = math.max(
      maxPopupHeight,
      scaledHeaderHeight +
          (maxVisibleRows * scaledRowExtent) +
          (verticalListPadding * 2),
    );
    final double usableHeight = MediaQuery.sizeOf(context).height -
        effectiveKeyboardInset -
        MediaQuery.paddingOf(context).vertical;
    final int dynamicMaxRows =
        ((usableHeight - _reservedViewportHeight) / scaledRowExtent)
            .floor()
            .clamp(1, maxVisibleRows);
    final int visibleRows = commands.length.clamp(1, dynamicMaxRows);

    return Material(
      elevation: 6,
      borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      color: theme.colorScheme.surfaceContainerHigh,
      child: Container(
        constraints: BoxConstraints(maxHeight: scaledMaxPopupHeight),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildHeader(theme, scaledHeaderHeight),
            SizedBox(
              height: visibleRows * scaledRowExtent + (verticalListPadding * 2),
              child: ListView.builder(
                padding: const EdgeInsets.symmetric(
                  vertical: verticalListPadding,
                ),
                itemExtent: scaledRowExtent,
                itemCount: commands.length,
                itemBuilder: (context, index) {
                  final SlashCommand cmd = commands[index];
                  final bool isSelected = index == clampedSelected;
                  return SwipeRightToAcceptRow(
                    onAccept: () => onSelect(cmd),
                    child: Material(
                      key: Key('slash_command_autocomplete_item_$index'),
                      color: isSelected
                          ? theme.colorScheme.primaryContainer.withValues(
                              alpha: _selectedRowOpacity,
                            )
                          : Colors.transparent,
                      child: SlashCommandRow(
                        command: cmd,
                        isSelected: isSelected,
                        onSelect: onSelect,
                      ),
                    ),
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}
