import 'dart:math' as math;
import 'dart:ui' show FlutterView;

import 'package:flutter/material.dart';

import '../../../core/constants/terminal_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/terminal_models.dart';
import '../terminal_input_assist_helper.dart';

/// Resolved compact kind label, vector glyph, fallback icon, and accent color for a completion row.
@immutable
class TerminalCompletionBadgeStyle {
  final String label;
  final Color color;
  final OnboardingSvgGlyph glyph;
  final IconData fallbackIcon;

  const TerminalCompletionBadgeStyle({
    required this.label,
    required this.color,
    required this.glyph,
    required this.fallbackIcon,
  });

  static const String _fnLabel = 'fn';
  static const String _kwLabel = 'kw';
  static const String _magicLabel = 'magic';
  static const String _fileLabel = 'file';
  static const String _dirLabel = 'dir';
  static const String _histLabel = 'hist';
  static const String _cmdLabel = 'cmd';
  static const String _flagLabel = 'flag';
  static const String _manLabel = 'man';
  static const String _envLabel = 'env';
  static const String _apiLabel = 'api';
  static const String _nsLabel = 'ns';
  static const String _varLabel = 'var';

  /// Resolves the semantic kind glyph, tooltip label, and warm accent color for [candidate].
  static TerminalCompletionBadgeStyle resolve(
    TerminalCompletionCandidate candidate,
  ) {
    final String normalizedBadge = candidate.kindBadge.trim().toLowerCase();
    if (normalizedBadge == 'history' || normalizedBadge == _histLabel) {
      return const TerminalCompletionBadgeStyle(
        label: _histLabel,
        color: TerminalConstants.badgeHistoryColor,
        glyph: OnboardingSvgGlyph.clockHistory,
        fallbackIcon: Icons.history_rounded,
      );
    }
    final (
      String defaultLabel,
      Color defaultColor,
      OnboardingSvgGlyph glyph,
      IconData fallbackIcon,
    ) = switch (candidate.kind) {
      TerminalCompletionKind.builtin => (
          _fnLabel,
          TerminalConstants.badgeFnColor,
          OnboardingSvgGlyph.codeBrackets,
          Icons.functions_rounded,
        ),
      TerminalCompletionKind.keyword => (
          _kwLabel,
          TerminalConstants.badgeKeywordColor,
          OnboardingSvgGlyph.bolt,
          Icons.key_rounded,
        ),
      TerminalCompletionKind.magic => (
          _magicLabel,
          TerminalConstants.badgeMagicColor,
          OnboardingSvgGlyph.reasoningSpark,
          Icons.auto_awesome_outlined,
        ),
      TerminalCompletionKind.file => (
          _fileLabel,
          TerminalConstants.badgeFileColor,
          OnboardingSvgGlyph.fileNote,
          Icons.description_outlined,
        ),
      TerminalCompletionKind.directory => (
          _dirLabel,
          TerminalConstants.badgeFileColor,
          OnboardingSvgGlyph.localFolder,
          Icons.folder_outlined,
        ),
      TerminalCompletionKind.applet || TerminalCompletionKind.subcommand => (
          _cmdLabel,
          TerminalConstants.badgeCommandColor,
          OnboardingSvgGlyph.terminal,
          Icons.terminal_rounded,
        ),
      TerminalCompletionKind.flag => (
          _flagLabel,
          TerminalConstants.badgeMagicColor,
          OnboardingSvgGlyph.slidersTune,
          Icons.tune_rounded,
        ),
      TerminalCompletionKind.manPage => (
          _manLabel,
          TerminalConstants.badgeHistoryColor,
          OnboardingSvgGlyph.bookMemory,
          Icons.menu_book_outlined,
        ),
      TerminalCompletionKind.envVar => (
          _envLabel,
          TerminalConstants.badgeVariableColor,
          OnboardingSvgGlyph.sshKey,
          Icons.vpn_key_outlined,
        ),
      TerminalCompletionKind.bridge => (
          _apiLabel,
          TerminalConstants.badgeFnColor,
          OnboardingSvgGlyph.linkChain,
          Icons.api_rounded,
        ),
      TerminalCompletionKind.namespace => (
          _nsLabel,
          TerminalConstants.badgeVariableColor,
          OnboardingSvgGlyph.modelsCube,
          Icons.category_outlined,
        ),
      TerminalCompletionKind.variable => (
          _varLabel,
          TerminalConstants.badgeVariableColor,
          OnboardingSvgGlyph.editPen,
          Icons.data_object_rounded,
        ),
    };
    final bool useDefaultLabel = normalizedBadge.isEmpty ||
        normalizedBadge == 'completion' ||
        normalizedBadge == 'builtin' ||
        normalizedBadge == 'function' ||
        normalizedBadge == 'keyword' ||
        normalizedBadge == 'applet' ||
        normalizedBadge == 'command' ||
        normalizedBadge == 'subcommand' ||
        normalizedBadge == 'directory' ||
        normalizedBadge == 'variable';
    return TerminalCompletionBadgeStyle(
      label: useDefaultLabel ? defaultLabel : candidate.kindBadge.trim(),
      color: defaultColor,
      glyph: glyph,
      fallbackIcon: fallbackIcon,
    );
  }
}

/// Compact, headerless, borderless completion popover anchored near the active
/// caret position directly above [TerminalInputBar].
class TerminalCompletionPopup extends StatelessWidget {
  final String sessionId;
  final TerminalEngineKind engine;
  final List<TerminalCompletionCandidate> candidates;
  final int selectedIndex;
  final double caretOffsetPx;
  final ValueChanged<TerminalCompletionCandidate> onApplyCandidate;
  final VoidCallback onDismiss;

  const TerminalCompletionPopup({
    super.key,
    required this.sessionId,
    required this.engine,
    required this.candidates,
    required this.selectedIndex,
    this.caretOffsetPx = 0.0,
    required this.onApplyCandidate,
    required this.onDismiss,
  });

  bool get _isPython => engine == TerminalEngineKind.montyRepl;

  /// Computes the clamped visible row count (`1..4`) so the soft keyboard never
  /// pushes the terminal input bar off screen on narrow or landscape viewports.
  static int computeMaxVisibleRows({
    required double viewportHeight,
    required double keyboardInset,
    required int candidateCount,
  }) {
    if (candidateCount <= 0) {
      return 0;
    }
    final double available = viewportHeight -
        keyboardInset -
        TerminalConstants.completionPopupReservedChromePx;
    final double verticalChrome =
        TerminalConstants.completionPopupVerticalPad * 2;
    final int fitRows = ((available - verticalChrome) /
            TerminalConstants.completionPopupRowHeight)
        .floor();
    final int bounded = fitRows.clamp(
      TerminalConstants.completionPopupMinRows,
      TerminalConstants.completionPopupMaxRows,
    );
    return bounded.clamp(
      TerminalConstants.completionPopupMinRows,
      candidateCount,
    );
  }

  @override
  Widget build(BuildContext context) {
    if (candidates.isEmpty) {
      return const SizedBox.shrink();
    }
    final FlutterView? view = View.maybeOf(context);
    final double dpr = (view != null && view.devicePixelRatio > 0)
        ? view.devicePixelRatio
        : 1.0;
    final double rawKeyboardInset =
        view != null ? view.viewInsets.bottom / dpr : 0.0;
    final double keyboardInset = math.max(
      MediaQuery.viewInsetsOf(context).bottom,
      rawKeyboardInset,
    );
    final double viewportHeight = view != null
        ? view.physicalSize.height / dpr
        : MediaQuery.sizeOf(context).height;
    final int visibleRows = computeMaxVisibleRows(
      viewportHeight: viewportHeight,
      keyboardInset: keyboardInset,
      candidateCount: candidates.length,
    );
    final int safeSelected = selectedIndex.clamp(0, candidates.length - 1);
    final Color accentColor = _isPython
        ? TerminalConstants.ipythonInPrompt
        : TerminalConstants.shellPrompt;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double availableWidth = constraints.maxWidth.isFinite
            ? constraints.maxWidth
            : MediaQuery.sizeOf(context).width;
        const double margin = TerminalConstants.completionPopupHorizontalMargin;
        final double maxAllowedWidth =
            (availableWidth - margin * 2).clamp(0.0, double.infinity);
        final bool isWide =
            maxAllowedWidth > TerminalConstants.completionPopupMaxWidth;
        final double popoverWidth = isWide
            ? TerminalConstants.completionPopupMaxWidth
            : maxAllowedWidth;
        final double maxLeft = (availableWidth - popoverWidth - margin)
            .clamp(margin, double.infinity);
        final double leftOffset =
            isWide ? caretOffsetPx.clamp(margin, maxLeft) : margin;

        return Align(
          alignment: Alignment.centerLeft,
          child: Padding(
            padding: EdgeInsets.only(
              left: leftOffset,
              bottom: TerminalConstants.completionPopupBottomGap,
            ),
            child: SizedBox(
              width: popoverWidth,
              child: Semantics(
                onDismiss: onDismiss,
                child: Material(
                  key: TerminalConstants.completionPopupKey(sessionId),
                  color: TerminalConstants.popupSurface,
                  elevation: TerminalConstants.completionPopupElevation,
                  shadowColor: Colors.black54,
                  borderRadius: BorderRadius.circular(
                    TerminalConstants.completionPopupRadius,
                  ),
                  clipBehavior: Clip.antiAlias,
                  child: Padding(
                    padding: const EdgeInsets.symmetric(
                      vertical: TerminalConstants.completionPopupVerticalPad,
                    ),
                    child: SizedBox(
                      height: visibleRows *
                          TerminalConstants.completionPopupRowHeight,
                      child: ListView.builder(
                        padding: EdgeInsets.zero,
                        itemExtent: TerminalConstants.completionPopupRowHeight,
                        itemCount: candidates.length,
                        itemBuilder: (BuildContext context, int index) {
                          final TerminalCompletionCandidate candidate =
                              candidates[index];
                          return _SwipeableCompletionRow(
                            key: TerminalConstants.completionPopupRowKey(
                              sessionId,
                              index,
                            ),
                            candidate: candidate,
                            isSelected: index == safeSelected,
                            accentColor: accentColor,
                            onAccept: () => onApplyCandidate(candidate),
                          );
                        },
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
      },
    );
  }
}

class _SwipeableCompletionRow extends StatefulWidget {
  final TerminalCompletionCandidate candidate;
  final bool isSelected;
  final Color accentColor;
  final VoidCallback onAccept;

  const _SwipeableCompletionRow({
    super.key,
    required this.candidate,
    required this.isSelected,
    required this.accentColor,
    required this.onAccept,
  });

  @override
  State<_SwipeableCompletionRow> createState() =>
      _SwipeableCompletionRowState();
}

class _SwipeableCompletionRowState extends State<_SwipeableCompletionRow> {
  double _dragDeltaX = 0.0;

  @override
  Widget build(BuildContext context) {
    final TerminalCompletionBadgeStyle badge =
        TerminalCompletionBadgeStyle.resolve(widget.candidate);
    final String label = widget.candidate.displayLabel.isNotEmpty
        ? widget.candidate.displayLabel
        : widget.candidate.insertText;
    final String detail = widget.candidate.detail.trim();

    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onHorizontalDragStart: (_) => _dragDeltaX = 0.0,
      onHorizontalDragUpdate: (DragUpdateDetails details) {
        _dragDeltaX += details.primaryDelta ?? 0.0;
      },
      onHorizontalDragEnd: (DragEndDetails details) {
        final bool accepted = TerminalInputAssistHelper.isSwipeRightAccept(
          dragDeltaX: _dragDeltaX,
          primaryVelocity: details.primaryVelocity,
        );
        _dragDeltaX = 0.0;
        if (accepted) {
          widget.onAccept();
        }
      },
      onHorizontalDragCancel: () => _dragDeltaX = 0.0,
      child: Semantics(
        button: true,
        selected: widget.isSelected,
        child: Material(
          color: widget.isSelected
              ? TerminalConstants.popupSelectedSurface
              : Colors.transparent,
          child: InkWell(
            onTap: widget.onAccept,
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: TerminalConstants.completionPopupRowHorizontalPad,
              ),
              child: Row(
                children: <Widget>[
                  Tooltip(
                    message: badge.label,
                    child: OnboardingSvgIcon(
                      glyph: badge.glyph,
                      fallbackIcon: badge.fallbackIcon,
                      size: TerminalConstants.completionKindIconSize,
                      color: badge.color,
                      isHighlighted: widget.isSelected,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Flexible(
                    flex: 2,
                    child: Text(
                      label,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: TextStyle(
                        color: widget.isSelected
                            ? TerminalConstants.textPrimary
                            : TerminalConstants.textSecondary,
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ),
                  if (detail.isNotEmpty) ...<Widget>[
                    const SizedBox(width: 10),
                    Expanded(
                      flex: 3,
                      child: Text(
                        detail,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: TextStyle(
                          color: widget.isSelected
                              ? TerminalConstants.textSecondary
                              : TerminalConstants.textMuted,
                          fontSize: 11,
                        ),
                      ),
                    ),
                  ] else
                    const Spacer(),
                  if (widget.isSelected) ...<Widget>[
                    const SizedBox(width: 6),
                    Text(
                      TerminalConstants.completionAcceptArrowGlyph,
                      style: TextStyle(
                        color: widget.accentColor,
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        fontSize: 12,
                        fontWeight: FontWeight.w700,
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
