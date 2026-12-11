import 'dart:math' as math;
import 'dart:ui' show FlutterView;

import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/rich_editor_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'code_editor_completions.dart';
import 'code_language_profile.dart';

/// Borderless, header-free, IME-clamped code completion & snippet popover with
/// SVG kind glyphs, tap-to-accept, and swipe-right-to-accept interaction.
class CodeEditorCompletionPopup extends StatefulWidget {
  final EditorCompletionSnapshot snapshot;
  final CodeLanguageProfile profile;
  final int selectedIndex;
  final ValueChanged<EditorCompletionItem> onAccept;
  final ValueChanged<int> onSelect;
  final VoidCallback onDismiss;
  final double? availableHeight;

  const CodeEditorCompletionPopup({
    super.key,
    required this.snapshot,
    required this.profile,
    required this.selectedIndex,
    required this.onAccept,
    required this.onSelect,
    required this.onDismiss,
    this.availableHeight,
  });

  /// Computes visible row count clamped to `[1, 4]` from physical viewport
  /// height, unconsumed IME inset, and optional layout height constraint.
  static int computeClampedRowCount({
    required int totalItems,
    required double viewportHeight,
    required double imeBottomInset,
    double? availableHeight,
  }) {
    if (totalItems <= 0) {
      return 0;
    }
    double remaining = (viewportHeight - imeBottomInset).clamp(
      0.0,
      viewportHeight,
    );
    if (availableHeight != null && availableHeight < remaining) {
      remaining = availableHeight;
    }
    int maxRows;
    if (remaining < RichEditorConstants.imeHeightThresholdTwoRows) {
      maxRows = 1;
    } else if (remaining < RichEditorConstants.imeHeightThresholdThreeRows) {
      maxRows = 2;
    } else if (remaining < RichEditorConstants.imeHeightThresholdFourRows) {
      maxRows = 3;
    } else {
      maxRows = RichEditorConstants.completionMaxRows;
    }
    if (availableHeight != null) {
      final int fitRows =
          (availableHeight / RichEditorConstants.completionRowHeight)
              .floor()
              .clamp(
                RichEditorConstants.completionMinRows,
                RichEditorConstants.completionMaxRows,
              );
      maxRows = math.min(maxRows, fitRows);
    }
    return totalItems.clamp(RichEditorConstants.completionMinRows, maxRows);
  }

  /// Resolves visible row count using unconsumed `FlutterView.viewInsets.bottom`
  /// (`View.maybeOf(context)`) so the editor and accessory bar stay above the
  /// soft keyboard on phones and unfolded landscape displays.
  static int computeVisibleRowsForContext(
    BuildContext context, {
    required int totalItems,
    double? availableHeight,
  }) {
    final FlutterView? view = View.maybeOf(context);
    final Size mediaSize = MediaQuery.sizeOf(context);
    final double mediaBottom = MediaQuery.viewInsetsOf(context).bottom;
    final double mediaRemaining = (mediaSize.height - mediaBottom).clamp(
      0.0,
      mediaSize.height,
    );

    if (view == null || view.devicePixelRatio <= 0.0) {
      return computeClampedRowCount(
        totalItems: totalItems,
        viewportHeight: mediaSize.height,
        imeBottomInset: mediaBottom,
        availableHeight: availableHeight,
      );
    }

    final double dpr = view.devicePixelRatio;
    final double viewHeight = view.physicalSize.height / dpr;
    final double rawViewBottom = view.viewInsets.bottom / dpr;
    final double effectiveConstraint = availableHeight == null
        ? mediaRemaining
        : math.min(availableHeight, mediaRemaining);

    return computeClampedRowCount(
      totalItems: totalItems,
      viewportHeight: viewHeight,
      imeBottomInset: rawViewBottom,
      availableHeight: effectiveConstraint,
    );
  }

  @override
  State<CodeEditorCompletionPopup> createState() =>
      _CodeEditorCompletionPopupState();
}

class _CodeEditorCompletionPopupState extends State<CodeEditorCompletionPopup> {
  final ScrollController _scrollController = ScrollController();

  @override
  void didUpdateWidget(covariant CodeEditorCompletionPopup oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.selectedIndex != widget.selectedIndex) {
      _scrollSelectedIntoView();
    }
  }

  @override
  void dispose() {
    _scrollController.dispose();
    super.dispose();
  }

  void _scrollSelectedIntoView() {
    if (!_scrollController.hasClients) {
      return;
    }
    final double itemTop =
        widget.selectedIndex * RichEditorConstants.completionRowHeight;
    final double itemBottom = itemTop + RichEditorConstants.completionRowHeight;
    final double viewTop = _scrollController.offset;
    final double viewBottom =
        viewTop + _scrollController.position.viewportDimension;
    if (itemTop < viewTop) {
      _scrollController.jumpTo(itemTop);
    } else if (itemBottom > viewBottom) {
      _scrollController.jumpTo(
        (itemBottom - _scrollController.position.viewportDimension).clamp(
          0.0,
          _scrollController.position.maxScrollExtent,
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final List<EditorCompletionItem> items = widget.snapshot.items;
    if (items.isEmpty) {
      return const SizedBox.shrink();
    }
    final ColorScheme colors = Theme.of(context).colorScheme;
    final int visibleRows =
        CodeEditorCompletionPopup.computeVisibleRowsForContext(
      context,
      totalItems: items.length,
      availableHeight: widget.availableHeight,
    );
    final double listHeight =
        visibleRows * RichEditorConstants.completionRowHeight;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isWidePane = constraints.maxWidth >=
            RichEditorConstants.completionPopupWideBreakpoint;
        final double popupMaxWidth = isWidePane
            ? RichEditorConstants.completionPopupMaxWidth
            : constraints.maxWidth;

        return Align(
          alignment: Alignment.centerLeft,
          child: ConstrainedBox(
            constraints: BoxConstraints(maxWidth: popupMaxWidth),
            child: Container(
              key: RichEditorConstants.completionPopupKey,
              height: listHeight,
              decoration: BoxDecoration(
                color: colors.surfaceContainerHigh,
                borderRadius: BorderRadius.vertical(
                  top: Radius.circular(
                    isWidePane
                        ? LayoutConstants.radiusSmall
                        : LayoutConstants.radiusMedium,
                  ),
                ),
              ),
              clipBehavior: Clip.antiAlias,
              child: ListView.builder(
                controller: _scrollController,
                padding: EdgeInsets.zero,
                itemExtent: RichEditorConstants.completionRowHeight,
                itemCount: items.length,
                itemBuilder: (BuildContext context, int index) {
                  final EditorCompletionItem item = items[index];
                  final bool isSelected = index == widget.selectedIndex;
                  return _CompletionPopupRow(
                    key: RichEditorConstants.completionRowKey(index),
                    item: item,
                    isSelected: isSelected,
                    onSelect: () => widget.onSelect(index),
                    onAccept: () => widget.onAccept(item),
                  );
                },
              ),
            ),
          ),
        );
      },
    );
  }
}

class _CompletionPopupRow extends StatefulWidget {
  final EditorCompletionItem item;
  final bool isSelected;
  final VoidCallback onSelect;
  final VoidCallback onAccept;

  const _CompletionPopupRow({
    super.key,
    required this.item,
    required this.isSelected,
    required this.onSelect,
    required this.onAccept,
  });

  @override
  State<_CompletionPopupRow> createState() => _CompletionPopupRowState();
}

class _CompletionPopupRowState extends State<_CompletionPopupRow> {
  double _dragDx = 0.0;

  static (OnboardingSvgGlyph, IconData) _glyphForKind(
    EditorCompletionKind kind,
  ) =>
      switch (kind) {
        EditorCompletionKind.snippet => (
            OnboardingSvgGlyph.bolt,
            Icons.bolt_rounded,
          ),
        EditorCompletionKind.keyword => (
            OnboardingSvgGlyph.slashCommand,
            Icons.code_rounded,
          ),
        EditorCompletionKind.symbol => (
            OnboardingSvgGlyph.loraLayers,
            Icons.data_object_rounded,
          ),
        EditorCompletionKind.builtin => (
            OnboardingSvgGlyph.reasoningSpark,
            Icons.functions_rounded,
          ),
        EditorCompletionKind.tag => (
            OnboardingSvgGlyph.codeBrackets,
            Icons.code_rounded,
          ),
        EditorCompletionKind.markdown => (
            OnboardingSvgGlyph.fileNote,
            Icons.article_outlined,
          ),
      };

  void _handleDragStart(DragStartDetails details) {
    _dragDx = 0.0;
    widget.onSelect();
  }

  void _handleDragUpdate(DragUpdateDetails details) {
    setState(() {
      _dragDx += details.delta.dx;
    });
  }

  void _handleDragEnd(DragEndDetails details) {
    final double velocity = details.primaryVelocity ?? 0.0;
    final bool shouldAccept =
        _dragDx >= RichEditorConstants.completionSwipeMinDx ||
            velocity >= RichEditorConstants.completionSwipeMinVelocity;
    setState(() {
      _dragDx = 0.0;
    });
    if (shouldAccept) {
      widget.onAccept();
    }
  }

  void _handleDragCancel() {
    if (_dragDx != 0.0) {
      setState(() {
        _dragDx = 0.0;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final EditorCompletionKind kind = widget.item.kind;
    final (OnboardingSvgGlyph glyph, IconData fallbackIcon) =
        _glyphForKind(kind);
    final Color iconColor =
        widget.isSelected ? colors.primary : colors.onSurfaceVariant;
    final double visualOffset = _dragDx.clamp(
      0.0,
      RichEditorConstants.completionSwipeMaxVisualOffset,
    );

    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: widget.onAccept,
      onHorizontalDragStart: _handleDragStart,
      onHorizontalDragUpdate: _handleDragUpdate,
      onHorizontalDragEnd: _handleDragEnd,
      onHorizontalDragCancel: _handleDragCancel,
      child: Container(
        height: RichEditorConstants.completionRowHeight,
        color: widget.isSelected
            ? colors.primary.withValues(
                alpha: RichEditorConstants.completionSelectedRowAlpha,
              )
            : Colors.transparent,
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingCompact,
        ),
        child: Transform.translate(
          offset: Offset(visualOffset, 0.0),
          child: Row(
            children: <Widget>[
              Tooltip(
                message: kind.badgeLabel,
                child: OnboardingSvgIcon(
                  glyph: glyph,
                  fallbackIcon: fallbackIcon,
                  size: RichEditorConstants.completionKindIconSize,
                  color: iconColor,
                  isHighlighted: widget.isSelected,
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Flexible(
                flex: 3,
                child: Text(
                  widget.item.label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 12.0,
                    fontWeight:
                        widget.isSelected ? FontWeight.w700 : FontWeight.w500,
                    color: colors.onSurface,
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                flex: 4,
                child: Text(
                  widget.item.detail,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  textAlign: TextAlign.end,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontSize: 11.0,
                    color: colors.onSurfaceVariant,
                  ),
                ),
              ),
              if (widget.isSelected) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingFine),
                Text(
                  RichEditorConstants.completionAcceptCue,
                  style: TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 12.0,
                    fontWeight: FontWeight.w700,
                    color: colors.primary,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
