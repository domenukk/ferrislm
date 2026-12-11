import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../project/presentation/workspace_browser.dart';
import '../models/tool_visualization.dart';
import 'code_file_preview_card.dart';
import 'interactive_file_diff_modal.dart';
import 'shell_command_card.dart';

/// Enhanced enum classifying rendered diff rows (`L46.4`).
enum DiffLineVisualKind {
  context(
    prefix: StringConstants.diffContextPrefix,
    tintColor: Colors.transparent,
    isHunkHeader: false,
  ),
  added(
    prefix: StringConstants.diffAddedPrefix,
    tintColor: ThemeConstants.budgetGreenColor,
    isHunkHeader: false,
  ),
  removed(
    prefix: StringConstants.diffRemovedPrefix,
    tintColor: ThemeConstants.budgetRedColor,
    isHunkHeader: false,
  ),
  hunkHeader(prefix: '', tintColor: Colors.transparent, isHunkHeader: true);

  const DiffLineVisualKind({
    required this.prefix,
    required this.tintColor,
    required this.isHunkHeader,
  });

  final String prefix;
  final Color tintColor;
  final bool isHunkHeader;

  static DiffLineVisualKind fromDiffLineKind(DiffLineKind kind) =>
      switch (kind) {
        DiffLineKind.context => DiffLineVisualKind.context,
        DiffLineKind.added => DiffLineVisualKind.added,
        DiffLineKind.removed => DiffLineVisualKind.removed,
      };
}

/// Single row inside a rendered diff (`L46.4`).
@immutable
class DiffViewerLineItem {
  const DiffViewerLineItem({
    required this.kind,
    required this.text,
    this.lineBefore,
    this.lineAfter,
  });

  factory DiffViewerLineItem.fromHunkLine(DiffHunkLine line) =>
      DiffViewerLineItem(
        kind: DiffLineVisualKind.fromDiffLineKind(line.kind),
        text: line.text,
        lineBefore: line.lineNumberBefore,
        lineAfter: line.lineNumberAfter,
      );

  const DiffViewerLineItem.hunkHeader(String header)
      : this(kind: DiffLineVisualKind.hunkHeader, text: header);

  static List<DiffViewerLineItem> fromHunks(List<DiffHunk> hunks) {
    final List<DiffViewerLineItem> rows = <DiffViewerLineItem>[];
    for (final DiffHunk hunk in hunks) {
      rows.add(DiffViewerLineItem.hunkHeader(hunk.header));
      rows.addAll(hunk.lines.map(DiffViewerLineItem.fromHunkLine));
    }
    return rows;
  }

  final DiffLineVisualKind kind;
  final String text;
  final int? lineBefore;
  final int? lineAfter;
}

/// Green/red hunk diff viewer card with edit acknowledgment, diff modal inspection, and one-click revert (`DiffViewerCard`, `L46.4`).
class DiffViewerCard extends StatefulWidget {
  const DiffViewerCard({
    required this.filePath,
    required this.lines,
    this.linesAdded = 0,
    this.linesRemoved = 0,
    this.provenance,
    this.onRevert,
    this.onAccept,
    this.initiallyAccepted = false,
    this.embeddedInToolCard = false,
    super.key,
  });

  factory DiffViewerCard.fromVisualization(
    FileDiffVisualization diff, {
    Key? key,
    VoidCallback? onRevert,
    VoidCallback? onAccept,
    bool embeddedInToolCard = false,
  }) =>
      DiffViewerCard(
        key: key,
        filePath: diff.path,
        lines: DiffViewerLineItem.fromHunks(diff.hunks),
        linesAdded: diff.linesAdded,
        linesRemoved: diff.linesRemoved,
        provenance: diff.provenance,
        onRevert: onRevert,
        onAccept: onAccept,
        embeddedInToolCard: embeddedInToolCard,
      );

  static const String noTextualChangesLabel = 'No textual changes';
  static const double _compactHeaderBreakpoint = 520.0;

  final String filePath;
  final List<DiffViewerLineItem> lines;
  final int linesAdded;
  final int linesRemoved;
  final FileAccessProvenance? provenance;
  final VoidCallback? onRevert;
  final VoidCallback? onAccept;
  final bool initiallyAccepted;
  final bool embeddedInToolCard;

  @override
  State<DiffViewerCard> createState() => _DiffViewerCardState();
}

class _DiffViewerCardState extends State<DiffViewerCard> {
  late bool _accepted;

  @override
  void initState() {
    super.initState();
    _accepted = widget.initiallyAccepted;
  }

  @override
  void didUpdateWidget(covariant DiffViewerCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.filePath != widget.filePath) {
      _accepted = widget.initiallyAccepted;
    }
  }

  FileInspection _buildInspection() {
    final List<InspectedFileLine> inspectedLines = <InspectedFileLine>[];
    int idx = 0;
    for (final DiffViewerLineItem item in widget.lines) {
      if (item.kind.isHunkHeader) continue;
      idx++;
      final DiffLineKind lineKind = switch (item.kind) {
        DiffLineVisualKind.added => DiffLineKind.added,
        DiffLineVisualKind.removed => DiffLineKind.removed,
        DiffLineVisualKind.context ||
        DiffLineVisualKind.hunkHeader =>
          DiffLineKind.context,
      };
      final int anchorLine = item.lineAfter ?? item.lineBefore ?? idx;
      final String rowId = lineKind == DiffLineKind.removed
          ? 'removed_${anchorLine}_$idx'
          : '${anchorLine}_$idx';
      inspectedLines.add(
        InspectedFileLine(
          rowId: rowId,
          kind: lineKind,
          lineNumber: anchorLine,
          lineNumberBefore: item.lineBefore,
          lineNumberAfter: item.lineAfter,
          text: item.text,
        ),
      );
    }
    return FileInspection(
      title: widget.filePath,
      lines: inspectedLines,
      emptyStateMessage: DiffViewerCard.noTextualChangesLabel,
      canRevert: widget.onRevert != null,
    );
  }

  void _openInspectModal(BuildContext context) {
    final VoidCallback? revertCb = widget.onRevert;
    ModalGate.show<void>(
      context: context,
      builder: (BuildContext _) => InteractiveFileDiffModal(
        inspection: _buildInspection(),
        onRevert: revertCb != null ? (String _) => revertCb() : null,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String filePath = widget.filePath;

    final Widget fileLink = _DiffCardFileHeader(
      filePath: filePath,
      compactSingleLine: widget.embeddedInToolCard,
    );

    final Widget actionsWrap = _DiffCardActions(
      filePath: filePath,
      linesAdded: widget.linesAdded,
      linesRemoved: widget.linesRemoved,
      isAccepted: _accepted,
      onAccept: () {
        setState(() => _accepted = true);
        widget.onAccept?.call();
      },
      onInspect: () => _openInspectModal(context),
      onRevert: widget.onRevert,
    );

    final Widget body = Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            if (constraints.maxWidth <
                DiffViewerCard._compactHeaderBreakpoint) {
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: <Widget>[
                  fileLink,
                  const SizedBox(height: LayoutConstants.spacingTiny),
                  actionsWrap,
                ],
              );
            }
            return Row(
              children: <Widget>[
                Expanded(child: fileLink),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Flexible(child: actionsWrap),
              ],
            );
          },
        ),
        if (widget.provenance != null &&
            widget.provenance!.kind !=
                ActorProvenanceKind.mainAgent) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          FileProvenanceBadge(provenance: widget.provenance!),
        ],
        const Divider(),
        if (widget.lines.isEmpty)
          Text(
            DiffViewerCard.noTextualChangesLabel,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          )
        else
          _DiffHunksListPreview(lines: widget.lines),
      ],
    );

    if (widget.embeddedInToolCard) {
      return Container(
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLowest,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: body,
      );
    }

    return Card(
      margin:
          const EdgeInsets.symmetric(vertical: LayoutConstants.spacingSmall),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: body,
      ),
    );
  }
}

class _DiffCardFileHeader extends StatelessWidget {
  final String filePath;
  final bool compactSingleLine;

  const _DiffCardFileHeader({
    required this.filePath,
    this.compactSingleLine = false,
  });

  static const double _linkRadius = 4.0;
  static const double _verticalPad = 2.0;
  static const double _underlineAlpha = 0.55;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String normalizedPath = filePath.replaceAll('\\', '/');
    final int slashIdx = normalizedPath.lastIndexOf('/');
    final String basename =
        slashIdx >= 0 ? normalizedPath.substring(slashIdx + 1) : normalizedPath;
    final bool hasParentDir = !compactSingleLine && basename != normalizedPath;

    return InkWell(
      key: Key('diff_viewer_file_link_$filePath'),
      borderRadius: BorderRadius.circular(_linkRadius),
      onTap: () => openWorkspaceFileInWorkbench(context, filePath),
      child: Padding(
        padding: const EdgeInsets.symmetric(vertical: _verticalPad),
        child: Row(
          children: <Widget>[
            Icon(
              Icons.difference_outlined,
              size: LayoutConstants.iconSizeSmall,
              color: compactSingleLine
                  ? theme.colorScheme.onSurfaceVariant
                  : theme.colorScheme.primary,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  if (hasParentDir)
                    Text(
                      basename,
                      style: theme.textTheme.labelLarge?.copyWith(
                        color: theme.colorScheme.primary,
                        fontWeight: FontWeight.w700,
                      ),
                      overflow: TextOverflow.ellipsis,
                    ),
                  Text(
                    filePath,
                    style: (hasParentDir
                            ? theme.textTheme.labelSmall
                            : theme.textTheme.labelMedium)
                        ?.copyWith(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      color: hasParentDir
                          ? theme.colorScheme.onSurfaceVariant
                          : theme.colorScheme.primary,
                      decoration: TextDecoration.underline,
                      decorationColor: theme.colorScheme.primary.withValues(
                        alpha: _underlineAlpha,
                      ),
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _DiffCardActions extends StatelessWidget {
  final String filePath;
  final int linesAdded;
  final int linesRemoved;
  final bool isAccepted;
  final VoidCallback onAccept;
  final VoidCallback onInspect;
  final VoidCallback? onRevert;

  const _DiffCardActions({
    required this.filePath,
    required this.linesAdded,
    required this.linesRemoved,
    required this.isAccepted,
    required this.onAccept,
    required this.onInspect,
    this.onRevert,
  });

  static const double _pillBgAlpha = 0.55;
  static const double _pillVerticalPad = 2.0;
  static const double _acceptedBgAlpha = 0.14;
  static const double _acceptedHorizontalPad = 8.0;
  static const double _acceptedVerticalPad = 3.0;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final TextStyle? monoSmall = theme.textTheme.labelSmall?.copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
      fontWeight: FontWeight.w700,
    );

    return Wrap(
      spacing: LayoutConstants.spacingTiny,
      runSpacing: LayoutConstants.spacingTiny,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: _pillVerticalPad,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerHighest.withValues(
              alpha: _pillBgAlpha,
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
          child: Text(
            '${StringConstants.diffAddedPrefix}$linesAdded / ${StringConstants.diffRemovedPrefix}$linesRemoved',
            style: monoSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
        if (isAccepted)
          Container(
            key: Key('diff_viewer_accepted_badge_$filePath'),
            padding: const EdgeInsets.symmetric(
              horizontal: _acceptedHorizontalPad,
              vertical: _acceptedVerticalPad,
            ),
            decoration: BoxDecoration(
              color: ThemeConstants.budgetGreenColor.withValues(
                alpha: _acceptedBgAlpha,
              ),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Text(
              ToolVisualizationStrings.diffAcceptedBadgeLabel,
              style: theme.textTheme.labelSmall?.copyWith(
                color: ThemeConstants.budgetGreenColor,
                fontWeight: FontWeight.w700,
              ),
            ),
          )
        else
          TextButton.icon(
            key: Key('diff_viewer_accept_edit_$filePath'),
            onPressed: onAccept,
            style: TextButton.styleFrom(visualDensity: VisualDensity.compact),
            icon: const Icon(
              Icons.check_circle_outline,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: const Text(ToolVisualizationStrings.diffAcceptEditLabel),
          ),
        TextButton.icon(
          key: Key('diff_viewer_inspect_diff_$filePath'),
          onPressed: onInspect,
          style: TextButton.styleFrom(visualDensity: VisualDensity.compact),
          icon: const Icon(
            Icons.open_in_full_rounded,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text(ToolVisualizationStrings.diffInspectDiffLabel),
        ),
        if (onRevert != null)
          OutlinedButton.icon(
            onPressed: onRevert,
            style: OutlinedButton.styleFrom(
              visualDensity: VisualDensity.compact,
            ),
            icon: const Icon(Icons.undo, size: LayoutConstants.iconSizeSmall),
            label: const Text(StringConstants.revertChangeButton),
          ),
      ],
    );
  }
}

class _DiffHunksListPreview extends StatelessWidget {
  final List<DiffViewerLineItem> lines;

  const _DiffHunksListPreview({required this.lines});

  static const double _darkTintAlpha = 0.22;
  static const double _lightTintAlpha = 0.15;
  static const double _defaultMonoFontSize = 12.0;
  static const double _defaultMonoLineHeight = 1.45;
  static const double _monoCharWidthRatio = 0.64;
  static const List<FontFeature> _tabularFigures = <FontFeature>[
    FontFeature.tabularFigures(),
  ];

  @override
  Widget build(BuildContext context) {
    if (lines.isEmpty) {
      return const SizedBox.shrink();
    }
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final double diffTintAlpha = isDark ? _darkTintAlpha : _lightTintAlpha;
    final TextStyle baseMonoStyle =
        (theme.textTheme.bodySmall ?? const TextStyle()).copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontFeatures: _tabularFigures,
    );
    final TextStyle hunkHeaderStyle = baseMonoStyle.copyWith(
      fontWeight: FontWeight.bold,
      color: theme.colorScheme.primary,
    );
    final Color addedBg =
        DiffLineVisualKind.added.tintColor.withValues(alpha: diffTintAlpha);
    final Color removedBg =
        DiffLineVisualKind.removed.tintColor.withValues(alpha: diffTintAlpha);
    final double fontSize = baseMonoStyle.fontSize ?? _defaultMonoFontSize;
    final double heightFactor = baseMonoStyle.height ?? _defaultMonoLineHeight;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final TextScaler scaler = MediaQuery.textScalerOf(context);
        final double lineTextHeight =
            scaler.scale(fontSize * heightFactor).ceilToDouble();
        final double rowChrome = LayoutConstants.spacingMicro * 2.0;
        final double singleRowHeight = lineTextHeight + rowChrome;
        final double availableTextWidth = constraints.maxWidth.isFinite
            ? math.max(
                fontSize,
                constraints.maxWidth - (LayoutConstants.spacingTiny * 2.0),
              )
            : LayoutConstants.codeCardMaxHeight;
        final int charsPerLine = math.max(
          1,
          (availableTextWidth / scaler.scale(fontSize * _monoCharWidthRatio))
              .floor(),
        );

        bool uniformSingleLine = true;
        double totalHeight = 0.0;
        for (int i = 0; i < lines.length; i++) {
          final DiffViewerLineItem row = lines[i];
          final int len = row.kind.prefix.length + row.text.length;
          if (len > charsPerLine) {
            uniformSingleLine = false;
            final int wrappedCount = ((len + charsPerLine - 1) ~/ charsPerLine);
            totalHeight += (wrappedCount * lineTextHeight) + rowChrome;
          } else {
            totalHeight += singleRowHeight;
          }
          if (totalHeight >= LayoutConstants.codeCardMaxHeight) {
            totalHeight = LayoutConstants.codeCardMaxHeight;
            if (uniformSingleLine) {
              for (int j = i + 1; j < lines.length; j++) {
                final DiffViewerLineItem rest = lines[j];
                if (rest.kind.prefix.length + rest.text.length > charsPerLine) {
                  uniformSingleLine = false;
                  break;
                }
              }
            }
            break;
          }
        }

        final double viewportHeight = math.min(
          totalHeight,
          LayoutConstants.codeCardMaxHeight,
        );

        return SizedBox(
          height: viewportHeight,
          child: ListView.builder(
            physics: const ClampingScrollPhysics(),
            itemExtent: uniformSingleLine ? singleRowHeight : null,
            itemCount: lines.length,
            itemBuilder: (BuildContext context, int index) {
              final DiffViewerLineItem item = lines[index];
              final Color bgColor = switch (item.kind) {
                DiffLineVisualKind.added => addedBg,
                DiffLineVisualKind.removed => removedBg,
                DiffLineVisualKind.context ||
                DiffLineVisualKind.hunkHeader =>
                  Colors.transparent,
              };
              return ColoredBox(
                color: bgColor,
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    vertical: LayoutConstants.spacingMicro,
                    horizontal: LayoutConstants.spacingTiny,
                  ),
                  child: Text(
                    '${item.kind.prefix}${item.text}',
                    style: item.kind.isHunkHeader
                        ? hunkHeaderStyle
                        : baseMonoStyle,
                  ),
                ),
              );
            },
          ),
        );
      },
    );
  }
}
