import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/tool_visualization.dart';
import 'shell_command_card.dart';

/// Compact attribution chip showing which agent or script read/wrote a file.
class FileProvenanceBadge extends StatelessWidget {
  const FileProvenanceBadge({required this.provenance, super.key});

  final FileAccessProvenance provenance;

  static IconData _iconForKind(ActorProvenanceKind kind) => switch (kind) {
        ActorProvenanceKind.mainAgent => Icons.smart_toy_outlined,
        ActorProvenanceKind.subagent => Icons.account_tree_outlined,
        ActorProvenanceKind.pythonScript => Icons.terminal_outlined,
      };

  static String _cleanBadgeLabel(String rawBadge) {
    String cleaned = rawBadge.trim();
    const List<String> leadingBadges = <String>['🤖', '🐍', '🧭', '🛠️', '⚡'];
    for (final String emoji in leadingBadges) {
      if (cleaned.startsWith(emoji)) {
        cleaned = cleaned.substring(emoji.length).trimLeft();
      }
    }
    final int dotIdx = cleaned.indexOf('·');
    if (dotIdx > 0) {
      cleaned = cleaned.substring(0, dotIdx).trimRight();
    }
    return cleaned;
  }

  @override
  Widget build(BuildContext context) {
    if (provenance.kind == ActorProvenanceKind.mainAgent) {
      return const SizedBox.shrink();
    }
    final ThemeData theme = Theme.of(context);
    final String label = _cleanBadgeLabel(provenance.actorBadge);
    if (label.isEmpty) {
      return const SizedBox.shrink();
    }
    final TextStyle? metaStyle = theme.textTheme.labelSmall?.copyWith(
      color: theme.colorScheme.onSurfaceVariant,
      fontWeight: FontWeight.w500,
    );
    return Wrap(
      spacing: LayoutConstants.spacingTiny,
      runSpacing: LayoutConstants.spacingMicro,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        Icon(
          _iconForKind(provenance.kind),
          size: LayoutConstants.iconSizeSmall,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        Text(label, style: metaStyle),
      ],
    );
  }
}

/// Interactive line-numbered code file preview card (`CodeFilePreviewCard`, `L46.4`).
class CodeFilePreviewCard extends StatelessWidget {
  const CodeFilePreviewCard({
    required this.filePath,
    required this.lines,
    this.startLine = 1,
    this.totalLines,
    this.language,
    this.truncated = false,
    this.provenance,
    this.onOpenInWorkbench,
    super.key,
  });

  factory CodeFilePreviewCard.fromVisualization(
    FileViewVisualization view, {
    Key? key,
    VoidCallback? onOpenInWorkbench,
  }) =>
      CodeFilePreviewCard(
        key: key,
        filePath: view.path,
        lines: view.contentLines,
        startLine: view.startLine,
        totalLines: view.totalLines,
        language: view.language,
        truncated: view.truncated,
        provenance: view.provenance,
        onOpenInWorkbench: onOpenInWorkbench,
      );

  final String filePath;
  final List<String> lines;
  final int startLine;
  final int? totalLines;
  final String? language;
  final bool truncated;
  final FileAccessProvenance? provenance;
  final VoidCallback? onOpenInWorkbench;

  String get lineRangeLabel {
    final int endLine =
        lines.isEmpty ? startLine : startLine + lines.length - 1;
    final String suffix = totalLines == null
        ? ''
        : '${ToolVisualizationStrings.fileViewOfTotalPrefix}$totalLines';
    return '${ToolVisualizationStrings.fileViewLinePrefix}$startLine'
        '${ToolVisualizationStrings.fileViewLineRangeSeparator}$endLine$suffix';
  }

  static final RegExp _pathSeparatorPattern = RegExp(r'[/\\]');
  static const int _minSegmentsToTruncate = 2;
  static const int _middleTruncateLength = 24;
  static const int _basenameOnlyTruncateLength = 32;
  static const double _defaultMonoFontSize = 12.0;
  static const double _defaultMonoLineHeight = 1.45;
  static const double _monoCharWidthRatio = 0.64;
  static const double _rowVerticalPadding = 1.0;
  static const double _gutterTextAlpha = 0.72;
  static const List<FontFeature> _tabularFigures = <FontFeature>[
    FontFeature.tabularFigures(),
  ];

  /// Compact middle-truncated label preserving root directory and filename on narrow viewports.
  String get displayPath {
    final List<String> segments = filePath
        .split(_pathSeparatorPattern)
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
    if (segments.length > _minSegmentsToTruncate &&
        filePath.length > _middleTruncateLength) {
      if (filePath.length > _basenameOnlyTruncateLength) {
        return '…/${segments.last}';
      }
      return '${segments.first}/…/${segments.last}';
    }
    return filePath;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool showProvenance =
        provenance != null && provenance!.kind != ActorProvenanceKind.mainAgent;
    return Container(
      margin: const EdgeInsets.symmetric(vertical: LayoutConstants.spacingTiny),
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface.withValues(alpha: 0.45),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          _buildHeaderRow(theme),
          if (showProvenance) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            FileProvenanceBadge(provenance: provenance!),
          ],
          const SizedBox(height: LayoutConstants.spacingTiny),
          _buildLinesList(theme),
        ],
      ),
    );
  }

  Widget _buildHeaderRow(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth < 460.0;
        return Row(
          children: <Widget>[
            Icon(
              Icons.description_outlined,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.primary,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Tooltip(
                message: filePath,
                child: Text(
                  isCompact ? displayPath : filePath,
                  style: isCompact
                      ? theme.textTheme.labelMedium
                      : theme.textTheme.labelLarge,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ),
            const SizedBox(width: 4.0),
            Container(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingTiny + 2,
                vertical: 1.5,
              ),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest
                    .withValues(alpha: 0.65),
                borderRadius: BorderRadius.circular(LayoutConstants.radiusTiny),
              ),
              child: Text(
                lineRangeLabel,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
            if (truncated) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingSmall),
              OutputTruncatedBadge(theme: theme),
            ],
            if (onOpenInWorkbench != null) ...<Widget>[
              const SizedBox(width: 4.0),
              if (isCompact)
                IconButton(
                  onPressed: onOpenInWorkbench,
                  tooltip: StringConstants.openInStudioWorkbench,
                  icon: const Icon(
                    Icons.open_in_new,
                    size: LayoutConstants.iconSizeSmall,
                  ),
                  visualDensity: VisualDensity.compact,
                  padding: EdgeInsets.zero,
                  constraints: const BoxConstraints(
                    minWidth: 28.0,
                    minHeight: 28.0,
                  ),
                )
              else
                TextButton.icon(
                  onPressed: onOpenInWorkbench,
                  icon: const Icon(
                    Icons.open_in_new,
                    size: LayoutConstants.iconSizeSmall,
                  ),
                  label: const Text(StringConstants.openInStudioWorkbench),
                ),
            ],
          ],
        );
      },
    );
  }

  Widget _buildLinesList(ThemeData theme) {
    if (lines.isEmpty) {
      return const SizedBox.shrink();
    }
    final TextStyle mono =
        (theme.textTheme.bodySmall ?? const TextStyle()).copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
    );
    final TextStyle gutterStyle = mono.copyWith(
      color: theme.colorScheme.onSurfaceVariant.withValues(
        alpha: _gutterTextAlpha,
      ),
      fontFeatures: _tabularFigures,
    );
    final double fontSize = mono.fontSize ?? _defaultMonoFontSize;
    final double heightFactor = mono.height ?? _defaultMonoLineHeight;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final TextScaler scaler = MediaQuery.textScalerOf(context);
        final double lineTextHeight =
            scaler.scale(fontSize * heightFactor).ceilToDouble();
        final double singleRowHeight =
            lineTextHeight + (_rowVerticalPadding * 2.0);
        final double availableTextWidth = constraints.maxWidth.isFinite
            ? math.max(
                fontSize,
                constraints.maxWidth -
                    LayoutConstants.codeLineNumberGutterWidth -
                    LayoutConstants.spacingSmall,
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
          final int len = lines[i].length;
          if (len > charsPerLine) {
            uniformSingleLine = false;
            final int wrappedCount = ((len + charsPerLine - 1) ~/ charsPerLine);
            totalHeight +=
                (wrappedCount * lineTextHeight) + (_rowVerticalPadding * 2.0);
          } else {
            totalHeight += singleRowHeight;
          }
          if (totalHeight >= LayoutConstants.codeCardMaxHeight) {
            totalHeight = LayoutConstants.codeCardMaxHeight;
            if (uniformSingleLine) {
              // Confirm remaining visible/offscreen items for itemExtent safety.
              for (int j = i + 1; j < lines.length; j++) {
                if (lines[j].length > charsPerLine) {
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
              final int lineNum = startLine + index;
              return Padding(
                padding: const EdgeInsets.symmetric(
                  vertical: _rowVerticalPadding,
                ),
                child: Row(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    SizedBox(
                      width: LayoutConstants.codeLineNumberGutterWidth,
                      child: Text(
                        '$lineNum',
                        textAlign: TextAlign.right,
                        style: gutterStyle,
                      ),
                    ),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Expanded(child: Text(lines[index], style: mono)),
                  ],
                ),
              );
            },
          ),
        );
      },
    );
  }
}
