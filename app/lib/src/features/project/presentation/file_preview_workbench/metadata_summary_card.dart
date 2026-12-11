import 'package:flutter/material.dart';

import '../../../../core/constants/file_history_and_diff_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/project_workspace.dart';

/// Card summarizing file metadata, size, line count, timestamps, hash, and AI provenance.
class MetadataSummaryCard extends StatelessWidget {
  final ProjectFileItem item;
  final List<FileRevisionEntry> revisions;
  final String sha256Short;
  final int lineCount;

  const MetadataSummaryCard({
    super.key,
    required this.item,
    required this.revisions,
    required this.sha256Short,
    required this.lineCount,
  });

  static bool _isRelativeAge(String shortTs) =>
      shortTs == FileHistoryAndDiffConstants.relativeAgeJustNow ||
      shortTs.endsWith(FileHistoryAndDiffConstants.relativeAgeAgoSuffix);

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: FileHistoryAndDiffConstants.metadataSummaryCardKey,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: FileHistoryAndDiffConstants.cardSummaryAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          _buildHeaderRow(theme),
          const SizedBox(height: 8.0),
          _buildStatsWrap(),
        ],
      ),
    );
  }

  Widget _buildHeaderRow(ThemeData theme) {
    return Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.fileNote,
          fallbackIcon: Icons.info_outline_rounded,
          size: 15.0,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        const SizedBox(width: 6.0),
        Expanded(
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final bool isCompact = constraints.maxWidth <
                  FileHistoryAndDiffConstants.compactHeaderBreakpoint;
              return Text(
                isCompact
                    ? FileHistoryAndDiffConstants.fileInfoCompactTitle(
                        item.name)
                    : FileHistoryAndDiffConstants.fileInfoFullTitle(item.name),
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                  fontSize: 12.0,
                ),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              );
            },
          ),
        ),
        if (item.isModifiedByAi)
          Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 6.0,
              vertical: 2.0,
            ),
            decoration: BoxDecoration(
              color: ThemeConstants.rustAccentGlow.withValues(alpha: 0.16),
              borderRadius: BorderRadius.circular(5.0),
            ),
            child: const Text(
              FileHistoryAndDiffConstants.aiModifiedLabel,
              style: TextStyle(
                fontSize: FileHistoryAndDiffConstants.badgeFontSize,
                fontWeight: FontWeight.w700,
                color: ThemeConstants.rustAccentGlow,
              ),
            ),
          ),
      ],
    );
  }

  Widget _buildStatsWrap() {
    final String createdFriendly =
        ProjectFileItem.formatFriendlyTimestamp(item.effectiveCreatedAtMs);
    final String modifiedFriendly =
        ProjectFileItem.formatFriendlyTimestamp(item.effectiveModifiedAtMs);
    final String createdRel =
        ProjectFileItem.formatShortTimestamp(item.effectiveCreatedAtMs);
    final String modifiedRel =
        ProjectFileItem.formatShortTimestamp(item.effectiveModifiedAtMs);
    final String modifiedSubValue = _isRelativeAge(modifiedRel)
        ? modifiedRel
        : 'Latest revision (v${item.latestVersion})';
    final String createdSubValue =
        _isRelativeAge(createdRel) ? createdRel : 'Initial revision (v1)';
    final String revisionsLabel =
        FileHistoryAndDiffConstants.revisionsCountLabel(
      revisions.length,
      item.latestVersion,
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double gap = FileHistoryAndDiffConstants.statTileGap;
        final double tileWidth = constraints.maxWidth >=
                FileHistoryAndDiffConstants.gridFourColumnBreakpoint
            ? (constraints.maxWidth - (3.0 * gap)) / 4.0
            : (constraints.maxWidth - gap) / 2.0;
        return Wrap(
          spacing: gap,
          runSpacing: FileHistoryAndDiffConstants.statTileRunSpacing,
          children: <Widget>[
            MetaStatTile(
              width: tileWidth,
              label: FileHistoryAndDiffConstants.fileSizeLabel,
              value:
                  item.sizeBytes >= FileHistoryAndDiffConstants.bytesPerKilobyte
                      ? '${item.formattedSize} (${item.sizeBytes} B)'
                      : item.formattedSize,
              subValue: '$lineCount ${lineCount == 1 ? "line" : "lines"}',
              icon: Icons.data_usage_rounded,
            ),
            MetaStatTile(
              width: tileWidth,
              label: FileHistoryAndDiffConstants.lastEditLabel,
              value: modifiedFriendly,
              subValue: modifiedSubValue,
              icon: Icons.edit_calendar_rounded,
            ),
            MetaStatTile(
              width: tileWidth,
              label: FileHistoryAndDiffConstants.createdTimeLabel,
              value: createdFriendly,
              subValue: createdSubValue,
              icon: Icons.schedule_rounded,
            ),
            MetaStatTile(
              width: tileWidth,
              label: FileHistoryAndDiffConstants.revisionsAndHashLabel,
              value: revisionsLabel,
              subValue: '${item.mimeType} · $sha256Short',
              icon: Icons.fingerprint_rounded,
            ),
          ],
        );
      },
    );
  }
}

/// Compact stat tile showing label, primary value, secondary detail, and semantic icon.
class MetaStatTile extends StatelessWidget {
  final double width;
  final String label;
  final String value;
  final String subValue;
  final IconData icon;

  const MetaStatTile({
    super.key,
    required this.width,
    required this.label,
    required this.value,
    required this.subValue,
    required this.icon,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      width: width,
      padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 6.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface.withValues(alpha: 0.82),
        borderRadius: BorderRadius.circular(6.0),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              Icon(
                icon,
                size: 12.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: 4.0),
              Expanded(
                child: Text(
                  label,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: 10.0,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
            ],
          ),
          const SizedBox(height: 2.0),
          Text(
            value,
            style: theme.textTheme.bodySmall?.copyWith(
              fontSize: 11.0,
              fontWeight: FontWeight.w700,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          Text(
            subValue,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: 10.5,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
        ],
      ),
    );
  }
}
