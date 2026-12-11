import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/file_history_and_diff_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/project_workspace.dart';
import '../../providers/project_provider.dart';
import 'file_revision_diff_sheet.dart';

/// Header displaying revision count and latest version badge.
class RevisionHistoryHeader extends StatelessWidget {
  final int revisionsCount;
  final int latestVersion;

  const RevisionHistoryHeader({
    super.key,
    required this.revisionsCount,
    required this.latestVersion,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.clockHistory,
          fallbackIcon: Icons.history_rounded,
          size: 16.0,
          color: theme.colorScheme.primary,
          isHighlighted: true,
        ),
        const SizedBox(width: 6.0),
        Expanded(
          child: Text(
            FileHistoryAndDiffConstants.revisionHistoryTitle(revisionsCount),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.w700,
              fontSize: 12.5,
            ),
          ),
        ),
        const SizedBox(width: 6.0),
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: 6.0,
            vertical: 2.0,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.primaryContainer.withValues(alpha: 0.45),
            borderRadius: BorderRadius.circular(6.0),
          ),
          child: Text(
            FileHistoryAndDiffConstants.latestBadgeLabel(latestVersion),
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 10.5,
              fontWeight: FontWeight.w700,
              color: theme.colorScheme.primary,
            ),
          ),
        ),
      ],
    );
  }
}

/// Card representing an individual file revision entry with author, diff, and restore actions.
class RevisionHistoryCard extends ConsumerWidget {
  final ProjectFileItem item;
  final FileRevisionEntry revision;
  final bool isLatest;
  final void Function(
    BuildContext context,
    ProjectFileItem item,
    FileRevisionEntry revision,
  )? onShowDiff;
  final Future<void> Function(String path, FileRevisionEntry revision)?
      onRestoreRevision;
  final VoidCallback? onSwitchToPreview;

  const RevisionHistoryCard({
    super.key,
    required this.item,
    required this.revision,
    required this.isLatest,
    required this.onShowDiff,
    required this.onRestoreRevision,
    required this.onSwitchToPreview,
  });

  static bool _isRelativeAge(String shortTs) =>
      shortTs == FileHistoryAndDiffConstants.relativeAgeJustNow ||
      shortTs.endsWith(FileHistoryAndDiffConstants.relativeAgeAgoSuffix);

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: FileHistoryAndDiffConstants.revisionCardKey(revision.version),
      margin: const EdgeInsets.only(bottom: 8.0),
      padding: const EdgeInsets.all(10.0),
      decoration: BoxDecoration(
        color: isLatest
            ? theme.colorScheme.primaryContainer.withValues(alpha: 0.16)
            : theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(10.0),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          _buildTopBadgeRow(theme),
          const SizedBox(height: 4.0),
          Text(
            revision.summary,
            style: theme.textTheme.bodySmall?.copyWith(
              fontSize: 11.5,
              fontWeight: FontWeight.w600,
              color: theme.colorScheme.onSurface,
            ),
          ),
          const SizedBox(height: 3.0),
          _buildJjLineageChip(theme),
          const SizedBox(height: 3.0),
          _buildFooterRow(context, ref, theme),
        ],
      ),
    );
  }

  Widget _buildTopBadgeRow(ThemeData theme) {
    final Color authorColor = switch (revision.author) {
      WorkspaceRevisionAuthor.aiAgent =>
        FileHistoryAndDiffConstants.aiAuthorColor,
      WorkspaceRevisionAuthor.pythonScript =>
        FileHistoryAndDiffConstants.pythonAuthorColor,
      WorkspaceRevisionAuthor.user =>
        FileHistoryAndDiffConstants.userAuthorColor,
      WorkspaceRevisionAuthor.workspaceSeed =>
        theme.colorScheme.onSurfaceVariant,
    };
    final String formattedSize = revision.sizeBytes < 1024
        ? '${revision.sizeBytes} B'
        : '${(revision.sizeBytes / 1024).toStringAsFixed(1)} KB';

    return Row(
      children: <Widget>[
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 5.0, vertical: 1.5),
          decoration: BoxDecoration(
            color: isLatest
                ? theme.colorScheme.primary
                : theme.colorScheme.surfaceContainerHighest,
            borderRadius: BorderRadius.circular(4.0),
          ),
          child: Text(
            isLatest
                ? FileHistoryAndDiffConstants.currentBadgeLabel(
                    revision.version,
                  )
                : FileHistoryAndDiffConstants.versionBadgeLabel(
                    revision.version,
                  ),
            style: TextStyle(
              fontSize: FileHistoryAndDiffConstants.badgeFontSize,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w700,
              color: isLatest
                  ? theme.colorScheme.onPrimary
                  : theme.colorScheme.onSurface,
            ),
          ),
        ),
        const SizedBox(width: 6.0),
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 1.5),
          decoration: BoxDecoration(
            color: authorColor.withValues(alpha: 0.14),
            borderRadius: BorderRadius.circular(4.0),
          ),
          child: Text(
            revision.author.label,
            style: TextStyle(
              fontSize: FileHistoryAndDiffConstants.badgeFontSize,
              fontWeight: FontWeight.w600,
              color: authorColor,
            ),
          ),
        ),
        const SizedBox(width: 6.0),
        Expanded(
          child: Text(
            FileHistoryAndDiffConstants.revisionSizeSummary(
              formattedSize,
              revision.linesAdded,
              revision.linesRemoved,
            ),
            textAlign: TextAlign.right,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: FileHistoryAndDiffConstants.statLabelFontSize,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildJjLineageChip(ThemeData theme) {
    return Container(
      key: FileHistoryAndDiffConstants.revisionJjLineageKey(revision.version),
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface.withValues(alpha: 0.6),
        borderRadius: BorderRadius.circular(4.0),
      ),
      child: Text(
        revision.provenanceLabel,
        style: theme.textTheme.labelSmall?.copyWith(
          fontSize: FileHistoryAndDiffConstants.jjLineageFontSize,
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }

  Widget _buildFooterRow(BuildContext context, WidgetRef ref, ThemeData theme) {
    final String revFriendlyTs =
        ProjectFileItem.formatFriendlyTimestamp(revision.timestampMs);
    final String revShortTs =
        ProjectFileItem.formatShortTimestamp(revision.timestampMs);
    return Row(
      children: <Widget>[
        Expanded(
          child: Text(
            _isRelativeAge(revShortTs)
                ? '$revFriendlyTs ($revShortTs)'
                : revFriendlyTs,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: 10.5,
              color: theme.colorScheme.onSurfaceVariant,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ),
        if (revision.contentSnapshot != null) ...<Widget>[
          SizedBox(
            height: 26.0,
            child: FilledButton.tonalIcon(
              key: FileHistoryAndDiffConstants.revisionDiffButtonKey(
                revision.version,
              ),
              style: FilledButton.styleFrom(
                padding: const EdgeInsets.symmetric(horizontal: 8.0),
                visualDensity: VisualDensity.compact,
              ),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.diffCompare,
                fallbackIcon: Icons.difference_outlined,
                size: FileHistoryAndDiffConstants.actionIconSize,
                color: theme.colorScheme.onSecondaryContainer,
              ),
              label: const Text(
                FileHistoryAndDiffConstants.diffButtonLabel,
                style: TextStyle(
                  fontSize: FileHistoryAndDiffConstants.buttonFontSize,
                ),
              ),
              onPressed: () {
                if (onShowDiff != null) {
                  onShowDiff!(context, item, revision);
                } else {
                  FileRevisionDiffSheet.show(
                    context,
                    item: item,
                    revision: revision,
                  );
                }
              },
            ),
          ),
          if (!isLatest) const SizedBox(width: 6.0),
        ],
        if (!isLatest && revision.contentSnapshot != null)
          SizedBox(
            height: 26.0,
            child: TextButton.icon(
              key: FileHistoryAndDiffConstants.restoreRevisionButtonKey(
                revision.version,
              ),
              style: TextButton.styleFrom(
                padding: const EdgeInsets.symmetric(horizontal: 8.0),
                visualDensity: VisualDensity.compact,
              ),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.timelineRewind,
                fallbackIcon: Icons.restore_rounded,
                size: FileHistoryAndDiffConstants.actionIconSize,
                color: theme.colorScheme.primary,
              ),
              label: const Text(
                FileHistoryAndDiffConstants.restoreButtonLabel,
                style: TextStyle(
                  fontSize: FileHistoryAndDiffConstants.buttonFontSize,
                ),
              ),
              onPressed: () => _handleRestore(context, ref),
            ),
          ),
      ],
    );
  }

  Future<void> _handleRestore(BuildContext context, WidgetRef ref) async {
    try {
      if (onRestoreRevision != null) {
        await onRestoreRevision!(item.path, revision);
      } else {
        await ref
            .read(projectProvider.notifier)
            .restoreFileRevision(item.path, revision);
      }
      if (context.mounted) {
        onSwitchToPreview?.call();
      }
    } catch (err, stackTrace) {
      debugPrint('[FileHistoryAndInfoPanel] Restore failed: $err\n$stackTrace');
      if (context.mounted) {
        context.showFlmSnackBar(
          SnackBar(content: Text('Failed to restore revision: $err')),
          severity: NoticeSeverity.error,
        );
      }
    }
  }
}
