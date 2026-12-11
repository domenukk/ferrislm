import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/review_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/widgets/ui_search_bar.dart';
import 'package:flutter/material.dart';

import 'review_models.dart';

class RecentChangesView extends StatefulWidget {
  static const double singleRowActionsBreakpoint = 520.0;
  static const String commentSingular = 'comment';
  static const String commentPlural = 'comments';

  final List<FileChangeSet> changes;
  final ValueChanged<FileChangeSet>? onReviewDiff;
  final ValueChanged<FileChangeSet>? onRevertTurn;

  const RecentChangesView({
    super.key,
    required this.changes,
    this.onReviewDiff,
    this.onRevertTurn,
  });

  @override
  State<RecentChangesView> createState() => _RecentChangesViewState();
}

class _RecentChangesViewState extends State<RecentChangesView> {
  String _searchQuery = '';

  List<FileChangeSet> _filteredChanges() {
    final q = _searchQuery.trim().toLowerCase();
    if (q.isEmpty) return widget.changes;
    return widget.changes.where((c) {
      if (c.filePath.toLowerCase().contains(q)) return true;
      if (c.authorRunText.toLowerCase().contains(q)) return true;
      if (c.turnId.toLowerCase().contains(q)) return true;
      final statusLabel = c.isApproved
          ? StringConstants.diffApproved.toLowerCase()
          : StringConstants.diffPending.toLowerCase();
      if (statusLabel.contains(q)) return true;
      for (final hunk in c.hunks) {
        if (hunk.header.toLowerCase().contains(q)) return true;
        if (hunk.lines.any((l) => l.text.toLowerCase().contains(q))) {
          return true;
        }
      }
      return false;
    }).toList(growable: false);
  }

  @override
  Widget build(BuildContext context) {
    if (widget.changes.isEmpty) {
      return const Center(child: Text(StringConstants.noRecentChanges));
    }
    final filtered = _filteredChanges();

    return LayoutBuilder(
      builder: (context, constraints) {
        final bool isCompact = constraints.maxWidth <
                LayoutConstants.phoneBreakpoint ||
            MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Padding(
              padding: const EdgeInsets.fromLTRB(
                LayoutConstants.spacingSmall,
                LayoutConstants.spacingSmall,
                LayoutConstants.spacingSmall,
                LayoutConstants.spacingTiny,
              ),
              child: UiSearchBar(
                searchFieldKey: ReviewConstants.recentChangesSearchFieldKey,
                clearButtonKey:
                    ReviewConstants.recentChangesSearchClearButtonKey,
                hintText: isCompact
                    ? ReviewConstants.compactRecentChangesSearchHint
                    : StringConstants.searchRecentChangesPlaceholder,
                query: _searchQuery,
                matchCount: filtered.length,
                totalCount: widget.changes.length,
                onQueryChanged: (v) => setState(() => _searchQuery = v),
              ),
            ),
            Expanded(
              child: filtered.isEmpty
                  ? const Center(
                      child: Text(StringConstants.searchNoMatchingItems),
                    )
                  : ListView.builder(
                      itemCount: filtered.length,
                      itemBuilder: (context, index) {
                        final change = filtered[index];
                        return _ChangeSetCardItem(
                          change: change,
                          onReviewDiff: widget.onReviewDiff,
                          onRevertTurn: widget.onRevertTurn,
                        );
                      },
                    ),
            ),
          ],
        );
      },
    );
  }
}

class _ChangeSetCardItem extends StatelessWidget {
  final FileChangeSet change;
  final ValueChanged<FileChangeSet>? onReviewDiff;
  final ValueChanged<FileChangeSet>? onRevertTurn;

  const _ChangeSetCardItem({
    required this.change,
    this.onReviewDiff,
    this.onRevertTurn,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Card(
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingTiny,
        horizontal: LayoutConstants.spacingSmall,
      ),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: onReviewDiff != null ? () => onReviewDiff!(change) : null,
        child: Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Icon(
                    Icons.description_outlined,
                    size: LayoutConstants.iconSizeSmallMedium,
                    color: theme.colorScheme.primary,
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        Text(
                          change.filePath,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.titleSmall?.copyWith(
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                        const SizedBox(height: LayoutConstants.spacingMicro),
                        Text(
                          '${ToolActionConstants.turnPrefixWithSpace}${change.turnId}${ToolActionConstants.dotSeparatorWithSpaces}${_formatTimestamp(change.timestamp)}',
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: theme.colorScheme.onSurfaceVariant,
                            fontSize: LayoutConstants.fontSizeCaption,
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              LayoutBuilder(
                builder: (BuildContext context, BoxConstraints constraints) {
                  final Widget statusPillsWrap =
                      _ChangeSetBadgesRow(change: change);
                  final bool isWide = constraints.maxWidth >=
                      RecentChangesView.singleRowActionsBreakpoint;
                  final Widget actionButtonsRow = _ChangeSetActionsRow(
                    change: change,
                    onReviewDiff: onReviewDiff,
                    onRevertTurn: onRevertTurn,
                    alignEnd: !isWide,
                  );
                  if (isWide) {
                    return Row(
                      crossAxisAlignment: CrossAxisAlignment.center,
                      children: <Widget>[
                        Expanded(child: statusPillsWrap),
                        const SizedBox(width: LayoutConstants.spacingSmall),
                        actionButtonsRow,
                      ],
                    );
                  }
                  return Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      statusPillsWrap,
                      const SizedBox(height: LayoutConstants.spacingSmall),
                      actionButtonsRow,
                    ],
                  );
                },
              ),
            ],
          ),
        ),
      ),
    );
  }

  static String _formatTimestamp(DateTime timestamp) {
    final local = timestamp.toLocal();
    final y = local.year.toString().padLeft(4, '0');
    final m = local.month.toString().padLeft(2, '0');
    final d = local.day.toString().padLeft(2, '0');
    final hh = local.hour.toString().padLeft(2, '0');
    final mm = local.minute.toString().padLeft(2, '0');
    final ss = local.second.toString().padLeft(2, '0');
    return '$y-$m-$d $hh:$mm:$ss';
  }
}

class _ChangeSetBadgesRow extends StatelessWidget {
  final FileChangeSet change;

  const _ChangeSetBadgesRow({required this.change});

  @override
  Widget build(BuildContext context) {
    return Wrap(
      spacing: LayoutConstants.spacingFine,
      runSpacing: LayoutConstants.spacingTiny,
      children: <Widget>[
        _RecentChangeBadge(
          text: change.authorRunText,
          color: ThemeConstants.trajectoryBadgeBlue,
        ),
        if (change.isApproved)
          const _RecentChangeBadge(
            text: StringConstants.diffApproved,
            color: ThemeConstants.rustSuccess,
          )
        else
          const _RecentChangeBadge(
            text: StringConstants.diffPending,
            color: ThemeConstants.yoloAmber,
          ),
        _RecentChangeBadge(
          text: '+${change.totalLinesAdded} -${change.totalLinesRemoved}',
          color: ThemeConstants.codeDiffBadgeTeal,
        ),
        _RecentChangeBadge(
          text:
              '${change.hunks.length} ${change.hunks.length == 1 ? ToolActionConstants.hunkSingular : ToolActionConstants.hunkPlural}',
          color: ThemeConstants.trajectoryBadgePurple,
        ),
        if (change.comments.isNotEmpty)
          _RecentChangeBadge(
            text:
                '${change.comments.length} ${change.comments.length == 1 ? RecentChangesView.commentSingular : RecentChangesView.commentPlural}',
            color: ThemeConstants.trajectoryBadgeBlue,
          ),
      ],
    );
  }
}

class _ChangeSetActionsRow extends StatelessWidget {
  final FileChangeSet change;
  final ValueChanged<FileChangeSet>? onReviewDiff;
  final ValueChanged<FileChangeSet>? onRevertTurn;
  final bool alignEnd;

  const _ChangeSetActionsRow({
    required this.change,
    this.onReviewDiff,
    this.onRevertTurn,
    this.alignEnd = true,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final revertTurn = onRevertTurn;
    final reviewDiff = onReviewDiff;

    final Widget buttonsWrap = Wrap(
      alignment: WrapAlignment.end,
      crossAxisAlignment: WrapCrossAlignment.center,
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingTiny,
      children: <Widget>[
        if (revertTurn != null)
          TextButton.icon(
            icon: const Icon(
              Icons.undo_rounded,
              size: LayoutConstants.iconSizeMini,
            ),
            label: const Text(StringConstants.revertTurn),
            style: TextButton.styleFrom(
              foregroundColor: theme.colorScheme.error,
            ),
            onPressed: () => revertTurn(change),
          ),
        FilledButton.tonalIcon(
          icon: const Icon(
            Icons.visibility_outlined,
            size: LayoutConstants.iconSizeMini,
          ),
          label: const Text(StringConstants.reviewDiff),
          onPressed: reviewDiff == null ? null : () => reviewDiff(change),
        ),
      ],
    );

    if (!alignEnd) {
      return buttonsWrap;
    }

    return Align(
      alignment: Alignment.centerRight,
      child: buttonsWrap,
    );
  }
}

class _RecentChangeBadge extends StatelessWidget {
  final String text;
  final Color color;

  const _RecentChangeBadge({
    required this.text,
    required this.color,
  });

  @override
  Widget build(BuildContext context) {
    final isDark = Theme.of(context).brightness == Brightness.dark;
    final fg = isDark
        ? Color.lerp(
              color,
              Colors.white,
              ReviewConstants.badgeLerpWhiteFactor,
            ) ??
            color
        : Color.lerp(
              color,
              Colors.black,
              ReviewConstants.badgeLerpBlackFactor,
            ) ??
            color;
    final bg = color.withValues(
      alpha: isDark
          ? ReviewConstants.badgeBgAlphaDark
          : ReviewConstants.badgeBgAlphaLight,
    );

    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingFine,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        border: Border.all(
          color: color.withValues(alpha: ReviewConstants.badgeBorderAlpha),
          width: LayoutConstants.borderWidthSubtle,
        ),
      ),
      child: Text(
        text,
        style: TextStyle(
          color: fg,
          fontSize: LayoutConstants.fontSizeCaption,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}
