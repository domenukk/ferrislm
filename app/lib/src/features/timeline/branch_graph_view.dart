import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/constants/timeline_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/widgets/ui_search_bar.dart';
import 'package:flutter/material.dart';

import 'timeline_models.dart';

class BranchGraphView extends StatefulWidget {
  final TurnTimelineNode rootNode;
  final String activeTurnId;
  final bool compareMode;
  final String? comparedTurnId;
  final ValueChanged<TurnTimelineNode>? onNodeTap;
  final ValueChanged<TurnTimelineNode>? onNodeLongPress;

  const BranchGraphView({
    super.key,
    required this.rootNode,
    required this.activeTurnId,
    this.compareMode = false,
    this.comparedTurnId,
    this.onNodeTap,
    this.onNodeLongPress,
  });

  @override
  State<BranchGraphView> createState() => _BranchGraphViewState();
}

class _BranchGraphViewState extends State<BranchGraphView> {
  String _searchQuery = '';

  bool _matchesNode(TurnTimelineNode node, String query) {
    final normalized = query.trim().toLowerCase();
    if (normalized.isEmpty) return true;
    return node.turnId.toLowerCase().contains(normalized) ||
        node.branchId.toLowerCase().contains(normalized) ||
        node.promptSnippet.toLowerCase().contains(normalized) ||
        node.tokenCostBadge.toLowerCase().contains(normalized);
  }

  @override
  Widget build(BuildContext context) {
    final allNodes = widget.rootNode.flatten();
    final matchingNodes = allNodes
        .where((node) => _matchesNode(node, _searchQuery))
        .toList(growable: false);
    final hasQuery = _searchQuery.trim().isNotEmpty;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        if (allNodes.length > 1 || hasQuery) ...<Widget>[
          LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              return UiSearchBar(
                searchFieldKey: const Key(
                  TimelineConstants.checkpointsSearchFieldKey,
                ),
                clearButtonKey: const Key(
                  TimelineConstants.checkpointsSearchClearButtonKey,
                ),
                hintText: constraints.maxWidth <
                        TimelineConstants.searchBarUltraCompactBreakpoint
                    ? TimelineConstants.searchCheckpointsUltraCompactPlaceholder
                    : (constraints.maxWidth <
                            TimelineConstants.searchBarCompactBreakpoint
                        ? StringConstants
                            .searchTimelineCheckpointsCompactPlaceholder
                        : StringConstants.searchTimelineCheckpointsPlaceholder),
                query: _searchQuery,
                onQueryChanged: (q) => setState(() => _searchQuery = q),
                matchCount: matchingNodes.length,
                totalCount: allNodes.length,
                dense: true,
              );
            },
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
        ],
        if (hasQuery && matchingNodes.isEmpty)
          Padding(
            key: const Key(TimelineConstants.checkpointsSearchEmptyKey),
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            child: Text(
              StringConstants.searchNoMatchingItems,
              textAlign: TextAlign.center,
              style: Theme.of(context).textTheme.bodySmall?.copyWith(
                    color: Theme.of(context).colorScheme.onSurfaceVariant,
                  ),
            ),
          )
        else if (hasQuery)
          Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: matchingNodes
                .map((node) => _buildNodeItem(context, node, 0))
                .toList(growable: false),
          )
        else
          _buildMobileList(context, widget.rootNode, 0),
      ],
    );
  }

  Widget _buildMobileList(
    BuildContext context,
    TurnTimelineNode node,
    int depth,
  ) {
    final nextDepth = node.childrenBranches.length > 1 ? depth + 1 : depth;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        _buildNodeItem(context, node, depth),
        for (final child in node.childrenBranches)
          _buildMobileList(context, child, nextDepth),
      ],
    );
  }

  Widget _buildNodeItem(
    BuildContext context,
    TurnTimelineNode node,
    int depth,
  ) {
    final theme = Theme.of(context);
    final isActive = node.turnId == widget.activeTurnId;
    final isCompared =
        widget.compareMode && node.turnId == widget.comparedTurnId;

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
                LayoutConstants.phoneBreakpoint ||
            MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
        final int clampedDepth = depth.clamp(0, 4);
        final double leftIndent = clampedDepth *
            (isCompact
                ? TimelineConstants.compactForkIndent
                : LayoutConstants.spacingMedium);

        return Card(
          key: Key(TimelineConstants.nodeTileKey(node.turnId)),
          margin: EdgeInsets.only(
            left: leftIndent,
            bottom: LayoutConstants.spacingSmall,
          ),
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
            side: BorderSide(
              color: isActive
                  ? theme.colorScheme.primary
                  : isCompared
                      ? ThemeConstants.budgetAmberColor
                      : theme.colorScheme.outlineVariant.withValues(alpha: 0.5),
              width: (isActive || isCompared)
                  ? TimelineConstants.activeNodeBorderWidth
                  : TimelineConstants.inactiveNodeBorderWidth,
            ),
          ),
          color: isActive
              ? theme.colorScheme.primaryContainer.withValues(alpha: 0.22)
              : isCompared
                  ? ThemeConstants.budgetAmberColor.withValues(alpha: 0.14)
                  : theme.colorScheme.surfaceContainerLow,
          child: InkWell(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
            onTap: () => widget.onNodeTap?.call(node),
            onLongPress: () => widget.onNodeLongPress?.call(node),
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingMedium,
                vertical: LayoutConstants.spacingSmall,
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  _buildNodeHeaderRow(
                    theme: theme,
                    node: node,
                    isActive: isActive,
                    isCompared: isCompared,
                  ),
                  const SizedBox(height: LayoutConstants.spacingTiny),
                  Padding(
                    padding: const EdgeInsets.only(
                      left: TimelineConstants.nodeLeftIndent,
                    ),
                    child: _buildNodeBadgesWrap(context, node),
                  ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildNodeHeaderRow({
    required ThemeData theme,
    required TurnTimelineNode node,
    required bool isActive,
    required bool isCompared,
  }) {
    return Row(
      children: <Widget>[
        Icon(
          isActive
              ? Icons.radio_button_checked
              : isCompared
                  ? Icons.compare_arrows_rounded
                  : Icons.radio_button_unchecked,
          size: LayoutConstants.iconSizeSmall,
          color: isActive
              ? theme.colorScheme.primary
              : isCompared
                  ? ThemeConstants.budgetAmberColor
                  : theme.colorScheme.onSurfaceVariant,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingExtraSmall,
            vertical: LayoutConstants.spacingMicro,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerHighest,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Text(
            TimelineConstants.formatTurnIdBadge(
              node.turnId,
              ToolActionConstants.turnPrefix,
            ),
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            node.promptSnippet,
            maxLines: 3,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontSize: TimelineConstants.nodeCardFontSize,
              fontWeight:
                  (isActive || isCompared) ? FontWeight.bold : FontWeight.w500,
              color: (isActive || isCompared)
                  ? theme.colorScheme.onSurface
                  : theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
        if (widget.onNodeTap != null)
          Icon(
            Icons.open_in_new_rounded,
            key: Key(TimelineConstants.nodeOpenButtonKey(node.turnId)),
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.onSurfaceVariant,
          ),
      ],
    );
  }

  Widget _buildNodeBadgesWrap(BuildContext context, TurnTimelineNode node) {
    return Wrap(
      spacing: LayoutConstants.spacingTiny,
      runSpacing: LayoutConstants.spacingMicro,
      children: <Widget>[
        _buildBadge(
          context,
          Icons.token_rounded,
          node.tokenCostBadge,
          badgeKey: Key(TimelineConstants.nodeTokenBadgeKey(node.turnId)),
        ),
        if (node.touchedFilesCountBadge > 0)
          _buildBadge(
            context,
            Icons.folder_outlined,
            '${node.touchedFilesCountBadge}${node.touchedFilesCountBadge == 1 ? ToolActionConstants.singleFileCountSuffix : ToolActionConstants.filesCountSuffix}',
            badgeKey: Key(TimelineConstants.nodeFilesBadgeKey(node.turnId)),
          ),
        if (node.childrenBranches.length > 1)
          _buildBadge(
            context,
            Icons.call_split_rounded,
            '${node.childrenBranches.length}${node.childrenBranches.length == 1 ? ToolActionConstants.singleBranchCountSuffix : ToolActionConstants.branchesCountSuffix}',
            badgeKey: Key(TimelineConstants.nodeBranchesBadgeKey(node.turnId)),
          ),
        if (node.branchId != TimelineConstants.mainBranchId &&
            node.branchId.isNotEmpty)
          _buildBadge(
            context,
            Icons.fork_right_rounded,
            node.branchId,
            badgeKey: Key(
              '${TimelineConstants.nodeBranchesBadgeKey(node.turnId)}_id',
            ),
          ),
      ],
    );
  }

  Widget _buildBadge(
    BuildContext context,
    IconData icon,
    String text, {
    Key? badgeKey,
  }) {
    final theme = Theme.of(context);
    return Container(
      key: badgeKey,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingExtraSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.6),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            icon,
            size: TimelineConstants.badgeIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: TimelineConstants.badgeSpacing),
          Text(
            text,
            style: TextStyle(
              fontSize: LayoutConstants.fontSizeBadgeAction,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }
}
