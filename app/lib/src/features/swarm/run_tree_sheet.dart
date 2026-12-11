import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/swarm_constants.dart';
import 'package:ferrislm_app/src/core/widgets/ui_search_bar.dart';
import 'package:flutter/material.dart';

import '../../core/notifications/modal_gate.dart';
import 'budget_grant_dialog.dart';
import 'collapsible_swarm_transcript_card.dart';
import 'run_node_card.dart';
import 'swarm_models.dart';

export 'run_node_card.dart';

class RunTreeSheet extends StatefulWidget {
  final RunNodeModel rootRun;
  final Function(String runId)? onPause;
  final Function(String runId) onCancel;
  final Function(String runId) onSteer;
  final void Function(String runId, String note)? onSteerWithNote;
  final void Function(RunNodeModel node)? onTakeOver;
  final Function(String runId)? onFocus;
  final void Function(String runId, int additionalTokens)? onGrantBudget;
  final bool showHeader;

  const RunTreeSheet({
    super.key,
    required this.rootRun,
    this.onPause,
    required this.onCancel,
    required this.onSteer,
    this.onSteerWithNote,
    this.onTakeOver,
    this.onFocus,
    this.onGrantBudget,
    this.showHeader = true,
  });

  @override
  State<RunTreeSheet> createState() => _RunTreeSheetState();
}

class _RunTreeSheetState extends State<RunTreeSheet> {
  String _searchQuery = '';

  Future<void> _openBudgetGrantDialog(
    BuildContext context,
    RunNodeModel node,
  ) async {
    final BudgetAction? action = await ModalGate.show<BudgetAction>(
      context: context,
      builder: (_) => BudgetGrantDialog(
        role: node.role,
        partialOutput: node.latestActivitySnippet.isNotEmpty
            ? node.latestActivitySnippet
            : 'Tokens used: ${node.tokensUsed} / ${node.tokenBudget}',
      ),
    );
    if (action == BudgetAction.grantTokens) {
      const int additionalTokens = SwarmConstants.defaultBudgetIncrementTokens;
      widget.onGrantBudget?.call(node.runId, additionalTokens);
    } else if (action == BudgetAction.terminate) {
      widget.onCancel(node.runId);
    }
  }

  List<RunNodeModel> _flattenRuns(RunNodeModel node) {
    final list = <RunNodeModel>[node];
    for (final child in node.children) {
      list.addAll(_flattenRuns(child));
    }
    return list;
  }

  bool _matchesRun(RunNodeModel node, String query) {
    final normalized = query.trim().toLowerCase();
    if (normalized.isEmpty) return true;
    return node.role.toLowerCase().contains(normalized) ||
        node.runId.toLowerCase().contains(normalized) ||
        node.state.label.toLowerCase().contains(normalized) ||
        node.priority.label.toLowerCase().contains(normalized) ||
        node.latestActivitySnippet.toLowerCase().contains(normalized);
  }

  Widget _buildSearchBar(
    BoxConstraints sheetConstraints, {
    required int matchCount,
    required int totalCount,
  }) {
    final String hintText =
        sheetConstraints.maxWidth < SwarmConstants.ultraCompactBreakpoint
            ? SwarmConstants.filterRunsUltraCompactHint
            : (sheetConstraints.maxWidth < SwarmConstants.headerBreakpoint
                ? SwarmConstants.filterRunsCompactHint
                : StringConstants.searchSwarmRunsPlaceholder);
    return UiSearchBar(
      searchFieldKey: const Key(SwarmConstants.runTreeSearchFieldKey),
      clearButtonKey: const Key(SwarmConstants.runTreeSearchClearButtonKey),
      hintText: hintText,
      query: _searchQuery,
      onQueryChanged: (q) => setState(() => _searchQuery = q),
      matchCount: matchCount,
      totalCount: totalCount,
      dense: true,
    );
  }

  Widget _buildRunTreeListView(
    BuildContext context, {
    required bool hasBoundedHeight,
    required bool veryShort,
    required bool showSearchBar,
    required bool hasQuery,
    required Widget searchBarWidget,
    required List<RunNodeModel> allRuns,
    required List<RunNodeModel> matchingRuns,
    required RunNodeModel? exhaustedNode,
    required int totalTokensUsed,
    required double measuredTokensPerSecond,
  }) {
    final theme = Theme.of(context);
    return ListView(
      shrinkWrap: !hasBoundedHeight,
      physics: hasBoundedHeight ? null : const NeverScrollableScrollPhysics(),
      children: [
        if (widget.showHeader && veryShort) ...[
          Text(StudioAndAttachmentStrings.swarmSupervision,
              style: theme.textTheme.titleLarge),
          const SizedBox(height: LayoutConstants.spacingSmall),
        ],
        if (showSearchBar && veryShort) ...[
          searchBarWidget,
          const SizedBox(height: LayoutConstants.spacingMedium),
        ],
        if (exhaustedNode != null) ...[
          BudgetExhaustedBanner(
            key: const Key(SwarmConstants.budgetExhaustedBannerKey),
            onResolve: () => _openBudgetGrantDialog(context, exhaustedNode),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
        ],
        if (hasQuery && matchingRuns.isEmpty)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 24.0),
            child: Center(
              child: Text(
                StringConstants.searchNoMatchingItems,
                style: theme.textTheme.bodyMedium?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
          )
        else ...[
          ...(hasQuery
              ? matchingRuns.map((n) => _buildNode(context, n, 0, flat: true))
              : <Widget>[_buildNode(context, widget.rootRun, 0)]),
          if (allRuns.length > 1 ||
              widget.rootRun.state != RunStateKind.idle ||
              totalTokensUsed > 0) ...[
            const SizedBox(height: LayoutConstants.spacingSmall),
            CollapsibleSwarmTranscriptCard(
              key: const Key(SwarmConstants.collapsibleTranscriptCardKey),
              role: widget.rootRun.role,
              summary: widget.rootRun.latestActivitySnippet,
              artifactRefs: const <String>[],
              totalCostTokens: totalTokensUsed,
              tokensPerSecond: measuredTokensPerSecond,
            ),
          ],
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final allRuns = _flattenRuns(widget.rootRun);
    final matchingRuns = allRuns
        .where((node) => _matchesRun(node, _searchQuery))
        .toList(growable: false);
    final hasQuery = _searchQuery.trim().isNotEmpty;
    final showSearchBar = allRuns.length > 1 || hasQuery;
    final exhaustedNode = allRuns
        .where((n) => n.state == RunStateKind.suspendedBudgetExhausted)
        .firstOrNull;
    final totalTokensUsed = allRuns.fold<int>(
      0,
      (sum, node) => sum + node.tokensUsed,
    );
    final int maxWallClockMs = allRuns.fold<int>(
      0,
      (maxMs, node) => node.wallClockMs > maxMs ? node.wallClockMs : maxMs,
    );
    final double measuredTokensPerSecond =
        maxWallClockMs > 0 ? totalTokensUsed / (maxWallClockMs / 1000.0) : 0.0;

    return Material(
      key: const Key(SwarmConstants.runTreeSheetKey),
      color: Theme.of(context).colorScheme.surface,
      child: Padding(
        padding: const EdgeInsets.all(12.0),
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints sheetConstraints) {
            final bool hasBoundedHeight = sheetConstraints.hasBoundedHeight;
            final bool veryShort = hasBoundedHeight &&
                sheetConstraints.maxHeight <
                    SwarmConstants.shortSheetBreakpoint;
            final Widget searchBarWidget = _buildSearchBar(
              sheetConstraints,
              matchCount: matchingRuns.length,
              totalCount: allRuns.length,
            );
            final Widget listView = _buildRunTreeListView(
              context,
              hasBoundedHeight: hasBoundedHeight,
              veryShort: veryShort,
              showSearchBar: showSearchBar,
              hasQuery: hasQuery,
              searchBarWidget: searchBarWidget,
              allRuns: allRuns,
              matchingRuns: matchingRuns,
              exhaustedNode: exhaustedNode,
              totalTokensUsed: totalTokensUsed,
              measuredTokensPerSecond: measuredTokensPerSecond,
            );
            return Column(
              mainAxisSize:
                  hasBoundedHeight ? MainAxisSize.max : MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                if (widget.showHeader && !veryShort) ...[
                  Text(
                    StudioAndAttachmentStrings.swarmSupervision,
                    style: Theme.of(context).textTheme.titleLarge,
                  ),
                  const SizedBox(height: LayoutConstants.spacingSmall),
                ],
                if (showSearchBar && !veryShort) ...[
                  searchBarWidget,
                  const SizedBox(height: LayoutConstants.spacingMedium),
                ],
                if (hasBoundedHeight)
                  Expanded(child: listView)
                else
                  Flexible(fit: FlexFit.loose, child: listView),
              ],
            );
          },
        ),
      ),
    );
  }

  Widget _buildNode(
    BuildContext context,
    RunNodeModel node,
    int depth, {
    bool flat = false,
  }) {
    return RunNodeCard(
      node: node,
      depth: depth,
      flat: flat,
      onPause: widget.onPause,
      onCancel: widget.onCancel,
      onSteer: widget.onSteer,
      onSteerWithNote: widget.onSteerWithNote,
      onTakeOver: widget.onTakeOver,
      onFocus: widget.onFocus,
      onOpenBudgetDialog: _openBudgetGrantDialog,
      childNodeBuilder: _buildNode,
    );
  }
}
