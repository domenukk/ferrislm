import 'package:flutter/material.dart';

import '../../core/constants/layout_constants.dart';
import '../../core/constants/string_constants.dart';
import '../../core/constants/theme_constants.dart';
import '../../core/constants/timeline_constants.dart';
import '../../core/notifications/modal_gate.dart';
import 'timeline_models.dart';
import 'branch_graph_view.dart';
import 'rewind_confirm_dialog.dart';

class TimelineSheet extends StatefulWidget {
  final TurnTimelineNode rootNode;
  final String currentTurnId;
  final bool isAnonymousMode;
  final RewindPreviewState rewindPreviewState;
  final RewindPlan Function(TurnTimelineNode node)? rewindPlanBuilder;
  final ValueChanged<TurnTimelineNode>? onNodeTap;
  final ValueChanged<RewindPlan>? onRewindPlanConfirmed;
  final void Function(TurnTimelineNode node, RewindPlan plan)?
      onNodeRewindConfirmed;
  final String? conversationId;

  const TimelineSheet({
    super.key,
    required this.rootNode,
    required this.currentTurnId,
    this.isAnonymousMode = false,
    required this.rewindPreviewState,
    this.rewindPlanBuilder,
    this.onNodeTap,
    this.onRewindPlanConfirmed,
    this.onNodeRewindConfirmed,
    this.conversationId,
  });

  @override
  State<TimelineSheet> createState() => _TimelineSheetState();
}

class _TimelineSheetState extends State<TimelineSheet> {
  bool _compareMode = false;
  TurnTimelineNode? _comparedNode;

  void _toggleCompareMode() {
    setState(() {
      _compareMode = !_compareMode;
      if (_compareMode) {
        final List<TurnTimelineNode> all = widget.rootNode.flatten();
        _comparedNode = all
            .where((TurnTimelineNode n) => n.turnId != widget.currentTurnId)
            .firstOrNull;
      } else {
        _comparedNode = null;
      }
    });
  }

  void _handleNodeTap(TurnTimelineNode node) {
    if (_compareMode && node.turnId != widget.currentTurnId) {
      setState(() => _comparedNode = node);
      return;
    }
    widget.onNodeTap?.call(node);
  }

  Future<void> _handleNodeLongPress(TurnTimelineNode node) async {
    final RewindPlan? plan =
        widget.rewindPlanBuilder?.call(node) ?? widget.rewindPreviewState.plan;
    if (plan == null) return;

    final BuildContext navContext = Navigator.of(context).context;
    final ValueChanged<RewindPlan>? onPlanConfirmed =
        widget.onRewindPlanConfirmed;
    final void Function(TurnTimelineNode, RewindPlan)? onNodeConfirmed =
        widget.onNodeRewindConfirmed;
    final String convId =
        widget.conversationId ?? TimelineConstants.defaultConversationId;
    final bool isGatedModal =
        ModalGate.activeModalCount > 0 && Navigator.of(context).canPop();

    final Future<RewindMode?> dialogFuture = ModalGate.show<RewindMode>(
      context: navContext,
      builder: (context) => RewindConfirmDialog(
        plan: plan,
        conversationId: convId,
        branchId: node.branchId,
        turnId: node.turnId,
      ),
    );
    if (isGatedModal) {
      Navigator.of(context).pop();
    }
    final RewindMode? result = await dialogFuture;

    if (result != null && (mounted || isGatedModal)) {
      final RewindPlan confirmedPlan = plan.copyWith(mode: result);
      onPlanConfirmed?.call(confirmedPlan);
      onNodeConfirmed?.call(node, confirmedPlan);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final List<TurnTimelineNode> allNodes = widget.rootNode.flatten();
    final TurnTimelineNode baseNode = allNodes
            .where((TurnTimelineNode n) => n.turnId == widget.currentTurnId)
            .firstOrNull ??
        widget.rootNode;

    return Material(
      key: const Key(TimelineConstants.timelineSheetKey),
      color: theme.colorScheme.surfaceContainer,
      borderRadius: const BorderRadius.vertical(
        top: Radius.circular(LayoutConstants.radiusLarge),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          if (widget.isAnonymousMode) _buildAnonymousBanner(theme),
          _buildHeaderRow(theme),
          if (_compareMode)
            _buildCompareSummarySection(theme, baseNode, _comparedNode),
          Expanded(
            child: SingleChildScrollView(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
              ),
              child: BranchGraphView(
                rootNode: widget.rootNode,
                activeTurnId: widget.currentTurnId,
                compareMode: _compareMode,
                comparedTurnId: _comparedNode?.turnId,
                onNodeTap: _handleNodeTap,
                onNodeLongPress: _handleNodeLongPress,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildAnonymousBanner(ThemeData theme) {
    return Container(
      key: const Key(TimelineConstants.timelineAnonymousWarningKey),
      color: theme.colorScheme.errorContainer.withValues(alpha: 0.2),
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.warning_amber_rounded,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.error,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              StringConstants.anonymousModeTimelineWarning,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.error,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildHeaderRow(ThemeData theme) {
    return Padding(
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Expanded(
            child: Text(
              StringConstants.timelineTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
                color: theme.colorScheme.onSurface,
              ),
            ),
          ),
          OutlinedButton.icon(
            key: const Key(TimelineConstants.timelineCompareButtonKey),
            style: OutlinedButton.styleFrom(
              foregroundColor: theme.colorScheme.onSurface,
              side: BorderSide(
                color: theme.colorScheme.outlineVariant.withValues(
                  alpha: ThemeConstants.borderOpacitySubtle,
                ),
              ),
              visualDensity: VisualDensity.compact,
            ),
            onPressed: _toggleCompareMode,
            icon: Icon(
              _compareMode ? Icons.close_rounded : Icons.compare_arrows_rounded,
              size: 16.0,
            ),
            label: Text(
              _compareMode
                  ? StringConstants.exitCompare
                  : StringConstants.compareBranches,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildCompareSummarySection(
    ThemeData theme,
    TurnTimelineNode baseNode,
    TurnTimelineNode? comparedNode,
  ) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingTiny,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Text(
            StringConstants.compareModeDescription,
            style: theme.textTheme.bodySmall?.copyWith(
              fontStyle: FontStyle.italic,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          if (comparedNode != null) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            Container(
              key: const Key(TimelineConstants.timelineCompareSummaryKey),
              padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
              decoration: BoxDecoration(
                color: ThemeConstants.budgetAmberColor.withValues(alpha: 0.12),
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
                border: Border.all(
                  color: ThemeConstants.budgetAmberColor.withValues(alpha: 0.4),
                ),
              ),
              child: Text(
                TimelineConstants.formatCompareBanner(
                  baseTurnId: baseNode.turnId,
                  baseBranchId: baseNode.branchId,
                  baseTokenCost: baseNode.tokenCostBadge,
                  comparedTurnId: comparedNode.turnId,
                  comparedBranchId: comparedNode.branchId,
                  comparedTokenCost: comparedNode.tokenCostBadge,
                  comparedFilesCount: comparedNode.touchedFilesCountBadge,
                ),
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onSurface,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }
}
