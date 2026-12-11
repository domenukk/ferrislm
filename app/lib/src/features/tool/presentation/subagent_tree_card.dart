import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../activity/widgets/activity_subagent_tile.dart';
import '../../composer/models/composer_drop_payload.dart';
import '../models/tool_visualization.dart';

/// Child node entry rendered inside [`SubagentTreeCard`] (`L46.4`).
@immutable
class SubagentTreeNodeItem {
  const SubagentTreeNodeItem({
    required this.subagentId,
    required this.role,
    required this.statusBadge,
    required this.tokensPerSec,
    this.modelTier,
    this.stepLogs = const <String>[],
    this.canStop = true,
  });

  factory SubagentTreeNodeItem.fromNode(SubagentTreeNode node) =>
      SubagentTreeNodeItem(
        subagentId: node.subagentId,
        role: node.role,
        statusBadge: node.status,
        tokensPerSec: node.tokensPerSec,
        modelTier: node.modelTier,
        stepLogs: node.stepLogs,
        canStop: node.canStop,
      );

  final String subagentId;
  final String role;
  final String statusBadge;
  final double tokensPerSec;
  final String? modelTier;
  final List<String> stepLogs;
  final bool canStop;

  /// Canonical `@handle` derived from [role] or [subagentId].
  String get effectiveHandle {
    final String slug = role
        .trim()
        .toLowerCase()
        .replaceAll(RegExp(r'[^a-z0-9]+'), '-')
        .replaceAll(RegExp(r'^-+|-+$'), '');
    if (slug.isNotEmpty) {
      return '@$slug';
    }
    final String cleanId = subagentId.trim();
    return cleanId.isEmpty ? '@worker' : '@$cleanId';
  }
}

/// Subagent tree visualization card with status badges, tok/s, and per-subagent `[Stop]` button (`L46.4`).
class SubagentTreeCard extends StatelessWidget {
  const SubagentTreeCard({
    required this.parentRunId,
    required this.nodes,
    this.onStopSubagent,
    super.key,
  });

  factory SubagentTreeCard.fromVisualization(
    SubagentTreeVisualization tree, {
    Key? key,
    void Function(String subagentId)? onStopSubagent,
  }) =>
      SubagentTreeCard(
        key: key,
        parentRunId: tree.parentRunId,
        nodes: tree.nodes
            .map(SubagentTreeNodeItem.fromNode)
            .toList(growable: false),
        onStopSubagent: onStopSubagent,
      );

  final String parentRunId;
  final List<SubagentTreeNodeItem> nodes;
  final void Function(String subagentId)? onStopSubagent;

  static Color _statusColor(ThemeData theme, String status) {
    final String normalized = status.trim().toLowerCase();
    return switch (normalized) {
      'completed' ||
      'done' ||
      'ok' ||
      'success' =>
        ThemeConstants.budgetGreenColor,
      'failed' ||
      'error' ||
      'err' ||
      'stopped' ||
      'cancelled' =>
        theme.colorScheme.error,
      'running' || 'active' || 'in_progress' => theme.colorScheme.primary,
      _ when normalized.contains('complete') || normalized.contains('done') =>
        ThemeConstants.budgetGreenColor,
      _
          when normalized.contains('fail') ||
              normalized.contains('err') ||
              normalized.contains('stop') =>
        theme.colorScheme.error,
      _ when normalized.contains('run') || normalized.contains('active') =>
        theme.colorScheme.primary,
      _ => theme.colorScheme.onSurfaceVariant,
    };
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final void Function(String subagentId)? stopHandler = onStopSubagent;
    return Card(
      margin:
          const EdgeInsets.symmetric(vertical: LayoutConstants.spacingSmall),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            _buildHeader(theme),
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (final SubagentTreeNodeItem node in nodes)
              _buildNodeTile(context, theme, node, stopHandler),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth < 420.0;
        final Widget titleRow = Row(
          children: <Widget>[
            Icon(
              Icons.account_tree_outlined,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            Expanded(
              child: Text(
                StringConstants.subagentTreeTitle,
                style: theme.textTheme.titleSmall
                    ?.copyWith(fontWeight: FontWeight.w600),
              ),
            ),
            if (!isCompact && parentRunId.isNotEmpty)
              Text(
                parentRunId,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                ),
              ),
          ],
        );
        if (isCompact && parentRunId.isNotEmpty) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              titleRow,
              const SizedBox(height: 2.0),
              Text(
                parentRunId,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                ),
              ),
            ],
          );
        }
        return titleRow;
      },
    );
  }

  Widget _buildNodeTile(
    BuildContext context,
    ThemeData theme,
    SubagentTreeNodeItem node,
    void Function(String subagentId)? stopHandler,
  ) {
    final Color badgeColor = _statusColor(theme, node.statusBadge);
    final String tierPrefix =
        node.modelTier == null ? '' : '${node.modelTier} · ';
    final String metricLabel =
        '$tierPrefix${node.tokensPerSec.toStringAsFixed(1)} ${StringConstants.tokensPerSecUnit}';
    final Widget tileContent = InkWell(
      borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      onTap: () => SubagentInspectionDialog.show(
        context,
        subagentId: node.subagentId,
        handle: node.effectiveHandle,
        role: node.role,
        modelId: node.modelTier ?? '',
        statusLabel: node.statusBadge,
        stepLogs: node.stepLogs,
      ),
      child: Padding(
        padding:
            const EdgeInsets.symmetric(vertical: LayoutConstants.spacingTiny),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Container(
                  width: 26.0,
                  height: 26.0,
                  decoration: BoxDecoration(
                    color: badgeColor.withValues(alpha: 0.14),
                    borderRadius:
                        BorderRadius.circular(LayoutConstants.radiusSmall),
                  ),
                  child: Icon(
                    Icons.smart_toy_outlined,
                    size: 14.0,
                    color: badgeColor,
                  ),
                ),
                const SizedBox(width: 10.0),
                Expanded(
                  child: Wrap(
                    spacing: LayoutConstants.spacingTiny + 2,
                    runSpacing: 4.0,
                    crossAxisAlignment: WrapCrossAlignment.center,
                    children: <Widget>[
                      Text(
                        node.role,
                        style: theme.textTheme.bodyMedium
                            ?.copyWith(fontWeight: FontWeight.w600),
                      ),
                      Container(
                        padding: const EdgeInsets.symmetric(
                          horizontal: 6.0,
                          vertical: 1.5,
                        ),
                        decoration: BoxDecoration(
                          color: badgeColor.withValues(alpha: 0.14),
                          borderRadius:
                              BorderRadius.circular(LayoutConstants.radiusPill),
                        ),
                        child: Text(
                          node.statusBadge,
                          style: theme.textTheme.labelSmall?.copyWith(
                            color: badgeColor,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                      ),
                      Text(
                        metricLabel,
                        style: theme.textTheme.labelSmall?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                          fontFeatures: const <FontFeature>[
                            FontFeature.tabularFigures(),
                          ],
                        ),
                      ),
                    ],
                  ),
                ),
                if (node.canStop && stopHandler != null) ...<Widget>[
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  OutlinedButton(
                    style: OutlinedButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      minimumSize: const Size(0.0, 26.0),
                      padding: const EdgeInsets.symmetric(
                        horizontal: 10.0,
                        vertical: 2.0,
                      ),
                    ),
                    onPressed: () => stopHandler(node.subagentId),
                    child: const Text(StringConstants.subagentStopButton),
                  ),
                ],
              ],
            ),
            if (node.stepLogs.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(left: 36.0, top: 4.0),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    for (final String log in node.stepLogs)
                      Text(
                        log.replaceAll(' -> ', ' · '),
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                        ),
                      ),
                  ],
                ),
              ),
          ],
        ),
      ),
    );

    return Draggable<SubagentDropPayload>(
      data: SubagentDropPayload(
        subagentId: node.subagentId,
        handle: node.effectiveHandle,
        role: node.role,
        status: node.statusBadge,
        modelId: node.modelTier,
        snippet: node.stepLogs.isNotEmpty ? node.stepLogs.join(' · ') : null,
      ),
      feedback: buildSubagentDragFeedbackPill(theme, node.effectiveHandle),
      childWhenDragging: Opacity(opacity: 0.45, child: tileContent),
      child: tileContent,
    );
  }
}
