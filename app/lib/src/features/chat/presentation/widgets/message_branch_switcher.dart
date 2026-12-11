import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';

/// Interactive branch switcher pill for browsing, comparing, and synthesizing alternate chat turns.
class MessageBranchSwitcher extends StatelessWidget {
  final int currentBranchIndex;
  final int totalBranches;
  final ValueChanged<int>? onSwitchBranch;
  final VoidCallback? onCompareBranches;
  final VoidCallback? onSynthesizeBranches;

  const MessageBranchSwitcher({
    super.key,
    required this.currentBranchIndex,
    required this.totalBranches,
    this.onSwitchBranch,
    this.onCompareBranches,
    this.onSynthesizeBranches,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int count = totalBranches;
    final int current = currentBranchIndex;

    return Container(
      margin: const EdgeInsets.only(right: LayoutConstants.spacingTiny),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.5),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          IconButton(
            key: const Key('message_branch_prev_button'),
            icon: const Icon(
              Icons.chevron_left,
              size: LayoutConstants.iconSizeSmall,
            ),
            padding: const EdgeInsets.all(2.0),
            visualDensity: VisualDensity.compact,
            constraints: const BoxConstraints(
              minWidth: 24.0,
              minHeight: 24.0,
            ),
            tooltip: StringConstants.previousBranch,
            onPressed:
                current > 0 ? () => onSwitchBranch?.call(current - 1) : null,
          ),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 2.0),
            child: Text(
              '${current + 1}/$count',
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontWeight: FontWeight.bold,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
          IconButton(
            key: const Key('message_branch_next_button'),
            icon: const Icon(
              Icons.chevron_right,
              size: LayoutConstants.iconSizeSmall,
            ),
            padding: const EdgeInsets.all(2.0),
            visualDensity: VisualDensity.compact,
            constraints: const BoxConstraints(
              minWidth: 24.0,
              minHeight: 24.0,
            ),
            tooltip: StringConstants.nextBranch,
            onPressed: current < count - 1
                ? () => onSwitchBranch?.call(current + 1)
                : null,
          ),
          if (count > 1 &&
              (onCompareBranches != null || onSynthesizeBranches != null))
            ..._buildCompareAndSynthesizeActions(theme),
        ],
      ),
    );
  }

  List<Widget> _buildCompareAndSynthesizeActions(ThemeData theme) {
    return <Widget>[
      Container(
        width: 1.0,
        height: 14.0,
        margin: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingTiny,
        ),
        color: theme.colorScheme.outlineVariant.withValues(
          alpha: ThemeConstants.borderOpacitySubtle,
        ),
      ),
      if (onCompareBranches != null)
        IconButton(
          key: const Key('message_branch_compare_button'),
          icon: const Icon(
            Icons.difference_outlined,
            size: LayoutConstants.iconSizeSmall,
          ),
          padding: const EdgeInsets.all(2.0),
          visualDensity: VisualDensity.compact,
          constraints: const BoxConstraints(
            minWidth: 24.0,
            minHeight: 24.0,
          ),
          tooltip: StringConstants.compareParallelTurns,
          onPressed: onCompareBranches,
        ),
      if (onSynthesizeBranches != null)
        IconButton(
          key: const Key('message_branch_synthesize_button'),
          icon: const Icon(
            Icons.auto_awesome_outlined,
            size: LayoutConstants.iconSizeSmall,
          ),
          padding: const EdgeInsets.all(2.0),
          visualDensity: VisualDensity.compact,
          constraints: const BoxConstraints(
            minWidth: 24.0,
            minHeight: 24.0,
          ),
          tooltip: StringConstants.synthesizeBranches,
          onPressed: onSynthesizeBranches,
        ),
    ];
  }
}
