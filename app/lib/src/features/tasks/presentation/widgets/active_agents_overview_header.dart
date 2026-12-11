import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/scheduled_tasks_constants.dart';
import '../../../../core/widgets/flm_nav_icon.dart';

/// Header for [ActiveAgentsOverviewCard] displaying dynamic status, lead runs,
/// subagents count, or the tiny router complexity routing message.
class ActiveAgentsOverviewHeader extends StatelessWidget {
  final bool isGenerating;
  final String swarmDisplayLabel;
  final int leadRunsCount;
  final int totalSubagents;
  final String tinyRouterModel;
  final VoidCallback? onOpenActivity;

  const ActiveAgentsOverviewHeader({
    super.key,
    required this.isGenerating,
    required this.swarmDisplayLabel,
    required this.leadRunsCount,
    required this.totalSubagents,
    required this.tinyRouterModel,
    this.onOpenActivity,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colors = theme.colorScheme;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Row(
          children: <Widget>[
            FlmNavIcon(
              glyph: FlmNavGlyph.agents,
              fallbackIcon: isGenerating
                  ? Icons.smart_toy_rounded
                  : Icons.alt_route_rounded,
              isSelected: isGenerating,
              size: LayoutConstants.iconSizeMedium,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                isGenerating
                    ? ScheduledTasksConstants.activeAgentsTitle(
                        swarmDisplayLabel,
                      )
                    : ScheduledTasksConstants.autoTriageRouterTitle,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: 2.0),
        Text(
          isGenerating
              ? ScheduledTasksConstants.activeRunsSummary(
                  leadRunsCount: leadRunsCount,
                  totalSubagents: totalSubagents,
                )
              : ScheduledTasksConstants.activeAgentsIdleSubtitle,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.bodySmall?.copyWith(
            color: colors.onSurfaceVariant,
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        ),
      ],
    );
  }
}
