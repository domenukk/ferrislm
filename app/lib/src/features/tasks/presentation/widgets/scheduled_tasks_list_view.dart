import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/scheduled_tasks_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/widgets/ui_search_bar.dart';
import '../../../terminal/terminal_pane.dart';
import '../active_agents_overview_card.dart';
import '../scheduled_task_tile.dart';
import 'scheduled_tasks_activity_snapshot.dart';
import 'scheduled_tasks_status_cards.dart';

/// Scrollable list view rendering the search bar, scheduled task tiles,
/// empty state card, and active agents overview card.
class ScheduledTasksListView extends StatelessWidget {
  final List<ScheduledScriptTask> tasks;
  final String searchQuery;
  final ValueChanged<String> onSearchQueryChanged;
  final VoidCallback onScheduleTask;
  final VoidCallback? onManualSchedule;
  final VoidCallback onOpenActivity;
  final ValueChanged<TerminalEngineKind> onOpenTerminal;

  const ScheduledTasksListView({
    super.key,
    required this.tasks,
    required this.searchQuery,
    required this.onSearchQueryChanged,
    required this.onScheduleTask,
    this.onManualSchedule,
    required this.onOpenActivity,
    required this.onOpenTerminal,
  });

  List<Widget> _buildNonEmptyTasksSection(
    BuildContext context,
    List<ScheduledScriptTask> filtered,
  ) {
    final theme = Theme.of(context);
    return <Widget>[
      Padding(
        padding: const EdgeInsets.fromLTRB(
          LayoutConstants.spacingMedium,
          LayoutConstants.spacingSmall,
          LayoutConstants.spacingMedium,
          0,
        ),
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final bool isCompact = constraints.maxWidth <
                ScheduledTasksConstants.compactSearchBreakpoint;
            return Row(
              children: <Widget>[
                Expanded(
                  child: UiSearchBar(
                    searchFieldKey: const Key(
                      ScheduledTasksConstants.tasksSearchFieldKey,
                    ),
                    clearButtonKey: const Key(
                      ScheduledTasksConstants.tasksSearchClearButtonKey,
                    ),
                    hintText: isCompact
                        ? ScheduledTasksConstants.compactSearchTasksPlaceholder
                        : StringConstants.searchScheduledTasksPlaceholder,
                    query: searchQuery,
                    onQueryChanged: onSearchQueryChanged,
                    matchCount: filtered.length,
                    totalCount: tasks.length,
                  ),
                ),
                if (onManualSchedule != null) ...<Widget>[
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  TextButton.icon(
                    key: const Key(
                      ScheduledTasksConstants.tasksManualAddButtonKey,
                    ),
                    style: TextButton.styleFrom(
                      visualDensity: VisualDensity.compact,
                      foregroundColor: theme.colorScheme.onSurfaceVariant,
                    ),
                    icon: const Icon(
                      Icons.add_rounded,
                      size: ScheduledTasksConstants.actionIconSize,
                    ),
                    label: Text(
                      isCompact
                          ? ScheduledTasksConstants.manualScheduleAction
                              .split(' ')
                              .first
                          : ScheduledTasksConstants.manualScheduleAction,
                    ),
                    onPressed: onManualSchedule,
                  ),
                ],
              ],
            );
          },
        ),
      ),
      if (filtered.isEmpty)
        Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
          child: Center(
            child: Text(
              StringConstants.searchNoMatchingItems,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        )
      else
        Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          child: Column(
            children: <Widget>[
              for (int i = 0; i < filtered.length; i++) ...<Widget>[
                if (i > 0) const SizedBox(height: LayoutConstants.spacingSmall),
                ScheduledTaskTile(
                  key: ValueKey<String>('tile_${filtered[i].taskId}'),
                  task: filtered[i],
                ),
              ],
            ],
          ),
        ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final filtered = tasks
        .where((task) =>
            ScheduledTasksActivityBridge.matchesTask(task, searchQuery))
        .toList(growable: false);

    return ListView(
      key: const Key(ScheduledTasksConstants.tasksListKey),
      cacheExtent: ScheduledTasksConstants.listCacheExtent,
      padding: const EdgeInsets.only(bottom: LayoutConstants.spacingLarge * 3),
      children: <Widget>[
        Padding(
          padding: const EdgeInsets.fromLTRB(
            LayoutConstants.spacingMedium,
            LayoutConstants.spacingSmall,
            LayoutConstants.spacingMedium,
            0,
          ),
          child: ActiveAgentsOverviewCard(
            key: const Key(ScheduledTasksConstants.tasksOverviewCardKey),
            onOpenActivity: onOpenActivity,
            onOpenTerminal: onOpenTerminal,
          ),
        ),
        if (tasks.isNotEmpty) ..._buildNonEmptyTasksSection(context, filtered),
        if (tasks.isEmpty)
          Padding(
            padding: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
            child: EmptyTasksCard(
              key: const Key(ScheduledTasksConstants.tasksEmptyKey),
              onScheduleTask: onScheduleTask,
              onManualSchedule: onManualSchedule,
            ),
          ),
      ],
    );
  }
}
