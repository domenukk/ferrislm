import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import 'hub_explorer_filter_bar.dart';

/// Loading, empty, and error feedback views for [HubExplorerPanel] (`L98.D.1`).
class HubExplorerStatusViews {
  const HubExplorerStatusViews._();

  static const String _kDefaultEmptyMessage =
      'No Hugging Face models matched this size bucket and filter.';
  static const String _kResetTaskFilterAction = 'Show all tasks';
  static const Key clearTaskFilterButtonKey =
      Key('hub_explorer_clear_task_filter');

  /// Subtle top linear progress bar when background search is active and items already exist.
  static Widget buildSearchingProgress() {
    return const Padding(
      padding: EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
      child: LinearProgressIndicator(minHeight: 2.0),
    );
  }

  /// Full-panel circular loading spinner when searching from an empty state.
  static Widget buildLoadingView() {
    return const Padding(
      key: Key('hub_explorer_loading'),
      padding: EdgeInsets.all(LayoutConstants.spacingLarge),
      child: Center(child: CircularProgressIndicator()),
    );
  }

  /// Informative error card with retry button when search request fails.
  static Widget buildErrorView(
    ThemeData theme, {
    required String errorMessage,
    required VoidCallback onRetry,
  }) {
    return Container(
      key: const Key('hub_explorer_error'),
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.errorContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.error_outline,
            color: theme.colorScheme.onErrorContainer,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              errorMessage,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onErrorContainer,
              ),
            ),
          ),
          TextButton(
            onPressed: onRetry,
            child: const Text('Retry'),
          ),
        ],
      ),
    );
  }

  /// Clean empty state message when no models match the current size bucket,
  /// search query, or client-side task filter.
  static Widget buildEmptyView(
    ThemeData theme, {
    HubTaskModalityFilter activeTaskFilter = HubTaskModalityFilter.all,
    int unfilteredCount = 0,
    VoidCallback? onResetTaskFilter,
  }) {
    final bool filteredOutByTask =
        activeTaskFilter != HubTaskModalityFilter.all && unfilteredCount > 0;
    final String message = filteredOutByTask
        ? 'No loaded models match "${activeTaskFilter.label}" ($unfilteredCount hidden by task filter).'
        : _kDefaultEmptyMessage;

    return Padding(
      key: const Key('hub_explorer_empty'),
      padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
      child: Center(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              message,
              textAlign: TextAlign.center,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
            if (filteredOutByTask && onResetTaskFilter != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              TextButton(
                key: clearTaskFilterButtonKey,
                onPressed: onResetTaskFilter,
                child: const Text(_kResetTaskFilterAction),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
