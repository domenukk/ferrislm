import 'package:flutter/material.dart';

import '../../../core/constants/background_activity_constants.dart';
import '../models/activity_snapshot_model.dart';

/// Row tile rendering an active persistent goal with statement, iteration progress, and verdict.
class ActivityGoalTile extends StatelessWidget {
  final ActivityGoalItem goal;

  const ActivityGoalTile({super.key, required this.goal});

  /// Formats raw backend goal verdict identifiers into human-readable labels.
  static String? formatVerdict(String? rawVerdict) {
    if (rawVerdict == null) return null;
    final String trimmed = rawVerdict.trim();
    if (trimmed.isEmpty) return null;
    return switch (trimmed) {
      'NotYetMet' || 'not_yet_met' => 'In progress',
      'Met' || 'met' => 'Completed',
      _ => trimmed,
    };
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String? formattedVerdict = formatVerdict(goal.lastVerdict);
    return Container(
      key: Key(BackgroundActivityConstants.goalRowKey(goal.goalId)),
      margin: const EdgeInsets.only(top: 6),
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        borderRadius: BorderRadius.circular(
          BackgroundActivityConstants.rowCardRadius,
        ),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(alpha: 0.35),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            goal.statement,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodySmall?.copyWith(
              fontWeight: FontWeight.w700,
            ),
          ),
          const SizedBox(height: 2),
          Text(
            'Iteration ${goal.iteration}/${goal.maxIterations}'
            '${formattedVerdict != null ? " • $formattedVerdict" : ""}',
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }
}
