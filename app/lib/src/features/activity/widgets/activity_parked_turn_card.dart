import 'package:flutter/material.dart';

import '../../../core/constants/background_activity_constants.dart';
import '../models/activity_snapshot_model.dart';

/// Card rendering an active parked turn state waiting on asynchronous background handles
/// with wake policy, pending handles list, and inline unpark action.
class ActivityParkedTurnCard extends StatelessWidget {
  static const String _defaultParkedHandle = 'parked';
  static const String _internalRunPrefix = 'run_';
  static const String _turnParkedTitle =
      BackgroundActivityConstants.waitingTurnTitle;

  final ActivityParkedTurnItem parked;
  final ValueChanged<String> onCancel;

  const ActivityParkedTurnCard({
    super.key,
    required this.parked,
    required this.onCancel,
  });

  static bool _isInternalRunId(String runId) {
    final String trimmed = runId.trim();
    return trimmed.isEmpty ||
        trimmed == _defaultParkedHandle ||
        trimmed.startsWith(_internalRunPrefix);
  }

  /// Human-readable wake policy (`all`, `any`, or the raw policy with spaces).
  static String formatWakePolicy(String wakePolicy) => switch (wakePolicy) {
        'WaitAll' || 'all' || 'all_handles' => 'all',
        'WaitAny' || 'any' || 'any_handle' => 'any',
        _ => wakePolicy.replaceAll('_', ' '),
      };

  /// Handle passed to the cancel callback to unpark [parked].
  static String cancelTargetFor(ActivityParkedTurnItem parked) =>
      parked.runId.isNotEmpty ? parked.runId : _defaultParkedHandle;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String policyLabel = formatWakePolicy(parked.wakePolicy);
    final String titleText = _isInternalRunId(parked.runId)
        ? _turnParkedTitle
        : '$_turnParkedTitle (${parked.runId})';
    final String cancelTarget = cancelTargetFor(parked);

    return Card(
      key: const Key(BackgroundActivityConstants.parkedTurnCardKey),
      color: theme.colorScheme.secondaryContainer,
      margin: EdgeInsets.zero,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
        child: Row(
          children: <Widget>[
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Text(
                    titleText,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.titleSmall?.copyWith(
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 2),
                  Text(
                    'Waiting for $policyLabel: ${parked.pendingHandles.join(", ")}',
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall,
                  ),
                ],
              ),
            ),
            const SizedBox(width: 8),
            TextButton.icon(
              key: const Key(BackgroundActivityConstants.cancelParkedButtonKey),
              style: TextButton.styleFrom(
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 6,
                ),
              ),
              icon: const Icon(Icons.play_disabled_outlined, size: 18),
              label: const Text(BackgroundActivityConstants.unparkLabel),
              onPressed: () => onCancel(cancelTarget),
            ),
          ],
        ),
      ),
    );
  }
}
