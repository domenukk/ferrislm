import 'package:flutter/material.dart';

import '../../../core/constants/background_activity_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/activity_snapshot_model.dart';

/// Row tile rendering an armed or paused scheduled background timer with description,
/// prompt preview, status badge, toggle enable/pause button, and unregister button.
class ActivityTimerTile extends StatelessWidget {
  final ActivityTimerItem timer;
  final ValueChanged<String> onUnregister;
  final ToggleTimerEnabledCallback? onToggleEnabled;

  const ActivityTimerTile({
    super.key,
    required this.timer,
    required this.onUnregister,
    this.onToggleEnabled,
  });

  String _deduplicatedPromptSubtitle() {
    final String raw = timer.prompt.trim();
    if (raw.isEmpty || raw == timer.description.trim()) {
      return '';
    }
    final String? spec = timer.scheduleSpec?.trim();
    if (spec != null && spec.isNotEmpty) {
      final String dotSuffix = ' · $spec';
      if (raw.endsWith(dotSuffix)) {
        return raw.substring(0, raw.length - dotSuffix.length).trim();
      }
      if (raw == spec) {
        return '';
      }
    }
    return raw;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String subtitle = _deduplicatedPromptSubtitle();
    return Container(
      key: Key(BackgroundActivityConstants.timerRowKey(timer.timerId)),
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
      child: Row(
        children: <Widget>[
          Icon(
            timer.enabled
                ? Icons.event_repeat_rounded
                : Icons.pause_circle_outline_rounded,
            size: BackgroundActivityConstants.iconSizeSmall,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: 8),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                _buildHeaderWrap(theme),
                if (subtitle.isNotEmpty) ...<Widget>[
                  const SizedBox(height: 2),
                  Text(
                    subtitle,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ],
            ),
          ),
          if (onToggleEnabled != null) ...<Widget>[
            _buildToggleButton(),
            const SizedBox(width: 4),
          ],
          _buildUnregisterButton(),
        ],
      ),
    );
  }

  Widget _buildHeaderWrap(ThemeData theme) {
    final String? spec = timer.scheduleSpec;
    return Wrap(
      spacing: 6,
      runSpacing: 2,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        Text(
          timer.description.isNotEmpty ? timer.description : timer.timerId,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.bodySmall?.copyWith(
            fontWeight: FontWeight.w700,
          ),
        ),
        if (spec != null && spec.isNotEmpty)
          Container(
            key: Key(BackgroundActivityConstants.timerSpecKey(timer.timerId)),
            padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 1),
            decoration: BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest,
              borderRadius: BorderRadius.circular(4),
            ),
            child: Text(
              spec,
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: BackgroundActivityConstants.badgeFontSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        _buildStatusBadge(theme),
      ],
    );
  }

  Widget _buildStatusBadge(ThemeData theme) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 1),
      decoration: BoxDecoration(
        color: (timer.enabled
                ? BackgroundActivityConstants.timerScheduledColor
                : theme.colorScheme.outline)
            .withValues(alpha: 0.14),
        borderRadius: BorderRadius.circular(999),
      ),
      child: Text(
        timer.enabled
            ? BackgroundActivityConstants.scheduledBadgeLabel
            : BackgroundActivityConstants.pausedBadgeLabel,
        style: theme.textTheme.labelSmall?.copyWith(
          fontSize: BackgroundActivityConstants.badgeFontSize,
          color: timer.enabled
              ? BackgroundActivityConstants.timerScheduledColor
              : theme.colorScheme.onSurfaceVariant,
          fontWeight: FontWeight.w700,
        ),
      ),
    );
  }

  Widget _buildToggleButton() {
    return IconButton(
      key: Key(BackgroundActivityConstants.toggleTimerKey(timer.timerId)),
      tooltip: timer.enabled
          ? BackgroundActivityConstants.pauseTimerTooltip
          : BackgroundActivityConstants.resumeTimerTooltip,
      style: IconButton.styleFrom(
        minimumSize: const Size(
          BackgroundActivityConstants.actionTouchTargetSize,
          BackgroundActivityConstants.actionTouchTargetSize,
        ),
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: const EdgeInsets.all(3.0),
      ),
      icon: Icon(
        timer.enabled ? Icons.pause_circle_outline : Icons.play_circle_outline,
        size: BackgroundActivityConstants.iconSizeAction,
      ),
      onPressed: () => onToggleEnabled!(timer.timerId, !timer.enabled),
    );
  }

  Widget _buildUnregisterButton() {
    return IconButton(
      key: Key(BackgroundActivityConstants.cancelHandleKey(timer.timerId)),
      tooltip: BackgroundActivityConstants.unregisterTimerTooltip,
      style: IconButton.styleFrom(
        minimumSize: const Size(
          BackgroundActivityConstants.actionTouchTargetSize,
          BackgroundActivityConstants.actionTouchTargetSize,
        ),
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: const EdgeInsets.all(3.0),
      ),
      icon: const Icon(
        Icons.alarm_off_outlined,
        size: BackgroundActivityConstants.iconSizeAction,
      ),
      onPressed: () => onUnregister(timer.timerId),
    );
  }
}
