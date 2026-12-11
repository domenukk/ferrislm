import 'dart:async';

import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/formatting_utils.dart';
import '../../models/tool_execution.dart';
import '../../models/tool_lifecycle.dart';

/// Renders the lifecycle status indicator for a [ToolExecution].
///
/// Handles queued, running (with progress spinner and live tabular elapsed seconds
/// when [ToolExecution.timestamp] is present), pendingAsync (with dedicated badge),
/// completed (with execution duration), and failed states.
class ToolStatusBadge extends StatefulWidget {
  final ToolExecution tool;

  const ToolStatusBadge({
    super.key,
    required this.tool,
  });

  @override
  State<ToolStatusBadge> createState() => _ToolStatusBadgeState();
}

class _ToolStatusBadgeState extends State<ToolStatusBadge> {
  Timer? _elapsedTimer;

  @override
  void initState() {
    super.initState();
    _syncElapsedTimer();
  }

  @override
  void didUpdateWidget(covariant ToolStatusBadge oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.tool.lifecycle != widget.tool.lifecycle ||
        oldWidget.tool.timestamp != widget.tool.timestamp) {
      _syncElapsedTimer();
    }
  }

  void _syncElapsedTimer() {
    _elapsedTimer?.cancel();
    _elapsedTimer = null;
    if (widget.tool.lifecycle == ToolLifecycleState.running &&
        widget.tool.timestamp != null) {
      _elapsedTimer = Timer.periodic(const Duration(seconds: 1), (_) {
        if (mounted) {
          setState(() {});
        }
      });
    }
  }

  @override
  void dispose() {
    _elapsedTimer?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ToolExecution tool = widget.tool;
    switch (tool.lifecycle) {
      case ToolLifecycleState.queued:
        return Text(
          StringConstants.toolStatusQueued,
          style: theme.textTheme.labelSmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        );
      case ToolLifecycleState.running:
        final DateTime? startedAt = tool.timestamp;
        final int elapsedSecs = startedAt != null
            ? DateTime.now().difference(startedAt).inSeconds
            : 0;
        return Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            const SizedBox(
              width: LayoutConstants.spacingMedium,
              height: LayoutConstants.spacingMedium,
              child: CircularProgressIndicator(strokeWidth: 2.0),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            Text(
              StringConstants.toolStatusRunning,
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.primary,
              ),
            ),
            if (elapsedSecs >= 1) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingTiny),
              Text(
                '${elapsedSecs}s',
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ],
          ],
        );
      case ToolLifecycleState.pendingAsync:
        final String badgeLabel = tool.asyncTaskId != null &&
                tool.asyncTaskId!.isNotEmpty
            ? '${StringConstants.toolStatusPendingAsync} · ${tool.asyncTaskId}'
            : StringConstants.toolStatusPendingAsync;
        return Container(
          key: Key(
            '${ComposerAndCardActionConstants.toolCardPendingAsyncBadgePrefix}${tool.id}',
          ),
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.spacingMicro,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.tertiaryContainer.withValues(
              alpha: ThemeConstants.pillActiveAlpha,
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                Icons.schedule_send_rounded,
                size: LayoutConstants.iconSizeSmall,
                color: theme.colorScheme.onTertiaryContainer,
              ),
              const SizedBox(width: LayoutConstants.spacingTiny),
              Flexible(
                child: Text(
                  badgeLabel,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onTertiaryContainer,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
            ],
          ),
        );
      case ToolLifecycleState.done:
        if (tool.isError) {
          return Text(
            StringConstants.toolStatusFailed,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.error,
              fontWeight: FontWeight.w600,
            ),
          );
        }
        final durationStr = tool.duration != null
            ? FormattingUtils.formatDuration(tool.duration!)
            : '';
        return Text(
          durationStr.isNotEmpty ? durationStr : StringConstants.toolStatusDone,
          style: theme.textTheme.labelSmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
            fontWeight: FontWeight.w500,
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        );
      case ToolLifecycleState.failed:
        return Text(
          StringConstants.toolStatusFailed,
          style: theme.textTheme.labelSmall?.copyWith(
            color: theme.colorScheme.error,
          ),
        );
    }
  }
}
