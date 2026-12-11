import 'package:flutter/material.dart';

import '../../../core/constants/background_activity_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../composer/models/composer_drop_payload.dart';
import '../models/activity_snapshot_model.dart';

/// Builds a compact floating drag feedback pill for a subagent (`Icons.smart_toy_outlined` + `@handle`).
Widget buildSubagentDragFeedbackPill(ThemeData theme, String handle) {
  final String normalizedHandle =
      handle.trim().startsWith('@') ? handle.trim() : '@${handle.trim()}';
  return Material(
    elevation: 6.0,
    color: Colors.transparent,
    child: Container(
      padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(999.0),
        border: Border.all(
          color: ThemeConstants.trajectoryBadgePurple.withValues(alpha: 0.65),
        ),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          const Icon(
            Icons.smart_toy_outlined,
            size: 14.0,
            color: ThemeConstants.trajectoryBadgePurple,
          ),
          const SizedBox(width: 6.0),
          Text(
            normalizedHandle,
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.w700,
              color: theme.colorScheme.onSurface,
            ),
          ),
        ],
      ),
    ),
  );
}

/// Modal dialog presenting a subagent's role, `@handle`, model, status, and step logs.
class SubagentInspectionDialog extends StatelessWidget {
  static const String dialogKey = 'subagent_inspection_dialog';
  static const double _maxDialogWidth = 460.0;

  final String subagentId;
  final String handle;
  final String role;
  final String modelId;
  final String statusLabel;
  final List<String> stepLogs;

  const SubagentInspectionDialog({
    super.key,
    required this.subagentId,
    required this.handle,
    required this.role,
    required this.modelId,
    required this.statusLabel,
    this.stepLogs = const <String>[],
  });

  static Future<void> show(
    BuildContext context, {
    required String subagentId,
    required String handle,
    required String role,
    required String modelId,
    required String statusLabel,
    List<String> stepLogs = const <String>[],
  }) {
    return showDialog<void>(
      context: context,
      builder: (BuildContext ctx) => SubagentInspectionDialog(
        subagentId: subagentId,
        handle: handle,
        role: role,
        modelId: modelId,
        statusLabel: statusLabel,
        stepLogs: stepLogs,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String normalizedHandle =
        handle.trim().startsWith('@') ? handle.trim() : '@${handle.trim()}';
    final String effectiveRole =
        role.trim().isNotEmpty ? role.trim() : normalizedHandle;

    return AlertDialog(
      key: const Key(dialogKey),
      title: Row(
        children: <Widget>[
          const Icon(
            Icons.smart_toy_outlined,
            color: ThemeConstants.trajectoryBadgePurple,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Text(
                  effectiveRole,
                  style: theme.textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
                Text(
                  normalizedHandle,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    color: ThemeConstants.trajectoryBadgePurple,
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
      content: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: _maxDialogWidth),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Wrap(
              spacing: LayoutConstants.spacingSmall,
              runSpacing: LayoutConstants.spacingTiny,
              children: <Widget>[
                _MetaBadge(
                  label:
                      'Status: ${statusLabel.isNotEmpty ? statusLabel : "active"}',
                ),
                if (modelId.trim().isNotEmpty)
                  _MetaBadge(label: 'Model: ${modelId.trim()}'),
                if (subagentId.trim().isNotEmpty)
                  _MetaBadge(label: 'ID: ${subagentId.trim()}'),
              ],
            ),
            if (stepLogs.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingMedium),
              Container(
                padding: const EdgeInsets.all(LayoutConstants.spacingCompact),
                decoration: BoxDecoration(
                  color: theme.colorScheme.surfaceContainerHighest
                      .withValues(alpha: 0.5),
                  borderRadius:
                      BorderRadius.circular(LayoutConstants.radiusMedium),
                ),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    for (final String log in stepLogs)
                      Padding(
                        padding: const EdgeInsets.symmetric(vertical: 2.0),
                        child: Text(
                          log,
                          style: theme.textTheme.bodySmall?.copyWith(
                            fontFamily: ThemeConstants.monospaceFontFamily,
                            fontFamilyFallback:
                                ThemeConstants.monospaceFontFallback,
                          ),
                        ),
                      ),
                  ],
                ),
              ),
            ],
          ],
        ),
      ),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.ok),
        ),
      ],
    );
  }
}

class _MetaBadge extends StatelessWidget {
  final String label;

  const _MetaBadge({required this.label});

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 3.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHigh,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        label,
        style: theme.textTheme.labelSmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        ),
      ),
    );
  }
}

/// Row tile rendering an active child subagent item with role, canonical handle,
/// model ID, step progress, tokens generated, live tool/delta preview, and cancel button.
class ActivitySubagentTile extends StatelessWidget {
  final ActivitySubagentItem subagent;
  final ValueChanged<String> onCancel;

  const ActivitySubagentTile({
    super.key,
    required this.subagent,
    required this.onCancel,
  });

  static String formatTitle(ActivitySubagentItem subagent) {
    return subagent.role.isNotEmpty
        ? '${subagent.role} (${subagent.effectiveHandle})'
        : subagent.effectiveHandle;
  }

  static String formatSubtitle(ActivitySubagentItem subagent) {
    final List<String> parts = <String>[
      'Model: ${subagent.modelId}',
      'Step ${subagent.stepsCompleted}/${subagent.maxSteps}',
      if (subagent.tokensGenerated > 0) '${subagent.tokensGenerated} tok',
      if (subagent.lastToolCall != null &&
          subagent.lastToolCall!.trim().isNotEmpty)
        subagent.lastToolCall!.trim(),
      if (subagent.liveDeltaPreview.trim().isNotEmpty &&
          subagent.liveDeltaPreview.trim() != subagent.lastToolCall?.trim())
        subagent.liveDeltaPreview.trim(),
    ];
    return parts.join(' • ');
  }

  SubagentDropPayload get _dropPayload => SubagentDropPayload(
        subagentId: subagent.subagentRunId,
        handle: subagent.effectiveHandle,
        role: subagent.role,
        status: subagent.isActive ? 'running' : 'completed',
        modelId: subagent.modelId,
        snippet: formatSubtitle(subagent),
      );

  List<String> _buildStepLogs() {
    return <String>[
      'Step ${subagent.stepsCompleted}/${subagent.maxSteps}',
      if (subagent.tokensGenerated > 0)
        'Tokens generated: ${subagent.tokensGenerated}',
      if (subagent.lastToolCall != null &&
          subagent.lastToolCall!.trim().isNotEmpty)
        'Tool: ${subagent.lastToolCall!.trim()}',
      if (subagent.liveDeltaPreview.trim().isNotEmpty)
        subagent.liveDeltaPreview.trim(),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Widget tileBody = Container(
      key: Key(
        BackgroundActivityConstants.subagentRowKey(subagent.subagentRunId),
      ),
      margin: const EdgeInsets.only(top: 6),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(
          BackgroundActivityConstants.rowCardRadius,
        ),
      ),
      child: Material(
        type: MaterialType.transparency,
        child: InkWell(
          borderRadius: BorderRadius.circular(
            BackgroundActivityConstants.rowCardRadius,
          ),
          onTap: () => SubagentInspectionDialog.show(
            context,
            subagentId: subagent.subagentRunId,
            handle: subagent.effectiveHandle,
            role: subagent.role,
            modelId: subagent.modelId,
            statusLabel: subagent.isActive ? 'running' : 'idle',
            stepLogs: _buildStepLogs(),
          ),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
            child: Row(
              children: <Widget>[
                Icon(
                  Icons.smart_toy_outlined,
                  size: BackgroundActivityConstants.iconSizeSmall,
                  color: theme.colorScheme.primary,
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      Text(
                        formatTitle(subagent),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 2),
                      Text(
                        formatSubtitle(subagent),
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.labelSmall?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                    ],
                  ),
                ),
                IconButton(
                  key: Key(
                    BackgroundActivityConstants.cancelHandleKey(
                      subagent.subagentRunId,
                    ),
                  ),
                  tooltip: BackgroundActivityConstants.stopSubagentTooltip,
                  style: IconButton.styleFrom(
                    minimumSize: const Size(
                      BackgroundActivityConstants.actionTouchTargetSize,
                      BackgroundActivityConstants.actionTouchTargetSize,
                    ),
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    padding: const EdgeInsets.all(3.0),
                  ),
                  icon: const Icon(
                    Icons.stop_circle_outlined,
                    size: BackgroundActivityConstants.iconSizeAction,
                  ),
                  onPressed: () => onCancel(subagent.subagentRunId),
                ),
              ],
            ),
          ),
        ),
      ),
    );

    return Draggable<SubagentDropPayload>(
      data: _dropPayload,
      feedback: buildSubagentDragFeedbackPill(theme, subagent.effectiveHandle),
      childWhenDragging: Opacity(opacity: 0.45, child: tileBody),
      child: tileBody,
    );
  }
}
