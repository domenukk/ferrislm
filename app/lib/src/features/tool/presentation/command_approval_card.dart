import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../models/tool_payload_preview.dart';
import 'tool_payload_field_table.dart';

/// Enhanced enum representing the user's decision on a [`CommandApprovalCard`] (`L50.2`).
enum CommandApprovalDecision {
  allowOnce(label: StringConstants.allowOnce),
  allowSession(label: StringConstants.allowSessionButton),
  deny(label: StringConstants.deny);

  const CommandApprovalDecision({required this.label});

  final String label;
}

/// Interactive `CommandApprovalCard` widget with `[Allow Once]`, `[Allow Session]`, and `[Deny]` (`L50.2`).
class CommandApprovalCard extends StatelessWidget {
  const CommandApprovalCard({
    required this.command,
    required this.onDecision,
    this.workingDirectory,
    this.payloadPreview,
    this.showActions = true,
    this.embedded = false,
    super.key,
  });

  final String command;
  final String? workingDirectory;
  final ToolPayloadPreview? payloadPreview;
  final bool showActions;
  final bool embedded;
  final void Function(CommandApprovalDecision decision) onDecision;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String? cwd = workingDirectory;
    final ToolPayloadPreview? preview = payloadPreview;
    final List<Widget> payloadChildren = <Widget>[
      if (preview != null)
        ToolPayloadFieldTable(preview: preview)
      else ...<Widget>[
        Container(
          key: const Key(
            ComposerAndCardActionConstants.commandApprovalPayloadKey,
          ),
          width: double.infinity,
          padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
          decoration: BoxDecoration(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
            color: theme.colorScheme.surfaceContainerHighest,
          ),
          child: Text(
            command,
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
          ),
        ),
        if (cwd != null && cwd.isNotEmpty) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            cwd,
            key: const Key(
              ComposerAndCardActionConstants.commandApprovalCwdKey,
            ),
            style: theme.textTheme.labelSmall,
          ),
        ],
      ],
    ];
    if (embedded) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          ...payloadChildren,
          if (showActions) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildActionsWrap(theme),
          ],
        ],
      );
    }
    return Card(
      key: key == null
          ? const Key(ComposerAndCardActionConstants.commandApprovalCardKey)
          : null,
      elevation: 0,
      color: theme.colorScheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingSmall,
      ),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(
                  Icons.terminal_rounded,
                  size: LayoutConstants.iconSizeSmall,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    StringConstants.commandApprovalTitle,
                    style: theme.textTheme.titleSmall,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            ...payloadChildren,
            if (showActions) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingMedium),
              _buildActionsWrap(theme),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildActionsWrap(ThemeData theme) {
    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingSmall,
      children: <Widget>[
        FilledButton(
          key: const Key(
              ComposerAndCardActionConstants.commandApprovalAllowOnceKey),
          onPressed: () => onDecision(CommandApprovalDecision.allowOnce),
          child: const Text(StringConstants.allowOnce),
        ),
        FilledButton.tonal(
          key: const Key(
              ComposerAndCardActionConstants.commandApprovalAllowSessionKey),
          onPressed: () => onDecision(CommandApprovalDecision.allowSession),
          child: const Text(StringConstants.allowSessionButton),
        ),
        TextButton(
          key: const Key(ComposerAndCardActionConstants.commandApprovalDenyKey),
          style: TextButton.styleFrom(
            foregroundColor: theme.colorScheme.error,
            backgroundColor: theme.colorScheme.errorContainer.withValues(
              alpha: 0.35,
            ),
          ),
          onPressed: () => onDecision(CommandApprovalDecision.deny),
          child: const Text(StringConstants.deny),
        ),
      ],
    );
  }
}
