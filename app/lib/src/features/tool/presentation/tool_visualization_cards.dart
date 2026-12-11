import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../models/tool_visualization.dart';
import 'code_file_preview_card.dart';
import 'diff_viewer_card.dart';
import 'shell_command_card.dart';
import 'subagent_tree_card.dart';

export 'code_file_preview_card.dart';
export 'diff_viewer_card.dart';
export 'shell_command_card.dart';
export 'subagent_tree_card.dart';

/// Explicit error chip for a tool result whose `visualization` object could not be decoded.
class MalformedVisualizationChip extends StatelessWidget {
  const MalformedVisualizationChip({required this.malformed, super.key});

  final MalformedToolVisualization malformed;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: const Key(ToolVisualizationStrings.malformedVisualizationChipKey),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingTiny,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.errorContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.error_outline,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.onErrorContainer,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            child: Text(
              '${ToolVisualizationStrings.malformedVisualizationPrefix}${malformed.reason}',
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onErrorContainer,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

/// Renders the card matching a typed [ToolVisualization] (exhaustive over the sealed hierarchy).
class ToolVisualizationView extends StatelessWidget {
  const ToolVisualizationView({
    required this.visualization,
    this.embeddedInToolCard = false,
    this.onRevertFile,
    this.onStopSubagent,
    super.key,
  });

  final ToolVisualization visualization;
  final bool embeddedInToolCard;
  final ValueChanged<String>? onRevertFile;
  final ValueChanged<String>? onStopSubagent;

  @override
  Widget build(BuildContext context) {
    final ValueChanged<String>? revertCb = onRevertFile;
    return switch (visualization) {
      final FileDiffVisualization diff => DiffViewerCard.fromVisualization(
          diff,
          embeddedInToolCard: embeddedInToolCard,
          onRevert: revertCb != null ? () => revertCb(diff.path) : null,
        ),
      final FileViewVisualization view =>
        CodeFilePreviewCard.fromVisualization(view),
      final ShellCommandVisualization shell => ShellCommandCard(
          result: shell,
          embeddedInToolCard: embeddedInToolCard,
        ),
      final SubagentTreeVisualization tree =>
        SubagentTreeCard.fromVisualization(
          tree,
          onStopSubagent: onStopSubagent,
        ),
      final MalformedToolVisualization malformed =>
        MalformedVisualizationChip(malformed: malformed),
    };
  }
}
