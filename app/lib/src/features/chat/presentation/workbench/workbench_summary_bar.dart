import 'package:flutter/material.dart';

import '../../../../core/constants/chat_screen_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import 'workbench_drawer_modes.dart';

/// Top summary bar for [ChatMountedWorkbenchSection] displaying file change metrics,
/// undo/redo actions, and toggle triggers for subagent, diff, and todo drawers.
class WorkbenchSummaryBar extends StatelessWidget {
  final int changesCount;
  final int totalLinesAdded;
  final int totalLinesRemoved;
  final int undoTurnCount;
  final int redoTurnCount;
  final int subagentsCount;
  final int completedTodosCount;
  final int totalTodosCount;
  final WorkbenchDrawerMode currentDrawerMode;
  final VoidCallback onUndoTurn;
  final VoidCallback onRedoTurn;
  final ValueChanged<WorkbenchDrawerMode> onDrawerModeChanged;

  const WorkbenchSummaryBar({
    super.key,
    required this.changesCount,
    required this.totalLinesAdded,
    required this.totalLinesRemoved,
    required this.undoTurnCount,
    required this.redoTurnCount,
    required this.subagentsCount,
    required this.completedTodosCount,
    required this.totalTodosCount,
    required this.currentDrawerMode,
    required this.onUndoTurn,
    required this.onRedoTurn,
    required this.onDrawerModeChanged,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final String undoRedoSuffix = (undoTurnCount > 0 || redoTurnCount > 0)
        ? ' · Undo: $undoTurnCount · Redo: $redoTurnCount'
        : '';
    final ButtonStyle compactBtnStyle = TextButton.styleFrom(
      foregroundColor: theme.colorScheme.onSurfaceVariant,
      visualDensity: VisualDensity.compact,
      padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 2.0),
      minimumSize: Size.zero,
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      textStyle: theme.textTheme.labelSmall?.copyWith(
        fontWeight: FontWeight.w600,
      ),
    );
    final ButtonStyle activeBtnStyle = compactBtnStyle.copyWith(
      foregroundColor: WidgetStatePropertyAll<Color>(theme.colorScheme.primary),
    );

    return Container(
      key: const Key(ChatScreenConstants.chatTurnChangesSummaryBarKey),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingTiny,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        border: Border(
          top: BorderSide(
            color: theme.colorScheme.outlineVariant
                .withValues(alpha: ChatScreenConstants.outlineBorderAlpha),
            width: 1.0,
          ),
          bottom: BorderSide(
            color: theme.colorScheme.outlineVariant
                .withValues(alpha: ChatScreenConstants.outlineBorderAlpha),
            width: 1.0,
          ),
        ),
      ),
      child: Wrap(
        alignment: WrapAlignment.spaceBetween,
        crossAxisAlignment: WrapCrossAlignment.center,
        spacing: LayoutConstants.spacingSmall,
        runSpacing: 2.0,
        children: <Widget>[
          Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Icon(
                Icons.edit_note_rounded,
                size: 15.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: 4.0),
              Flexible(
                child: Text(
                  ChatScreenConstants.modifiedFilesLabel(
                    changesCount,
                    totalLinesAdded,
                    totalLinesRemoved,
                    undoRedo: undoRedoSuffix,
                  ),
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
            ],
          ),
          _buildActionButtonsRow(compactBtnStyle, activeBtnStyle),
        ],
      ),
    );
  }

  Widget _buildActionButtonsRow(
    ButtonStyle compactBtnStyle,
    ButtonStyle activeBtnStyle,
  ) {
    return Wrap(
      spacing: 4.0,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        TextButton.icon(
          key: const Key(ChatScreenConstants.workbenchUndoTurnButtonKey),
          style: compactBtnStyle,
          icon: const Icon(Icons.undo_rounded, size: 14.0),
          label: const Text(ChatScreenConstants.undoLabel),
          onPressed: onUndoTurn,
        ),
        TextButton.icon(
          key: const Key(ChatScreenConstants.workbenchRedoTurnButtonKey),
          style: compactBtnStyle,
          icon: const Icon(Icons.redo_rounded, size: 14.0),
          label: const Text(ChatScreenConstants.redoLabel),
          onPressed: onRedoTurn,
        ),
        TextButton.icon(
          key: const Key(
            ChatScreenConstants.workbenchToggleDiffDrawerButtonKey,
          ),
          style: currentDrawerMode == WorkbenchDrawerMode.diffReview
              ? activeBtnStyle
              : compactBtnStyle,
          icon: const Icon(Icons.difference_outlined, size: 14.0),
          label: const Text(ChatScreenConstants.diffReviewLabel),
          onPressed: () => onDrawerModeChanged(
            currentDrawerMode == WorkbenchDrawerMode.diffReview
                ? WorkbenchDrawerMode.closed
                : WorkbenchDrawerMode.diffReview,
          ),
        ),
        TextButton.icon(
          key: const Key(ChatScreenConstants.chatSubagentTreeButtonKey),
          style: currentDrawerMode == WorkbenchDrawerMode.subagentFocus
              ? activeBtnStyle
              : compactBtnStyle,
          icon: const Icon(Icons.account_tree_outlined, size: 14.0),
          label: Text(ChatScreenConstants.subagentsLabel(subagentsCount)),
          onPressed: () => onDrawerModeChanged(
            currentDrawerMode == WorkbenchDrawerMode.subagentFocus
                ? WorkbenchDrawerMode.closed
                : WorkbenchDrawerMode.subagentFocus,
          ),
        ),
        TextButton.icon(
          key: const Key(ChatScreenConstants.workbenchToggleTodoDockButtonKey),
          style: currentDrawerMode == WorkbenchDrawerMode.todoChecklist
              ? activeBtnStyle
              : compactBtnStyle,
          icon: const Icon(Icons.checklist_rounded, size: 14.0),
          label: Text(
            ChatScreenConstants.todosProgressLabel(
              completedTodosCount,
              totalTodosCount,
            ),
          ),
          onPressed: () => onDrawerModeChanged(
            currentDrawerMode == WorkbenchDrawerMode.todoChecklist
                ? WorkbenchDrawerMode.closed
                : WorkbenchDrawerMode.todoChecklist,
          ),
        ),
      ],
    );
  }
}
