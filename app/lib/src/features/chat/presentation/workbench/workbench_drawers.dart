import 'dart:async' show unawaited;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/chat_screen_constants.dart';
import '../../../../core/constants/forward_and_review_comment_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/swarm_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/services/turn_control_and_handoff_ffi_bridge.dart';
import '../../../../rust/api/chat.dart' as rust_chat;
import '../../../../rust/frb_generated.dart';
import '../../../composer/models/line_review_comment.dart';
import '../../../composer/models/trajectory_ref.dart';
import '../../../composer/providers/composer_provider.dart';
import '../../../review/diff_view.dart';
import '../../../review/recent_changes_view.dart';
import '../../../review/review_models.dart';
import '../../../swarm/child_focus_view.dart';
import '../../../swarm/collapsible_swarm_transcript_card.dart';
import '../../../swarm/run_tree_sheet.dart';
import '../../../swarm/swarm_models.dart';
import '../../../timeline/presentation/history_and_timeline_screen.dart';
import 'workbench_drawer_modes.dart';

/// Collapsible diff review drawer presenting [RecentChangesView] and [DiffView].
class WorkbenchDiffReviewDrawer extends ConsumerWidget {
  final List<FileChangeSet> changes;
  final FileChangeSet? activeReviewedChangeSet;
  final ValueChanged<FileChangeSet> onSelectChangeSet;
  final VoidCallback onUndoTurn;

  const WorkbenchDiffReviewDrawer({
    super.key,
    required this.changes,
    required this.activeReviewedChangeSet,
    required this.onSelectChangeSet,
    required this.onUndoTurn,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final theme = Theme.of(context);
    final FileChangeSet? selectedChange =
        activeReviewedChangeSet ?? (changes.isNotEmpty ? changes.first : null);

    return Container(
      key: const Key(ChatScreenConstants.chatSessionDiffReviewDrawerKey),
      height: ChatScreenConstants.diffDrawerHeight,
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        border: Border(
          bottom: BorderSide(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ChatScreenConstants.outlineBorderAlpha,
            ),
            width: 1.0,
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            flex: 2,
            child: RecentChangesView(
              changes: changes,
              onReviewDiff: onSelectChangeSet,
              onRevertTurn: (_) => onUndoTurn(),
            ),
          ),
          VerticalDivider(
            width: 1.0,
            thickness: 1.0,
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ChatScreenConstants.outlineBorderAlpha,
            ),
          ),
          Expanded(
            flex: 3,
            child: selectedChange != null
                ? DiffView(
                    changeSet: selectedChange,
                    onAddComment: (DiffLine line, String commentText) {
                      final int lineNumber =
                          line.newLineNumber ?? line.oldLineNumber ?? 1;
                      final LineReviewComment comment = LineReviewComment(
                        id: 'diff_comment_${DateTime.now().microsecondsSinceEpoch}',
                        filePath: selectedChange.filePath,
                        lineNumber: lineNumber,
                        lineContent: line.text,
                        comment: commentText,
                        isDiffAddition: line is AddedDiffLine,
                        isDiffDeletion: line is RemovedDiffLine,
                      );
                      ref
                          .read(composerProvider.notifier)
                          .addLineComment(comment);
                      NotificationCoordinator.notifyFromSnackBar(
                        context,
                        SnackBar(
                          content: Text(
                            ForwardAndReviewCommentConstants
                                .commentAddedSnackBar(
                              selectedChange.filePath,
                              lineNumber,
                            ),
                          ),
                        ),
                      );
                    },
                  )
                : const Center(
                    child: Text(ChatScreenConstants.selectFilePrompt),
                  ),
          ),
        ],
      ),
    );
  }
}

/// Collapsible subagent focus workbench drawer presenting [RunTreeSheet] and [ChildFocusView].
class WorkbenchSubagentFocusDrawer extends ConsumerWidget {
  final RunNodeModel rootRunNode;
  final List<RunNodeModel> subagentNodes;
  final RunNodeModel activeChild;
  final double aggregateTokensPerSecond;
  final ValueChanged<String> onCancelSubagentRun;
  final ValueChanged<int> onSelectSubagentIndex;
  final VoidCallback onCloseDrawer;
  final void Function(String runId, String note)? onSteerSubagentRun;
  final void Function(String runId, int additionalTokens)?
      onGrantSubagentBudget;

  const WorkbenchSubagentFocusDrawer({
    super.key,
    required this.rootRunNode,
    required this.subagentNodes,
    required this.activeChild,
    required this.aggregateTokensPerSecond,
    required this.onCancelSubagentRun,
    required this.onSelectSubagentIndex,
    required this.onCloseDrawer,
    this.onSteerSubagentRun,
    this.onGrantSubagentBudget,
  });

  Future<void> _defaultSteer(
    BuildContext context,
    WidgetRef ref,
    String runId,
    String rawNote,
  ) async {
    final String note = rawNote.trim();
    if (note.isEmpty) return;
    ref.read(composerProvider.notifier).addReference(
          TrajectoryRef.toolCall(
            toolCallId: runId,
            toolName: 'Steer $runId',
            summary: note,
          ),
        );
    try {
      if (RustLib.instance.initialized) {
        await rust_chat.steerRun(run: runId, note: note);
      } else {
        await TurnControlAndHandoffFfiBridge.instance.steerRun(runId, note);
      }
      if (!context.mounted) return;
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(content: Text(SwarmConstants.queuedSteeringNotice(runId))),
      );
    } catch (err, st) {
      debugPrint(
        '[WorkbenchSubagentFocusDrawer] steerRun failed: $err\n$st',
      );
      if (!context.mounted) return;
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(SwarmConstants.failedSteeringNotice(runId, err)),
        ),
      );
    }
  }

  void _dispatchSteer(
    BuildContext context,
    WidgetRef ref,
    String runId,
    String rawNote,
  ) {
    final String note = rawNote.trim();
    if (note.isEmpty) return;
    if (onSteerSubagentRun != null) {
      onSteerSubagentRun!(runId, note);
      return;
    }
    unawaited(_defaultSteer(context, ref, runId, note));
  }

  void _handleTakeOver(
    BuildContext context,
    WidgetRef ref,
    RunNodeModel target,
  ) {
    final bool hasRealChild =
        subagentNodes.any((RunNodeModel n) => n.runId == target.runId);
    if (hasRealChild && target.state.isActive) {
      onCancelSubagentRun(target.runId);
    }
    if (hasRealChild) {
      final String handoff = SwarmConstants.formatTakeOverHandoff(
        role: target.role,
        runId: target.runId,
        snippet: target.latestActivitySnippet,
      );
      final String existing = ref.read(composerProvider).text;
      final String nextText = existing.trim().isEmpty
          ? handoff
          : '${existing.trimRight()}\n$handoff';
      ref.read(composerProvider.notifier).updateText(nextText);
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(content: Text(SwarmConstants.tookOverRunNotice(target.role))),
      );
    }
    onCloseDrawer();
  }

  Future<void> _defaultGrantBudget(
    BuildContext context,
    String runId,
    int additionalTokens,
  ) async {
    try {
      if (RustLib.instance.initialized) {
        await rust_chat.grantRunBudget(
          run: runId,
          additionalTokens: BigInt.from(additionalTokens),
        );
      } else {
        await TurnControlAndHandoffFfiBridge.instance.grantRunBudget(
          runId,
          additionalTokens,
        );
      }
      if (!context.mounted) return;
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(
            'Granted +$additionalTokens tokens to agent run $runId',
          ),
        ),
      );
    } catch (err, st) {
      debugPrint(
        '[WorkbenchSubagentFocusDrawer] grantRunBudget failed: $err\n$st',
      );
      if (!context.mounted) return;
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(
            'Failed to grant budget to agent run $runId: $err',
          ),
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final theme = Theme.of(context);

    return Container(
      key: const Key(ChatScreenConstants.chatMountedSubagentWorkbenchKey),
      height: ChatScreenConstants.subagentWorkbenchHeight,
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        border: Border(
          bottom: BorderSide(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ChatScreenConstants.outlineBorderAlpha,
            ),
            width: 1.0,
          ),
        ),
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            flex: 2,
            child: RunTreeSheet(
              rootRun: rootRunNode,
              showHeader: false,
              onCancel: onCancelSubagentRun,
              onSteer: (String runId) {
                unawaited(
                  showSwarmSteerNoteDialog(context, runId: runId)
                      .then((String? note) {
                    if (note != null && context.mounted) {
                      _dispatchSteer(context, ref, runId, note);
                    }
                  }),
                );
              },
              onSteerWithNote: (String runId, String note) =>
                  _dispatchSteer(context, ref, runId, note),
              onTakeOver: (RunNodeModel node) =>
                  _handleTakeOver(context, ref, node),
              onGrantBudget: (String runId, int additionalTokens) {
                if (onGrantSubagentBudget != null) {
                  onGrantSubagentBudget!(runId, additionalTokens);
                } else {
                  unawaited(
                    _defaultGrantBudget(context, runId, additionalTokens),
                  );
                }
              },
              onFocus: (runId) {
                final idx = subagentNodes.indexWhere((n) => n.runId == runId);
                if (idx >= 0) {
                  onSelectSubagentIndex(idx);
                }
              },
            ),
          ),
          VerticalDivider(
            width: 1.0,
            thickness: 1.0,
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ChatScreenConstants.outlineBorderAlpha,
            ),
          ),
          Expanded(
            flex: 3,
            child: _buildActiveChildColumn(context, ref),
          ),
        ],
      ),
    );
  }

  Widget _buildActiveChildColumn(BuildContext context, WidgetRef ref) {
    return Column(
      children: <Widget>[
        CollapsibleSwarmTranscriptCard(
          role: activeChild.role,
          summary: activeChild.latestActivitySnippet.isEmpty
              ? ChatScreenConstants.activeChildTranscriptSnippet
              : activeChild.latestActivitySnippet,
          artifactRefs: const <String>[],
          totalCostTokens: activeChild.tokensUsed,
          tokensPerSecond: aggregateTokensPerSecond,
        ),
        Expanded(
          child: ChildFocusView(
            childRunId: activeChild.runId,
            liveTranscript: <String>[
              'Subagent ${activeChild.runId} (${activeChild.role})',
              activeChild.latestActivitySnippet,
            ],
            onSteer: (String prompt) =>
                _dispatchSteer(context, ref, activeChild.runId, prompt),
            onTakeOver: () => _handleTakeOver(context, ref, activeChild),
          ),
        ),
      ],
    );
  }
}

/// Collapsible timeline and checkpoints drawer for turn navigation and rewinding.
class WorkbenchTimelineDrawer extends StatelessWidget {
  final VoidCallback onCloseDrawer;

  const WorkbenchTimelineDrawer({
    super.key,
    required this.onCloseDrawer,
  });

  @override
  Widget build(BuildContext context) {
    return SizedBox(
      key: const Key(ChatScreenConstants.chatMountedTimelineScreenKey),
      height: ChatScreenConstants.timelineScreenHeight,
      child: HistoryAndTimelineScreen(
        initialTab: HistorySubTab.checkpoints,
        onBackToFiles: onCloseDrawer,
      ),
    );
  }
}

/// Collapsible session todo items dock displaying checklist status.
class WorkbenchTodoChecklistDock extends StatelessWidget {
  final List<SessionTodoItem> sessionTodos;
  final int completedTodos;

  const WorkbenchTodoChecklistDock({
    super.key,
    required this.sessionTodos,
    required this.completedTodos,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);

    return Container(
      key: const Key(ChatScreenConstants.chatMountedTodoDockKey),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        border: Border(
          bottom: BorderSide(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ChatScreenConstants.outlineBorderAlpha,
            ),
            width: 1.0,
          ),
        ),
      ),
      child: sessionTodos.isEmpty
          ? Text(
              ChatScreenConstants.emptyTodosNotice,
              style: theme.textTheme.bodySmall,
            )
          : Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Text(
                  ChatScreenConstants.todosProgressLabel(
                    completedTodos,
                    sessionTodos.length,
                  ),
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingTiny),
                for (final item in sessionTodos)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 2.0),
                    child: Row(
                      children: <Widget>[
                        Icon(
                          item.completed
                              ? Icons.check_circle_rounded
                              : Icons.radio_button_unchecked_rounded,
                          size: 13.5,
                          color: item.completed
                              ? ThemeConstants.rustAccentGlow
                              : theme.colorScheme.onSurfaceVariant,
                        ),
                        const SizedBox(width: LayoutConstants.spacingTiny),
                        Expanded(
                          child: Text(
                            item.content,
                            style: theme.textTheme.bodySmall?.copyWith(
                              decoration: item.completed
                                  ? TextDecoration.lineThrough
                                  : null,
                              color: item.completed
                                  ? theme.colorScheme.onSurfaceVariant
                                  : theme.colorScheme.onSurface,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
              ],
            ),
    );
  }
}
