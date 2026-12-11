import 'package:flutter/material.dart';

import '../../../core/constants/chat_screen_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../review/review_models.dart';
import '../../swarm/swarm_models.dart';
import '../../timeline/timeline_models.dart';
import '../models/chat_message.dart';
import '../models/chat_state.dart';
import '../providers/runs_provider.dart';
import 'workbench/workbench_drawer_modes.dart';
import 'workbench/workbench_drawers.dart';
import 'workbench/workbench_rewind_helper.dart' as workbench_helper;
import 'workbench/workbench_summary_bar.dart';

export 'workbench/workbench_drawer_modes.dart';
export 'workbench/workbench_drawers.dart';
export 'workbench/workbench_rewind_helper.dart';
export 'workbench/workbench_summary_bar.dart';

const String _kNoSubagentsRunId = 'none';
const String _kNoSubagentsRole = 'No active subagents';
const String _kFallbackSessionRunId = 'session';
const String _kPrimaryAgentRole = 'Primary Agent';

/// Value-equatable key projected from [ChatState] for `_ChatScreenAppBar` (`L177.D.1`).
///
/// Compares ONLY AppBar-relevant metadata so 60 FPS content/reasoning token deltas trigger 0 rebuilds.
typedef ChatAppBarSliceKey = ({
  String? conversationId,
  String conversationTitle,
  bool isStreaming,
  bool canContinue,
  int messageCount,
  int totalTokens,
  bool isLastReasoningGenerating,
  bool hasSessionChanges,
});

(String?, int, int)? _lastAppBarChangesKey;
List<ChatMessage>? _lastAppBarZeroRevMessages;
bool _lastAppBarHasChanges = false;

bool _resolveHasSessionChangesO1(ChatState state) {
  final int toolsCount = state.totalToolsCount;
  if (toolsCount == 0) {
    return false;
  }
  final (String?, int, int) key = (
    state.conversationId,
    state.toolsRevision,
    toolsCount,
  );
  if (_lastAppBarChangesKey == key &&
      (state.toolsRevision > 0 ||
          identical(state.messages, _lastAppBarZeroRevMessages))) {
    return _lastAppBarHasChanges;
  }
  final bool resolved = resolveWorkbenchSessionChangeSets(state).isNotEmpty;
  _lastAppBarChangesKey = key;
  _lastAppBarZeroRevMessages = state.toolsRevision == 0 ? state.messages : null;
  _lastAppBarHasChanges = resolved;
  return resolved;
}

int _computeFallbackToolsSignature(List<ChatMessage> messages) {
  int signature = 0;
  for (final ChatMessage msg in messages) {
    for (final tool in msg.tools) {
      signature = Object.hash(
        signature,
        tool.id,
        tool.name,
        tool.lifecycle,
        tool.rawArgs,
        tool.resultPreview,
        tool.visualization,
        tool.duration,
      );
    }
  }
  return signature;
}

/// Computes a [ChatAppBarSliceKey] for [state] (`L177.D.1`).
///
/// While [ChatState.isStreaming] is `true`, reads O(1) [ChatState.settledTokens] rather than
/// scanning messages or reacting to the per-chunk `+1` counter in `appendDelta`/`appendReasoning`
/// so 60 FPS streaming deltas trigger 0 AppBar rebuilds until settled usage arrives.
ChatAppBarSliceKey computeChatAppBarSliceKey(ChatState state) {
  final int settledOrReportedTokens =
      state.isStreaming ? state.settledTokens : state.totalTokens;
  return (
    conversationId: state.conversationId,
    conversationTitle: state.conversationTitle,
    isStreaming: state.isStreaming,
    canContinue: state.canContinue,
    messageCount: state.messages.length,
    totalTokens: settledOrReportedTokens,
    isLastReasoningGenerating:
        state.messages.isNotEmpty && state.messages.last.reasoning.isGenerating,
    hasSessionChanges: _resolveHasSessionChangesO1(state),
  );
}

/// Value-equatable key projected from [ChatState] for `ChatMountedWorkbenchSection` (`L177.D.1`).
///
/// Uses O(1) [ChatState.totalToolsCount] and [ChatState.toolsRevision] counters and excludes
/// `messages.last.content` and `totalTokens` unless [includeLatestSnippet] is `true`
/// (`drawerMode == WorkbenchDrawerMode.subagentFocus`) so 60 FPS streaming text deltas cause 0 rebuilds.
typedef ChatWorkbenchSliceKey = ({
  String? conversationId,
  bool isStreaming,
  int messageCount,
  int totalToolsCount,
  int toolsSignature,
  int totalTokens,
  String latestActivitySnippet,
});

/// Computes a [ChatWorkbenchSliceKey] for [state] (`L177.D.1`).
ChatWorkbenchSliceKey computeChatWorkbenchSliceKey(
  ChatState state, {
  required bool includeLatestSnippet,
}) {
  final int totalToolsCount = state.totalToolsCount;
  final int toolsSignature = totalToolsCount == 0
      ? 0
      : (state.toolsRevision > 0
          ? state.toolsRevision
          : _computeFallbackToolsSignature(state.messages));
  return (
    conversationId: state.conversationId,
    isStreaming: state.isStreaming,
    messageCount: state.messages.length,
    totalToolsCount: totalToolsCount,
    toolsSignature: toolsSignature,
    totalTokens: includeLatestSnippet ? state.totalTokens : 0,
    latestActivitySnippet: includeLatestSnippet && state.messages.isNotEmpty
        ? state.messages.last.content
        : '',
  );
}

/// Mounted Workbench bar and collapsible drawer for [ChatScreen] (`L134.B.1`).
///
/// Mounts diff review, subagent focus tree, turn timeline & checkpoints, and todo dock.
class ChatMountedWorkbenchSection extends StatelessWidget {
  final ChatState chat;
  final RunsState runsState;
  final WorkbenchDrawerMode drawerMode;
  final FileChangeSet? activeReviewedChangeSet;
  final int focusedSubagentIndex;
  final int undoTurnCount;
  final int redoTurnCount;
  final VoidCallback onUndoTurn;
  final VoidCallback onRedoTurn;
  final ValueChanged<WorkbenchDrawerMode> onDrawerModeChanged;
  final ValueChanged<FileChangeSet> onSelectChangeSet;
  final ValueChanged<int> onSelectSubagentIndex;
  final ValueChanged<String> onCancelSubagentRun;
  final bool showSummaryBar;

  const ChatMountedWorkbenchSection({
    super.key,
    required this.chat,
    required this.runsState,
    required this.drawerMode,
    required this.activeReviewedChangeSet,
    required this.focusedSubagentIndex,
    required this.undoTurnCount,
    required this.redoTurnCount,
    required this.onUndoTurn,
    required this.onRedoTurn,
    required this.onDrawerModeChanged,
    required this.onSelectChangeSet,
    required this.onSelectSubagentIndex,
    required this.onCancelSubagentRun,
    this.showSummaryBar = true,
  });

  /// Shows [RewindConfirmDialog] previewing restored files and returns the chosen [RewindMode].
  static Future<RewindMode?> showWorkbenchRewindDialog(
    BuildContext context,
    ChatState chat,
  ) {
    return workbench_helper.showWorkbenchRewindDialog(context, chat);
  }

  @override
  Widget build(BuildContext context) {
    if (!showSummaryBar && drawerMode == WorkbenchDrawerMode.closed) {
      return const SizedBox.shrink();
    }
    final changes = resolveWorkbenchSessionChangeSets(chat);
    final totalAdded = changes.fold<int>(0, (s, c) => s + c.totalLinesAdded);
    final totalRemoved =
        changes.fold<int>(0, (s, c) => s + c.totalLinesRemoved);
    final subagentNodes = resolveWorkbenchSubagentNodes(runsState, chat);
    final totalTools = chat.totalToolsCount;
    final sessionTodos = extractSessionTodos(chat);
    final completedTodos = sessionTodos.where((t) => t.completed).length;

    final bool isPhone =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final bool hasNoWorkbenchActivity = (isPhone ||
            !showSummaryBar ||
            (changes.isEmpty &&
                undoTurnCount == 0 &&
                redoTurnCount == 0 &&
                subagentNodes.isEmpty &&
                sessionTodos.isEmpty)) &&
        drawerMode == WorkbenchDrawerMode.closed;

    if (hasNoWorkbenchActivity) {
      return const SizedBox.shrink();
    }

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        if (showSummaryBar)
          WorkbenchSummaryBar(
            changesCount: changes.length,
            totalLinesAdded: totalAdded,
            totalLinesRemoved: totalRemoved,
            undoTurnCount: undoTurnCount,
            redoTurnCount: redoTurnCount,
            subagentsCount: subagentNodes.length,
            completedTodosCount: completedTodos,
            totalTodosCount: sessionTodos.length,
            currentDrawerMode: drawerMode,
            onUndoTurn: onUndoTurn,
            onRedoTurn: onRedoTurn,
            onDrawerModeChanged: onDrawerModeChanged,
          ),
        _buildActiveDrawer(
          changes: changes,
          subagentNodes: subagentNodes,
          totalTools: totalTools,
          sessionTodos: sessionTodos,
          completedTodos: completedTodos,
        ),
      ],
    );
  }

  Widget _buildSubagentFocusDrawer({
    required List<RunNodeModel> subagentNodes,
    required int totalTools,
  }) {
    final activeChild = subagentNodes.isNotEmpty
        ? subagentNodes[focusedSubagentIndex.clamp(0, subagentNodes.length - 1)]
        : const RunNodeModel(
            runId: _kNoSubagentsRunId,
            role: _kNoSubagentsRole,
            state: RunStateKind.idle,
            priority: RunPriorityKind.interactive,
            tokensUsed: 0,
            toolCallsUsed: 0,
            wallClockMs: 0,
            children: <RunNodeModel>[],
            latestActivitySnippet: ChatScreenConstants.noChildRunsSnippet,
          );
    final rootRunNode = RunNodeModel(
      runId: chat.conversationId ?? _kFallbackSessionRunId,
      role: _kPrimaryAgentRole,
      state: chat.isStreaming ? RunStateKind.running : RunStateKind.idle,
      priority: RunPriorityKind.interactive,
      tokensUsed: chat.totalTokens,
      toolCallsUsed: totalTools,
      wallClockMs: 0,
      children: subagentNodes,
      latestActivitySnippet:
          chat.messages.isNotEmpty ? chat.messages.last.content : '',
    );
    return WorkbenchSubagentFocusDrawer(
      rootRunNode: rootRunNode,
      subagentNodes: subagentNodes,
      activeChild: activeChild,
      aggregateTokensPerSecond: runsState.swarmSummary.aggregateTokPerSec,
      onCancelSubagentRun: onCancelSubagentRun,
      onSelectSubagentIndex: onSelectSubagentIndex,
      onCloseDrawer: () => onDrawerModeChanged(WorkbenchDrawerMode.closed),
    );
  }

  Widget _buildActiveDrawer({
    required List<FileChangeSet> changes,
    required List<RunNodeModel> subagentNodes,
    required int totalTools,
    required List<SessionTodoItem> sessionTodos,
    required int completedTodos,
  }) {
    return switch (drawerMode) {
      WorkbenchDrawerMode.closed => const SizedBox.shrink(),
      WorkbenchDrawerMode.diffReview => WorkbenchDiffReviewDrawer(
          changes: changes,
          activeReviewedChangeSet: activeReviewedChangeSet,
          onSelectChangeSet: onSelectChangeSet,
          onUndoTurn: onUndoTurn,
        ),
      WorkbenchDrawerMode.subagentFocus => _buildSubagentFocusDrawer(
          subagentNodes: subagentNodes,
          totalTools: totalTools,
        ),
      WorkbenchDrawerMode.timelineHistory => WorkbenchTimelineDrawer(
          onCloseDrawer: () => onDrawerModeChanged(WorkbenchDrawerMode.closed),
        ),
      WorkbenchDrawerMode.todoChecklist => WorkbenchTodoChecklistDock(
          sessionTodos: sessionTodos,
          completedTodos: completedTodos,
        ),
    };
  }
}
