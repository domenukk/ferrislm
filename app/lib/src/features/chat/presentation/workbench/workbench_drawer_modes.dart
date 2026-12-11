import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../../../../rust/api/mirror/models.dart';
import '../../../review/review_models.dart';
import '../../../swarm/swarm_models.dart';
import '../../../tool/models/tool_lifecycle.dart';
import '../../models/chat_message.dart';
import '../../models/chat_state.dart';
import '../../providers/runs_provider.dart';
import '../tool_call_card.dart';

final Expando<List<FileChangeSet>> _sessionChangeSetsMemo =
    Expando<List<FileChangeSet>>('resolveWorkbenchSessionChangeSets');

final Expando<List<SessionTodoItem>> _sessionTodosMemo =
    Expando<List<SessionTodoItem>>('extractSessionTodos');

(String?, int, int)? _lastStreamingChangeSetsKey;
List<FileChangeSet> _lastStreamingChangeSets = const <FileChangeSet>[];

(String?, int, int)? _lastStreamingTodosKey;
List<SessionTodoItem> _lastStreamingTodos = const <SessionTodoItem>[];

(String?, int, int) _computeStreamingToolsKey(ChatState chat) {
  int totalToolsCount = 0;
  int toolsSignature = 0;
  for (final ChatMessage msg in chat.messages) {
    totalToolsCount += msg.tools.length;
    for (final tool in msg.tools) {
      toolsSignature = Object.hash(
        toolsSignature,
        tool.id,
        tool.lifecycle,
        tool.rawArgs,
        tool.resultPreview,
      );
    }
  }
  return (chat.conversationId, totalToolsCount, toolsSignature);
}

/// Strongly-typed workbench drawer mode mounted in [ChatScreen] (`L134.B.1`, `L130.D.1`).
enum WorkbenchDrawerMode {
  closed(label: 'Closed'),
  diffReview(label: 'Session Diff Review'),
  subagentFocus(label: 'Subagent Child Focus'),
  timelineHistory(label: 'Turn Timeline & Checkpoints'),
  todoChecklist(label: 'Todo Checklist');

  final String label;
  const WorkbenchDrawerMode({required this.label});
}

/// Strongly-typed subagent keyboard navigation direction (`Ctrl+X Down/Left/Right/Up`).
enum SubagentNavigationDirection {
  enterChild,
  previousSibling,
  nextSibling,
  returnToParent,
}

/// Strongly-typed section state for the per-turn progressive disclosure summary bar (`L134.B.1`).
enum TurnChangesDisclosureState {
  collapsedBanner(
    label: 'Turn Changes Summary',
    toggleHint: 'Diff',
  ),
  recentChangesList(
    label: 'Recent File Changes',
    toggleHint: 'Hide',
  ),
  activeFileDiff(
    label: 'Inline Diff Review',
    toggleHint: 'Back',
  );

  final String label;
  final String toggleHint;

  const TurnChangesDisclosureState({
    required this.label,
    required this.toggleHint,
  });
}

/// Typed record describing an individual todo item extracted from session tool calls.
typedef SessionTodoItem = ({
  String statusSymbol,
  String content,
  bool completed,
});

/// Resolves [FileChangeSet] list across a conversation's messages (`L134.B.1`).
List<FileChangeSet> resolveWorkbenchSessionChangeSets(ChatState chat) {
  if (chat.messages.isEmpty) {
    return const <FileChangeSet>[];
  }
  if (!chat.isStreaming) {
    final List<FileChangeSet>? cached = _sessionChangeSetsMemo[chat.messages];
    if (cached != null) {
      return cached;
    }
    final List<FileChangeSet> resolved =
        _computeWorkbenchSessionChangeSets(chat.messages);
    _sessionChangeSetsMemo[chat.messages] = resolved;
    return resolved;
  }
  final (String?, int, int) streamingKey = _computeStreamingToolsKey(chat);
  if (_lastStreamingChangeSetsKey == streamingKey) {
    return _lastStreamingChangeSets;
  }
  final List<FileChangeSet> resolved =
      _computeWorkbenchSessionChangeSets(chat.messages);
  _lastStreamingChangeSetsKey = streamingKey;
  _lastStreamingChangeSets = resolved;
  return resolved;
}

List<FileChangeSet> _computeWorkbenchSessionChangeSets(
  List<ChatMessage> messages,
) {
  final fromViz = FileChangeSet.fromConversation(messages);
  if (fromViz.isNotEmpty) {
    return fromViz;
  }
  return ToolCallCard.extractConversationChanges(
    messages.asMap().entries.map(
          (entry) => (
            turnId: '${entry.key + 1}',
            createdAt: entry.value.createdAt,
            tools: entry.value.tools,
          ),
        ),
  );
}

/// Resolves active [RunNodeModel] subagents for `Ctrl+X Down/Left/Right/Up` navigation
/// directly from measured [RunsState] snapshots or subagent tool invocations in [chat].
List<RunNodeModel> resolveWorkbenchSubagentNodes(
  RunsState runsState, [
  ChatState? chat,
]) {
  if (chat != null && chat.messages.isEmpty) {
    return const <RunNodeModel>[];
  }
  final String? activeConvId = chat?.conversationId;
  final List<RunSnapshot> childRuns = runsState.runs
      .where(
        (r) =>
            r.spec.parent != null &&
            (activeConvId == null ||
                r.spec.conversation.field0 == activeConvId),
      )
      .toList(growable: false);
  if (childRuns.isNotEmpty) {
    return childRuns.map((r) {
      final state = r.status.map(
        queued: (_) => RunStateKind.idle,
        running: (_) => RunStateKind.running,
        yielded: (_) => RunStateKind.waitingForApproval,
        completed: (_) => RunStateKind.completed,
        stopped: (_) => RunStateKind.cancelled,
        failed: (_) => RunStateKind.failed,
      );
      final priority = switch (r.spec.priority) {
        RunPriority.interactive => RunPriorityKind.interactive,
        RunPriority.background => RunPriorityKind.background,
        RunPriority.bulk => RunPriorityKind.bulk,
      };
      final elapsedSec =
          r.updatedAt > r.createdAt ? (r.updatedAt - r.createdAt).toInt() : 0;
      final snippet = r.error ??
          (r.tokPerSec != null && r.tokPerSec! > 0.0
              ? '${r.tokPerSec!.toStringAsFixed(1)} tok/s · ${r.spec.model.model}'
              : r.spec.model.model);
      return RunNodeModel(
        runId: r.id.field0,
        parentRunId: r.spec.parent?.field0,
        role: 'Subagent ${r.id.field0}',
        state: state,
        priority: priority,
        tokensUsed: r.promptTokens + r.completionTokens,
        toolCallsUsed: 0,
        wallClockMs: elapsedSec * 1000,
        children: const <RunNodeModel>[],
        latestActivitySnippet: snippet,
      );
    }).toList(growable: false);
  }
  if (chat != null) {
    final nodes = <RunNodeModel>[];
    for (final msg in chat.messages) {
      for (final tool in msg.tools) {
        if (ToolMutationKind.fromToolName(tool.name) ==
            ToolMutationKind.subagentInvocation) {
          final state = switch (tool.lifecycle) {
            ToolLifecycleState.queued => RunStateKind.idle,
            ToolLifecycleState.running => RunStateKind.running,
            ToolLifecycleState.pendingAsync => RunStateKind.running,
            ToolLifecycleState.done => RunStateKind.completed,
            ToolLifecycleState.failed => RunStateKind.failed,
          };
          nodes.add(
            RunNodeModel(
              runId: tool.id,
              parentRunId: chat.conversationId,
              role: tool.name,
              state: state,
              priority: RunPriorityKind.interactive,
              tokensUsed: 0,
              toolCallsUsed: 1,
              wallClockMs: tool.duration?.inMilliseconds ?? 0,
              children: const <RunNodeModel>[],
              latestActivitySnippet: tool.resultPreview ?? tool.rawArgs,
            ),
          );
        }
      }
    }
    return nodes;
  }
  return const <RunNodeModel>[];
}

/// Extracts session todo items recorded by `todowrite` or `todoread` tool calls in [chat].
List<SessionTodoItem> extractSessionTodos(ChatState chat) {
  if (chat.messages.isEmpty) {
    return const <SessionTodoItem>[];
  }
  if (!chat.isStreaming) {
    final List<SessionTodoItem>? cached = _sessionTodosMemo[chat.messages];
    if (cached != null) {
      return cached;
    }
    final List<SessionTodoItem> resolved = _computeSessionTodos(chat.messages);
    _sessionTodosMemo[chat.messages] = resolved;
    return resolved;
  }
  final (String?, int, int) streamingKey = _computeStreamingToolsKey(chat);
  if (_lastStreamingTodosKey == streamingKey) {
    return _lastStreamingTodos;
  }
  final List<SessionTodoItem> resolved = _computeSessionTodos(chat.messages);
  _lastStreamingTodosKey = streamingKey;
  _lastStreamingTodos = resolved;
  return resolved;
}

List<SessionTodoItem> _computeSessionTodos(List<ChatMessage> messages) {
  for (final msg in messages.reversed) {
    for (final tool in msg.tools.reversed) {
      if (tool.name != 'todowrite' && tool.name != 'todoread') {
        continue;
      }
      for (final candidate in <String?>[tool.rawArgs, tool.resultPreview]) {
        if (candidate == null || !candidate.trimLeft().startsWith('{')) {
          continue;
        }
        try {
          final decoded = jsonDecode(candidate);
          if (decoded is Map<String, dynamic> && decoded['todos'] is List) {
            final rawList = decoded['todos'] as List<dynamic>;
            return rawList
                .whereType<Map<String, dynamic>>()
                .map((item) {
                  final status =
                      (item['status']?.toString() ?? 'pending').toLowerCase();
                  final content = item['content']?.toString() ?? '';
                  final symbol = switch (status) {
                    'completed' => '[✓]',
                    'in_progress' => '[▸]',
                    'cancelled' => '[×]',
                    _ => '[ ]',
                  };
                  return (
                    statusSymbol: symbol,
                    content: content,
                    completed: status == 'completed',
                  );
                })
                .where((t) => t.content.isNotEmpty)
                .toList(growable: false);
          }
        } on FormatException catch (e, st) {
          FlutterError.reportError(
            FlutterErrorDetails(
              exception: e,
              stack: st,
              library: 'chat_mounted_workbench_section',
              context: ErrorDescription('while parsing session todo JSON'),
            ),
          );
        }
      }
    }
  }
  return const <SessionTodoItem>[];
}
