import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_providers.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/tool_call_card.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_state_reducer.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('TurnQueueControllerMutations & buildWorkerSwarmActivitySummary', () {
    final itemA = QueuedMessageItem(
      queueId: 'q_1',
      kind: const QueueItemKind.nextTurn(),
      promptText: 'first queued prompt',
      attachmentIds: const <String>['att_a'],
      createdAtMs: PlatformInt64Util.from(100),
    );
    final itemB = QueuedMessageItem(
      queueId: 'q_2',
      kind: const QueueItemKind.taskStep(stepIndex: 1, totalSteps: 2),
      promptText: 'second queued prompt',
      attachmentIds: const <String>[],
      createdAtMs: PlatformInt64Util.from(200),
    );
    final itemC = QueuedMessageItem(
      queueId: 'q_3',
      kind: const QueueItemKind.nextTurn(),
      promptText: 'third queued prompt',
      attachmentIds: const <String>[],
      createdAtMs: PlatformInt64Util.from(300),
    );
    final baseQueue = TurnQueueController(
      conversationId: const ConversationId(field0: 'conv_test'),
      items: <QueuedMessageItem>[itemA, itemB, itemC],
      state: QueueState.active,
    );

    test('reordered moves item forward and backward and rejects out-of-range',
        () {
      expect(baseQueue.reordered(-1, 1), isNull);
      expect(baseQueue.reordered(3, 0), isNull);

      final movedForward = baseQueue.reordered(0, 2)!;
      expect(
        movedForward.items.map((e) => e.queueId).toList(),
        equals(<String>['q_2', 'q_1', 'q_3']),
      );

      final movedBackward = movedForward.reordered(2, 0)!;
      expect(
        movedBackward.items.map((e) => e.queueId).toList(),
        equals(<String>['q_3', 'q_2', 'q_1']),
      );
    });

    test('withEditedItem updates matching item and returns null on unknown id',
        () {
      expect(
          baseQueue.withEditedItem('missing', 'x', const <String>[]), isNull);
      final edited = baseQueue.withEditedItem(
        'q_2',
        'updated task prompt',
        const <String>['att_new'],
      )!;
      expect(edited.items[1].promptText, equals('updated task prompt'));
      expect(edited.items[1].attachmentIds, equals(const <String>['att_new']));
      expect(
        edited.items[1].kind,
        equals(const QueueItemKind.taskStep(stepIndex: 1, totalSteps: 2)),
      );
    });

    test('withQueueState and cleared preserve conversationId', () {
      final paused = baseQueue.withQueueState(QueueState.pausedForApproval);
      expect(paused.state, equals(QueueState.pausedForApproval));
      expect(paused.items.length, equals(3));

      final empty = paused.cleared();
      expect(empty.items, isEmpty);
      expect(empty.state, equals(QueueState.pausedForApproval));
      expect(empty.conversationId,
          equals(const ConversationId(field0: 'conv_test')));
    });

    test('buildWorkerSwarmActivitySummary formats active and queued runs', () {
      const spec = RunSpec(
        conversation: ConversationId(field0: 'c1'),
        branch: BranchId(field0: 'b1'),
        model: ModelRef(
          backend: 'webgpu',
          model: 'gemma-4-e2b',
        ),
        priority: RunPriority.interactive,
        mode: SessionExecutionMode.standard,
      );
      final snapshots = <RunSnapshot>[
        RunSnapshot(
          id: const RunId(field0: 'r1'),
          spec: spec,
          status: const RunStatus.running(),
          createdAt: BigInt.from(1),
          updatedAt: BigInt.from(2),
          promptTokens: 10,
          completionTokens: 20,
          tokPerSec: 32.4,
        ),
        RunSnapshot(
          id: const RunId(field0: 'r2'),
          spec: spec,
          status: const RunStatus.queued(position: 0),
          createdAt: BigInt.from(1),
          updatedAt: BigInt.from(2),
          promptTokens: 0,
          completionTokens: 0,
        ),
      ];
      final summary = buildWorkerSwarmActivitySummary(snapshots);
      expect(summary.activeRuns, equals(2));
      expect(summary.queuedRuns, equals(1));
      expect(summary.aggregateTokPerSec, closeTo(32.4, 1e-6));
      expect(summary.displayLabel, equals('2 agents · 32.4 tok/s'));
    });
  });

  group('ChatStateReducer & buildReportedMessageStats', () {
    final baseState = ChatState(
      conversationId: 'conv_1',
      messages: <ChatMessage>[
        ChatMessage(
          id: 'm1',
          role: MessageRole.user,
          content: 'Turn 1 user',
          createdAt: DateTime.fromMillisecondsSinceEpoch(1000),
        ),
        ChatMessage(
          id: 'm2',
          role: MessageRole.assistant,
          content: 'Turn 1 assistant',
          createdAt: DateTime.fromMillisecondsSinceEpoch(2000),
        ),
        ChatMessage(
          id: 'm3',
          role: MessageRole.user,
          content: 'Turn 2 user',
          createdAt: DateTime.fromMillisecondsSinceEpoch(3000),
        ),
      ],
      errorMessage: 'stale error',
    );

    test('appendSystemSlashMessage appends system message and clears error',
        () {
      final next = baseState.appendSystemSlashMessage('**Help** output');
      expect(next.errorMessage, isNull);
      expect(next.messages.length, equals(4));
      expect(next.messages.last.role, equals(MessageRole.system));
      expect(next.messages.last.content, equals('**Help** output'));
    });

    test('applyUndoneMessages truncates tail and clamps to valid range', () {
      final undone1 = baseState.applyUndoneMessages(1);
      expect(undone1.errorMessage, isNull);
      expect(undone1.messages.map((m) => m.id).toList(),
          equals(<String>['m1', 'm2']));

      final undoneAll = baseState.applyUndoneMessages(99);
      expect(undoneAll.messages, isEmpty);
    });

    test(
        'applyRewoundMessages truncates turns and appends system rewind summary',
        () {
      final rewound1 =
          baseState.applyRewoundMessages(1, 'checkpoint', 'restored turn 2');
      expect(rewound1.errorMessage, isNull);
      expect(rewound1.messages.length, equals(3));
      expect(rewound1.messages[0].id, equals('m1'));
      expect(rewound1.messages[1].id, equals('m2'));
      expect(rewound1.messages.last.role, equals(MessageRole.system));
      expect(
        rewound1.messages.last.content,
        equals('Rewound 1 turn [checkpoint]: restored turn 2'),
      );

      final rewound2 =
          baseState.applyRewoundMessages(2, 'checkpoint', 'restored state');
      expect(rewound2.errorMessage, isNull);
      expect(rewound2.messages.length, equals(1));
      expect(rewound2.messages.last.role, equals(MessageRole.system));
      expect(
        rewound2.messages.last.content,
        equals('Rewound 2 turns [checkpoint]: restored state'),
      );
    });

    test('buildReportedMessageStats maps TurnCompleted metrics accurately', () {
      expect(buildReportedMessageStats(null), isNull);
      const completed = TurnCompleted(
        promptTokens: 120,
        completionTokens: 80,
        ttftMs: 45,
        tokensPerSecond: 54.5,
        modelId: 'gemma-4-e2b',
        peakRssBytes: 1048576,
        peakVramBytes: 2097152,
      );
      final stats = buildReportedMessageStats(completed)!;
      expect(stats.promptTokens, equals(120));
      expect(stats.completionTokens, equals(80));
      expect(stats.totalTokens, equals(200));
      expect(stats.ttftMs, equals(45));
      expect(stats.tokensPerSecond, closeTo(54.5, 1e-6));
      expect(stats.modelId, equals('gemma-4-e2b'));
      expect(stats.peakRssBytes, equals(1048576));
      expect(stats.peakVramBytes, equals(2097152));
    });

    test(
        'prepareStreamRestart updates assistant modelBinding on resend/regenerate',
        () {
      final oldBinding = MessageModelBinding(
        modelId: 'gemma-4-e2b-it-4bit',
        backend: 'local',
        reason: 'initial',
        resolvedAtMs: 100,
      );
      final newBinding = MessageModelBinding(
        modelId: 'cloud:openai/gpt-4.1',
        backend: 'cloud',
        reason: 'manual_override',
        resolvedAtMs: 200,
      );
      final state = ChatState(
        conversationId: 'conv_1',
        messages: <ChatMessage>[
          ChatMessage(
            id: 'a1',
            role: MessageRole.assistant,
            content: 'stale answer',
            createdAt: DateTime.fromMillisecondsSinceEpoch(100),
            modelBinding: oldBinding,
          ),
        ],
      );
      final restarted =
          state.prepareStreamRestart('a1', modelBinding: newBinding);
      expect(restarted.messages.single.content, isEmpty);
      expect(restarted.messages.single.modelBinding?.modelId,
          equals('cloud:openai/gpt-4.1'));
      expect(restarted.messages.single.modelBinding?.backend, equals('cloud'));
    });

    test(
        'ToolCallCard skips incomplete/errored/zero-delta edits and deduplicates re-edits',
        () {
      const runningWrite = ToolExecution(
        id: 't1',
        name: 'file_write',
        rawArgs: '{"path":"src/app.ts","content":"const x = 1;"}',
        lifecycle: ToolLifecycleState.running,
      );
      const erroredWrite = ToolExecution(
        id: 't2',
        name: 'file_write',
        rawArgs: '{"path":"src/app.ts","content":"const x = 1;"}',
        lifecycle: ToolLifecycleState.done,
        isError: true,
        resultPreview: '+const x = 1;',
      );
      const zeroDeltaWrite = ToolExecution(
        id: 't3',
        name: 'file_write',
        rawArgs: '{"path":"src/app.ts"}',
        lifecycle: ToolLifecycleState.done,
        resultPreview: 'Wrote file successfully',
      );
      const edit1 = ToolExecution(
        id: 't4',
        name: 'edit_file',
        rawArgs: '{"path":"./src/app.ts"}',
        lifecycle: ToolLifecycleState.done,
        resultPreview: '-const x = 1;\n+const x = 2;',
      );
      const edit2 = ToolExecution(
        id: 't5',
        name: 'edit_file',
        rawArgs: '{"path":"src/app.ts"}',
        lifecycle: ToolLifecycleState.done,
        resultPreview: '-const x = 2;\n+const x = 3;',
      );
      expect(ToolCallCard.resolveFileChangeSet(runningWrite), isNull);
      expect(ToolCallCard.resolveFileChangeSet(erroredWrite), isNull);
      expect(ToolCallCard.resolveFileChangeSet(zeroDeltaWrite), isNull);

      final changes = ToolCallCard.extractConversationChanges([
        (
          turnId: 'turn_1',
          createdAt: DateTime.fromMillisecondsSinceEpoch(1000),
          tools: const <ToolExecution>[
            runningWrite,
            erroredWrite,
            zeroDeltaWrite,
            edit1,
            edit2,
          ],
        ),
      ]);
      expect(changes, hasLength(1));
      expect(changes.single.hunks, hasLength(2));
    });

    test(
        'SettingsState enables Android foreground service permission by default',
        () {
      const defaults = SettingsState();
      expect(defaults.backgroundServicePermissionGranted, isTrue);
    });
  });
}
