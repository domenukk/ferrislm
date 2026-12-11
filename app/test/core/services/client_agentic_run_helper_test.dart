import 'dart:async';
import 'dart:convert';

import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/client_agentic_run_helper.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';
import 'package:flutter_test/flutter_test.dart';

RunSpec _buildRunSpec(String convId, {String? parentRunId}) => RunSpec(
      conversation: ConversationId(field0: convId),
      branch: const BranchId(field0: 'main'),
      model: const ModelRef(backend: 'local', model: 'qwen3-0.6b'),
      priority: RunPriority.interactive,
      mode: SessionExecutionMode.standard,
      parent: parentRunId != null ? RunId(field0: parentRunId) : null,
    );

UserInput _buildInput(String text) => UserInput(
      text: text,
      attachments: const <AttachmentRef>[],
      lineComments: const <LineCommentAnchor>[],
      inputProvenance: InputProvenance.typed,
    );

void main() {
  group('ClientAgenticRunHelper', () {
    test('extractToolCalls parses single and multiple tool_call blocks', () {
      const String reply = 'Let me check the workspace.\n'
          '<tool_call>{"name": "list_dir", "arguments": {"path": "/workspace"}}</tool_call>\n'
          '<tool_call>{"name": "read_file", "arguments": "{\\"path\\": \\"README.md\\"}"}</tool_call>';
      final List<ClientParsedToolCall> calls =
          ClientAgenticRunHelper.extractToolCalls(reply);
      expect(calls, hasLength(2));
      expect(calls[0].name, 'list_dir');
      expect(calls[0].arguments, <String, Object?>{'path': '/workspace'});
      expect(calls[1].name, 'read_file');
      expect(calls[1].arguments, <String, Object?>{'path': 'README.md'});
    });

    test(
      'startRun executes multi-step <tool_call> loop and updates RunSnapshot to completed',
      () async {
        final ClientAgenticRunHelper helper = ClientAgenticRunHelper();
        final List<String> sentPrompts = <String>[];

        Stream<TurnEvent> sendTurn(String convId, UserInput stepInput) async* {
          sentPrompts.add(stepInput.text);
          final int stepNum = sentPrompts.length;
          yield TurnStarted(
            turnId: 'turn_$stepNum',
            messageId: 'msg_$stepNum',
          );
          if (stepNum == 1) {
            yield const TextDelta(
              'Running tool: <tool_call>{"name": "workspace_roots", "arguments": {}}</tool_call>',
            );
          } else {
            yield const TextDelta('Workspace root is /workspace.');
          }
          yield const TurnStatsSampled(
            tokensPerSecond: 42.5,
            ttftMs: 12.0,
            interTokenLatencyMs: 20.0,
          );
          yield const TurnCompleted(
            promptTokens: 10,
            completionTokens: 8,
            tokensPerSecond: 42.5,
            ttftMs: 12.0,
          );
        }

        final List<TurnEvent> events = await helper
            .startRun(
              spec: _buildRunSpec('conv_1'),
              input: _buildInput('Inspect workspace'),
              sendTurn: sendTurn,
              executeToolCall: (ClientParsedToolCall call) async =>
                  '{"roots":["/workspace"]}',
            )
            .toList();

        expect(sentPrompts, hasLength(2));
        expect(
          sentPrompts[1],
          contains('<tool_response name="workspace_roots">'),
        );
        expect(events.whereType<ToolCallStarted>(), hasLength(1));
        expect(events.whereType<ToolCallCompleted>(), hasLength(1));

        final RunSnapshot? snap = helper.getRun('run_conv_1_1');
        expect(snap, isNotNull);
        expect(snap!.status, const RunStatus.completed());
        expect(snap.promptTokens, 20);
        expect(snap.completionTokens, 16);
        expect(snap.ttftMs, 12.0);
        expect(snap.tokPerSec, 42.5);
      },
    );

    test('stopRun marks active run stopped and invokes onStopTurn callback',
        () async {
      final ClientAgenticRunHelper helper = ClientAgenticRunHelper();
      String? stoppedTurnId;

      Stream<TurnEvent> sendTurn(String convId, UserInput stepInput) async* {
        yield const TurnStarted(turnId: 'turn_live', messageId: 'msg_live');
        await helper.stopRun(
          'run_conv_stop_1',
          onStopTurn: (String? turnId) async {
            stoppedTurnId = turnId;
          },
        );
        yield const TextDelta('partial');
      }

      await helper
          .startRun(
            spec: _buildRunSpec('conv_stop'),
            input: _buildInput('Stop me'),
            sendTurn: sendTurn,
          )
          .toList();

      expect(stoppedTurnId, 'turn_live');
      final RunSnapshot? snap = helper.getRun('run_conv_stop_1');
      expect(snap, isNotNull);
      expect(snap!.status, const RunStatus.stopped());
    });

    test('computeSwarmActivitySummary aggregates active and queued runs', () {
      final BigInt now = BigInt.from(1700000000);
      final List<RunSnapshot> runs = <RunSnapshot>[
        RunSnapshot(
          id: const RunId(field0: 'r1'),
          spec: _buildRunSpec('c1'),
          status: const RunStatus.running(),
          createdAt: now,
          updatedAt: now,
          promptTokens: 10,
          completionTokens: 20,
          tokPerSec: 30.0,
        ),
        RunSnapshot(
          id: const RunId(field0: 'r2'),
          spec: _buildRunSpec('c2', parentRunId: 'r1'),
          status: const RunStatus.queued(position: 0),
          createdAt: now,
          updatedAt: now,
          promptTokens: 0,
          completionTokens: 0,
        ),
      ];
      final SwarmActivitySummary summary =
          ClientAgenticRunHelper.computeSwarmActivitySummary(runs);
      expect(summary.activeRuns, 2);
      expect(summary.queuedRuns, 1);
      expect(summary.aggregateTokPerSec, 30.0);
      expect(summary.displayLabel, '2 agents · 30.0 tok/s');
    });

    test(
      'extractToolCallsOutcome parses XML <function=...> calls and flags malformed JSON blocks',
      () {
        const String reply =
            '<tool_call><function=read_file><parameter=path>/workspace/main.rs</parameter></function></tool_call>\n'
            '<tool_call>{broken_json</tool_call>';
        final ClientToolCallParseOutcome outcome =
            ClientAgenticRunHelper.extractToolCallsOutcome(reply);
        expect(outcome.calls, hasLength(1));
        expect(outcome.calls.first.name, 'read_file');
        expect(outcome.calls.first.arguments['path'], '/workspace/main.rs');
        expect(outcome.malformedBlocks, hasLength(1));
      },
    );

    test(
      'startRun retries once with <tool_error> on malformed <tool_call> and enforces nudge-first LoopDetector',
      () async {
        final ClientAgenticRunHelper helper = ClientAgenticRunHelper();
        final List<String> sentPrompts = <String>[];

        Stream<TurnEvent> sendTurn(String convId, UserInput stepInput) async* {
          sentPrompts.add(stepInput.text);
          final int stepNum = sentPrompts.length;
          yield TurnStarted(turnId: 't_$stepNum', messageId: 'm_$stepNum');
          if (stepNum == 1) {
            yield const TextDelta('<tool_call>{not valid json}</tool_call>');
          } else if (stepNum == 2 || stepNum == 3 || stepNum == 4) {
            yield const TextDelta(
              '<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>',
            );
          }
          yield const TurnCompleted(
            promptTokens: 5,
            completionTokens: 5,
            tokensPerSecond: 10.0,
            ttftMs: 5.0,
          );
        }

        await helper
            .startRun(
              spec: _buildRunSpec('conv_loop'),
              input: _buildInput('Read a.txt'),
              sendTurn: sendTurn,
              executeToolCall: (ClientParsedToolCall call) async =>
                  '{"status":"ok","content":"hello"}',
              maxSteps: 6,
            )
            .toList();

        // Step 1: malformed -> Step 2: <tool_error> -> fresh read_file
        // Step 3: repeat 1 -> nudge (<loop_nudge>)
        // Step 4: repeat 2 -> abort loop before executing 3rd time
        expect(sentPrompts, hasLength(4));
        expect(sentPrompts[1], contains('<tool_error>'));
        expect(sentPrompts[3], contains('<loop_nudge>'));
      },
    );

    test(
      'BackendServiceSlashAndRuntimeCatalog serializes non-empty SSOT descriptors',
      () {
        final List<Object?> slash = jsonDecode(
          BackendServiceSlashAndRuntimeCatalog
              .canonicalSlashCommandDescriptorsJson(),
        ) as List<Object?>;
        final List<Object?> tools = jsonDecode(
          BackendServiceSlashAndRuntimeCatalog
              .canonicalBuiltinToolDescriptorsJson(),
        ) as List<Object?>;
        final List<Object?> thinking = jsonDecode(
          BackendServiceSlashAndRuntimeCatalog
              .canonicalThinkingModeDescriptorsJson(),
        ) as List<Object?>;
        expect(slash, isNotEmpty);
        expect(tools, isNotEmpty);
        expect(thinking, hasLength(4));
      },
    );

    test(
      'recordToolCallTraffic and getMcpTrafficLogs record outbound/inbound JSON-RPC frames with serverId filtering and limit',
      () {
        final ClientAgenticRunHelper helper = ClientAgenticRunHelper();
        helper.recordToolCallTraffic(
          toolName: 'read_file',
          params: const <String, Object?>{'path': '/workspace/a.txt'},
          result: const <String, Object?>{'status': 'ok', 'content': 'alpha'},
          latencyMs: 12,
        );
        helper.recordToolCallTraffic(
          toolName: 'mcp__github__list_issues',
          params: const <String, Object?>{'repo': 'edge0-rs'},
          result: const <String, Object?>{'issues': <Object?>[]},
          latencyMs: 35,
        );

        final allLogs = helper.getMcpTrafficLogs();
        expect(allLogs, hasLength(4));
        expect(allLogs[0].serverId, 'flm-web-worker');
        expect(allLogs[0].direction.name, 'outbound');
        expect(allLogs[1].direction.name, 'inbound');
        expect(allLogs[1].latencyMs, 12);

        final ghLogs = helper.getMcpTrafficLogs(serverId: 'github');
        expect(ghLogs, hasLength(2));
        expect(ghLogs.first.method, 'tools/call (mcp__github__list_issues)');
        expect(ghLogs.last.latencyMs, 35);

        final limited = helper.getMcpTrafficLogs(limit: 1);
        expect(limited, hasLength(1));
        expect(limited.single.serverId, 'github');
      },
    );
  });

  group('ClientTurnQueueManager', () {
    test('queues, edits, reorders, pauses, resumes, and clears items', () {
      final ClientTurnQueueManager qm = ClientTurnQueueManager();
      final int len1 = qm.queueMessage(
        'c1',
        QueuedMessageItem(
          queueId: 'q1',
          kind: const QueueItemKind.nextTurn(),
          promptText: 'first',
          attachmentIds: const <String>[],
          createdAtMs: PlatformInt64Util.from(1),
        ),
      );
      final int len2 = qm.queueMessage(
        'c1',
        QueuedMessageItem(
          queueId: 'q2',
          kind: const QueueItemKind.taskStep(stepIndex: 0, totalSteps: 2),
          promptText: 'second',
          attachmentIds: const <String>[],
          createdAtMs: PlatformInt64Util.from(2),
        ),
      );
      expect(len1, 1);
      expect(len2, 2);
      expect(
        qm.editQueuedMessage('c1', 'q1', 'first-edited', const <String>[]),
        isTrue,
      );
      expect(qm.getQueue('c1').items.first.promptText, 'first-edited');
      expect(qm.reorderQueue('c1', 0, 2), isTrue);
      expect(qm.getQueue('c1').items.first.queueId, 'q2');
      qm.pauseQueue('c1', onError: true);
      expect(qm.getQueue('c1').state, QueueState.pausedOnError);
      qm.resumeQueue('c1');
      expect(qm.getQueue('c1').state, QueueState.active);
      expect(qm.removeQueuedMessage('c1', 'q2')?.queueId, 'q2');
      qm.clearQueue('c1');
      expect(qm.getQueue('c1').items, isEmpty);
    });
  });
}
