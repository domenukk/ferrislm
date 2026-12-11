import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart' hide SlashCommandOutcome;
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeHttpTransport implements HttpTransport {
  final Future<HttpResponseData> Function(
    String method,
    Uri uri,
    String? body,
  ) handler;

  _FakeHttpTransport(this.handler);

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) =>
      handler('GET', uri, null);

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      handler('POST', uri, body);

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      handler('PUT', uri, body);

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      const Stream<String>.empty();
}

String _partText(ContentPart part) =>
    part.maybeWhen(text: (String t) => t, orElse: () => '');

InMemoryWorkerRpcTransport _createTestWorkerTransport() {
  return InMemoryWorkerRpcTransport(
    onRequest: (
      Map<String, dynamic> rawReq,
      void Function(Map<String, dynamic> response) emit,
    ) async {
      final WorkerRequestMessage req = WorkerRequestMessage.fromJson(rawReq);
      switch (req) {
        case WorkerRequestInitialize():
          scheduleMicrotask(() {
            emit(
              const WorkerResponseMessage.initResult(success: true).toJson(),
            );
          });
        case WorkerRequestGenerate(
            :final int requestId,
            :final List<WorkerChatMessage> messages,
          ):
          String prompt = '';
          if (messages.isNotEmpty && messages.last.content.isNotEmpty) {
            final WorkerContentPart firstPart = messages.last.content.first;
            if (firstPart is WorkerContentPartText) {
              prompt = firstPart.text;
            }
          }
          scheduleMicrotask(() {
            emit(
              WorkerResponseMessage.tokenChunk(
                requestId: requestId,
                text: 'Assistant reply to: $prompt',
                isReasoning: false,
              ).toJson(),
            );
            emit(
              WorkerResponseMessage.finish(
                requestId: requestId,
                reason: 'stop',
              ).toJson(),
            );
          });
        case WorkerRequestListCachedOpfsModels(:final int requestId):
          scheduleMicrotask(() {
            emit(
              WorkerResponseMessage.cachedModelsList(
                requestId: requestId,
                models: const <WorkerOpfsCachedModelEntry>[],
              ).toJson(),
            );
          });
        case WorkerRequestProbe():
        case WorkerRequestAbort():
        case WorkerRequestDownloadHfModel():
        case WorkerRequestDeleteOpfsModel():
        case WorkerRequestRenderMarkdown():
        case WorkerRequestRenderHighlightedCode():
          break;
      }
    },
  );
}

void main() {
  group('L125.A.1 Backend Services & Trajectory Verification', () {
    test(
      '(a) WebGpuWorkerBackendService.sendMessage + loadMessagesPage populates '
      'real user & assistant MessageNodeDto entries in trajectory, and supports '
      'editMessage, regenerateMessage, renderMarkdownAst, respondToApproval, and setForeground',
      () async {
        WebGpuWorkerBackendService.workerStorage.clear();
        final InMemoryWorkerRpcTransport transport =
            _createTestWorkerTransport();
        final WebGpuWorkerBackendService worker = WebGpuWorkerBackendService(
          transport: transport,
          defaultModelId: 'Qwen/Qwen3-0.6B-GGUF',
        );
        addTearDown(() {
          worker.dispose();
          transport.dispose();
        });

        final String convId = await worker.createConversation('default');

        final List<TurnEvent> events = await worker
            .sendMessage(
              convId,
              input: const UserInput(
                text: 'Hello WebGPU',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        expect(events.whereType<TurnCompleted>(), isNotEmpty);

        final TrajectoryPage page = await worker.loadMessagesPage(
          convId,
          limit: 20,
        );
        expect(page.messages.length, equals(2));
        expect(page.messages[0].role, equals(Role.user));
        expect(
          _partText(page.messages[0].content.first),
          equals('Hello WebGPU'),
        );
        expect(page.messages[1].role, equals(Role.assistant));
        expect(
          _partText(page.messages[1].content.first),
          equals('Assistant reply to: Hello WebGPU'),
        );

        final TrajectoryMessage? fullMsg = await worker.loadMessageFullPayload(
          convId,
          page.messages[1].id.field0,
        );
        expect(fullMsg, isNotNull);
        expect(
          _partText(fullMsg!.content.first),
          equals('Assistant reply to: Hello WebGPU'),
        );

        // Verify editMessage updates _trajectoryByConversation
        await worker
            .editMessage(convId, page.messages[0].id.field0, 'Edited prompt')
            .toList();
        final TrajectoryPage editedPage = await worker.loadMessagesPage(
          convId,
          limit: 20,
        );
        expect(editedPage.messages.length, equals(2));
        expect(
          _partText(editedPage.messages[0].content.first),
          equals('Edited prompt'),
        );
        expect(
          _partText(editedPage.messages[1].content.first),
          equals('Assistant reply to: Edited prompt'),
        );

        // Verify regenerateMessage updates _trajectoryByConversation
        await worker
            .regenerateMessage(convId, editedPage.messages[1].id.field0)
            .toList();
        final TrajectoryPage regenPage = await worker.loadMessagesPage(
          convId,
          limit: 20,
        );
        expect(regenPage.messages.length, equals(2));
        expect(
          _partText(regenPage.messages[0].content.first),
          equals('Edited prompt'),
        );
        expect(
          _partText(regenPage.messages[1].content.first),
          equals('Assistant reply to: Edited prompt'),
        );

        // Verify renderMarkdownAst delegates to RustMarkdownBridge.parse(md)
        final Map<String, Object?> ast = await worker.renderMarkdownAst(
          '# Heading\n\nParagraph text',
        );
        expect(ast['blocks'], greaterThan(0));

        // Verify respondToApproval and setForeground persist state
        await worker.respondToApproval(
          'approval-42',
          ApprovalDecision.allowOnce,
        );
        expect(
          worker.approvalDecisions['approval-42'],
          equals(ApprovalDecision.allowOnce),
        );
        await worker.setForeground(convId);
        expect(worker.foregroundConversationId, equals(convId));
        expect(
          WebGpuWorkerBackendService.workerStorage['conversations'],
          isNotNull,
        );
        expect(
          WebGpuWorkerBackendService.workerStorage['trajectories'],
          isNotNull,
        );
      },
    );

    test(
      '(b) resolveWorkspaceService(remoteBackend) returns BackendWorkspaceService '
      'instead of UnavailableWorkspaceService',
      () async {
        final _FakeHttpTransport transport = _FakeHttpTransport(
          (String method, Uri uri, String? body) async {
            if (uri.path.endsWith('/v1/flm/workspace/read_file')) {
              return HttpResponseData(
                statusCode: 200,
                body:
                    jsonEncode(<String, dynamic>{'content': 'fn main() {}\n'}),
              );
            }
            return HttpResponseData(
              statusCode: 200,
              body: jsonEncode(<String, dynamic>{'ok': true}),
            );
          },
        );

        final RemoteBackendService remoteBackend = RemoteBackendService(
          baseUrl: 'http://localhost:8080',
          transport: transport,
        );

        final WorkspaceService ws = resolveWorkspaceService(remoteBackend);
        expect(ws, isA<BackendWorkspaceService>());
        expect(ws, isNot(isA<UnavailableWorkspaceService>()));

        final List<WorkspaceRoot> roots = await ws.roots();
        expect(roots, isNotEmpty);
        final WorkspaceFileContent file = await ws.readFile(
          roots.first.id,
          'main.rs',
          maxBytes: 4096,
        );
        expect(file.text, equals('fn main() {}\n'));
      },
    );

    test(
      '(c) FrbBackendService, RemoteBackendService, and WebGpuWorkerBackendService '
      'implement SlashCapableBackendService and HubSearchCapableBackendService',
      () async {
        final FrbBackendService frb = FrbBackendService();
        final RemoteBackendService remote = RemoteBackendService(
          baseUrl: 'http://localhost:8080',
          transport: _FakeHttpTransport(
            (String method, Uri uri, String? body) async {
              if (uri.path.endsWith('/v1/flm/slash')) {
                return HttpResponseData(
                  statusCode: 200,
                  body: jsonEncode(<String, dynamic>{
                    'kind': 'message',
                    'text': 'Remote slash output for $body',
                  }),
                );
              }
              if (uri.path.endsWith('/v1/flm/hub/search')) {
                return HttpResponseData(
                  statusCode: 200,
                  body: jsonEncode(<Map<String, dynamic>>[
                    <String, dynamic>{
                      'repo_id': 'Qwen/Qwen3-4B-Instruct',
                      'parameter_count': 4000000000,
                    },
                  ]),
                );
              }
              return const HttpResponseData(statusCode: 200, body: '{}');
            },
          ),
        );
        final InMemoryWorkerRpcTransport workerTransport =
            _createTestWorkerTransport();
        final WebGpuWorkerBackendService webgpu = WebGpuWorkerBackendService(
          transport: workerTransport,
        );
        addTearDown(() {
          webgpu.dispose();
          workerTransport.dispose();
        });

        expect(frb, isA<SlashCapableBackendService>());
        expect(frb, isA<HubSearchCapableBackendService>());
        expect(remote, isA<SlashCapableBackendService>());
        expect(remote, isA<HubSearchCapableBackendService>());
        expect(webgpu, isA<SlashCapableBackendService>());
        expect(webgpu, isA<HubSearchCapableBackendService>());

        // Verify RemoteBackendService slash & hub search endpoints
        final SlashCommandOutcome slashOut = await remote.executeSlashCommand(
          'conv-1',
          '/custom_remote_cmd',
        );
        expect(slashOut, isA<SlashOutcomeMessage>());
        expect(
          (slashOut as SlashOutcomeMessage).text,
          contains('Remote slash output'),
        );

        final List<HubModelSummaryDto> hubResults =
            await remote.searchHubModels(
          const HubSearchRequestDto(query: 'qwen3', limit: 5),
        );
        expect(hubResults, isNotEmpty);
        expect(
          hubResults.map((HubModelSummaryDto m) => m.repoId),
          contains('Qwen/Qwen3-4B-Instruct'),
        );

        // Verify uninitialized FrbBackendService.respondToQuestion fails loudly (`L181.D`)
        await expectLater(
          frb.respondToQuestion(
            'question-uninit',
            'Should fail before init',
            questionId: 'question-uninit',
          ),
          throwsA(isA<FrbBackendUninitializedException>()),
        );
        addTearDown(() {
          FrbBackendService.pendingQuestionAnswers.remove('question-uninit');
          FrbBackendService.pendingQuestionAnswers.remove('question-99');
        });

        // Verify bound FrbBackendService.respondToQuestion dispatches via FFI and stores question answers
        final List<String> dispatchedSlashCommands = <String>[];
        final FrbBackendFfiBindings baseBindings =
            createDefaultFrbBackendFfiBindings();
        final FrbBackendService boundFrb = FrbBackendService(
          ffiBindings: FrbBackendFfiBindings(
            isInitialized: () => true,
            executeSlashCommandJson: ({
              required String convId,
              required String command,
            }) async {
              dispatchedSlashCommands.add('$convId::$command');
              return jsonEncode(<String, Object?>{
                'kind': 'message',
                'text': 'Recorded answer for $convId',
              });
            },
            runModelBenchmarkStream: baseBindings.runModelBenchmarkStream,
            cancelActiveModelBenchmark: baseBindings.cancelActiveModelBenchmark,
            searchHuggingfaceHub: baseBindings.searchHuggingfaceHub,
            inspectHuggingfaceRepoCompatibility:
                baseBindings.inspectHuggingfaceRepoCompatibility,
          ),
        );
        await boundFrb.respondToQuestion(
          'question-99',
          'Proceed with refactor',
          questionId: 'question-99',
        );
        expect(
          FrbBackendService.pendingQuestionAnswers['question-99'],
          equals('Proceed with refactor'),
        );
        expect(
          dispatchedSlashCommands,
          equals(<String>[
            'question-99::/answer question-99 Proceed with refactor'
          ]),
        );
      },
    );

    test(
      '(d) WebGpuWorkerConversationStore.fork truncates at fromMessageId and isolates '
      'inner history maps from parent mutations',
      () async {
        final Map<String, Object?> rawStorage = <String, Object?>{};
        final WebGpuWorkerConversationStore store =
            WebGpuWorkerConversationStore(rawStorage);
        final String convId = await store.create('assistant');
        store.recordUserTurn(
          convId: convId,
          promptText: 'First user prompt',
          userMsgId: 'msg_1',
          targetModel: 'qwen3',
        );
        store.recordUserTurn(
          convId: convId,
          promptText: 'Second user prompt',
          userMsgId: 'msg_2',
          targetModel: 'qwen3',
        );
        store.recordUserTurn(
          convId: convId,
          promptText: 'Third user prompt',
          userMsgId: 'msg_3',
          targetModel: 'qwen3',
        );

        final String forkId = await store.fork(
          id: convId,
          fromMessageId: 'msg_2',
          title: 'Forked at msg_2',
        );
        final ConversationSummary forkSummary = await store.get(forkId);
        expect(forkSummary.messageCount, equals(BigInt.from(2)));

        final TrajectoryPage forkPage = await store.loadMessagesPage(
          forkId,
          limit: 10,
        );
        expect(forkPage.messages.length, equals(2));
        expect(forkPage.messages[0].id.field0, equals('msg_1'));
        expect(forkPage.messages[1].id.field0, equals('msg_2'));

        // Mutate parent history map in place and verify fork history is unaffected.
        store.history[convId]![0]['content'] = 'MUTATED_PARENT_CONTENT';
        expect(
          store.history[forkId]![0]['content'],
          equals('First user prompt'),
        );
      },
    );

    test(
      '(e) WebGpuWorkerConversationStore and RemoteBackendService support '
      'exportConversation (JSON + Markdown) and full-text searchConversations over message bodies',
      () async {
        final Map<String, Object?> rawStorage = <String, Object?>{};
        final WebGpuWorkerConversationStore store =
            WebGpuWorkerConversationStore(rawStorage);
        final String convId = await store.create('assistant');
        store.rename(convId, 'Architecture Review');
        store.recordUserTurn(
          convId: convId,
          promptText:
              'Investigate the quantum entanglement cache invalidation bug.',
          userMsgId: 'msg_u1',
          targetModel: 'qwen3',
        );

        final Uint8List jsonBytes = await store.exportConversation(
          convId,
          ExportFormat.jsonl,
        );
        final Map<String, dynamic> decodedJson =
            jsonDecode(utf8.decode(jsonBytes)) as Map<String, dynamic>;
        expect(decodedJson['id'], equals(convId));
        expect(decodedJson['title'], equals('Architecture Review'));
        final List<dynamic> exportedMessages =
            decodedJson['messages'] as List<dynamic>;
        expect(exportedMessages.length, equals(1));
        expect(
          (exportedMessages.first as Map<String, dynamic>)['content'],
          contains('quantum entanglement'),
        );

        final Uint8List mdBytes = await store.exportConversation(
          convId,
          ExportFormat.markdown,
        );
        final String mdText = utf8.decode(mdBytes);
        expect(mdText, contains('# Architecture Review'));
        expect(mdText, contains('## user'));
        expect(mdText, contains('quantum entanglement'));

        final List<ConversationSearchResult> searchHits =
            await store.searchConversations('entanglement');
        expect(searchHits.length, equals(1));
        expect(searchHits.first.conversationId.field0, equals(convId));
        expect(searchHits.first.messageId?.field0, equals('msg_u1'));
        expect(searchHits.first.snippet, contains('quantum entanglement'));
        expect(searchHits.first.highlightOffsets, isNotEmpty);
      },
    );

    test(
      '(f) WebGpuWorkerScriptRunnerService.runScript loads file content from workspace VFS '
      'instead of passing req.relPath as source, and runScheduledTaskNow executes via runScript',
      () async {
        WebGpuWorkerBackendService.workerStorage.clear();
        final List<Map<String, dynamic>> toolCallRequests =
            <Map<String, dynamic>>[];
        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> rawReq,
            void Function(Map<String, dynamic> response) emit,
          ) async {
            if (rawReq['type'] == 'tool_call') {
              toolCallRequests.add(rawReq);
              final int reqId = (rawReq['request_id'] as num?)?.toInt() ?? 1;
              final Map<String, dynamic> params = Map<String, dynamic>.from(
                (rawReq['params'] as Map?) ?? const <String, dynamic>{},
              );
              final String scriptCode = (params['script'] ?? '').toString();
              scheduleMicrotask(() {
                emit(<String, dynamic>{
                  'type': 'tool_call_result',
                  'request_id': reqId,
                  'tool_name': 'run_script',
                  'status': 'ok',
                  'result': <String, dynamic>{
                    'status': 'ok',
                    'exit_code': 0,
                    'stdout': 'ran:$scriptCode',
                    'stderr': '',
                  },
                });
              });
            }
          },
        );
        final WebGpuWorkerBackendService backend = WebGpuWorkerBackendService(
          transport: transport,
          defaultModelId: 'Qwen/Qwen3-0.6B-GGUF',
        );
        addTearDown(() {
          backend.dispose();
          transport.dispose();
        });

        await backend.workspaceWriteFile(
          'scripts/hello_vfs.py',
          'print("hello from vfs file")',
        );

        final WebGpuWorkerScriptRunnerService runner =
            WebGpuWorkerScriptRunnerService(backend: backend);
        final List<ScriptRunEvent> events = await runner
            .runScript(
              const RunScriptRequest(
                rootId: 'opfs://workspace',
                relPath: 'scripts/hello_vfs.py',
                runner: ScriptRunner.embeddedPython,
                args: <String>[],
              ),
            )
            .toList();

        expect(toolCallRequests, isNotEmpty);
        final Map<String, dynamic> sentParams = Map<String, dynamic>.from(
          toolCallRequests.last['params'] as Map,
        );
        expect(
          sentParams['script'],
          equals('print("hello from vfs file")'),
        );
        expect(
          events.whereType<ScriptRunEvent_Stdout>().map((e) => e.line),
          contains('ran:print("hello from vfs file")'),
        );

        final ScheduledScriptTask scheduled = await runner.scheduleScriptTask(
          ScheduleScriptRequest(
            label: 'VFS Check',
            script: const RunScriptRequest(
              rootId: 'opfs://workspace',
              relPath: 'scripts/hello_vfs.py',
              runner: ScriptRunner.embeddedPython,
              args: <String>[],
            ),
            spec: ScheduleSpec.delaySeconds(seconds: BigInt.from(60)),
          ),
        );
        final ScriptRunSummary summary = await runner.runScheduledTaskNow(
          scheduled.taskId,
        );
        expect(
          summary.stdoutTail,
          contains('ran:print("hello from vfs file")'),
        );
      },
    );
  });
}
