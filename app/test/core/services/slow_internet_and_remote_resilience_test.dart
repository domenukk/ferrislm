import 'dart:async';
import 'dart:io';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_test/flutter_test.dart';

final class _RecordedSseAttempt {
  final Uri uri;
  final Map<String, String> headers;
  final String? body;

  const _RecordedSseAttempt({
    required this.uri,
    required this.headers,
    required this.body,
  });
}

final class _SlowInternetHttpTransport implements HttpTransport {
  final List<_RecordedSseAttempt> sseAttempts = <_RecordedSseAttempt>[];
  final List<String> controlActions = <String>[];
  final Stream<String> Function(int attemptIndex, Map<String, String> headers)
      onStreamSse;
  final Future<HttpResponseData> Function(Uri uri)? onGet;

  _SlowInternetHttpTransport({
    required this.onStreamSse,
    this.onGet,
  });

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) {
    if (onGet != null) {
      return onGet!(uri);
    }
    return Future<HttpResponseData>.value(
      const HttpResponseData(statusCode: 200, body: '{"data":[]}'),
    );
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    if (uri.path.endsWith('/v1/chat/completions/control') && body != null) {
      controlActions.add(body);
    }
    return const HttpResponseData(statusCode: 200, body: '{"ok":true}');
  }

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      const HttpResponseData(statusCode: 200, body: '{"ok":true}');

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    final Map<String, String> capturedHeaders =
        Map<String, String>.from(headers ?? const <String, String>{});
    final int attemptIndex = sseAttempts.length;
    sseAttempts.add(
      _RecordedSseAttempt(
        uri: uri,
        headers: capturedHeaders,
        body: body,
      ),
    );
    return onStreamSse(attemptIndex, capturedHeaders);
  }
}

UserInput _userInput(String text) => UserInput(
      text: text,
      attachments: const <AttachmentRef>[],
      lineComments: const <LineCommentAnchor>[],
      inputProvenance: InputProvenance.typed,
    );

void main() {
  group('RemoteBackendChatStreamer slow-internet & reconnection resilience',
      () {
    test(
      'survives slow TTFT via : keepalive heartbeats, reconnects with '
      'Last-Event-ID + x-flm-resume-completion-id + x-flm-session on mid-stream '
      'TCP drop, and deduplicates replayed SSE sequence frames',
      () async {
        final _SlowInternetHttpTransport transport = _SlowInternetHttpTransport(
          onStreamSse: (int attemptIndex, Map<String, String> headers) async* {
            if (attemptIndex == 0) {
              // Simulate slow TTFT prefill exceeding the 60ms per-chunk inactivity
              // timeout in total wall-clock time (3 x 35ms = 105ms > 60ms),
              // kept alive by `: keepalive` comments every 35ms.
              for (int i = 0; i < 3; i++) {
                await Future<void>.delayed(const Duration(milliseconds: 35));
                yield ': keepalive';
              }
              yield 'id: chatcmpl-slow-99:1';
              yield 'data: {"id":"chatcmpl-slow-99","choices":[{"delta":{"reasoning_content":"Plan... "}}]}';
              await Future<void>.delayed(const Duration(milliseconds: 25));
              yield 'id: chatcmpl-slow-99:2';
              yield 'data: {"id":"chatcmpl-slow-99","choices":[{"delta":{"content":"Hello "}}]}';
              await Future<void>.delayed(const Duration(milliseconds: 25));
              yield 'id: chatcmpl-slow-99:3';
              yield 'data: {"id":"chatcmpl-slow-99","choices":[{"delta":{"content":"slow "}}]}';
              // Simulate mid-stream TCP connection drop before [DONE]
              throw const SocketException('Connection reset by peer');
            }

            // Attempt 1: Server receives Last-Event-ID: chatcmpl-slow-99:3,
            // replays frame 3 (which client must deduplicate) and streams frame 4 + [DONE].
            yield 'id: chatcmpl-slow-99:3';
            yield 'data: {"id":"chatcmpl-slow-99","choices":[{"delta":{"content":"slow "}}]}';
            await Future<void>.delayed(const Duration(milliseconds: 25));
            yield 'id: chatcmpl-slow-99:4';
            yield 'data: {"id":"chatcmpl-slow-99","choices":[{"delta":{"content":"world!"}}],"usage":{"prompt_tokens":14}}';
            yield 'data: [DONE]';
          },
        );

        final RemoteBackendService service = RemoteBackendService(
          baseUrl: 'http://remote-slow.test:8080',
          bearerToken: 'secret-token',
          transport: transport,
          streamInactivityTimeout: const Duration(milliseconds: 60),
          initialReconnectDelay: const Duration(milliseconds: 15),
          maxReconnectDelay: const Duration(milliseconds: 50),
          maxReconnectAttempts: 3,
        );

        final String conv = await service.createConversation('default');
        final List<TurnEvent> events =
            await service.send(conv, _userInput('Test slow link')).toList();

        expect(events.whereType<TurnFailed>(), isEmpty);
        expect(
          events.whereType<ReasoningDelta>().map((ReasoningDelta e) => e.text),
          equals(<String>['Plan... ']),
        );
        expect(
          events.whereType<TextDelta>().map((TextDelta e) => e.text).join(),
          equals('Hello slow world!'),
          reason: 'Replayed frame 3 must be deduplicated on reconnect',
        );
        final TurnCompleted completed =
            events.whereType<TurnCompleted>().single;
        expect(completed.promptTokens, equals(14));
        expect(completed.completionTokens, equals(3));

        expect(transport.sseAttempts.length, equals(2));
        final Map<String, String> firstHeaders =
            transport.sseAttempts[0].headers;
        expect(
          firstHeaders[RemoteBackendProtocol.headerFlmSession],
          equals(conv),
        );
        expect(
          firstHeaders.containsKey(RemoteBackendProtocol.headerLastEventId),
          isFalse,
        );

        final Map<String, String> reconnectHeaders =
            transport.sseAttempts[1].headers;
        expect(
          reconnectHeaders[RemoteBackendProtocol.headerFlmSession],
          equals(conv),
        );
        expect(
          reconnectHeaders[RemoteBackendProtocol.headerLastEventId],
          equals('chatcmpl-slow-99:3'),
        );
        expect(
          reconnectHeaders[RemoteBackendProtocol.headerResumeCompletionId],
          equals('chatcmpl-slow-99'),
        );
      },
    );

    test(
      'inactivity watchdog triggers reconnect when a stream stalls silently '
      'mid-turn, and stop() cancels immediately during a stalled stream or backoff',
      () async {
        final Completer<void> neverCompletes = Completer<void>();
        final _SlowInternetHttpTransport transport = _SlowInternetHttpTransport(
          onStreamSse: (int attemptIndex, Map<String, String> headers) async* {
            if (attemptIndex == 0) {
              yield 'id: chatcmpl-stall-1:1';
              yield 'data: {"id":"chatcmpl-stall-1","choices":[{"delta":{"content":"First "}}]}';
              // Stall silently without sending [DONE] or keepalives
              await neverCompletes.future;
            } else {
              // Second attempt also stalls so we can test instant stop() cancellation
              await neverCompletes.future;
            }
          },
        );

        final RemoteBackendService service = RemoteBackendService(
          baseUrl: 'http://remote-stall.test:8080',
          transport: transport,
          streamInactivityTimeout: const Duration(milliseconds: 45),
          initialReconnectDelay: const Duration(milliseconds: 500),
          maxReconnectDelay: const Duration(seconds: 5),
          maxReconnectAttempts: 3,
        );

        final String conv = await service.createConversation('default');
        final Completer<String> startedTurn = Completer<String>();
        final Completer<void> firstDelta = Completer<void>();
        final Completer<void> streamDone = Completer<void>();
        final List<TurnEvent> events = <TurnEvent>[];

        final StreamSubscription<TurnEvent> sub =
            service.send(conv, _userInput('Stall and stop')).listen(
          (TurnEvent ev) {
            events.add(ev);
            if (ev is TurnStarted && !startedTurn.isCompleted) {
              startedTurn.complete(ev.turnId);
            } else if (ev is TextDelta && !firstDelta.isCompleted) {
              firstDelta.complete();
            }
          },
          onDone: () {
            if (!streamDone.isCompleted) streamDone.complete();
          },
        );

        final String turnId = await startedTurn.future;
        await firstDelta.future;

        // Wait 65ms so the 45ms inactivity watchdog trips on attempt 0 and enters
        // the 500ms reconnect backoff sleep.
        await Future<void>.delayed(const Duration(milliseconds: 65));

        final Stopwatch stopWatch = Stopwatch()..start();
        await service.stop(turnId);
        await streamDone.future.timeout(const Duration(milliseconds: 150));
        stopWatch.stop();
        await sub.cancel();

        expect(
          stopWatch.elapsedMilliseconds,
          lessThan(150),
          reason:
              'stop() must abort stalled SSE stream / reconnect backoff immediately',
        );
        expect(events.whereType<TurnFailed>(), isEmpty);
        expect(
          events.whereType<TextDelta>().map((TextDelta e) => e.text).join(),
          equals('First '),
        );
      },
    );

    test(
      'cancelDownload immediately aborts a slow RemoteBackendService.downloadModel probe',
      () async {
        final Completer<HttpResponseData> stalledModelsGet =
            Completer<HttpResponseData>();
        final _SlowInternetHttpTransport transport = _SlowInternetHttpTransport(
          onStreamSse: (int _, Map<String, String> __) =>
              const Stream<String>.empty(),
          onGet: (Uri _) => stalledModelsGet.future,
        );

        final RemoteBackendService service = RemoteBackendService(
          baseUrl: 'http://remote-slow.test:8080',
          transport: transport,
        );

        final Completer<void> doneCompleter = Completer<void>();
        final List<DownloadProgress> events = <DownloadProgress>[];
        final StreamSubscription<DownloadProgress> sub =
            service.downloadModel('cloud-model-1').listen(
          events.add,
          onDone: () {
            if (!doneCompleter.isCompleted) doneCompleter.complete();
          },
        );

        await Future<void>.delayed(const Duration(milliseconds: 20));
        final bool cancelled = await service.cancelDownload('cloud-model-1');
        expect(cancelled, isTrue);
        await doneCompleter.future.timeout(const Duration(milliseconds: 100));
        await sub.cancel();
        expect(events, isEmpty);
      },
    );

    test(
      'openAiCompatible dialect dynamically upgrades to Last-Event-ID + '
      'x-flm-resume-completion-id when flm-serve emits structured id: <cid>:<seq> '
      'for non-flm model slugs (qwen3.5-0.8b)',
      () async {
        final _SlowInternetHttpTransport transport = _SlowInternetHttpTransport(
          onStreamSse: (int attemptIndex, Map<String, String> headers) async* {
            if (attemptIndex == 0) {
              yield ': flm-completion-id=chatcmpl-qwen-dyn';
              yield 'id: chatcmpl-qwen-dyn:0';
              yield 'data: {"id":"chatcmpl-qwen-dyn","choices":[{"delta":{"content":"Qwen "}}]}';
              throw const SocketException('Cellular link handover reset');
            }
            yield 'id: chatcmpl-qwen-dyn:0';
            yield 'data: {"id":"chatcmpl-qwen-dyn","choices":[{"delta":{"content":"Qwen "}}]}';
            yield 'id: chatcmpl-qwen-dyn:1';
            yield 'data: {"id":"chatcmpl-qwen-dyn","choices":[{"delta":{"content":"resumed!"}}],"usage":{"prompt_tokens":9}}';
            yield 'data: [DONE]';
          },
        );

        final RemoteBackendService service = RemoteBackendService(
          baseUrl: 'https://self-hosted-flm.example.com',
          providerWire: 'openai_compatible',
          defaultModel: 'qwen3.5-0.8b',
          bearerToken: 'tok-test',
          transport: transport,
          streamInactivityTimeout: const Duration(milliseconds: 80),
          initialReconnectDelay: const Duration(milliseconds: 10),
          maxReconnectDelay: const Duration(milliseconds: 40),
          maxReconnectAttempts: 3,
        );

        final String conv = await service.createConversation('default');
        final List<TurnEvent> events =
            await service.send(conv, _userInput('Dynamic flm-serve')).toList();

        expect(events.whereType<TurnFailed>(), isEmpty);
        expect(
          events.whereType<TextDelta>().map((TextDelta e) => e.text).join(),
          equals('Qwen resumed!'),
        );
        expect(transport.sseAttempts.length, equals(2));
        expect(
          transport.sseAttempts[0].headers
              .containsKey(RemoteBackendProtocol.headerFlmSession),
          isFalse,
          reason:
              'Initial openAiCompatible request must omit x-flm-* headers until server proves flm-serve replay support',
        );
        expect(
          transport
              .sseAttempts[1].headers[RemoteBackendProtocol.headerLastEventId],
          equals('chatcmpl-qwen-dyn:0'),
        );
        expect(
          transport.sseAttempts[1]
              .headers[RemoteBackendProtocol.headerResumeCompletionId],
          equals('chatcmpl-qwen-dyn'),
        );
      },
    );

    test(
      'retries attempt-1 transient SocketException and TimeoutException with bounded backoff before any activity arrives',
      () async {
        final _SlowInternetHttpTransport transport = _SlowInternetHttpTransport(
          onStreamSse: (int attemptIndex, Map<String, String> headers) async* {
            if (attemptIndex == 0) {
              throw const SocketException('3G cellular link reset');
            }
            if (attemptIndex == 1) {
              throw TimeoutException('Connect timeout on 3G radio wakeup');
            }
            yield 'data: {"id":"cmpl-3g","choices":[{"delta":{"content":"Recovered over 3G!"},"finish_reason":"stop"}]}';
            yield 'data: [DONE]';
          },
        );

        final RemoteBackendService service = RemoteBackendService(
          baseUrl: 'https://remote-3g.test',
          transport: transport,
          streamInactivityTimeout: const Duration(milliseconds: 100),
          initialReconnectDelay: const Duration(milliseconds: 5),
          maxReconnectDelay: const Duration(milliseconds: 20),
          maxReconnectAttempts: 3,
        );

        final String conv = await service.createConversation('default');
        final List<TurnEvent> events =
            await service.send(conv, _userInput('Hello over 3G')).toList();

        expect(transport.sseAttempts, hasLength(3));
        expect(events.whereType<TurnFailed>(), isEmpty);
        expect(
          events
              .whereType<TurnLivePhaseChanged>()
              .where(
                (TurnLivePhaseChanged e) =>
                    e.snapshot.kind == LiveRuntimePhaseKind.serverBackoffRetry,
              )
              .length,
          equals(2),
        );
        expect(
          events.whereType<TextDelta>().map((TextDelta e) => e.text).join(),
          equals('Recovered over 3G!'),
        );
        expect(events.whereType<TurnCompleted>(), hasLength(1));
      },
    );

    test(
      'retries transient HTTP 429/502/503 during mid-stream Last-Event-ID reconnect and preserves fatal 401/non-resumable safety',
      () async {
        final _SlowInternetHttpTransport resumableTransport =
            _SlowInternetHttpTransport(
          onStreamSse: (int attemptIndex, Map<String, String> headers) async* {
            if (attemptIndex == 0) {
              yield 'id: chatcmpl-cell-42:1';
              yield 'data: {"id":"chatcmpl-cell-42","choices":[{"delta":{"content":"Part 1 "}}]}';
              throw const SocketException('Tower handover');
            }
            if (attemptIndex == 1) {
              throw HttpResponseStatusException(
                uri: Uri.parse('http://remote-cell.test/v1/chat/completions'),
                statusCode: 502,
                body: 'Bad Gateway',
              );
            }
            if (attemptIndex == 2) {
              throw HttpResponseStatusException(
                uri: Uri.parse('http://remote-cell.test/v1/chat/completions'),
                statusCode: 429,
                body: 'Rate Limited',
                headers: const <String, String>{'retry-after': '0'},
              );
            }
            if (attemptIndex == 3) {
              throw HttpResponseStatusException(
                uri: Uri.parse('http://remote-cell.test/v1/chat/completions'),
                statusCode: 503,
                body: 'Service Unavailable',
              );
            }
            // Attempt 4 succeeds with Last-Event-ID replay cursor
            yield 'id: chatcmpl-cell-42:1';
            yield 'data: {"id":"chatcmpl-cell-42","choices":[{"delta":{"content":"Part 1 "}}]}';
            yield 'id: chatcmpl-cell-42:2';
            yield 'data: {"id":"chatcmpl-cell-42","choices":[{"delta":{"content":"Part 2"},"finish_reason":"stop"}]}';
            yield 'data: [DONE]';
          },
        );

        final RemoteBackendService resumableService = RemoteBackendService(
          baseUrl: 'http://remote-cell.test:8080',
          transport: resumableTransport,
          streamInactivityTimeout: const Duration(milliseconds: 100),
          initialReconnectDelay: const Duration(milliseconds: 5),
          maxReconnectDelay: const Duration(milliseconds: 20),
          maxReconnectAttempts: 4,
        );

        final String conv =
            await resumableService.createConversation('default');
        final List<TurnEvent> events = await resumableService
            .send(conv, _userInput('Mid-stream transient HTTP'))
            .toList();

        expect(resumableTransport.sseAttempts, hasLength(5));
        expect(events.whereType<TurnFailed>(), isEmpty);
        expect(
          events.whereType<TextDelta>().map((TextDelta e) => e.text).join(),
          equals('Part 1 Part 2'),
        );
        expect(
          resumableTransport
              .sseAttempts[4].headers[RemoteBackendProtocol.headerLastEventId],
          equals('chatcmpl-cell-42:1'),
        );

        // Non-retryable HTTP 401 must fail immediately without retry
        final _SlowInternetHttpTransport authFailTransport =
            _SlowInternetHttpTransport(
          onStreamSse: (int _, Map<String, String> __) => Stream<String>.error(
            HttpResponseStatusException(
              uri: Uri.parse('https://api.example.com/v1/chat/completions'),
              statusCode: 401,
              body: 'Unauthorized',
            ),
          ),
        );
        final RemoteBackendService authFailService = RemoteBackendService(
          baseUrl: 'https://api.example.com/v1',
          transport: authFailTransport,
          initialReconnectDelay: const Duration(milliseconds: 5),
          maxReconnectAttempts: 3,
        );
        final String conv401 =
            await authFailService.createConversation('default');
        final List<TurnEvent> fail401Events = await authFailService
            .send(conv401, _userInput('Unauthorized'))
            .toList();
        expect(authFailTransport.sseAttempts, hasLength(1));
        expect(fail401Events.whereType<TurnFailed>(), hasLength(1));

        // Non-resumable mid-stream drop (sawAnyActivity && !serverEmittedResumableEventId)
        // must fail fatally without replaying duplicate tokens!
        final _SlowInternetHttpTransport nonResumableTransport =
            _SlowInternetHttpTransport(
          onStreamSse: (int _, Map<String, String> __) async* {
            yield 'data: {"id":"cmpl-no-id","choices":[{"delta":{"content":"Already emitted"}}]}';
            throw HttpResponseStatusException(
              uri: Uri.parse('https://api.openai.com/v1/chat/completions'),
              statusCode: 503,
              body: 'Transient error mid-stream without replay ID',
            );
          },
        );
        final RemoteBackendService nonResumableService = RemoteBackendService(
          baseUrl: 'https://api.openai.com/v1',
          providerWire: 'openai_compatible',
          defaultModel: 'gpt-4o',
          transport: nonResumableTransport,
          initialReconnectDelay: const Duration(milliseconds: 5),
          maxReconnectAttempts: 3,
        );
        final String convNoResume =
            await nonResumableService.createConversation('default');
        final List<TurnEvent> noResumeEvents = await nonResumableService
            .send(convNoResume, _userInput('No replay cursor'))
            .toList();
        expect(nonResumableTransport.sseAttempts, hasLength(1));
        expect(noResumeEvents.whereType<TurnFailed>(), hasLength(1));
        expect(
          noResumeEvents
              .whereType<TextDelta>()
              .map((TextDelta e) => e.text)
              .join(),
          equals('Already emitted'),
        );
      },
    );
  });

  group('Web worker & ModelDownloadPipeline pause/resume over slow downloads',
      () {
    test(
      'pausing a slow chunked WebGPU OPFS model download sends WorkerRequest::Abort, '
      'preserves partial byte progress, and resuming completes from the saved offset',
      () async {
        int resumedStartBytes = 0;
        final List<WorkerOpfsCachedModelEntry> cachedEntries =
            <WorkerOpfsCachedModelEntry>[];
        final List<Map<String, dynamic>> workerRequests =
            <Map<String, dynamic>>[];

        late final InMemoryWorkerRpcTransport workerTransport;
        workerTransport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> rawReq,
            void Function(Map<String, dynamic> response) emit,
          ) async {
            workerRequests.add(rawReq);
            final WorkerRequestMessage req =
                WorkerRequestMessage.fromJson(rawReq);
            switch (req) {
              case WorkerRequestProbe():
                emit(
                  const WorkerResponseMessage.probeResult(
                    WorkerCapabilitySupported(),
                  ).toJson(),
                );
              case WorkerRequestListCachedOpfsModels(:final int requestId):
                emit(
                  WorkerResponseMessage.cachedModelsList(
                    requestId: requestId,
                    models: List<WorkerOpfsCachedModelEntry>.of(cachedEntries),
                  ).toJson(),
                );
              case WorkerRequestDownloadHfModel(
                  :final int requestId,
                  :final String repoId,
                ):
                if (resumedStartBytes == 0) {
                  // First download attempt: emit 45% progress then stall slowly
                  scheduleMicrotask(() {
                    resumedStartBytes = 450000;
                    emit(
                      WorkerResponseMessage.downloadProgress(
                        requestId: requestId,
                        repoId: repoId,
                        progress: const WorkerDownloadProgressDownloading(
                          doneBytes: 450000,
                          totalBytes: 1000000,
                          bytesPerS: 65536.0,
                          etaSecs: 8,
                        ),
                      ).toJson(),
                    );
                  });
                } else {
                  // Second download attempt (resume): starts directly from 450,000 bytes
                  scheduleMicrotask(() {
                    emit(
                      WorkerResponseMessage.downloadProgress(
                        requestId: requestId,
                        repoId: repoId,
                        progress: WorkerDownloadProgressDownloading(
                          doneBytes: resumedStartBytes,
                          totalBytes: 1000000,
                          bytesPerS: 65536.0,
                          etaSecs: 8,
                        ),
                      ).toJson(),
                    );
                    emit(
                      WorkerResponseMessage.downloadProgress(
                        requestId: requestId,
                        repoId: repoId,
                        progress: const WorkerDownloadProgressDownloading(
                          doneBytes: 1000000,
                          totalBytes: 1000000,
                          bytesPerS: 65536.0,
                          etaSecs: 0,
                        ),
                      ).toJson(),
                    );
                    cachedEntries.add(
                      WorkerOpfsCachedModelEntry(
                        repoId: repoId,
                        totalBytes: 1000000,
                        verifiedFiles: 1,
                      ),
                    );
                    emit(
                      WorkerResponseMessage.finish(
                        requestId: requestId,
                        reason: WebGpuWorkerBackendService
                            .kWorkerFinishReasonDownloadComplete,
                      ).toJson(),
                    );
                  });
                }
              case WorkerRequestAbort(:final int requestId):
                emit(
                  WorkerResponseMessage.finish(
                    requestId: requestId,
                    reason: 'abort',
                  ).toJson(),
                );
              default:
                break;
            }
          },
        );

        final WebGpuWorkerBackendService webBackend =
            WebGpuWorkerBackendService(transport: workerTransport);
        final ModelManagerNotifier manager = ModelManagerNotifier(webBackend);
        addTearDown(() {
          manager.dispose();
          workerTransport.dispose();
        });

        await Future<void>.delayed(const Duration(milliseconds: 20));
        const String repoId = 'test-org/qwen3-0.6b-4bit';

        // Start slow download
        manager.downloadModel(repoId);
        await Future<void>.delayed(const Duration(milliseconds: 20));

        final ModelItem midDownload = manager.state.models.firstWhere(
          (ModelItem m) => m.id == repoId,
        );
        expect(midDownload.status, equals(ModelStatus.downloading));
        expect(
          webBackend.downloadNotifier.currentState.doneBytes,
          equals(450000),
        );
        expect(
          webBackend.downloadNotifier.currentState.totalBytes,
          equals(1000000),
        );

        // Pause while stalled on slow connection: must immediately send abort to worker
        // and preserve the 450,000 byte progress in both ModelManagerState and HfBrowserDownloadState!
        await manager.pauseDownload(repoId);
        expect(
          workerRequests.any((Map<String, dynamic> r) => r['type'] == 'abort'),
          isTrue,
          reason: 'pauseDownload must abort the active worker download request',
        );

        final ModelItem pausedItem = manager.state.models.firstWhere(
          (ModelItem m) => m.id == repoId,
        );
        expect(pausedItem.progress, isA<DownloadProgress_Downloading>());
        final DownloadProgress_Downloading pausedProg =
            pausedItem.progress! as DownloadProgress_Downloading;
        expect(pausedProg.doneBytes, equals(BigInt.from(450000)));
        expect(pausedProg.totalBytes, equals(BigInt.from(1000000)));

        // Resume the download: must preserve the 450,000 byte progress and finish to Ready!
        manager.downloadModel(repoId);
        await Future<void>.delayed(const Duration(milliseconds: 30));

        final ModelItem completedItem = manager.state.models.firstWhere(
          (ModelItem m) => m.id == repoId,
        );
        expect(completedItem.status, equals(ModelStatus.ready));
        expect(completedItem.sizeBytes, equals(1000000));
        expect(
          webBackend.downloadNotifier.currentState.isVerifiedInOpfs,
          isTrue,
        );
      },
    );

    test(
      'buildSseStreamHeaders sanitizes composite branch conversation IDs (:b_1:) '
      'to flm-serve strict x-flm-session grammar',
      () {
        final Map<String, String> headers =
            RemoteBackendProtocol.buildSseStreamHeaders(
          baseHeaders: const <String, String>{},
          turnId: 'turn_99',
          conversationId:
              '4c165517-b83c-4e0d-b140-aed517750dd0:b_1:d0e995b72b6eb131',
          lastEventId: 'chatcmpl-99:1',
          completionId: 'chatcmpl-99',
        );
        expect(
          headers[RemoteBackendProtocol.headerFlmSession],
          equals('4c165517-b83c-4e0d-b140-aed517750dd0_b_1_d0e995b72b6eb131'),
        );
        expect(
          RemoteBackendProtocol.sanitizeFlmSessionHeaderId('..escape'),
          equals('_.escape'),
        );
      },
    );
  });
}
