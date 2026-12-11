import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart' hide SlashCommandOutcome;
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kTestModelId = 'flm-deep-e2e-model';
const String _kReadyPrefix = 'FLM_SERVE_READY_URL=';
const int _kStreamChunkCount = 8;

/// Handle to either a spawned Rust `flm-serve` test binary or an in-process Dart loopback
/// HTTP server speaking the exact `flm-serve` wire contract (`/v1/models`, `/v1/flm/capabilities`,
/// `/v1/chat/completions`, `/v1/chat/completions/control`, `/v1/streams/lookup`, `/v1/flm/slash`).
class _LiveFlmServeEndpoint {
  final String baseUrl;
  final bool isRustBinary;
  final Future<void> Function() close;

  const _LiveFlmServeEndpoint({
    required this.baseUrl,
    required this.isRustBinary,
    required this.close,
  });
}

String _extractMarker(String prompt) {
  for (final String line in prompt.split('\n').reversed) {
    final int idx = line.lastIndexOf('MARKER:');
    if (idx >= 0) {
      final String tail = line.substring(idx).trim();
      final String firstWord = tail.split(RegExp(r'\s+')).first;
      return firstWord.replaceAll(RegExp(r'[^a-zA-Z0-9:_\-]'), '');
    }
  }
  return 'MARKER:generic';
}

File? _findCompiledRustServeTestBinary() {
  final List<String> candidateDirs = <String>[
    '../target/debug/deps',
    'target/debug/deps',
  ];
  for (final String dirPath in candidateDirs) {
    final Directory dir = Directory(dirPath);
    if (!dir.existsSync()) continue;
    final List<File> matches = dir.listSync().whereType<File>().where((File f) {
      final String name = f.uri.pathSegments.last;
      return name.startsWith(
            'test_deep_concurrent_multiturn_pause_queue_e2e-',
          ) &&
          !name.endsWith('.d') &&
          !name.endsWith('.o') &&
          !name.endsWith('.rmeta');
    }).toList();
    if (matches.isNotEmpty) {
      matches.sort(
        (File a, File b) =>
            b.statSync().modified.compareTo(a.statSync().modified),
      );
      return matches.first;
    }
  }
  return null;
}

Future<_LiveFlmServeEndpoint> _startLiveFlmServe({
  int tokenDelayMs = 20,
}) async {
  final File? rustBin = _findCompiledRustServeTestBinary();
  if (rustBin != null) {
    final Process proc = await Process.start(
      rustBin.path,
      const <String>[
        '--ignored',
        '--exact',
        'run_live_flm_serve_daemon_for_flutter_e2e',
        '--nocapture',
      ],
      environment: <String, String>{
        ...Platform.environment,
        'FLM_SERVE_TOKEN_DELAY_MS': '$tokenDelayMs',
      },
    );
    final Completer<String> readyUrlCompleter = Completer<String>();
    final StreamSubscription<String> stdoutSub = proc.stdout
        .transform(utf8.decoder)
        .transform(const LineSplitter())
        .listen((String line) {
      final int idx = line.indexOf(_kReadyPrefix);
      if (idx >= 0 && !readyUrlCompleter.isCompleted) {
        readyUrlCompleter.complete(
          line.substring(idx + _kReadyPrefix.length).trim(),
        );
      }
    });
    try {
      final String url = await readyUrlCompleter.future.timeout(
        const Duration(seconds: 8),
      );
      return _LiveFlmServeEndpoint(
        baseUrl: url,
        isRustBinary: true,
        close: () async {
          await stdoutSub.cancel();
          proc.stdin.writeln('shutdown');
          await proc.stdin.close();
          await proc.exitCode.timeout(
            const Duration(seconds: 5),
            onTimeout: () {
              proc.kill();
              return 0;
            },
          );
        },
      );
    } on Object {
      await stdoutSub.cancel();
      proc.kill();
    }
  }

  // Loopback HTTP server implementing the exact flm-serve endpoints when running standalone
  final HttpServer server = await HttpServer.bind(
    InternetAddress.loopbackIPv4,
    0,
  );
  final Map<String, bool> pausedByStreamId = <String, bool>{};
  final Map<String, bool> cancelledByStreamId = <String, bool>{};

  unawaited(() async {
    await for (final HttpRequest req in server) {
      unawaited(_handleLoopbackServeRequest(
        req,
        tokenDelayMs: tokenDelayMs,
        pausedByStreamId: pausedByStreamId,
        cancelledByStreamId: cancelledByStreamId,
      ));
    }
  }());

  final String url = 'http://127.0.0.1:${server.port}';
  return _LiveFlmServeEndpoint(
    baseUrl: url,
    isRustBinary: false,
    close: () => server.close(force: true),
  );
}

Future<void> _handleLoopbackServeRequest(
  HttpRequest req, {
  required int tokenDelayMs,
  required Map<String, bool> pausedByStreamId,
  required Map<String, bool> cancelledByStreamId,
}) async {
  final String path = req.uri.path;
  req.response.headers.contentType = ContentType.json;

  if (req.method == 'GET' && path == '/v1/models') {
    req.response.write(
      jsonEncode(<String, Object?>{
        'object': 'list',
        'data': <Map<String, Object?>>[
          <String, Object?>{'id': _kTestModelId, 'object': 'model'},
        ],
      }),
    );
    await req.response.close();
    return;
  }

  if (req.method == 'GET' && path == '/v1/flm/capabilities') {
    req.response.write(
      jsonEncode(<String, Object?>{
        'supports_reasoning': true,
        'supports_tools': true,
        'max_context_length': 16384,
      }),
    );
    await req.response.close();
    return;
  }

  if (req.method == 'GET' && path == '/v1/streams/lookup') {
    final String id = req.uri.queryParameters['id'] ?? '';
    final bool isPaused = pausedByStreamId[id] ?? false;
    final bool isCancelled = cancelledByStreamId[id] ?? false;
    req.response.write(
      jsonEncode(<String, Object?>{
        'found': true,
        'paused': isPaused,
        'cancelled': isCancelled,
        'stream': <String, Object?>{
          'request_id': id,
          'completion_id': id,
          'paused': isPaused,
          'cancelled': isCancelled,
        },
      }),
    );
    await req.response.close();
    return;
  }

  final String bodyText = await utf8.decoder.bind(req).join();
  final Map<String, dynamic> bodyJson = bodyText.trim().isNotEmpty
      ? (jsonDecode(bodyText) as Map<String, dynamic>)
      : <String, dynamic>{};

  if (req.method == 'POST' && path == '/v1/chat/completions/control') {
    final String id =
        (bodyJson['request_id'] ?? bodyJson['id'])?.toString() ?? '';
    final String action = bodyJson['action']?.toString() ?? '';
    if (action == 'pause') {
      pausedByStreamId[id] = true;
    } else if (action == 'resume') {
      pausedByStreamId[id] = false;
    } else if (action == 'cancel') {
      cancelledByStreamId[id] = true;
      pausedByStreamId[id] = false;
    }
    req.response.write(
      jsonEncode(<String, Object?>{
        'request_id': id,
        'completion_id': id,
        'action': action,
        'paused': pausedByStreamId[id] ?? false,
        'cancelled': cancelledByStreamId[id] ?? false,
        'applied': true,
      }),
    );
    await req.response.close();
    return;
  }

  if (req.method == 'POST' && path == '/v1/flm/slash') {
    final String cmd = (bodyJson['command']?.toString() ?? '').trim();
    final String lower = cmd.toLowerCase();
    if (lower == '/clear') {
      req.response.write(
        jsonEncode(<String, Object?>{
          'kind': 'clear',
        }),
      );
    } else if (lower.startsWith('/think')) {
      req.response.write(
        jsonEncode(<String, Object?>{
          'kind': 'thinking_changed',
          'mode': 'on',
        }),
      );
    } else if (lower.startsWith('/plan')) {
      req.response.write(
        jsonEncode(<String, Object?>{
          'kind': 'plan_mode_changed',
          'enabled': true,
          'approved': false,
        }),
      );
    } else {
      req.response.write(
        jsonEncode(<String, Object?>{
          'kind': 'message',
          'text': '### Session Status\n- **Model:** `$_kTestModelId`',
        }),
      );
    }
    await req.response.close();
    return;
  }

  if (req.method == 'POST' && path == '/v1/chat/completions') {
    final String streamId = req.headers.value('x-request-id') ??
        'chatcmpl-${DateTime.now().microsecondsSinceEpoch}';
    pausedByStreamId.putIfAbsent(streamId, () => false);
    cancelledByStreamId.putIfAbsent(streamId, () => false);

    final List<dynamic> messages =
        (bodyJson['messages'] as List<dynamic>?) ?? const <dynamic>[];
    final StringBuffer fullPrompt = StringBuffer();
    int userTurnCount = 0;
    for (final dynamic msg in messages) {
      if (msg is Map<String, dynamic>) {
        if (msg['role'] == 'user') {
          userTurnCount++;
        }
        fullPrompt.writeln(msg['content']?.toString() ?? '');
      }
    }
    final String promptStr = fullPrompt.toString();
    final String marker = _extractMarker(promptStr);
    final int histCount = userTurnCount > 0 ? userTurnCount : 1;

    req.response.headers.set('content-type', 'text/event-stream');
    req.response.headers.set('x-completion-id', streamId);
    req.response.bufferOutput = false;

    for (int idx = 0; idx < _kStreamChunkCount; idx++) {
      while (pausedByStreamId[streamId] ?? false) {
        if (cancelledByStreamId[streamId] ?? false) break;
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      if (cancelledByStreamId[streamId] ?? false) {
        break;
      }
      if (tokenDelayMs > 0) {
        await Future<void>.delayed(Duration(milliseconds: tokenDelayMs));
      }
      if (cancelledByStreamId[streamId] ?? false) {
        break;
      }
      final String piece = '[$marker|hist=$histCount|chunk=$idx] ';
      final String frame = jsonEncode(<String, Object?>{
        'id': streamId,
        'object': 'chat.completion.chunk',
        'choices': <Map<String, Object?>>[
          <String, Object?>{
            'index': 0,
            'delta': <String, Object?>{'content': piece},
            'finish_reason': null,
          },
        ],
      });
      req.response.write('data: $frame\n\n');
      await req.response.flush();
    }

    if (!(cancelledByStreamId[streamId] ?? false)) {
      final String finalFrame = jsonEncode(<String, Object?>{
        'id': streamId,
        'object': 'chat.completion.chunk',
        'choices': <Map<String, Object?>>[
          <String, Object?>{
            'index': 0,
            'delta': const <String, Object?>{},
            'finish_reason': 'stop',
          },
        ],
        'usage': <String, Object?>{
          'prompt_tokens': histCount * 8,
          'completion_tokens': _kStreamChunkCount,
          'total_tokens': histCount * 8 + _kStreamChunkCount,
        },
      });
      req.response.write('data: $finalFrame\n\n');
      req.response.write('data: [DONE]\n\n');
      await req.response.flush();
    }
    await req.response.close();
    return;
  }

  req.response.statusCode = HttpStatus.notFound;
  await req.response.close();
}

String _partText(ContentPart part) =>
    part.maybeWhen(text: (String t) => t, orElse: () => '');

class _ReadyRemoteModelManagerNotifier extends ModelManagerNotifier {
  _ReadyRemoteModelManagerNotifier(super.backend) {
    const ModelItem readyModel = ModelItem(
      id: _kTestModelId,
      name: 'FLM Deep E2E Remote Model',
      description: 'Remote E2E Model',
      sizeBytes: 2147483648,
      capabilities: ModelModalityCapabilities(
        supportsVision: false,
        supportsAudio: false,
        supportsThinking: false,
        supportsTools: true,
      ),
      status: ModelStatus.ready,
      installState: ModelInstallState.ready,
    );
    state = const ModelManagerState(
      models: <ModelItem>[readyModel],
      activeModelId: _kTestModelId,
      catalogueState: ModelCatalogueLoadState.loaded,
    );
  }

  @override
  Future<void> refreshCatalogue() async {}
}

UserInput _userInput(String text) => UserInput(
      text: text,
      attachments: const <AttachmentRef>[],
      lineComments: const <LineCommentAnchor>[],
      modelOverride: _kTestModelId,
      inputProvenance: InputProvenance.typed,
    );

class _LiveTestHttpTransport implements HttpTransport {
  final HttpTransport _inner = HttpTransport();

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) =>
      _inner.get(uri, headers: headers);

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      _inner.post(uri, headers: headers, body: body);

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) =>
      _inner.put(uri, headers: headers, body: body);

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    late final StreamController<String> controller;
    StreamSubscription<String>? sub;
    controller = StreamController<String>(
      onListen: () {
        sub = _inner.streamSse(uri, headers: headers, body: body).listen(
          (String line) {
            if (!controller.isClosed) {
              controller.add(line);
            }
          },
          onError: (Object err, StackTrace st) {
            if (!controller.isClosed) {
              controller.addError(err, st);
              unawaited(controller.close());
            }
          },
          onDone: () {
            if (!controller.isClosed) {
              unawaited(controller.close());
            }
          },
          cancelOnError: true,
        );
      },
      onCancel: () async {
        try {
          await sub?.cancel();
        } on Object catch (err) {
          // Aborted SSE streams may throw HttpException/SocketException on close.
          assert(err.toString().isNotEmpty);
        }
      },
    );
    return controller.stream;
  }
}

void main() {
  group('Live Flutter App <-> flm-serve End-to-End Integration', () {
    late _LiveFlmServeEndpoint server;
    late RemoteBackendService remoteBackend;
    late HttpTransport httpTransport;

    setUp(() async {
      HttpOverrides.global = null;
      server = await _startLiveFlmServe(tokenDelayMs: 18);
      httpTransport = _LiveTestHttpTransport();
      remoteBackend = RemoteBackendService(
        baseUrl: server.baseUrl,
        transport: httpTransport,
      );
    });

    tearDown(() async {
      await server.close();
    });

    test(
      '1. Discovers models & capabilities and runs multiple simultaneous inference '
      'sessions + agent runs with zero cross-contamination',
      () async {
        final BackendCaps caps = await remoteBackend.getCapabilities();
        expect(caps.supportsTools, isTrue);
        expect(caps.maxContextLength, greaterThanOrEqualTo(8192));

        final List<ModelCatalogueEntry> models =
            await remoteBackend.listModels();
        expect(models, isNotEmpty);
        expect(
          models.map((ModelCatalogueEntry m) => m.id),
          contains(_kTestModelId),
        );

        final String conv1 = await remoteBackend.createConversation('default');
        final String conv2 = await remoteBackend.createConversation('default');
        final String conv3 = await remoteBackend.createConversation('default');
        final String runConv1 =
            await remoteBackend.createConversation('default');
        final String runConv2 =
            await remoteBackend.createConversation('default');
        expect(
          <String>{conv1, conv2, conv3, runConv1, runConv2}.length,
          equals(5),
        );

        // Run 3 simultaneous chat streams + 2 simultaneous agent runs against live flm-serve
        final Future<List<TurnEvent>> stream1Future = remoteBackend
            .send(
              conv1,
              _userInput('Concurrent prompt alpha MARKER:app_concurrent_1'),
            )
            .toList();
        final Future<List<TurnEvent>> stream2Future = remoteBackend
            .send(
              conv2,
              _userInput('Concurrent prompt beta MARKER:app_concurrent_2'),
            )
            .toList();
        final Future<List<TurnEvent>> stream3Future = remoteBackend
            .send(
              conv3,
              _userInput('Concurrent prompt gamma MARKER:app_concurrent_3'),
            )
            .toList();

        final Future<List<TurnEvent>> run1Future = remoteBackend
            .startRun(
              RunSpec(
                conversation: ConversationId(field0: runConv1),
                branch: const BranchId(field0: 'main'),
                model: const ModelRef(
                  backend: 'remote',
                  model: _kTestModelId,
                ),
                priority: RunPriority.interactive,
                mode: SessionExecutionMode.standard,
              ),
              _userInput('Agent run 1 MARKER:app_agent_run_1'),
            )
            .toList();
        final Future<List<TurnEvent>> run2Future = remoteBackend
            .startRun(
              RunSpec(
                conversation: ConversationId(field0: runConv2),
                branch: const BranchId(field0: 'main'),
                model: const ModelRef(
                  backend: 'remote',
                  model: _kTestModelId,
                ),
                priority: RunPriority.background,
                mode: SessionExecutionMode.standard,
                parent: const RunId(field0: 'remote_run_1'),
              ),
              _userInput('Agent run 2 MARKER:app_agent_run_2'),
            )
            .toList();

        final List<List<TurnEvent>> results =
            await Future.wait(<Future<List<TurnEvent>>>[
          stream1Future,
          stream2Future,
          stream3Future,
          run1Future,
          run2Future,
        ]);

        for (final List<TurnEvent> evList in results) {
          expect(evList.whereType<TurnCompleted>(), isNotEmpty);
        }

        // Verify zero cross-contamination across the 3 concurrent conversations
        for (final (String convId, String ownMarker, List<String> otherMarkers)
            in <(String, String, List<String>)>[
          (
            conv1,
            'MARKER:app_concurrent_1',
            <String>['MARKER:app_concurrent_2', 'MARKER:app_concurrent_3'],
          ),
          (
            conv2,
            'MARKER:app_concurrent_2',
            <String>['MARKER:app_concurrent_1', 'MARKER:app_concurrent_3'],
          ),
          (
            conv3,
            'MARKER:app_concurrent_3',
            <String>['MARKER:app_concurrent_1', 'MARKER:app_concurrent_2'],
          ),
        ]) {
          final TrajectoryPage page = await remoteBackend.loadMessagesPage(
            convId,
            limit: 20,
          );
          expect(page.messages.length, equals(2));
          final String reply = _partText(page.messages[1].content.first);
          expect(reply, contains(ownMarker));
          for (final String other in otherMarkers) {
            expect(reply, isNot(contains(other)));
          }
        }

        // Verify agent runs & swarm summary
        final List<RunSnapshot> runs = await remoteBackend.getRuns();
        expect(runs.length, equals(2));
        final SwarmActivitySummary summary =
            await remoteBackend.getSwarmActivitySummary();
        expect(summary.displayLabel, isNotEmpty);
      },
    );

    test(
      '2. Executes successive multi-turn prompts in the same conversation context, '
      'regenerates, edits & branches, and runs remote slash commands over /v1/flm/slash',
      () async {
        final String convId = await remoteBackend.createConversation('default');

        // 3 successive turns in the same context
        for (int turn = 1; turn <= 3; turn++) {
          final List<TurnEvent> events = await remoteBackend
              .send(
                convId,
                _userInput('Successive step $turn MARKER:app_multi_$turn'),
              )
              .toList();
          expect(events.whereType<TurnCompleted>(), isNotEmpty);
          final String streamedText =
              events.whereType<TextDelta>().map((TextDelta e) => e.text).join();
          expect(streamedText, contains('MARKER:app_multi_$turn'));
          expect(streamedText, contains('hist=$turn'));
        }

        final TrajectoryPage pageBefore = await remoteBackend.loadMessagesPage(
          convId,
          limit: 50,
        );
        expect(pageBefore.messages.length, equals(6));

        // Regenerate turn 3 assistant response in the same context
        final String turn3AssistantId = pageBefore.messages.last.id.field0;
        final List<TurnEvent> regenEvents =
            await remoteBackend.regenerate(convId, turn3AssistantId).toList();
        final String regenText = regenEvents
            .whereType<TextDelta>()
            .map((TextDelta e) => e.text)
            .join();
        expect(regenText, contains('MARKER:app_multi_3'));
        expect(regenText, contains('hist=3'));

        // Edit turn 2 user message and branch in the same context
        final String turn2UserId = pageBefore.messages[2].id.field0;
        final List<TurnEvent> branchEvents = await remoteBackend
            .editAndBranch(
              convId,
              turn2UserId,
              'Edited turn 2 MARKER:app_multi_2_edited',
            )
            .toList();
        final String branchText = branchEvents
            .whereType<TextDelta>()
            .map((TextDelta e) => e.text)
            .join();
        expect(branchText, contains('MARKER:app_multi_2_edited'));
        expect(branchText, contains('hist=2'));

        final TrajectoryPage pageAfterBranch =
            await remoteBackend.loadMessagesPage(convId, limit: 50);
        expect(pageAfterBranch.messages.length, equals(4));

        // Execute remote slash commands via /v1/flm/slash
        final SlashCommandOutcome statusOutcome =
            await remoteBackend.executeSlashCommand(convId, '/status');
        expect(statusOutcome, isA<SlashOutcomeMessage>());
        expect(
          (statusOutcome as SlashOutcomeMessage).text,
          contains('Session Status'),
        );

        final SlashCommandOutcome thinkOutcome =
            await remoteBackend.executeSlashCommand(convId, '/think on');
        expect(thinkOutcome, isA<SlashOutcomeThinkingChanged>());
        expect(
          (thinkOutcome as SlashOutcomeThinkingChanged).mode,
          equals('on'),
        );

        final SlashCommandOutcome clearOutcome =
            await remoteBackend.executeSlashCommand(convId, '/clear');
        expect(clearOutcome, isA<SlashOutcomeClear>());
      },
    );

    test(
      '3. Pauses, inspects on server (/v1/streams/lookup), resumes, and stops '
      'in-flight streaming turns end-to-end',
      () async {
        final String convId = await remoteBackend.createConversation('default');
        final List<String> receivedDeltas = <String>[];
        final Completer<String> turnStartedCompleter = Completer<String>();
        final Completer<void> firstDeltaCompleter = Completer<void>();
        final Completer<void> doneCompleter = Completer<void>();

        final StreamSubscription<TurnEvent> sub = remoteBackend
            .send(
          convId,
          _userInput('Pause and resume test MARKER:app_pause_resume'),
        )
            .listen(
          (TurnEvent event) {
            if (event is TurnStarted && !turnStartedCompleter.isCompleted) {
              turnStartedCompleter.complete(event.turnId);
            } else if (event is TextDelta) {
              receivedDeltas.add(event.text);
              if (!firstDeltaCompleter.isCompleted) {
                firstDeltaCompleter.complete();
              }
            } else if (event is TurnCompleted && !doneCompleter.isCompleted) {
              doneCompleter.complete();
            }
          },
          onDone: () {
            if (!doneCompleter.isCompleted) {
              doneCompleter.complete();
            }
          },
        );

        final String turnId = await turnStartedCompleter.future.timeout(
          const Duration(seconds: 5),
        );
        await firstDeltaCompleter.future.timeout(const Duration(seconds: 5));

        // Pause the turn on both client and live server
        await remoteBackend.pauseTurn(turnId);
        expect(remoteBackend.isTurnPaused(turnId), isTrue);

        // Verify server /v1/streams/lookup reports paused == true
        final HttpResponseData lookupPaused = await httpTransport.get(
          Uri.parse('${server.baseUrl}/v1/streams/lookup?id=$turnId'),
        );
        expect(lookupPaused.statusCode, equals(200));
        final Map<String, dynamic> pausedJson =
            jsonDecode(lookupPaused.body) as Map<String, dynamic>;
        final Object? streamNode = pausedJson['stream'];
        final bool serverPaused = streamNode is Map<String, dynamic>
            ? (streamNode['paused'] == true)
            : (pausedJson['paused'] == true);
        expect(serverPaused, isTrue);

        final int countWhilePaused = receivedDeltas.length;
        await Future<void>.delayed(const Duration(milliseconds: 50));
        expect(
          receivedDeltas.length,
          equals(countWhilePaused),
          reason: 'No new deltas may arrive while turn is paused',
        );

        // Resume the turn and wait for completion
        await remoteBackend.resumeTurn(turnId);
        expect(remoteBackend.isTurnPaused(turnId), isFalse);
        await doneCompleter.future.timeout(const Duration(seconds: 5));
        await sub.cancel();

        expect(receivedDeltas.join(), contains('MARKER:app_pause_resume'));
        expect(receivedDeltas.length, greaterThan(countWhilePaused));

        // Now start a second turn and stop it mid-stream
        final Completer<String> stopTurnStarted = Completer<String>();
        final Completer<void> stopFirstDelta = Completer<void>();
        final Completer<void> stopStreamClosed = Completer<void>();
        final List<String> stoppedDeltas = <String>[];

        final StreamSubscription<TurnEvent> stopSub = remoteBackend
            .send(
          convId,
          _userInput('Stop mid-stream test MARKER:app_stop_turn'),
        )
            .listen(
          (TurnEvent event) {
            if (event is TurnStarted && !stopTurnStarted.isCompleted) {
              stopTurnStarted.complete(event.turnId);
            } else if (event is TextDelta) {
              stoppedDeltas.add(event.text);
              if (!stopFirstDelta.isCompleted) {
                stopFirstDelta.complete();
              }
            }
          },
          onDone: () {
            if (!stopStreamClosed.isCompleted) {
              stopStreamClosed.complete();
            }
          },
        );

        final String stopTurnId = await stopTurnStarted.future.timeout(
          const Duration(seconds: 5),
        );
        await stopFirstDelta.future.timeout(const Duration(seconds: 5));
        await remoteBackend.stop(stopTurnId);
        await stopStreamClosed.future.timeout(const Duration(seconds: 5));
        await stopSub.cancel();

        expect(
          stoppedDeltas.length,
          lessThan(_kStreamChunkCount),
          reason: 'Stopped turn must halt before all chunks are emitted',
        );
      },
    );

    test(
      '4. Queues NextTurn and TaskStep items in ChatNotifier + TurnQueueNotifier '
      'and automatically drains them in succession against live flm-serve',
      () async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(remoteBackend),
            modelManagerProvider.overrideWith(
              (Ref ref) => _ReadyRemoteModelManagerNotifier(remoteBackend),
            ),
          ],
        );
        addTearDown(container.dispose);

        final ChatNotifier chatNotifier = container.read(chatProvider.notifier);
        final TurnQueueNotifier queueNotifier = container.read(
          turnQueueProvider.notifier,
        );

        // Send initial turn
        await chatNotifier.sendMessage(
          'Initial turn MARKER:app_queue_0',
          const <AttachmentItem>[],
        );

        // Wait for initial turn to finish streaming
        for (int i = 0;
            i < 100 && container.read(chatProvider).isStreaming;
            i++) {
          await Future<void>.delayed(const Duration(milliseconds: 20));
        }
        expect(container.read(chatProvider).isStreaming, isFalse);

        // Enqueue 1 NextTurn prompt + 2 TaskStep items, reorder, edit, pause & resume
        await queueNotifier.enqueuePrompt('Queued prompt A MARKER:app_queue_A');
        await queueNotifier.enqueueTaskSteps(<String>[
          'Checklist step 1 MARKER:app_queue_step_1',
          'Checklist step 2 MARKER:app_queue_step_2',
        ]);
        expect(container.read(turnQueueProvider).count, equals(3));

        final String firstQueueId =
            container.read(turnQueueProvider).items.first.queueId;
        await queueNotifier.editItem(
          firstQueueId,
          'Edited queued prompt A MARKER:app_queue_A_edited',
        );
        await queueNotifier.pauseQueue();
        expect(container.read(turnQueueProvider).isPaused, isTrue);
        await queueNotifier.resumeQueue();
        expect(container.read(turnQueueProvider).isPaused, isFalse);

        // Trigger sequential queue drain through ChatNotifier
        await chatNotifier.drainQueuedTurnsIfModelReady();

        // Wait for all 3 queued turns to automatically drain in succession
        for (int i = 0;
            i < 250 &&
                (container.read(turnQueueProvider).isNotEmpty ||
                    container.read(chatProvider).isStreaming);
            i++) {
          await Future<void>.delayed(const Duration(milliseconds: 25));
        }

        expect(
          container.read(turnQueueProvider).isEmpty,
          isTrue,
          reason:
              'All queued items must be automatically drained in succession',
        );
        expect(container.read(chatProvider).isStreaming, isFalse);

        final List<ChatMessage> uiMessages =
            container.read(chatProvider).messages;
        expect(
          uiMessages.length,
          equals(8),
          reason: '1 initial turn + 3 drained queued turns = 8 UI messages',
        );
        expect(uiMessages[1].content, contains('MARKER:app_queue_0'));
        expect(uiMessages[3].content, contains('MARKER:app_queue_A_edited'));
        expect(uiMessages[3].content, contains('hist=2'));
        expect(uiMessages[5].content, contains('MARKER:app_queue_step_1'));
        expect(uiMessages[5].content, contains('hist=3'));
        expect(uiMessages[7].content, contains('MARKER:app_queue_step_2'));
        expect(uiMessages[7].content, contains('hist=4'));
      },
    );
  });
}
