import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/data/trajectory_json_codec.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/errors.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';
import 'package:flutter_test/flutter_test.dart';

const String kBaseUrl = 'http://serve.test:8080/';
const String kToken = 'test-bearer-token';
const String kConv = 'conv abc/1';
const String kConvEncoded = 'conv%20abc%2F1';
const String kMsgId = 'msg_42';
const int kStatusOk = 200;
const int kStatusNoContent = 204;
const int kStatusNotFound = 404;
const int kStatusInternal = 500;
const int kStatusNotImplemented = 501;

/// One HTTP exchange observed by [FakeHttpTransport].
class RecordedRequest {
  final String method;
  final Uri uri;
  final Map<String, String> headers;
  final String? body;

  const RecordedRequest({
    required this.method,
    required this.uri,
    required this.headers,
    required this.body,
  });
}

/// Method tag recorded for `streamSse` calls (they are POSTs on the wire, but
/// tagging them separately keeps assertions unambiguous).
const String kSseMethod = 'SSE';

/// Scripted [HttpTransport] that records every request and replays canned responses.
class FakeHttpTransport implements HttpTransport {
  final List<RecordedRequest> requests = <RecordedRequest>[];
  final List<HttpResponseData> _responses;

  /// Lines replayed for every `streamSse` call; `null` means SSE is not
  /// scripted and any streaming call is a test failure.
  final List<String>? sseLines;

  /// Error thrown by every request-response call instead of replaying a
  /// response; simulates a transport-level failure (DNS, refused, timeout).
  final Object? transportFailure;

  FakeHttpTransport(
    List<HttpResponseData> responses, {
    this.sseLines,
    this.transportFailure,
  }) : _responses = List<HttpResponseData>.from(responses);

  HttpResponseData _next(String method, Uri uri) {
    final Object? failure = transportFailure;
    if (failure != null) {
      throw failure;
    }
    if (_responses.isEmpty) {
      throw StateError('no scripted response left for $method $uri');
    }
    return _responses.removeAt(0);
  }

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async {
    requests.add(
      RecordedRequest(
        method: 'GET',
        uri: uri,
        headers: headers ?? const <String, String>{},
        body: null,
      ),
    );
    return _next('GET', uri);
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    requests.add(
      RecordedRequest(
        method: 'POST',
        uri: uri,
        headers: headers ?? const <String, String>{},
        body: body,
      ),
    );
    return _next('POST', uri);
  }

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    requests.add(
      RecordedRequest(
        method: 'PUT',
        uri: uri,
        headers: headers ?? const <String, String>{},
        body: body,
      ),
    );
    return _next('PUT', uri);
  }

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    requests.add(
      RecordedRequest(
        method: kSseMethod,
        uri: uri,
        headers: headers ?? const <String, String>{},
        body: body,
      ),
    );
    final List<String>? lines = sseLines;
    if (lines == null) {
      return Stream<String>.error(
        UnsupportedError('streamSse is not scripted in this test'),
      );
    }
    return Stream<String>.fromIterable(lines);
  }
}

/// A serde-shaped `TrajectoryMessage` covering every `ContentPart` variant and all
/// optional metadata.
const Map<String, Object?> kAssistantMessageJson = <String, Object?>{
  'id': kMsgId,
  'role': 'Assistant',
  'content': <Object?>[
    <String, Object?>{'Reasoning': 'thinking...'},
    <String, Object?>{'Text': 'hello'},
    <String, Object?>{
      'ToolCall': <String, Object?>{
        'id': 'call_1',
        'name': 'read_file',
        'arguments': '{"path":"a.txt"}',
      },
    },
    <String, Object?>{
      'ToolResult': <String, Object?>{
        'id': 'call_1',
        'output': 'contents',
        'is_error': false,
      },
    },
  ],
  'created_at_secs': 1700000001,
  'model': 'flm-test',
  'completion_token_count': 12,
  'stats': <String, Object?>{
    'ttft_ms': 12.5,
    'decode_tok_s': 40.0,
    'total_duration_ms': 300,
    'tool_call_count': 1,
    'tokens_generated': 12,
    'prompt_tokens': 30,
  },
  'execution_status': 'stopped_by_user',
  'attachments': <Object?>[
    <String, Object?>{
      'hash': 'abc',
      'name': 'a.png',
      'mime_type': 'image/png',
      'size_bytes': 1024,
    },
  ],
  'sibling_branches': <Object?>['b_1', 'b_2'],
  'active_sibling_index': 1,
};

const Map<String, Object?> kUserMessageJson = <String, Object?>{
  'id': 'msg_41',
  'role': 'User',
  'content': <Object?>[
    <String, Object?>{'Text': 'hi'},
  ],
  'created_at_secs': 1700000000,
  'model': null,
  'completion_token_count': null,
  'stats': null,
  'execution_status': null,
  'attachments': <Object?>[],
  'sibling_branches': <Object?>['b_1'],
  'active_sibling_index': 0,
};

const Map<String, Object?> kPageJson = <String, Object?>{
  'messages': <Object?>[kUserMessageJson, kAssistantMessageJson],
  'total_messages': 9,
  'start_index': 7,
  'end_index': 9,
  'has_older': true,
  'human_prompt_anchors': <Object?>[
    <String, Object?>{
      'message_id': 'msg_41',
      'turn_number': 4,
      'message_index': 7,
      'snippet': 'hi',
      'following_tool_steps': 1,
    },
  ],
};

const Map<String, Object?> kSessionJson = <String, Object?>{
  'active_conversation_id': kConv,
  'scroll_anchor': 'anchor-7',
  'composer_draft': 'draft text',
  'backlog': <Object?>['one', 'two'],
  'model_override': 'flm-test',
  'session_mode_override': 'yolo',
  'workbench_layout': null,
  'in_flight': <String, Object?>{
    'conv_id': kConv,
    'turn_id': 'turn_9',
    'started_at_secs': 1700000005,
  },
};

RemoteBackendService serviceWith(FakeHttpTransport transport) =>
    RemoteBackendService(
      baseUrl: kBaseUrl,
      bearerToken: kToken,
      transport: transport,
    );

HttpResponseData jsonResponse(int status, Object? body) =>
    HttpResponseData(statusCode: status, body: jsonEncode(body));

const String kPreset = 'default';
const String kFirstPrompt = 'first prompt';
const String kSecondPrompt = 'second prompt';
const String kAnswerToken = 'pong';
const String kSseDone = 'data: [DONE]';

/// SSE script producing exactly one content token then `[DONE]`.
const List<String> kSingleTokenSse = <String>[
  'data: {"choices":[{"delta":{"content":"$kAnswerToken"}}]}',
  kSseDone,
];

UserInput userTurn(String text) => UserInput(
      text: text,
      attachments: const <AttachmentRef>[],
      lineComments: const <LineCommentAnchor>[],
      inputProvenance: InputProvenance.typed,
    );

/// The `messages` list the service replayed in one recorded SSE request.
List<Map<String, Object?>> replayedMessages(RecordedRequest req) {
  final String? body = req.body;
  if (body == null) {
    throw StateError('SSE request ${req.uri} carried no body');
  }
  final Object? decoded = jsonDecode(body);
  if (decoded is! Map<String, Object?>) {
    throw StateError('SSE body is not a JSON object: $body');
  }
  final Object? messages = decoded['messages'];
  if (messages is! List<Object?>) {
    throw StateError('SSE body has no messages list: $body');
  }
  return messages.cast<Map<String, Object?>>();
}

Map<String, String> userEntry(String content) => RemoteHistoryMessage(
      role: RemoteHistoryRole.user,
      content: content,
    ).toJson();

void main() {
  group('RemoteBackendService trajectory routes', () {
    test(
      'loadMessagesPage hits the messages route and decodes the page',
      () async {
        final transport = FakeHttpTransport(<HttpResponseData>[
          jsonResponse(kStatusOk, kPageJson),
        ]);
        final service = serviceWith(transport);

        final page = await service.loadMessagesPage(
          kConv,
          beforeIndex: 9,
          limit: 2,
        );

        expect(transport.requests, hasLength(1));
        final req = transport.requests.single;
        expect(req.method, 'GET');
        expect(
          req.uri.toString(),
          'http://serve.test:8080/v1/flm/conversations/$kConvEncoded/messages'
          '?before_index=9&limit=2',
        );
        expect(req.headers['Authorization'], 'Bearer $kToken');

        expect(page.totalMessages, BigInt.from(9));
        expect(page.startIndex, BigInt.from(7));
        expect(page.endIndex, BigInt.from(9));
        expect(page.hasOlder, isTrue);
        expect(page.humanPromptAnchors, hasLength(1));
        expect(page.humanPromptAnchors.single.messageId.field0, 'msg_41');
        expect(page.humanPromptAnchors.single.messageIndex, BigInt.from(7));

        expect(page.messages, hasLength(2));
        final user = page.messages[0];
        expect(user.role, Role.user);
        expect(user.content, const <ContentPart>[ContentPart.text('hi')]);
        expect(user.stats, isNull);
        expect(user.executionStatus, isNull);

        final assistant = page.messages[1];
        expect(assistant.id.field0, kMsgId);
        expect(assistant.role, Role.assistant);
        expect(assistant.content, const <ContentPart>[
          ContentPart.reasoning('thinking...'),
          ContentPart.text('hello'),
          ContentPart.toolCall(
            id: ToolCallId(field0: 'call_1'),
            name: 'read_file',
            arguments: '{"path":"a.txt"}',
          ),
          ContentPart.toolResult(
            id: ToolCallId(field0: 'call_1'),
            output: 'contents',
            isError: false,
          ),
        ]);
        expect(assistant.createdAtSecs, BigInt.from(1700000001));
        expect(assistant.model, 'flm-test');
        expect(assistant.completionTokenCount, 12);
        expect(assistant.stats?.ttftMs, 12.5);
        expect(assistant.stats?.totalDurationMs, 300.0);
        expect(assistant.stats?.toolCallCount, 1);
        expect(assistant.executionStatus, TurnExecutionStatus.stoppedByUser);
        expect(assistant.attachments.single.sizeBytes, BigInt.from(1024));
        expect(
          assistant.siblingBranches.map((b) => b.field0).toList(),
          <String>['b_1', 'b_2'],
        );
        expect(assistant.activeSiblingIndex, BigInt.one);
      },
    );

    test(
      'loadMessagesPage omits before_index when null and surfaces HTTP errors',
      () async {
        final transport = FakeHttpTransport(<HttpResponseData>[
          const HttpResponseData(
            statusCode: kStatusNotImplemented,
            body: 'store not attached',
          ),
        ]);
        final service = serviceWith(transport);

        await expectLater(
          service.loadMessagesPage(kConv, limit: 5),
          throwsA(
            isA<RemoteBackendHttpException>()
                .having(
                  (e) => e.statusCode,
                  'statusCode',
                  kStatusNotImplemented,
                )
                .having((e) => e.body, 'body', 'store not attached'),
          ),
        );
        expect(transport.requests.single.uri.queryParameters, <String, String>{
          'limit': '5',
        });
      },
    );

    test('loadMessageFullPayload decodes 200, maps 404 to null, throws on 500',
        () async {
      final transport = FakeHttpTransport(<HttpResponseData>[
        jsonResponse(kStatusOk, kAssistantMessageJson),
        const HttpResponseData(statusCode: kStatusNotFound, body: 'missing'),
        const HttpResponseData(statusCode: kStatusInternal, body: 'boom'),
      ]);
      final service = serviceWith(transport);

      final found = await service.loadMessageFullPayload(kConv, kMsgId);
      expect(found?.id.field0, kMsgId);
      expect(
        transport.requests.single.uri.toString(),
        'http://serve.test:8080/v1/flm/conversations/$kConvEncoded/messages/$kMsgId',
      );

      final missing = await service.loadMessageFullPayload(kConv, 'msg_nope');
      expect(missing, isNull);

      await expectLater(
        service.loadMessageFullPayload(kConv, kMsgId),
        throwsA(
          isA<RemoteBackendHttpException>().having(
            (e) => e.statusCode,
            'statusCode',
            kStatusInternal,
          ),
        ),
      );
    });

    test(
      'malformed payloads surface as RemoteBackendPayloadException',
      () async {
        final badRole = Map<String, Object?>.from(kUserMessageJson)
          ..['role'] = 'Narrator';
        final transport = FakeHttpTransport(<HttpResponseData>[
          jsonResponse(kStatusOk, badRole),
          const HttpResponseData(statusCode: kStatusOk, body: '{not json'),
        ]);
        final service = serviceWith(transport);

        await expectLater(
          service.loadMessageFullPayload(kConv, kMsgId),
          throwsA(
            isA<RemoteBackendPayloadException>().having(
              (e) => e.reason,
              'reason',
              contains("unknown variant 'Narrator'"),
            ),
          ),
        );
        await expectLater(
          service.loadMessageFullPayload(kConv, kMsgId),
          throwsA(
            isA<RemoteBackendPayloadException>().having(
              (e) => e.reason,
              'reason',
              contains('not valid JSON'),
            ),
          ),
        );
      },
    );

    test('getSessionState maps 204 to null and decodes 200', () async {
      final transport = FakeHttpTransport(<HttpResponseData>[
        const HttpResponseData(statusCode: kStatusNoContent, body: ''),
        jsonResponse(kStatusOk, kSessionJson),
      ]);
      final service = serviceWith(transport);

      expect(await service.getSessionState(), isNull);
      expect(
        transport.requests.single.uri.toString(),
        'http://serve.test:8080/v1/flm/session',
      );

      final state = await service.getSessionState();
      expect(state, isNotNull);
      expect(state?.activeConversationId?.field0, kConv);
      expect(state?.scrollAnchor, 'anchor-7');
      expect(state?.composerDraft, 'draft text');
      expect(state?.backlog, <String>['one', 'two']);
      expect(state?.modelOverride, 'flm-test');
      expect(state?.sessionModeOverride, SessionExecutionMode.yolo);
      expect(state?.workbenchLayout, isNull);
      expect(state?.inFlight?.convId.field0, kConv);
      expect(state?.inFlight?.turnId.field0, 'turn_9');
      expect(state?.inFlight?.startedAtSecs, BigInt.from(1700000005));
    });

    test('putSessionState issues PUT with the serde JSON shape', () async {
      final transport = FakeHttpTransport(<HttpResponseData>[
        const HttpResponseData(statusCode: kStatusNoContent, body: ''),
        const HttpResponseData(
          statusCode: kStatusNotImplemented,
          body: 'store not attached',
        ),
      ]);
      final service = serviceWith(transport);
      final state = TrajectoryJsonCodec.decodeSessionState(kSessionJson);

      await service.putSessionState(state);

      final req = transport.requests.single;
      expect(req.method, 'PUT');
      expect(req.uri.toString(), 'http://serve.test:8080/v1/flm/session');
      expect(req.headers['Authorization'], 'Bearer $kToken');
      expect(req.headers['Content-Type'], 'application/json');
      expect(jsonDecode(req.body ?? ''), kSessionJson);

      await expectLater(
        service.putSessionState(state),
        throwsA(
          isA<RemoteBackendHttpException>().having(
            (e) => e.statusCode,
            'statusCode',
            kStatusNotImplemented,
          ),
        ),
      );
    });
  });

  group('TrajectoryJsonCodec', () {
    test('session state encode(decode(json)) is the identity', () {
      final decoded = TrajectoryJsonCodec.decodeSessionState(kSessionJson);
      expect(TrajectoryJsonCodec.encodeSessionState(decoded), kSessionJson);
    });

    test('content parts with more than one tag key are rejected', () {
      final bad = Map<String, Object?>.from(kUserMessageJson)
        ..['content'] = <Object?>[
          <String, Object?>{'Text': 'a', 'Reasoning': 'b'},
        ];
      expect(
        () => TrajectoryJsonCodec.decodeMessage(bad),
        throwsA(
          isA<TrajectoryJsonFormatException>().having(
            (e) => e.path,
            'path',
            r'$.content[0]',
          ),
        ),
      );
    });

    test('missing required fields report their path', () {
      final bad = Map<String, Object?>.from(kPageJson)..remove('has_older');
      expect(
        () => TrajectoryJsonCodec.decodePage(bad),
        throwsA(
          isA<TrajectoryJsonFormatException>().having(
            (e) => e.path,
            'path',
            r'$.has_older',
          ),
        ),
      );
    });
  });

  group('RemoteBackendService queue and regenerate', () {
    const String kQueueId = 'q_1';
    const String kQueuedPrompt = 'queued prompt';
    const String kUnknownMessageId = 'msg_unknown';
    const String kUnknownConv = 'conv_unknown';
    const String kCompletionsPath = '/v1/chat/completions';
    const int kQueuedAtMs = 1700000000000;

    QueuedMessageItem queuedItem() => QueuedMessageItem(
          queueId: kQueueId,
          kind: const QueueItemKind.nextTurn(),
          promptText: kQueuedPrompt,
          attachmentIds: const <String>[],
          createdAtMs: PlatformInt64Util.from(kQueuedAtMs),
        );

    test(
      'interruptAndSendNow streams the queued prompt and drains the queue',
      () async {
        final transport = FakeHttpTransport(
          const <HttpResponseData>[],
          sseLines: kSingleTokenSse,
        );
        final service = serviceWith(transport);
        final String conv = await service.createConversation(kPreset);
        await service.queueMessage(conv, queuedItem());

        final List<TurnEvent> events =
            await service.interruptAndSendNow(conv, kQueueId).toList();

        expect(events.first, isA<TurnStarted>());
        expect(events.whereType<TurnFailed>(), isEmpty);
        expect(
          events.whereType<TextDelta>().map((TextDelta e) => e.text),
          <String>[kAnswerToken],
        );
        expect(events.last, isA<TurnCompleted>());

        expect(transport.requests, hasLength(1));
        final RecordedRequest req = transport.requests.single;
        expect(req.method, kSseMethod);
        expect(req.uri.path, kCompletionsPath);
        expect(req.headers['Authorization'], 'Bearer $kToken');
        expect(replayedMessages(req), <Map<String, Object?>>[
          const RemoteHistoryMessage(
            role: RemoteHistoryRole.user,
            content: kQueuedPrompt,
          ).toJson(),
        ]);

        final TurnQueueController queue = await service.getQueue(conv);
        expect(queue.items, isEmpty);
      },
    );

    test(
      'interruptAndSendNow with an unknown queue id fails without sending',
      () async {
        final transport = FakeHttpTransport(
          const <HttpResponseData>[],
          sseLines: kSingleTokenSse,
        );
        final service = serviceWith(transport);
        final String conv = await service.createConversation(kPreset);

        final List<TurnEvent> events =
            await service.interruptAndSendNow(conv, kQueueId).toList();

        expect(events, hasLength(1));
        expect(
          events.single,
          isA<TurnFailed>().having(
            (TurnFailed e) => e.message,
            'message',
            TurnFailureMessages.queuedMessageMissing,
          ),
        );
        expect(transport.requests, isEmpty);
      },
    );

    test(
      'regenerate on a conversation without a user prompt fails typed',
      () async {
        final transport = FakeHttpTransport(
          const <HttpResponseData>[],
          sseLines: kSingleTokenSse,
        );
        final service = serviceWith(transport);
        final String conv = await service.createConversation(kPreset);

        final List<TurnEvent> events =
            await service.regenerate(conv, kUnknownMessageId).toList();

        expect(events, hasLength(1));
        expect(
          events.single,
          isA<TurnFailed>().having(
            (TurnFailed e) => e.message,
            'message',
            TurnFailureMessages.regenerateWithoutUserPrompt,
          ),
        );
        expect(transport.requests, isEmpty);
      },
    );

    test('regenerate on an unknown conversation fails typed', () async {
      final transport = FakeHttpTransport(
        const <HttpResponseData>[],
        sseLines: kSingleTokenSse,
      );
      final service = serviceWith(transport);

      final List<TurnEvent> events =
          await service.regenerate(kUnknownConv, kUnknownMessageId).toList();

      expect(events, hasLength(1));
      expect(
        events.single,
        isA<TurnFailed>().having(
          (TurnFailed e) => e.message,
          'message',
          TurnFailureMessages.regenerateWithoutUserPrompt,
        ),
      );
      expect(transport.requests, isEmpty);
    });

    test('regenerate replays the last user prompt exactly once', () async {
      final transport = FakeHttpTransport(
        const <HttpResponseData>[],
        sseLines: kSingleTokenSse,
      );
      final service = serviceWith(transport);
      final String conv = await service.createConversation(kPreset);

      final List<TurnEvent> firstTurn =
          await service.send(conv, userTurn(kFirstPrompt)).toList();
      expect(firstTurn.whereType<TurnFailed>(), isEmpty);
      expect(firstTurn.last, isA<TurnCompleted>());

      final List<TurnEvent> regenerated =
          await service.regenerate(conv, kUnknownMessageId).toList();
      expect(regenerated.whereType<TurnFailed>(), isEmpty);
      expect(regenerated.last, isA<TurnCompleted>());

      expect(transport.requests, hasLength(2));
      final List<Map<String, Object?>> expected = <Map<String, Object?>>[
        userEntry(kFirstPrompt),
      ];
      expect(replayedMessages(transport.requests[0]), expected);
      // The trailing assistant answer and the re-sent prompt are popped
      // before `send` re-appends the prompt, so the replay is identical.
      expect(replayedMessages(transport.requests[1]), expected);
    });
  });

  group('RemoteBackendService conversation lookup and stream decoding', () {
    const String kUnknownConv = 'conv_missing';
    const String kNotJsonChunk = 'data: {"choices":[{"delta":{"content":';
    const String kWrongTypeChunk =
        'data: {"choices":[{"delta":{"content":42}}]}';
    const String kWrongTypeDetail = '"delta.content" is not a string';
    const String kUsageFrame = 'data: {"choices":[],"usage":{"total":3}}';
    const String kFinishFrame =
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}';
    const String kCommentFrame = ': keep-alive';

    test('getConversation returns the created summary', () async {
      final service = serviceWith(
        FakeHttpTransport(const <HttpResponseData>[]),
      );
      final String conv = await service.createConversation(kPreset);

      final ConversationSummary summary = await service.getConversation(conv);

      expect(summary.id.field0, conv);
      expect(summary.preset.field0, kPreset);
    });

    test(
      'getConversation with an unknown id throws the typed not-found error',
      () async {
        final service = serviceWith(
          FakeHttpTransport(const <HttpResponseData>[]),
        );

        await expectLater(
          service.getConversation(kUnknownConv),
          throwsA(
            isA<ChatError_ConversationNotFound>().having(
              (ChatError_ConversationNotFound e) => e.id.field0,
              'id',
              kUnknownConv,
            ),
          ),
        );
      },
    );

    test('an unparseable chunk ends the turn with a typed failure', () async {
      final transport = FakeHttpTransport(
        const <HttpResponseData>[],
        sseLines: const <String>[kNotJsonChunk, kSseDone],
      );
      final service = serviceWith(transport);
      final String conv = await service.createConversation(kPreset);

      final List<TurnEvent> events =
          await service.send(conv, userTurn(kFirstPrompt)).toList();

      expect(events.first, isA<TurnStarted>());
      expect(events.whereType<TurnCompleted>(), isEmpty);
      expect(events.whereType<TextDelta>(), isEmpty);
      expect(
        events.last,
        isA<TurnFailed>().having(
          (TurnFailed e) => e.message,
          'message',
          startsWith(TurnFailureMessages.malformedStreamChunkPrefix),
        ),
      );
    });

    test(
      'a chunk with a wrongly typed field names the field in the failure',
      () async {
        final transport = FakeHttpTransport(
          const <HttpResponseData>[],
          sseLines: const <String>[kWrongTypeChunk, kSseDone],
        );
        final service = serviceWith(transport);
        final String conv = await service.createConversation(kPreset);

        final List<TurnEvent> events =
            await service.send(conv, userTurn(kFirstPrompt)).toList();

        expect(
          events.last,
          isA<TurnFailed>().having(
            (TurnFailed e) => e.message,
            'message',
            allOf(
              startsWith(TurnFailureMessages.malformedStreamChunkPrefix),
              contains(kWrongTypeDetail),
            ),
          ),
        );
      },
    );

    test('a failed turn records no partial assistant answer', () async {
      final transport = FakeHttpTransport(
        const <HttpResponseData>[],
        sseLines: const <String>[
          'data: {"choices":[{"delta":{"content":"$kAnswerToken"}}]}',
          kWrongTypeChunk,
          kSseDone,
        ],
      );
      final service = serviceWith(transport);
      final String conv = await service.createConversation(kPreset);

      final List<TurnEvent> first =
          await service.send(conv, userTurn(kFirstPrompt)).toList();
      expect(
        first.whereType<TextDelta>().map((TextDelta e) => e.text),
        <String>[kAnswerToken],
      );
      expect(first.last, isA<TurnFailed>());

      final List<TurnEvent> second =
          await service.send(conv, userTurn(kSecondPrompt)).toList();
      expect(second.last, isA<TurnFailed>());

      expect(transport.requests, hasLength(2));
      // Neither the partial assistant token nor the failed turn's user prompt
      // remains in history ([P1-7]), so the next request sends a clean prompt
      // without [failed_user, new_user] duplication.
      expect(replayedMessages(transport.requests[1]), <Map<String, Object?>>[
        userEntry(kSecondPrompt),
      ]);
    });

    test('usage, finish and comment frames are tolerated as no-ops', () async {
      final transport = FakeHttpTransport(
        const <HttpResponseData>[],
        sseLines: const <String>[
          kCommentFrame,
          'data: {"choices":[{"delta":{"content":"$kAnswerToken"}}]}',
          kFinishFrame,
          kUsageFrame,
          kSseDone,
        ],
      );
      final service = serviceWith(transport);
      final String conv = await service.createConversation(kPreset);

      final List<TurnEvent> events =
          await service.send(conv, userTurn(kFirstPrompt)).toList();

      expect(events.whereType<TurnFailed>(), isEmpty);
      expect(
        events.whereType<TextDelta>().map((TextDelta e) => e.text),
        <String>[kAnswerToken],
      );
      expect(events.last, isA<TurnCompleted>());
    });
  });

  group('RemoteBackendService downloadModel', () {
    const String kModelId = 'flm-remote';
    const String kModelsPath = '/v1/models';
    const String kRefusedReason = 'connection refused';
    const Map<String, Object?> kModelsListing = <String, Object?>{
      'object': 'list',
      'data': <Object?>[
        <String, Object?>{'id': kModelId},
      ],
    };

    test(
      'a transport error yields the failed variant and never ready',
      () async {
        final transport = FakeHttpTransport(
          const <HttpResponseData>[],
          transportFailure: const SocketException(kRefusedReason),
        );
        final service = serviceWith(transport);

        final List<DownloadProgress> events =
            await service.downloadModel(kModelId).toList();

        expect(events.whereType<DownloadProgress_Ready>(), isEmpty);
        expect(events, hasLength(1));
        expect(
          events.single,
          isA<DownloadProgress_Failed>().having(
            (DownloadProgress_Failed e) => e.error,
            'error',
            allOf(
              contains(kModelId),
              contains(kModelsPath),
              contains(kRefusedReason),
            ),
          ),
        );
        expect(transport.requests.single.method, 'GET');
        expect(transport.requests.single.uri.path, kModelsPath);
      },
    );

    test(
      'a non-2xx listing yields the failed variant and never ready',
      () async {
        final transport = FakeHttpTransport(<HttpResponseData>[
          jsonResponse(kStatusInternal, <String, Object?>{'error': 'boom'}),
        ]);
        final service = serviceWith(transport);

        final List<DownloadProgress> events =
            await service.downloadModel(kModelId).toList();

        expect(events.whereType<DownloadProgress_Ready>(), isEmpty);
        expect(events, hasLength(1));
        expect(
          events.single,
          isA<DownloadProgress_Failed>().having(
            (DownloadProgress_Failed e) => e.error,
            'error',
            allOf(contains('$kStatusInternal'), contains(kModelsPath)),
          ),
        );
      },
    );

    test('a 2xx listing yields ready', () async {
      final transport = FakeHttpTransport(<HttpResponseData>[
        jsonResponse(kStatusOk, kModelsListing),
      ]);
      final service = serviceWith(transport);

      final List<DownloadProgress> events =
          await service.downloadModel(kModelId).toList();

      expect(events.whereType<DownloadProgress_Failed>(), isEmpty);
      expect(events, hasLength(1));
      expect(
        events.single,
        isA<DownloadProgress_Ready>().having(
          (DownloadProgress_Ready e) => e.path,
          'path',
          endsWith('$kModelsPath/$kModelId'),
        ),
      );
    });
  });
}
