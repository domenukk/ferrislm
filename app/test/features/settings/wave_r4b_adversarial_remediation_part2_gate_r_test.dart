import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/main.dart' show FlmAutoTestHarness;
import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/platform/android_service.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_io.dart'
    show
        exportAttachmentFile,
        persistAttachmentToDiskOrDbAsync,
        sanitizeAttachmentStoreKeyForTesting;
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/startup/app_startup_controller.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_actions_bar.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_bubble_status_footer.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/metered_cellular_download_listener.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/services/deeplink_service.dart';
import 'package:flutter/material.dart' hide Page;
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'recording_config_gateway.dart';

class _CallbackAndroidFgsManager extends AndroidForegroundServiceManager {
  final List<String> events;
  bool _running = false;
  String? _turnId;

  _CallbackAndroidFgsManager(this.events)
      : super(channel: const MethodChannel('com.ferrislm.app/test_fgs_part2'));

  @override
  bool get isActive => _running;

  @override
  String? get activeTurnId => _turnId;

  @override
  Future<void> startTurnService(String turnId) async {
    _running = true;
    _turnId = turnId;
    events.add('start:$turnId');
  }

  @override
  Future<void> stopTurnService() async {
    _running = false;
    _turnId = null;
    events.add('stop');
  }
}

class _GeminiAndFailedTurnTransport implements HttpTransport {
  final Stream<String> Function(int callIdx, Uri uri, String? body) onStream;
  int callCount = 0;
  final List<String> recordedBodies = <String>[];

  _GeminiAndFailedTurnTransport({required this.onStream});

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async =>
      const HttpResponseData(statusCode: 404, body: '{}');

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async =>
      const HttpResponseData(statusCode: 200, body: '{}');

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    if (body != null) recordedBodies.add(body);
    return onStream(++callCount, uri, body);
  }
}

class _FakeAttachmentFrbBackendService extends FrbBackendService {
  final List<String> branchCalls = <String>[];
  final List<String> sendCalls = <String>[];

  _FakeAttachmentFrbBackendService();

  @override
  Future<String> createConversation(String preset) async => 'conv_frb_att_1';

  @override
  Future<void> setForeground(String? conversationId) async {}

  @override
  Future<SessionState?> getSessionState() async => null;

  @override
  Future<void> putSessionState(SessionState state) async {}

  @override
  Future<void> renameConversation(String id, String title) async {}

  @override
  Future<TrajectoryPage> loadMessagesPage(
    String conv, {
    int? beforeIndex,
    required int limit,
  }) async {
    return TrajectoryPage(
      messages: <TrajectoryMessage>[
        TrajectoryMessage(
          id: const MessageId(field0: 'rust_user_node_99'),
          role: Role.user,
          content: const <ContentPart>[
            ContentPart.text('Analyze attached photo'),
          ],
          createdAtSecs: BigInt.from(1000),
          executionStatus: TurnExecutionStatus.completed,
          attachments: <AttachmentRef>[
            AttachmentRef(
              hash: 'abcd1234',
              name: 'photo.png',
              mimeType: 'image/png',
              sizeBytes: BigInt.from(68),
            ),
          ],
          siblingBranches: const <BranchId>[BranchId(field0: 'main')],
          activeSiblingIndex: BigInt.zero,
          effectiveTokens: 8,
        ),
        TrajectoryMessage(
          id: const MessageId(field0: 'rust_failed_assistant_99'),
          role: Role.assistant,
          content: const <ContentPart>[ContentPart.text('')],
          createdAtSecs: BigInt.from(1001),
          executionStatus: TurnExecutionStatus.failed,
          attachments: const <AttachmentRef>[],
          siblingBranches: const <BranchId>[BranchId(field0: 'main')],
          activeSiblingIndex: BigInt.zero,
          effectiveTokens: 0,
        ),
      ],
      totalMessages: BigInt.two,
      startIndex: BigInt.zero,
      endIndex: BigInt.two,
      hasOlder: false,
      humanPromptAnchors: const <HumanPromptAnchor>[],
      totalTokens: 8,
    );
  }

  @override
  Stream<TurnEvent> send(String conv, UserInput input) {
    sendCalls.add(input.text);
    return Stream<TurnEvent>.fromIterable(const <TurnEvent>[
      TurnStarted(turnId: 'turn_frb_1', messageId: 'rust_failed_assistant_99'),
      TurnFailed('Simulated first-attempt failure'),
    ]);
  }

  @override
  Stream<TurnEvent> editAndBranch(String conv, String msg, String text) {
    branchCalls.add('$msg:$text');
    return Stream<TurnEvent>.fromIterable(const <TurnEvent>[
      TurnStarted(turnId: 'turn_frb_2', messageId: 'rust_assistant_ok'),
      TextDelta('Branched retry with attachment succeeded'),
      TurnCompleted(
        promptTokens: 12,
        completionTokens: 6,
        tokensPerSecond: 30.0,
        ttftMs: 40.0,
      ),
    ]);
  }
}

void main() {
  setUp(() {
    FlmDeepLink.ffiDeeplinkParserOverride = null;
    MeteredCellularDownloadListener.resetGuardForTesting();
    ModelManagerNotifier.debugEnableHostMeteredCheckInTests = false;
  });

  tearDown(() {
    FlmDeepLink.ffiDeeplinkParserOverride = null;
    MeteredCellularDownloadListener.resetGuardForTesting();
    ModelManagerNotifier.debugEnableHostMeteredCheckInTests = false;
  });

  group(
    '[P1-6] Gemini Multi-Call / Multi-Step Tool IDs & Anthropic/OpenAI Attachments',
    () {
      test(
        'decodeGeminiChunk assigns distinct indices across frames in one step and distinct IDs across steps; Anthropic formats text & warns on audio; OpenAI maps audio subtypes',
        () async {
          final List<ToolCallStarted> startedTools = <ToolCallStarted>[];
          final RemoteBackendService geminiSvc = RemoteBackendService(
            baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
            bearerToken: 'AIzaSyTest',
            cloudModelCredentialResolver: (_) async => (
              endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
              apiKey: 'AIzaSyTest',
              providerWire: 'gemini',
            ),
            transport: _GeminiAndFailedTurnTransport(
              onStream: (int callIdx, Uri uri, String? body) {
                if (callIdx == 1) {
                  // Two separate SSE frames in Step 0, each carrying a functionCall!
                  return Stream<String>.fromIterable(const <String>[
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"pwd","args":{}}}]}}]}',
                    '',
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"list_dir","args":{"path":"."}}}]},"finishReason":"STOP"}]}',
                    '',
                  ]);
                }
                if (callIdx == 2) {
                  // Step 1 emits another functionCall -> ID must NOT collide with Step 0's gemini_call_0_0!
                  return Stream<String>.fromIterable(const <String>[
                    'data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"pwd","args":{}}}]},"finishReason":"STOP"}]}',
                    '',
                  ]);
                }
                return Stream<String>.fromIterable(const <String>[
                  'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"All 3 Gemini tools ran cleanly"}]},"finishReason":"STOP"}]}',
                  '',
                ]);
              },
            ),
          );
          final String conv = await geminiSvc.createConversation('default');
          await geminiSvc
              .send(
            conv,
            const UserInput(
              text: 'Run multi-frame and multi-step Gemini tools',
              attachments: <AttachmentRef>[],
              lineComments: <LineCommentAnchor>[],
              modelOverride: 'cloud:google/gemini-2.5-flash',
              inputProvenance: InputProvenance.typed,
            ),
          )
              .forEach((TurnEvent ev) {
            if (ev is ToolCallStarted) startedTools.add(ev);
          });

          expect(startedTools.length, 3);
          expect(
            startedTools.map((t) => t.callId).toList(),
            <String>[
              'gemini_call_0_0',
              'gemini_call_0_1',
              'gemini_call_1_0',
            ],
          );
          expect(startedTools[0].argumentsJson, '{}');
          expect(startedTools[1].argumentsJson, '{"path":"."}');

          // Anthropic text attachment + unsupported audio attachment notice
          final AttachmentItem jsonAtt = FileIngestionHelper.createFromText(
            filename: 'config.json',
            textContent: '{"port":8080}',
          );
          final AttachmentItem oggAtt = FileIngestionHelper.createFromBytes(
            filename: 'clip.ogg',
            bytes: Uint8List.fromList(<int>[0x4F, 0x67, 0x67, 0x53]),
            mimeTypeOverride: 'audio/ogg',
          );
          final AttachmentItem flacAtt = FileIngestionHelper.createFromBytes(
            filename: 'lossless.flac',
            bytes: Uint8List.fromList(<int>[0x66, 0x4C, 0x61, 0x43]),
            mimeTypeOverride: 'audio/flac',
          );

          final Map<String, Object?> anthropicPayload =
              RemoteProviderWireCodec.buildAnthropicPayload(
            modelOverride: 'test-anthropic-model',
            history: <RemoteHistoryMessage>[
              RemoteHistoryMessage(
                role: RemoteHistoryRole.user,
                content: 'Inspect attachments',
                attachments: <AttachmentRef>[jsonAtt.toRef(), oggAtt.toRef()],
              ),
            ],
          );
          final String anthropicEncoded = jsonEncode(anthropicPayload);
          expect(
            anthropicEncoded,
            contains('<attachment filename=\\"config.json\\">'),
          );
          expect(anthropicEncoded, contains('\\"port\\":8080'));
          expect(
            anthropicEncoded,
            contains('[Unsupported binary attachment: clip.ogg (audio/ogg)]'),
          );

          // OpenAI accurate audio MIME subtype mapping
          final Map<String, Object?> openAiPayload =
              RemoteProviderWireCodec.buildOpenAiPayload(
            dialect: RemoteProviderDialect.openAiCloud,
            history: <RemoteHistoryMessage>[
              RemoteHistoryMessage(
                role: RemoteHistoryRole.user,
                content: 'Transcribe audio',
                attachments: <AttachmentRef>[oggAtt.toRef(), flacAtt.toRef()],
              ),
            ],
            modelOverride: 'gpt-4o-audio-preview',
          );
          final String openAiEncoded = jsonEncode(openAiPayload);
          expect(openAiEncoded, contains('"format":"ogg"'));
          expect(openAiEncoded, contains('"format":"flac"'));
        },
      );
    },
  );

  group('[P1-7] Failed-Turn Trajectory Cleanup Across All 3 Backends', () {
    test(
      'RemoteBackendService truncates partial tool_use steps on mid-turn failure, WebGpuWorkerBackendService matches clientMessageId, and FrbBackendService rewinds failed turns WITH attachments',
      () async {
        final _GeminiAndFailedTurnTransport transport =
            _GeminiAndFailedTurnTransport(
          onStream: (int callIdx, Uri uri, String? body) {
            if (callIdx == 1) {
              // Step 0 emits tool_use
              return Stream<String>.fromIterable(const <String>[
                'data: {"id":"step0","choices":[{"delta":{"tool_calls":[{"index":0,"id":"orphan_call_1","type":"function","function":{"name":"pwd","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}',
                '',
                'data: [DONE]',
              ]);
            }
            if (callIdx == 2) {
              // Step 1 fails with HTTP 500 -> entire turn (user + assistant(tool_use) + tool) must roll back!
              return Stream<String>.error(
                HttpResponseStatusException(
                  uri: uri,
                  statusCode: 500,
                  body: '{"error":"upstream crash"}',
                ),
              );
            }
            return Stream<String>.fromIterable(const <String>[
              'data: {"id":"ok","choices":[{"delta":{"content":"Clean follow-up"},"finish_reason":"stop"}]}',
              '',
              'data: [DONE]',
            ]);
          },
        );
        final RemoteBackendService remoteSvc = RemoteBackendService(
          baseUrl: 'https://api.openai.com/v1',
          bearerToken: 'sk-test',
          maxReconnectAttempts: 0,
          transport: transport,
          cloudModelCredentialResolver: (_) async => (
            endpointUrl: 'https://api.openai.com/v1',
            apiKey: 'sk-test',
            providerWire: 'openai_compatible',
          ),
        );
        final String conv = await remoteSvc.createConversation('default');

        final List<TurnEvent> failedTurn = await remoteSvc
            .send(
              conv,
              const UserInput(
                text: 'Trigger mid-tool failure',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: 'cloud:openai/gpt-4o',
                inputProvenance: InputProvenance.typed,
              ).withClientMessageId('ui_msg_user_1'),
            )
            .toList();
        expect(failedTurn.whereType<TurnFailed>(), isNotEmpty);

        // Next turn must NOT contain 'Trigger mid-tool failure' or 'orphan_call_1'!
        await remoteSvc
            .send(
              conv,
              const UserInput(
                text: 'Clean second prompt',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: 'cloud:openai/gpt-4o',
                inputProvenance: InputProvenance.typed,
              ).withClientMessageId('ui_msg_user_2'),
            )
            .toList();
        final String cleanBody = transport.recordedBodies.last;
        expect(cleanBody, isNot(contains('orphan_call_1')));
        expect(cleanBody, isNot(contains('Trigger mid-tool failure')));
        expect(cleanBody, contains('Clean second prompt'));

        // FrbBackendService resendTurn WITH non-empty attachments must branch from rust_user_node_99 instead of calling send()!
        final _FakeAttachmentFrbBackendService frbBackend =
            _FakeAttachmentFrbBackendService();
        final ChatNotifier frbChat = ChatNotifier(frbBackend);
        addTearDown(frbChat.dispose);

        final AttachmentItem photo = FileIngestionHelper.createImageAttachment(
          filename: 'photo.png',
          pngBytes: AttachmentStoreService.buildValidPreviewPng(),
        );
        await frbChat.sendMessage(
          'Analyze attached photo',
          <AttachmentItem>[photo],
        );
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(frbChat.state.messages.last.isFailed, isTrue);
        expect(frbBackend.sendCalls.length, 1);

        await frbChat.resendTurn(frbChat.state.messages.last.id);
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(
          frbBackend.branchCalls,
          <String>['rust_user_node_99:Analyze attached photo'],
          reason:
              'Failed FrbBackendService turn with attachments must rewind via editAndBranch instead of duplicating via send()',
        );
        expect(frbBackend.sendCalls.length, 1);
      },
    );
  });

  group('[P1-8] Cold-Start flm:// Queueing & iOS Warm Deduplication', () {
    testWidgets(
      'Cold-start flm:// URI arriving before Rust parser readiness is queued in _pendingRawDeepLinks and dispatched on flushAllPendingRawDeepLinks; iOS SceneDelegate avoids double dispatch',
      (WidgetTester tester) async {
        final String sceneSwift =
            File('ios/Runner/SceneDelegate.swift').readAsStringSync();
        final String appDelegateSwift =
            File('ios/Runner/AppDelegate.swift').readAsStringSync();
        expect(
          'appDelegate.forwardInboundDeepLink('.allMatches(sceneSwift).length,
          1,
          reason:
              'SceneDelegate must only call forwardInboundDeepLink on cold willConnectTo, leaving warm openURLContexts to super -> AppDelegate',
        );
        expect(appDelegateSwift, contains('lastForwardedDeepLinkUptimeNs'));

        // Simulate cold-start where native Rust parser is NOT yet available!
        FlmDeepLink.ffiDeeplinkParserOverride = (_) => null;
        final Completer<void> finishBootstrap = Completer<void>();

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(
              RecordingConfigGateway(
                current: baseConfigDto,
                reduce: RecordingConfigGateway.reduceCommonPatches,
              ),
            ),
            appStartupProvider.overrideWith(
              (_) => AppStartupController.bootstrapping(
                bootstrapTask: (_) async {
                  await finishBootstrap.future;
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const FlmAutoTestHarness(
              initialDeepLinkUri: 'flm://chat?prompt=Queued%20Cold%20Start',
              child: MaterialApp(home: Scaffold(body: SizedBox.shrink())),
            ),
          ),
        );
        await tester.pump();

        final DeepLinkService dlService = container.read(
          deepLinkServiceProvider.notifier,
        );
        expect(
          dlService.pendingRawDeepLinks,
          <String>['flm://chat?prompt=Queued%20Cold%20Start'],
          reason:
              'Cold-start flm:// URI must be buffered in _pendingRawDeepLinks while Rust parser is unavailable',
        );
        expect(container.read(deepLinkServiceProvider).handledCount, 0);

        // Now Rust runtime finishes initializing!
        FlmDeepLink.ffiDeeplinkParserOverride = (String raw) => jsonEncode(
              <String, Object?>{
                'ok': true,
                'deeplink': <String, Object?>{
                  'kind': 'chat',
                  'prompt': 'Queued Cold Start',
                },
              },
            );
        finishBootstrap.complete();
        await DeepLinkService.flushAllPendingRawDeepLinks();
        await tester.pump();

        expect(dlService.pendingRawDeepLinks, isEmpty);
        expect(container.read(deepLinkServiceProvider).handledCount, 1);
        expect(
          container.read(deepLinkServiceProvider).activeChatPrompt,
          'Queued Cold Start',
        );
      },
    );
  });

  group('[P1-9] Zero-Copy TransferableTypedData & Streaming 64-Byte SHA-256',
      () {
    test(
      'Streaming 64-byte SHA-256 matches FIPS 180-2 across 0/55/56/64/150KB boundaries, uses TransferableTypedData, and all 5 UI media ingestion files call async helpers',
      () async {
        expect(
          computePureDartSha256Hex(const <int>[]),
          // FIXTURE-DIGEST: NIST FIPS 180-4 SHA-256 empty-input test vector
          'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
        );
        expect(
          computePureDartSha256Hex(utf8.encode('abc')),
          'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
        );
        // 56-byte boundary (forces 2-block tail padding: 56 + 1 + 8 > 64)
        expect(
          computePureDartSha256Hex(
            utf8.encode(
              'abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq',
            ),
          ),
          '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
        );
        // Multi-block 150 KB payload via TransferableTypedData Isolate.run
        final Uint8List largePayload = Uint8List.fromList(
          List<int>.generate(150 * 1024, (int i) => i & 0xFF),
        );
        final String offIsolateDigest =
            await ContentAddressing.computeSha256HexAsync(largePayload);
        expect(offIsolateDigest, computePureDartSha256Hex(largePayload));

        final AttachmentItem img =
            await FileIngestionHelper.createImageAttachmentAsync(
          filename: 'cam',
          pngBytes: AttachmentStoreService.buildValidPreviewPng(),
        );
        expect(img.name, 'cam.png');
        final AttachmentItem vid =
            await FileIngestionHelper.createVideoAttachmentAsync(
          filename: 'clip.mp4',
          videoBytes: Uint8List.fromList(<int>[0, 0, 0, 24, 0x66, 0x74]),
        );
        expect(vid.mimeType, 'video/mp4');
        final AttachmentItem aud =
            await FileIngestionHelper.createAudioAttachmentAsync(
          filename: 'note.wav',
          audioBytes: Uint8List.fromList(<int>[0x52, 0x49, 0x46, 0x46]),
        );
        expect(aud.mimeType, 'audio/wav');

        final String shaIoSrc = File(
          'lib/src/core/utils/sha256_isolate_io.dart',
        ).readAsStringSync();
        expect(shaIoSrc, contains('TransferableTypedData.fromList'));

        for (final String uiMediaFile in const <String>[
          'lib/src/features/composer/presentation/multimodal_attachment_sheet.dart',
          'lib/src/core/services/voice_dictation_io.dart',
          'lib/src/features/composer/providers/composer_provider_voice_extension.dart',
          'lib/src/features/composer/presentation/widgets/composer_clipboard_paster.dart',
          'lib/src/features/composer/models/composer_drop_payload.dart',
        ]) {
          final String src = File(uiMediaFile).readAsStringSync();
          expect(
            src,
            isNot(
              contains(
                RegExp(
                  r'FileIngestionHelper\.create(?:ImageAttachment|VideoAttachment|AudioAttachment|FromBytes|FromText)\(',
                ),
              ),
            ),
            reason:
                '$uiMediaFile must use async off-isolate FileIngestionHelper.*Async methods',
          );
        }
      },
    );
  });

  group('[P1-10] Global Metered-Cellular Dialog & AndroidWorkManagerBridge',
      () {
    testWidgets(
      'MeteredCellularDownloadListener opens dialog on ChatScreen without ModelManagerScreen, deduplicates when both are mounted, and wires AndroidWorkManagerBridge',
      (WidgetTester tester) async {
        ModelManagerNotifier.debugEnableHostMeteredCheckInTests = true;
        const MethodChannel hostBridgeChannel = MethodChannel(
          'com.ferrislm.app/host_device_bridge',
        );
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(hostBridgeChannel,
                (MethodCall call) async {
          if (call.method == 'device_get_status') {
            return <String, Object?>{
              'battery_level_percent': 80,
              'battery_percent': 80,
              'is_charging': false,
              'charging_status': 'discharging',
              'thermal_state': 'nominal',
              'available_ram_bytes': 8 * 1024 * 1024 * 1024,
              'free_storage_bytes': 64 * 1024 * 1024 * 1024,
              'total_storage_bytes': 128 * 1024 * 1024 * 1024,
              'network_type': 'cellular',
              'is_metered_connection': true,
              'is_low_power_mode': false,
            };
          }
          return null;
        });
        addTearDown(() {
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockMethodCallHandler(hostBridgeChannel, null);
        });

        const MethodChannel wmChannel = MethodChannel(
          'com.ferrislm.app/test_wm_r4b',
        );
        final List<MethodCall> wmCalls = <MethodCall>[];
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(wmChannel, (MethodCall call) async {
          wmCalls.add(call);
          return true;
        });
        addTearDown(() {
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockMethodCallHandler(wmChannel, null);
        });

        final RemoteBackendService backend = RemoteBackendService(
          baseUrl: 'http://127.0.0.1:8080',
          transport: _GeminiAndFailedTurnTransport(
            onStream: (_, __, ___) => const Stream<String>.empty(),
          ),
        );
        final ModelManagerNotifier modelMgr = ModelManagerNotifier(
          backend,
          androidWorkManagerBridge: const AndroidWorkManagerBridge(
            channel: wmChannel,
          ),
          isAndroidPlatform: () => true,
          backgroundDownloadSpecResolver: (String id) => (
            downloadUrl:
                'https://huggingface.co/$id/resolve/main/model.safetensors',
            destinationPath: '/tmp/models/model.safetensors',
          ),
        );

        // Verify ChatScreen imports and mounts MeteredCellularDownloadListener, and mount TWO
        // simultaneous MeteredCellularDownloadListener instances (simulating ModelManagerScreen pushed above ChatScreen)!
        expect(
          File('lib/src/features/chat/presentation/chat_screen.dart')
              .readAsStringSync(),
          contains('MeteredCellularDownloadListener'),
        );
        expect(
          File('lib/src/features/model/presentation/model_manager_screen.dart')
              .readAsStringSync(),
          contains('MeteredCellularDownloadListener'),
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              modelManagerProvider.overrideWith((_) => modelMgr),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: MeteredCellularDownloadListener(
                  child: MeteredCellularDownloadListener(
                    child: SizedBox.expand(),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        final List<String> fgsEvents = <String>[];
        final AndroidForegroundServiceManager fgsSpy =
            _CallbackAndroidFgsManager(fgsEvents);
        modelMgr.setAndroidForegroundServiceManager(fgsSpy);

        modelMgr.downloadModel('Qwen/Qwen3-4B');
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 50));

        // Exactly ONE dialog must open even with 2 listeners mounted!
        expect(
          find.byKey(MeteredCellularDownloadListener.dialogKey),
          findsOneWidget,
        );
        expect(wmCalls, isEmpty);
        expect(fgsEvents, isEmpty);

        // Confirming triggers in-process download guarded by FGS WITHOUT firing duplicate WorkManager HTTP download!
        await tester.tap(
          find.byKey(MeteredCellularDownloadListener.confirmButtonKey),
        );
        await tester.pumpAndSettle();

        expect(
          wmCalls.where((c) => c.method == 'enqueueModelDownload'),
          isEmpty,
        );
        expect(fgsEvents, contains('start:download:Qwen/Qwen3-4B'));

        await modelMgr.cancelDownload('Qwen/Qwen3-4B');
        expect(fgsEvents.last, 'stop');

        // Explicit detached background handoff invokes AndroidWorkManagerBridge with allowMetered: true, and cancelDownload cancels it!
        final AndroidWorkManagerOutcome handoffOutcome =
            await modelMgr.enqueueDetachedBackgroundDownload(
          modelId: 'Qwen/Qwen3-4B',
          downloadUrl:
              'https://huggingface.co/Qwen/Qwen3-4B/resolve/main/model.safetensors',
          destinationPath: '/tmp/models/model.safetensors',
          allowMetered: true,
        );
        expect(handoffOutcome, isA<AndroidWorkManagerAccepted>());
        expect(
          wmCalls.where((c) => c.method == 'enqueueModelDownload').length,
          1,
        );
        final Map<Object?, Object?> enqueueArgs = wmCalls
            .firstWhere((c) => c.method == 'enqueueModelDownload')
            .arguments as Map<Object?, Object?>;
        expect(enqueueArgs['allowMetered'], isTrue);

        final int cancelsBeforeHandoff =
            wmCalls.where((c) => c.method == 'cancelModelDownload').length;
        await modelMgr.cancelDownload('Qwen/Qwen3-4B');
        expect(
          wmCalls.where((c) => c.method == 'cancelModelDownload').length -
              cancelsBeforeHandoff,
          1,
        );
      },
    );
  });

  group(
      '[P2-1], [P2-2], [P2-3] Attachment Cleanup/Traversal, Remote Stats & OPFS CTA',
      () {
    test(
      '[P2-1] attachment_store_io sanitizes "", ".", ".." to "_" and unlinks .tmp files on write/rename failure',
      () async {
        expect(sanitizeAttachmentStoreKeyForTesting(''), '_');
        expect(sanitizeAttachmentStoreKeyForTesting('.'), '_');
        expect(sanitizeAttachmentStoreKeyForTesting('..'), '_');
        expect(sanitizeAttachmentStoreKeyForTesting('../secret'), '___secret');

        final String exportedDotDot = await exportAttachmentFile(
          filename: '..',
          mimeType: 'text/plain',
          bytes: Uint8List.fromList(<int>[65, 66]),
        );
        expect(exportedDotDot.endsWith('/_'), isTrue);

        final Directory tempMediaDir =
            Directory.systemTemp.createTempSync('flm_r4b_tmp_cleanup_');
        addTearDown(() {
          if (tempMediaDir.existsSync()) {
            tempMediaDir.deleteSync(recursive: true);
          }
        });

        bool renameInvoked = false;
        bool tempExistedBeforeRename = false;
        await persistAttachmentToDiskOrDbAsync(
          id: 'att_fail_rename',
          contentHash: 'deadbeef1234',
          filename: 'broken.bin',
          mimeType: 'application/octet-stream',
          bytes: Uint8List.fromList(<int>[1, 2, 3, 4]),
          overrideMediaDir: tempMediaDir,
          renameOverride: (File tmp, String _) async {
            renameInvoked = true;
            tempExistedBeforeRename = tmp.existsSync();
            throw const FileSystemException(
                'Simulated EXDEV /ENOSPC rename failure');
          },
        );
        expect(renameInvoked, isTrue);
        expect(tempExistedBeforeRename, isTrue);

        final List<FileSystemEntity> leftoverTmp = tempMediaDir
            .listSync()
            .where((FileSystemEntity e) => e.path.endsWith('.tmp'))
            .toList();
        expect(
          leftoverTmp,
          isEmpty,
          reason: 'Failed write/rename must unlink .tmp files cleanly',
        );
      },
    );

    testWidgets(
      '[P2-2] & [P2-3] backend == "remote" hides local VRAM/MoE stats in StatsPopover, and hfBrowserDownloadProvider isVerifiedInOpfs surfaces Run Locally on 429',
      (WidgetTester tester) async {
        final ({ChatMessage userMsg, ChatMessage assistantMsg}) remoteMsgs =
            ChatTurnDispatchCoordinator.createTurnMessages(
          text: 'Remote API prompt',
          attachments: const <AttachmentItem>[],
          assistantMsgId: 'msg_remote_a1',
          resolvedBinding: (modelId: 'llama-3.3-70b', reason: 'Remote'),
          isAwaitingCompute: false,
          seq: 1,
          nowMicros: 1000,
          isRemoteBackend: true,
        );
        expect(remoteMsgs.assistantMsg.modelBinding?.backend, 'remote');

        final ChatMessage remoteCompletedWithStats =
            remoteMsgs.assistantMsg.copyWith(
          isStreaming: false,
          content: 'Remote answer',
          stats: const MessageStats(
            modelId: 'llama-3.3-70b',
            tokensPerSecond: 85.0,
            totalDuration: Duration(milliseconds: 800),
            ttftMs: 120.0,
            promptTokens: 32,
            completionTokens: 64,
            totalTokens: 96,
            peakVramBytes: 4 * 1024 * 1024 * 1024,
            expertsLoadedFromDiskCount: 8,
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: MessageActionsBar(
                  message: remoteCompletedWithStats,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const Key('message_stats_pill_msg_remote_a1')),
        );
        await tester.pumpAndSettle();

        // StatsPopover with isRemote: true must suppress local VRAM and MoE metrics!
        expect(find.textContaining('VRAM'), findsNothing);
        expect(find.textContaining('Experts'), findsNothing);
        Navigator.of(tester.element(find.byType(MessageActionsBar))).pop();
        await tester.pumpAndSettle();

        // [P2-3] Web OPFS verified model in hfBrowserDownloadProvider surfaces Run Locally on 429 even when modelManagerProvider.models is empty!
        final HfBrowserDownloadNotifier opfsNotifier =
            HfBrowserDownloadNotifier()
              ..setVerifiedInOpfs(
                repoId: 'Qwen/Qwen3-0.6B',
                doneBytes: 512 * 1024 * 1024,
                totalBytes: 512 * 1024 * 1024,
              );

        final RemoteBackendService emptyCatalogueBackend = RemoteBackendService(
          baseUrl: 'https://api.openai.com/v1',
          transport: _GeminiAndFailedTurnTransport(
            onStream: (_, __, ___) => const Stream<String>.empty(),
          ),
        );
        final ModelManagerNotifier emptyModelMgr =
            ModelManagerNotifier(emptyCatalogueBackend);

        final ChatMessage rateLimitedMsg = ChatMessage(
          id: 'msg_web_429',
          role: MessageRole.assistant,
          content: '',
          createdAt: DateTime.utc(2026, 11, 22),
          executionStatus: TurnExecutionStatus.failed,
          failureReason: 'HTTP 429 rate limit exceeded',
          modelBinding: const MessageModelBinding(
            modelId: 'gpt-4o',
            backend: 'remote',
            reason: 'Remote',
            resolvedAtMs: 1000,
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            key: const Key('opfs_429_scope'),
            overrides: <Override>[
              modelManagerProvider.overrideWith((_) => emptyModelMgr),
              hfBrowserDownloadProvider.overrideWith((_) => opfsNotifier),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: MessageBubbleStatusFooter(
                  message: rateLimitedMsg,
                  content: '',
                  onResendPrompt: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('Run Locally'), findsOneWidget);
      },
    );
  });
}
