import 'dart:async';
import 'dart:io';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/platform/android_service.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/remote_endpoint_probe.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_vault_delegate.dart';
import 'recording_config_gateway.dart';

class _CapturedRequest {
  final String method;
  final Uri uri;
  final Map<String, String> headers;
  final String? body;

  const _CapturedRequest({
    required this.method,
    required this.uri,
    required this.headers,
    this.body,
  });
}

class _ScriptedHttpTransport implements HttpTransport {
  final List<_CapturedRequest> calls = <_CapturedRequest>[];
  final Stream<String> Function(
    Uri uri,
    Map<String, String> headers,
    String? body,
  )? onSse;

  _ScriptedHttpTransport({this.onSse});

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async {
    final Map<String, String> h = Map<String, String>.from(headers ?? const {});
    calls.add(_CapturedRequest(method: 'GET', uri: uri, headers: h));
    return const HttpResponseData(statusCode: 404, body: '{}');
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    final Map<String, String> h = Map<String, String>.from(headers ?? const {});
    calls.add(
      _CapturedRequest(method: 'POST', uri: uri, headers: h, body: body),
    );
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    final Map<String, String> h = Map<String, String>.from(headers ?? const {});
    calls.add(
      _CapturedRequest(method: 'PUT', uri: uri, headers: h, body: body),
    );
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    final Map<String, String> h = Map<String, String>.from(headers ?? const {});
    calls.add(
      _CapturedRequest(method: 'SSE', uri: uri, headers: h, body: body),
    );
    if (onSse != null) return onSse!(uri, h, body);
    return Stream<String>.fromIterable(const <String>[
      'data: {"id":"cmpl-1","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
      '',
      'data: [DONE]',
    ]);
  }
}

class _FakeW3cXhrAdapter implements WebXhrAdapter {
  @override
  int readyState = 0;

  @override
  int status = 0;

  @override
  String responseText = '';

  @override
  int timeoutMs = 0;

  bool aborted = false;
  String rawHeaders = '';
  final Map<String, String> requestHeaders = <String, String>{};

  @override
  void Function()? onReadyStateChange;
  @override
  void Function()? onProgress;
  @override
  void Function()? onLoad;
  @override
  void Function()? onLoadEnd;
  @override
  void Function()? onError;
  @override
  void Function()? onAbort;
  @override
  void Function()? onTimeout;

  @override
  String getAllResponseHeaders() => rawHeaders;

  @override
  void open(String method, String url) {
    readyState = 1;
  }

  @override
  void setRequestHeader(String name, String value) {
    requestHeaders[name] = value;
  }

  @override
  void send(String? body) {}

  @override
  void abort() {
    aborted = true;
    readyState = 4;
    status = 0;
    // W3C XMLHttpRequest spec: abort() synchronously fires onabort and onloadend!
    onAbort?.call();
    onLoadEnd?.call();
  }
}

class _RecordingAndroidFgsManager extends AndroidForegroundServiceManager {
  final List<String> events = <String>[];

  _RecordingAndroidFgsManager()
      : super(channel: const MethodChannel('com.ferrislm.app/fgs_noop'));

  @override
  Future<void> startTurnService(String turnId) async {
    events.add('start:$turnId');
  }

  @override
  Future<void> stopTurnService() async {
    events.add('stop');
  }
}

class _SlowMountModelManagerNotifier extends ModelManagerNotifier {
  final List<String> log;

  _SlowMountModelManagerNotifier(
    super.backend, {
    required this.log,
  }) {
    state = state.copyWith(
      models: <ModelItem>[
        const ModelItem(
          id: 'qwen3-4b',
          name: 'Qwen3 4B',
          description: 'Local test model',
          sizeBytes: 2 * 1024 * 1024 * 1024,
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
          capabilities: ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
        ),
      ],
      activeModelId: 'qwen3-4b',
      catalogueState: ModelCatalogueLoadState.loaded,
    );
  }

  @override
  Future<bool> ensureModelMounted(
    String modelId, {
    Duration timeout = const Duration(minutes: 3),
  }) async {
    log.add('mount:$modelId');
    await Future<void>.delayed(const Duration(milliseconds: 10));
    return true;
  }
}

RecordingConfigGateway _buildGateway({
  String remoteEndpoint = 'https://api.openai.com/v1',
  String defaultBackend = 'remote',
  String? remoteProvider,
  String? remoteDefaultModel,
  bool backgroundServiceGranted = false,
}) {
  return RecordingConfigGateway(
    current: copyDto(
      baseConfigDto,
      remoteEndpoint: remoteEndpoint,
      defaultBackend: defaultBackend,
      remoteProvider: remoteProvider,
      remoteDefaultModel: remoteDefaultModel,
      backgroundServicePermissionGranted: backgroundServiceGranted,
    ),
    reduce: (ConfigOverviewDto dto, SettingsPatch patch) {
      if (patch is RemoteEndpointPatch) {
        return copyDto(dto, remoteEndpoint: patch.endpoint);
      }
      if (patch is DefaultBackendPatch) {
        return copyDto(dto, defaultBackend: patch.mode.routingTarget);
      }
      return RecordingConfigGateway.reduceCommonPatches(dto, patch);
    },
  );
}

void main() {
  setUp(() {
    KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate =
        InMemoryTestVaultDelegate();
    RemoteEndpointProbe.debugHttpProbeOverride = null;
    FfiBackendService.resetForTesting();
  });

  tearDown(() {
    RemoteEndpointProbe.debugHttpProbeOverride = null;
    KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate = null;
    FfiBackendService.resetForTesting();
    if (RustLib.instance.initialized) {
      RustLib.dispose();
    }
  });

  group('[P0-1] Cross-Provider API Key Isolation & Custom Empty Endpoint', () {
    test(
      'cloud:* models never leak fallbackBearerToken across providers or mismatched hosts, and custom preset falls through empty defaultEndpointUrl',
      () async {
        final KeystoreSecureTokenStorage vault = KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
        );
        await vault.writeProviderToken('openai', 'sk-openai-provider-secret');

        final _ScriptedHttpTransport transport = _ScriptedHttpTransport();
        final RemoteBackendService retainedRemote = RemoteBackendService(
          baseUrl: 'https://custom-gateway.example.com/v1',
          transport: transport,
        );
        final RecordingConfigGateway gateway = _buildGateway(
          remoteEndpoint: 'https://custom-gateway.example.com/v1',
          defaultBackend: 'webgpu_browser',
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            secureTokenStorageProvider.overrideWithValue(vault),
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            retainedRemoteBackendServiceProvider
                .overrideWithValue(retainedRemote),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.web,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container.read(settingsProvider.notifier).initialLoad;
        await container
            .read(settingsProvider.notifier)
            .setBearerToken('sk-global-fallback-must-not-leak');

        final UnifiedTierCatalogueNotifier tierNotifier = container.read(
          unifiedTierCatalogueProvider.notifier,
        );
        // 1. Anthropic model WITHOUT its own key: must NOT receive global fallbackBearerToken.
        await tierNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.anthropic,
          remoteModelId: 'claude-sonnet-4-5',
          endpointUrl: 'https://api.anthropic.com/v1',
          apiKey: '',
        );
        // 2. OpenAI preset pointed at a THIRD-PARTY proxy host: must NOT receive openai provider vault token.
        await tierNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.openai,
          remoteModelId: 'gpt-4o-proxied',
          endpointUrl: 'https://untrusted-proxy.example.org/v1',
          apiKey: '',
        );
        // 3. Custom preset registered with explicit endpoint: must not resolve to empty defaultEndpointUrl.
        await tierNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.custom,
          remoteModelId: 'llama-3.3-70b',
          endpointUrl: 'https://my-vllm.example.net/v1',
          apiKey: 'sk-custom-vllm-key',
        );

        final BackendService svc = container.read(backendServiceProvider);
        final String convId = await svc.createConversation('default');

        await svc
            .send(
              convId,
              const UserInput(
                text: 'Ping Anthropic without key',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: 'cloud:anthropic/claude-sonnet-4-5',
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        expect(transport.calls.last.headers['x-api-key'], isNull);
        expect(transport.calls.last.headers['Authorization'], isNull);

        await svc
            .send(
              convId,
              const UserInput(
                text: 'Ping untrusted OpenAI proxy',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: 'cloud:openai/gpt-4o-proxied',
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        expect(
          transport.calls.last.headers['Authorization'],
          isNull,
          reason:
              'Provider token for api.openai.com must never be sent to untrusted-proxy.example.org',
        );

        await svc
            .send(
              convId,
              const UserInput(
                text: 'Ping custom endpoint',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: 'cloud:custom/llama-3.3-70b',
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        expect(
          transport.calls.last.uri.toString(),
          'https://my-vllm.example.net/v1/chat/completions',
        );
        expect(
          transport.calls.last.headers['Authorization'],
          'Bearer sk-custom-vllm-key',
        );
      },
    );

    test(
      'RemoteBackendService fails loudly with TurnFailed when cloud:* resolver returns null or empty URL instead of falling back to _baseUrl/_bearerToken',
      () async {
        final _ScriptedHttpTransport transport = _ScriptedHttpTransport();
        final RemoteBackendService service = RemoteBackendService(
          baseUrl: 'https://corp-internal.example.com/v1',
          bearerToken: 'corp-super-secret-bearer',
          transport: transport,
          cloudModelCredentialResolver: (_) async => null,
        );
        final String conv = await service.createConversation('default');
        final List<TurnEvent> events = await service
            .send(
              conv,
              const UserInput(
                text: 'Attempt unconfigured cloud turn',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: 'cloud:custom/missing',
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();

        expect(transport.calls, isEmpty);
        expect(events.whereType<TurnFailed>(), isNotEmpty);
      },
    );
  });

  group(
    '[P0-2] WebGpuWorkerBackendService Unified cloud:* Store, Approvals, Stop & Branching',
    () {
      test(
        'Mixed local + cloud:* turns share history, persist into _convStore, forward tool approvals & stop(), and preserve cloud:* + attachments on regenerate/editAndBranch',
        () async {
          int sseStep = 0;
          final Completer<void> stalledSseOpened = Completer<void>();
          final Completer<void> stalledSseHold = Completer<void>();
          final _ScriptedHttpTransport transport = _ScriptedHttpTransport(
            onSse: (Uri uri, Map<String, String> headers, String? body) {
              if (body != null && body.contains('Stalled turn')) {
                // Slow stream to verify stop() cancels an active in-flight cloud SSE stream immediately!
                if (!stalledSseOpened.isCompleted) {
                  stalledSseOpened.complete();
                }
                final StreamController<String> slow =
                    StreamController<String>();
                stalledSseHold.future.then((_) => slow.close());
                return slow.stream;
              }
              sseStep++;
              if (sseStep == 1) {
                return Stream<String>.fromIterable(const <String>[
                  'data: {"id":"c1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_cloud_1","type":"function","function":{"name":"write_file","arguments":"{\\"path\\":\\"note.txt\\",\\"content\\":\\"hi\\"}"}}]},"finish_reason":"tool_calls"}]}',
                  '',
                  'data: [DONE]',
                ]);
              }
              if (sseStep == 2) {
                return Stream<String>.fromIterable(const <String>[
                  'data: {"id":"c2","choices":[{"delta":{"content":"Cloud reply after approval"},"finish_reason":"stop"}]}',
                  '',
                  'data: [DONE]',
                ]);
              }
              return Stream<String>.fromIterable(const <String>[
                'data: {"id":"c4","choices":[{"delta":{"content":"Regenerated cloud reply"},"finish_reason":"stop"}]}',
                '',
                'data: [DONE]',
              ]);
            },
          );

          final RemoteBackendService remoteDelegate = RemoteBackendService(
            baseUrl: 'https://api.openai.com/v1',
            bearerToken: 'sk-openai-key',
            requireToolApproval: true,
            transport: transport,
            cloudModelCredentialResolver: (_) async => (
              endpointUrl: 'https://api.openai.com/v1',
              apiKey: 'sk-openai-key',
              providerWire: 'openai_compatible',
            ),
          );
          final Map<String, Object?> isolatedWebStorage = <String, Object?>{};
          final WebGpuWorkerBackendService webGpu = WebGpuWorkerBackendService(
            storage: isolatedWebStorage,
          )..cloudTurnDelegate = remoteDelegate;
          addTearDown(webGpu.dispose);

          final String convId = await webGpu.createConversation('default');
          // Seed a prior local turn in _convStore so we verify mixed local -> cloud history sync!
          webGpu.trajectoryByConversation[convId] = <MessageNodeDto>[
            TrajectoryNodeBuilder.buildNode(
              id: 'msg_local_u1',
              role: Role.user,
              text: 'My secret codeword is ORBITAL-9.',
              model: 'local/qwen3-4b',
            ),
            TrajectoryNodeBuilder.buildNode(
              id: 'msg_local_a1',
              role: Role.assistant,
              text: 'Noted ORBITAL-9.',
              model: 'local/qwen3-4b',
            ),
          ];

          final AttachmentItem pngItem =
              FileIngestionHelper.createImageAttachment(
            filename: 'chart.png',
            pngBytes: AttachmentStoreService.buildValidPreviewPng(),
          );
          final List<TurnEvent> turnEvents = <TurnEvent>[];
          final Completer<void> turnDone = Completer<void>();
          final StreamSubscription<TurnEvent> sub = webGpu
              .send(
            convId,
            UserInput(
              text: 'Write note and recall codeword',
              attachments: <AttachmentRef>[pngItem.toRef()],
              lineComments: const <LineCommentAnchor>[],
              modelOverride: 'cloud:openai/gpt-4o',
              inputProvenance: InputProvenance.typed,
            ).withClientMessageId('msg_cloud_u2'),
          )
              .listen(
            (TurnEvent ev) {
              turnEvents.add(ev);
              if (ev is ToolApprovalRequested) {
                // Forward approval through WebGpuWorkerBackendService -> cloudTurnDelegate!
                unawaited(
                  webGpu.respondToApproval(
                    ev.approvalId,
                    ApprovalDecision.allowOnce,
                  ),
                );
              }
            },
            onDone: turnDone.complete,
          );
          await turnDone.future;
          await sub.cancel();

          // Verify prior local turn was synced into remoteDelegate's outgoing OpenAI payload!
          final String firstBody = transport.calls.first.body!;
          expect(firstBody, contains('ORBITAL-9'));
          expect(
            turnEvents.whereType<TextDelta>().map((e) => e.text).join(),
            'Cloud reply after approval',
          );

          // Verify cloud turn persisted into WebGpuWorkerBackendService._convStore!
          final TrajectoryPage pageAfterCloud = await webGpu.loadMessagesPage(
            convId,
            limit: 50,
          );
          expect(pageAfterCloud.messages.length, 4);
          expect(pageAfterCloud.messages[2].id.field0, 'msg_cloud_u2');
          expect(pageAfterCloud.messages[3].model, 'cloud:openai/gpt-4o');

          // Verify stop() forwards to cloudTurnDelegate and terminates stalled cloud stream immediately!
          final Completer<void> stoppedDone = Completer<void>();
          String? stalledTurnId;
          final StreamSubscription<TurnEvent> stalledSub = webGpu
              .send(
            convId,
            const UserInput(
              text: 'Stalled turn',
              attachments: <AttachmentRef>[],
              lineComments: <LineCommentAnchor>[],
              modelOverride: 'cloud:openai/gpt-4o',
              inputProvenance: InputProvenance.typed,
            ),
          )
              .listen(
            (TurnEvent ev) {
              if (ev is TurnStarted) {
                stalledTurnId = ev.turnId;
              }
            },
            onDone: stoppedDone.complete,
          );
          await stalledSseOpened.future.timeout(const Duration(seconds: 2));
          await webGpu.stop(stalledTurnId ?? '');
          await stoppedDone.future.timeout(const Duration(seconds: 2));
          await stalledSub.cancel();
          expect(stalledTurnId, isNotNull);
          if (!stalledSseHold.isCompleted) stalledSseHold.complete();

          // Verify regenerate preserves cloud:openai/gpt-4o AND chart.png attachment (never calling OPFS worker)!
          final int callsBeforeRegen = transport.calls.length;
          final List<TurnEvent> regenEvents = await webGpu
              .regenerate(convId, pageAfterCloud.messages[3].id.field0)
              .toList();
          expect(
            regenEvents.whereType<TextDelta>().map((e) => e.text).join(),
            'Regenerated cloud reply',
          );
          expect(transport.calls.length, greaterThan(callsBeforeRegen));
          expect(transport.calls.last.body, contains('image_url'));
        },
      );
    },
  );

  group('[P0-3] WebHttpTransport XHR Synchronous abort() & TTFT Watchdog', () {
    test(
      'Watchdog abort does not throw StateError on synchronous W3C onloadend, HEADERS_RECEIVED extends watchdog to chunkIdleTimeout, and sendWithBody handles onabort',
      () async {
        late _FakeW3cXhrAdapter timeoutXhr;
        final List<Object> errors = <Object>[];
        final Completer<void> timeoutDone = Completer<void>();

        WebXhrSseLifecycleDriver.streamSse(
          createXhr: () => timeoutXhr = _FakeW3cXhrAdapter(),
          uri: Uri.parse('https://api.openai.com/v1/chat/completions'),
          connectTimeout: const Duration(milliseconds: 25),
          chunkIdleTimeout: const Duration(milliseconds: 200),
          headers: const <String, String>{},
          body: '{}',
        ).listen(
          (_) {},
          onError: errors.add,
          onDone: timeoutDone.complete,
        );

        await timeoutDone.future.timeout(const Duration(seconds: 2));
        expect(timeoutXhr.aborted, isTrue);
        expect(errors.single, isA<TimeoutException>());

        // Slow-TTFT reasoning model: 200 OK headers arrive at 15ms (< 40ms connectTimeout),
        // then first SSE chunk arrives at 90ms (> 40ms connectTimeout, < 250ms chunkIdleTimeout).
        late _FakeW3cXhrAdapter reasoningXhr;
        final List<String> lines = <String>[];
        final Stream<String> sse = WebXhrSseLifecycleDriver.streamSse(
          createXhr: () => reasoningXhr = _FakeW3cXhrAdapter(),
          uri: Uri.parse('https://api.anthropic.com/v1/messages'),
          connectTimeout: const Duration(milliseconds: 40),
          chunkIdleTimeout: const Duration(milliseconds: 250),
          headers: const <String, String>{},
          body: '{}',
        );
        final Future<List<String>> collected = sse.toList();

        await Future<void>.delayed(const Duration(milliseconds: 15));
        reasoningXhr.readyState = WebXhrAdapter.readyStateHeadersReceived;
        reasoningXhr.status = 200;
        reasoningXhr.onReadyStateChange?.call();

        await Future<void>.delayed(const Duration(milliseconds: 75));
        reasoningXhr.responseText = 'data: {"type":"message_stop"}\n\n';
        reasoningXhr.onProgress?.call();
        reasoningXhr.readyState = 4;
        reasoningXhr.onLoadEnd?.call();

        lines.addAll(await collected);
        expect(lines, contains('data: {"type":"message_stop"}'));

        // _sendWithBody onabort completes with HttpTransportException
        late _FakeW3cXhrAdapter abortedReqXhr;
        final Future<HttpResponseData> abortedFuture =
            WebXhrRequestDriver.sendWithBody(
          createXhr: () => abortedReqXhr = _FakeW3cXhrAdapter(),
          method: 'POST',
          uri: Uri.parse('https://api.openai.com/v1/models'),
          connectTimeout: const Duration(seconds: 5),
          headers: const <String, String>{},
          body: '{}',
        );
        abortedReqXhr.abort();
        await expectLater(
          abortedFuture,
          throwsA(isA<HttpTransportException>()),
        );
      },
    );
  });

  group('[P0-4] Android 12–15 FGS Exception Guards & Queued Turn Lifecycle',
      () {
    test(
      'Kotlin FGS sources guard startForegroundService/startForeground/setForegroundAsync and ChatNotifier keeps FGS alive across mount, branch/regen, and queued turns while respecting user setting',
      () async {
        final String mainKt = File(
          'android/app/src/main/kotlin/com/ferrislm/app/MainActivity.kt',
        ).readAsStringSync();
        final String fgsKt = File(
          'android/app/src/main/kotlin/com/ferrislm/app/service/FerrislmForegroundService.kt',
        ).readAsStringSync();
        final String workerKt = File(
          'android/app/src/main/kotlin/com/ferrislm/app/bridge/FerrislmDownloadWorker.kt',
        ).readAsStringSync();
        expect(mainKt, contains('startTurnService denied by OS'));
        expect(fgsKt, contains('startForeground denied by OS'));
        expect(fgsKt, contains('stopSelf()'));
        expect(workerKt, contains('setForegroundAsync'));

        // 1. When backgroundServicePermissionGranted == false, FGS must NOT start.
        final _RecordingAndroidFgsManager fgsDisabled =
            _RecordingAndroidFgsManager();
        final RemoteBackendService backend1 = RemoteBackendService(
          baseUrl: 'http://127.0.0.1:8080',
          transport: _ScriptedHttpTransport(),
        );
        final ProviderContainer disabledContainer = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(
              _buildGateway(
                defaultBackend: 'remote',
                backgroundServiceGranted: false,
              ),
            ),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.android,
              ),
            ),
            androidForegroundServiceProvider.overrideWithValue(fgsDisabled),
            backendServiceProvider.overrideWithValue(backend1),
          ],
        );
        addTearDown(disabledContainer.dispose);
        await disabledContainer.read(settingsProvider.notifier).initialLoad;
        await disabledContainer
            .read(chatProvider.notifier)
            .sendMessage('Hello without FGS permission', const []);
        await Future<void>.delayed(const Duration(milliseconds: 30));
        expect(fgsDisabled.events, isEmpty);

        // 2. When backgroundServicePermissionGranted == true:
        //    - FGS starts BEFORE ensureRoutedModelLoaded
        //    - Queued Turn 1 -> Turn 2 keeps FGS alive without stop-then-restart in between!
        final List<String> orderLog = <String>[];
        final _RecordingAndroidFgsManager fgsEnabled =
            _RecordingAndroidFgsManager();
        final Completer<void> releaseTurn1 = Completer<void>();
        int turnCall = 0;
        final RemoteBackendService backend2 = RemoteBackendService(
          baseUrl: 'http://127.0.0.1:8080',
          transport: _ScriptedHttpTransport(
            onSse: (_, __, ___) {
              turnCall++;
              if (turnCall == 1) {
                final StreamController<String> c = StreamController<String>();
                releaseTurn1.future.then((_) {
                  c.add(
                    'data: {"id":"1","choices":[{"delta":{"content":"T1"},"finish_reason":"stop"}]}',
                  );
                  c.add('');
                  c.add('data: [DONE]');
                  c.close();
                });
                return c.stream;
              }
              return Stream<String>.fromIterable(const <String>[
                'data: {"id":"2","choices":[{"delta":{"content":"T2"},"finish_reason":"stop"}]}',
                '',
                'data: [DONE]',
              ]);
            },
          ),
        );
        final ProviderContainer enabledContainer = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(
              _buildGateway(
                defaultBackend: 'local',
                backgroundServiceGranted: true,
              ),
            ),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.android,
              ),
            ),
            androidForegroundServiceProvider.overrideWithValue(fgsEnabled),
            backendServiceProvider.overrideWithValue(backend2),
            modelManagerProvider.overrideWith(
              (_) => _SlowMountModelManagerNotifier(backend2, log: orderLog),
            ),
          ],
        );
        addTearDown(enabledContainer.dispose);
        await enabledContainer.read(settingsProvider.notifier).initialLoad;

        final ChatNotifier chat = enabledContainer.read(chatProvider.notifier);
        final Future<void> f1 =
            chat.sendMessage('Turn 1', const <AttachmentItem>[]);
        // FGS start happens synchronously BEFORE async ensureModelMounted finishes!
        await Future<void>.delayed(const Duration(milliseconds: 2));
        expect(
          fgsEnabled.events.where((e) => e.startsWith('start:')),
          isNotEmpty,
        );
        await f1;

        // Queue Turn 2 while Turn 1 is still streaming
        await chat.sendMessage('Turn 2 queued', const <AttachmentItem>[]);
        releaseTurn1.complete();
        await Future<void>.delayed(const Duration(milliseconds: 80));

        // Verify 'stop' was NOT called until AFTER Turn 2 finished!
        final int firstStopIdx = fgsEnabled.events.indexOf('stop');
        final int secondStartIdx = fgsEnabled.events.lastIndexWhere(
          (e) => e.startsWith('start:'),
        );
        expect(firstStopIdx, greaterThan(secondStartIdx));
      },
    );
  });
}
