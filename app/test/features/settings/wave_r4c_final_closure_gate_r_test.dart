import 'dart:async';
import 'dart:io';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/platform/android_service.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/agent_tunables_config_patches.dart'
    as tunables_dto;
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart'
    hide ConfigAgentTunablesDto;
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/foundation.dart'
    show TargetPlatform, debugDefaultTargetPlatformOverride;
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_vault_delegate.dart';
import 'recording_config_gateway.dart';

class _CapturedHttpCall {
  final String method;
  final Uri uri;
  final Map<String, String> headers;
  final String? body;

  const _CapturedHttpCall({
    required this.method,
    required this.uri,
    required this.headers,
    this.body,
  });
}

class _SpyHttpTransport implements HttpTransport {
  final List<_CapturedHttpCall> calls = <_CapturedHttpCall>[];

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async {
    calls.add(
      _CapturedHttpCall(
        method: 'GET',
        uri: uri,
        headers: Map<String, String>.from(headers ?? const <String, String>{}),
      ),
    );
    return const HttpResponseData(statusCode: 200, body: '{"data":[]}');
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    calls.add(
      _CapturedHttpCall(
        method: 'POST',
        uri: uri,
        headers: Map<String, String>.from(headers ?? const <String, String>{}),
        body: body,
      ),
    );
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    calls.add(
      _CapturedHttpCall(
        method: 'PUT',
        uri: uri,
        headers: Map<String, String>.from(headers ?? const <String, String>{}),
        body: body,
      ),
    );
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    final Map<String, String> h = Map<String, String>.from(
      headers ?? const <String, String>{},
    );
    calls.add(
      _CapturedHttpCall(method: 'SSE', uri: uri, headers: h, body: body),
    );
    return Stream<String>.fromIterable(const <String>[
      'data: {"id":"cmpl-1","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
      '',
      'data: [DONE]',
    ]);
  }
}

class _SpySecureTokenStorage extends KeystoreSecureTokenStorage {
  final List<String> customSecretReads = <String>[];

  _SpySecureTokenStorage() : super(forceVolatileTestMode: true);

  @override
  Future<String?> readCustomSecret(String wireKey) {
    customSecretReads.add(wireKey);
    return super.readCustomSecret(wireKey);
  }
}

class _RecordingAndroidFgsManager extends AndroidForegroundServiceManager {
  final List<String> events = <String>[];
  bool _running = false;
  String? _turnId;

  _RecordingAndroidFgsManager()
      : super(channel: const MethodChannel('com.ferrislm.app/test_fgs_r4c'));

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

class _ReadyModelManagerNotifier extends ModelManagerNotifier {
  _ReadyModelManagerNotifier(super.backend) {
    state = state.copyWith(
      activeModelId: 'local/ready-model',
      catalogueState: ModelCatalogueLoadState.loaded,
      models: const <ModelItem>[
        ModelItem(
          id: 'local/ready-model',
          name: 'Ready Model',
          description: 'Test ready model',
          sizeBytes: 1024,
          status: ModelStatus.ready,
          installState: ModelInstallState.ready,
          capabilities: ModelModalityCapabilities(
            supportsVision: true,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
        ),
      ],
    );
  }

  @override
  Future<void> refreshCatalogue() async {}

  @override
  Future<void> checkCapabilities() async {}
}

class _ControllableTurnAndDownloadBackend extends RemoteBackendService {
  final Stream<TurnEvent> Function(String conv, UserInput input)?
      onSendOverride;
  final Map<String, StreamController<DownloadProgress>> downloadControllers =
      <String, StreamController<DownloadProgress>>{};
  final List<String> canceledDownloads = <String>[];

  _ControllableTurnAndDownloadBackend({
    required super.baseUrl,
    required super.transport,
    this.onSendOverride,
  });

  @override
  Stream<TurnEvent> send(String conv, UserInput input) {
    final override = onSendOverride;
    if (override != null) {
      return override(conv, input);
    }
    return super.send(conv, input);
  }

  @override
  Stream<DownloadProgress> downloadModel(String id) {
    final StreamController<DownloadProgress> controller =
        StreamController<DownloadProgress>();
    downloadControllers[id] = controller;
    return controller.stream;
  }

  @override
  Future<bool> cancelDownload(String id) async {
    canceledDownloads.add(id);
    final StreamController<DownloadProgress>? ctrl =
        downloadControllers.remove(id);
    if (ctrl != null && !ctrl.isClosed) {
      await ctrl.close();
    }
    return true;
  }
}

RecordingConfigGateway _buildGateway({
  String remoteEndpoint = 'http://127.0.0.1:8084',
  String defaultBackend = 'webgpu_browser',
  bool backgroundServiceGranted = true,
}) {
  return RecordingConfigGateway(
    current: copyDto(
      baseConfigDto,
      remoteEndpoint: remoteEndpoint,
      defaultBackend: defaultBackend,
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
    ModelManagerNotifier.debugEnableHostMeteredCheckInTests = false;
  });

  tearDown(() {
    KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate = null;
    ModelManagerNotifier.debugEnableHostMeteredCheckInTests = false;
  });

  group(
    '[P0-1] Cloud Credential Isolation, HTTPS Preset Enforcement & Zero _bearerToken Fallback',
    () {
      test(
        'backendServiceProvider fails closed on unhydrated/missing cloud:custom/secret-model without reading vault key or sending HTTP request to settings.remoteUrl',
        () async {
          final _SpySecureTokenStorage vault = _SpySecureTokenStorage();
          await vault.writeRemoteModelApiKey(
            'custom/secret-model',
            'sk-custom-top-secret-must-never-exfiltrate',
          );
          vault.customSecretReads.clear();

          final _SpyHttpTransport transport = _SpyHttpTransport();
          final RemoteBackendService retainedRemote = RemoteBackendService(
            baseUrl: 'http://127.0.0.1:8084',
            bearerToken: 'sk-local-server-token',
            transport: transport,
          );
          final RecordingConfigGateway gateway = _buildGateway(
            remoteEndpoint: 'http://127.0.0.1:8084',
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
          vault.customSecretReads.clear();
          final BackendService svc = container.read(backendServiceProvider);

          // Direct resolver check: returns null BEFORE reading any vault secret!
          final ResolvedCloudModelCredentials? resolved = await retainedRemote
              .cloudModelCredentialResolver!('cloud:custom/secret-model');
          expect(resolved, isNull);
          expect(
            vault.customSecretReads,
            isEmpty,
            reason:
                'Unhydrated cloud:custom/<id> with empty endpoint must fail closed BEFORE reading vault secrets',
          );

          // End-to-end turn check: TurnFailed with ZERO HTTP/SSE requests to settings.remoteUrl!
          final String convId = await svc.createConversation('default');
          final List<TurnEvent> events = await svc
              .send(
                convId,
                const UserInput(
                  text: 'Do not exfiltrate to settings.remoteUrl',
                  attachments: <AttachmentRef>[],
                  lineComments: <LineCommentAnchor>[],
                  modelOverride: 'cloud:custom/secret-model',
                  inputProvenance: InputProvenance.typed,
                ),
              )
              .toList();

          expect(events.whereType<TurnFailed>(), isNotEmpty);
          expect(
            transport.calls,
            isEmpty,
            reason:
                'Zero HTTP requests may be sent to settings.remoteUrl when cloud:custom/<id> endpoint is missing',
          );
          expect(vault.customSecretReads, isEmpty);
        },
      );

      test(
        'Cleartext http://api.openai.com/v1 on cloud:openai/gpt-4o refuses vault.readProviderToken("openai"), while https://api.openai.com/v1 permits it',
        () async {
          final _SpySecureTokenStorage vault = _SpySecureTokenStorage();
          await vault.writeProviderToken(
            'openai',
            'sk-openai-provider-vault-secret',
          );

          final _SpyHttpTransport transport = _SpyHttpTransport();
          final RemoteBackendService retainedRemote = RemoteBackendService(
            baseUrl: 'http://127.0.0.1:8084',
            transport: transport,
          );
          final RecordingConfigGateway gateway = _buildGateway(
            remoteEndpoint: 'http://127.0.0.1:8084',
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
          final UnifiedTierCatalogueNotifier tierNotifier = container.read(
            unifiedTierCatalogueProvider.notifier,
          );
          await tierNotifier.addRemoteCatalogueModel(
            preset: CloudProviderPresetOption.openai,
            remoteModelId: 'gpt-4o',
            endpointUrl: 'http://api.openai.com/v1',
            apiKey: '',
          );
          await tierNotifier.addRemoteCatalogueModel(
            preset: CloudProviderPresetOption.openai,
            remoteModelId: 'gpt-4o-tls',
            endpointUrl: 'https://api.openai.com/v1',
            apiKey: '',
          );
          vault.customSecretReads.clear();

          final BackendService svc = container.read(backendServiceProvider);

          // Cleartext http://api.openai.com/v1 MUST NOT read or attach provider token!
          final ResolvedCloudModelCredentials? cleartextCreds =
              await retainedRemote
                  .cloudModelCredentialResolver!('cloud:openai/gpt-4o');
          expect(cleartextCreds, isNotNull);
          expect(cleartextCreds!.endpointUrl, 'http://api.openai.com/v1');
          expect(cleartextCreds.apiKey, isEmpty);
          expect(
            vault.customSecretReads.where((String k) => k.contains('provider')),
            isEmpty,
            reason:
                'Cleartext http://api.openai.com/v1 must be rejected before vault.readProviderToken("openai")',
          );

          final String convId = await svc.createConversation('default');
          await svc
              .send(
                convId,
                const UserInput(
                  text: 'Cleartext probe',
                  attachments: <AttachmentRef>[],
                  lineComments: <LineCommentAnchor>[],
                  modelOverride: 'cloud:openai/gpt-4o',
                  inputProvenance: InputProvenance.typed,
                ),
              )
              .toList();
          expect(transport.calls.last.headers['Authorization'], isNull);

          // HTTPS https://api.openai.com/v1 on canonical host DOES read provider token!
          await svc
              .send(
                convId,
                const UserInput(
                  text: 'HTTPS probe',
                  attachments: <AttachmentRef>[],
                  lineComments: <LineCommentAnchor>[],
                  modelOverride: 'cloud:openai/gpt-4o-tls',
                  inputProvenance: InputProvenance.typed,
                ),
              )
              .toList();
          expect(
            vault.customSecretReads.any((String k) => k.contains('openai')),
            isTrue,
          );
          expect(
            transport.calls.last.headers['Authorization'],
            'Bearer sk-openai-provider-vault-secret',
          );
        },
      );

      test(
        'RemoteBackendService with cloudModelCredentialResolver: null on cloud:openai/gpt-4o fails closed without reading or sending _bearerToken',
        () async {
          final _SpyHttpTransport transport = _SpyHttpTransport();
          final RemoteBackendService standaloneRemote = RemoteBackendService(
            baseUrl: 'https://api.openai.com/v1',
            bearerToken: 'sk-global-bearer-must-never-leak',
            cloudModelCredentialResolver: null,
            transport: transport,
          );

          final String convId =
              await standaloneRemote.createConversation('default');
          final List<TurnEvent> events = await standaloneRemote
              .send(
                convId,
                const UserInput(
                  text: 'Attempt cloud turn without credential resolver',
                  attachments: <AttachmentRef>[],
                  lineComments: <LineCommentAnchor>[],
                  modelOverride: 'cloud:openai/gpt-4o',
                  inputProvenance: InputProvenance.typed,
                ),
              )
              .toList();

          expect(events.whereType<TurnFailed>(), hasLength(1));
          expect(
            transport.calls,
            isEmpty,
            reason:
                'cloud:* turn with null cloudModelCredentialResolver must fail closed with zero network traffic',
          );
        },
      );
    },
  );

  group('[P1-2] Stop Android FGS When a Turn Fails With Queued Items', () {
    test(
      'Failed Turn 1 while Turn 2 is queued (QueueState.pausedOnError) stops Android Foreground Service immediately',
      () async {
        final _RecordingAndroidFgsManager fgs = _RecordingAndroidFgsManager();
        late StreamController<TurnEvent> turn1Controller;
        int sendCount = 0;

        final _ControllableTurnAndDownloadBackend backend =
            _ControllableTurnAndDownloadBackend(
          baseUrl: 'http://127.0.0.1:8084',
          transport: _SpyHttpTransport(),
          onSendOverride: (String conv, UserInput input) {
            sendCount++;
            if (sendCount == 1) {
              turn1Controller = StreamController<TurnEvent>();
              turn1Controller.add(
                const TurnStarted(turnId: 'turn_1', messageId: 'msg_a1'),
              );
              return turn1Controller.stream;
            }
            return Stream<TurnEvent>.fromIterable(const <TurnEvent>[
              TurnStarted(turnId: 'turn_2', messageId: 'msg_a2'),
              TextDelta('Turn 2 answer'),
            ]);
          },
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(
              _buildGateway(
                defaultBackend: 'remote',
                backgroundServiceGranted: true,
              ),
            ),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.android,
              ),
            ),
            androidForegroundServiceProvider.overrideWithValue(fgs),
            backendServiceProvider.overrideWithValue(backend),
            modelManagerProvider.overrideWith(
              (_) => _ReadyModelManagerNotifier(backend),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container.read(settingsProvider.notifier).initialLoad;
        final ChatNotifier chat = container.read(chatProvider.notifier);

        // Start Turn 1 -> FGS must start!
        await chat.sendMessage('Turn 1 prompt', const <AttachmentItem>[]);
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(fgs.isActive, isTrue);
        expect(
          fgs.events.where((String e) => e.startsWith('start:')).length,
          1,
        );

        // Enqueue Turn 2 while Turn 1 is streaming -> queue has 1 active item!
        await chat
            .sendMessage('Turn 2 queued prompt', const <AttachmentItem>[]);
        expect(container.read(turnQueueProvider).items, hasLength(1));
        expect(container.read(turnQueueProvider).state, QueueState.active);
        expect(fgs.isActive, isTrue);

        // Fail Turn 1 via TurnFailed -> Queue transitions to pausedOnError AND FGS stops immediately!
        turn1Controller.add(const TurnFailed('Upstream HTTP 502 Bad Gateway'));
        await turn1Controller.close();
        await Future<void>.delayed(const Duration(milliseconds: 30));

        expect(
          container.read(turnQueueProvider).state,
          QueueState.pausedOnError,
        );
        expect(container.read(turnQueueProvider).items, hasLength(1));
        expect(
          fgs.isActive,
          isFalse,
          reason:
              'Android FGS, WakeLock, and KeepScreenOn must stop immediately when Turn 1 fails with queued items',
        );
        expect(fgs.events.last, 'stop');
        expect(sendCount, 1);

        // Also verify standalone ChatNotifier (_ref == null) with _localQueuedTurnsByConv stops FGS on error!
        debugDefaultTargetPlatformOverride = TargetPlatform.android;
        const MethodChannel serviceChannel = MethodChannel(
          kAndroidServiceChannelName,
        );
        final List<String> channelMethods = <String>[];
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(serviceChannel, (MethodCall call) async {
          channelMethods.add(call.method);
          return true;
        });
        late StreamController<TurnEvent> localTurn1Ctrl;
        final _ControllableTurnAndDownloadBackend standaloneBackend =
            _ControllableTurnAndDownloadBackend(
          baseUrl: 'http://127.0.0.1:8084',
          transport: _SpyHttpTransport(),
          onSendOverride: (String conv, UserInput input) {
            localTurn1Ctrl = StreamController<TurnEvent>();
            localTurn1Ctrl.add(
              const TurnStarted(turnId: 'local_t1', messageId: 'local_a1'),
            );
            return localTurn1Ctrl.stream;
          },
        );
        final ChatNotifier standaloneChat = ChatNotifier(standaloneBackend);
        try {
          await standaloneChat.sendMessage(
            'Standalone T1',
            const <AttachmentItem>[],
          );
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(channelMethods, contains('startTurnService'));

          await standaloneChat.sendMessage(
            'Standalone T2 queued',
            const <AttachmentItem>[],
          );
          localTurn1Ctrl.addError(StateError('Socket reset'));
          await localTurn1Ctrl.close();
          await Future<void>.delayed(const Duration(milliseconds: 30));
          expect(channelMethods.last, 'stopTurnService');
        } finally {
          standaloneChat.dispose();
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockMethodCallHandler(serviceChannel, null);
          debugDefaultTargetPlatformOverride = null;
        }
      },
    );
  });

  group(
    '[P1-3], [P2-4], [P2-5] Android Download FGS Lifecycle, Detached WorkManager Guards, Web Redirect Block & JNI Logging',
    () {
      test(
        'Android in-process download starts FGS without duplicate WorkManager enqueueModelDownload, stops FGS on ready/failed/error/cancel/pause, and guards detached handoff',
        () async {
          const MethodChannel wmChannel = MethodChannel(
            'com.ferrislm.app/test_wm_r4c',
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

          final _ControllableTurnAndDownloadBackend backend =
              _ControllableTurnAndDownloadBackend(
            baseUrl: 'http://127.0.0.1:8084',
            transport: _SpyHttpTransport(),
          );
          final _RecordingAndroidFgsManager fgs = _RecordingAndroidFgsManager();
          final ModelManagerNotifier modelMgr = ModelManagerNotifier(
            backend,
            androidWorkManagerBridge: const AndroidWorkManagerBridge(
              channel: wmChannel,
            ),
            isAndroidPlatform: () => true,
          )..setAndroidForegroundServiceManager(fgs);
          addTearDown(modelMgr.dispose);

          // 1. Start -> ready: starts FGS, fires ZERO WorkManager enqueueModelDownload, rejects concurrent detached handoff, and stops FGS on ready!
          modelMgr.downloadModel('Qwen/Qwen3-4B');
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(fgs.isActive, isTrue);
          expect(fgs.activeTurnId, 'download:Qwen/Qwen3-4B');
          expect(
            wmCalls.where((MethodCall c) => c.method == 'enqueueModelDownload'),
            isEmpty,
          );

          // Attempting detached handoff while in-process download is active must be rejected!
          final AndroidWorkManagerOutcome activeConflict =
              await modelMgr.enqueueDetachedBackgroundDownload(
            modelId: 'Qwen/Qwen3-4B',
            downloadUrl:
                'https://huggingface.co/Qwen/Qwen3-4B/resolve/main/model.safetensors',
            destinationPath: '/tmp/qwen3_4b.safetensors',
          );
          expect(activeConflict, isA<AndroidWorkManagerRejected>());
          expect(wmCalls, isEmpty);

          backend.downloadControllers['Qwen/Qwen3-4B']!.add(
            DownloadProgress.ready(
              path: '/tmp/qwen3_4b',
              bytesOnDisk: BigInt.from(4096),
            ),
          );
          await backend.downloadControllers['Qwen/Qwen3-4B']!.close();
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(fgs.isActive, isFalse);
          expect(fgs.events.last, 'stop');
          expect(wmCalls, isEmpty);

          // 2. Start -> failed: starts FGS and stops FGS immediately on DownloadProgress.failed!
          modelMgr.downloadModel('Qwen/Qwen3-1.7B');
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(fgs.isActive, isTrue);
          backend.downloadControllers['Qwen/Qwen3-1.7B']!.add(
            const DownloadProgress.failed(error: 'SHA-256 verification failed'),
          );
          await backend.downloadControllers['Qwen/Qwen3-1.7B']!.close();
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(fgs.isActive, isFalse);
          expect(wmCalls, isEmpty);

          // 3. Start -> cancelDownload: starts FGS and stops FGS immediately on cancel!
          modelMgr.downloadModel('Qwen/Qwen3-8B');
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(fgs.isActive, isTrue);
          await modelMgr.cancelDownload('Qwen/Qwen3-8B');
          expect(fgs.isActive, isFalse);
          expect(wmCalls, isEmpty);

          // 4. Detached handoff rejects cleartext http:// URLs, accepts explicit https:// when idle,
          //    and cancels detached worker before starting a subsequent in-process stream!
          final AndroidWorkManagerOutcome cleartextOutcome =
              await modelMgr.enqueueDetachedBackgroundDownload(
            modelId: 'Qwen/Qwen3-0.6B',
            downloadUrl:
                'http://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors',
            destinationPath: '/tmp/qwen3_0_6b.safetensors',
          );
          expect(cleartextOutcome, isA<AndroidWorkManagerUnavailable>());
          expect(wmCalls, isEmpty);

          final AndroidWorkManagerOutcome detachedAccepted =
              await modelMgr.enqueueDetachedBackgroundDownload(
            modelId: 'Qwen/Qwen3-0.6B',
            downloadUrl:
                'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors',
            destinationPath: '/tmp/qwen3_0_6b.safetensors',
          );
          expect(detachedAccepted, isA<AndroidWorkManagerAccepted>());
          expect(
            wmCalls
                .where((MethodCall c) => c.method == 'enqueueModelDownload')
                .length,
            1,
          );

          // Starting in-process download cancels the detached worker first and starts FGS; pauseDownload stops FGS!
          modelMgr.downloadModel('Qwen/Qwen3-0.6B');
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(
            wmCalls
                .where((MethodCall c) => c.method == 'cancelModelDownload')
                .length,
            1,
          );
          expect(fgs.isActive, isTrue);
          await modelMgr.pauseDownload('Qwen/Qwen3-0.6B');
          expect(fgs.isActive, isFalse);

          // 5. Stream onError and silent onDone also stop FGS cleanly!
          modelMgr.downloadModel('Qwen/Qwen3-14B');
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(fgs.isActive, isTrue);
          backend.downloadControllers['Qwen/Qwen3-14B']!.addError(
            StateError('Connection dropped mid-shard'),
          );
          await backend.downloadControllers['Qwen/Qwen3-14B']!.close();
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(fgs.isActive, isFalse);

          modelMgr.downloadModel('Qwen/Qwen3-32B');
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(fgs.isActive, isTrue);
          await backend.downloadControllers['Qwen/Qwen3-32B']!.close();
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(fgs.isActive, isFalse);
        },
      );

      test(
        '[P2-4] & [P2-5] remote_endpoint_probe_web enforces redirect: "error" and FerrislmDownloadWorker stops FGS in finally while logging JNI fallbacks',
        () {
          final String webProbeSource = File(
            'lib/src/core/services/remote_endpoint_probe_web.dart',
          ).readAsStringSync();
          expect(
            webProbeSource,
            contains("const String _kFetchRedirectError = 'error';"),
          );
          expect(webProbeSource, contains('redirect: _kFetchRedirectError,'));

          final String workerKtSource = File(
            'android/app/src/main/kotlin/com/ferrislm/app/bridge/FerrislmDownloadWorker.kt',
          ).readAsStringSync();
          expect(
            workerKtSource,
            contains(
              'stopDownloadForegroundService(applicationContext, modelId)',
            ),
          );
          expect(
            workerKtSource,
            contains(
              'Log.d(TAG, "Native FFI download symbol unavailable, using HTTP worker", err)',
            ),
          );
          expect(
            workerKtSource,
            contains(
              'Log.w(TAG, "Native FFI download invocation failed, falling back to HTTP worker", err)',
            ),
          );
          expect(
            workerKtSource,
            isNot(
              contains(RegExp(r'catch\s*\(\s*\x5f\s*:\s*UnsatisfiedLinkError')),
            ),
          );
          expect(
            workerKtSource,
            isNot(contains(RegExp(r'catch\s*\(\s*\x5f\s*:\s*Throwable'))),
          );
        },
      );
    },
  );

  group('[Wave R6] Explicit Remote Wire Models & Configurable Max Turn Steps',
      () {
    test(
      'Anthropic & Gemini wire builders reject missing/blank model IDs and ship zero hardcoded commercial defaults',
      () {
        final String wireCodecSrc = File(
          'lib/src/core/services/remote_backend_wire_codecs.dart',
        ).readAsStringSync();
        expect(wireCodecSrc, isNot(contains('claude-sonnet-4-5')));
        expect(wireCodecSrc, isNot(contains('gemini-2.5-flash')));

        const List<RemoteHistoryMessage> sampleHistory = <RemoteHistoryMessage>[
          RemoteHistoryMessage(role: RemoteHistoryRole.user, content: 'hi'),
        ];

        for (final String? badModel in <String?>[
          null,
          '',
          '   ',
          'cloud:anthropic/'
        ]) {
          expect(
            () => RemoteProviderWireCodec.buildAnthropicPayload(
              history: sampleHistory,
              modelOverride: badModel,
            ),
            throwsArgumentError,
            reason: 'Anthropic payload must fail loudly on badModel=$badModel',
          );
        }

        for (final String? badGemini in <String?>[
          null,
          '',
          '   ',
          'models/',
          'Models/   ',
          'cloud:google/models/',
        ]) {
          expect(
            () => RemoteProviderWireCodec.buildGeminiStreamUri(
              'https://generativelanguage.googleapis.com',
              badGemini,
            ),
            throwsArgumentError,
            reason: 'Gemini URI must fail loudly on badGemini=$badGemini',
          );
        }

        for (final String? badOpenAi in <String?>[
          null,
          '',
          '   ',
          'cloud:openai/',
        ]) {
          expect(
            () => RemoteProviderWireCodec.buildOpenAiPayload(
              dialect: RemoteProviderDialect.openAiCloud,
              history: sampleHistory,
              modelOverride: badOpenAi,
            ),
            throwsArgumentError,
            reason:
                'OpenAI cloud payload must fail loudly on badOpenAi=$badOpenAi',
          );
        }

        final Map<String, Object?> flmServePayload =
            RemoteProviderWireCodec.buildOpenAiPayload(
          dialect: RemoteProviderDialect.flmServe,
          history: sampleHistory,
        );
        expect(flmServePayload.containsKey('model'), isFalse);

        final Map<String, Object?> okOpenAi =
            RemoteProviderWireCodec.buildOpenAiPayload(
          dialect: RemoteProviderDialect.openAiCloud,
          history: sampleHistory,
          modelOverride: 'cloud:openai/custom-model',
        );
        expect(okOpenAi['model'], 'custom-model');

        final Map<String, Object?> okAnthropic =
            RemoteProviderWireCodec.buildAnthropicPayload(
          history: sampleHistory,
          modelOverride: 'custom-anthropic-model',
        );
        expect(okAnthropic['model'], 'custom-anthropic-model');

        final Uri okGemini = RemoteProviderWireCodec.buildGeminiStreamUri(
          'https://generativelanguage.googleapis.com',
          'models/custom-gemini-model',
        );
        expect(
          okGemini.toString(),
          'https://generativelanguage.googleapis.com/v1beta/models/custom-gemini-model:streamGenerateContent?alt=sse',
        );
      },
    );

    test(
      'RemoteBackendService & ClientAgenticRunHelper honor configured max_turn_steps > 4 and > 8',
      () async {
        final RemoteBackendService defaulted = RemoteBackendService(
          baseUrl: 'https://api.openai.com/v1',
          transport: _SpyHttpTransport(),
        );
        expect(
          defaulted.maxAgenticToolSteps,
          tunables_dto.ConfigAgentTunablesDto.defaultMaxTurnSteps,
        );
        expect(
          ClientAgenticRunHelper.defaultMaxSteps,
          tunables_dto.ConfigAgentTunablesDto.defaultMaxTurnSteps,
        );

        defaulted.updateConfiguration(
          baseUrl: 'https://api.openai.com/v1',
          bearerToken: '',
          maxAgenticToolSteps: 0,
        );
        expect(
          defaulted.maxAgenticToolSteps,
          tunables_dto.ConfigAgentTunablesDto.minMaxTurnSteps,
        );
        defaulted.updateConfiguration(
          baseUrl: 'https://api.openai.com/v1',
          bearerToken: '',
          maxAgenticToolSteps: 9999,
        );
        expect(
          defaulted.maxAgenticToolSteps,
          tunables_dto.ConfigAgentTunablesDto.maxSchemaMaxTurnSteps,
        );

        // Execute a 6-step OpenAI tool-call loop through RemoteBackendService.send
        // (proving the old hardcoded limit of 4 no longer truncates early).
        final _MultiStepToolTransport toolTransport = _MultiStepToolTransport(
          toolStepsBeforeFinal: 5,
        );
        final RemoteBackendService multiStepSvc = RemoteBackendService(
          baseUrl: 'https://api.openai.com/v1',
          bearerToken: 'sk-test-token',
          defaultModel: 'custom-remote-model',
          requireToolApproval: false,
          maxAgenticToolSteps: 6,
          transport: toolTransport,
        );
        final List<TurnEvent> events = await multiStepSvc
            .send(
              'conv_r6_steps',
              const UserInput(
                text: 'Run 5 distinct tool calls then answer',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        expect(toolTransport.sseStepCount, 6);
        expect(events.whereType<ToolCallCompleted>(), hasLength(5));
        final String answer =
            events.whereType<TextDelta>().map((TextDelta d) => d.text).join();
        expect(answer, contains('Finished 6-step remote turn'));

        // Execute a 10-step ClientAgenticRunHelper loop (proving old clamp(1, 8) is gone).
        final ClientAgenticRunHelper helper = ClientAgenticRunHelper();
        int stepCount = 0;
        final List<TurnEvent> helperEvents = await helper
            .startRun(
              spec: const RunSpec(
                conversation: ConversationId(field0: 'conv_r6_10steps'),
                branch: BranchId(field0: 'main'),
                model: ModelRef(backend: 'local', model: 'custom-model'),
                priority: RunPriority.interactive,
                mode: SessionExecutionMode.standard,
                parent: null,
              ),
              input: const UserInput(
                text: 'Run 9 tool calls then finish',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
              maxSteps: 10,
              sendTurn: (String convId, UserInput stepInput) async* {
                stepCount++;
                yield TurnStarted(
                  turnId: 'turn_$stepCount',
                  messageId: 'msg_$stepCount',
                );
                if (stepCount <= 9) {
                  yield TextDelta(
                    '<tool_call>{"name": "read_file", "arguments": {"path": "f$stepCount.txt"}}</tool_call>',
                  );
                } else {
                  yield const TextDelta('Done after 10 steps.');
                }
                yield const TurnCompleted(
                  promptTokens: 5,
                  completionTokens: 5,
                  tokensPerSecond: 10.0,
                  ttftMs: 1.0,
                );
              },
              executeToolCall: (ClientParsedToolCall call) async =>
                  '{"ok":true,"path":"${call.arguments['path']}"}',
            )
            .toList();
        expect(stepCount, 10);
        expect(helperEvents.whereType<ToolCallCompleted>(), hasLength(9));
      },
    );

    test(
      'backendServiceProvider forwards agentTunables.maxTurnSteps to RemoteBackendService and WebGpuWorkerBackendService',
      () async {
        final RecordingConfigGateway gateway =
            _buildGateway(defaultBackend: 'webgpu_browser');
        gateway.current = copyDto(
          gateway.current,
          agentTunables: ConfigAgentTunablesDto(
            maxTurnSteps: BigInt.from(42),
            toolTimeoutSecs: gateway.current.agentTunables.toolTimeoutSecs,
            asyncUpgradeThresholdMs:
                gateway.current.agentTunables.asyncUpgradeThresholdMs,
          ),
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.web,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container.read(settingsProvider.notifier).initialLoad;
        final BackendService active = container.read(backendServiceProvider);
        expect(active, isA<WebGpuWorkerBackendService>());
        expect((active as WebGpuWorkerBackendService).maxAgenticToolSteps, 42);
        expect(
          container
              .read(retainedRemoteBackendServiceProvider)
              .maxAgenticToolSteps,
          42,
        );
      },
    );
  });
}

class _MultiStepToolTransport extends _SpyHttpTransport {
  final int toolStepsBeforeFinal;
  int sseStepCount = 0;

  _MultiStepToolTransport({required this.toolStepsBeforeFinal});

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    sseStepCount++;
    if (sseStepCount <= toolStepsBeforeFinal) {
      final int idx = sseStepCount;
      return Stream<String>.fromIterable(<String>[
        'data: {"id":"cmpl-$idx","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_$idx","type":"function","function":{"name":"list_dir","arguments":"{\\"path\\":\\"dir_$idx\\"}"}}]},"finish_reason":"tool_calls"}]}',
        '',
        'data: [DONE]',
      ]);
    }
    return Stream<String>.fromIterable(const <String>[
      'data: {"id":"cmpl-final","choices":[{"delta":{"content":"Finished 6-step remote turn"},"finish_reason":"stop"}]}',
      '',
      'data: [DONE]',
    ]);
  }
}
