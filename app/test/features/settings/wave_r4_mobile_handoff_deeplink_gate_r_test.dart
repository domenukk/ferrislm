import 'dart:async';
import 'dart:convert';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/platform/android_service.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/turn_control_and_handoff_ffi_bridge.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_bubble_status_footer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/session_handoff_dialog.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/data/state_bundle_file_saver.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' hide FlmDeepLink;
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/services/deeplink_service.dart';
import 'package:flutter/material.dart' hide Page;
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_vault_delegate.dart';
import 'recording_config_gateway.dart';

class _CloudRouteHttpTransport implements HttpTransport {
  final List<(Uri, Map<String, String>)> sseRequests =
      <(Uri, Map<String, String>)>[];

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async {
    if (uri.path.contains('capabilities')) {
      return const HttpResponseData(statusCode: 404, body: 'Not Found');
    }
    return const HttpResponseData(
      statusCode: 200,
      body:
          '{"object":"list","data":[{"id":"local-ready-4b","bytes":2000000000}]}',
    );
  }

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
    sseRequests.add((uri, headers ?? const <String, String>{}));
    return Stream<String>.fromIterable(const <String>[
      'event: content_block_delta',
      'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Web cloud turn OK"}}',
      '',
      'event: message_stop',
      'data: {"type":"message_stop"}',
      '',
    ]);
  }
}

class _LocalReadyCatalogueBackend extends RemoteBackendService {
  _LocalReadyCatalogueBackend({required super.transport})
      : super(baseUrl: 'http://127.0.0.1:8080');

  @override
  Future<List<ModelCatalogueEntry>> listModels() async => <ModelCatalogueEntry>[
        ModelCatalogueEntry(
          id: 'local-ready-4b',
          displayName: 'Local Ready 4B',
          runtimeFamily: 'local_weights',
          providerLabel: 'flm-engine',
          appRamOverheadBytes: BigInt.from(2 * 1024 * 1024 * 1024),
          sizeTag: '4B',
          hubRepo: null,
          installState: ModelInstallState.ready,
          statusMessage: null,
          localPath: '/tmp/local-ready-4b',
          diskUsageBytes: BigInt.from(2 * 1024 * 1024 * 1024),
          architecture: 'qwen3',
          numHiddenLayers: BigInt.from(24),
          quantization: null,
          supportsVision: false,
          supportsAudio: false,
          supportsThinking: true,
          supportsTools: true,
        ),
      ];
}

void main() {
  setUp(() {
    KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate =
        InMemoryTestVaultDelegate();
  });

  tearDown(() {
    KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate = null;
    StateBundleFileSaver.debugSaveOverride = null;
    FlmDeepLink.ffiDeeplinkParserOverride = null;
  });

  test(
    'Web selecting cloud:<preset>/<model> resolves encrypted per-model vault key and executes via RemoteBackendService instead of OPFS',
    () async {
      final KeystoreSecureTokenStorage vault = KeystoreSecureTokenStorage(
        forceVolatileTestMode: true,
      );
      final _CloudRouteHttpTransport transport = _CloudRouteHttpTransport();
      final RemoteBackendService retainedRemote = RemoteBackendService(
        baseUrl: 'http://127.0.0.1:8080',
        transport: transport,
      );
      final RecordingConfigGateway gateway = RecordingConfigGateway(
        current: copyDto(baseConfigDto, defaultBackend: 'webgpu_browser'),
        reduce: (ConfigOverviewDto dto, SettingsPatch patch) =>
            RecordingConfigGateway.reduceCommonPatches(dto, patch),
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

      final UnifiedTierCatalogueNotifier tierNotifier = container.read(
        unifiedTierCatalogueProvider.notifier,
      );
      final String registeredUiId = await tierNotifier.addRemoteCatalogueModel(
        preset: CloudProviderPresetOption.anthropic,
        remoteModelId: 'claude-sonnet-4-5',
        endpointUrl: 'https://api.anthropic.com/v1',
        apiKey: 'sk-ant-web-vault-secret',
        assignActiveTier: ModelTierSlotOption.smallCloud,
      );
      expect(registeredUiId, 'cloud:anthropic/claude-sonnet-4-5');
      expect(
        await vault.readRemoteModelApiKey('anthropic/claude-sonnet-4-5'),
        'sk-ant-web-vault-secret',
      );

      container
          .read(composerProvider.notifier)
          .setModelOverride('cloud:anthropic/claude-sonnet-4-5');

      final BackendService webSvc = container.read(backendServiceProvider);
      expect(webSvc, isNot(same(retainedRemote)));

      final String convId = await webSvc.createConversation('default');
      final List<TurnEvent> events = await webSvc
          .send(
            convId,
            const UserInput(
              text: 'Hello Web Cloud',
              attachments: <AttachmentRef>[],
              lineComments: <LineCommentAnchor>[],
              modelOverride: 'cloud:anthropic/claude-sonnet-4-5',
              inputProvenance: InputProvenance.typed,
            ),
          )
          .toList();

      expect(
        events.whereType<TextDelta>().map((TextDelta d) => d.text).join(),
        'Web cloud turn OK',
      );
      expect(
        transport.sseRequests.single.$1.toString(),
        'https://api.anthropic.com/v1/messages',
      );
      expect(
        transport.sseRequests.single.$2['x-api-key'],
        'sk-ant-web-vault-secret',
      );

      await tierNotifier.removeRemoteCatalogueModel(registeredUiId);
      expect(
        await vault.readRemoteModelApiKey('anthropic/claude-sonnet-4-5'),
        isNull,
      );
    },
  );

  testWidgets(
    'SessionHandoffDialog triggers exportConversationHandoff and importConversationHandoff over TurnControlAndHandoffFfiBridge',
    (WidgetTester tester) async {
      String? exportedConvId;
      String? importedCapsule;
      StateBundleFileSaver.debugSaveOverride = (_) async => true;
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(SystemChannels.platform, (_) async => null);
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(SystemChannels.platform, null);
      });

      final TurnControlAndHandoffBindings prevBindings =
          TurnControlAndHandoffBindings.rustFfi();
      TurnControlAndHandoffFfiBridge.instance.bindRustFfi(
        TurnControlAndHandoffBindings(
          pauseTurn: prevBindings.pauseTurn,
          inspectPausedTool: prevBindings.inspectPausedTool,
          stepTurn: prevBindings.stepTurn,
          rejectPausedTool: prevBindings.rejectPausedTool,
          steerTurn: prevBindings.steerTurn,
          cancelToolCall: prevBindings.cancelToolCall,
          steerRun: prevBindings.steerRun,
          grantRunBudget: prevBindings.grantRunBudget,
          setConversationPinned: prevBindings.setConversationPinned,
          exportConversationHandoff: (String id) async {
            exportedConvId = id;
            return '{"capsule_conv":"$id","crdt_clock":1}';
          },
          importConversationHandoff: (String capsuleJson) async {
            importedCapsule = capsuleJson;
            return 'conv_imported_crdt_1';
          },
          handleComposerKeyEvent: prevBindings.handleComposerKeyEvent,
          dispatchKeyAction: prevBindings.dispatchKeyAction,
        ),
      );
      addTearDown(() {
        TurnControlAndHandoffFfiBridge.instance.bindRustFfi();
      });

      final RemoteBackendService backend = RemoteBackendService(
        baseUrl: 'http://127.0.0.1:8080',
        transport: _CloudRouteHttpTransport(),
      );
      final String createdConv = await backend.createConversation('default');
      backend.ensureConversationExists('conv_imported_crdt_1');

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
          child: MaterialApp(
            home: Scaffold(
              body: SessionHandoffDialog(conversationId: createdConv),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(
        find.byKey(const Key(SessionHandoffDialog.exportButtonKey)),
      );
      await tester.pumpAndSettle();
      expect(exportedConvId, createdConv);

      await tester.enterText(
        find.byKey(const Key(SessionHandoffDialog.importFieldKey)),
        '{"capsule_conv":"peer_conv_99","crdt_clock":4}',
      );
      await tester.pump();
      await tester.tap(
        find.byKey(const Key(SessionHandoffDialog.importButtonKey)),
      );
      await tester.pumpAndSettle();
      expect(
        importedCapsule,
        '{"capsule_conv":"peer_conv_99","crdt_clock":4}',
      );
    },
  );

  testWidgets(
    'MessageBubbleStatusFooter renders Run Locally on 429 with ready local model and Configure Remote Backend on remote config error',
    (WidgetTester tester) async {
      final _CloudRouteHttpTransport transport = _CloudRouteHttpTransport();
      final RemoteBackendService backend = _LocalReadyCatalogueBackend(
        transport: transport,
      );
      final ModelManagerNotifier modelMgr = ModelManagerNotifier(backend);
      await tester.pump(const Duration(milliseconds: 50));

      final ChatMessage rateLimitedMsg = ChatMessage(
        id: 'msg_429',
        role: MessageRole.assistant,
        content: '',
        createdAt: DateTime.utc(2026, 11, 22),
        executionStatus: TurnExecutionStatus.failed,
        failureReason: 'HTTP 429 rate limit exceeded',
        modelBinding: const MessageModelBinding(
          modelId: 'cloud:openai/gpt-4o',
          backend: 'cloud',
          reason: 'Pinned',
          resolvedAtMs: 1000,
        ),
      );

      await tester.pumpWidget(
        ProviderScope(
          key: const Key('scope_429'),
          overrides: <Override>[
            modelManagerProvider.overrideWith((_) => modelMgr),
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

      final ChatMessage remoteConfigErrMsg = ChatMessage(
        id: 'msg_cfg',
        role: MessageRole.assistant,
        content: '',
        createdAt: DateTime.utc(2026, 11, 22),
        executionStatus: TurnExecutionStatus.failed,
        failureReason: 'Remote endpoint model not found',
        modelBinding: const MessageModelBinding(
          modelId: 'cloud:openai/missing',
          backend: 'cloud',
          reason: 'Pinned',
          resolvedAtMs: 1000,
        ),
      );
      await tester.pumpWidget(
        ProviderScope(
          key: const Key('scope_cfg'),
          child: MaterialApp(
            home: Scaffold(
              body: MessageBubbleStatusFooter(
                message: remoteConfigErrMsg,
                content: '',
                onResendPrompt: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Configure Remote Backend'), findsOneWidget);
      expect(find.text('Select or Download Model'), findsNothing);
    },
  );

  test(
    'FlmPresetDeepLink selects active preset without clobbering composer modelOverride, and off-isolate SHA-256 ingestion deduplicates bytes',
    () async {
      FlmDeepLink.ffiDeeplinkParserOverride = (String rawUri) => jsonEncode(
            <String, Object?>{
              'ok': true,
              'deeplink': <String, Object?>{
                'kind': 'preset',
                'id': 'researcher',
              },
            },
          );
      final RecordingConfigGateway gateway = RecordingConfigGateway(
        current: baseConfigDto,
        reduce: RecordingConfigGateway.reduceCommonPatches,
      );
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          settingsConfigGatewayProvider.overrideWithValue(gateway),
        ],
      );
      addTearDown(container.dispose);

      container
          .read(composerProvider.notifier)
          .setModelOverride('cloud:openai/gpt-4o');
      await container
          .read(deepLinkServiceProvider.notifier)
          .handleUri('flm://preset?id=researcher');

      expect(container.read(settingsProvider).activePreset, 'researcher');
      expect(
        container.read(composerProvider).selectedModelOverride,
        'cloud:openai/gpt-4o',
      );

      final Uint8List png = AttachmentStoreService.buildValidPreviewPng();
      final item = await FileIngestionHelper.createFromBytesAsync(
        filename: 'camera_shot.png',
        bytes: png,
      );
      expect(item.contentHash, ContentAddressing.computeSha256Hex(png));
      expect(AttachmentStoreService.instance.getBytesFor(item), png);

      final AndroidWorkManagerBridge wm = AndroidWorkManagerBridge(
        channel: const MethodChannel('com.ferrislm.app/test_wm'),
      );
      Map<Object?, Object?>? recordedArgs;
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(
        const MethodChannel('com.ferrislm.app/test_wm'),
        (MethodCall call) async {
          recordedArgs = call.arguments as Map<Object?, Object?>?;
          return true;
        },
      );
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(
          const MethodChannel('com.ferrislm.app/test_wm'),
          null,
        );
      });
      await wm.enqueueModelDownload(
        modelId: 'm1',
        downloadUrl: 'https://hf.co/m1',
        destinationPath: '/tmp/m1',
      );
      expect(recordedArgs?['allowMetered'], isFalse);
    },
  );
}
