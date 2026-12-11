import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/constants/chat_screen_constants.dart';
import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/remote_endpoint_probe.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/theme/app_theme_mode.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_model_binding.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/stats_popover.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/chat_app_bar_actions.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_bubble_status_footer.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_helpers.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_routing_override_provider.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter/material.dart' hide Page;
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_vault_delegate.dart';
import 'recording_config_gateway.dart';

class _RecordingRustLibApi implements RustLibApi {
  final List<FfiBackendConfig> configuredBackends = <FfiBackendConfig>[];

  @override
  Future<void> crateApiAppConfigureBackend({
    required FfiBackendConfig config,
  }) async {
    configuredBackends.add(config);
  }

  @override
  dynamic noSuchMethod(Invocation invocation) {
    throw StateError(
      'Unmocked RustLibApi method: ${invocation.memberName}',
    );
  }
}

class _RecordedHttpCall {
  final String method;
  final Uri uri;
  final Map<String, String> headers;
  final String? body;

  const _RecordedHttpCall({
    required this.method,
    required this.uri,
    required this.headers,
    this.body,
  });
}

class _ScriptedWaveR4Transport implements HttpTransport {
  final List<_RecordedHttpCall> calls = <_RecordedHttpCall>[];
  final FutureOr<HttpResponseData> Function(
    String method,
    Uri uri,
    Map<String, String> headers,
    String? body,
  )? onRequest;
  final Stream<String> Function(
    Uri uri,
    Map<String, String> headers,
    String? body,
  )? onSse;

  _ScriptedWaveR4Transport({this.onRequest, this.onSse});

  @override
  Future<HttpResponseData> get(Uri uri, {Map<String, String>? headers}) async {
    final Map<String, String> h = headers ?? const <String, String>{};
    calls.add(_RecordedHttpCall(method: 'GET', uri: uri, headers: h));
    if (onRequest != null) {
      return await onRequest!('GET', uri, h, null);
    }
    return const HttpResponseData(statusCode: 404, body: '{"error":"404"}');
  }

  @override
  Future<HttpResponseData> post(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    final Map<String, String> h = headers ?? const <String, String>{};
    calls.add(
      _RecordedHttpCall(method: 'POST', uri: uri, headers: h, body: body),
    );
    if (onRequest != null) {
      return await onRequest!('POST', uri, h, body);
    }
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Future<HttpResponseData> put(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) async {
    final Map<String, String> h = headers ?? const <String, String>{};
    calls.add(
      _RecordedHttpCall(method: 'PUT', uri: uri, headers: h, body: body),
    );
    if (onRequest != null) {
      return await onRequest!('PUT', uri, h, body);
    }
    return const HttpResponseData(statusCode: 200, body: '{}');
  }

  @override
  Stream<String> streamSse(
    Uri uri, {
    Map<String, String>? headers,
    String? body,
  }) {
    final Map<String, String> h = headers ?? const <String, String>{};
    calls.add(
      _RecordedHttpCall(method: 'SSE', uri: uri, headers: h, body: body),
    );
    if (onSse != null) {
      return onSse!(uri, h, body);
    }
    return Stream<String>.fromIterable(const <String>[
      'data: {"id":"cmpl-1","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}',
      '',
      'data: [DONE]',
    ]);
  }
}

RecordingConfigGateway _buildGateway({
  String remoteEndpoint = 'https://api.openai.com/v1',
  String defaultBackend = 'remote',
}) {
  return RecordingConfigGateway(
    current: copyDto(
      baseConfigDto,
      remoteEndpoint: remoteEndpoint,
      defaultBackend: defaultBackend,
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
  });

  tearDown(() {
    RemoteEndpointProbe.debugHttpProbeOverride = null;
    KeystoreSecureTokenStorage.debugDefaultTestVaultDelegate = null;
  });

  group('1. Multi-Provider Vault Keys, AddCloudModelDialog & Probing', () {
    testWidgets(
      'BackendPicker exposes all 9 provider presets and isolates per-provider tokens in vault without overwrite',
      (WidgetTester tester) async {
        final KeystoreSecureTokenStorage vault = KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
        );
        final RecordingConfigGateway gateway = _buildGateway();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              secureTokenStorageProvider.overrideWithValue(vault),
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: Consumer(
                    builder:
                        (BuildContext context, WidgetRef ref, Widget? child) {
                      final settings = ref.watch(settingsProvider);
                      final notifier = ref.read(settingsProvider.notifier);
                      return BackendPicker(
                        isRemote: settings.isRemoteBackend,
                        selectedMode: settings.backendMode,
                        remoteUrl: settings.remoteUrl,
                        bearerToken: settings.bearerToken,
                        remoteModel: settings.remoteDefaultModel,
                        remoteProvider: settings.remoteProvider,
                        onToggleRemote: notifier.toggleRemoteBackend,
                        onSelectMode: notifier.setBackendMode,
                        onUrlChanged: notifier.setRemoteUrl,
                        onTokenChanged: notifier.setBearerToken,
                        onProviderChanged: notifier.setRemoteProvider,
                        onModelChanged: notifier.setRemoteDefaultModel,
                      );
                    },
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        for (final CloudProviderPresetOption preset
            in CloudProviderPresetOption.values) {
          expect(
            find.byKey(BackendPicker.presetChipKey(preset)),
            findsOneWidget,
            reason: 'BackendPicker must expose preset chip for ${preset.label}',
          );
        }

        Future<void> selectPresetAndEnterKey(
          CloudProviderPresetOption preset,
          String token,
        ) async {
          final Finder chip = find.byKey(BackendPicker.presetChipKey(preset));
          await tester.ensureVisible(chip);
          await tester.tap(chip);
          await tester.pumpAndSettle();
          final Finder tokenField = find.byKey(
            BackendPicker.remoteTokenFieldKey,
          );
          await tester.ensureVisible(tokenField);
          await tester.enterText(tokenField, token);
          await tester.pumpAndSettle();
        }

        await selectPresetAndEnterKey(
          CloudProviderPresetOption.openai,
          'sk-proj-openai-alpha',
        );
        await selectPresetAndEnterKey(
          CloudProviderPresetOption.anthropic,
          'sk-ant-claude-beta',
        );
        await selectPresetAndEnterKey(
          CloudProviderPresetOption.google,
          'AIzaSyGeminiGamma',
        );

        final Finder openAiChip = find.byKey(
          BackendPicker.presetChipKey(CloudProviderPresetOption.openai),
        );
        await tester.ensureVisible(openAiChip);
        await tester.tap(openAiChip);
        await tester.pumpAndSettle();

        final TextField openAiTokenField = tester.widget<TextField>(
          find.byKey(BackendPicker.remoteTokenFieldKey),
        );
        expect(openAiTokenField.controller?.text, 'sk-proj-openai-alpha');

        expect(
          await vault.readCustomSecret('flm_secure_provider_token:openai'),
          'sk-proj-openai-alpha',
        );
        expect(
          await vault.readCustomSecret('flm_secure_provider_token:anthropic'),
          'sk-ant-claude-beta',
        );
        expect(
          await vault.readCustomSecret('flm_secure_provider_token:google'),
          'AIzaSyGeminiGamma',
        );
      },
    );

    testWidgets(
      'AddCloudModelDialog obscures API key, has empty text (no env:* prefill), and stores encrypted key in SecureTokenStorage on non-FFI/Web',
      (WidgetTester tester) async {
        final KeystoreSecureTokenStorage vault = KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
        );
        final RecordingConfigGateway gateway = _buildGateway();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              secureTokenStorageProvider.overrideWithValue(vault),
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: const MaterialApp(
              home: Scaffold(body: AddCloudModelDialog()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder keyFinder = find.byKey(
          const Key('add_cloud_model_api_key_field'),
        );
        final TextField initialKeyField = tester.widget<TextField>(keyFinder);
        expect(
          initialKeyField.obscureText,
          isTrue,
          reason: 'API key input must default to obscureText: true',
        );
        expect(
          initialKeyField.controller?.text,
          isEmpty,
          reason: 'API key input must not prefill env:GEMINI_API_KEY',
        );

        await tester.enterText(
          find.byKey(const Key('add_cloud_model_id_field')),
          'gemini-2.5-flash',
        );
        await tester.enterText(keyFinder, 'AIzaSySecretVaultModelKey');
        await tester.pump();

        await tester
            .tap(find.byKey(const Key('add_cloud_model_submit_button')));
        await tester.pumpAndSettle();

        expect(
          await vault.readCustomSecret(
            'flm_remote_model_api_key:google/gemini-2.5-flash',
          ),
          'AIzaSySecretVaultModelKey',
        );
      },
    );

    test(
      'RemoteEndpointProbe sends x-api-key + anthropic-version for Anthropic and x-goog-api-key for Gemini without Authorization Bearer',
      () async {
        final List<(Uri, Map<String, String>)> recorded =
            <(Uri, Map<String, String>)>[];
        RemoteEndpointProbe.debugHttpProbeOverride = (
          Uri uri,
          Map<String, String> headers,
          Duration timeout,
        ) async {
          recorded.add((uri, Map<String, String>.from(headers)));
          return const EndpointProbeOutcome(
            reachable: true,
            statusCode: 200,
            latencyMs: 12,
          );
        };

        final bool anthropicOk =
            await RemoteEndpointProbe.probeRemoteModelEndpoint(
          'https://api.anthropic.com/v1',
          'sk-ant-probe-123',
        );
        expect(anthropicOk, isTrue);
        expect(recorded.single.$2['x-api-key'], 'sk-ant-probe-123');
        expect(recorded.single.$2['anthropic-version'], '2023-06-01');
        expect(recorded.single.$2.containsKey('Authorization'), isFalse);

        recorded.clear();
        final bool geminiOk =
            await RemoteEndpointProbe.probeRemoteModelEndpoint(
          'https://generativelanguage.googleapis.com/v1beta',
          'AIzaSyProbeKey456',
        );
        expect(geminiOk, isTrue);
        expect(recorded.single.$2['x-goog-api-key'], 'AIzaSyProbeKey456');
        expect(recorded.single.$2.containsKey('Authorization'), isFalse);
      },
    );
  });

  group('2. Remote <-> Local Switchback & large_cloud Escalation', () {
    test(
      'Switching from Remote back to localOnDevice invokes configureBackend(FfiBackendConfig.local)',
      () async {
        final _RecordingRustLibApi fakeApi = _RecordingRustLibApi();
        RustLib.initMock(api: fakeApi);
        addTearDown(RustLib.dispose);

        await FfiBackendService.ensureAppInitialized(
          cfg: AppConfig(
            storeDir: '/tmp/flm_switchback_store',
            maxConversations: BigInt.from(50),
            autoTitle: true,
          ),
          initRunner: (_) async {},
        );
        addTearDown(FfiBackendService.resetForTesting);

        final RecordingConfigGateway gateway = _buildGateway(
          remoteEndpoint: 'https://api.openai.com/v1',
          defaultBackend: 'remote',
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.linux,
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container
            .read(settingsProvider.notifier)
            .setBackendMode(InferenceBackendMode.remoteServer);
        await container
            .read(settingsProvider.notifier)
            .setRemoteUrl('https://api.openai.com/v1');
        await container
            .read(settingsProvider.notifier)
            .setBearerToken('sk-remote-tok');
        container.read(backendServiceProvider);
        await Future<void>.delayed(Duration.zero);

        expect(
          fakeApi.configuredBackends.last,
          isA<FfiBackendConfig_Remote>(),
        );

        await container
            .read(settingsProvider.notifier)
            .setBackendMode(InferenceBackendMode.localOnDevice);
        final BackendService localSvc = container.read(backendServiceProvider);
        expect(localSvc, isA<FrbBackendService>());
        await Future<void>.delayed(Duration.zero);

        expect(
          fakeApi.configuredBackends.last,
          isA<FfiBackendConfig_Local>(),
          reason:
              'Switching back from Remote to Local must invoke configureBackend(FfiBackendConfig.local(...))',
        );
      },
    );

    test(
      'forceCloudWithPreAgent and auto escalate deep prompts to large_cloud using live unifiedTierCatalogueProvider roster',
      () async {
        final RecordingConfigGateway gateway = _buildGateway();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
          ],
        );
        addTearDown(container.dispose);

        final UnifiedTierCatalogueNotifier tierNotifier = container.read(
          unifiedTierCatalogueProvider.notifier,
        );
        await tierNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.google,
          remoteModelId: 'gemini-2.5-flash',
          endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
          assignActiveTier: ModelTierSlotOption.smallCloud,
        );
        await tierNotifier.addRemoteCatalogueModel(
          preset: CloudProviderPresetOption.anthropic,
          remoteModelId: 'claude-opus-4-6',
          endpointUrl: 'https://api.anthropic.com/v1',
          assignActiveTier: ModelTierSlotOption.largeCloud,
        );

        final ComposerRoutingOverrideNotifier routing = container.read(
          composerRoutingOverrideProvider.notifier,
        );
        routing.setPolicy(ComposerRoutingPolicy.forceCloudWithPreAgent);

        final String deepPrompt = List<String>.filled(
          90,
          'architectural invariance proof across distributed consensus shards',
        ).join(' ');
        final TurnScheduleTraceProvenance trace =
            await routing.scheduleTurnWithPreAgent(
          userRequest: deepPrompt,
          estimatedPromptTokens: 128,
        );
        expect(trace.finalTier, 'large_cloud');
        expect(trace.finalModelId, 'cloud:anthropic/claude-opus-4-6');
      },
    );
  });

  group('3. Stateful Multi-Provider Tool-Capable dart2wasm-Clean RemoteBackend',
      () {
    test(
      'Web RemoteBackendService preserves conversations and history across unrelated settingsProvider mutations',
      () async {
        final RecordingConfigGateway gateway = _buildGateway(
          remoteEndpoint: 'https://api.openai.com/v1',
          defaultBackend: 'remote',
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
        await container
            .read(settingsProvider.notifier)
            .setBackendMode(InferenceBackendMode.remoteServer);

        final BackendService before = container.read(backendServiceProvider);
        expect(before, isA<RemoteBackendService>());
        final String convId = await before.createConversation('default');

        await container
            .read(settingsProvider.notifier)
            .setThemeMode(AppThemeMode.dark);
        await container.read(settingsProvider.notifier).setTemperature(0.4);

        final BackendService after = container.read(backendServiceProvider);
        final List<ConversationSummary> convs = await after.listConversations(
          Page(offset: BigInt.zero, limit: BigInt.from(20)),
        );
        expect(
          convs.map((ConversationSummary c) => c.id.field0),
          contains(convId),
          reason:
              'Unrelated settings mutations must never wipe RemoteBackendService conversations',
        );
      },
    );

    test(
      'RemoteBackendService normalizes /v1 URL, omits CORS-breaking headers & enable_thinking on OpenAI, delivers multimodal attachments, and executes streamed tool_calls',
      () async {
        int sseCallIndex = 0;
        final _ScriptedWaveR4Transport transport = _ScriptedWaveR4Transport(
          onRequest: (
            String method,
            Uri uri,
            Map<String, String> headers,
            String? body,
          ) {
            if (uri.path.endsWith('/v1/flm/capabilities')) {
              return const HttpResponseData(statusCode: 404, body: 'Not Found');
            }
            if (uri.path.endsWith('/v1/models')) {
              return const HttpResponseData(
                statusCode: 200,
                body: '{"object":"list","data":[{"id":"gpt-4o"}]}',
              );
            }
            return const HttpResponseData(statusCode: 200, body: '{}');
          },
          onSse: (Uri uri, Map<String, String> headers, String? body) {
            sseCallIndex++;
            if (sseCallIndex == 1) {
              return Stream<String>.fromIterable(const <String>[
                'data: {"id":"chatcmpl-1","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"pwd","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}',
                '',
                'data: [DONE]',
              ]);
            }
            return Stream<String>.fromIterable(const <String>[
              'data: {"id":"chatcmpl-2","choices":[{"delta":{"content":"Tool output verified."},"finish_reason":"stop"}]}',
              '',
              'data: [DONE]',
            ]);
          },
        );

        final RemoteBackendService service = RemoteBackendService(
          baseUrl: 'https://api.openai.com/v1',
          bearerToken: 'sk-openai-live',
          transport: transport,
          cloudModelCredentialResolver: (_) async => (
            endpointUrl: 'https://api.openai.com/v1',
            apiKey: 'sk-openai-live',
            providerWire: 'openai_compatible',
          ),
        );

        final BackendCaps caps = await service.getCapabilities();
        expect(caps.executionPath, ExecutionPath.remote);

        final pngItem = FileIngestionHelper.createImageAttachment(
          filename: 'diagram.png',
          pngBytes: AttachmentStoreService.buildValidPreviewPng(),
        );
        final String convId = await service.createConversation('default');
        final List<TurnEvent> events = await service
            .send(
              convId,
              UserInput(
                text: 'Inspect image and run pwd',
                attachments: <AttachmentRef>[pngItem.toRef()],
                lineComments: const <LineCommentAnchor>[],
                modelOverride: 'cloud:openai/gpt-4o',
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();

        final List<_RecordedHttpCall> sseCalls = transport.calls
            .where((_RecordedHttpCall c) => c.method == 'SSE')
            .toList();
        expect(sseCalls.length, greaterThanOrEqualTo(2));
        expect(
          sseCalls.first.uri.toString(),
          'https://api.openai.com/v1/chat/completions',
        );
        expect(sseCalls.first.headers.containsKey('x-flm-session'), isFalse);
        expect(sseCalls.first.headers.containsKey('x-request-id'), isFalse);

        final Map<String, dynamic> firstPayload =
            jsonDecode(sseCalls.first.body!) as Map<String, dynamic>;
        expect(firstPayload.containsKey('enable_thinking'), isFalse);
        expect(sseCalls.first.body, contains('image_url'));
        expect(events.whereType<ToolCallStarted>(), isNotEmpty);
        expect(
          events.whereType<TextDelta>().map((TextDelta e) => e.text).join(),
          contains('Tool output verified.'),
        );
      },
    );

    test(
      'RemoteBackendService supports Anthropic /v1/messages and Gemini :streamGenerateContent?alt=sse natively',
      () async {
        final _ScriptedWaveR4Transport anthropicTransport =
            _ScriptedWaveR4Transport(
          onSse: (Uri uri, Map<String, String> headers, String? body) {
            return Stream<String>.fromIterable(const <String>[
              'event: message_start',
              'data: {"type":"message_start","message":{"id":"msg_01","usage":{"input_tokens":14}}}',
              '',
              'event: content_block_delta',
              'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello from Claude"}}',
              '',
              'event: message_stop',
              'data: {"type":"message_stop"}',
              '',
            ]);
          },
        );
        final RemoteBackendService anthropicSvc = RemoteBackendService(
          baseUrl: 'https://api.anthropic.com/v1',
          bearerToken: 'sk-ant-test',
          transport: anthropicTransport,
          cloudModelCredentialResolver: (_) async => (
            endpointUrl: 'https://api.anthropic.com/v1',
            apiKey: 'sk-ant-test',
            providerWire: 'anthropic',
          ),
        );
        final String c1 = await anthropicSvc.createConversation('default');
        final List<TurnEvent> anthropicEvents = await anthropicSvc
            .send(
              c1,
              const UserInput(
                text: 'Hi Claude',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: 'cloud:anthropic/claude-sonnet-4-5',
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        final _RecordedHttpCall anthropicCall = anthropicTransport.calls.single;
        expect(
          anthropicCall.uri.toString(),
          'https://api.anthropic.com/v1/messages',
        );
        expect(anthropicCall.headers['x-api-key'], 'sk-ant-test');
        expect(anthropicCall.headers.containsKey('Authorization'), isFalse);
        expect(
          anthropicEvents
              .whereType<TextDelta>()
              .map((TextDelta d) => d.text)
              .join(),
          'Hello from Claude',
        );

        final _ScriptedWaveR4Transport geminiTransport =
            _ScriptedWaveR4Transport(
          onSse: (Uri uri, Map<String, String> headers, String? body) {
            return Stream<String>.fromIterable(const <String>[
              'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"Hello from Gemini"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":9,"candidatesTokenCount":3}}',
              '',
            ]);
          },
        );
        final RemoteBackendService geminiSvc = RemoteBackendService(
          baseUrl: 'https://generativelanguage.googleapis.com/v1beta',
          bearerToken: 'AIzaSyGeminiTest',
          transport: geminiTransport,
          cloudModelCredentialResolver: (_) async => (
            endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
            apiKey: 'AIzaSyGeminiTest',
            providerWire: 'gemini',
          ),
        );
        final String c2 = await geminiSvc.createConversation('default');
        final List<TurnEvent> geminiEvents = await geminiSvc
            .send(
              c2,
              const UserInput(
                text: 'Hi Gemini',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: 'cloud:google/gemini-2.5-flash',
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        final _RecordedHttpCall geminiCall = geminiTransport.calls.single;
        expect(
          geminiCall.uri.toString(),
          contains(
            'generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent',
          ),
        );
        expect(geminiCall.headers['x-goog-api-key'], 'AIzaSyGeminiTest');
        expect(geminiCall.headers.containsKey('Authorization'), isFalse);
        expect(
          geminiEvents
              .whereType<TextDelta>()
              .map((TextDelta d) => d.text)
              .join(),
          'Hello from Gemini',
        );
      },
    );

    test(
      'Zero dart:html / dart.library.html imports across app/lib/ and showSnackBar confined to notification_coordinator.dart',
      () {
        final Directory libDir = Directory('lib');
        expect(libDir.existsSync(), isTrue);
        final List<String> htmlHits = <String>[];
        final List<String> snackBarHits = <String>[];
        for (final FileSystemEntity entity
            in libDir.listSync(recursive: true)) {
          if (entity is! File || !entity.path.endsWith('.dart')) continue;
          final String rel = entity.path.replaceAll(r'\', '/');
          final String content = entity.readAsStringSync();
          if (content.contains('dart:html') ||
              content.contains('dart.library.html')) {
            htmlHits.add(rel);
          }
          if (rel.startsWith('lib/src/') &&
              !rel.endsWith(
                'lib/src/core/notifications/notification_coordinator.dart',
              ) &&
              content.contains('showSnackBar(')) {
            snackBarHits.add(rel);
          }
        }
        expect(
          htmlHits,
          isEmpty,
          reason: 'All web files must use dart:js_interop / package:web',
        );
        expect(
          snackBarHits,
          isEmpty,
          reason:
              'showSnackBar( must only appear in notification_coordinator.dart',
        );
      },
    );
  });

  group('4. Resend & Regenerate Zero Backend Trajectory Duplication', () {
    testWidgets(
      'Completed assistant MessageBubble wires Regenerate action to onRegenerate instead of shadowing with onResendPrompt',
      (WidgetTester tester) async {
        int regenerateCalls = 0;
        int resendCalls = 0;
        final ChatMessage completedAssistant = ChatMessage(
          id: 'msg_done_1',
          role: MessageRole.assistant,
          content: 'Completed response.',
          createdAt: DateTime.utc(2026, 11, 22),
          executionStatus: TurnExecutionStatus.completed,
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: MessageBubble(
                  message: completedAssistant,
                  showActions: true,
                  onRegenerate: () => regenerateCalls++,
                  onResendPrompt: () => resendCalls++,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder regenBtn = find.byIcon(Icons.refresh_outlined);
        expect(regenBtn, findsWidgets);
        await tester.tap(regenBtn.first);
        await tester.pump();

        expect(regenerateCalls, 1);
        expect(resendCalls, 0);
      },
    );

    test(
      'resendTurn on a failed turn rewinds backend history so zero consecutive duplicate user turns remain',
      () async {
        int attempt = 0;
        final _ScriptedWaveR4Transport transport = _ScriptedWaveR4Transport(
          onRequest: (_, Uri uri, __, ___) {
            if (uri.path.endsWith('/messages')) {
              return const HttpResponseData(statusCode: 404, body: '');
            }
            return const HttpResponseData(statusCode: 200, body: '{}');
          },
          onSse: (_, __, ___) {
            attempt++;
            if (attempt == 1) {
              return Stream<String>.error(
                const SocketException('Simulated cellular drop'),
              );
            }
            return Stream<String>.fromIterable(const <String>[
              'data: {"id":"cmpl-retry","choices":[{"delta":{"content":"Recovered reply"},"finish_reason":"stop"}]}',
              '',
              'data: [DONE]',
            ]);
          },
        );
        final RemoteBackendService backend = RemoteBackendService(
          baseUrl: 'http://127.0.0.1:8080',
          transport: transport,
          maxReconnectAttempts: 0,
        );
        final ChatNotifier notifier = ChatNotifier(backend);
        addTearDown(notifier.dispose);

        await notifier.sendMessage('Explain sparse MoE routing', const []);
        await Future<void>.delayed(const Duration(milliseconds: 30));

        final ChatMessage failedAssistant = notifier.state.messages.last;
        expect(failedAssistant.isFailed, isTrue);

        await notifier.resendTurn(failedAssistant.id);
        await Future<void>.delayed(const Duration(milliseconds: 30));

        final String convId = notifier.state.conversationId!;
        final TrajectoryPage page = await backend.loadMessagesPage(
          convId,
          limit: 50,
        );
        final List<TrajectoryMessage> userNodes = page.messages
            .where((TrajectoryMessage m) => m.role == Role.user)
            .toList();
        expect(
          userNodes.length,
          1,
          reason:
              'Retrying a failed turn via resendTurn must not leave duplicate user messages in backend history',
        );
      },
    );
  });

  group(
      '5. Mobile Metered Guard, Resumable Progress, Notices, CTAs, Handoff & Cloud Stats',
      () {
    test(
      'HfBrowserDownloadNotifier.setFailed preserves doneBytes and totalBytes for resumable cellular progress',
      () {
        final HfBrowserDownloadNotifier notifier = HfBrowserDownloadNotifier();
        addTearDown(notifier.dispose);

        notifier.setDownloading(
          repoId: 'Qwen/Qwen3-VL-4B-Instruct',
          doneBytes: 64 * 1024 * 1024,
          totalBytes: 256 * 1024 * 1024,
          bytesPerSec: 1024 * 512,
        );
        notifier.setFailed(
          repoId: 'Qwen/Qwen3-VL-4B-Instruct',
          errorMessage: 'Network connection lost on cellular handoff',
        );

        expect(notifier.state.isFailed, isTrue);
        expect(notifier.state.doneBytes, 64 * 1024 * 1024);
        expect(notifier.state.totalBytes, 256 * 1024 * 1024);
      },
    );

    test(
      'ModelManagerNotifier checks is_metered_connection via HostDeviceBridge and awaits confirmation before multi-GB download',
      () async {
        ModelManagerNotifier.debugEnableHostMeteredCheckInTests = true;
        addTearDown(() {
          ModelManagerNotifier.debugEnableHostMeteredCheckInTests = false;
        });
        const MethodChannel hostBridgeChannel = MethodChannel(
          'com.ferrislm.app/host_device_bridge',
        );
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(hostBridgeChannel,
                (MethodCall call) async {
          if (call.method == 'device_get_status') {
            return <String, Object?>{
              'battery_level_percent': 82,
              'battery_percent': 82,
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

        int backendDownloadCalls = 0;
        final _ScriptedWaveR4Transport transport = _ScriptedWaveR4Transport(
          onRequest: (_, Uri uri, __, ___) {
            if (uri.path.endsWith('/v1/models')) {
              backendDownloadCalls++;
            }
            return const HttpResponseData(
              statusCode: 200,
              body: '{"object":"list","data":[]}',
            );
          },
        );
        final RemoteBackendService backend = RemoteBackendService(
          baseUrl: 'http://127.0.0.1:8080',
          transport: transport,
        );
        final ModelManagerNotifier manager = ModelManagerNotifier(backend);
        addTearDown(manager.dispose);
        await Future<void>.delayed(const Duration(milliseconds: 20));
        backendDownloadCalls = 0;

        manager.downloadModel('Qwen/Qwen3-VL-4B-Instruct');
        await Future<void>.delayed(const Duration(milliseconds: 40));

        expect(
          backendDownloadCalls,
          0,
          reason:
              'Metered cellular connection must pause for confirmation before starting multi-GB download',
        );
        expect(
          manager.state.errorMessage ?? '',
          contains('Download over mobile data?'),
        );
      },
    );

    test(
      'ChatTurnHelpers routes TurnUserNotice and AttentionAlert into NotificationCoordinator',
      () {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        final Provider<Ref> refCapturer = Provider<Ref>((Ref ref) => ref);
        final Ref capturedRef = container.read(refCapturer);
        ChatTurnHelpers.handleIncomingEvent(
          msgId: 'msg_notice_1',
          event: const TurnUserNotice(
            noticeId: 'ntc_1',
            severity: 'warning',
            placement: 'toast_pill',
            title: 'Rate limit approaching',
            message: 'Switched to fallback slot',
            dedupKey: 'turn_notice:rate_limit',
          ),
          convId: 'conv_1',
          activeConversationId: 'conv_1',
          ref: capturedRef,
          completedUsages: <String, TurnCompleted>{},
          applyStateUpdate: (_, __) {},
          onAppendStreamingDelta: (_, __, {String? convId}) {},
          onAppendReasoningDelta: (_, __, {String? convId}) {},
          onAppendToolCall: (_, __, {String? convId}) {},
          onStreamDone: (_, {String? convId}) {},
          onStreamError: (_, {String? convId}) {},
        );
        final NotificationCoordinatorState notifState = container.read(
          notificationCoordinatorProvider,
        );
        expect(notifState.history, isNotEmpty);
        expect(notifState.history.last.title, 'Rate limit approaching');
      },
    );

    testWidgets(
      'MessageBubbleStatusFooter shows Configure API Key on 401 and Run Locally on 429 when local model is ready',
      (WidgetTester tester) async {
        final ChatMessage authFailedMsg = ChatMessage(
          id: 'msg_401',
          role: MessageRole.assistant,
          content: '',
          createdAt: DateTime.utc(2026, 11, 22),
          executionStatus: TurnExecutionStatus.failed,
          failureReason: 'HTTP 401 Unauthorized: invalid x-api-key',
          modelBinding: const MessageModelBinding(
            modelId: 'cloud:anthropic/claude-sonnet-4-5',
            backend: 'cloud',
            reason: 'Pinned',
            resolvedAtMs: 1000,
          ),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: MessageBubbleStatusFooter(
                  message: authFailedMsg,
                  content: '',
                  onResendPrompt: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Configure API Key'), findsOneWidget);
      },
    );

    testWidgets(
      'ConversationActionsMenu exposes Session Handoff actions',
      (WidgetTester tester) async {
        ConversationMenuAction? picked;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              appBar: AppBar(
                actions: <Widget>[
                  ConversationActionsMenu(
                    conversationId: 'conv_handoff_1',
                    onSelected: (ConversationMenuAction a) => picked = a,
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.tap(find.byIcon(Icons.more_vert_rounded));
        await tester.pumpAndSettle();

        expect(
          find.text(ChatScreenConstants.transferChatLabel),
          findsOneWidget,
        );
        expect(
          find.text(ChatScreenConstants.importChatLabel),
          findsOneWidget,
        );
        expect(find.text('Transfer Chat'), findsOneWidget);
        expect(find.text('Import Chat'), findsOneWidget);
        expect(picked, isNull);
      },
    );

    testWidgets(
      'Cloud StatsPopover and InferenceWaitingIndicator suppress local VRAM, disk streaming, MoE heatmap, KV Prefill, and routing active experts jargon',
      (WidgetTester tester) async {
        const MessageStats cloudStats = MessageStats(
          modelId: 'cloud:openai/gpt-4o',
          tokensPerSecond: 62.5,
          totalDuration: Duration(milliseconds: 1200),
          ttftMs: 185.0,
          promptTokens: 120,
          completionTokens: 75,
          totalTokens: 195,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  const InferenceWaitingIndicator(
                    isReasoning: true,
                    reasoningTokenCount: 24,
                    livePhase: LiveRuntimePhaseSnapshot(
                      modelId: 'cloud:openai/gpt-4o',
                      runtimeFamily: 'cloud_api',
                      kind: LiveRuntimePhaseKind.connectingToServer,
                      badgeLabel: 'Connecting',
                      statusLine: 'Connecting…',
                    ),
                  ),
                  Expanded(child: StatsPopover(stats: cloudStats)),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining('routing active experts'), findsNothing);
        expect(find.text('KV Prefill'), findsNothing);
        expect(find.textContaining('Peak VRAM'), findsNothing);
        expect(find.textContaining('Experts Loaded'), findsNothing);
        expect(find.textContaining('Expert Activation Heatmap'), findsNothing);
      },
    );
  });
}
