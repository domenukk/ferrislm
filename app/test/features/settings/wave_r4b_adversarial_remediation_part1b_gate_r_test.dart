import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:ferrislm_app/src/core/network/http_transport.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/remote_endpoint_probe.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/rust/frb_generated.dart';
import 'package:flutter/material.dart' hide Page;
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

class _DelayedConfigureRustLibApi implements RustLibApi {
  final List<FfiBackendConfig> applied = <FfiBackendConfig>[];
  Completer<void>? remoteInFlightGate;

  @override
  Future<void> crateApiAppConfigureBackend({
    required FfiBackendConfig config,
  }) async {
    if (config is FfiBackendConfig_Remote && remoteInFlightGate != null) {
      await remoteInFlightGate!.future;
    }
    applied.add(config);
  }

  @override
  dynamic noSuchMethod(Invocation invocation) =>
      throw StateError('Unmocked FRB method: ${invocation.memberName}');
}

class _ReadyLocalModelManagerNotifier extends ModelManagerNotifier {
  _ReadyLocalModelManagerNotifier(super.backend) {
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
}

RecordingConfigGateway _buildGateway({
  String remoteEndpoint = 'https://api.openai.com/v1',
  String defaultBackend = 'remote',
  String? remoteProvider,
  String? remoteDefaultModel,
}) {
  return RecordingConfigGateway(
    current: copyDto(
      baseConfigDto,
      remoteEndpoint: remoteEndpoint,
      defaultBackend: defaultBackend,
      remoteProvider: remoteProvider,
      remoteDefaultModel: remoteDefaultModel,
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

  group('[P1-1] Preset-Switch Vault Serialization & Legacy Token Isolation',
      () {
    testWidgets(
      'Switching preset clears token field synchronously, pasting during slow vault read writes to new slot without clobber, and legacy token never leaks into cloud presets',
      (WidgetTester tester) async {
        final KeystoreSecureTokenStorage slowVault = KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
        );
        await slowVault.writeBearerToken('legacy-flm-serve-token');

        final RecordingConfigGateway coldOpenAiGateway = _buildGateway(
          remoteEndpoint: 'https://api.openai.com/v1',
          defaultBackend: 'remote',
          remoteProvider: 'openai',
        );
        final ConfigProjectionNotifier coldNotifier = ConfigProjectionNotifier(
          gateway: coldOpenAiGateway,
          secureTokenStorage: slowVault,
        );
        addTearDown(coldNotifier.dispose);
        await coldNotifier.initialLoad;
        expect(coldNotifier.state.bearerToken, isEmpty);
        expect(
          await slowVault.readProviderToken('openai',
              allowLegacyFallback: true),
          isNull,
        );
        expect(
          await slowVault.readProviderToken(
            'flm_serve',
            allowLegacyFallback: true,
          ),
          'legacy-flm-serve-token',
        );

        await slowVault.writeProviderToken('openai', 'sk-openai-old');
        await coldNotifier.setRemoteProvider('openai');

        String latestUiToken = coldNotifier.state.bearerToken;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: BackendPicker(
                  isRemote: true,
                  selectedMode: InferenceBackendMode.remoteServer,
                  remoteUrl: 'https://api.openai.com/v1',
                  bearerToken: latestUiToken,
                  remoteProvider: 'openai',
                  onUrlChanged: coldNotifier.setRemoteUrl,
                  onTokenChanged: (String v) {
                    latestUiToken = v;
                    coldNotifier.setBearerToken(v);
                  },
                  onProviderChanged: coldNotifier.setRemoteProvider,
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        await tester.tap(
          find.byKey(
            BackendPicker.presetChipKey(CloudProviderPresetOption.anthropic),
          ),
        );
        final TextField tokenFieldAfterTap = tester.widget<TextField>(
          find.byKey(BackendPicker.remoteTokenFieldKey),
        );
        expect(tokenFieldAfterTap.controller?.text, isEmpty);
        expect(coldNotifier.state.remoteProvider, 'anthropic');
        expect(coldNotifier.state.bearerToken, isEmpty);

        await coldNotifier.setBearerToken('sk-ant-immediate-paste');
        await tester.pumpAndSettle();

        expect(coldNotifier.state.bearerToken, 'sk-ant-immediate-paste');
        expect(
          await slowVault.readProviderToken('anthropic'),
          'sk-ant-immediate-paste',
        );
        expect(
          await slowVault.readProviderToken('openai'),
          'sk-openai-old',
        );
      },
    );
  });

  group('[P1-2] SSRF, Cleartext HTTP Key Leak, & Redirect Guard', () {
    testWidgets(
      'RemoteEndpointProbe and AddCloudModelDialog block SSRF/metadata hosts, refuse cleartext HTTP with keys on non-loopback, and disable HTTP redirects',
      (WidgetTester tester) async {
        int httpProbeInvocations = 0;
        RemoteEndpointProbe.debugHttpProbeOverride = (_, __, ___) async {
          httpProbeInvocations++;
          return const EndpointProbeOutcome(reachable: true, statusCode: 200);
        };

        for (final String ssrfUrl in const <String>[
          'http://169.254.169.254/latest/meta-data/',
          'https://169.254.10.20/v1',
          'http://0.0.0.0:8080/v1',
          'http://[::]:8080/v1',
          'http://[fe80::1]:8080/v1',
          'http://metadata.google.internal/computeMetadata/v1/',
        ]) {
          expect(
            await RemoteEndpointProbe.probeRemoteModelEndpoint(ssrfUrl, ''),
            isFalse,
          );
          final EndpointProbeOutcome mcpRes =
              await RemoteEndpointProbe.probeMcpTransport(
            transportSummary: ssrfUrl,
          );
          expect(mcpRes.reachable, isFalse);
        }
        expect(
          await RemoteEndpointProbe.probeRemoteModelEndpoint(
            'http://example.com/v1',
            'sk-secret-must-not-go-cleartext',
          ),
          isFalse,
        );
        final EndpointProbeOutcome cleartextMcp =
            await RemoteEndpointProbe.probeMcpTransport(
          transportSummary: 'http://example.com/mcp',
          authToken: 'secret-mcp-token',
        );
        expect(cleartextMcp.reachable, isFalse);
        expect(httpProbeInvocations, 0);

        RemoteEndpointProbe.debugHttpProbeOverride = null;
        bool redirectTargetHit = false;
        late HttpServer targetServer;
        late HttpServer redirectorServer;
        await tester.runAsync(() async {
          targetServer = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
          targetServer.listen((HttpRequest req) {
            redirectTargetHit = true;
            req.response
              ..statusCode = 200
              ..write('{"data":[]}')
              ..close();
          });
          redirectorServer =
              await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
          redirectorServer.listen((HttpRequest req) {
            req.response.headers.set(
              HttpHeaders.locationHeader,
              'http://127.0.0.1:${targetServer.port}/v1/models',
            );
            req.response
              ..statusCode = 302
              ..close();
          });

          final bool redirectedOk =
              await RemoteEndpointProbe.probeRemoteModelEndpoint(
            'http://127.0.0.1:${redirectorServer.port}/v1',
            'sk-local-dev-token',
          );
          expect(redirectedOk, isFalse);
          expect(redirectTargetHit, isFalse);

          await redirectorServer.close(force: true);
          await targetServer.close(force: true);
        });

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(home: Scaffold(body: AddCloudModelDialog())),
          ),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('add_cloud_model_id_field')),
          'my-model',
        );
        await tester.enterText(
          find.byKey(const Key('add_cloud_model_endpoint_field')),
          'http://remote.example.com/v1',
        );
        await tester.pump();
        FilledButton submitBtn = tester.widget<FilledButton>(
          find.byKey(const Key('add_cloud_model_submit_button')),
        );
        expect(submitBtn.onPressed, isNull);

        await tester.enterText(
          find.byKey(const Key('add_cloud_model_endpoint_field')),
          'http://169.254.169.254/v1',
        );
        await tester.pump();
        submitBtn = tester.widget<FilledButton>(
          find.byKey(const Key('add_cloud_model_submit_button')),
        );
        expect(submitBtn.onPressed, isNull);

        await tester.enterText(
          find.byKey(const Key('add_cloud_model_endpoint_field')),
          'http://localhost:8080/v1',
        );
        await tester.pump();
        submitBtn = tester.widget<FilledButton>(
          find.byKey(const Key('add_cloud_model_submit_button')),
        );
        expect(submitBtn.onPressed, isNotNull);
      },
    );
  });

  group(
      '[P1-3], [P1-4], [P1-5] Switchback Convergence, Default Model & Scoped Stop',
      () {
    test(
      '[P1-3] Rapid Remote -> Local transition while Remote is in flight converges on Local, and cold-boot into Local applies FfiBackendConfig.local',
      () async {
        final _DelayedConfigureRustLibApi fakeRust =
            _DelayedConfigureRustLibApi()
              ..remoteInFlightGate = Completer<void>();
        RustLib.initMock(api: fakeRust);

        final RecordingConfigGateway gateway = _buildGateway(
          defaultBackend: 'local',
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
        await container.read(settingsProvider.notifier).initialLoad;
        container.read(backendServiceProvider);
        await FfiBackendService.waitPendingConfiguration();
        expect(fakeRust.applied.last, isA<FfiBackendConfig_Local>());

        fakeRust.applied.clear();
        unawaited(
          FfiBackendService.ensureBackendConfigured(
            const FfiBackendConfig.remote(
              url: 'https://api.openai.com/v1',
              authToken: 'sk-1',
            ),
          ),
        );
        final Future<void> localDone =
            FfiBackendService.ensureBackendConfigured(
          const FfiBackendConfig.local(modelDir: '/tmp/models'),
        );
        fakeRust.remoteInFlightGate!.complete();
        await localDone;
        expect(fakeRust.applied.last, isA<FfiBackendConfig_Local>());
      },
    );

    test(
      '[P1-4] & [P1-5] remoteDefaultModel flows end-to-end without local model slug leak; regenerate/editAndBranch preserve cloud:* override; stop(turn) scopes approval cancellation',
      () async {
        final _ScriptedHttpTransport transport = _ScriptedHttpTransport(
          onSse: (Uri uri, Map<String, String> headers, String? body) {
            if (uri.host.contains('anthropic')) {
              return Stream<String>.fromIterable(const <String>[
                'event: content_block_delta',
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Claude branch OK"}}',
                '',
                'event: message_stop',
                'data: {"type":"message_stop"}',
                '',
              ]);
            }
            return Stream<String>.fromIterable(const <String>[
              'data: {"id":"o1","choices":[{"delta":{"content":"Groq default model OK"},"finish_reason":"stop"}]}',
              '',
              'data: [DONE]',
            ]);
          },
        );
        final RemoteBackendService retainedRemote = RemoteBackendService(
          baseUrl: 'https://api.groq.com/openai/v1',
          bearerToken: 'gsk_live',
          transport: transport,
        );
        final KeystoreSecureTokenStorage vault = KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
        );
        final RecordingConfigGateway gateway = _buildGateway(
          remoteEndpoint: 'https://api.groq.com/openai/v1',
          defaultBackend: 'remote',
          remoteProvider: 'groq',
          remoteDefaultModel: 'llama-3.3-70b-versatile',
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
            modelManagerProvider.overrideWith(
              (_) => _ReadyLocalModelManagerNotifier(retainedRemote),
            ),
          ],
        );
        addTearDown(container.dispose);
        await container.read(settingsProvider.notifier).initialLoad;
        await container
            .read(settingsProvider.notifier)
            .setBearerToken('gsk_live');

        await container
            .read(unifiedTierCatalogueProvider.notifier)
            .addRemoteCatalogueModel(
              preset: CloudProviderPresetOption.anthropic,
              remoteModelId: 'claude-sonnet-4-5',
              endpointUrl: 'https://api.anthropic.com/v1',
              apiKey: 'sk-ant-regen-key',
            );

        container.read(backendServiceProvider);
        final Provider<Ref> refReader = Provider<Ref>((Ref r) => r);
        final ({String modelId, String reason}) binding =
            ChatTurnDispatchCoordinator.resolveModelBinding(
          ref: container.read(refReader),
          prompt: 'Test default remote model',
          attachments: const <AttachmentItem>[],
        );
        expect(binding.modelId, 'llama-3.3-70b-versatile');

        final String conv = await retainedRemote.createConversation('default');
        await retainedRemote
            .send(
              conv,
              const UserInput(
                text: 'Hello Groq',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .toList();
        final Map<String, dynamic> groqPayload =
            jsonDecode(transport.calls.last.body!) as Map<String, dynamic>;
        expect(groqPayload['model'], 'llama-3.3-70b-versatile');

        await retainedRemote
            .send(
              conv,
              const UserInput(
                text: 'Hello Claude',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                modelOverride: 'cloud:anthropic/claude-sonnet-4-5',
                inputProvenance: InputProvenance.typed,
              ).withClientMessageId('msg_claude_u1'),
            )
            .toList();
        await retainedRemote.regenerate(conv, '').toList();
        expect(
          transport.calls.last.uri.toString(),
          'https://api.anthropic.com/v1/messages',
        );
        expect(transport.calls.last.headers['x-api-key'], 'sk-ant-regen-key');

        await retainedRemote
            .editAndBranch(conv, '', 'Edited Claude prompt')
            .toList();
        expect(
          transport.calls.last.uri.toString(),
          'https://api.anthropic.com/v1/messages',
        );
        expect(transport.calls.last.headers['x-api-key'], 'sk-ant-regen-key');

        int toolStreamSeq = 0;
        final RemoteBackendService approvalSvc = RemoteBackendService(
          baseUrl: 'https://api.openai.com/v1',
          bearerToken: 'sk-1',
          requireToolApproval: true,
          cloudModelCredentialResolver: (_) async => (
            endpointUrl: 'https://api.openai.com/v1',
            apiKey: 'sk-1',
            providerWire: 'openai_compatible',
          ),
          transport: _ScriptedHttpTransport(
            onSse: (_, __, ___) {
              final int n = ++toolStreamSeq;
              if (n <= 2) {
                return Stream<String>.fromIterable(<String>[
                  'data: {"id":"t$n","choices":[{"delta":{"tool_calls":[{"index":0,"id":"approval_call_$n","type":"function","function":{"name":"write_file","arguments":"{\\"path\\":\\"f$n.txt\\",\\"content\\":\\"x\\"}"}}]},"finish_reason":"tool_calls"}]}',
                  '',
                  'data: [DONE]',
                ]);
              }
              return Stream<String>.fromIterable(const <String>[
                'data: {"id":"done","choices":[{"delta":{"content":"Approved Turn 2 complete"},"finish_reason":"stop"}]}',
                '',
                'data: [DONE]',
              ]);
            },
          ),
        );
        final String convA = await approvalSvc.createConversation('default');
        final String convB = await approvalSvc.createConversation('default');
        String? turnIdA;
        final Completer<String> approvalRequestedA = Completer<String>();
        final Completer<String> approvalRequestedB = Completer<String>();
        final List<TurnEvent> eventsB = <TurnEvent>[];

        final StreamSubscription<TurnEvent> subA = approvalSvc
            .send(
          convA,
          const UserInput(
            text: 'Mutate A',
            attachments: <AttachmentRef>[],
            lineComments: <LineCommentAnchor>[],
            modelOverride: 'cloud:openai/gpt-4o',
            inputProvenance: InputProvenance.typed,
          ),
        )
            .listen((TurnEvent ev) {
          if (ev is TurnStarted) turnIdA = ev.turnId;
          if (ev is ToolApprovalRequested && !approvalRequestedA.isCompleted) {
            approvalRequestedA.complete(ev.approvalId);
          }
        });

        final Completer<void> doneB = Completer<void>();
        final StreamSubscription<TurnEvent> subB = approvalSvc
            .send(
          convB,
          const UserInput(
            text: 'Mutate B',
            attachments: <AttachmentRef>[],
            lineComments: <LineCommentAnchor>[],
            modelOverride: 'cloud:openai/gpt-4o',
            inputProvenance: InputProvenance.typed,
          ),
        )
            .listen(
          (TurnEvent ev) {
            eventsB.add(ev);
            if (ev is ToolApprovalRequested &&
                !approvalRequestedB.isCompleted) {
              approvalRequestedB.complete(ev.approvalId);
            }
          },
          onDone: doneB.complete,
        );

        await approvalRequestedA.future;
        final String approvalIdB = await approvalRequestedB.future;

        await approvalSvc.stop(turnIdA!);
        await approvalSvc.respondToApproval(
          approvalIdB,
          ApprovalDecision.allowOnce,
        );
        await doneB.future;
        await subA.cancel();
        await subB.cancel();

        final ToolCallCompleted toolB =
            eventsB.whereType<ToolCallCompleted>().single;
        expect(toolB.resultPreview, isNot(contains('denied by user')));
      },
    );
  });
}
