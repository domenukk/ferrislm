import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/platform/web_adapter.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_service.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/slash_command_evaluator.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_catalogue_mapper.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_protocol.dart';
import 'package:ferrislm_app/src/core/services/worker_protocol_generated.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart' hide SlashCommandOutcome;
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../../support/opfs_worker_simulator.dart';
import '../../support/test_vault_delegate.dart';

void main() {
  group(
      'L66.6 & L67.6 WebGpuWorkerBackendService, Protocol & Verdict Gating Tests',
      () {
    test(
        'Test 1 (L67.6.4): setBackendMode and toggleRemoteBackend select WebGpuWorkerBackendService on Web without clamping to remote',
        () {
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport();
      const WebPlatformAdapter webAdapter = WebPlatformAdapter(
        detector: DefaultPlatformDetector(
          platformOverride: TargetPlatformType.web,
        ),
      );
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          webWorkerRpcTransportProvider.overrideWithValue(transport),
          settingsProvider.overrideWith(
            (ref) => SettingsNotifier(webAdapter: webAdapter),
          ),
        ],
      );
      addTearDown(container.dispose);

      container
          .read(settingsProvider.notifier)
          .setBackendMode(InferenceBackendMode.webGpuBrowser);
      expect(
        container.read(settingsProvider).backendMode,
        equals(InferenceBackendMode.webGpuBrowser),
      );
      expect(container.read(settingsProvider).isRemoteBackend, isFalse);
      expect(
        container.read(backendServiceProvider),
        isA<WebGpuWorkerBackendService>(),
      );

      container
          .read(settingsProvider.notifier)
          .setBackendMode(InferenceBackendMode.remoteServer);
      expect(
        container.read(settingsProvider).backendMode,
        equals(InferenceBackendMode.remoteServer),
      );
      expect(
        container.read(backendServiceProvider),
        isA<RemoteBackendService>(),
      );

      container.read(settingsProvider.notifier).toggleRemoteBackend(false);
      expect(
        container.read(settingsProvider).backendMode,
        equals(InferenceBackendMode.webGpuBrowser),
      );
      expect(container.read(settingsProvider).isRemoteBackend, isFalse);
    });

    test(
        'Test 2 (L67.6.1 & L67.6.3): WebGpuWorkerBackendService.downloadModel emits live downloading -> verifying -> ready and updates HfBrowserDownloadNotifier',
        () async {
      final Completer<void> finishStepGate = Completer<void>();
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest: (
          Map<String, dynamic> req,
          void Function(Map<String, dynamic>) emit,
        ) async {
          final WorkerRequestMessage request =
              WorkerRequestMessage.fromJson(req);
          if (request
              case WorkerRequestDownloadHfModel(
                :final int requestId,
                :final String repoId,
              )) {
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: const WorkerDownloadProgressPayload.downloading(
                  doneBytes: 2486000000,
                  totalBytes: 4972000000,
                  bytesPerS: 104857600.0,
                  etaSecs: 24,
                ),
              ).toJson(),
            );
            await finishStepGate.future;
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: const WorkerDownloadProgressPayload.verifying(
                  bytesDone: 4972000000,
                  bytesTotal: 4972000000,
                ),
              ).toJson(),
            );
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: WorkerDownloadProgressPayload.ready(
                  path: WebGpuWorkerBackendService.opfsModelPath(repoId),
                  bytesOnDisk: 4972000000,
                ),
              ).toJson(),
            );
          }
        },
      );

      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          webWorkerRpcTransportProvider.overrideWithValue(transport),
        ],
      );
      addTearDown(container.dispose);

      final WebGpuWorkerBackendService service = container.read(
        webGpuWorkerBackendServiceProvider,
      );
      expect(
        container.read(hfBrowserDownloadProvider).status,
        equals(HfBrowserDownloadStatus.idle),
      );

      final List<DownloadProgress> progressEvents = <DownloadProgress>[];
      final Future<void> streamDone =
          service.downloadModel('edge0-8b').forEach(progressEvents.add);

      await Future<void>.delayed(Duration.zero);

      expect(transport.sentRequests, hasLength(1));
      final Map<String, dynamic> sent = transport.sentRequests.single;
      expect(sent[kWorkerProtocolTypeKey], equals('download_hf_model'));
      expect(
        sent['repo_id'],
        equals(WebGpuWorkerBackendService.resolveHubRepo('edge0-8b')),
      );
      expect(sent['revision'], equals('main'));

      final HfBrowserDownloadState downloadingState = container.read(
        hfBrowserDownloadProvider,
      );
      expect(
        downloadingState.status,
        equals(HfBrowserDownloadStatus.downloading),
      );
      expect(downloadingState.doneBytes, equals(2486000000));
      expect(downloadingState.totalBytes, equals(4972000000));
      expect(downloadingState.bytesPerSec, equals(104857600.0));
      expect(downloadingState.etaSecs, equals(24));

      finishStepGate.complete();
      await streamDone;

      expect(progressEvents.length, equals(3));
      expect(progressEvents[0], isA<DownloadProgress_Downloading>());
      expect(progressEvents[1], isA<DownloadProgress_Verifying>());
      expect(progressEvents[2], isA<DownloadProgress_Ready>());

      final HfBrowserDownloadState verifiedState = container.read(
        hfBrowserDownloadProvider,
      );
      expect(
        verifiedState.status,
        equals(HfBrowserDownloadStatus.verifiedInOpfs),
      );
      expect(verifiedState.isVerifiedInOpfs, isTrue);
      expect(verifiedState.doneBytes, equals(4972000000));
      expect(verifiedState.totalBytes, equals(4972000000));
    });

    test(
        'Test 3 (L67.6.1): WebGpuWorkerBackendService.sendMessage sends snake_case initialize + generate requests and streams decoded tokens back',
        () async {
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest: (
          Map<String, dynamic> req,
          void Function(Map<String, dynamic>) emit,
        ) {
          final WorkerRequestMessage request =
              WorkerRequestMessage.fromJson(req);
          if (request is WorkerRequestInitialize) {
            emit(
              const WorkerResponseMessage.initResult(success: true).toJson(),
            );
          } else if (request
              case WorkerRequestGenerate(
                :final int requestId,
              )) {
            scheduleMicrotask(() {
              emit(
                WorkerResponseMessage.tokenChunk(
                  requestId: requestId,
                  text: 'ferrisLM ',
                  isReasoning: false,
                ).toJson(),
              );
              emit(
                WorkerResponseMessage.tokenChunk(
                  requestId: requestId,
                  text: 'WebGPU ',
                  isReasoning: false,
                ).toJson(),
              );
              emit(
                WorkerResponseMessage.tokenChunk(
                  requestId: requestId,
                  text: 'decode verified.',
                  isReasoning: false,
                ).toJson(),
              );
              emit(<String, dynamic>{
                kWorkerProtocolTypeKey: 'telemetry',
                'request_id': requestId,
                'tokens_per_second': 42.5,
                'ttft_ms': 12.0,
                'inter_token_latency_ms': 23.5,
              });
              emit(<String, dynamic>{
                kWorkerProtocolTypeKey: 'nerd_stats',
                'request_id': requestId,
                'prompt_tokens': 10,
                'completion_tokens': 3,
                'tokens_per_second': 42.5,
                'ttft_ms': 12.0,
              });
              emit(
                WorkerResponseMessage.finish(
                  requestId: requestId,
                  reason: 'stop',
                ).toJson(),
              );
            });
          }
        },
      );

      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: transport,
        defaultModelId: 'edge0-8b',
      );
      addTearDown(service.dispose);

      final List<TurnEvent> events =
          await service.sendMessage('Explain MoE routing on WebGPU').toList();

      expect(transport.sentRequests.length, greaterThanOrEqualTo(2));
      expect(
        transport.sentRequests[0][kWorkerProtocolTypeKey],
        equals('initialize'),
      );
      expect(transport.sentRequests[0]['model_name'],
          anyOf(equals('edge0-8b'), equals('Edge0/Edge0-8B-A1B-preview')));
      expect(
        transport.sentRequests[1][kWorkerProtocolTypeKey],
        equals('generate'),
      );

      final String decodedOutput =
          events.whereType<TextDelta>().map((TextDelta e) => e.text).join();
      expect(decodedOutput, equals('ferrisLM WebGPU decode verified.'));
      expect(events.whereType<TurnStatsSampled>(), isNotEmpty);
      expect(events.whereType<TurnCompleted>(), hasLength(1));
      final TurnCompleted completed = events.whereType<TurnCompleted>().single;
      expect(completed.completionTokens, equals(3));
      expect(completed.tokensPerSecond, closeTo(42.5, 0.01));
      expect(
        completed.peakRssBytes,
        equals(WebGpuGenerationStreamDecoder.defaultEstimatedPeakRssBytes),
      );
      expect(
        completed.peakVramBytes,
        equals(WebGpuGenerationStreamDecoder.defaultEstimatedPeakVramBytes),
      );
    });

    testWidgets(
      'Test 4: HfBrowserDownloadCard in ModelsScreen supports preset selection, download button click, live progress display, and Verified in OPFS badge',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1600);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final OpfsWorkerSimulator simulator =
            OpfsWorkerSimulator.scriptedDownload(
          completionDelay: const Duration(milliseconds: 60),
        );
        addTearDown(simulator.dispose);
        final InMemoryWorkerRpcTransport transport = simulator.buildTransport();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              webWorkerRpcTransportProvider.overrideWithValue(transport),
              backendServiceProvider.overrideWith(
                (ref) => ref.watch(webGpuWorkerBackendServiceProvider),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(child: HfBrowserDownloadCard()),
              ),
            ),
          ),
        );
        await tester.pump();

        // Custom repo controls start collapsed to keep the model browser clean.
        final Finder customToggle =
            find.byKey(const Key('hf_custom_repo_toggle'));
        expect(customToggle, findsOneWidget);
        await tester.ensureVisible(customToggle);
        await tester.tap(customToggle);
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('hf_repo_id_input')), findsOneWidget);
        expect(find.byKey(const Key('hf_token_input')), findsOneWidget);
        // One preset chip per WebGPU-compatible Rust-mirrored alias (excluding Apple-Silicon-only MLX).
        final List<KnownHubAlias> webGpuAliases = KnownHubAliases.all
            .where((KnownHubAlias a) => !a.repo.toLowerCase().contains('mlx'))
            .toList();
        expect(webGpuAliases.length, greaterThanOrEqualTo(2));
        for (final KnownHubAlias alias in webGpuAliases) {
          expect(
            find.byKey(HfBrowserDownloadCard.presetKey(alias)),
            findsOneWidget,
            reason: 'missing preset chip for ${alias.alias}',
          );
        }
        expect(
          find.byKey(const Key('hf_download_to_opfs_button')),
          findsOneWidget,
        );

        final KnownHubAlias secondAlias = webGpuAliases[1];
        await tester.tap(
          find.byKey(HfBrowserDownloadCard.presetKey(secondAlias)),
        );
        await tester.pump();

        final TextField repoField = tester.widget<TextField>(
          find.byKey(const Key('hf_repo_id_input')),
        );
        expect(repoField.controller?.text, equals(secondAlias.repo));

        await tester.tap(find.byKey(const Key('hf_download_to_opfs_button')));
        await tester.pump();

        expect(find.text('50%'), findsOneWidget);
        expect(find.textContaining('MB/s'), findsOneWidget);
        expect(find.textContaining('ETA:'), findsOneWidget);

        await tester.pump(const Duration(milliseconds: 100));
        await tester.pump();

        expect(find.byKey(const Key('hf_opfs_verified_badge')), findsOneWidget);
        expect(
          find.descendant(
            of: find.byKey(const Key('hf_opfs_verified_badge')),
            matching: find.text('Downloaded'),
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'Test 5 (L67.6.5): worker InsufficientLimits probe surfaces its reason and disables the download button in UI',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1600);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const String limitReason =
            'maxStorageBufferBindingSize 67108864 below requested 134217728';
        final InMemoryWorkerRpcTransport transport = OpfsWorkerSimulator(
          probeStatus: const WorkerCapabilityProbeStatus.insufficientLimits(
            reason: limitReason,
          ),
        ).buildTransport();
        final WebGpuWorkerBackendService restrictedService =
            WebGpuWorkerBackendService(transport: transport);
        addTearDown(restrictedService.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              webGpuWorkerBackendServiceProvider.overrideWithValue(
                restrictedService,
              ),
              backendServiceProvider.overrideWithValue(restrictedService),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(child: HfBrowserDownloadCard()),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // The screen's capability check probes the worker automatically; the
        // typed InsufficientLimits reply becomes a blocking verdict without a
        // manual probeCapabilities call.
        final Finder banner = find.byKey(
          const Key('hf_browser_verdict_banner'),
        );
        expect(banner, findsOneWidget);
        expect(
          transport.sentRequests.where(
            (Map<String, dynamic> req) =>
                req[kWorkerProtocolTypeKey] ==
                WorkerRequestWireType.probe.wireName,
          ),
          hasLength(1),
        );

        expect(
          find.descendant(
            of: banner,
            matching: find.text(
              BrowserModelVerdictStatus.insufficientAdapterLimits.displayTitle,
            ),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(of: banner, matching: find.text(limitReason)),
          findsOneWidget,
        );

        final FilledButton downloadButton = tester.widget<FilledButton>(
          find.byKey(const Key('hf_download_to_opfs_button')),
        );
        expect(downloadButton.onPressed, isNull);
        // Listing cached OPFS models and probing are read-only round-trips; no
        // download request may be issued while the verdict blocks downloads.
        expect(
          transport.sentRequests.map(
            (Map<String, dynamic> req) => req[kWorkerProtocolTypeKey],
          ),
          everyElement(
            isIn(<String>[
              WorkerRequestWireType.listCachedOpfsModels.wireName,
              WorkerRequestWireType.probe.wireName,
            ]),
          ),
        );
      },
    );

    test(
        'Test 6: ChatNotifier.loadConversation on WebGpuWorkerBackendService activates in-memory conversation without UnsupportedBackendOperation errorMessage',
        () async {
      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport();
      final WebGpuWorkerBackendService backend = WebGpuWorkerBackendService(
        transport: transport,
      );
      addTearDown(backend.dispose);

      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(backend),
        ],
      );
      addTearDown(container.dispose);

      // Read notifier and allow initial constructor microtasks to settle.
      final notifier = container.read(chatProvider.notifier);
      await Future<void>.delayed(const Duration(milliseconds: 20));

      final String convId = await backend.createConversation('default');
      await notifier.loadConversation(convId);

      final chatState = container.read(chatProvider);
      expect(chatState.conversationId, equals(convId));
      expect(chatState.conversationTitle, equals('New Chat'));
      expect(chatState.errorMessage, isNull);
    });

    test(
        'Test 7: WebGpuWorkerCatalogueMapper maps OPFS entries and KnownHubAliases with accurate weightBytes and sizeTag',
        () {
      final KnownHubAlias firstAlias = KnownHubAliases.all.first;
      final ModelCatalogueEntry cachedKnown =
          WebGpuWorkerCatalogueMapper.opfsEntryToCatalogue(
        WorkerOpfsCachedModelEntry(
          repoId: firstAlias.repo,
          verifiedFiles: 4,
          totalBytes: firstAlias.weightBytes,
        ),
        'opfs://models/${firstAlias.alias}',
      );
      expect(cachedKnown.id, equals(firstAlias.alias));
      expect(cachedKnown.hubRepo, equals(firstAlias.repo));
      expect(
        cachedKnown.appRamOverheadBytes,
        equals(BigInt.from(firstAlias.weightBytes)),
      );
      expect(cachedKnown.sizeTag, equals(firstAlias.sizeTag));
      expect(cachedKnown.installState, equals(ModelInstallState.ready));

      final ModelCatalogueEntry cachedCustom =
          WebGpuWorkerCatalogueMapper.opfsEntryToCatalogue(
        const WorkerOpfsCachedModelEntry(
          repoId: 'org/custom-3b-webgpu',
          verifiedFiles: 2,
          totalBytes: 1800000000,
        ),
        'opfs://models/custom-3b-webgpu',
      );
      expect(cachedCustom.id, equals('org/custom-3b-webgpu'));
      expect(cachedCustom.appRamOverheadBytes, equals(BigInt.from(1800000000)));
      expect(cachedCustom.sizeTag, equals(KnownHubAliases.sizeTag1BTo3B));

      final List<ModelCatalogueEntry> merged =
          WebGpuWorkerCatalogueMapper.mergeWithKnownAliases(
        <ModelCatalogueEntry>[cachedKnown, cachedCustom],
      );
      expect(merged.length, equals(KnownHubAliases.all.length + 1));
      final ModelCatalogueEntry notInstalledSecond = merged.firstWhere(
        (ModelCatalogueEntry e) => e.id == KnownHubAliases.all[1].alias,
      );
      expect(
        notInstalledSecond.installState,
        equals(ModelInstallState.notInstalled),
      );
      expect(
        notInstalledSecond.appRamOverheadBytes,
        equals(BigInt.from(KnownHubAliases.all[1].weightBytes)),
      );
      expect(
          notInstalledSecond.sizeTag, equals(KnownHubAliases.all[1].sizeTag));
    });

    test(
        'Test 8: WebGpuWorkerBackendService passes distinct per-conversation/fork/side/branch session_id on generate requests',
        () async {
      DynamicLibraryChatRuntimeService.instance
          .debugSimulateNoNativeLibraryForTesting();
      addTearDown(() {
        DynamicLibraryChatRuntimeService.instance.resetForTesting();
        RustMarkdownBridge.debugOverrideTerminalDispatchJson = null;
      });
      RustMarkdownBridge.debugOverrideTerminalDispatchJson = (String reqRaw) {
        final String trimmed = reqRaw.toLowerCase();
        if (trimmed.contains('"/fork"')) {
          return '{"kind":"forked","new_conversation_id":"stub_fork","source_conversation_id":"src","reused_prefix_tokens":0}';
        }
        if (trimmed.contains('"/side"')) {
          return '{"kind":"side_opened","child_conversation_id":"stub_side","parent_conversation_id":"src","reused_prefix_tokens":0}';
        }
        if (trimmed.contains('"/branch exp-kv"')) {
          return '{"kind":"branched","branch_id":"branch_exp-kv","branch_name":"exp-kv","reused_prefix_tokens":0}';
        }
        return null;
      };

      final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
        onRequest: (
          Map<String, dynamic> req,
          void Function(Map<String, dynamic>) emit,
        ) {
          final WorkerRequestMessage request =
              WorkerRequestMessage.fromJson(req);
          if (request is WorkerRequestInitialize) {
            emit(
              const WorkerResponseMessage.initResult(success: true).toJson(),
            );
          } else if (request case WorkerRequestGenerate(:final int requestId)) {
            scheduleMicrotask(() {
              emit(
                WorkerResponseMessage.tokenChunk(
                  requestId: requestId,
                  text: 'ok',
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
          }
        },
      );

      final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
        transport: transport,
        defaultModelId: 'edge0-8b',
        storage: <String, Object?>{},
      );
      addTearDown(service.dispose);

      const UserInput userTurn = UserInput(
        text: 'Hello WebGPU KV session',
        attachments: <AttachmentRef>[],
        lineComments: <LineCommentAnchor>[],
        inputProvenance: InputProvenance.typed,
      );

      final String parentConvId = await service.createConversation('default');
      await service.send(parentConvId, userTurn).drain<void>();

      final SlashOutcomeForked forked = await service.executeSlashCommand(
        parentConvId,
        '/fork',
      ) as SlashOutcomeForked;
      await service.send(forked.newConversationId, userTurn).drain<void>();

      final SlashOutcomeSideOpened side = await service.executeSlashCommand(
        parentConvId,
        '/side',
      ) as SlashOutcomeSideOpened;
      await service.send(side.childConversationId, userTurn).drain<void>();

      await service.executeSlashCommand(parentConvId, '/branch exp-kv');
      await service.send(parentConvId, userTurn).drain<void>();

      final List<String?> sentSessionIds = transport.sentRequests
          .where(
            (Map<String, dynamic> r) =>
                r[kWorkerProtocolTypeKey] ==
                WorkerRequestWireType.generate.wireName,
          )
          .map(
            (Map<String, dynamic> r) =>
                r[WebGpuWorkerProtocol.kWorkerSessionIdKey] as String?,
          )
          .toList();

      expect(sentSessionIds, hasLength(4));
      expect(sentSessionIds[0], equals(parentConvId));
      expect(sentSessionIds[1], equals(forked.newConversationId));
      expect(sentSessionIds[2], equals(side.childConversationId));
      expect(sentSessionIds[3], equals('$parentConvId#exp-kv'));
      expect(sentSessionIds.toSet(), hasLength(4));
    });

    test(
      'Test 9: WebGpuWorkerBackendService forwards configuredHfToken, configuredHubEndpoint, and downloadHuggingFaceModel(repoId, revision, hfToken) into worker RPC payloads',
      () async {
        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) {
            final Object? reqType = req[kWorkerProtocolTypeKey];
            final int reqId = (req['request_id'] as num?)?.toInt() ?? 0;
            if (reqType == 'search_hub_models') {
              scheduleMicrotask(() {
                emit(<String, dynamic>{
                  kWorkerProtocolTypeKey: 'hub_models_list',
                  'request_id': reqId,
                  'models': const <Object?>[],
                });
              });
              return;
            }
            if (reqType == WorkerRequestWireType.downloadHfModel.wireName) {
              final String repoId = req['repo_id'] as String? ?? '';
              scheduleMicrotask(() {
                emit(
                  WorkerResponseMessage.downloadProgress(
                    requestId: reqId,
                    repoId: repoId,
                    progress: WorkerDownloadProgressPayload.ready(
                      path: WebGpuWorkerBackendService.opfsModelPath(repoId),
                      bytesOnDisk: 2048,
                    ),
                  ).toJson(),
                );
              });
            }
          },
        );

        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
        );
        addTearDown(service.dispose);

        service.updateHubCredentials(
          endpoint: '  https://hf-mirror.com  ',
          hfToken: '  hf_configured_secret  ',
        );
        expect(service.configuredHubEndpoint, equals('https://hf-mirror.com'));
        expect(service.configuredHfToken, equals('hf_configured_secret'));
        expect(service.effectiveHubBaseUrl, equals('https://hf-mirror.com'));

        await service.searchHubModelsOnBackend(
          const HubSearchRequestDto(query: 'qwen', limit: 5),
        );
        await service.downloadModel('org/default-download').drain<void>();
        await service.downloadHuggingFaceModel(
          repoId: 'org/custom-rev-model',
          revision: 'v2-fp8',
          hfToken: 'hf_explicit_override',
        );

        expect(transport.sentRequests, hasLength(3));

        final Map<String, dynamic> searchReq = transport.sentRequests[0];
        expect(searchReq[kWorkerProtocolTypeKey], equals('search_hub_models'));
        expect(searchReq['hf_token'], equals('hf_configured_secret'));
        expect(searchReq['base_url'], equals('https://hf-mirror.com'));

        final Map<String, dynamic> defaultDownloadReq =
            transport.sentRequests[1];
        expect(
          defaultDownloadReq[kWorkerProtocolTypeKey],
          equals('download_hf_model'),
        );
        expect(defaultDownloadReq['repo_id'], equals('org/default-download'));
        expect(defaultDownloadReq['revision'], equals('main'));
        expect(defaultDownloadReq['hf_token'], equals('hf_configured_secret'));
        expect(
          defaultDownloadReq['base_url'],
          equals('https://hf-mirror.com'),
        );

        final Map<String, dynamic> explicitDownloadReq =
            transport.sentRequests[2];
        expect(
          explicitDownloadReq[kWorkerProtocolTypeKey],
          equals('download_hf_model'),
        );
        expect(explicitDownloadReq['repo_id'], equals('org/custom-rev-model'));
        expect(explicitDownloadReq['revision'], equals('v2-fp8'));
        expect(explicitDownloadReq['hf_token'], equals('hf_explicit_override'));
        expect(
          explicitDownloadReq['base_url'],
          equals('https://hf-mirror.com'),
        );

        // Switching to canonical official endpoint clears base_url override while preserving token.
        service.updateHubCredentials(
          endpoint: ConfigHubSectionDto.officialEndpoint,
          updateHfToken: false,
        );
        expect(service.effectiveHubBaseUrl, isNull);
        expect(service.configuredHfToken, equals('hf_configured_secret'));

        // Explicit constructor hubBaseUrl takes precedence over configuredHubEndpoint.
        final WebGpuWorkerBackendService pinnedService =
            WebGpuWorkerBackendService(
          transport: transport,
          hubBaseUrl: 'https://explicit-constructor.example',
        );
        addTearDown(pinnedService.dispose);
        pinnedService.updateHubCredentials(endpoint: 'https://hf-mirror.com');
        expect(
          pinnedService.effectiveHubBaseUrl,
          equals('https://explicit-constructor.example'),
        );
      },
    );

    test(
      'Test 10: backendServiceProvider hydrates WebGpuWorkerBackendService Hub credentials from SecureTokenStorage on startup',
      () async {
        final KeystoreSecureTokenStorage storage = KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
          testVaultDelegate: InMemoryTestVaultDelegate(),
        );
        await storage.writeHfMirrorUrl('https://mirror.startup.example');
        await storage.writeHfBearerToken('hf_startup_vault_token');
        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway(tokenStorage: storage);
        addTearDown(gateway.dispose);
        final InMemoryWorkerRpcTransport transport =
            InMemoryWorkerRpcTransport();
        const WebPlatformAdapter webAdapter = WebPlatformAdapter(
          detector: DefaultPlatformDetector(
            platformOverride: TargetPlatformType.web,
          ),
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            webWorkerRpcTransportProvider.overrideWithValue(transport),
            secureTokenStorageProvider.overrideWithValue(storage),
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.web,
              ),
            ),
            settingsProvider.overrideWith(
              (ref) => SettingsNotifier(webAdapter: webAdapter),
            ),
          ],
        );
        addTearDown(container.dispose);

        final WebGpuWorkerBackendService service = container
            .read(backendServiceProvider) as WebGpuWorkerBackendService;
        await service.ensureHubCredentialsHydrated();

        expect(
          service.configuredHubEndpoint,
          equals('https://mirror.startup.example'),
        );
        expect(
          service.configuredHfToken,
          equals('hf_startup_vault_token'),
        );
      },
    );
  });
}
