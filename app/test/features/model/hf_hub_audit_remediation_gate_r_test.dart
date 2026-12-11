import 'dart:async';

import 'package:ferrislm_app/src/core/platform/platform_detector.dart';
import 'package:ferrislm_app/src/core/platform/web_adapter.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_hub_client.dart';
import 'package:ferrislm_app/src/core/services/worker_protocol_generated.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/hub_explorer_panel.dart';
import 'package:ferrislm_app/src/features/model/providers/hf_browser_download_notifier.dart'
    show HfRepoDownloadEntry;
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart' show ModelStatus;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';
import '../../support/test_vault_delegate.dart';

final class _GatedReadTokenStorage extends KeystoreSecureTokenStorage {
  final Completer<void> readGate;

  _GatedReadTokenStorage({
    required this.readGate,
    required super.testVaultDelegate,
  }) : super(forceVolatileTestMode: true);

  @override
  Future<String?> readHfMirrorUrl() async {
    await readGate.future;
    return super.readHfMirrorUrl();
  }

  @override
  Future<String?> readHfBearerToken() async {
    await readGate.future;
    return super.readHfBearerToken();
  }
}

final class _ListenerCountingTransport implements WebWorkerRpcTransport {
  int activeListeners = 0;
  final List<Map<String, dynamic>> sentRequests = <Map<String, dynamic>>[];
  late final StreamController<Map<String, dynamic>> _controller =
      StreamController<Map<String, dynamic>>.broadcast(
    onListen: () => activeListeners++,
    onCancel: () => activeListeners--,
  );

  @override
  Stream<Map<String, dynamic>> get responses => _controller.stream;

  @override
  Future<void> sendRequestJson(Map<String, dynamic> req) async {
    sentRequests.add(Map<String, dynamic>.from(req));
  }

  void emit(Map<String, dynamic> msg) {
    _controller.add(msg);
  }

  @override
  void dispose() {
    unawaited(_controller.close());
  }
}

final class _FailingHubSearchBackend extends MockBackendService {
  int searchCalls = 0;

  _FailingHubSearchBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Future<List<HubModelSummaryDto>> searchHubModels(
    HubSearchRequestDto request,
  ) async {
    searchCalls++;
    recordedHubSearchRequests.add(request);
    throw StateError('Simulated offline mirror error');
  }
}

final class _ControllableDownloadBackend extends MockBackendService {
  final Map<String, StreamController<DownloadProgress>> controllers =
      <String, StreamController<DownloadProgress>>{};

  _ControllableDownloadBackend({super.catalogue})
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
        );

  @override
  Stream<DownloadProgress> downloadModel(String id) {
    final StreamController<DownloadProgress> ctrl =
        StreamController<DownloadProgress>();
    controllers[id] = ctrl;
    return ctrl.stream;
  }

  @override
  Future<bool> cancelDownload(String id) async {
    final StreamController<DownloadProgress>? ctrl = controllers.remove(id);
    if (ctrl != null && !ctrl.isClosed) {
      await ctrl.close();
    }
    return true;
  }
}

HubModelSummaryDto _sampleHubModel({
  String repoId = 'org/sample-4b',
  String modelName = 'sample-4b',
  int diskBytes = 2000000000,
}) =>
    HubModelSummaryDto(
      repoId: repoId,
      author: repoId.split('/').first,
      modelName: modelName,
      downloads: 5000,
      likes: 120,
      trendingScore: 45.0,
      formattedParams: '4.0B',
      estimatedDiskBytes: diskBytes,
      isPinnedOfficial: false,
    );

void main() {
  group('Gate R [#9]: HubModelDownloadSnapshot progress resolution & clamping',
      () {
    test(
      'stale paused localItem.progress does not shadow active browserDownloadEntry, caps in-flight percent at 99%, and omits 0% when doneBytes == 0',
      () {
        const String repoId = 'org/web-progress-4b';
        final ModelItem pausedLocal = ModelItem(
          id: repoId,
          name: 'web-progress-4b',
          description: 'Paused download',
          sizeBytes: 1000,
          status: ModelStatus.downloading,
          installState: ModelInstallState.notInstalled,
          hubRepo: repoId,
          progress: DownloadProgress.downloading(
            doneBytes: BigInt.from(100),
            totalBytes: BigInt.from(1000),
            bytesPerS: 0.0,
          ),
          capabilities: const ModelModalityCapabilities(
            supportsVision: false,
            supportsAudio: false,
            supportsThinking: true,
            supportsTools: true,
          ),
        );
        expect(pausedLocal.isDownloadPaused, isTrue);
        expect(pausedLocal.isDownloading, isFalse);

        // 1. Paused localItem must NOT shadow active browserEntry (50%).
        final HubModelDownloadSnapshot resolved =
            HubModelDownloadSnapshot.resolve(
          repoId: repoId,
          localItem: pausedLocal,
          browserEntry: const HfRepoDownloadEntry(
            repoId: repoId,
            status: HfBrowserDownloadStatus.downloading,
            doneBytes: 500,
            totalBytes: 1000,
            bytesPerSec: 1024.0 * 1024.0,
          ),
        );
        expect(resolved.percentLabel, equals('50%'));
        expect(resolved.determinateValue, closeTo(0.5, 0.001));

        // 2. In-flight 999 / 1000 caps at 99% (never 100% before completion).
        final HubModelDownloadSnapshot nearComplete =
            HubModelDownloadSnapshot.resolve(
          repoId: repoId,
          localProgress: DownloadProgress.downloading(
            doneBytes: BigInt.from(999),
            totalBytes: BigInt.from(1000),
            bytesPerS: 1024.0,
          ),
          browserEntry: null,
        );
        expect(nearComplete.percentLabel, equals('99%'));

        // 3. doneBytes == 0 omits '0%' and leaves determinateValue null.
        final HubModelDownloadSnapshot zeroBytes =
            HubModelDownloadSnapshot.resolve(
          repoId: repoId,
          localProgress: DownloadProgress.downloading(
            doneBytes: BigInt.zero,
            totalBytes: BigInt.from(1000),
            bytesPerS: 0.0,
          ),
          browserEntry: null,
        );
        expect(zeroBytes.percentLabel, isNull);
        expect(zeroBytes.determinateValue, isNull);
      },
    );
  });

  group('Gate R [#10]: Canceling synthetic non-catalog download removes item',
      () {
    test(
      'cancelDownload drops synthetic non-catalog ModelItem instead of leaving ModelStatus.failed',
      () async {
        final _ControllableDownloadBackend backend =
            _ControllableDownloadBackend(
          catalogue: const <ModelCatalogueEntry>[],
        );
        final ModelManagerNotifier notifier = ModelManagerNotifier(backend);
        addTearDown(notifier.dispose);
        await Future<void>.delayed(Duration.zero);

        const String syntheticRepo = 'custom-org/non-catalog-4b';
        notifier.downloadModel(syntheticRepo);
        expect(
          notifier.state.models.any((ModelItem m) => m.id == syntheticRepo),
          isTrue,
        );

        await notifier.cancelDownload(syntheticRepo);
        expect(
          notifier.state.models.any((ModelItem m) => m.id == syntheticRepo),
          isFalse,
          reason:
              'Synthetic non-catalog ModelItem must not linger as stuck failed entry after cancel',
        );
      },
    );
  });

  group(
      'Gate R [#11, #12, #13]: Web sheet guard, direct repo card, layout & reactivity',
      () {
    test(
      'HubDirectRepoDownloadCard.looksLikeRepoId accepts canonical repo[:tag] and rejects dot traversal & invalid characters',
      () {
        expect(
          HubDirectRepoDownloadCard.looksLikeRepoId('Qwen/Qwen3-4B-Instruct'),
          isTrue,
        );
        expect(
          HubDirectRepoDownloadCard.looksLikeRepoId('org/model_v1.0:Q4_K_M'),
          isTrue,
        );
        expect(HubDirectRepoDownloadCard.looksLikeRepoId('./repo'), isFalse);
        expect(HubDirectRepoDownloadCard.looksLikeRepoId('../repo'), isFalse);
        expect(HubDirectRepoDownloadCard.looksLikeRepoId('owner/.'), isFalse);
        expect(HubDirectRepoDownloadCard.looksLikeRepoId('owner/..'), isFalse);
        expect(
          HubDirectRepoDownloadCard.looksLikeRepoId('owner/repo:.'),
          isFalse,
        );
        expect(
          HubDirectRepoDownloadCard.looksLikeRepoId('owner/repo:..'),
          isFalse,
        );
        expect(
          HubDirectRepoDownloadCard.looksLikeRepoId('a/b/c'),
          isFalse,
        );
        expect(
          HubDirectRepoDownloadCard.looksLikeRepoId('owner/repo?foo=bar'),
          isFalse,
        );
        expect(
          HubDirectRepoDownloadCard.looksLikeRepoId('owner/repo with space'),
          isFalse,
        );
      },
    );

    testWidgets(
      '[#11] ModelInfoSheet.showForHubModel respects browserDownloadEntry verified/downloading states and disables action button',
      (WidgetTester tester) async {
        final HubModelSummaryDto item = _sampleHubModel(
          repoId: 'org/web-cached-4b',
          modelName: 'web-cached-4b',
        );
        int actionClicks = 0;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext context) => ElevatedButton(
                    onPressed: () => ModelInfoSheet.showForHubModel(
                      context,
                      item: item,
                      browserDownloadEntry: const HfRepoDownloadEntry(
                        repoId: 'org/web-cached-4b',
                        status: HfBrowserDownloadStatus.verifiedInOpfs,
                        doneBytes: 1000,
                        totalBytes: 1000,
                      ),
                      onActionPressed: () => actionClicks++,
                    ),
                    child: const Text('Open Verified'),
                  ),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.text('Open Verified'));
        await tester.pumpAndSettle();

        final ButtonStyleButton actionBtn = tester.widget<ButtonStyleButton>(
          find.byKey(ModelInfoSheet.actionButtonKey),
        );
        expect(actionBtn.onPressed, isNull);
        expect(find.text('Installed'), findsOneWidget);
        expect(actionClicks, equals(0));
      },
    );

    testWidgets(
      '[#12] HubExplorerPanel shows error banner alongside HubDirectRepoDownloadCard and card displays progress/cancel/ellipsis',
      (WidgetTester tester) async {
        final _FailingHubSearchBackend backend = _FailingHubSearchBackend();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: HubExplorerPanel(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Typing immediately reveals clear button BEFORE debounce fires (#13).
        await tester.enterText(
          find.byKey(const Key('hub_explorer_search_field')),
          'custom-org/failing-search-4b',
        );
        await tester.pump();
        expect(
          find.byKey(const Key('hub_explorer_search_clear')),
          findsOneWidget,
        );

        // Wait for debounce to execute search -> both direct repo card AND error banner render (#12).
        await tester.pump(const Duration(milliseconds: 300));
        await tester.pumpAndSettle();
        expect(find.byKey(HubDirectRepoDownloadCard.cardKey), findsOneWidget);
        expect(find.byKey(const Key('hub_explorer_error')), findsOneWidget);

        // Bumping hubCredentialsVersionProvider re-runs search (#13).
        final int searchesBefore = backend.searchCalls;
        final ProviderContainer container = ProviderScope.containerOf(
          tester.element(find.byType(HubExplorerPanel)),
        );
        container.read(hubCredentialsVersionProvider.notifier).state++;
        await tester.pumpAndSettle();
        expect(backend.searchCalls, greaterThan(searchesBefore));

        // Direct repo card progress/cancel/ellipsis rendering.
        bool cancelled = false;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 340.0,
                child: HubDirectRepoDownloadCard(
                  repoId: 'very-long-organization-name/very-long-model-repo-id',
                  browserDownloadEntry: const HfRepoDownloadEntry(
                    repoId:
                        'very-long-organization-name/very-long-model-repo-id',
                    status: HfBrowserDownloadStatus.downloading,
                    doneBytes: 250,
                    totalBytes: 1000,
                    bytesPerSec: 1024.0 * 1024.0,
                  ),
                  onDownload: () {},
                  onCancelDownload: () => cancelled = true,
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        expect(
          find.byKey(HubDirectRepoDownloadCard.progressPercentKey),
          findsOneWidget,
        );
        expect(find.text('25%'), findsOneWidget);
        final Text titleText = tester.widget<Text>(
          find.text('very-long-organization-name/very-long-model-repo-id'),
        );
        expect(titleText.maxLines, equals(1));
        expect(titleText.overflow, equals(TextOverflow.ellipsis));

        await tester.tap(find.byKey(HubDirectRepoDownloadCard.cancelButtonKey));
        await tester.pump();
        expect(cancelled, isTrue);
      },
    );

    testWidgets(
      '[#13] HubModelCard sets progress semantics, 40px minWidth readout, and stacks actions at 400px when downloading or storage-insufficient',
      (WidgetTester tester) async {
        final HubModelSummaryDto item = _sampleHubModel();
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 400.0,
                child: HubModelCard(
                  item: item,
                  browserDownloadEntry: HfRepoDownloadEntry(
                    repoId: item.repoId,
                    status: HfBrowserDownloadStatus.downloading,
                    doneBytes: 400,
                    totalBytes: 1000,
                    bytesPerSec: 2048.0,
                  ),
                  onActionPressed: () {},
                  onCancelDownload: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        final CircularProgressIndicator ring =
            tester.widget<CircularProgressIndicator>(
          find.byKey(Key('hub_model_progress_ring_${item.repoId}')),
        );
        expect(ring.semanticsLabel, isNotNull);
        expect(ring.semanticsValue, equals('40%'));

        // At 400px while downloading, info button sits below identityContent (stacked).
        final Offset tapTopLeft = tester.getTopLeft(
          find.byKey(Key('hub_model_card_tap_${item.repoId}')),
        );
        final Offset infoTopLeft = tester.getTopLeft(
          find.byKey(Key('hub_model_info_button_${item.repoId}')),
        );
        expect(infoTopLeft.dy, greaterThan(tapTopLeft.dy));

        // At 400px with insufficient storageFit, actions also stack cleanly.
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 400.0,
                child: HubModelCard(
                  item: item,
                  storageFit: const ModelStorageFit(
                    status: ModelStorageFitStatus.insufficientExceedsQuota,
                    modelBytes: 2000000000,
                    requiredBytes: 2100000000,
                    availableBytes: 500000000,
                    shortfallBytes: 1600000000,
                    reclaimableBytes: 0,
                    totalQuotaBytes: 1000000000,
                    pruneCandidates: <ModelItem>[],
                    suggestedPruneIds: <String>{},
                  ),
                  onActionPressed: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        final Offset stackedTap = tester.getTopLeft(
          find.byKey(Key('hub_model_card_tap_${item.repoId}')),
        );
        final Offset stackedInfo = tester.getTopLeft(
          find.byKey(Key('hub_model_info_button_${item.repoId}')),
        );
        expect(stackedInfo.dy, greaterThan(stackedTap.dy));
      },
    );
  });

  group(
      'Gate R [#16, #17, #20]: WebGPU Hub hydration, download completion & Hub client',
      () {
    test(
      '[#16] Independent endpoint/token revisions preserve savedHfToken when [hub].endpoint updates during hydration, prefer gateway endpoint, and gate cold-start Hub RPCs',
      () async {
        final Completer<void> vaultReadGate = Completer<void>();
        final InMemoryTestVaultDelegate vaultDelegate =
            InMemoryTestVaultDelegate();
        final _GatedReadTokenStorage gatedVault = _GatedReadTokenStorage(
          readGate: vaultReadGate,
          testVaultDelegate: vaultDelegate,
        );
        await gatedVault.writeHfMirrorUrl('https://stale-saved-mirror.example');
        await gatedVault.writeHfBearerToken('hf_preserved_secret_token');

        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway(tokenStorage: gatedVault);
        addTearDown(gateway.dispose);
        await gateway.applyPatch(
          SettingsHubPatch.hubSettings(
            endpoint: 'https://authoritative-gateway.example',
            maxParallelFiles: 4,
          ),
        );

        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) {
            if (req['type'] == 'search_hub_models') {
              final int reqId = (req['request_id'] as num?)?.toInt() ?? 0;
              scheduleMicrotask(() {
                emit(<String, dynamic>{
                  'type': 'hub_models_list',
                  'request_id': reqId,
                  'models': const <Object?>[],
                });
              });
            }
          },
        );
        const WebPlatformAdapter webAdapter = WebPlatformAdapter(
          detector: DefaultPlatformDetector(
            platformOverride: TargetPlatformType.web,
          ),
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            webWorkerRpcTransportProvider.overrideWithValue(transport),
            secureTokenStorageProvider.overrideWithValue(gatedVault),
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            platformDetectorProvider.overrideWithValue(
              const DefaultPlatformDetector(
                platformOverride: TargetPlatformType.web,
              ),
            ),
            settingsProvider.overrideWith(
              (Ref ref) => SettingsNotifier(webAdapter: webAdapter),
            ),
          ],
        );
        addTearDown(container.dispose);

        final WebGpuWorkerBackendService service = container
            .read(backendServiceProvider) as WebGpuWorkerBackendService;

        // Cold-start search issued BEFORE hydration completes must wait!
        final Future<List<HubModelSummaryDto>> coldSearch =
            service.searchHubModelsOnBackend(
          const HubSearchRequestDto(query: 'qwen', limit: 5),
        );
        await Future<void>.delayed(Duration.zero);
        expect(transport.sentRequests, isEmpty);

        // Simulate [hub].endpoint arriving while hydration is in-flight.
        service.updateHubCredentials(
          endpoint: 'https://authoritative-gateway.example',
          updateHfToken: false,
        );
        expect(service.hubEndpointRevision, equals(1));
        expect(service.hubTokenRevision, equals(0));

        // Release vault read -> hydration must NOT discard savedHfToken!
        vaultReadGate.complete();
        await coldSearch;

        expect(
          service.configuredHubEndpoint,
          equals('https://authoritative-gateway.example'),
        );
        expect(
          service.configuredHfToken,
          equals('hf_preserved_secret_token'),
        );
        expect(transport.sentRequests, hasLength(1));
        expect(
          transport.sentRequests.single['base_url'],
          equals('https://authoritative-gateway.example'),
        );
        expect(
          transport.sentRequests.single['hf_token'],
          equals('hf_preserved_secret_token'),
        );
      },
    );

    test(
      '[#17] downloadHuggingFaceModel throws StateError if stream terminates before DownloadProgress_Ready',
      () async {
        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (
            Map<String, dynamic> req,
            void Function(Map<String, dynamic>) emit,
          ) {
            if (req['type'] == 'download_hf_model') {
              final int reqId = (req['request_id'] as num?)?.toInt() ?? 0;
              final String repoId = req['repo_id'] as String? ?? '';
              scheduleMicrotask(() {
                emit(
                  WorkerResponseMessage.downloadProgress(
                    requestId: reqId,
                    repoId: repoId,
                    progress: const WorkerDownloadProgressPayload.downloading(
                      doneBytes: 1024,
                      totalBytes: 4096,
                      bytesPerS: 1024.0,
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

        final Future<void> downloadFuture = service.downloadHuggingFaceModel(
          repoId: 'org/aborted-model',
        );
        await Future<void>.delayed(const Duration(milliseconds: 10));
        await service.cancelDownload('org/aborted-model');

        await expectLater(
          downloadFuture,
          throwsA(
            isA<StateError>().having(
              (StateError e) => e.message,
              'message',
              contains('terminated before verification completed'),
            ),
          ),
        );
      },
    );

    test(
      '[#20] WebGpuWorkerHubClient cancels broadcast listener on timeout and normalizes official HF URLs to null',
      () async {
        final _ListenerCountingTransport transport =
            _ListenerCountingTransport();
        addTearDown(transport.dispose);

        expect(transport.activeListeners, equals(0));
        await expectLater(
          WebGpuWorkerHubClient.fetchCards(
            transport: transport,
            requestId: 42,
            sizeBucket: 'all',
            sort: 'optimal',
            limit: 10,
            compatibleOnly: true,
            includePinned: true,
            baseUrl: 'https://www.huggingface.co/',
            timeout: const Duration(milliseconds: 25),
          ),
          throwsA(isA<TimeoutException>()),
        );
        expect(
          transport.activeListeners,
          equals(0),
          reason:
              'Timed-out Hub search must cancel its transport.responses subscription in finally',
        );
        expect(transport.sentRequests, hasLength(1));
        expect(
          transport.sentRequests.single.containsKey('base_url'),
          isFalse,
          reason:
              'Official https://www.huggingface.co/ must normalize to null so Rust fan-out runs',
        );

        expect(
          WebGpuWorkerHubClient.normalizeHubBaseUrl('https://huggingface.co'),
          isNull,
        );
        expect(
          WebGpuWorkerHubClient.normalizeHubBaseUrl('https://huggingface.co/'),
          isNull,
        );
        expect(
          WebGpuWorkerHubClient.normalizeHubBaseUrl(
            'https://www.huggingface.co/',
          ),
          isNull,
        );
        expect(
          WebGpuWorkerHubClient.normalizeHubBaseUrl('https://hf-mirror.com/'),
          equals('https://hf-mirror.com'),
        );
      },
    );
  });
}
