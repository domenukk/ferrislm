import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_hub_client.dart';
import 'package:ferrislm_app/src/features/model/models/model_item.dart';
import 'package:ferrislm_app/src/features/model/presentation/download_progress_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/model/providers/model_manager_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

import '../../support/opfs_worker_simulator.dart';

/// Byte size the simulated worker reports for the downloaded repository.
const int _simulatedRepoBytes = 4972000000;

/// Simulated 64 GiB browser storage quota reported by [WebGpuWorkerBackendService].
const int _testQuotaBytes = 64 * 1024 * 1024 * 1024;

/// Custom repository identifier typed into Hub search to test direct-repo gating.
const String _customDirectRepoId = 'custom-org/blocked-webgpu-model';

Iterable<Map<String, dynamic>> _downloadRequests(
  InMemoryWorkerRpcTransport transport,
) =>
    transport.sentRequests.where(
      (Map<String, dynamic> req) =>
          req[kWorkerProtocolTypeKey] ==
          WorkerRequestWireType.downloadHfModel.wireName,
    );

List<Map<String, Object?>> _buildHubCatalogWireCards(
  Iterable<KnownHubAlias> aliases,
) =>
    aliases
        .map<Map<String, Object?>>(
          (KnownHubAlias alias) => <String, Object?>{
            'repo_id': alias.repo,
            'model_name': alias.alias,
            'author':
                alias.repo.contains('/') ? alias.repo.split('/').first : '',
            'formatted_params': alias.alias,
            'estimated_disk_bytes': alias.weightBytes,
            'is_compatible': true,
            'compatibility_label': 'WebGPU Ready',
            'tags': const <String>[],
          },
        )
        .toList(growable: false);

InMemoryWorkerRpcTransport _buildTransportWithHubCatalog(
  OpfsWorkerSimulator simulator,
  List<KnownHubAlias> hubAliases,
) {
  final List<Map<String, Object?>> wireCards =
      _buildHubCatalogWireCards(hubAliases);
  return InMemoryWorkerRpcTransport(
    onRequest: (
      Map<String, dynamic> req,
      void Function(Map<String, dynamic>) emit,
    ) async {
      final Object? wireType = req[WebGpuWorkerStoreCodec.wireKeyType];
      if (wireType == WebGpuWorkerHubClient.rpcSearchHubModels) {
        final Object? rawQuery = req['query'];
        final String query =
            rawQuery is String ? rawQuery.trim().toLowerCase() : '';
        final List<Map<String, Object?>> matching = query.isEmpty
            ? wireCards
            : wireCards
                .where(
                  (Map<String, Object?> card) =>
                      (card['repo_id'] as String)
                          .toLowerCase()
                          .contains(query) ||
                      (card['model_name'] as String)
                          .toLowerCase()
                          .contains(query),
                )
                .toList(growable: false);
        emit(<String, dynamic>{
          WebGpuWorkerStoreCodec.wireKeyType:
              WebGpuWorkerStoreCodec.respHubModelsList,
          WebGpuWorkerStoreCodec.wireKeyRequestId:
              req[WebGpuWorkerStoreCodec.wireKeyRequestId],
          'models': matching,
        });
        return;
      }
      await simulator.handle(req, emit);
    },
  );
}

Widget _buildScreen(InMemoryWorkerRpcTransport transport) => ProviderScope(
      overrides: <Override>[
        webWorkerRpcTransportProvider.overrideWithValue(transport),
        backendServiceProvider.overrideWith(
          (ref) => ref.watch(webGpuWorkerBackendServiceProvider),
        ),
        modelManagerProvider.overrideWith(
          (ref) => ModelManagerNotifier(ref.watch(backendServiceProvider)),
        ),
      ],
      child: const MaterialApp(home: ModelManagerScreen()),
    );

void main() {
  group('L67.6.3: Browser downloads flow through BackendService.downloadModel',
      () {
    final KnownHubAlias target = KnownHubAliases.all.first;
    final KnownHubAlias? oversizedAlias =
        KnownHubAliases.all.cast<KnownHubAlias?>().firstWhere(
              (KnownHubAlias? a) =>
                  a != null &&
                  ModelStorageFit.requiredWithHeadroom(a.weightBytes) >
                      _testQuotaBytes,
              orElse: () => null,
            );
    final List<KnownHubAlias> hubAliases = <KnownHubAlias>[
      target,
      if (oversizedAlias != null && oversizedAlias.repo != target.repo)
        oversizedAlias,
    ];

    testWidgets(
      'browser download renders in the existing model-manager UI and reaches ready',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 2600);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final Completer<void> step1Gate = Completer<void>();
        final Completer<void> step2Gate = Completer<void>();
        late final OpfsWorkerSimulator simulator;
        simulator = OpfsWorkerSimulator(
          repoBytes: _simulatedRepoBytes,
          onDownload: (
            int requestId,
            String repoId,
            void Function(Map<String, dynamic>) emit,
          ) async {
            // Yield so the stream listener is set up.
            await Future<void>.delayed(Duration.zero);
            // Intermediate per-sibling Ready (e.g. chat_template.jinja) must NOT prematurely close the stream.
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: WorkerDownloadProgressPayload.ready(
                  path: '${repoId.replaceAll('/', '__')}__chat_template.jinja',
                  bytesOnDisk: 7756,
                ),
              ).toJson(),
            );
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: const WorkerDownloadProgressPayload.downloading(
                  doneBytes: _simulatedRepoBytes ~/ 2,
                  totalBytes: _simulatedRepoBytes,
                  bytesPerS: 52428800.0,
                  etaSecs: 47,
                ),
              ).toJson(),
            );
            await step1Gate.future;
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: const WorkerDownloadProgressPayload.verifying(
                  bytesDone: _simulatedRepoBytes,
                  bytesTotal: _simulatedRepoBytes,
                ),
              ).toJson(),
            );
            await step2Gate.future;
            simulator.cached.add(repoId);
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: WorkerDownloadProgressPayload.ready(
                  path: WebGpuWorkerBackendService.opfsModelPath(repoId),
                  bytesOnDisk: _simulatedRepoBytes,
                ),
              ).toJson(),
            );
          },
        );
        final InMemoryWorkerRpcTransport transport =
            _buildTransportWithHubCatalog(simulator, hubAliases);

        await tester.pumpWidget(_buildScreen(transport));
        await tester.pumpAndSettle();

        // 1. Track L210: My models starts clean on Web with the empty state card
        //    and Browse Hugging Face CTA instead of inline downloadable clutter.
        expect(
          find.byKey(const Key('model_manager_empty_installed_card')),
          findsOneWidget,
        );
        expect(find.textContaining('Downloaded'), findsNothing);
        expect(find.byType(DownloadProgressCard), findsNothing);
        expect(find.text(StringConstants.deleteModelButton), findsNothing);

        // 2. Open Browse Hugging Face -> fitting models expose Download; oversized show Too large.
        await tester.tap(
          find.byKey(const Key('model_manager_empty_browse_hf_button')),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('model_manager_hub_explorer_panel')),
          findsOneWidget,
        );
        expect(
          find.byKey(Key('hub_model_download_${target.repo}')),
          findsOneWidget,
        );
        if (oversizedAlias != null) {
          expect(find.text('Too large'), findsAtLeastNWidgets(1));
        }

        // 3. Tap Download in HubExplorerPanel -> triggers BackendService.downloadModel.
        await tester.tap(find.byKey(Key('hub_model_download_${target.repo}')));
        await tester.pump(const Duration(milliseconds: 10));

        final List<Map<String, dynamic>> downloads = _downloadRequests(
          transport,
        ).toList(growable: false);
        expect(downloads, hasLength(1));
        expect(downloads.single['repo_id'], equals(target.repo));

        // Switch back to My models to inspect live DownloadProgressCard.
        await tester.tap(find.byKey(const Key('model_manager_tab_installed')));
        await tester.pump(const Duration(milliseconds: 10));

        final Finder progressCardFinder = find.byType(DownloadProgressCard);
        expect(progressCardFinder, findsOneWidget);
        expect(
          find.descendant(
            of: progressCardFinder,
            matching: find.textContaining('50.0 MB/s'),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: progressCardFinder,
            matching: find.text('47s remaining'),
          ),
          findsOneWidget,
        );
        expect(find.byType(CircularProgressIndicator), findsOneWidget);

        // 4. Progress to verifying.
        step1Gate.complete();
        await tester.pump(const Duration(milliseconds: 10));
        expect(find.byType(DownloadProgressCard), findsOneWidget);

        // 5. Progress to ready.
        step2Gate.complete();
        await tester.pumpAndSettle();

        // 6. Download complete: progress card and empty state removed, target is Active under My models.
        expect(find.byType(DownloadProgressCard), findsNothing);
        expect(
          find.byKey(const Key('model_manager_empty_installed_card')),
          findsNothing,
        );
        expect(find.text(target.alias), findsOneWidget);
        expect(find.text('Active'), findsOneWidget);

        // Returning to Browse Hugging Face shows target as Installed (disabled).
        await tester.tap(
          find.byKey(const Key('model_manager_tab_hub_explorer')),
        );
        await tester.pumpAndSettle();
        final IconButton installedBtn = tester.widget<IconButton>(
          find.byKey(Key('hub_model_download_${target.repo}')),
        );
        expect(installedBtn.onPressed, isNull);
        expect(installedBtn.tooltip, equals('Installed'));
      },
    );

    testWidgets(
      'browser download error displays diagnostic message and fails gracefully',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 2600);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const String quotaError = 'Storage quota exceeded in browser OPFS';
        const String sanitizedQuotaError =
            'Storage quota exceeded in browser storage';
        final OpfsWorkerSimulator simulator = OpfsWorkerSimulator(
          onDownload: (
            int requestId,
            String repoId,
            void Function(Map<String, dynamic>) emit,
          ) async {
            await Future<void>.delayed(Duration.zero);
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: const WorkerDownloadProgressPayload.failed(
                  error: quotaError,
                ),
              ).toJson(),
            );
          },
        );
        final InMemoryWorkerRpcTransport transport =
            _buildTransportWithHubCatalog(simulator, hubAliases);

        await tester.pumpWidget(_buildScreen(transport));
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const Key('model_manager_empty_browse_hf_button')),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(Key('hub_model_download_${target.repo}')));
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('model_manager_tab_installed')));
        await tester.pumpAndSettle();

        expect(find.byType(DownloadProgressCard), findsNothing);
        expect(find.textContaining('Downloaded'), findsNothing);
        expect(find.textContaining(sanitizedQuotaError), findsWidgets);
        expect(find.textContaining('OPFS'), findsNothing);
      },
    );

    testWidgets(
      'L67.6.5: worker InsufficientLimits probe disables download button and displays its reason',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 2600);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const String limitReason =
            'maxStorageBufferBindingSize 67108864 below requested 134217728';
        final OpfsWorkerSimulator simulator = OpfsWorkerSimulator(
          probeStatus: const WorkerCapabilityProbeStatus.insufficientLimits(
            reason: limitReason,
          ),
        );
        final InMemoryWorkerRpcTransport transport =
            _buildTransportWithHubCatalog(simulator, hubAliases);
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
        );
        addTearDown(service.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              webGpuWorkerBackendServiceProvider.overrideWithValue(service),
              backendServiceProvider.overrideWithValue(service),
              modelManagerProvider.overrideWith(
                (ref) =>
                    ModelManagerNotifier(ref.watch(backendServiceProvider)),
              ),
            ],
            child: const MaterialApp(home: ModelManagerScreen()),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Automatic probe populates the verdict banner on My models.
        final Finder verdictBanner = find.byKey(
          const Key(ToolActionConstants.hfBrowserVerdictBannerKey),
        );
        expect(verdictBanner, findsOneWidget);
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
            of: verdictBanner,
            matching: find.text(
              BrowserModelVerdictStatus.insufficientAdapterLimits.displayTitle,
            ),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(of: verdictBanner, matching: find.text(limitReason)),
          findsOneWidget,
        );

        // 2. Switching to Browse Hugging Face also displays the verdict banner
        //    and disables both catalogue and direct-repo download buttons.
        await tester.tap(
          find.byKey(const Key('model_manager_empty_browse_hf_button')),
        );
        await tester.pumpAndSettle();

        expect(verdictBanner, findsOneWidget);
        expect(
          find.descendant(of: verdictBanner, matching: find.text(limitReason)),
          findsOneWidget,
        );
        final IconButton downloadButton = tester.widget<IconButton>(
          find.byKey(Key('hub_model_download_${target.repo}')),
        );
        expect(downloadButton.onPressed, isNull);

        await tester.enterText(
          find.byType(TextField).first,
          _customDirectRepoId,
        );
        await tester.testTextInput.receiveAction(TextInputAction.search);
        await tester.pumpAndSettle();

        final ButtonStyleButton directButton = tester.widget<ButtonStyleButton>(
          find.byKey(const Key('hub_direct_repo_download_button')),
        );
        expect(directButton.onPressed, isNull);
        expect(_downloadRequests(transport), isEmpty);
      },
    );

    test(
      'Pause and resume preserves monotonic byte counter across zero-speed cached-sibling rewalk',
      () async {
        int downloadAttempt = 0;
        final List<StreamController<void>> gates = <StreamController<void>>[];
        final OpfsWorkerSimulator simulator = OpfsWorkerSimulator(
          onDownload: (
            int requestId,
            String repoId,
            void Function(Map<String, dynamic>) emit,
          ) async {
            downloadAttempt += 1;
            final StreamController<void> gate = StreamController<void>();
            gates.add(gate);
            if (downloadAttempt == 1) {
              emit(
                WorkerResponseMessage.downloadProgress(
                  requestId: requestId,
                  repoId: repoId,
                  progress: const WorkerDownloadProgressPayload.downloading(
                    doneBytes: 242822002,
                    totalBytes: 3054404243,
                    bytesPerS: 67000000.0,
                    etaSecs: 42,
                  ),
                ).toJson(),
              );
              await gate.stream.first;
              return;
            }
            // Attempt 2 (Resume): cached sibling metadata emits 7,756 B at 0 B/s
            // while the worker re-hashes the existing OPFS .part shard, followed
            // by real resumed HTTP Range chunks past 247 MB.
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: const WorkerDownloadProgressPayload.downloading(
                  doneBytes: 7756,
                  totalBytes: 3054404243,
                  bytesPerS: 0.0,
                ),
              ).toJson(),
            );
            await gate.stream.first;
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: const WorkerDownloadProgressPayload.downloading(
                  doneBytes: 260950412,
                  totalBytes: 3054404243,
                  bytesPerS: 52000000.0,
                  etaSecs: 53,
                ),
              ).toJson(),
            );
          },
        );
        final InMemoryWorkerRpcTransport transport =
            _buildTransportWithHubCatalog(simulator, hubAliases);
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
        );
        final ModelManagerNotifier notifier = ModelManagerNotifier(service);
        addTearDown(() {
          for (final StreamController<void> gate in gates) {
            if (!gate.isClosed) {
              gate.add(null);
              unawaited(gate.close());
            }
          }
          notifier.dispose();
          service.dispose();
        });

        bool matchesTarget(ModelItem m) =>
            m.id == target.repo || m.hubRepo == target.repo;

        await Future<void>.delayed(Duration.zero);
        notifier.downloadModel(target.repo);
        await Future<void>.delayed(const Duration(milliseconds: 50));
        final ModelItem active = notifier.state.models.firstWhere(
          matchesTarget,
        );
        expect(
          (active.progress as DownloadProgress_Downloading).doneBytes,
          BigInt.from(242822002),
        );

        await notifier.pauseDownload(target.repo);
        gates[0].add(null);
        await gates[0].close();

        notifier.downloadModel(target.repo);
        await Future<void>.delayed(const Duration(milliseconds: 50));
        final ModelItem rewalking = notifier.state.models.firstWhere(
          matchesTarget,
        );
        final DownloadProgress_Downloading rewalkProgress =
            rewalking.progress as DownloadProgress_Downloading;
        expect(rewalkProgress.doneBytes, BigInt.from(242822002));
        expect(rewalkProgress.bytesPerS, 0.0);

        gates[1].add(null);
        await gates[1].close();
        await Future<void>.delayed(const Duration(milliseconds: 50));
        final ModelItem resumed = notifier.state.models.firstWhere(
          matchesTarget,
        );
        final DownloadProgress_Downloading resumedProgress =
            resumed.progress as DownloadProgress_Downloading;
        expect(resumedProgress.doneBytes, BigInt.from(260950412));
        expect(resumedProgress.bytesPerS, greaterThan(0.0));
      },
    );

    test(
      'isNonLoopbackPlainHttpOrigin distinguishes plain HTTP hosts from HTTPS and loopback',
      () {
        expect(
          BrowserVerdictBanner.isNonLoopbackPlainHttpOrigin(
            Uri.parse('http://devbox.example.com:8086/'),
          ),
          isTrue,
        );
        expect(
          BrowserVerdictBanner.isNonLoopbackPlainHttpOrigin(
            Uri.parse('https://devbox.example.com:8443/'),
          ),
          isFalse,
        );
        expect(
          BrowserVerdictBanner.isNonLoopbackPlainHttpOrigin(
            Uri.parse('http://localhost:8086/'),
          ),
          isFalse,
        );
        expect(
          BrowserVerdictBanner.isNonLoopbackPlainHttpOrigin(
            Uri.parse('http://127.0.0.1:8086/'),
          ),
          isFalse,
        );
      },
    );

    test(
      'Late in-flight worker progress frame after cancelDownload does not resurrect isDownloading',
      () async {
        int capturedRequestId = 0;
        late void Function(Map<String, dynamic>) capturedEmit;
        final Completer<void> started = Completer<void>();
        final OpfsWorkerSimulator simulator = OpfsWorkerSimulator(
          onDownload: (
            int requestId,
            String repoId,
            void Function(Map<String, dynamic>) emit,
          ) async {
            capturedRequestId = requestId;
            capturedEmit = emit;
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: const WorkerDownloadProgressPayload.downloading(
                  doneBytes: 128000000,
                  totalBytes: 3054404243,
                  bytesPerS: 45000000.0,
                ),
              ).toJson(),
            );
            if (!started.isCompleted) {
              started.complete();
            }
          },
        );
        final InMemoryWorkerRpcTransport transport =
            _buildTransportWithHubCatalog(simulator, hubAliases);
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
        );
        final ModelManagerNotifier notifier = ModelManagerNotifier(service);
        addTearDown(() {
          notifier.dispose();
          service.dispose();
        });

        await Future<void>.delayed(Duration.zero);
        notifier.downloadModel(target.repo);
        await started.future;
        await Future<void>.delayed(const Duration(milliseconds: 30));
        expect(service.downloadNotifier.currentState.isDownloading, isTrue);

        await notifier.cancelDownload(target.repo);
        expect(service.downloadNotifier.currentState.isDownloading, isFalse);

        // Simulate an already-queued worker postMessage arriving right after cancel.
        capturedEmit(
          WorkerResponseMessage.downloadProgress(
            requestId: capturedRequestId,
            repoId: target.repo,
            progress: const WorkerDownloadProgressPayload.downloading(
              doneBytes: 136000000,
              totalBytes: 3054404243,
              bytesPerS: 45000000.0,
            ),
          ).toJson(),
        );
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(service.downloadNotifier.currentState.isDownloading, isFalse);
      },
    );

    testWidgets(
      'BrowserVerdictBanner renders HTTPS Required copy on plain non-loopback HTTP and standard adapter copy on HTTPS/localhost',
      (WidgetTester tester) async {
        final OpfsWorkerSimulator simulator = OpfsWorkerSimulator(
          probeStatus: const WorkerCapabilityProbeStatus.missingWebGpu(),
        );
        final InMemoryWorkerRpcTransport transport =
            _buildTransportWithHubCatalog(simulator, hubAliases);
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          hasWebGpuAdapter: false,
        );
        addTearDown(service.dispose);
        final state = service.downloadNotifier.currentState;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: BrowserVerdictBanner(
                state: state,
                debugOriginOverride:
                    Uri.parse('http://devbox.example.com:8086/'),
              ),
            ),
          ),
        );
        expect(find.text('HTTPS Required for WebGPU'), findsOneWidget);
        expect(
          find.textContaining(
              'Browsers disable WebGPU and local model storage'),
          findsOneWidget,
        );
        expect(
          find.text(BrowserModelVerdictStatus.noWebGpuAdapter.displayTitle),
          findsNothing,
        );

        for (final String secureUrl in <String>[
          'https://devbox.example.com:8443/',
          'http://localhost:8086/',
        ]) {
          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: BrowserVerdictBanner(
                  state: state,
                  debugOriginOverride: Uri.parse(secureUrl),
                ),
              ),
            ),
          );
          expect(
            find.text(BrowserModelVerdictStatus.noWebGpuAdapter.displayTitle),
            findsOneWidget,
          );
          expect(find.text('HTTPS Required for WebGPU'), findsNothing);
        }
      },
    );

    test(
      'Rapid cancel-then-restart and pause-then-resume on same tick isolate old requestIds and skip stale OPFS delete',
      () async {
        final List<int> seenDownloadReqIds = <int>[];
        final Map<int, void Function(Map<String, dynamic>)> emitters =
            <int, void Function(Map<String, dynamic>)>{};
        final OpfsWorkerSimulator simulator = OpfsWorkerSimulator(
          onDownload: (
            int requestId,
            String repoId,
            void Function(Map<String, dynamic>) emit,
          ) async {
            seenDownloadReqIds.add(requestId);
            emitters[requestId] = emit;
            emit(
              WorkerResponseMessage.downloadProgress(
                requestId: requestId,
                repoId: repoId,
                progress: WorkerDownloadProgressPayload.downloading(
                  doneBytes: requestId * 10000000,
                  totalBytes: 3054404243,
                  bytesPerS: 40000000.0,
                ),
              ).toJson(),
            );
          },
        );
        final InMemoryWorkerRpcTransport transport =
            _buildTransportWithHubCatalog(simulator, hubAliases);
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
        );
        final ModelManagerNotifier notifier = ModelManagerNotifier(service);
        addTearDown(() {
          notifier.dispose();
          service.dispose();
        });

        await Future<void>.delayed(Duration.zero);
        notifier.downloadModel(target.repo);
        await Future<void>.delayed(const Duration(milliseconds: 25));
        expect(seenDownloadReqIds, hasLength(1));
        final int req1 = seenDownloadReqIds[0];

        // 1. Rapid Cancel -> immediate Restart without awaiting cancelDownload!
        final Future<void> cancelFuture = notifier.cancelDownload(target.repo);
        notifier.downloadModel(target.repo);
        await cancelFuture;
        await Future<void>.delayed(const Duration(milliseconds: 25));

        expect(seenDownloadReqIds, hasLength(2));
        final int req2 = seenDownloadReqIds[1];
        expect(req2, isNot(equals(req1)));

        // Verify abort went to req1 (never req2) and delete_opfs_model was skipped!
        final List<int?> abortedIds = transport.sentRequests
            .where((Map<String, dynamic> r) => r['type'] == 'abort')
            .map((Map<String, dynamic> r) => (r['request_id'] as num?)?.toInt())
            .toList();
        expect(abortedIds, contains(req1));
        expect(abortedIds, isNot(contains(req2)));
        final Iterable<Map<String, dynamic>> deleteRequests =
            transport.sentRequests.where(
          (Map<String, dynamic> r) => r['type'] == 'delete_opfs_model',
        );
        expect(deleteRequests, isEmpty);

        // Late frame from cancelled req1 must not clobber req2's progress.
        emitters[req1]!(
          WorkerResponseMessage.downloadProgress(
            requestId: req1,
            repoId: target.repo,
            progress: const WorkerDownloadProgressPayload.downloading(
              doneBytes: 999999999,
              totalBytes: 3054404243,
              bytesPerS: 1000000.0,
            ),
          ).toJson(),
        );
        await Future<void>.delayed(const Duration(milliseconds: 15));
        expect(service.downloadNotifier.currentState.isDownloading, isTrue);
        expect(
          service.downloadNotifier.currentState.doneBytes,
          isNot(equals(999999999)),
        );

        // 2. Rapid Pause -> immediate Resume on same tick!
        final Future<void> pauseFuture = notifier.pauseDownload(target.repo);
        notifier.downloadModel(target.repo);
        await pauseFuture;
        await Future<void>.delayed(const Duration(milliseconds: 25));

        expect(seenDownloadReqIds, hasLength(3));
        final int req3 = seenDownloadReqIds[2];
        final List<int?> abortedAfterPause = transport.sentRequests
            .where((Map<String, dynamic> r) => r['type'] == 'abort')
            .map((Map<String, dynamic> r) => (r['request_id'] as num?)?.toInt())
            .toList();
        expect(abortedAfterPause, contains(req2));
        expect(abortedAfterPause, isNot(contains(req3)));

        // Final repo-level Ready on req3 transitions cleanly to Ready!
        simulator.cached.add(target.repo);
        emitters[req3]!(
          WorkerResponseMessage.downloadProgress(
            requestId: req3,
            repoId: target.repo,
            progress: WorkerDownloadProgressPayload.ready(
              path: 'opfs://models/${target.repo}',
              bytesOnDisk: 3054404243,
            ),
          ).toJson(),
        );
        await Future<void>.delayed(const Duration(milliseconds: 30));
        final ModelItem readyItem = notifier.state.models.firstWhere(
          (ModelItem m) => m.id == target.repo || m.hubRepo == target.repo,
        );
        expect(readyItem.isReady, isTrue);
        expect(service.downloadNotifier.currentState.isVerifiedInOpfs, isTrue);
      },
    );

    test(
      'Cold-start timeouts cover slow WASM load, probePending hides banner, late cached list recovers, and downloadModel reuses ready Web model',
      () async {
        expect(
          WebGpuWorkerProtocol.cachedModelsListTimeout,
          greaterThanOrEqualTo(const Duration(seconds: 60)),
        );
        expect(
          WebGpuWorkerBackendService.defaultProbeTimeout,
          greaterThanOrEqualTo(const Duration(seconds: 60)),
        );

        const HfBrowserDownloadState pendingState = HfBrowserDownloadState.idle(
          verdict: BrowserModelVerdict.probePending(),
        );
        expect(pendingState.shouldShowVerdictBanner, isFalse);

        const HfBrowserDownloadState missingGpuState =
            HfBrowserDownloadState.idle(
          verdict: BrowserModelVerdict.noWebGpuAdapter(),
        );
        expect(missingGpuState.shouldShowVerdictBanner, isTrue);

        // Late cached_models_list arriving after an initial failure hydrates downloadNotifier.
        final KnownHubAlias target = KnownHubAliases.all.first;
        bool failNextList = true;
        final List<int> downloadRequests = <int>[];
        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (Map<String, dynamic> req, emit) {
            final String? type = req[kWorkerProtocolTypeKey] as String?;
            final int reqId = (req['request_id'] as num?)?.toInt() ?? 0;
            if (type == WorkerRequestWireType.listCachedOpfsModels.wireName) {
              if (failNextList) {
                emit(
                  WorkerResponseMessage.error(
                    requestId: reqId,
                    error: 'simulated timeout',
                  ).toJson(),
                );
              } else {
                emit(
                  WorkerResponseMessage.cachedModelsList(
                    requestId: reqId,
                    models: <WorkerOpfsCachedModelEntry>[
                      WorkerOpfsCachedModelEntry(
                        repoId: target.repo,
                        totalBytes: target.weightBytes,
                        verifiedFiles: 6,
                      ),
                    ],
                  ).toJson(),
                );
              }
            } else if (type == WorkerRequestWireType.downloadHfModel.wireName) {
              downloadRequests.add(reqId);
            }
          },
        );
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
          probeTimeout: const Duration(milliseconds: 20),
        );
        addTearDown(service.dispose);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            webGpuWorkerBackendServiceProvider.overrideWithValue(service),
            backendServiceProvider.overrideWithValue(service),
          ],
        );
        addTearDown(container.dispose);

        final ModelManagerNotifier notifier =
            container.read(modelManagerProvider.notifier);
        await Future<void>.delayed(const Duration(milliseconds: 30));
        expect(
          container.read(modelManagerProvider).catalogueState,
          equals(ModelCatalogueLoadState.failed),
        );

        // Simulate late cached_models_list arriving after timeout; notifier must hydrate and retry.
        failNextList = false;
        transport.emitResponse(
          WorkerResponseMessage.cachedModelsList(
            requestId: 999,
            models: <WorkerOpfsCachedModelEntry>[
              WorkerOpfsCachedModelEntry(
                repoId: target.repo,
                totalBytes: target.weightBytes,
                verifiedFiles: 6,
              ),
            ],
          ).toJson(),
        );
        await Future<void>.delayed(const Duration(milliseconds: 30));
        expect(service.downloadNotifier.currentState.isVerifiedInOpfs, isTrue);
        expect(
          container.read(modelManagerProvider).catalogueState,
          equals(ModelCatalogueLoadState.loaded),
        );
        expect(container.read(modelManagerProvider).hasReadyModel, isTrue);

        // Calling downloadModel on the already-ready Web model must not issue a redundant download RPC.
        notifier.downloadModel(target.alias);
        await Future<void>.delayed(const Duration(milliseconds: 20));
        expect(downloadRequests, isEmpty);
      },
    );
  });
}
