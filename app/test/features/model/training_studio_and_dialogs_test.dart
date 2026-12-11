import 'dart:async';

import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/model/presentation/download_progress_card.dart';
import 'package:ferrislm_app/src/features/model/presentation/hf_mirror_settings_dialog.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_training_studio_sheet.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/training.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../support/test_vault_delegate.dart';

class _DelayedFakeTierNotifier extends UnifiedTierCatalogueNotifier {
  int probeCalls = 0;
  int addCalls = 0;
  final Completer<void> probeBlocker = Completer<void>();
  final Completer<void> addBlocker = Completer<void>();

  @override
  Future<String> probeRemoteModelEndpoint({
    required CloudProviderPresetOption preset,
    required String endpointUrl,
    required String remoteModelId,
    String? apiKey,
    String? customDisplayName,
  }) async {
    probeCalls += 1;
    await probeBlocker.future;
    return 'Probed $remoteModelId';
  }

  @override
  Future<String> addRemoteCatalogueModel({
    required CloudProviderPresetOption preset,
    required String remoteModelId,
    required String endpointUrl,
    String? apiKey,
    String? displayName,
    ModelTierSlotOption? assignActiveTier,
    int? contextWindowTokens,
    Set<ModelUseCaseTagOption> useCaseTags = const <ModelUseCaseTagOption>{},
  }) async {
    addCalls += 1;
    await addBlocker.future;
    return 'cloud:${preset.slug}/$remoteModelId';
  }
}

class _DelayedTokenStorage extends KeystoreSecureTokenStorage {
  _DelayedTokenStorage() : super(forceVolatileTestMode: true);

  int writeUrlCalls = 0;
  final Completer<void> writeBlocker = Completer<void>();

  @override
  Future<String?> readHfMirrorUrl() async => 'https://hf-mirror.com';

  @override
  Future<void> writeHfMirrorUrl(String url) async {
    writeUrlCalls += 1;
    await writeBlocker.future;
  }

  @override
  Future<void> deleteHfMirrorUrl() async {}

  @override
  Future<String?> readHfBearerToken() async => 'hf_token';

  @override
  Future<void> writeHfBearerToken(String token) async {}

  @override
  Future<void> deleteHfBearerToken() async {}
}

void main() {
  setUp(() {
    ModalGate.resetForTesting();
    TrainingStudioFfiBindings.active = null;
  });

  tearDown(() {
    ModalGate.resetForTesting();
    TrainingStudioFfiBindings.active = null;
  });

  group('TrainingStudioWorkflowTabs & Studio Layout', () {
    testWidgets(
      'TrainingStudioWorkflowTabs keeps all 4 workflow tabs on a single row on 390x844 phone',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        await tester.binding.setSurfaceSize(const Size(390, 844));
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
          return tester.binding.setSurfaceSize(null);
        });

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ModelTrainingStudioSheet(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        final List<Offset> topLefts = <Offset>[
          for (final TrainingStudioWorkflowTab tab
              in TrainingStudioWorkflowTab.values)
            tester.getTopLeft(find.byKey(Key('training_studio_tab_${tab.id}'))),
        ];

        expect(topLefts, hasLength(4));
        final double firstRowDy = topLefts.first.dy;
        for (final Offset pos in topLefts) {
          expect(pos.dy, closeTo(firstRowDy, 0.5));
        }

        // Clicking Start Training when RustLib is not initialized fails loudly without fabricating a queued receipt.
        await tester.tap(
          find.byKey(const Key('training_studio_start_job_button')),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('training_studio_status_banner')),
          findsOneWidget,
        );
        expect(
          find.textContaining('Training job refused'),
          findsOneWidget,
        );
        expect(
          find.textContaining('Admitted & queued'),
          findsNothing,
        );
        expect(
          find.textContaining('RustLib is not initialized'),
          findsNothing,
        );
      },
    );

    testWidgets(
      'ModelTrainingStudioSheet ignores out-of-order stale planTrainingStudioJob FFI responses',
      (WidgetTester tester) async {
        final Completer<TrainingStudioPlanDto> firstPlanCompleter =
            Completer<TrainingStudioPlanDto>();
        final Completer<TrainingStudioPlanDto> secondPlanCompleter =
            Completer<TrainingStudioPlanDto>();
        int callIndex = 0;

        TrainingStudioFfiBindings.active = TrainingStudioFfiBindings(
          planTrainingStudioJob: ({
            required TrainingStudioJobRequestDto req,
          }) {
            callIndex += 1;
            if (callIndex == 1) {
              return firstPlanCompleter.future;
            }
            return secondPlanCompleter.future;
          },
          startTrainingStudioJob: ({
            required TrainingStudioJobRequestDto req,
          }) async =>
              FfiTrainingStudioJobStatus(
            jobId: 'job-1',
            workflow: req.workflow,
            status: 'queued',
            message: 'Queued',
            estimatedPeakMemoryBytes: 1024,
          ),
        );

        addTearDown(() => TrainingStudioFfiBindings.active = null);

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ModelTrainingStudioSheet(),
              ),
            ),
          ),
        );
        await tester.pump();

        // Trigger a second request by selecting the ORPO post-train filter.
        final Finder orpoFinder =
            find.byKey(const Key('post_train_filter_ensemble_winners_orpo'));
        await tester.ensureVisible(orpoFinder);
        await tester.pump();
        await tester.tap(orpoFinder);
        await tester.pump();

        // Complete the newer (second) plan first
        secondPlanCompleter.complete(
          const TrainingStudioPlanDto(
            workflow: 'post_train_chats',
            admitted: true,
            hostPeakBytes: 256 * 1024 * 1024,
            devicePeakBytes: 256 * 1024 * 1024,
            scratchDiskBytes: 64 * 1024 * 1024,
            teacherBytesPerPosition: 772,
            cliCommandPreview: 'flm finetune --newer-generation-plan',
            summaryBadge: 'ADMITTED',
          ),
        );
        await tester.pump();
        expect(
          find.text('flm finetune --newer-generation-plan'),
          findsOneWidget,
        );

        // Now complete the stale first plan and verify it does NOT overwrite the newer plan
        firstPlanCompleter.complete(
          const TrainingStudioPlanDto(
            workflow: 'post_train_chats',
            admitted: false,
            refusalReason: 'StalePlanShouldBeIgnored',
            hostPeakBytes: 999 * 1024 * 1024,
            devicePeakBytes: 999 * 1024 * 1024,
            scratchDiskBytes: 999 * 1024 * 1024,
            teacherBytesPerPosition: 772,
            cliCommandPreview: 'flm finetune --stale-generation-plan',
            summaryBadge: 'REFUSED',
          ),
        );
        await tester.pump();

        expect(
          find.text('flm finetune --newer-generation-plan'),
          findsOneWidget,
        );
        expect(find.text('flm finetune --stale-generation-plan'), findsNothing);
      },
    );
  });

  group('ModalGate Routing & Re-Entrancy Guards', () {
    testWidgets(
      'showModelTrainingStudioSheet, AddCloudModelDialog.show, and HfMirrorSettingsDialog.show route through ModalGate',
      (WidgetTester tester) async {
        final KeystoreSecureTokenStorage storage = KeystoreSecureTokenStorage(
          forceVolatileTestMode: true,
          testVaultDelegate: InMemoryTestVaultDelegate(),
        );
        late BuildContext capturedContext;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              secureTokenStorageProvider.overrideWithValue(storage),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext context) {
                    capturedContext = context;
                    return const SizedBox.shrink();
                  },
                ),
              ),
            ),
          ),
        );

        unawaited(showModelTrainingStudioSheet(capturedContext));
        unawaited(AddCloudModelDialog.show(capturedContext));
        unawaited(HfMirrorSettingsDialog.show(capturedContext));
        await tester.pumpAndSettle();

        // Only 1 modal is active; the other 2 are queued in ModalGate.
        expect(ModalGate.activeModalCount, 1);
        expect(ModalGate.pendingModalCount, 2);
        expect(
          find.byKey(const Key('model_training_studio_sheet')),
          findsOneWidget,
        );
        expect(find.byKey(const Key('add_cloud_model_modal')), findsNothing);

        // Close ModelTrainingStudioSheet -> AddCloudModelDialog opens next
        await tester.tap(
          find.byKey(const Key('model_training_studio_close_button')),
        );
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, 1);
        expect(ModalGate.pendingModalCount, 1);
        expect(find.byKey(const Key('add_cloud_model_modal')), findsOneWidget);

        // Close AddCloudModelDialog -> HfMirrorSettingsDialog opens next
        await tester.tap(
          find.byKey(const Key('add_cloud_model_cancel_button')),
        );
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, 1);
        expect(ModalGate.pendingModalCount, 0);
        expect(find.byKey(const Key('hf_mirror_save_button')), findsOneWidget);

        // Close HfMirrorSettingsDialog
        await tester.tap(find.byKey(const Key('hf_mirror_save_button')));
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, 0);
      },
    );

    testWidgets(
      'AddCloudModelDialog guards Probe and Add Model buttons against rapid duplicate clicks',
      (WidgetTester tester) async {
        final _DelayedFakeTierNotifier fakeNotifier =
            _DelayedFakeTierNotifier();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              unifiedTierCatalogueProvider.overrideWith((_) => fakeNotifier),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: AddCloudModelDialog(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder probeBtn =
            find.byKey(const Key('add_cloud_model_probe_button'));
        final Finder submitBtn =
            find.byKey(const Key('add_cloud_model_submit_button'));

        await tester.enterText(
          find.byKey(const Key('add_cloud_model_id_field')),
          'explicit-user-model',
        );
        await tester.pump();

        await tester.tap(probeBtn);
        await tester.pump();
        // Rapid second tap while probe is in-flight must be ignored
        await tester.tap(probeBtn, warnIfMissed: false);
        await tester.pump();
        expect(fakeNotifier.probeCalls, 1);

        fakeNotifier.probeBlocker.complete();
        await tester.pumpAndSettle();

        await tester.tap(submitBtn);
        await tester.pump();
        // Rapid second tap while submit is in-flight must be ignored
        await tester.tap(submitBtn, warnIfMissed: false);
        await tester.pump();
        expect(fakeNotifier.addCalls, 1);

        fakeNotifier.addBlocker.complete();
        await tester.pumpAndSettle();
      },
    );

    testWidgets(
      'HfMirrorSettingsDialog guards _save against duplicate rapid clicks',
      (WidgetTester tester) async {
        final _DelayedTokenStorage delayedStorage = _DelayedTokenStorage();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              secureTokenStorageProvider.overrideWithValue(delayedStorage),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: HfMirrorSettingsDialog(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder saveBtn = find.byKey(const Key('hf_mirror_save_button'));
        await tester.tap(saveBtn);
        await tester.pump();
        await tester.tap(saveBtn, warnIfMissed: false);
        await tester.pump();

        expect(delayedStorage.writeUrlCalls, 1);

        delayedStorage.writeBlocker.complete();
        await tester.pumpAndSettle();
      },
    );
  });

  group('DownloadProgressCard Title Truncation', () {
    testWidgets(
      'DownloadProgressCard truncates long model title with single-line ellipsis without overflow',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        await tester.binding.setSurfaceSize(const Size(390, 844));
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
          return tester.binding.setSurfaceSize(null);
        });

        const String veryLongTitle =
            'Downloading: DeepSeek-R1-Distill-Qwen-32B-Uncensored-LongContext-128K-Q4_K_M-Instruct-v2.flm';

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Center(
                child: DownloadProgressCard(
                  title: veryLongTitle,
                  progress: DownloadProgress_Downloading(
                    doneBytes: BigInt.from(512 * 1024 * 1024),
                    totalBytes: BigInt.from(1024 * 1024 * 1024),
                    bytesPerS: 42 * 1024 * 1024,
                    etaSecs: BigInt.from(12),
                  ),
                  onPause: () {},
                  onCancel: () {},
                  onOpenSettings: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        expect(
          find.byKey(const Key(
              ComposerAndCardActionConstants.downloadProgressCardKey)),
          findsOneWidget,
        );
        final Text titleText = tester.widget<Text>(find.text(veryLongTitle));
        expect(titleText.maxLines, 1);
        expect(titleText.overflow, TextOverflow.ellipsis);
      },
    );
  });
}
