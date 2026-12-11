import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_training_studio_sheet.dart';
import 'package:ferrislm_app/src/features/settings/presentation/adapters_screen.dart';
import 'package:ferrislm_app/src/rust/api/session.dart';
import 'package:ferrislm_app/src/rust/api/training.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _StudioFfiHarness {
  int planCallCount = 0;
  int startCallCount = 0;
  TrainingStudioJobRequestDto? lastPlannedRequest;
  TrainingStudioJobRequestDto? lastStartedRequest;

  late final TrainingStudioFfiBindings bindings = TrainingStudioFfiBindings(
    planTrainingStudioJob: _planTrainingStudioJob,
    startTrainingStudioJob: _startTrainingStudioJob,
  );

  Future<TrainingStudioPlanDto> _planTrainingStudioJob({
    required TrainingStudioJobRequestDto req,
  }) async {
    planCallCount++;
    lastPlannedRequest = req;
    final TrainingStudioPlanDto basePlan = evaluateTrainingStudioPlanSync(req);
    return TrainingStudioPlanDto(
      workflow: basePlan.workflow,
      admitted: basePlan.admitted,
      refusalReason: basePlan.refusalReason,
      hostPeakBytes: basePlan.hostPeakBytes,
      devicePeakBytes: basePlan.devicePeakBytes,
      scratchDiskBytes: basePlan.scratchDiskBytes,
      teacherBytesPerPosition: basePlan.teacherBytesPerPosition,
      cliCommandPreview: '${basePlan.cliCommandPreview} --ffi-verified',
      summaryBadge: basePlan.summaryBadge,
    );
  }

  Future<FfiTrainingStudioJobStatus> _startTrainingStudioJob({
    required TrainingStudioJobRequestDto req,
  }) async {
    startCallCount++;
    lastStartedRequest = req;
    final TrainingStudioPlanDto plan = await _planTrainingStudioJob(req: req);
    return FfiTrainingStudioJobStatus(
      jobId: 'train-studio-ffi-42',
      workflow: req.workflow,
      status: 'completed',
      message: 'Admitted & queued FFI studio job train-studio-ffi-42',
      estimatedPeakMemoryBytes: plan.hostPeakBytes,
      devicePeakBytes: plan.devicePeakBytes,
      scratchDiskBytes: plan.scratchDiskBytes,
      completedSteps: req.steps,
      outputPath: req.outputPath,
      plan: plan,
    );
  }
}

class _AdaptersFfiHarness {
  String? activeAdapterId =
      'adapters/qwen35-tool-router-orpo/adapter_model.safetensors';
  int getAdapterCalls = 0;
  int setAdapterCalls = 0;
  int planLoraCalls = 0;
  int startLoraCalls = 0;
  LoraFinetuneRequestDto? lastFinetuneRequest;

  late final ConversationAdapterFfiBindings conversationBindings =
      ConversationAdapterFfiBindings(
    getConversationAdapter: _getConversationAdapter,
    setConversationAdapter: _setConversationAdapter,
  );

  late final AdaptersFfiBindings loraBindings = AdaptersFfiBindings(
    planLoraFinetune: _planLoraFinetune,
    startLoraFinetuneJob: _startLoraFinetuneJob,
  );

  Future<AdapterIdentity?> _getConversationAdapter({
    required String conversationId,
  }) async {
    getAdapterCalls++;
    final String? id = activeAdapterId;
    if (id == null) {
      return null;
    }
    return DartAdapterIdentity(
      id: id,
      sha256: '4b7c0913d2fa',
    );
  }

  Future<ConversationPrefixLease> _setConversationAdapter({
    required String conversationId,
    AdapterIdentity? adapter,
    String? adapterId,
  }) async {
    setAdapterCalls++;
    activeAdapterId = adapterId ?? adapter?.adapterId;
    return DartConversationPrefixLease(
      conversationId: conversationId,
      adapterId: activeAdapterId,
    );
  }

  Future<LoraFinetunePlanDto> _planLoraFinetune({
    required LoraFinetuneRequestDto req,
  }) async {
    planLoraCalls++;
    lastFinetuneRequest = req;
    return LoraFinetunePlanDto(
      adapterName: req.adapterName,
      datasetJsonlPath: req.datasetJsonlPath,
      admitted: true,
      estimatedPeakMemoryBytes: 384 * 1024 * 1024,
      devicePeakBytes: 768 * 1024 * 1024,
      scratchDiskBytes: 64 * 1024 * 1024,
      summaryBadge: 'Admitted • Host 384 MiB',
    );
  }

  Future<LoraFinetuneJobStatusDto> _startLoraFinetuneJob({
    required LoraFinetuneRequestDto req,
  }) async {
    startLoraCalls++;
    lastFinetuneRequest = req;
    return LoraFinetuneJobStatusDto(
      jobId: 'lora-sft-ffi-99',
      adapterName: req.adapterName,
      status: 'completed',
      message: 'Admitted & queued TrainLora job for ${req.baseModelId}',
      estimatedPeakMemoryBytes: 384 * 1024 * 1024,
      completedSteps: req.steps,
      initialLoss: 2.40,
      finalLoss: 1.125,
      outputPath: 'adapters/${req.adapterName}.safetensors',
    );
  }
}

void main() {
  group('L139.A.2 ModelTrainingStudioSheet & AdaptersScreen Rust FFI Wiring',
      () {
    late _StudioFfiHarness studioHarness;
    late _AdaptersFfiHarness adaptersHarness;

    setUp(() {
      studioHarness = _StudioFfiHarness();
      adaptersHarness = _AdaptersFfiHarness();
      TrainingStudioFfiBindings.active = studioHarness.bindings;
      ConversationAdapterFfiBindings.active =
          adaptersHarness.conversationBindings;
      AdaptersFfiBindings.active = adaptersHarness.loraBindings;
    });

    tearDown(() {
      TrainingStudioFfiBindings.active = null;
      ConversationAdapterFfiBindings.active = null;
      AdaptersFfiBindings.active = null;
    });

    testWidgets(
      'ModelTrainingStudioSheet delegates planTrainingStudioJob and startTrainingStudioJob to Rust FFI',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1280, 900));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final MockBackendService mockBackend = MockBackendService();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(mockBackend),
            ],
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: const Scaffold(
                body: ModelTrainingStudioSheet(
                  initialModelId: 'qwen2.5-coder-3b',
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(studioHarness.planCallCount, greaterThanOrEqualTo(1));
        expect(
          studioHarness.lastPlannedRequest?.workflow,
          TrainingStudioWorkflowKind.postTrainChats.id,
        );
        expect(find.textContaining('--ffi-verified'), findsOneWidget);

        // Switch to Teacher -> Student Distillation tab and verify FFI re-plans
        await tester.tap(
          find.byKey(const Key('training_studio_tab_teacher_student_distil')),
        );
        await tester.pumpAndSettle();
        expect(
          studioHarness.lastPlannedRequest?.workflow,
          TrainingStudioWorkflowKind.teacherStudentDistil.id,
        );

        // Start the training studio job and verify startTrainingStudioJob FFI call
        await tester.tap(
          find.byKey(const Key('training_studio_start_job_button')),
        );
        await tester.pumpAndSettle();

        expect(studioHarness.startCallCount, 1);
        expect(
          find.byKey(const Key('training_studio_status_banner')),
          findsOneWidget,
        );
        expect(
          find.textContaining('train-studio-ffi-42'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'AdaptersScreen delegates getConversationAdapter, setConversationAdapter, planLoraFinetune, and startLoraFinetuneJob to Rust FFI',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1280, 900));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final MockBackendService mockBackend = MockBackendService();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(mockBackend),
            ],
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: const AdaptersScreen(
                conversationId: 'conv-ffi-test',
                initialAdapters: <AdapterItemViewModel>[
                  AdapterItemViewModel(
                    name: 'rust-kernel-coder-sft',
                    path:
                        'adapters/rust-kernel-coder-sft/adapter_model.safetensors',
                    rank: 16,
                    scale: 2.0,
                    sha256HexPrefix: '9a8f14c2e10b',
                    isActiveForConversation: false,
                  ),
                  AdapterItemViewModel(
                    name: 'qwen35-tool-router-orpo',
                    path:
                        'adapters/qwen35-tool-router-orpo/adapter_model.safetensors',
                    rank: 8,
                    scale: 1.5,
                    sha256HexPrefix: '4b7c0913d2fa',
                    isActiveForConversation: false,
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify getConversationAdapter marked qwen35-tool-router-orpo active
        expect(adaptersHarness.getAdapterCalls, 1);
        expect(
          find.byKey(const Key('deactivate_adapter_qwen35-tool-router-orpo')),
          findsOneWidget,
        );

        // Activate rust-kernel-coder-sft via setConversationAdapter
        await tester.tap(
          find.byKey(const Key('activate_adapter_rust-kernel-coder-sft')),
        );
        await tester.pumpAndSettle();
        expect(adaptersHarness.setAdapterCalls, 1);
        expect(
          adaptersHarness.activeAdapterId,
          'adapters/rust-kernel-coder-sft/adapter_model.safetensors',
        );
        expect(
          find.byKey(const Key('deactivate_adapter_rust-kernel-coder-sft')),
          findsOneWidget,
        );

        // Deactivate via setConversationAdapter(adapterId: null)
        await tester.tap(
          find.byKey(const Key('deactivate_adapter_rust-kernel-coder-sft')),
        );
        await tester.pumpAndSettle();
        expect(adaptersHarness.setAdapterCalls, 2);
        expect(adaptersHarness.activeAdapterId, isNull);

        // Enter base checkpoint and dataset paths to trigger planLoraFinetune
        await tester.enterText(
          find.byKey(const Key('finetune_base_checkpoint_field')),
          '/models/qwen2.5-coder/model.safetensors',
        );
        await tester.enterText(
          find.byKey(const Key('finetune_dataset_jsonl_field')),
          '/datasets/rust_sft.jsonl',
        );
        await tester.pumpAndSettle();

        expect(adaptersHarness.planLoraCalls, greaterThanOrEqualTo(1));
        expect(
          find.textContaining('Admission: Ready'),
          findsOneWidget,
        );
        expect(
          find.textContaining('App Memory Peak: 384.0 MB'),
          findsOneWidget,
        );

        // Start durable finetune job via startLoraFinetuneJob
        await tester.tap(find.byKey(const Key('start_finetune_job_button')));
        await tester.pumpAndSettle();

        expect(adaptersHarness.startLoraCalls, 1);
        expect(
          find.byKey(const Key('finetune_job_status_banner')),
          findsOneWidget,
        );
        expect(find.textContaining('lora-sft-ffi-99'), findsOneWidget);
      },
    );
  });
}
