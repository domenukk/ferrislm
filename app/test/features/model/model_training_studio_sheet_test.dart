import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/adapters_screen.dart';
import 'package:ferrislm_app/src/rust/api/training.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  setUp(() {
    TrainingStudioFfiBindings.active = TrainingStudioFfiBindings(
      planTrainingStudioJob: ({
        required TrainingStudioJobRequestDto req,
      }) async =>
          TrainingStudioPlanDto(
        admitted: true,
        workflow: req.workflow,
        hostPeakBytes: 512 * 1024 * 1024,
        devicePeakBytes: 512 * 1024 * 1024,
        scratchDiskBytes: 256 * 1024 * 1024,
        teacherBytesPerPosition: 772,
        summaryBadge: 'ADMITTED',
        cliCommandPreview: switch (req.workflow) {
          'teacher_student_distil' =>
            'flm distil --teacher ${req.teacherModelId ?? "qwen3-8b"} --student ${req.modelId}',
          'fine_tune_checkpoint' =>
            'flm finetune --model ${req.modelId} --param-filter ${req.paramFilter}',
          'pretrain_from_scratch' => 'flm pretrain --arch ${req.pretrainArch}',
          _ =>
            'flm finetune --from-conversations --objective ${req.postTrainMode}',
        },
      ),
      startTrainingStudioJob: ({
        required TrainingStudioJobRequestDto req,
      }) async =>
          FfiTrainingStudioJobStatus(
        jobId: 'studio-job-test',
        workflow: req.workflow,
        status: 'queued',
        estimatedPeakMemoryBytes: 536870912,
        outputPath: req.outputPath,
        message: 'Admitted & queued Pre-Train job',
      ),
    );
  });

  tearDown(() {
    TrainingStudioFfiBindings.active = null;
  });

  group('ModelTrainingStudioSheet & AdaptersScreen Integration', () {
    testWidgets(
        'switches across Post-Train Chats, Teacher -> Student, Fine-Tune, and Pre-Train tabs with live ResourcePlan admission',
        (
      WidgetTester tester,
    ) async {
      await tester.binding.setSurfaceSize(const Size(1200, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 1000,
                height: 820,
                child: ModelTrainingStudioSheet(
                  initialModelId: 'qwen2.5-coder-1.5b-instruct-q4_k_m',
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Default tab: Post-Train from Chats
      expect(
          find.byKey(const Key('model_training_studio_sheet')), findsOneWidget);
      expect(find.byKey(const Key('training_studio_resource_plan_card')),
          findsOneWidget);
      expect(find.textContaining('Resource Check: Ready'), findsOneWidget);
      expect(
          find.textContaining('Passing Tool Runs & Accepted Code Diffs (SFT)'),
          findsOneWidget);

      // Select Ensemble Split-Turn Winners ORPO/DPO filter
      final Finder orpoRadio =
          find.byKey(const Key('post_train_filter_ensemble_winners_orpo'));
      await tester.ensureVisible(orpoRadio);
      await tester.tap(orpoRadio);
      await tester.pumpAndSettle();
      expect(find.textContaining('--objective orpo'), findsOneWidget);

      // Switch to Teacher -> Student Lab tab
      await tester.tap(
          find.byKey(const Key('training_studio_tab_teacher_student_distil')));
      await tester.pumpAndSettle();
      expect(find.textContaining('flm distil --teacher edge0-35b'),
          findsOneWidget);
      final Finder teacherDropdown =
          find.byKey(const Key('training_studio_teacher_model_dropdown'));
      expect(teacherDropdown, findsOneWidget);

      // Verify all teacher presets are codename-free and name Cloud Large tier
      const String codename = 'edge0'; // upstream `Edge0` codename
      for (final TeacherModelPreset preset in TeacherModelPreset.values) {
        expect(preset.label.toLowerCase(), isNot(contains(codename)));
      }
      expect(
        TeacherModelPreset.cloudFrontierTeacher.label,
        contains('Cloud Large tier'),
      );

      // Switch teacher model preset from edge0-35b to edge0-8b
      await tester.tap(teacherDropdown);
      await tester.pumpAndSettle();
      expect(
        find.text(TeacherModelPreset.cloudFrontierTeacher.label),
        findsWidgets,
      );
      await tester.tap(
        find.text(TeacherModelPreset.edge08b.label).last,
      );
      await tester.pumpAndSettle();
      expect(
          find.textContaining('flm distil --teacher edge0-8b'), findsOneWidget);

      // Switch to Fine-Tune (QLoRA / MoE / LOMO) tab
      await tester.tap(
          find.byKey(const Key('training_studio_tab_fine_tune_checkpoint')));
      await tester.pumpAndSettle();
      final Finder sparseExpertRadio =
          find.byKey(const Key('param_filter_sparse-expert-lora'));
      await tester.ensureVisible(sparseExpertRadio);
      await tester.tap(sparseExpertRadio);
      await tester.pumpAndSettle();
      expect(find.textContaining('--param-filter sparse-expert-lora'),
          findsOneWidget);

      // Switch to Pre-Train from Scratch tab
      await tester.tap(
          find.byKey(const Key('training_studio_tab_pretrain_from_scratch')));
      await tester.pumpAndSettle();
      expect(find.textContaining('flm pretrain --arch micro-moe-120m'),
          findsOneWidget);

      // Start the pre-training job and verify status banner
      await tester
          .tap(find.byKey(const Key('training_studio_start_job_button')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('training_studio_status_banner')),
          findsOneWidget);
      expect(find.textContaining('Admitted & queued Pre-Train job'),
          findsOneWidget);

      // Verify that if planTrainingStudioJob throws a generic error on config update,
      // _refreshResourcePlan still updates _latestFfiPlan via the sync fallback.
      TrainingStudioFfiBindings.active = TrainingStudioFfiBindings(
        planTrainingStudioJob: ({
          required TrainingStudioJobRequestDto req,
        }) async {
          throw Exception('Simulated FFI transport failure');
        },
        startTrainingStudioJob: ({
          required TrainingStudioJobRequestDto req,
        }) async =>
            FfiTrainingStudioJobStatus(
          jobId: 'studio-job-test',
          workflow: req.workflow,
          status: 'queued',
          estimatedPeakMemoryBytes: 536870912,
          outputPath: req.outputPath,
          message: 'Admitted & queued Pre-Train job',
        ),
      );
      await tester.tap(
          find.byKey(const Key('training_studio_tab_fine_tune_checkpoint')));
      await tester.pumpAndSettle();
      expect(find.textContaining('flm finetune'), findsOneWidget);
    });

    testWidgets(
        'opens ModelTrainingStudioSheet from AdaptersScreen in Settings and ModelManagerScreen AppBar',
        (
      WidgetTester tester,
    ) async {
      await tester.binding.setSurfaceSize(const Size(1200, 900));
      addTearDown(() => tester.binding.setSurfaceSize(null));
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: AdaptersScreen(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('adapters_open_training_studio_button')),
          findsOneWidget);
      await tester
          .tap(find.byKey(const Key('adapters_open_training_studio_button')));
      await tester.pumpAndSettle();
      expect(
          find.byKey(const Key('model_training_studio_sheet')), findsOneWidget);

      // Close modal and verify opening directly from ModelManagerScreen AppBar
      await tester
          .tap(find.byKey(const Key('model_training_studio_close_button')));
      await tester.pumpAndSettle();

      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: ModelManagerScreen(),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('model_manager_more_menu')));
      await tester.pumpAndSettle();
      final Finder openStudioBtn =
          find.byKey(const Key('model_manager_open_training_studio_button'));
      expect(openStudioBtn, findsOneWidget);
      await tester.tap(openStudioBtn);
      await tester.pumpAndSettle();
      expect(
          find.byKey(const Key('model_training_studio_sheet')), findsOneWidget);
      expect(find.textContaining('flm distil --teacher edge0-35b'),
          findsOneWidget);
    });
  });
}
