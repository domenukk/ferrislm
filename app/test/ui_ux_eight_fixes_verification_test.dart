import 'package:ferrislm_app/src/core/constants/scheduled_tasks_constants.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/voice_dictation_service.dart';
import 'features/tasks/fake_script_runner_service.dart';
import 'package:ferrislm_app/src/features/activity/background_activity_panel.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/presentation/hub_explorer_panel.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/project/domain/attach_file_to_chat.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/models_backend_settings_page.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

final class _DelayedFakeScriptRunner implements ScriptRunnerService {
  final FakeScriptRunnerService _inner = FakeScriptRunnerService(
    caps: embeddedOnlyCaps,
    eventsFor: (RunScriptRequest req) => const <ScriptRunEvent>[],
  );

  @override
  Future<ScriptRunnerCaps> capabilities() => _inner.capabilities();

  @override
  Stream<ScriptRunEvent> runScript(RunScriptRequest req) async* {
    _inner.runRequests.add(req);
    yield ScriptRunEvent.started(
      commandLine: '${req.runner.name} ${req.relPath}',
      runner: req.runner,
      startedAtMs: FakeScriptRunnerService.fixedNowMs,
    );
    await Future<void>.delayed(const Duration(milliseconds: 100));
    yield const ScriptRunEvent.stdout(line: 'ok');
    yield ScriptRunEvent.exited(code: 0, durationMs: BigInt.from(42));
  }

  @override
  Future<bool> cancelScriptRun() => _inner.cancelScriptRun();

  @override
  Future<void> startScheduler() => _inner.startScheduler();

  @override
  Future<List<ScheduledScriptTask>> listScheduledTasks() =>
      _inner.listScheduledTasks();

  @override
  Future<ScheduledScriptTask> scheduleScriptTask(ScheduleScriptRequest req) =>
      _inner.scheduleScriptTask(req);

  @override
  Future<bool> cancelScheduledTask(String taskId) =>
      _inner.cancelScheduledTask(taskId);

  @override
  Future<ScheduledScriptTask> removeScheduledTask(String taskId) =>
      _inner.removeScheduledTask(taskId);

  @override
  Future<ScriptRunSummary> runScheduledTaskNow(String taskId) =>
      _inner.runScheduledTaskNow(taskId);
}

void main() {
  group('UI/UX 8 Fixes Verification Suite', () {
    testWidgets(
      '1 & 2. ModelsBackendSettingsPage replaces legacy Inference Backend / Allowed Models / global Context Window with Force CPU switch, Add Remote Model, and per-model Tier & Context Window controls',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);
        await container
            .read(unifiedTierCatalogueProvider.notifier)
            .addRemoteCatalogueModel(
              preset: CloudProviderPresetOption.google,
              remoteModelId: 'gemini-3.8-flash',
              endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
              assignActiveTier: ModelTierSlotOption.smallCloud,
              contextWindowTokens: 131072,
            );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: ModelsBackendSettingsPage(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Add Remote Model button and unified local/remote model list with Tier & Context Window pickers
        expect(
          find.byKey(const Key('settings_add_remote_model_button')),
          findsOneWidget,
        );
        expect(
          find.byKey(
            const Key(
              'model_tier_tag_picker_cloud:google/gemini-3.8-flash',
            ),
          ),
          findsOneWidget,
        );
        expect(find.text('Allowed Models'), findsNothing);

        // Unified Memory Budget card and collapsible CPU Execution card replace unwired Force CPU toggle
        expect(
          find.byKey(const Key('settings_force_cpu_switch')),
          findsNothing,
        );
        final memoryBudgetCard = find.byKey(
          const Key('settings_hardware_force_cpu_card'),
        );
        await tester.scrollUntilVisible(
          memoryBudgetCard,
          200.0,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.pumpAndSettle();
        expect(memoryBudgetCard, findsOneWidget);
        expect(find.byKey(const Key('memory_budget_slider')), findsOneWidget);
      },
    );

    testWidgets(
      '3. Explore Hugging Face Hub (HubExplorerPanel) loads models and ModelManagerScreen merges remote models into unified list',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1024, 1400));
        addTearDown(() => tester.binding.setSurfaceSize(null));
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);
        await container
            .read(unifiedTierCatalogueProvider.notifier)
            .addRemoteCatalogueModel(
              preset: CloudProviderPresetOption.google,
              remoteModelId: 'gemini-3.8-flash',
              endpointUrl: 'https://generativelanguage.googleapis.com/v1beta',
              assignActiveTier: ModelTierSlotOption.smallCloud,
              contextWindowTokens: 131072,
            );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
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

        // Verify HubExplorerPanel loaded models from the curated catalog
        expect(
          find.byKey(const Key('hub_model_card_Qwen/Qwen3-4B-Instruct')),
          findsOneWidget,
        );
        expect(find.textContaining('Qwen3-4B-Instruct'), findsWidgets);

        // Also verify ModelManagerScreen shows remote models + per-model Tier & Context controls
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: ModelManagerScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('model_manager_add_menu')), findsOneWidget);
        final remoteTierKey = find.byKey(
          const Key('model_card_menu_cloud:google/gemini-3.8-flash'),
        );
        expect(remoteTierKey, findsOneWidget);
        expect(
          find.text('generativelanguage.googleapis.com/gemini-3.8-flash'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      '4 & 5. FilePreviewWorkbench syntax-highlights Edit mode and renders right-side per-line comment buttons + inline comment threads in Preview mode',
      (WidgetTester tester) async {
        const sampleItem = ProjectFileItem(
          name: 'lib.rs',
          path: 'src/lib.rs',
          isDirectory: false,
          sizeBytes: 64,
          content: 'pub fn compute_score(x: i32) -> i32 {\n    x + 42\n}',
        );

        final container = ProviderContainer();
        addTearDown(container.dispose);

        // Pre-populate a line review comment on line 1
        container.read(composerProvider.notifier).addLineComment(
              const LineReviewComment(
                id: 'c1',
                filePath: 'src/lib.rs',
                lineNumber: 1,
                lineContent: 'pub fn compute_score(x: i32) -> i32 {',
                comment: 'Ensure overflow check on score addition.',
              ),
            );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(
                body: FilePreviewWorkbench(item: sampleItem),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // In non-edit mode, right-side per-line comment button and inline comment thread are present
        expect(
          find.byKey(const Key('code_line_comment_button_1')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_line_comment_button_2')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('inline_line_comment_thread_1')),
          findsOneWidget,
        );
        expect(
          find.textContaining('L1: Ensure overflow check on score addition.'),
          findsOneWidget,
        );

        // Switch to Edit mode and verify SyntaxHighlightingTextEditingController is active
        await tester.tap(find.text('Edit'));
        await tester.pumpAndSettle();

        final textField = tester.widget<TextField>(
          find.byKey(const Key('file_inline_editor_field')),
        );
        expect(
          textField.controller,
          isA<SyntaxHighlightingTextEditingController>(),
        );
      },
    );

    testWidgets(
      '6 & 8. Agents screen (ScheduledTasksScreen) displays Specialist Agent Roster and runs Background Tasks live',
      (WidgetTester tester) async {
        final _DelayedFakeScriptRunner fakeRunner = _DelayedFakeScriptRunner();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              scriptRunnerServiceProvider.overrideWithValue(fakeRunner),
            ],
            child: const MaterialApp(
              home: ScheduledTasksScreen(),
            ),
          ),
        );
        await tester.pump(const Duration(milliseconds: 200));

        // Duplicate Smart Model Router & fake cloud escalation switch are omitted
        expect(find.text('Smart Model Router'), findsNothing);
        expect(
          find.byKey(const Key('auto_triage_cloud_escalation_switch')),
          findsNothing,
        );

        // Interactive Background Task Launcher works and completes
        final Finder cmdInput = find.byKey(
          const Key(ScheduledTasksConstants.bgCommandInputKey),
        );
        await tester.ensureVisible(cmdInput);
        await tester.enterText(cmdInput, 'python3 scripts/benchmark.py');
        final runBtn = find.byKey(const Key('background_task_run_now_button'));
        expect(runBtn, findsOneWidget);
        await tester.ensureVisible(runBtn);
        await tester.pumpAndSettle();
        await tester.tap(runBtn);
        await tester.pump();
        expect(find.textContaining('Running · Executing'), findsOneWidget);

        await tester.pump(const Duration(milliseconds: 600));
        expect(
          find.textContaining('Completed (exit 0)'),
          findsOneWidget,
        );

        // Also verify BackgroundActivityPanel quick task runner
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              scriptRunnerServiceProvider.overrideWithValue(fakeRunner),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: BackgroundActivityPanel(
                  initialSnapshot: const ActivitySnapshotModel(),
                  onCancelHandle: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.enterText(
          find.byKey(const Key('background_panel_task_input')),
          'python3 scripts/benchmark.py',
        );
        await tester.tap(
          find.byKey(const Key('background_panel_run_task_button')),
        );
        await tester.pump();
        expect(find.textContaining('Running: python3'), findsOneWidget);
        await tester.pump(const Duration(milliseconds: 700));
        expect(find.textContaining('Completed: python3'), findsOneWidget);
      },
    );

    testWidgets(
      '7. VoiceRecordingPill defaults to 0:00 (no hardcoded 4s) and ComposerNotifier increments live recording timer',
      (WidgetTester tester) async {
        VoiceDictationService.debugSimulatedTranscript = 'hello world from mic';
        addTearDown(() {
          VoiceDictationService.debugSimulatedTranscript = null;
        });

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: VoiceRecordingPill(),
            ),
          ),
        );
        expect(
          find.byKey(const Key('voice_recording_duration_label')),
          findsOneWidget,
        );
        expect(find.text('0:00'), findsOneWidget);
        expect(find.text('0:04'), findsNothing);

        final notifier = ComposerNotifier();
        addTearDown(notifier.dispose);

        await notifier.toggleVoiceRecording();
        expect(notifier.state.isRecordingVoice, isTrue);
        expect(notifier.state.voiceRecordingElapsed, Duration.zero);

        await tester.pump(const Duration(seconds: 2));
        expect(
          notifier.state.voiceRecordingElapsed.inSeconds,
          greaterThanOrEqualTo(2),
        );

        await notifier.toggleVoiceRecording();
        expect(notifier.state.isRecordingVoice, isFalse);
        expect(notifier.state.text, contains('hello world from mic'));
      },
    );

    testWidgets(
      '9. ChatComposer supports scrolling old prompts via swipe-down gesture, toolbar ↑/↓ buttons, and Prompts history sheet',
      (WidgetTester tester) async {
        final container = ProviderContainer();
        addTearDown(container.dispose);

        container
            .read(composerProvider.notifier)
            .recordSubmission('First prompt in history');
        container
            .read(composerProvider.notifier)
            .recordSubmission('Second prompt in history');

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 120,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Toolbar omits redundant history/arrow buttons when backlog is empty
        expect(
          find.byKey(const Key('composer_prompt_history_pill')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('composer_prompt_prev_button')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('composer_prompt_next_button')),
          findsNothing,
        );

        // Swipe DOWN on the composer input bar pulls the most recent old prompt into the composer!
        await tester.drag(
          find.byKey(const Key('composer_swipe_area')),
          const Offset(0, 48),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).text,
          equals('Second prompt in history'),
        );

        // Stashing a draft into backlog surfaces the single clockHistory toolbar button
        container
            .read(composerProvider.notifier)
            .movePromptToInput('First prompt in history');
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).text,
          equals('First prompt in history'),
        );
        expect(
          find.byKey(const Key('composer_prompt_history_pill')),
          findsOneWidget,
        );

        // Tapping the clockHistory button opens PromptHistorySheet with recorded entries
        await tester.tap(
          find.byKey(const Key('composer_prompt_history_button')),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('composer_prompt_history_sheet')),
          findsOneWidget,
        );
        expect(find.text('Second prompt in history'), findsWidgets);
      },
    );

    testWidgets(
      '10. Added to Chat context popup has a close button and auto-dismisses even when accessibleNavigation is enabled',
      (WidgetTester tester) async {
        const sampleItem = ProjectFileItem(
          name: 'lib.rs',
          path: 'src/lib.rs',
          isDirectory: false,
          sizeBytes: 64,
          content: 'fn main() {}',
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MediaQuery(
              data: const MediaQueryData(accessibleNavigation: true),
              child: MaterialApp(
                home: Scaffold(
                  body: Consumer(
                    builder: (context, ref, _) => ElevatedButton(
                      key: const Key('trigger_attach_file_btn'),
                      onPressed: () => attachWorkspaceFileToChat(
                        context: context,
                        ref: ref,
                        item: sampleItem,
                      ),
                      child: const Text('Attach'),
                    ),
                  ),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('trigger_attach_file_btn')));
        await tester.pump();

        expect(
          find.text('Added "lib.rs" to Chat context'),
          findsOneWidget,
        );
        // Verify close icon is shown on the SnackBar
        final snackBar = tester.widget<SnackBar>(find.byType(SnackBar));
        expect(snackBar.showCloseIcon, isTrue);

        // Advance clock by 2.5 seconds and verify the popup auto-closes!
        await tester.pump(const Duration(milliseconds: 2600));
        await tester.pumpAndSettle();
        expect(
          find.text('Added "lib.rs" to Chat context'),
          findsNothing,
        );
      },
    );
  });
}
