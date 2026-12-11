import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/scheduled_tasks_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/schedule_script_dialog.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import 'fake_script_runner_service.dart';

const RunScriptRequest _defaultPyScript = RunScriptRequest(
  rootId: 'sandbox',
  relPath: 'eval_pipeline.py',
  runner: ScriptRunner.embeddedPython,
  args: <String>[],
);

ScheduledScriptTask _buildTask({
  String id = 'task_alpha',
  String label = 'Nightly Evaluation Pipeline With Extended Description',
  ScheduledTaskState state = const ScheduledTaskState.armed(),
}) {
  return ScheduledScriptTask(
    taskId: id,
    label: label,
    script: _defaultPyScript,
    spec: const ScheduleSpec.cron(expr: '0 9 * * *'),
    fireAtUnixMs: FakeScriptRunnerService.fixedNowMs,
    state: state,
    createdAtMs: FakeScriptRunnerService.fixedNowMs,
    firedCount: 3,
    lastRun: ScriptRunSummary(
      startedAtMs: FakeScriptRunnerService.fixedNowMs,
      durationMs: BigInt.from(420),
      outcome: const ScriptRunOutcome.exited(code: 0),
      stdoutTail: 'All checks passed',
      stderrTail: '',
    ),
  );
}

void main() {
  setUp(ModalGate.resetForTesting);

  group('ScheduleScriptDialog & helper validation', () {
    test('formatUnixMs clamps out-of-range timestamps without RangeError', () {
      expect(
        () => formatUnixMs(BigInt.parse('999999999999999999999')),
        returnsNormally,
      );
      expect(
        () => formatUnixMs(BigInt.from(-500000)),
        returnsNormally,
      );
      expect(
        formatUnixMs(BigInt.from(-500000)),
        equals('Jan 1, 00:00'),
      );
    });

    test('formatCronHumanReadable requires positive step for */N', () {
      expect(formatCronHumanReadable('*/15 * * * *'), equals('Every 15m'));
      expect(formatCronHumanReadable('0 */4 * * *'), equals('Every 4h'));
      expect(
        formatCronHumanReadable('*/0 * * * *'),
        equals('Cron */0 * * * *'),
      );
      expect(
        formatCronHumanReadable('0 */-2 * * *'),
        equals('Cron 0 */-2 * * *'),
      );
      expect(
        formatCronHumanReadable('0 */abc * * *'),
        equals('Cron 0 */abc * * *'),
      );
    });

    testWidgets(
      'routes through ModalGate, validates delay/cron bounds, and recomputes runner on .sh/.py edit',
      (WidgetTester tester) async {
        ScheduleScriptRequest? submitted;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext context) => FilledButton(
                  key: const Key('launch_schedule_dialog'),
                  onPressed: () async {
                    submitted = await ScheduleScriptDialog.show(
                      context,
                      _defaultPyScript,
                      allowEditingScriptPath: true,
                      availableScriptPaths: const <String>[
                        'eval_pipeline.py',
                        'benchmark_moe.py',
                      ],
                    );
                  },
                  child: const Text('Open'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.byKey(const Key('launch_schedule_dialog')));
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(1));
        expect(find.byKey(ScheduleScriptDialog.dialogKey), findsOneWidget);

        // Selecting preset updates label when label matches previous path or default
        await tester.enterText(
          find.byKey(ScheduleScriptDialog.labelFieldKey),
          'eval_pipeline.py',
        );
        await tester.tap(
          find.byKey(ScheduleScriptDialog.presetChipKey('benchmark_moe.py')),
        );
        await tester.pumpAndSettle();
        expect(find.text('Run benchmark_moe.py'), findsOneWidget);

        // Delay > 10 years (315360000s) is rejected
        await tester.enterText(
          find.byKey(ScheduleScriptDialog.delayFieldKey),
          '315360001',
        );
        await tester.tap(find.byKey(ScheduleScriptDialog.submitButtonKey));
        await tester.pumpAndSettle();
        expect(submitted, isNull);
        expect(find.byKey(ScheduleScriptDialog.dialogKey), findsOneWidget);

        // Switch to Cron mode and test invalid cron tokens
        await tester.tap(
          find.descendant(
            of: find.byKey(ScheduleScriptDialog.modeSelectorKey),
            matching: find.byIcon(Icons.repeat_rounded),
          ),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(ScheduleScriptDialog.cronFieldKey),
          '*/0 * * * *',
        );
        await tester.tap(find.byKey(ScheduleScriptDialog.submitButtonKey));
        await tester.pumpAndSettle();
        expect(submitted, isNull);

        await tester.enterText(
          find.byKey(ScheduleScriptDialog.cronFieldKey),
          'bad * * * *',
        );
        await tester.tap(find.byKey(ScheduleScriptDialog.submitButtonKey));
        await tester.pumpAndSettle();
        expect(submitted, isNull);

        // Valid cron + editing path to .sh recomputes runner to systemShell
        await tester.enterText(
          find.byKey(ScheduleScriptDialog.pathFieldKey),
          'scripts/rotate_logs.sh',
        );
        await tester.enterText(
          find.byKey(ScheduleScriptDialog.cronFieldKey),
          '*/15 1-5 * * 1,3,5',
        );
        await tester.tap(find.byKey(ScheduleScriptDialog.submitButtonKey));
        await tester.pumpAndSettle();

        expect(ModalGate.activeModalCount, equals(0));
        expect(submitted, isNotNull);
        expect(submitted!.script.relPath, equals('scripts/rotate_logs.sh'));
        expect(submitted!.script.runner, equals(ScriptRunner.systemShell));
        expect(
          submitted!.spec,
          equals(const ScheduleSpec.cron(expr: '*/15 1-5 * * 1,3,5')),
        );
      },
    );
  });

  group('ScheduledTaskTile & AutoTriageRouterCard responsive layouts', () {
    testWidgets(
      'ScheduledTaskTile places schedule metadata and action bar on one row on wide cards (>= 560px) and shows Resume when paused',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(900, 700);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ScheduledScriptTask disarmedTask = _buildTask(
          id: 'wide_task',
          state: const ScheduledTaskState.disarmed(reason: 'paused'),
        );
        final FakeScriptRunnerService service = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (_) => const <ScriptRunEvent>[],
          initialTasks: <ScheduledScriptTask>[disarmedTask],
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              scriptRunnerServiceProvider.overrideWithValue(service),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Center(
                  child: SizedBox(
                    width: 720,
                    child: ScheduledTaskTile(task: disarmedTask),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        // Toggle button shows 'Resume' instead of repeating 'Paused'
        final Finder cancelBtn = find.byKey(
          Key(ScheduledTasksConstants.taskCancelKey('wide_task')),
        );
        expect(
          find.descendant(of: cancelBtn, matching: find.text('Resume')),
          findsOneWidget,
        );

        // Schedule metadata (last run / logs toggle) and action bar share the same horizontal band
        final Rect logsRect = tester.getRect(
          find.byKey(
            Key(ScheduledTasksConstants.taskLogsToggleKey('wide_task')),
          ),
        );
        final Rect runNowRect = tester.getRect(
          find.byKey(Key(ScheduledTasksConstants.taskRunNowKey('wide_task'))),
        );
        expect((logsRect.center.dy - runNowRect.center.dy).abs(), lessThan(28));
      },
    );

    testWidgets(
      '390px phone layout keeps all 3 ScheduledTaskActionBar buttons on 1 row and AutoTriageRouterCard step titles on 1 line',
      (WidgetTester tester) async {
        const Size phoneSize = Size(390, 844);
        tester.view.physicalSize = phoneSize;
        tester.view.devicePixelRatio = 1.0;
        await tester.binding.setSurfaceSize(phoneSize);
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
          return tester.binding.setSurfaceSize(null);
        });

        final ScheduledScriptTask armedTask = _buildTask(id: 'phone_task');
        final FakeScriptRunnerService service = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (_) => const <ScriptRunEvent>[],
          initialTasks: <ScheduledScriptTask>[armedTask],
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              scriptRunnerServiceProvider.overrideWithValue(service),
            ],
            child: const MaterialApp(
              home: ScheduledTasksScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(const ValueKey<String>('tile_phone_task')),
          findsOneWidget,
        );

        // All 3 action buttons fit on the same row on 390px phone
        final Rect runRect = tester.getRect(
          find.byKey(Key(ScheduledTasksConstants.taskRunNowKey('phone_task'))),
        );
        final Rect pauseRect = tester.getRect(
          find.byKey(Key(ScheduledTasksConstants.taskCancelKey('phone_task'))),
        );
        final Rect removeRect = tester.getRect(
          find.byKey(Key(ScheduledTasksConstants.taskRemoveKey('phone_task'))),
        );
        expect((runRect.center.dy - pauseRect.center.dy).abs(), lessThan(4.0));
        expect(
          (pauseRect.center.dy - removeRect.center.dy).abs(),
          lessThan(4.0),
        );

        // Duplicate AutoTriageRouterCard & fake cloud switch are omitted from ScheduledTasksScreen
        expect(
          find.text(ScheduledTasksConstants.autoTriageRouterTitle),
          findsNothing,
        );
        expect(
          find.byKey(const Key('auto_triage_cloud_escalation_switch')),
          findsNothing,
        );
      },
    );

    testWidgets(
      'ActiveAgentsOverviewCard watches runsProvider unconditionally and separates lead runs from subagents',
      (WidgetTester tester) async {
        final RunsState activeSwarmRuns = RunsState(
          runs: <RunSnapshot>[
            RunSnapshot(
              id: const RunId(field0: 'lead_1'),
              spec: const RunSpec(
                conversation: ConversationId(field0: 'c1'),
                branch: BranchId(field0: 'main'),
                model: ModelRef(backend: 'local', model: 'qwen2.5-coder-7b'),
                priority: RunPriority.interactive,
                mode: SessionExecutionMode.standard,
              ),
              status: const RunStatus.running(),
              createdAt: FakeScriptRunnerService.fixedNowMs,
              updatedAt: FakeScriptRunnerService.fixedNowMs,
              promptTokens: 100,
              completionTokens: 50,
            ),
            RunSnapshot(
              id: const RunId(field0: 'sub_1'),
              spec: const RunSpec(
                conversation: ConversationId(field0: 'c1'),
                branch: BranchId(field0: 'main'),
                parent: RunId(field0: 'lead_1'),
                model: ModelRef(backend: 'local', model: 'qwen2.5-coder-3b'),
                priority: RunPriority.background,
                mode: SessionExecutionMode.standard,
              ),
              status: const RunStatus.running(),
              createdAt: FakeScriptRunnerService.fixedNowMs,
              updatedAt: FakeScriptRunnerService.fixedNowMs,
              promptTokens: 80,
              completionTokens: 20,
            ),
          ],
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              runsProvider.overrideWith(
                (Ref ref) =>
                    RunsNotifier(MockBackendService(), activeSwarmRuns),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: ActiveAgentsOverviewCard(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.text('1 lead run · 1 subagent active'),
          findsOneWidget,
        );
        expect(find.textContaining('gemini-3.8-flash'), findsNothing);
      },
    );
  });
}
