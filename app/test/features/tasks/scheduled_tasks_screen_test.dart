import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/tasks/domain/automation_agent_handoff.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/schedule_script_dialog.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';

import 'fake_script_runner_service.dart';

const String _taskId = 'sst_seed';
const String _taskLabel = 'nightly report';

const RunScriptRequest _script = RunScriptRequest(
  rootId: 'sandbox',
  relPath: 'report.py',
  runner: ScriptRunner.embeddedPython,
  args: <String>[],
);

ScheduledScriptTask _seedTask() => ScheduledScriptTask(
      taskId: _taskId,
      label: _taskLabel,
      script: _script,
      spec: const ScheduleSpec.cron(expr: '0 9 * * *'),
      fireAtUnixMs: FakeScriptRunnerService.fixedNowMs,
      state: const ScheduledTaskState.armed(),
      createdAtMs: FakeScriptRunnerService.fixedNowMs,
      firedCount: 0,
      lastRun: null,
    );

Future<ProviderContainer> _pumpScreen(
  WidgetTester tester,
  ScriptRunnerService service,
) async {
  final container = ProviderContainer(
    overrides: <Override>[
      scriptRunnerServiceProvider.overrideWithValue(service),
    ],
  );
  addTearDown(container.dispose);
  await tester.pumpWidget(
    UncontrolledProviderScope(
      container: container,
      child: const MaterialApp(home: ScheduledTasksScreen()),
    ),
  );
  await tester.pumpAndSettle();
  return container;
}

void main() {
  group('ScheduledTasksScreen', () {
    testWidgets('starts the scheduler and lists persisted tasks', (
      tester,
    ) async {
      final service = FakeScriptRunnerService(
        caps: embeddedOnlyCaps,
        eventsFor: (request) => const <ScriptRunEvent>[],
        initialTasks: <ScheduledScriptTask>[_seedTask()],
      );
      await _pumpScreen(tester, service);

      expect(service.schedulerStarts, equals(1));
      expect(find.byKey(const Key('scheduled_tasks_list')), findsOneWidget);
      expect(find.text(_taskLabel), findsOneWidget);
      expect(
        find.descendant(
          of: find.byKey(const Key('scheduled_task_state_$_taskId')),
          matching: find.text(ScheduledTaskStatePresentation.armed.label),
        ),
        findsOneWidget,
      );
      expect(find.textContaining('cron 0 9 * * *'), findsOneWidget);
    });

    testWidgets('run now, cancel and remove round-trip through the service', (
      tester,
    ) async {
      final service = FakeScriptRunnerService(
        caps: embeddedOnlyCaps,
        eventsFor: (request) => const <ScriptRunEvent>[],
        initialTasks: <ScheduledScriptTask>[_seedTask()],
      );
      await _pumpScreen(tester, service);

      final runNowBtn =
          find.byKey(const Key('scheduled_task_run_now_$_taskId'));
      await tester.ensureVisible(runNowBtn);
      await tester.pumpAndSettle();
      await tester.tap(runNowBtn);
      await tester.pumpAndSettle();
      expect(service.tasks.single.firedCount, equals(1));
      expect(
        find.byKey(const Key('scheduled_task_last_run_$_taskId')),
        findsOneWidget,
      );
      expect(
        find.textContaining(
          'exit ${FakeScriptRunnerService.fixedRunExitCode} in '
          '${FakeScriptRunnerService.fixedRunDurationMs} ms',
        ),
        findsOneWidget,
      );

      final cancelBtn = find.byKey(const Key('scheduled_task_cancel_$_taskId'));
      await tester.ensureVisible(cancelBtn);
      await tester.pumpAndSettle();
      await tester.tap(cancelBtn);
      await tester.pumpAndSettle();
      expect(service.tasks.single.state, isA<ScheduledTaskState_Disarmed>());
      expect(
        find.descendant(
          of: find.byKey(const Key('scheduled_task_state_$_taskId')),
          matching: find.text(ScheduledTaskStatePresentation.disarmed.label),
        ),
        findsOneWidget,
      );

      final removeBtn = find.byKey(const Key('scheduled_task_remove_$_taskId'));
      await tester.ensureVisible(removeBtn);
      await tester.pumpAndSettle();
      await tester.tap(removeBtn);
      await tester.pumpAndSettle();
      expect(service.tasks, isEmpty);
      expect(find.byKey(const Key('scheduled_tasks_empty')), findsOneWidget);
    });

    testWidgets('surfaces the typed unavailability of the scheduler', (
      tester,
    ) async {
      const service = UnavailableScriptRunnerService(
        ScriptRunnerUnavailableReason.demoMode,
      );
      await _pumpScreen(tester, service);

      final errorCard = find.byKey(const Key('scheduled_tasks_error'));
      await tester.ensureVisible(errorCard);
      await tester.pumpAndSettle();
      expect(errorCard, findsOneWidget);
      expect(
        find.descendant(
          of: errorCard,
          matching: find.textContaining(
            ScriptRunnerUnavailableReason.demoMode.message,
          ),
        ),
        findsOneWidget,
      );
    });

    testWidgets(
      'Primary Create with agent routes to Chat and Manual schedule dialog persists a task',
      (tester) async {
        final service = SandboxScriptRunnerService();
        final container = await _pumpScreen(tester, service);

        expect(find.byKey(const Key('scheduled_tasks_empty')), findsOneWidget);
        final agentBtn = find.byKey(
          const Key('scheduled_tasks_empty_add_button'),
        );
        expect(agentBtn, findsOneWidget);
        await tester.ensureVisible(agentBtn);
        await tester.pumpAndSettle();
        await tester.tap(agentBtn);
        await tester.pumpAndSettle();

        expect(
          container.read(composerProvider).text,
          equals(AutomationAgentHandoff.genericAutomationPrompt),
        );
        expect(
          container.read(routerProvider).currentRoute,
          equals(AppRoute.chat),
        );

        final manualBtn = find.byKey(
          const Key('scheduled_tasks_manual_add_button'),
        );
        expect(manualBtn, findsOneWidget);
        await tester.ensureVisible(manualBtn);
        await tester.pumpAndSettle();
        await tester.tap(manualBtn);
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('schedule_script_dialog')), findsOneWidget);

        await tester.enterText(
          find.byKey(const Key('schedule_script_path_field')),
          'audit_check.py',
        );
        await tester.enterText(
          find.byKey(const Key('schedule_label_field')),
          'Hourly Audit Check',
        );
        await tester.tap(find.byKey(const Key('schedule_submit_button')));
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('scheduled_tasks_list')), findsOneWidget);
        expect(find.text('Hourly Audit Check'), findsOneWidget);
      },
    );
  });

  group('ScheduleScriptDialog', () {
    testWidgets('returns a delay request with the entered values', (
      tester,
    ) async {
      ScheduleScriptRequest? result;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) => FilledButton(
                key: const Key('open_dialog'),
                onPressed: () async {
                  result = await ScheduleScriptDialog.show(context, _script);
                },
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_dialog')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('schedule_script_dialog')), findsOneWidget);

      await tester.enterText(
        find.byKey(const Key('schedule_label_field')),
        'quick run',
      );
      await tester.enterText(
        find.byKey(const Key('schedule_delay_field')),
        '90',
      );
      await tester.tap(find.byKey(const Key('schedule_submit_button')));
      await tester.pumpAndSettle();

      final request = result;
      expect(request, isNotNull);
      expect(request!.label, equals('quick run'));
      expect(request.script, equals(_script));
      expect(
        request.spec,
        equals(ScheduleSpec.delaySeconds(seconds: BigInt.from(90))),
      );
    });

    testWidgets('rejects malformed cron expressions', (tester) async {
      ScheduleScriptRequest? result;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (context) => FilledButton(
                key: const Key('open_dialog'),
                onPressed: () async {
                  result = await ScheduleScriptDialog.show(context, _script);
                },
                child: const Text('open'),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byKey(const Key('open_dialog')));
      await tester.pumpAndSettle();

      await tester.tap(find.text(ScheduleMode.cron.label));
      await tester.pumpAndSettle();
      await tester.enterText(
        find.byKey(const Key('schedule_cron_field')),
        '* * *',
      );
      await tester.tap(find.byKey(const Key('schedule_submit_button')));
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('schedule_script_dialog')), findsOneWidget);
      expect(
        find.text('Cron expressions need exactly 5 fields'),
        findsOneWidget,
      );
      expect(result, isNull);
    });
  });

  group('AutoTriageRouterCard & describeScheduleSpec regressions', () {
    test(
        'describeScheduleSpec does not duplicate (cron ...) on raw cron fallbacks',
        () {
      expect(
        describeScheduleSpec(const ScheduleSpec.cron(expr: '0 9 * * 1')),
        equals('Cron 0 9 * * 1'),
      );
      expect(
        describeScheduleSpec(const ScheduleSpec.cron(expr: '0 9 * * *')),
        equals('Daily 09:00 UTC (cron 0 9 * * *)'),
      );
    });

    testWidgets(
      'AutoTriageRouterCard shows Auto when tier slot is unassigned and assigned model ID when set',
      (tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: AutoTriageRouterCard(
                activeTierRoster: const <ModelTierSlotOption, String?>{
                  ModelTierSlotOption.tiny: null,
                  ModelTierSlotOption.small: 'qwen2.5-coder-3b',
                  ModelTierSlotOption.medium: null,
                  ModelTierSlotOption.large: null,
                  ModelTierSlotOption.xlarge: null,
                },
                cleanMainModelName: 'mock-35b-multimodal',
                localCandidateIds: const <String>[
                  'mock-35b-multimodal',
                  'qwen2.5-coder-3b',
                ],
                contextLengthFor: (_) => 32768,
                onSelectTierModel: (_, __) {},
                allowCloudEscalation: false,
                cloudEscalationModel: 'gemini-3.8-flash',
                onCloudEscalationChanged: (_) {},
              ),
            ),
          ),
        );

        expect(find.text('Tiny · Auto'), findsOneWidget);
        expect(find.text('Small · qwen2.5-coder-3b'), findsOneWidget);
        expect(find.text('Medium · Auto'), findsOneWidget);
        expect(find.text('Large · Auto'), findsOneWidget);
        expect(find.text('XLarge · Auto'), findsOneWidget);
        expect(find.textContaining('mock-35b-multimodal'), findsNothing);
      },
    );
  });
}
