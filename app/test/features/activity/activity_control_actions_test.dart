import 'package:ferrislm_app/src/features/activity/background_activity_panel.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets(
    'BackgroundActivityPanel triggers Stop Task, Stop Subagent, Pause/Resume Timer, Unregister Timer, and Stop/Unregister All controls (L73.D.3)',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1200, 1600);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final cancelledHandles = <String>[];
      final toggledTimers = <String, bool>{};
      var cancelAllTasksCalled = 0;
      var cancelAllSubagentsCalled = 0;
      var unregisterAllTimersCalled = 0;

      const snapshot = ActivitySnapshotModel(
        tasks: <ActivityTaskItem>[
          ActivityTaskItem(
            taskId: 'task_0001',
            toolName: 'python',
            stateLabel: 'running',
            headline: 'tools.spawn_subagent(...)',
            activeNestedTool: 'spawn_subagent',
            childSubagentRuns: <ActivitySubagentItem>[
              ActivitySubagentItem(
                subagentRunId: 'sub_0000000000000001',
                role: 'worker',
                modelId: 'edge0-8b',
                stepsCompleted: 1,
                maxSteps: 8,
                isActive: true,
                parentTaskId: 'task_0001',
                tokensGenerated: 142,
              ),
            ],
          ),
        ],
        subagents: <ActivitySubagentItem>[
          ActivitySubagentItem(
            subagentRunId: 'sub_0000000000000001',
            role: 'worker',
            modelId: 'edge0-8b',
            stepsCompleted: 1,
            maxSteps: 8,
            isActive: true,
            parentTaskId: 'task_0001',
            tokensGenerated: 142,
          ),
        ],
        timers: <ActivityTimerItem>[
          ActivityTimerItem(
            timerId: 'tmr_0001',
            prompt: 'Nightly audit script',
            fireAtUnixMs: 1700060000,
            isArmed: true,
            scheduleSpec: 'cron: 0 3 * * *',
            payloadKind: 'PythonScript',
            enabled: true,
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: BackgroundActivityPanel(
              initialSnapshot: snapshot,
              onCancelHandle: cancelledHandles.add,
              onCancelAllTasks: () => cancelAllTasksCalled++,
              onCancelAllSubagents: () => cancelAllSubagentsCalled++,
              onUnregisterAllTimers: () => unregisterAllTimersCalled++,
              onToggleTimerEnabled: (String timerId, bool enabled) {
                toggledTimers[timerId] = enabled;
              },
            ),
          ),
        ),
      );

      expect(find.textContaining('Nested: spawn_subagent'), findsOneWidget);
      expect(find.textContaining('142 tok'), findsOneWidget);

      await tester.tap(find.byKey(const Key('cancel_handle_task_0001')));
      await tester.tap(
        find.byKey(const Key('cancel_handle_sub_0000000000000001')),
      );
      await tester.tap(find.byKey(const Key('toggle_timer_enabled_tmr_0001')));
      await tester.tap(find.byKey(const Key('cancel_handle_tmr_0001')));
      await tester.tap(find.byKey(const Key('cancel_all_tasks_button')));
      await tester.tap(find.byKey(const Key('cancel_all_subagents_button')));
      await tester.tap(find.byKey(const Key('unregister_all_timers_button')));

      expect(
        cancelledHandles,
        equals(<String>['task_0001', 'sub_0000000000000001', 'tmr_0001']),
      );
      expect(toggledTimers['tmr_0001'], isFalse);
      expect(cancelAllTasksCalled, equals(1));
      expect(cancelAllSubagentsCalled, equals(1));
      expect(unregisterAllTimersCalled, equals(1));
    },
  );
}
