import 'dart:async';

import 'package:ferrislm_app/src/core/constants/background_activity_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/features/activity/background_activity_panel.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

const List<Size> _kViewports = <Size>[
  Size(390, 844),
  Size(800, 1280),
  Size(1440, 900),
];

void main() {
  testWidgets(
    'BackgroundActivityPanel renders tasks, subagents, timers, goals, parked turn and fires cancel callbacks',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1200, 1600);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final cancelledHandles = <String>[];
      final streamController = StreamController<ActivitySnapshotModel>();
      addTearDown(streamController.close);

      const initial = ActivitySnapshotModel(
        tasks: <ActivityTaskItem>[
          ActivityTaskItem(
            taskId: 'task_0001',
            toolName: 'shell',
            stateLabel: 'running',
            headline: 'cargo check -p flm-agent',
            scriptDescription: 'cargo check --all-targets',
            cwd: '/workspace/edge0-rs',
            ramUsedBytes: 67108864,
          ),
        ],
        subagents: <ActivitySubagentItem>[
          ActivitySubagentItem(
            subagentRunId: 'sub_0123456789abcdef',
            role: 'researcher',
            modelId: 'edge0-8b',
            stepsCompleted: 2,
            maxSteps: 8,
            isActive: true,
            lastToolCall: 'read_file(src/lib.rs)',
          ),
        ],
        timers: <ActivityTimerItem>[
          ActivityTimerItem(
            timerId: 'tmr_0001',
            prompt: 'Check deployment status',
            fireAtUnixMs: 1700060000,
            isArmed: true,
          ),
        ],
        goals: <ActivityGoalItem>[
          ActivityGoalItem(
            goalId: 'goal_l72',
            statement: 'Complete L72 background activity panel',
            iteration: 1,
            maxIterations: 4,
            lastVerdict: 'NotYetMet',
          ),
        ],
        parked: ActivityParkedTurnItem(
          runId: 'run_main',
          pendingHandles: <String>['task_0001', 'sub_0123456789abcdef'],
          wakePolicy: 'any',
          nextCheckInAtMs: 1700050000,
        ),
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: BackgroundActivityPanel(
              initialSnapshot: initial,
              snapshotStream: streamController.stream,
              onCancelHandle: cancelledHandles.add,
            ),
          ),
        ),
      );

      // Headline is primary title; subtitle has scriptDescription, cwd, and formatted RAM
      expect(find.text('cargo check -p flm-agent'), findsOneWidget);
      expect(
        find.text('cargo check --all-targets • /workspace/edge0-rs • 64.0 MB'),
        findsOneWidget,
      );

      // Subagent shows role + effectiveHandle instead of raw subagentRunId, plus lastToolCall
      expect(find.text('researcher (@researcher)'), findsOneWidget);
      expect(find.textContaining('read_file(src/lib.rs)'), findsOneWidget);

      // Timer shows only 1 status icon (no duplicate inside _buildStatusBadge)
      expect(find.text('tmr_0001'), findsOneWidget);

      // Goal formats NotYetMet -> In progress
      expect(
        find.text('Complete L72 background activity panel'),
        findsOneWidget,
      );
      expect(find.text('Iteration 1/4 • In progress'), findsOneWidget);

      // Parked turn card shows concise 'Waiting' title + 'Resume' action without leaking raw (run_main)
      expect(find.byKey(const Key('parked_turn_card')), findsOneWidget);
      expect(find.text('Waiting'), findsOneWidget);
      expect(find.text('Resume'), findsOneWidget);
      expect(find.text('Turn Parked'), findsNothing);
      expect(find.textContaining('run_main'), findsNothing);

      await tester.tap(find.byKey(const Key('cancel_handle_task_0001')));
      await tester.tap(
        find.byKey(const Key('cancel_handle_sub_0123456789abcdef')),
      );
      await tester.tap(find.byKey(const Key('cancel_handle_tmr_0001')));
      await tester.tap(find.byKey(const Key('cancel_handle_parked')));

      expect(
        cancelledHandles,
        equals(<String>[
          'task_0001',
          'sub_0123456789abcdef',
          'tmr_0001',
          'run_main',
        ]),
      );

      // Stream live update removing cancelled handles
      streamController.add(const ActivitySnapshotModel());
      await tester.pump();

      expect(find.text('cargo check -p flm-agent'), findsNothing);
      expect(find.byKey(const Key('parked_turn_card')), findsNothing);
    },
  );

  test(
    'ActivitySnapshotModel safely parses num/double fields and formats verdicts & completed tasks',
    () {
      final ActivitySnapshotModel parsed = ActivitySnapshotModel.fromJson(
        <String, dynamic>{
          'tasks': <Map<String, dynamic>>[
            <String, dynamic>{
              'task_id': 'task_num',
              'tool_name': 'background_shell',
              'state': 'completed',
              'headline': '',
              'script_description': 'pytest -q',
              'cwd': '/tmp/work',
              'ram_used_bytes': 1048576.0,
            },
          ],
          'subagents': <Map<String, dynamic>>[
            <String, dynamic>{
              'subagent_run_id': 'sub_num',
              'role': '',
              'model_id': 'edge0-8b',
              'steps_completed': 4.0,
              'max_steps': 12.0,
              'tokens_generated': 256.8,
              'live_delta_preview': 'Analyzing AST nodes...',
            },
          ],
          'timers': <Map<String, dynamic>>[
            <String, dynamic>{
              'timer_id': 'tmr_num',
              'prompt': 'Run health check',
              'fire_at_unix_ms': 1700060000.0,
              'is_armed': true,
            },
          ],
          'goals': <Map<String, dynamic>>[
            <String, dynamic>{
              'goal_id': 'goal_num',
              'statement': 'Pass all tests',
              'iteration': 3.0,
              'max_iterations': 5.0,
              'last_verdict': 'Met',
            },
          ],
          'parked': <String, dynamic>{
            'run_id': '',
            'pending_handles': <String>['task_num'],
            'wake_policy': 'WaitAll',
            'next_check_in_at_ms': 1700050000.0,
          },
        },
      );

      expect(parsed.tasks.single.ramUsedBytes, equals(1048576));
      expect(
        formatActivityTaskSubtitle(parsed.tasks.single),
        equals('pytest -q • /tmp/work • 1.0 MB'),
      );
      expect(parsed.subagents.single.stepsCompleted, equals(4));
      expect(parsed.subagents.single.maxSteps, equals(12));
      expect(parsed.subagents.single.tokensGenerated, equals(256));
      expect(
        ActivitySubagentTile.formatTitle(parsed.subagents.single),
        equals('@worker'),
      );
      expect(
        ActivitySubagentTile.formatSubtitle(parsed.subagents.single),
        contains('Analyzing AST nodes...'),
      );
      expect(parsed.timers.single.fireAtUnixMs, equals(1700060000));
      expect(parsed.goals.single.iteration, equals(3));
      expect(parsed.goals.single.maxIterations, equals(5));
      expect(
        ActivityGoalTile.formatVerdict(parsed.goals.single.lastVerdict),
        equals('Completed'),
      );
      expect(parsed.parked!.nextCheckInAtMs, equals(1700050000));
    },
  );

  for (final Size viewport in _kViewports) {
    testWidgets(
      'BackgroundActivityPanel keeps count pills on a single row, filters by cwd/scriptDescription/activeNestedTool, and hides Stop All when filtered list is empty at ${viewport.width.toInt()}x${viewport.height.toInt()}',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(viewport);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        const ActivitySnapshotModel snapshot = ActivitySnapshotModel(
          tasks: <ActivityTaskItem>[
            ActivityTaskItem(
              taskId: 'task_1',
              toolName: 'background_shell',
              stateLabel: 'completed',
              headline: 'Build release binary',
              scriptDescription: 'cargo build --release',
              cwd: '/workspace/crates/flm-cli',
              activeNestedTool: 'rustc_wrapper',
              ramUsedBytes: 134217728,
            ),
          ],
          subagents: <ActivitySubagentItem>[
            ActivitySubagentItem(
              subagentRunId: 'sub_1',
              role: 'Verifier',
              modelId: 'edge0-8b',
              stepsCompleted: 3,
              maxSteps: 6,
              isActive: true,
              liveDeltaPreview: 'Checking invariants',
            ),
          ],
          timers: <ActivityTimerItem>[
            ActivityTimerItem(
              timerId: 'tmr_1',
              description: 'Hourly Sync',
              prompt: 'Sync remote branches',
              fireAtUnixMs: 1700060000,
              isArmed: true,
              enabled: true,
            ),
          ],
          goals: <ActivityGoalItem>[
            ActivityGoalItem(
              goalId: 'goal_1',
              statement: 'Zero warnings across workspace',
              iteration: 4,
              maxIterations: 4,
              lastVerdict: 'Met',
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: MediaQuery(
              data: MediaQueryData(size: viewport),
              child: Scaffold(
                body: BackgroundActivityPanel(
                  expandFullWidth: true,
                  initialSnapshot: snapshot,
                  onCancelHandle: (_) {},
                  onCancelAllTasks: () {},
                  onCancelAllSubagents: () {},
                  onUnregisterAllTimers: () {},
                  onToggleTimerEnabled: (_, __) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);

        // All 4 count pills sit on a single horizontal row (never wrapping)
        final Finder pillFinder = find.byType(ActivityMetricPill);
        expect(pillFinder, findsNWidgets(4));
        final double firstPillDy = tester.getTopLeft(pillFinder.at(0)).dy;
        for (int i = 1; i < 4; i++) {
          expect(
            (tester.getTopLeft(pillFinder.at(i)).dy - firstPillDy).abs(),
            lessThan(1.0),
          );
        }

        // Completed task uses ThemeConstants.rustSuccess
        final Icon completedTaskIcon = tester.widget<Icon>(
          find.byIcon(Icons.check_circle_outline_rounded),
        );
        expect(completedTaskIcon.color, equals(ThemeConstants.rustSuccess));

        // Filter by cwd, scriptDescription, and activeNestedTool
        final Finder searchField =
            find.byKey(const Key(BackgroundActivityConstants.searchFieldKey));
        await tester.enterText(searchField, 'rustc_wrapper');
        await tester.pump();

        expect(find.text('Build release binary'), findsOneWidget);
        // Tasks section is non-empty -> Stop All button shown for tasks,
        // but Subagents & Timers filtered lists are empty -> their Stop All / Pause All buttons are hidden
        expect(
          find.byKey(
            const Key(BackgroundActivityConstants.cancelAllTasksButtonKey),
          ),
          findsOneWidget,
        );
        expect(
          find.byKey(
            const Key(BackgroundActivityConstants.cancelAllSubagentsButtonKey),
          ),
          findsNothing,
        );
        expect(
          find.byKey(
            const Key(BackgroundActivityConstants.unregisterAllTimersButtonKey),
          ),
          findsNothing,
        );
      },
    );
  }
}
