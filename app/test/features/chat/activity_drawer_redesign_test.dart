import 'package:ferrislm_app/src/core/constants/activity_drawer_constants.dart';
import 'package:ferrislm_app/src/core/constants/background_activity_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/activity/activity_drawer_view.dart';
import 'package:ferrislm_app/src/features/activity/models/activity_snapshot_model.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_card.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _conversationId = 'conv_1';

final ThemeData _darkTheme = ThemeData(
  colorScheme: ColorScheme.fromSeed(
    seedColor: ThemeConstants.primarySeedColor,
    brightness: Brightness.dark,
  ),
);

RunSnapshot _run(
  String id, {
  RunStatus status = const RunStatus.running(),
  String conversation = _conversationId,
  RunId? parent,
}) {
  return RunSnapshot(
    id: RunId(field0: id),
    spec: RunSpec(
      conversation: ConversationId(field0: conversation),
      branch: const BranchId(field0: 'b_0'),
      model: const ModelRef(
        backend: 'local',
        model: 'edge0-8b-instruct-q4-with-a-very-long-model-name',
      ),
      priority:
          parent == null ? RunPriority.interactive : RunPriority.background,
      mode: SessionExecutionMode.standard,
      parent: parent,
    ),
    status: status,
    createdAt: BigInt.from(1000),
    updatedAt: BigInt.from(1001),
    promptTokens: 50,
    completionTokens: 1234,
    tokPerSec: 24.8,
  );
}

const String _longText =
    'python3 scripts/very_long_running_maintenance_job_with_lots_of_arguments.py '
    '--input /workspace/data/really/deep/nested/path --verbose --retries 5';

/// Snapshot with tasks and timers only (no subagents / goals / parked).
const ActivitySnapshotModel _tasksAndTimers = ActivitySnapshotModel(
  tasks: <ActivityTaskItem>[
    ActivityTaskItem(
      taskId: 'task_0001',
      toolName: 'background_shell',
      stateLabel: 'running',
      headline: _longText,
    ),
  ],
  timers: <ActivityTimerItem>[
    ActivityTimerItem(
      timerId: 'tmr_0001',
      prompt: 'Nightly audit script',
      fireAtUnixMs: 0,
      isArmed: true,
      scheduleSpec: 'cron: 0 3 * * *',
      description: 'Nightly audit of the workspace and dependency tree',
    ),
  ],
);

/// Snapshot exercising every section with long strings.
const ActivitySnapshotModel _everything = ActivitySnapshotModel(
  tasks: <ActivityTaskItem>[
    ActivityTaskItem(
      taskId: 'task_0001',
      toolName: 'background_shell',
      stateLabel: 'running',
      headline: _longText,
      activeNestedTool: 'spawn_subagent_with_a_long_name',
    ),
    ActivityTaskItem(
      taskId: 'task_0002',
      toolName: 'python',
      stateLabel: 'failed',
      headline: '',
    ),
  ],
  subagents: <ActivitySubagentItem>[
    ActivitySubagentItem(
      subagentRunId: 'sub_0000000000000001',
      role: 'Senior research worker with an exceptionally long role name',
      modelId: 'edge0-8b-instruct-q4-with-a-very-long-model-name',
      stepsCompleted: 3,
      maxSteps: 16,
      isActive: true,
      tokensGenerated: 142857,
    ),
  ],
  timers: <ActivityTimerItem>[
    ActivityTimerItem(
      timerId: 'tmr_0001',
      prompt: _longText,
      fireAtUnixMs: 0,
      isArmed: true,
      scheduleSpec: 'cron: 0 3 * * * with an unusually verbose schedule',
    ),
    ActivityTimerItem(
      timerId: 'tmr_0002',
      prompt: 'Paused reminder',
      fireAtUnixMs: 0,
      isArmed: false,
      enabled: false,
    ),
  ],
  goals: <ActivityGoalItem>[
    ActivityGoalItem(
      goalId: 'goal_0001',
      statement: 'Make every single test in the workspace pass on all targets',
      iteration: 2,
      maxIterations: 8,
      lastVerdict: 'NotYetMet',
    ),
  ],
  parked: ActivityParkedTurnItem(
    runId: 'run_parked_1',
    pendingHandles: <String>['task_0001', 'sub_0000000000000001'],
    wakePolicy: 'WaitAny',
    nextCheckInAtMs: 0,
  ),
);

Widget _hostView(
  ActivityDrawerView view, {
  double width = ActivityDrawerConstants.drawerMaxWidth,
}) {
  return MaterialApp(
    theme: _darkTheme,
    home: Scaffold(
      body: Align(
        alignment: Alignment.topLeft,
        child: SizedBox(width: width, height: 760, child: view),
      ),
    ),
  );
}

void _noop() {}

void _noopHandle(String _) {}

void main() {
  group('ActivityDrawerView', () {
    testWidgets('shows a single calm empty state when nothing exists',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        _hostView(
          const ActivityDrawerView(
            snapshot: ActivitySnapshotModel(),
            onClose: _noop,
            onCancelHandle: _noopHandle,
            onCancelAllTasks: _noop,
            onCancelAllSubagents: _noop,
            onUnregisterAllTimers: _noop,
          ),
        ),
      );

      expect(
        find.byKey(const Key(ActivityDrawerConstants.emptyStateKey)),
        findsOneWidget,
      );
      expect(find.text(ActivityDrawerConstants.emptyTitle), findsOneWidget);
      expect(find.text(ActivityDrawerConstants.emptyHint), findsOneWidget);
      expect(find.text(ActivityDrawerConstants.title), findsOneWidget);
      // No per-section empty cards, no manual command box, no bulk menu.
      expect(find.byType(TextField), findsNothing);
      expect(find.text(BackgroundActivityConstants.runBackgroundTaskTitle),
          findsNothing);
      expect(find.text(BackgroundActivityConstants.noTasksEmptyLabel),
          findsNothing);
      expect(
        find.byKey(const Key(ActivityDrawerConstants.overflowMenuKey)),
        findsNothing,
      );
      for (final String id in <String>[
        ActivityDrawerConstants.runsSectionId,
        ActivityDrawerConstants.tasksSectionId,
        ActivityDrawerConstants.subagentsSectionId,
        ActivityDrawerConstants.timersSectionId,
        ActivityDrawerConstants.goalsSectionId,
      ]) {
        expect(
          find.byKey(Key(ActivityDrawerConstants.sectionKey(id))),
          findsNothing,
        );
      }
    });

    testWidgets('populated snapshot shows only the non-empty sections',
        (WidgetTester tester) async {
      final List<RunSnapshot> runs = ActivityDrawerView.inFlightRuns(
        <RunSnapshot>[
          _run('run_live'),
          _run('run_done', status: const RunStatus.completed()),
          _run('run_other_conv', conversation: 'conv_2'),
        ],
        conversationId: _conversationId,
      );
      expect(runs.map((RunSnapshot r) => r.id.field0), <String>['run_live']);

      await tester.pumpWidget(
        _hostView(
          ActivityDrawerView(
            snapshot: _tasksAndTimers,
            runs: runs,
            onClose: _noop,
            onCancelHandle: _noopHandle,
          ),
        ),
      );

      expect(
        find.byKey(const Key(ActivityDrawerConstants.emptyStateKey)),
        findsNothing,
      );
      for (final String id in <String>[
        ActivityDrawerConstants.runsSectionId,
        ActivityDrawerConstants.tasksSectionId,
        ActivityDrawerConstants.timersSectionId,
      ]) {
        expect(
          find.byKey(Key(ActivityDrawerConstants.sectionKey(id))),
          findsOneWidget,
          reason: 'section $id should be visible',
        );
      }
      for (final String id in <String>[
        ActivityDrawerConstants.parkedSectionId,
        ActivityDrawerConstants.subagentsSectionId,
        ActivityDrawerConstants.goalsSectionId,
      ]) {
        expect(
          find.byKey(Key(ActivityDrawerConstants.sectionKey(id))),
          findsNothing,
          reason: 'section $id should be hidden',
        );
      }
      expect(
        find.byKey(Key(ActivityDrawerConstants.runRowKey('run_live'))),
        findsOneWidget,
      );
      expect(
        find.byKey(Key(ActivityDrawerConstants.runRowKey('run_done'))),
        findsNothing,
      );
      expect(
        find.text(ActivityDrawerConstants.tasksSectionLabel.toUpperCase()),
        findsOneWidget,
      );
    });

    testWidgets('row and overflow actions fire the injected callbacks',
        (WidgetTester tester) async {
      final List<String> cancelled = <String>[];
      final List<String> cancelledRuns = <String>[];
      final Map<String, bool> toggled = <String, bool>{};
      int cancelAllTasks = 0;
      int cancelAllSubagents = 0;
      int clearTimers = 0;
      int closed = 0;
      int openedFull = 0;

      await tester.pumpWidget(
        _hostView(
          ActivityDrawerView(
            snapshot: _everything,
            runs: <RunSnapshot>[_run('run_live')],
            onClose: () => closed++,
            onCancelHandle: cancelled.add,
            onCancelRun: cancelledRuns.add,
            onCancelAllTasks: () => cancelAllTasks++,
            onCancelAllSubagents: () => cancelAllSubagents++,
            onUnregisterAllTimers: () => clearTimers++,
            onToggleTimerEnabled: (String id, bool enabled) =>
                toggled[id] = enabled,
            onOpenFullView: () => openedFull++,
          ),
          width: 400,
        ),
      );

      Future<void> tapKey(Key key) async {
        await tester.ensureVisible(find.byKey(key));
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(key));
        await tester.pumpAndSettle();
      }

      await tapKey(Key(ActivityDrawerConstants.cancelRunKey('run_live')));
      await tapKey(
          const Key(BackgroundActivityConstants.cancelParkedButtonKey));
      await tapKey(
          Key(BackgroundActivityConstants.cancelHandleKey('task_0001')));
      await tapKey(
        Key(BackgroundActivityConstants.cancelHandleKey(
            'sub_0000000000000001')),
      );
      await tapKey(Key(BackgroundActivityConstants.toggleTimerKey('tmr_0001')));
      await tapKey(Key(BackgroundActivityConstants.toggleTimerKey('tmr_0002')));
      await tapKey(
          Key(BackgroundActivityConstants.cancelHandleKey('tmr_0002')));

      expect(cancelledRuns, <String>['run_live']);
      expect(cancelled, <String>[
        'run_parked_1',
        'task_0001',
        'sub_0000000000000001',
        'tmr_0002',
      ]);
      expect(toggled, <String, bool>{'tmr_0001': false, 'tmr_0002': true});

      for (final String itemKey in <String>[
        BackgroundActivityConstants.cancelAllTasksButtonKey,
        BackgroundActivityConstants.cancelAllSubagentsButtonKey,
        BackgroundActivityConstants.unregisterAllTimersButtonKey,
      ]) {
        await tapKey(const Key(ActivityDrawerConstants.overflowMenuKey));
        await tester.tap(find.byKey(Key(itemKey)));
        await tester.pumpAndSettle();
      }
      expect(cancelAllTasks, 1);
      expect(cancelAllSubagents, 1);
      expect(clearTimers, 1);

      await tapKey(const Key(ActivityDrawerConstants.openFullViewButtonKey));
      await tapKey(const Key(ActivityDrawerConstants.closeButtonKey));
      expect(openedFull, 1);
      expect(closed, 1);
    });

    testWidgets('overflow menu only lists applicable bulk actions',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        _hostView(
          const ActivityDrawerView(
            snapshot: _tasksAndTimers,
            onClose: _noop,
            onCancelHandle: _noopHandle,
            onCancelAllTasks: _noop,
            onCancelAllSubagents: _noop,
            onUnregisterAllTimers: _noop,
          ),
        ),
      );
      await tester.tap(
        find.byKey(const Key(ActivityDrawerConstants.overflowMenuKey)),
      );
      await tester.pumpAndSettle();
      expect(
          find.text(ActivityDrawerConstants.stopAllTasksLabel), findsOneWidget);
      expect(find.text(ActivityDrawerConstants.clearAllTimersLabel),
          findsOneWidget);
      expect(find.text(ActivityDrawerConstants.stopAllSubagentsLabel),
          findsNothing);
    });
  });

  group('ChatRightActivityDrawer', () {
    Future<GlobalKey<ScaffoldState>> pumpDrawer(
      WidgetTester tester, {
      required double screenWidth,
      double textScale = 1.0,
    }) async {
      tester.view.physicalSize = Size(screenWidth, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.resetPhysicalSize);
      addTearDown(tester.view.resetDevicePixelRatio);

      final GlobalKey<ScaffoldState> scaffoldKey = GlobalKey<ScaffoldState>();
      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
            runsProvider.overrideWith(
              (Ref ref) => RunsNotifier(
                MockBackendService(),
                RunsState(
                  runs: <RunSnapshot>[
                    _run('run_root'),
                    _run(
                      'run_child',
                      status: const RunStatus.queued(position: 2),
                      parent: const RunId(field0: 'run_root'),
                    ),
                  ],
                ),
              ),
            ),
          ],
          child: MaterialApp(
            theme: _darkTheme,
            builder: (BuildContext context, Widget? child) => MediaQuery(
              data: MediaQuery.of(context).copyWith(
                textScaler: TextScaler.linear(textScale),
              ),
              child: child!,
            ),
            home: Scaffold(
              key: scaffoldKey,
              body: const SizedBox.expand(),
              endDrawer: ChatRightActivityDrawer(
                conversationId: _conversationId,
                snapshotLoader: () async => _everything,
              ),
            ),
          ),
        ),
      );
      scaffoldKey.currentState!.openEndDrawer();
      await tester.pumpAndSettle();
      return scaffoldKey;
    }

    Future<void> unmount(WidgetTester tester) async {
      // Disposes the drawer so its periodic snapshot stream is cancelled.
      await tester.pumpWidget(const SizedBox.shrink());
    }

    for (final double width in <double>[320, 390, 412]) {
      testWidgets('renders all sections without overflow at ${width}dp',
          (WidgetTester tester) async {
        await pumpDrawer(tester, screenWidth: width);

        expect(tester.takeException(), isNull);
        final Size drawerSize = tester.getSize(find.byType(Drawer));
        expect(drawerSize.width, lessThanOrEqualTo(width));
        expect(
          drawerSize.width,
          lessThanOrEqualTo(ActivityDrawerConstants.drawerMaxWidth),
        );
        expect(
          find.byKey(Key(ActivityDrawerConstants.runRowKey('run_root'))),
          findsOneWidget,
        );
        expect(
          find.byKey(Key(ActivityDrawerConstants.runRowKey('run_child'))),
          findsOneWidget,
        );
        expect(
          find.byKey(Key(BackgroundActivityConstants.taskRowKey('task_0001'))),
          findsOneWidget,
        );
        // The manual command box is gone from the drawer.
        expect(find.byType(TextField), findsNothing);

        await tester.drag(find.byType(ListView), const Offset(0, -2000));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        await unmount(tester);
      });
    }

    testWidgets('no overflow at 320dp with enlarged text',
        (WidgetTester tester) async {
      await pumpDrawer(tester, screenWidth: 320, textScale: 1.3);
      expect(tester.takeException(), isNull);
      await unmount(tester);
    });

    testWidgets('back button closes the drawer', (WidgetTester tester) async {
      final GlobalKey<ScaffoldState> scaffoldKey =
          await pumpDrawer(tester, screenWidth: 412);
      expect(scaffoldKey.currentState!.isEndDrawerOpen, isTrue);

      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();

      expect(scaffoldKey.currentState!.isEndDrawerOpen, isFalse);
      await unmount(tester);
    });
  });

  group('ActivityDrawerConstants.nextFireLabel', () {
    test('formats compact relative fire times', () {
      expect(ActivityDrawerConstants.nextFireLabel(Duration.zero), 'due now');
      expect(
        ActivityDrawerConstants.nextFireLabel(const Duration(seconds: 45)),
        'next in 45s',
      );
      expect(
        ActivityDrawerConstants.nextFireLabel(const Duration(minutes: 12)),
        'next in 12m',
      );
      expect(
        ActivityDrawerConstants.nextFireLabel(const Duration(hours: 3)),
        'next in 3h',
      );
      expect(
        ActivityDrawerConstants.nextFireLabel(const Duration(days: 2)),
        'next in 2d',
      );
    });
  });
}
