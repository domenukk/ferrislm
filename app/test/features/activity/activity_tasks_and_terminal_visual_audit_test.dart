import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/background_activity_constants.dart';
import 'package:ferrislm_app/src/core/constants/scheduled_tasks_constants.dart';
import 'package:ferrislm_app/src/core/constants/terminal_constants.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/widgets/ui_search_bar.dart';
import 'package:ferrislm_app/src/features/activity/background_activity_panel.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../tasks/fake_script_runner_service.dart';

const String _kAuditDir = '/tmp/ferrislm_visual_audit';

const List<(String slug, Size size)> _kViewports = <(String, Size)>[
  ('desktop', Size(1280, 1200)),
  ('tablet', Size(800, 1300)),
  ('phone', Size(390, 1500)),
  ('ultra_narrow', Size(320, 1650)),
];

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
  final ByteData? byteData =
      await image.toByteData(format: ui.ImageByteFormat.png);
  image.dispose();
  final Directory dir = Directory(_kAuditDir);
  if (!dir.existsSync()) {
    dir.createSync(recursive: true);
  }
  final File file = File('${dir.path}/$filename');
  await file.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
}

ActivitySnapshotModel _sampleSnapshot() {
  return const ActivitySnapshotModel(
    tasks: <ActivityTaskItem>[
      ActivityTaskItem(
        taskId: 'task_bench_01',
        toolName: 'background_shell',
        stateLabel: 'running',
        headline: 'cargo test --workspace -- --test-threads=2',
        scriptDescription: 'cargo test --workspace -- --test-threads=2',
        cwd: '/workspace/edge0-rs',
        activeNestedTool: 'cargo_test',
      ),
    ],
    subagents: <ActivitySubagentItem>[
      ActivitySubagentItem(
        subagentRunId: 'run_auditor_01',
        handle: 'sub_auditor_01',
        role: 'Security Codebase Auditor',
        modelId: 'gemma-4-26b-a4b-it-q4_k_m',
        stepsCompleted: 6,
        maxSteps: 16,
        isActive: true,
        tokensGenerated: 840,
        lastToolCall: 'read_file(crates/flm-common/src/lib.rs)',
      ),
    ],
    timers: <ActivityTimerItem>[
      ActivityTimerItem(
        timerId: 'tmr_nightly_eval',
        prompt: 'Run nightly regression benchmark suite and summarize drift',
        description: 'Nightly Regression Eval',
        fireAtUnixMs: 1700003600000,
        isArmed: true,
        scheduleSpec: '0 3 * * *',
        enabled: true,
      ),
      ActivityTimerItem(
        timerId: 'tmr_kv_compaction',
        prompt: 'Compact episodic memory vectors',
        description: 'Memory Vector Compaction',
        fireAtUnixMs: 1700001800000,
        isArmed: false,
        scheduleSpec: '*/30 * * * *',
        enabled: false,
      ),
    ],
    goals: <ActivityGoalItem>[
      ActivityGoalItem(
        goalId: 'goal_zero_warnings',
        statement: 'Eliminate all compiler warnings and verify Gate R tests',
        iteration: 3,
        maxIterations: 8,
        lastVerdict: '2 modules remaining in crates/flm-cli',
      ),
    ],
    parked: ActivityParkedTurnItem(
      runId: 'run_main_turn_99',
      wakePolicy: 'all_handles',
      pendingHandles: <String>['task_bench_01', 'sub_auditor_01'],
      nextCheckInAtMs: 1700000600000,
    ),
  );
}

List<ScheduledScriptTask> _sampleScheduledTasks() {
  return <ScheduledScriptTask>[
    ScheduledScriptTask(
      taskId: 'sst_01',
      label: 'Nightly Q4_K Perplexity Check',
      script: const RunScriptRequest(
        rootId: 'sandbox',
        relPath: 'scripts/eval_perplexity.py',
        runner: ScriptRunner.embeddedPython,
        args: <String>['--q4k'],
      ),
      spec: const ScheduleSpec.cron(expr: '0 3 * * *'),
      fireAtUnixMs: FakeScriptRunnerService.fixedNowMs,
      state: const ScheduledTaskState.armed(),
      createdAtMs: FakeScriptRunnerService.fixedNowMs,
      firedCount: 4,
      lastRun: ScriptRunSummary(
        startedAtMs: FakeScriptRunnerService.fixedNowMs - BigInt.from(3600000),
        durationMs: BigInt.from(1840),
        outcome: const ScriptRunOutcome.exited(code: 0),
        stdoutTail: 'PPL(wikitext-2) = 5.41 (baseline 5.42) — PASS',
        stderrTail: '',
      ),
    ),
    ScheduledScriptTask(
      taskId: 'sst_02',
      label: 'Cleanup Temporary Benchmark Traces',
      script: const RunScriptRequest(
        rootId: 'sandbox',
        relPath: 'scripts/gc_traces.sh',
        runner: ScriptRunner.systemShell,
        args: <String>[],
      ),
      spec: ScheduleSpec.delaySeconds(seconds: BigInt.from(600)),
      fireAtUnixMs: FakeScriptRunnerService.fixedNowMs,
      state: const ScheduledTaskState.disarmed(reason: 'paused by operator'),
      createdAtMs: FakeScriptRunnerService.fixedNowMs,
      firedCount: 0,
      lastRun: null,
    ),
  ];
}

List<TerminalCommandBlock> _sampleTerminalBlocks() {
  return const <TerminalCommandBlock>[
    TerminalCommandBlock(
      id: 1,
      command: 'cargo test -p flm-cli -- --test-threads=2',
      origin: TerminalExecutionOrigin.agentShell,
      engine: TerminalEngineKind.sandboxedShell,
      status: TerminalBlockStatus.succeeded,
      durationMs: 842,
      exitCode: 0,
      stdout: 'running 18 tests\ntest cli_doctor_parity ... ok\n'
          'test result: ok. 18 passed; 0 failed; 0 ignored',
    ),
    TerminalCommandBlock(
      id: 2,
      command: 'python3 scripts/check_file_lengths.py',
      origin: TerminalExecutionOrigin.userInteractive,
      engine: TerminalEngineKind.montyRepl,
      status: TerminalBlockStatus.failed,
      durationMs: 125,
      exitCode: 1,
      stderr:
          'app/lib/src/features/legacy.dart:1205:1: error: exceeds 1200 lines',
      diagnostics: <DiagnosticSlice>[
        DiagnosticSlice(
          filePath: 'app/lib/src/features/legacy.dart',
          line: 1205,
          column: 1,
          message: 'exceeds 1200 lines',
        ),
      ],
    ),
  ];
}

void main() {
  group('Pass 21 Visual Audit: Activity, Scheduled Tasks & Terminal', () {
    testWidgets(
      'BackgroundActivityPanel renders scheduleSpec pills and responsive search hints across 4 viewports',
      (WidgetTester tester) async {
        final List<String> unregistered = <String>[];
        final List<(String, bool)> toggled = <(String, bool)>[];

        for (final (String slug, Size size) in _kViewports) {
          final GlobalKey boundaryKey = GlobalKey();
          await tester.binding.setSurfaceSize(size);
          await tester.pumpWidget(
            MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: ThemeData.dark(useMaterial3: true),
              home: MediaQuery(
                data: MediaQueryData(size: size),
                child: RepaintBoundary(
                  key: boundaryKey,
                  child: Scaffold(
                    body: BackgroundActivityPanel(
                      expandFullWidth: true,
                      initialSnapshot: _sampleSnapshot(),
                      onCancelHandle: unregistered.add,
                      onToggleTimerEnabled: (String id, bool enabled) =>
                          toggled.add((id, enabled)),
                      onCancelAllTasks: () {},
                      onCancelAllSubagents: () {},
                      onUnregisterAllTimers: () {},
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          // Verify scheduleSpec badges are rendered for both timers
          expect(
            find.byKey(
              Key(BackgroundActivityConstants.timerSpecKey('tmr_nightly_eval')),
            ),
            findsOneWidget,
          );
          expect(find.text('0 3 * * *'), findsOneWidget);
          expect(find.text('*/30 * * * *'), findsOneWidget);

          // Verify ultra-compact search hint on 320px
          final UiSearchBar searchBar = tester.widget<UiSearchBar>(
            find.byType(UiSearchBar),
          );
          if (size.width <
              BackgroundActivityConstants.ultraCompactSearchBreakpoint) {
            expect(
              searchBar.hintText,
              equals(BackgroundActivityConstants.searchUltraCompactPlaceholder),
            );
          }

          await tester.runAsync(
            () => _capturePng(
              tester,
              boundaryKey,
              'background_activity_panel_$slug.png',
            ),
          );
        }
        await tester.binding.setSurfaceSize(null);
      },
    );

    testWidgets(
      'ScheduledTasksScreen renders overview, auto-triage router, and responsive task search across 4 viewports',
      (WidgetTester tester) async {
        final FakeScriptRunnerService service = FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (RunScriptRequest request) => const <ScriptRunEvent>[],
          initialTasks: _sampleScheduledTasks(),
        );
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            scriptRunnerServiceProvider.overrideWithValue(service),
          ],
        );
        addTearDown(container.dispose);

        for (final (String slug, Size size) in _kViewports) {
          final GlobalKey boundaryKey = GlobalKey();
          await tester.binding.setSurfaceSize(size);
          await tester.pumpWidget(
            UncontrolledProviderScope(
              container: container,
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: ThemeData.dark(useMaterial3: true),
                home: MediaQuery(
                  data: MediaQueryData(size: size),
                  child: RepaintBoundary(
                    key: boundaryKey,
                    child: const ScheduledTasksScreen(),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(
            find.byKey(const Key(ScheduledTasksConstants.tasksListKey)),
            findsOneWidget,
          );
          expect(
            find.text('Nightly Q4_K Perplexity Check'),
            findsOneWidget,
          );

          final UiSearchBar searchBar = tester.widget<UiSearchBar>(
            find.byType(UiSearchBar).first,
          );
          if (size.width < ScheduledTasksConstants.compactSearchBreakpoint) {
            expect(
              searchBar.hintText,
              equals(ScheduledTasksConstants.compactSearchTasksPlaceholder),
            );
          }

          await tester.runAsync(
            () => _capturePng(
              tester,
              boundaryKey,
              'scheduled_tasks_screen_$slug.png',
            ),
          );
        }
        await tester.binding.setSurfaceSize(null);
      },
    );

    testWidgets(
      'UserTerminalPane and TerminalEmptySessionDeck render cleanly across 4 viewports',
      (WidgetTester tester) async {
        for (final (String slug, Size size) in _kViewports) {
          final GlobalKey boundaryKey = GlobalKey();
          await tester.binding.setSurfaceSize(size);
          await tester.pumpWidget(
            ProviderScope(
              child: MaterialApp(
                debugShowCheckedModeBanner: false,
                theme: ThemeData.dark(useMaterial3: true),
                home: MediaQuery(
                  data: MediaQueryData(size: size),
                  child: RepaintBoundary(
                    key: boundaryKey,
                    child: Scaffold(
                      body: Column(
                        children: <Widget>[
                          Expanded(
                            flex: 6,
                            child: UserTerminalPane(
                              sessionId: 'audit_active_$slug',
                              cwd: '/workspace/edge0-rs',
                              blocks: _sampleTerminalBlocks(),
                            ),
                          ),
                          const Divider(height: 1),
                          Expanded(
                            flex: 5,
                            child: UserTerminalPane(
                              sessionId: 'audit_empty_$slug',
                              cwd: '/workspace/edge0-rs',
                              blocks: const <TerminalCommandBlock>[],
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          // Search is hidden by default; reveal it from the header toggle.
          await tester.tap(
            find.byKey(Key('terminal_search_toggle_audit_active_$slug')),
          );
          await tester.pumpAndSettle();
          final UiSearchBar searchBar = tester.widget<UiSearchBar>(
            find.byType(UiSearchBar).first,
          );
          if (size.width < TerminalConstants.ultraCompactSearchBreakpoint) {
            expect(
              searchBar.hintText,
              equals(TerminalConstants.ultraCompactSearchPlaceholder),
            );
          }

          expect(
            find.byKey(Key('terminal_empty_session_deck_audit_empty_$slug')),
            findsOneWidget,
          );

          await tester.runAsync(
            () => _capturePng(
              tester,
              boundaryKey,
              'user_terminal_pane_$slug.png',
            ),
          );
        }
        await tester.binding.setSurfaceSize(null);
      },
    );
  });
}
