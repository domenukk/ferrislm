import 'dart:async';
import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/artifacts_and_console_constants.dart';
import 'package:ferrislm_app/src/core/constants/chat_screen_constants.dart';
import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_mounted_workbench_section.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/chat_screen_app_bar_actions.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/stalled_runs_banner_card.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/swarm_activity_pill.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/composer_submit_button.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/composer_toolbar.dart';
import 'package:ferrislm_app/src/features/project/presentation/execution_console.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/autoresume_policy_card.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../support/test_fonts.dart';

String get _outputDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? '/tmp/ferrislm_visual_audit';

Future<void> _captureScreenshot(
  WidgetTester tester,
  GlobalKey repaintKey,
  String filename,
) async {
  await tester.runAsync(() async {
    final RenderRepaintBoundary boundary =
        repaintKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.0);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData != null) {
      final Directory dir = Directory(_outputDir);
      if (!dir.existsSync()) {
        dir.createSync(recursive: true);
      }
      final File file = File('$_outputDir/$filename');
      await file.writeAsBytes(byteData.buffer.asUint8List());
    }
  });
}

class _ControllableScriptRunnerService implements ScriptRunnerService {
  final StreamController<ScriptRunEvent> controller =
      StreamController<ScriptRunEvent>.broadcast();
  int cancelCalls = 0;

  @override
  Stream<ScriptRunEvent> runScript(RunScriptRequest req) => controller.stream;

  @override
  Future<bool> cancelScriptRun() async {
    cancelCalls++;
    return true;
  }

  @override
  Future<ScriptRunnerCaps> capabilities() async => const ScriptRunnerCaps(
        embeddedPython: true,
        systemShell: true,
      );

  @override
  Future<void> startScheduler() async {}

  @override
  Future<List<ScheduledScriptTask>> listScheduledTasks() async =>
      const <ScheduledScriptTask>[];

  @override
  Future<ScheduledScriptTask> scheduleScriptTask(
    ScheduleScriptRequest req,
  ) async =>
      throw UnimplementedError();

  @override
  Future<bool> cancelScheduledTask(String taskId) async => true;

  @override
  Future<ScheduledScriptTask> removeScheduledTask(String taskId) async =>
      throw UnimplementedError();

  @override
  Future<ScriptRunSummary> runScheduledTaskNow(String taskId) async =>
      throw UnimplementedError();
}

void main() {
  setUpAll(() async {
    await loadRealTestFonts();
  });

  group('UI Feature Exposure & Deduplication Verification', () {
    testWidgets(
      'ComposerSubmitButton exposes Pause/Resume turn button during streaming and ComposerToolbar deduplicates backlog badge',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 680);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        int pauseResumeTaps = 0;
        int stopTaps = 0;
        final GlobalKey repaintKey = GlobalKey();

        Widget buildDemo({required bool paused}) {
          return ProviderScope(
            child: MaterialApp(
              theme: AppTheme.dark(),
              debugShowCheckedModeBanner: false,
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: Padding(
                    padding: const EdgeInsets.all(24),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        Text(
                          paused
                              ? 'Composer Streaming — Turn Paused (Resume + Stop)'
                              : 'Composer Streaming — Active Turn (Pause + Stop)',
                          style: const TextStyle(
                            fontSize: 16,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        const SizedBox(height: 16),
                        Container(
                          padding: const EdgeInsets.all(16),
                          decoration: BoxDecoration(
                            color: const Color(0xFF1B0B08),
                            borderRadius: BorderRadius.circular(16),
                            border: Border.all(color: const Color(0xFF4A2018)),
                          ),
                          child: Row(
                            children: <Widget>[
                              const Expanded(
                                child: Text(
                                  'Streaming response from local QMV model… (user can pause/resume or stop)',
                                ),
                              ),
                              ComposerSubmitButton(
                                isStreaming: true,
                                isTurnPaused: paused,
                                hasInput: false,
                                canSubmit: false,
                                onStop: () => stopTaps++,
                                onTogglePauseTurn: () => pauseResumeTaps++,
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 24),
                        const Text(
                          'ComposerToolbar — Single History · 2 Pill (No Duplicate Backlog Badge in ContextBudgetBar)',
                          style: TextStyle(
                            fontSize: 16,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        const SizedBox(height: 12),
                        Container(
                          padding: const EdgeInsets.all(16),
                          decoration: BoxDecoration(
                            color: const Color(0xFF1B0B08),
                            borderRadius: BorderRadius.circular(16),
                            border: Border.all(color: const Color(0xFF4A2018)),
                          ),
                          child: ComposerToolbar(
                            usedTokens: 1420,
                            budget: const ContextBudgetKnown(maxTokens: 32768),
                            backlogCount: 2,
                            onScrollBacklogUp: () {},
                            onScrollBacklogDown: () {},
                            onOpenPromptHistory: () {},
                            modelPill: Chip(
                              avatar: const Icon(
                                Icons.memory_rounded,
                                size: 16,
                              ),
                              label: const Text('Qwen2.5-Coder-7B · Q4_K'),
                              visualDensity: VisualDensity.compact,
                            ),
                            thinkingPill: Chip(
                              avatar: const Icon(
                                Icons.psychology_outlined,
                                size: 16,
                              ),
                              label: const Text('Thinking: High'),
                              visualDensity: VisualDensity.compact,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          );
        }

        await tester.pumpWidget(buildDemo(paused: false));
        await tester.pump();

        final Finder pauseResumeFinder = find.byKey(
          const Key(ComposerConstants.pauseResumeButtonKey),
        );
        expect(pauseResumeFinder, findsOneWidget);
        expect(find.byIcon(Icons.pause_rounded), findsOneWidget);
        expect(
          find.byKey(const Key('composer_prompt_history_pill')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('context_budget_backlog_badge')),
          findsNothing,
        );

        await _captureScreenshot(
          tester,
          repaintKey,
          'feature_audit_1_composer_pause_and_toolbar.png',
        );

        await tester.tap(pauseResumeFinder);
        await tester.pump();
        expect(pauseResumeTaps, equals(1));
        expect(stopTaps, equals(0));

        await tester.pumpWidget(buildDemo(paused: true));
        await tester.pump();

        expect(find.byIcon(Icons.play_arrow_rounded), findsOneWidget);
        await _captureScreenshot(
          tester,
          repaintKey,
          'feature_audit_1b_composer_resume_state.png',
        );
      },
    );

    testWidgets(
      'ExecutionConsole exposes Stop button while script is running and TrajectoryStepGroupCard forwards Stop/Revert to ToolCard',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 860);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final service = _ControllableScriptRunnerService();
        addTearDown(service.controller.close);

        String? stoppedToolId;
        String? revertedPath;
        const String expectedPath = 'src/lib.rs';
        final GlobalKey repaintKey = GlobalKey();

        final runningTool = ToolExecution(
          id: 'tool_shell_99',
          name: 'run_command',
          rawArgs: '{"command":"cargo test --workspace"}',
          lifecycle: ToolLifecycleState.running,
          streamLines: const <ToolStreamLine>[
            ToolStreamLine.stdout('   Compiling flm-engine v0.1.0'),
            ToolStreamLine.stdout('    Running unittests src/lib.rs'),
          ],
          isCollapsed: false,
        );
        final completedEditTool = ToolExecution(
          id: 'tool_edit_100',
          name: 'write_file',
          rawArgs: '{"path":"$expectedPath"}',
          resultPreview: 'Wrote 42 lines to $expectedPath',
          lifecycle: ToolLifecycleState.done,
          isCollapsed: false,
        );

        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            debugShowCheckedModeBanner: false,
            home: RepaintBoundary(
              key: repaintKey,
              child: Scaffold(
                body: SingleChildScrollView(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: <Widget>[
                      const Text(
                        'Sandboxed Script Execution Console — Live Stop Button (cancelScriptRun)',
                        style: TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 12),
                      ExecutionConsole(
                        service: service,
                        request: const RunScriptRequest(
                          rootId: 'ws_1',
                          relPath: 'scripts/train_lora.py',
                          runner: ScriptRunner.embeddedPython,
                          args: <String>['--epochs', '3'],
                        ),
                        runNonce: 1,
                        onRerun: () {},
                        onAttachToChat: (_) {},
                      ),
                      const SizedBox(height: 24),
                      const Text(
                        'TrajectoryStepGroupCard — Forwarded Tool Stop & File Revert Actions',
                        style: TextStyle(
                          fontSize: 16,
                          fontWeight: FontWeight.w700,
                        ),
                      ),
                      const SizedBox(height: 12),
                      TrajectoryStepGroupCard(
                        tools: <ToolExecution>[runningTool, completedEditTool],
                        onStopToolCall: (String id) => stoppedToolId = id,
                        onRevertFile: (String path) => revertedPath = path,
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
        );

        service.controller.add(
          ScriptRunEvent.started(
            commandLine: 'python3 scripts/train_lora.py --epochs 3',
            runner: ScriptRunner.embeddedPython,
            startedAtMs: BigInt.from(1700000000000),
          ),
        );
        service.controller.add(
          const ScriptRunEvent.stdout(
            line: '[epoch 1/3] step 10/100 | loss=1.482 | lr=2.0e-4',
          ),
        );
        service.controller.add(
          const ScriptRunEvent.stdout(
            line: '[epoch 1/3] step 20/100 | loss=1.194 | lr=2.0e-4',
          ),
        );
        await tester.pump();

        await _captureScreenshot(
          tester,
          repaintKey,
          'feature_audit_2_execution_console_and_tool_cards.png',
        );

        final Finder consoleStopBtn = find.byKey(
          const Key(ArtifactsAndConsoleConstants.consoleStopButtonKey),
        );
        expect(consoleStopBtn, findsOneWidget);
        await tester.tap(consoleStopBtn);
        await tester.pump();
        expect(service.cancelCalls, equals(1));

        final Finder toolStopBtn = find.byKey(
          const Key(
            '${ComposerAndCardActionConstants.toolCardStopButtonPrefix}tool_shell_99',
          ),
        );
        expect(toolStopBtn, findsOneWidget);
        await tester.tap(toolStopBtn);
        await tester.pump();
        expect(stoppedToolId, equals('tool_shell_99'));

        final Finder toolRevertBtn = find.byKey(
          const Key(
            '${ComposerAndCardActionConstants.toolCardRevertButtonPrefix}tool_edit_100',
          ),
        );
        expect(toolRevertBtn, findsOneWidget);
        await tester.tap(toolRevertBtn);
        await tester.pump();
        expect(revertedPath, equals(expectedPath));
      },
    );

    testWidgets(
      'AutoresumePolicyCard live stalled runs & ChatScreenAppBarActions wide vs narrow deduplication',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 780);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final GlobalKey repaintKey = GlobalKey();
        int resumeAllCalls = 0;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              theme: AppTheme.dark(),
              debugShowCheckedModeBanner: false,
              home: RepaintBoundary(
                key: repaintKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(24),
                    child: Consumer(
                      builder: (BuildContext context, WidgetRef ref, _) {
                        final ChatState streamingChat =
                            const ChatState(isStreaming: true);
                        const RunsState activeSwarmRuns = RunsState(
                          summary: SwarmActivitySummary(
                            activeRuns: 2,
                            queuedRuns: 0,
                            aggregateTokPerSec: 42.5,
                            displayLabel: '2 agents · 42.5 tok/s',
                          ),
                        );
                        final List<Widget> idleWideActions =
                            buildChatScreenAppBarActions(
                          context: context,
                          ref: ref,
                          chat: streamingChat,
                          runsState: const RunsState(),
                          studio: const StudioState(),
                          isPhone: false,
                          isDesktop: true,
                          paneWidth: 1200,
                          activeConversationId: 'conv_1',
                          isInlineSearchOpen: false,
                          workbenchDrawerMode: WorkbenchDrawerMode.closed,
                          showLeftUncollapse: false,
                          showRightUncollapse: false,
                          onToggleInlineSearch: () {},
                          onToggleDiffReview: () {},
                          onOpenRewindConfirm: () {},
                          onShareTrajectory: () {},
                          onStartNewChat: () {},
                          onConversationAction: (_) {},
                        );
                        final List<Widget> wideActions =
                            buildChatScreenAppBarActions(
                          context: context,
                          ref: ref,
                          chat: streamingChat,
                          runsState: activeSwarmRuns,
                          studio: const StudioState(),
                          isPhone: false,
                          isDesktop: true,
                          paneWidth: 1200,
                          activeConversationId: 'conv_1',
                          isInlineSearchOpen: false,
                          workbenchDrawerMode: WorkbenchDrawerMode.closed,
                          showLeftUncollapse: false,
                          showRightUncollapse: false,
                          onToggleInlineSearch: () {},
                          onToggleDiffReview: () {},
                          onOpenRewindConfirm: () {},
                          onShareTrajectory: () {},
                          onStartNewChat: () {},
                          onConversationAction: (_) {},
                        );
                        final List<Widget> mediumActions =
                            buildChatScreenAppBarActions(
                          context: context,
                          ref: ref,
                          chat: streamingChat,
                          runsState: activeSwarmRuns,
                          studio: const StudioState(),
                          isPhone: false,
                          isDesktop: true,
                          paneWidth: 680,
                          activeConversationId: 'conv_1',
                          isInlineSearchOpen: false,
                          workbenchDrawerMode: WorkbenchDrawerMode.closed,
                          showLeftUncollapse: false,
                          showRightUncollapse: false,
                          onToggleInlineSearch: () {},
                          onToggleDiffReview: () {},
                          onOpenRewindConfirm: () {},
                          onShareTrajectory: () {},
                          onStartNewChat: () {},
                          onConversationAction: (_) {},
                        );

                        return Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: <Widget>[
                            Container(
                              key: const Key('idle_wide_header_demo'),
                              child: Row(
                                children: <Widget>[
                                  const Text('Idle Single-Agent Session'),
                                  const Spacer(),
                                  ...idleWideActions,
                                ],
                              ),
                            ),
                            const SizedBox(height: 8),
                            const Text(
                              'Wide Desktop Header (1200px) — SwarmActivityPill Only (No Duplicate Activity Icon)',
                              style: TextStyle(
                                fontSize: 15,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                            const SizedBox(height: 8),
                            Container(
                              key: const Key('wide_header_demo'),
                              padding: const EdgeInsets.symmetric(
                                horizontal: 16,
                                vertical: 8,
                              ),
                              decoration: BoxDecoration(
                                color: const Color(0xFF1B0B08),
                                borderRadius: BorderRadius.circular(12),
                                border: Border.all(
                                  color: const Color(0xFF4A2018),
                                ),
                              ),
                              child: Row(
                                children: <Widget>[
                                  const Text('Active Chat Session'),
                                  const Spacer(),
                                  ...wideActions,
                                ],
                              ),
                            ),
                            const SizedBox(height: 20),
                            const Text(
                              'Compact Split Pane Header (680px < 720px) — Compact Background Tasks Button',
                              style: TextStyle(
                                fontSize: 15,
                                fontWeight: FontWeight.w700,
                              ),
                            ),
                            const SizedBox(height: 8),
                            Container(
                              key: const Key('medium_header_demo'),
                              padding: const EdgeInsets.symmetric(
                                horizontal: 16,
                                vertical: 8,
                              ),
                              decoration: BoxDecoration(
                                color: const Color(0xFF1B0B08),
                                borderRadius: BorderRadius.circular(12),
                                border: Border.all(
                                  color: const Color(0xFF4A2018),
                                ),
                              ),
                              child: Row(
                                children: <Widget>[
                                  const Text('Compact Split Pane'),
                                  const Spacer(),
                                  ...mediumActions,
                                ],
                              ),
                            ),
                            const SizedBox(height: 24),
                            AutoresumePolicyCard(
                              forcedPolicy: AutoresumePolicy.continueOutput,
                              stalledRuns: const <StalledRunBannerItem>[
                                StalledRunBannerItem(
                                  runId: 'run_42_refactor',
                                  conversationTitle:
                                      'Vulkan Subgroup Reduction Pass',
                                  lifecycleState: 'yielded',
                                ),
                                StalledRunBannerItem(
                                  runId: 'run_43_tests',
                                  conversationTitle:
                                      'Differential Applet Parity Suite',
                                  lifecycleState: 'queued',
                                ),
                              ],
                              onResumeAll: () => resumeAllCalls++,
                            ),
                          ],
                        );
                      },
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        // Idle wide header omits SwarmActivityPill when hasSwarmActivity == false
        expect(
          find.descendant(
            of: find.byKey(const Key('idle_wide_header_demo')),
            matching: find.byType(SwarmActivityPill),
          ),
          findsNothing,
        );

        // Wide header has SwarmActivityPill and NO chatBackgroundTasksButtonKey
        expect(
          find.descendant(
            of: find.byKey(const Key('wide_header_demo')),
            matching: find.byType(SwarmActivityPill),
          ),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: find.byKey(const Key('wide_header_demo')),
            matching: find.byKey(
              const Key(ChatScreenConstants.chatBackgroundTasksButtonKey),
            ),
          ),
          findsNothing,
        );

        // Medium header (< 720px) collapses SwarmActivityPill and shows chatBackgroundTasksButtonKey
        expect(
          find.descendant(
            of: find.byKey(const Key('medium_header_demo')),
            matching: find.byType(SwarmActivityPill),
          ),
          findsNothing,
        );
        expect(
          find.descendant(
            of: find.byKey(const Key('medium_header_demo')),
            matching: find.byKey(
              const Key(ChatScreenConstants.chatBackgroundTasksButtonKey),
            ),
          ),
          findsOneWidget,
        );

        await _captureScreenshot(
          tester,
          repaintKey,
          'feature_audit_3_header_dedup_and_autoresume.png',
        );

        final Finder resumeAllBtn = find.byKey(
          const Key(ToolActionConstants.resumeAllStalledButtonKey),
        );
        expect(resumeAllBtn, findsOneWidget);
        await tester.tap(resumeAllBtn);
        await tester.pump();
        expect(resumeAllCalls, equals(1));
      },
    );
  });
}
