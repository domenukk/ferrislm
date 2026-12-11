import 'dart:io';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/platform/scheduled_script_wakeups.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/conversation/models/conversation_item.dart';
import 'package:ferrislm_app/src/features/conversation/providers/conversation_list_provider.dart';
import 'package:ferrislm_app/src/features/settings/presentation/adapters_screen.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/schedule_script_dialog.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';
import 'package:ferrislm_app/src/features/timeline/rewind_confirm_dialog.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_models.dart';

import '../tasks/fake_script_runner_service.dart';

String get _artifactDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;
String get _materialFontsDir => (Directory(
            "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts")
        .existsSync()
    ? "${File(Platform.resolvedExecutable).parent.parent.parent.path}/material_fonts"
    : "${File(Platform.resolvedExecutable).parent.parent.parent.path}/artifacts/material_fonts");

const List<String> _robotoFiles = <String>[
  'Roboto-Regular.ttf',
  'Roboto-Medium.ttf',
  'Roboto-Bold.ttf',
  'Roboto-Italic.ttf',
];

const String _materialIconsFile = 'MaterialIcons-Regular.otf';

const List<String> _robotoAliases = <String>[
  'Roboto',
  'monospace',
  'RobotoMono',
  'sans-serif',
  'FlutterTest',
];

Future<ByteData> _requireFontBytes(String fileName) async {
  final file = File('$_materialFontsDir/$fileName');
  if (!file.existsSync()) {
    throw StateError('Required font file missing: ${file.path}');
  }
  final bytes = await file.readAsBytes();
  return ByteData.sublistView(bytes);
}

Future<void> _loadRealFonts() async {
  final fontsDir = Directory(_materialFontsDir);
  if (!fontsDir.existsSync()) return;

  for (final family in _robotoAliases) {
    final loader = FontLoader(family);
    for (final file in _robotoFiles) {
      loader.addFont(_requireFontBytes(file));
    }
    await loader.load();
  }

  final iconLoader = FontLoader('MaterialIcons');
  iconLoader.addFont(_requireFontBytes(_materialIconsFile));
  await iconLoader.load();
}

Future<void> _captureArtifactPng(
  WidgetTester tester,
  GlobalKey key,
  String fileName,
) async {
  await tester.runAsync(() async {
    final boundary =
        key.currentContext?.findRenderObject() as RenderRepaintBoundary?;
    if (boundary == null) return;
    final image = await boundary.toImage(pixelRatio: 1.0);
    final byteData = await image.toByteData(format: ui.ImageByteFormat.png);
    if (byteData == null) return;
    final file = File('$_artifactDir/$fileName');
    await file.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
    image.dispose();
  });
}

final class _FakeWakeups implements ScheduledScriptWakeups {
  const _FakeWakeups();

  @override
  WakeupSupport get support => const WakeupInProcessOnly();

  @override
  Future<WakeupStatus> sync() async => const WakeupStatus(
        support: WakeupInProcessOnly(),
        nextDueAtMs: null,
        armedCount: 0,
      );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUpAll(() async {
    await _loadRealFonts();
  });

  group('Desktop and Tablet Tasks & Timeline UX Audit', () {
    testWidgets(
      'Desktop Workstation: Scheduled Tasks, Active Background Swarm, and Script Schedule Dialog',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();
        final fixedTime = FakeScriptRunnerService.fixedNowMs;

        final seedTasks = <ScheduledScriptTask>[
          ScheduledScriptTask(
            taskId: 'task_cron_eval',
            label: 'Morning Model Benchmark & Eval',
            script: const RunScriptRequest(
              rootId: 'sandbox_vfs',
              relPath: 'eval_pipeline.py',
              runner: ScriptRunner.embeddedPython,
              args: <String>['--batch', '64', '--metrics'],
            ),
            spec: const ScheduleSpec.cron(expr: '0 9 * * *'),
            fireAtUnixMs: fixedTime,
            state: const ScheduledTaskState.armed(),
            createdAtMs: fixedTime,
            firedCount: 14,
            lastRun: ScriptRunSummary(
              startedAtMs: fixedTime,
              durationMs: BigInt.from(142),
              outcome: const ScriptRunOutcome.exited(code: 0),
              stdoutTail: 'Evaluation passed with 98.4% accuracy.',
              stderrTail: '',
            ),
          ),
          ScheduledScriptTask(
            taskId: 'task_delay_cache',
            label: 'Delayed Cache Garbage Collection',
            script: const RunScriptRequest(
              rootId: 'sandbox_vfs',
              relPath: 'clean_cache.sh',
              runner: ScriptRunner.systemShell,
              args: <String>[],
            ),
            spec: ScheduleSpec.delaySeconds(seconds: BigInt.from(300)),
            fireAtUnixMs: fixedTime,
            state: ScheduledTaskState.fired(firedAtMs: fixedTime),
            createdAtMs: fixedTime,
            firedCount: 1,
            lastRun: ScriptRunSummary(
              startedAtMs: fixedTime,
              durationMs: BigInt.from(48),
              outcome: const ScriptRunOutcome.exited(code: 0),
              stdoutTail: 'Trimmed 1.2 GiB transient shards.',
              stderrTail: '',
            ),
          ),
          ScheduledScriptTask(
            taskId: 'task_moe_audit',
            label: 'MoE Expert Gate Telemetry Audit',
            script: const RunScriptRequest(
              rootId: 'sandbox_vfs',
              relPath: 'moe_audit.py',
              runner: ScriptRunner.embeddedPython,
              args: <String>[],
            ),
            spec: const ScheduleSpec.cron(expr: '*/15 * * * *'),
            fireAtUnixMs: fixedTime,
            state: const ScheduledTaskState.disarmed(
              reason: 'Superseeded by v2 pipeline',
            ),
            createdAtMs: fixedTime,
            firedCount: 3,
            lastRun: null,
          ),
        ];

        final fakeService = FakeScriptRunnerService(
          caps: const ScriptRunnerCaps(
            embeddedPython: true,
            systemShell: true,
          ),
          eventsFor: (_) => const <ScriptRunEvent>[],
          initialTasks: seedTasks,
        );

        final container = ProviderContainer(
          overrides: <Override>[
            scriptRunnerServiceProvider.overrideWithValue(fakeService),
            scheduledScriptWakeupsProvider.overrideWithValue(
              const _FakeWakeups(),
            ),
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: AppTheme.dark(),
              builder: (context, child) => RepaintBoundary(
                key: boundaryKey,
                child: child!,
              ),
              home: const ScheduledTasksScreen(),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        // Verify task cards rendered.
        expect(
          find.text('Morning Model Benchmark & Eval'),
          findsOneWidget,
        );
        expect(
          find.text('Delayed Cache Garbage Collection'),
          findsOneWidget,
        );
        expect(
          find.text('MoE Expert Gate Telemetry Audit', skipOffstage: false),
          findsOneWidget,
        );
        expect(find.byKey(const Key('scheduled_tasks_list')), findsOneWidget);
        expect(
          find.byKey(const Key('scheduled_wakeup_status_line')),
          findsOneWidget,
        );
        debugPrint('TEST_DEBUG: Step 8 - before opening dialog');

        // Open ScheduleScriptDialog modal to audit the schedule creation experience.
        final BuildContext screenContext =
            tester.element(find.byKey(const Key('scheduled_tasks_screen')));
        ScheduleScriptDialog.show(
          screenContext,
          const RunScriptRequest(
            rootId: 'sandbox_vfs',
            relPath: 'eval_pipeline.py',
            runner: ScriptRunner.embeddedPython,
            args: <String>['--benchmark'],
          ),
          allowEditingScriptPath: true,
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        // Verify dialog contents.
        expect(find.byType(ScheduleScriptDialog), findsOneWidget);
        expect(find.text('Run eval_pipeline.py'), findsWidgets);

        await _captureArtifactPng(
          tester,
          boundaryKey,
          'desktop_08_scheduled_tasks_and_agent_runs.png',
        );

        // Dismiss the dialog cleanly.
        await tester.tap(
          find.descendant(
            of: find.byType(ScheduleScriptDialog),
            matching: find.text('Cancel'),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));
      },
    );

    testWidgets(
      'Tablet Landscape: Turn Timeline DAG, Checkpoint Search, and Rewind Confirm Dialog',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1024, 768);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        final sampleMessages = <ChatMessage>[
          ChatMessage(
            id: 'turn_1',
            role: MessageRole.user,
            content: 'Initialize Vulkan pipeline and bind LibAFL mutator',
            createdAt: DateTime(2026, 9, 23, 10, 0),
          ),
          ChatMessage(
            id: 'turn_2b',
            role: MessageRole.assistant,
            content: 'Configured LibAFL with Autarkie proc macro grammars.',
            createdAt: DateTime(2026, 9, 23, 10, 30),
            stats: const MessageStats(
              promptTokens: 100,
              completionTokens: 420,
              totalTokens: 520,
              tokensPerSecond: 461.5,
              totalDuration: Duration(milliseconds: 910),
            ),
          ),
          ChatMessage(
            id: 'turn_3',
            role: MessageRole.user,
            content: 'Wire SANCOV 8-bit counters and fast_rands token sampler',
            createdAt: DateTime(2026, 9, 23, 10, 45),
          ),
        ];

        final container = ProviderContainer(
          overrides: <Override>[
            chatProvider.overrideWith(
              (ref) => ChatNotifier(
                MockBackendService(),
                ref,
              )..state = ChatState(
                  messages: sampleMessages,
                  conversationId: 'conv_swarm_fuzz',
                ),
            ),
            conversationListProvider.overrideWith(
              (ref) => ConversationListNotifier(
                MockBackendService(),
              )..state = ConversationListState(
                  conversations: <ConversationItem>[
                    ConversationItem(
                      id: 'conv_swarm_fuzz',
                      title: 'LibAFL Autarkie Fuzzer Integration',
                      activeBranch: 'main',
                      preset: 'standard',
                      createdAt: DateTime(2026, 9, 23, 9, 30),
                      updatedAt: DateTime(2026, 9, 23, 10, 45),
                      messageCount: 3,
                    ),
                  ],
                ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              theme: AppTheme.dark(),
              builder: (context, child) => RepaintBoundary(
                key: boundaryKey,
                child: child!,
              ),
              home: const HistoryAndTimelineScreen(
                initialTab: HistorySubTab.checkpoints,
              ),
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        // Verify Checkpoints tab is active and DAG header is visible.
        expect(find.byType(HistoryAndTimelineScreen), findsOneWidget);
        expect(find.byType(SegmentedButton<HistorySubTab>), findsOneWidget);

        // Open RewindConfirmDialog over the timeline to audit the rewind confirmation flow.
        final BuildContext dialogContext =
            tester.element(find.byType(HistoryAndTimelineScreen));
        showDialog<RewindMode>(
          context: dialogContext,
          builder: (_) => const RewindConfirmDialog(
            plan: RewindPlan(
              mode: RewindMode.restoreAndContinue,
              filesRestored: <FileChange>[
                FileChange(
                  path: 'lib/fuzz/autarkie_grammar.rs',
                  changeType: FileChangeType.modified,
                ),
                FileChange(
                  path: 'lib/fuzz/sancov_harness.rs',
                  changeType: FileChangeType.added,
                ),
              ],
              irreversible: <SideEffectRecord>[
                SideEffectRecord(
                  kind: SideEffectKind.shellExecution,
                  description:
                      'cargo test --package autarkie-fuzz (exit 0) was already recorded to ledger',
                ),
              ],
            ),
            conversationId: 'conv_swarm_fuzz',
            branchId: 'feature/autarkie-fuzz',
            turnId: 'turn_2b',
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        // Verify rewind dialog elements.
        expect(find.byType(RewindConfirmDialog), findsOneWidget);
        expect(find.text('Confirm Rewind'), findsOneWidget);
        expect(
          find.textContaining('autarkie_grammar.rs', skipOffstage: false),
          findsWidgets,
        );

        await _captureArtifactPng(
          tester,
          boundaryKey,
          'tablet_05_turn_timeline_and_rewind_graph.png',
        );

        // Close dialog for clean finish.
        await tester.tap(find.text('Cancel'));
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 200));
      },
    );

    testWidgets(
      'Desktop/Web: LoRA Adapters Management, Header-Only ResourcePlan, and QLoRA Tuning Form',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final boundaryKey = GlobalKey();

        final sampleAdapters = <AdapterItemViewModel>[
          const AdapterItemViewModel(
            name: 'autarkie-specialist-lora',
            path: 'adapters/autarkie_r16.safetensors',
            rank: 16,
            scale: 2.0,
            sha256HexPrefix: '8f92a1c0d3',
            isActiveForConversation: true,
          ),
          const AdapterItemViewModel(
            name: 'vuln-reversing-lora-v2',
            path: 'adapters/ghidra_re_r32.safetensors',
            rank: 32,
            scale: 1.0,
            sha256HexPrefix: '4b11f7e890',
            isActiveForConversation: false,
          ),
        ];

        const samplePlan = FinetunePlanPreview(
          admitted: true,
          hostBytesPeak: 14 * 1024 * 1024,
          deviceBytesPeak: 18 * 1024 * 1024,
          scratchDiskBytes: 4 * 1024 * 1024,
        );

        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            builder: (context, child) => RepaintBoundary(
              key: boundaryKey,
              child: child!,
            ),
            home: AdaptersScreen(
              initialAdapters: sampleAdapters,
              initialPlanPreview: samplePlan,
            ),
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 300));

        // Verify adapters screen contents.
        expect(find.byType(AdaptersScreen), findsOneWidget);
        expect(
          find.text('autarkie-specialist-lora (r=16, s=2.00)'),
          findsOneWidget,
        );
        expect(find.text('Deactivate'), findsOneWidget);
        expect(find.text('Activate for Conversation'), findsOneWidget);
        expect(
          find.text(AdaptersScreenConstants.admittedLabel),
          findsOneWidget,
        );
        expect(
          find.text(AdaptersScreenConstants.startFinetuneLabel),
          findsOneWidget,
        );

        await _captureArtifactPng(
          tester,
          boundaryKey,
          'desktop_09_lora_adapters_and_finetune_plan.png',
        );
      },
    );
  });
}
