import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/features/activity/background_activity_panel.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_models.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_settings_screen.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_traffic_inspector.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/android_exit_info.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/trace_export_bundle.dart';
import 'package:ferrislm_app/src/features/nerd_stats/presentation/turn_nerd_stats_modal.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/android_memory_limiter_card.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/expert_activation_heatmap.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_hud.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_trace_export_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  setUp(ModalGate.resetForTesting);

  group('ActivitySnapshotModel & BackgroundActivityPanel', () {
    test(
      'ActivitySnapshotModel.fromJson converts Map<Object?, Object?> nested maps and supports value equality',
      () {
        final Map<Object?, Object?> rawPlatformMap = <Object?, Object?>{
          'tasks': <Object?>[
            <Object?, Object?>{
              'task_id': 'task_101',
              'tool_name': 'background_shell',
              'state': 'running',
              'headline': 'Running cargo check',
              'script_description': 'cargo check --workspace',
              'cwd': '/workspace',
              'ram_used_bytes': 67108864,
              'child_subagent_runs': <Object?>[
                <Object?, Object?>{
                  'subagent_run_id': 'sub_nested_1',
                  'role': 'Reviewer',
                  'model_id': 'qwen3.5-0.8b',
                  'steps_completed': 2,
                  'max_steps': 8,
                  'is_active': true,
                },
              ],
            },
          ],
          'subagents': <Object?>[
            <Object?, Object?>{
              'subagent_run_id': 'sub_201',
              'role': 'Security Auditor',
              'model_id': 'qwen3-0.6b',
              'steps_completed': 3,
              'max_steps': 12,
              'is_active': true,
              'tokens_generated': 128,
            },
          ],
          'timers': <Object?>[
            <Object?, Object?>{
              'timer_id': 'tmr_301',
              'prompt': 'Run nightly regression',
              'fire_at_unix_ms': 1760000000000,
              'state': 'armed',
              'schedule_spec': '0 3 * * *',
            },
          ],
          'goals': <Object?>[
            <Object?, Object?>{
              'goal_id': 'goal_401',
              'statement': 'Keep all tests green',
              'iteration': 2,
              'max_iterations': 10,
              'last_verdict': 'InProgress',
            },
          ],
          'parked': <Object?, Object?>{
            'run_id': 'run_501',
            'pending_handles': <Object?>['task_101', 'sub_201'],
            'wake_policy': 'WaitAll',
            'next_check_in_at_ms': 1760000060000,
          },
        };

        final ActivitySnapshotModel parsedA =
            ActivitySnapshotModel.fromJson(rawPlatformMap);
        final ActivitySnapshotModel parsedB =
            ActivitySnapshotModel.fromJson(rawPlatformMap);

        expect(parsedA.tasks, hasLength(1));
        expect(parsedA.tasks.first.childSubagentRuns, hasLength(1));
        expect(parsedA.subagents, hasLength(1));
        expect(parsedA.timers, hasLength(1));
        expect(parsedA.timers.first.isArmed, isTrue);
        expect(parsedA.goals, hasLength(1));
        expect(parsedA.parked, isNotNull);
        expect(parsedA, equals(parsedB));
        expect(parsedA.hashCode, equals(parsedB.hashCode));
      },
    );

    testWidgets(
      'BackgroundActivityPanel and ActivityQuickRunnerCard use compact hints on narrow cards',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(800, 900));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        const ActivitySnapshotModel snapshot = ActivitySnapshotModel(
          tasks: <ActivityTaskItem>[
            ActivityTaskItem(
              taskId: 'task_1',
              toolName: 'bash',
              stateLabel: 'running',
              headline: 'Running build',
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: BackgroundActivityPanel(
                initialSnapshot: snapshot,
                expandFullWidth: true,
                onCancelHandle: (_) {},
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.text('Command or script...'), findsOneWidget);
      },
    );
  });

  group('McpServerConfigModel, McpSettingsScreen & McpTrafficInspectorSheet',
      () {
    test(
      'McpServerConfigModel.copyWith(tools: ...) updates discoveredToolsCount by default',
      () {
        const McpServerConfigModel initial = McpServerConfigModel(
          serverId: 'brave-search',
          commandOrUrl: 'npx -y @modelcontextprotocol/server-brave-search',
          envVars: <String, String>{},
          isEnabled: true,
          healthStatus: McpServerHealth.connected,
          discoveredToolsCount: 0,
          taintBadge: McpTaintLevel.externalMcp,
        );

        final McpServerConfigModel updated = initial.copyWith(
          tools: const <McpToolDescriptor>[
            McpToolDescriptor(
              fullyQualifiedName: 'brave-search__web_search',
              description: 'Search the web',
              jsonSchemaPreview: '{}',
            ),
            McpToolDescriptor(
              fullyQualifiedName: 'brave-search__local_search',
              description: 'Search local places',
              jsonSchemaPreview: '{}',
            ),
          ],
        );

        expect(updated.discoveredToolsCount, equals(2));
        expect(updated.tools, hasLength(2));
      },
    );

    testWidgets(
      'McpTrafficInspectorSheet renders duplicate-millisecond logs without key collision',
      (WidgetTester tester) async {
        final DateTime sameInstant = DateTime.utc(2026, 10, 16, 12, 0, 0, 123);
        final List<McpRpcLogEntry> duplicateLogs = <McpRpcLogEntry>[
          McpRpcLogEntry(
            timestamp: sameInstant,
            direction: McpRpcDirection.inbound,
            serverId: 'ghidra-mcp',
            method: 'tools/call',
            jsonPayload: '{"jsonrpc":"2.0","id":1,"result":{"ok":true}}',
            latencyMs: 5,
          ),
          McpRpcLogEntry(
            timestamp: sameInstant,
            direction: McpRpcDirection.inbound,
            serverId: 'ghidra-mcp',
            method: 'tools/call',
            jsonPayload: '{"jsonrpc":"2.0","id":1,"result":{"ok":true}}',
            latencyMs: 5,
          ),
        ];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: McpTrafficInspectorSheet(logs: duplicateLogs),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(McpTrafficInspectorSheet.logCardKey(duplicateLogs.first)),
          findsOneWidget,
        );
        expect(find.byType(Card), findsNWidgets(2));
      },
    );

    testWidgets(
      'McpSettingsScreen renders commandOrUrl up to 2 lines and tool rows cleanly on 390px phone',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(390, 844));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        const McpServerConfigModel server = McpServerConfigModel(
          serverId: 'brave-search',
          commandOrUrl: 'npx -y @modelcontextprotocol/server-brave-search',
          envVars: <String, String>{},
          isEnabled: true,
          healthStatus: McpServerHealth.connected,
          discoveredToolsCount: 1,
          taintBadge: McpTaintLevel.externalMcp,
          tools: <McpToolDescriptor>[
            McpToolDescriptor(
              fullyQualifiedName: 'brave-search__brave_web_search',
              description: 'Performs a web search using the Brave Search API.',
              jsonSchemaPreview: '{}',
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: McpSettingsScreen(
              hostMcpServerEnabled: true,
              onHostMcpServerToggle: (_) {},
              connectedClientsCount: 1,
              servers: const <McpServerConfigModel>[server],
              onToolPermissionChanged: (_, __, ___) {},
              onAddServer: () {},
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Text subtitleText = tester.widget<Text>(
          find.text('npx -y @modelcontextprotocol/server-brave-search'),
        );
        expect(subtitleText.maxLines, equals(2));
      },
    );
  });

  group('NerdStats Heatmap, Modal, HUD, and Providers', () {
    testWidgets(
      'ExpertActivationHeatmap renders a 128-expert layer on a 390px viewport without overflow',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(390, 844));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final List<List<int>> heatmap128 = <List<int>>[
          List<int>.generate(128, (int i) => i % 5),
          List<int>.generate(128, (int i) => (i + 2) % 7),
        ];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Padding(
                padding: const EdgeInsets.all(16),
                child: ExpertActivationHeatmap(heatmap: heatmap128),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.byType(ExpertActivationHeatmapCell), findsNWidgets(256));
        final ExpertActivationHeatmapCell firstCell =
            tester.widget<ExpertActivationHeatmapCell>(
          find.byType(ExpertActivationHeatmapCell).first,
        );
        expect(firstCell.horizontalMargin, equals(0.0));
      },
    );

    for (final Size viewport in const <Size>[Size(390, 844), Size(800, 1024)]) {
      testWidgets(
        'TurnNerdStatsModal renders on ${viewport.width.toInt()}px without truncating Q4_64 SafeTensors (Streamed MoE)',
        (WidgetTester tester) async {
          await tester.binding.setSurfaceSize(viewport);
          tester.view.physicalSize = viewport;
          tester.view.devicePixelRatio = 1.0;
          addTearDown(() {
            tester.binding.setSurfaceSize(null);
            tester.view.resetPhysicalSize();
            tester.view.resetDevicePixelRatio();
          });

          const String weightsFormat = 'Q4_64 SafeTensors (Streamed MoE)';
          const MessageStats stats = MessageStats(
            tokensPerSecond: 48.2,
            totalDuration: Duration(milliseconds: 1120),
            ttftMs: 88.0,
            promptTokens: 128,
            completionTokens: 64,
            totalTokens: 192,
            modelId: 'local:gemma4-26b-a4b-it-q4',
            weightsFormat: weightsFormat,
            peakRssBytes: 1503238553,
            peakVramBytes: 671088640,
            expertsLoadedFromDiskCount: 4,
            bytesStreamedFromDisk: 25165824,
          );

          await tester.pumpWidget(
            const MaterialApp(
              home: Scaffold(
                body: TurnNerdStatsModal(stats: stats),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(tester.takeException(), isNull);
          expect(find.text('gemma4-26b-a4b-it-q4'), findsOneWidget);
          final Finder weightsFinder = find.descendant(
            of: find.byKey(const Key(NerdStatsConstants.summaryCardModelKey)),
            matching: find.text(weightsFormat),
          );
          expect(weightsFinder, findsOneWidget);
          final Text weightsText = tester.widget<Text>(weightsFinder);
          expect(weightsText.maxLines, equals(2));
          final RenderParagraph paragraph =
              tester.renderObject<RenderParagraph>(weightsFinder);
          expect(paragraph.didExceedMaxLines, isFalse);
        },
      );
    }

    test(
      'NerdStatsData, MemoryBudgetClampPolicy equality and TraceExportBundle peak RSS across history',
      () {
        final DateTime now = DateTime.utc(2026, 10, 16, 15, 0);
        final NerdStatsData d1 = NerdStatsData.initial().copyWith(
          timestamp: now,
          hostRssMb: 512.0,
        );
        final NerdStatsData d2 = NerdStatsData.initial().copyWith(
          timestamp: now,
          hostRssMb: 512.0,
        );
        expect(d1, equals(d2));
        expect(d1.hashCode, equals(d2.hashCode));

        const MemoryBudgetClampPolicy p1 = MemoryBudgetClampPolicy(
          isClampedForAnonSwapSafety: true,
          clampedContextBudget: 2048,
          clampedSlotPoolTargetBytes: 268435456,
          scaleFactor: 0.5,
        );
        const MemoryBudgetClampPolicy p2 = MemoryBudgetClampPolicy(
          isClampedForAnonSwapSafety: true,
          clampedContextBudget: 2048,
          clampedSlotPoolTargetBytes: 268435456,
          scaleFactor: 0.5,
        );
        expect(p1, equals(p2));
        expect(p1.hashCode, equals(p2.hashCode));

        final NerdStatsData peakSample = d1.copyWith(hostRssMb: 1024.0);
        final TraceExportBundle bundle = TraceExportBundle.fromData(
          currentData: d1,
          history: <NerdStatsData>[d1, peakSample],
          deviceInfo: const <String, dynamic>{'platform': 'linux'},
        );
        expect(
          bundle.summary['peak_host_rss_bytes'],
          equals((1024.0 * 1024 * 1024).round()),
        );
      },
    );

    testWidgets(
      'NerdStatsHud renders on 390px phone when idle and displays thermalState.displayName',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(390, 844));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              nerdStatsEnabledProvider.overrideWith((_) => true),
            ],
            child: const MaterialApp(
              home: Scaffold(body: NerdStatsHud()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key(NerdStatsConstants.hudCardKey)),
          findsOneWidget,
        );
        expect(find.text('Nominal'), findsOneWidget);
      },
    );

    testWidgets(
      'AndroidMemoryLimiterCard renders Clamped KV Context when clamped even without exitRecord',
      (WidgetTester tester) async {
        final NerdStatsData clampedStats = NerdStatsData.initial().copyWith(
          isClampedForAnonSwapSafety: true,
          contextBudget: 2048,
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: AndroidMemoryLimiterCard(stats: clampedStats),
            ),
          ),
        );

        expect(
          find.textContaining('Clamped KV Context: 2048 tok'),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'TurnNerdStatsModal.show and NerdStatsTraceExportCard route through ModalGate.show',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    const NerdStatsTraceExportCard(),
                    Builder(
                      builder: (BuildContext context) => ElevatedButton(
                        onPressed: () => TurnNerdStatsModal.show(
                          context,
                          const MessageStats(modelId: 'edge0-8b'),
                        ),
                        child: const Text('Show Turn Stats'),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );

        await tester.tap(
          find.byKey(const Key(NerdStatsConstants.traceExportButtonKey)),
        );
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(1));
        Navigator.of(tester.element(find.byType(Dialog))).pop();
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(0));

        await tester.tap(find.text('Show Turn Stats'));
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(1));
      },
    );
  });
}
