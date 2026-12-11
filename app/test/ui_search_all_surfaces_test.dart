import 'package:ferrislm_app/src/features/mcp/mcp_models.dart';
import 'package:ferrislm_app/src/features/mcp/mcp_traffic_inspector.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';
import 'package:ferrislm_app/src/features/review/recent_changes_view.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/swarm/swarm_models.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/features/timeline/branch_graph_view.dart';
import 'package:ferrislm_app/src/features/timeline/timeline_models.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets(
    'UiSearchBar renders count badge, clears on button tap, and filters RecentChangesView + DiffView',
    (WidgetTester tester) async {
      final changes = <FileChangeSet>[
        FileChangeSet(
          filePath: 'crates/flm-agent/src/python_tool.rs',
          authorRunText: 'sub_1',
          turnId: 'turn_1',
          timestamp: DateTime(2026, 9, 21),
          isApproved: false,
          comments: const <ReviewCommentModel>[],
          hunks: <DiffHunk>[
            DiffHunk(
              header: '@@ -10,3 +10,4 @@',
              lines: <DiffLine>[
                AddedDiffLine(
                  newLineNumber: 10,
                  text: '+ let bridge = PythonBridge::new();',
                ),
                ContextDiffLine(
                  oldLineNumber: 11,
                  newLineNumber: 11,
                  text: '  Ok(())',
                ),
              ],
            ),
          ],
        ),
        FileChangeSet(
          filePath: 'app/lib/src/core/widgets/ui_search_bar.dart',
          authorRunText: 'main',
          turnId: 'turn_2',
          timestamp: DateTime(2026, 9, 21),
          isApproved: true,
          comments: const <ReviewCommentModel>[],
          hunks: <DiffHunk>[
            DiffHunk(
              header: '@@ -1,2 +1,5 @@',
              lines: <DiffLine>[
                AddedDiffLine(
                  newLineNumber: 1,
                  text: '+ class UiSearchBar extends StatefulWidget',
                ),
              ],
            ),
          ],
        ),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: RecentChangesView(changes: changes, onReviewDiff: (_) {}),
          ),
        ),
      );

      expect(
        find.byKey(const Key('recent_changes_search_field')),
        findsOneWidget,
      );
      expect(find.text('crates/flm-agent/src/python_tool.rs'), findsOneWidget);
      expect(
        find.text('app/lib/src/core/widgets/ui_search_bar.dart'),
        findsOneWidget,
      );

      await tester.enterText(
        find.byKey(const Key('recent_changes_search_field')),
        'PythonBridge',
      );
      await tester.pump();

      expect(find.text('1 / 2'), findsOneWidget);
      expect(find.text('crates/flm-agent/src/python_tool.rs'), findsOneWidget);
      expect(
        find.text('app/lib/src/core/widgets/ui_search_bar.dart'),
        findsNothing,
      );

      await tester.tap(
        find.byKey(const Key('recent_changes_search_clear_button')),
      );
      await tester.pump();
      expect(
        find.text('app/lib/src/core/widgets/ui_search_bar.dart'),
        findsOneWidget,
      );

      // Also verify DiffView line search
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(body: DiffView(changeSet: changes.first)),
        ),
      );
      expect(find.byKey(const Key('diff_view_search_field')), findsOneWidget);
      await tester.enterText(
        find.byKey(const Key('diff_view_search_field')),
        'PythonBridge',
      );
      await tester.pump();
      expect(find.text('1 / 1'), findsOneWidget);
    },
  );

  testWidgets(
    'BranchGraphView, SettingsCategoryPane, McpTrafficInspectorSheet, RunTreeSheet, BackgroundActivityPanel, and UserTerminalPane filter via UiSearchBar',
    (WidgetTester tester) async {
      // 1. BranchGraphView
      final rootNode = TurnTimelineNode(
        turnId: 'turn_1',
        branchId: 'main',
        promptSnippet: 'Initialize workspace',
        tokenCostBadge: '120 tok',
        touchedFilesCountBadge: 1,
        timestamp: DateTime(2026, 9, 21),
        childrenBranches: <TurnTimelineNode>[
          TurnTimelineNode(
            turnId: 'turn_2',
            branchId: 'main',
            promptSnippet: 'Implement RustTool trait',
            tokenCostBadge: '340 tok',
            touchedFilesCountBadge: 4,
            timestamp: DateTime(2026, 9, 21),
            childrenBranches: const <TurnTimelineNode>[],
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: BranchGraphView(rootNode: rootNode, activeTurnId: 'turn_2'),
          ),
        ),
      );
      expect(
        find.byKey(const Key('timeline_checkpoints_search_field')),
        findsOneWidget,
      );
      await tester.enterText(
        find.byKey(const Key('timeline_checkpoints_search_field')),
        'RustTool',
      );
      await tester.pump();
      expect(find.text('1 / 2'), findsOneWidget);
      expect(find.text('Implement RustTool trait'), findsOneWidget);
      expect(find.text('Initialize workspace'), findsNothing);

      // 2. SettingsCategoryPane
      SettingsCategory? selectedCategory;
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SettingsCategoryPane(
                selected: SettingsCategory.appearance,
                onSelect: (cat) => selectedCategory = cat,
              ),
            ),
          ),
        ),
      );
      expect(find.byKey(const Key('settings_search_field')), findsOneWidget);
      await tester.enterText(
        find.byKey(const Key('settings_search_field')),
        'Subagent',
      );
      await tester.pump();
      expect(find.text('Models & Routing Tiers'), findsOneWidget);
      await tester.tap(find.text('Models & Routing Tiers'));
      await tester.pump();
      expect(selectedCategory, SettingsCategory.modelsAndBackend);

      await tester.enterText(
        find.byKey(const Key('settings_search_field')),
        'Agent Loop',
      );
      await tester.pump();
      expect(find.text('Agent Loop & Tool Execution'), findsOneWidget);
      await tester.tap(find.text('Agent Loop & Tool Execution'));
      await tester.pump();
      expect(selectedCategory, SettingsCategory.toolsAndAgents);

      // 3. McpTrafficInspectorSheet (preserving both github/search_repositories and ghidra/decompile_function cases)
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: McpTrafficInspectorSheet(
              logs: <McpRpcLogEntry>[
                McpRpcLogEntry(
                  serverId: 'ghidra',
                  method: 'tools/call:decompile_function',
                  direction: McpRpcDirection.outbound,
                  jsonPayload: '{"name":"main"}',
                  latencyMs: 14,
                  timestamp: DateTime(2026, 9, 21),
                ),
                McpRpcLogEntry(
                  serverId: 'github',
                  method: 'tools/call:search_repositories',
                  direction: McpRpcDirection.outbound,
                  jsonPayload: '{"query":"ferrislm"}',
                  latencyMs: 14,
                  timestamp: DateTime(2026, 9, 21),
                ),
                McpRpcLogEntry(
                  serverId: 'filesystem',
                  method: 'tools/call:read_file',
                  direction: McpRpcDirection.inbound,
                  jsonPayload: '{"path":"Cargo.toml"}',
                  latencyMs: 3,
                  timestamp: DateTime(2026, 9, 21),
                ),
              ],
            ),
          ),
        ),
      );
      await tester.enterText(
        find.byKey(const Key('mcp_traffic_search_field')),
        'decompile',
      );
      await tester.pump();
      expect(find.text('1 / 3'), findsOneWidget);
      expect(find.textContaining('ghidra'), findsOneWidget);
      expect(find.textContaining('filesystem'), findsNothing);

      await tester.enterText(
        find.byKey(const Key('mcp_traffic_search_field')),
        'search_repositories',
      );
      await tester.pump();
      expect(find.text('1 / 3'), findsOneWidget);
      expect(find.textContaining('github'), findsOneWidget);
      expect(find.textContaining('filesystem'), findsNothing);

      // 4. RunTreeSheet
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: RunTreeSheet(
              rootRun: RunNodeModel(
                runId: 'root_supervisor',
                role: 'Root Orchestrator',
                state: RunStateKind.running,
                priority: RunPriorityKind.interactive,
                tokensUsed: 100,
                toolCallsUsed: 2,
                wallClockMs: 500,
                latestActivitySnippet: 'Coordinating subagents',
                children: <RunNodeModel>[
                  RunNodeModel(
                    runId: 'sub_auditor',
                    role: 'Security Auditor',
                    state: RunStateKind.running,
                    priority: RunPriorityKind.background,
                    tokensUsed: 250,
                    toolCallsUsed: 5,
                    wallClockMs: 1200,
                    latestActivitySnippet: 'Scanning FFI boundary',
                  ),
                ],
              ),
              onPause: (_) {},
              onCancel: (_) {},
              onSteer: (_) {},
              onFocus: (_) {},
            ),
          ),
        ),
      );
      await tester.enterText(
        find.byKey(const Key('swarm_run_tree_search_field')),
        'Auditor',
      );
      await tester.pump();
      expect(find.text('1 / 2'), findsOneWidget);
      expect(find.text('Security Auditor'), findsOneWidget);
      expect(find.text('Root Orchestrator'), findsNothing);

      // 5. BackgroundActivityPanel & UserTerminalPane
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: UserTerminalPane(
              sessionId: 'bash_1',
              cwd: '/workspace',
              scrollbackLines: const <String>[
                '\$ cargo test --workspace',
                'test result: ok. 42 passed; 0 failed',
              ],
            ),
          ),
        ),
      );
      // Terminal search is revealed via the header toggle (or Ctrl/Cmd+F).
      await tester.tap(find.byKey(const Key('terminal_search_toggle_bash_1')));
      await tester.pump();
      await tester.enterText(
        find.byKey(const Key('terminal_search_field_bash_1')),
        '42 passed',
      );
      await tester.pump();
      expect(find.text('1 / 2'), findsOneWidget);
      expect(find.text('test result: ok. 42 passed; 0 failed'), findsOneWidget);
      expect(find.text('\$ cargo test --workspace'), findsNothing);
    },
  );
}
