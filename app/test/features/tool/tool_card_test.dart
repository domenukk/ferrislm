import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/all_run_artifacts_sheet.dart';
import 'package:ferrislm_app/src/features/tool/presentation/parsed_tool_activity.dart';
import 'package:ferrislm_app/src/features/tool/presentation/shell_command_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_result_view.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';

void main() {
  group('L18.10 Tool Card Presentation Tests', () {
    testWidgets('renders queued state correctly', (tester) async {
      const tool = ToolExecution(
        id: 't_1',
        name: 'web_search',
        rawArgs: '{"query": "flm docs"}',
        lifecycle: ToolLifecycleState.queued,
      );

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(body: ToolCard(tool: tool)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('web_search'), findsOneWidget);
      expect(find.text(StringConstants.toolStatusQueued), findsOneWidget);
      expect(find.byIcon(Icons.search), findsOneWidget);
    });

    testWidgets('renders running state with progress indicator', (
      tester,
    ) async {
      const tool = ToolExecution(
        id: 't_2',
        name: 'file_reader',
        rawArgs: '{"path": "/tmp/test.txt"}',
        lifecycle: ToolLifecycleState.running,
        isCollapsed: false,
      );

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(body: ToolCard(tool: tool)),
        ),
      );
      await tester.pump();

      expect(find.text('file_reader'), findsOneWidget);
      expect(find.byType(CircularProgressIndicator), findsOneWidget);
      expect(find.text(StringConstants.toolStatusRunning), findsOneWidget);
    });

    testWidgets('renders done state with duration', (tester) async {
      const tool = ToolExecution(
        id: 't_3',
        name: 'calculator',
        rawArgs: '{"expr": "42 * 2"}',
        lifecycle: ToolLifecycleState.done,
        duration: Duration(milliseconds: 350),
        resultPreview: '{"result": 84}',
        isCollapsed: false,
      );

      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(body: ToolCard(tool: tool)),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('calculator'), findsOneWidget);
      expect(find.text('350ms'), findsOneWidget);
      expect(find.byType(ToolResultView), findsOneWidget);
      // Humanized label, not the raw JSON key.
      expect(find.text('Result'), findsOneWidget);
      expect(find.text('result:'), findsNothing);
      expect(find.text('84'), findsOneWidget);
    });

    testWidgets('toggles collapse state on card tap', (tester) async {
      var toggled = false;
      const tool = ToolExecution(
        id: 't_4',
        name: 'code_eval',
        rawArgs: '{"code": "print(1)"}',
        lifecycle: ToolLifecycleState.done,
        isCollapsed: false,
        resultPreview: '1\n',
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ToolCard(tool: tool, onToggleCollapse: () => toggled = true),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Arguments are shown as labelled rows, never as the raw JSON payload.
      expect(find.text('Code'), findsOneWidget);
      expect(find.text('print(1)'), findsOneWidget);
      expect(find.text('{"code": "print(1)"}'), findsNothing);

      await tester.tap(find.byType(ToolCard));
      await tester.pumpAndSettle();

      expect(toggled, isTrue);
      // When collapsed, args are hidden
      expect(find.text('Code'), findsNothing);
      expect(find.text('print(1)'), findsNothing);
    });

    testWidgets('ToolResultView copy button copies output', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: ToolResultView(result: 'Plain text output from tool'),
          ),
        ),
      );
      await tester.pumpAndSettle();

      final copyBtn = find.byTooltip(StringConstants.copyMessage);
      expect(copyBtn, findsOneWidget);

      await tester.tap(copyBtn);
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.copiedToClipboard), findsOneWidget);
      await tester.pump(const Duration(seconds: 3));
    });

    testWidgets('JSON results are humanized, not dumped raw', (tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: ToolResultView(
              result: '{"exit_code":0,"lines_read":120}',
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Same humanization the argument rows use — no raw snake_case keys and
      // no JSON punctuation reaching the reader.
      expect(find.text('Exit code'), findsOneWidget);
      expect(find.text('Lines read'), findsOneWidget);
      expect(find.text('exit_code:'), findsNothing);
      expect(find.text('lines_read:'), findsNothing);
      expect(find.text('0'), findsOneWidget);
      expect(find.text('120'), findsOneWidget);
    });

    testWidgets(
      'completed shell ToolCard with streamLines minimizes cleanly to a single line with inline command preview',
      (tester) async {
        const tool = ToolExecution(
          id: 't_shell_done',
          name: 'shell',
          rawArgs: '{"command": "uname -a"}',
          lifecycle: ToolLifecycleState.done,
          duration: Duration(milliseconds: 42),
          isCollapsed: false,
          streamLines: <ToolStreamLine>[
            ToolStreamLine(text: 'Linux localhost 6.1.0-android14'),
          ],
          resultPreview: 'Linux localhost 6.1.0-android14\n',
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(body: ToolCard(tool: tool)),
          ),
        );
        await tester.pumpAndSettle();

        // Completed shell tool renders synthesized ShellCommandCard and suppresses redundant streamLines ring buffer and ToolResultView
        expect(find.byType(ShellCommandCard), findsOneWidget);
        expect(
          find.byKey(const Key('tool_card_ring_buffer_t_shell_done')),
          findsNothing,
        );
        expect(find.byType(ToolResultView), findsNothing);

        // Tap card to minimize to a single line
        await tester.tap(find.text('shell'));
        await tester.pumpAndSettle();

        // Shell card, stream lines, and live tail must all be hidden when completed & collapsed
        expect(find.byType(ShellCommandCard), findsNothing);
        expect(
          find.byKey(const Key('tool_card_ring_buffer_t_shell_done')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('tool_card_live_tail_t_shell_done')),
          findsNothing,
        );
        // Inline command summary is shown in the single-line header
        expect(find.text(r'$ uname -a'), findsOneWidget);
      },
    );

    testWidgets(
      'ToolStatusBadge renders Failed instead of Completed when lifecycle is done but isError is true',
      (tester) async {
        const tool = ToolExecution(
          id: 't_err_done',
          name: 'calculator',
          rawArgs: '{"expr": "1 / 0"}',
          lifecycle: ToolLifecycleState.done,
          duration: Duration(milliseconds: 120),
          isError: true,
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(body: ToolStatusBadge(tool: tool)),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.toolStatusFailed), findsOneWidget);
        expect(find.text(StringConstants.toolStatusDone), findsNothing);
        expect(find.text('120ms'), findsNothing);
      },
    );

    testWidgets(
      'TrajectoryStepGroupCard invalidates cached activities on non-last tool update and keeps category chips in a horizontal row',
      (tester) async {
        final initialTools = <ToolExecution>[
          const ToolExecution(
            id: 'step_1',
            name: 'read_file',
            rawArgs: '{"path": "src/a.rs"}',
            lifecycle: ToolLifecycleState.running,
          ),
          const ToolExecution(
            id: 'step_2',
            name: 'edit_file',
            rawArgs: '{"path": "src/b.rs"}',
            lifecycle: ToolLifecycleState.done,
          ),
          const ToolExecution(
            id: 'step_3',
            name: 'shell',
            rawArgs: '{"command": "cargo check"}',
            lifecycle: ToolLifecycleState.done,
          ),
          const ToolExecution(
            id: 'step_4',
            name: 'read_file',
            rawArgs: '{"path": "src/c.rs"}',
            lifecycle: ToolLifecycleState.done,
          ),
        ];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: TrajectoryStepGroupCard(
                tools: initialTools,
                initiallyExpanded: true,
                alwaysShowHeader: true,
              ),
            ),
          ),
        );
        await tester.pump();

        // Non-last tool (step_1) is running so "Active: src/a.rs" is shown
        expect(find.text('Active: src/a.rs'), findsOneWidget);

        // Category ChoiceChips are wrapped in a horizontal SingleChildScrollView
        expect(find.byType(ChoiceChip), findsNWidgets(4));
        expect(
          find.ancestor(
            of: find.widgetWithText(ChoiceChip, 'All (4)'),
            matching: find.byWidgetPredicate(
              (w) =>
                  w is SingleChildScrollView &&
                  w.scrollDirection == Axis.horizontal,
            ),
          ),
          findsOneWidget,
        );

        // Update non-last tool (step_1) from running to done without changing last tool
        final updatedTools = <ToolExecution>[
          initialTools[0].copyWith(lifecycle: ToolLifecycleState.done),
          initialTools[1],
          initialTools[2],
          initialTools[3],
        ];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: TrajectoryStepGroupCard(
                tools: updatedTools,
                initiallyExpanded: true,
                alwaysShowHeader: true,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Cache was invalidated so "Active: src/a.rs" is gone
        expect(find.text('Active: src/a.rs'), findsNothing);

        // Select Scripts category chip, then update tools to remove scripts -> resets to All
        await tester.tap(find.widgetWithText(ChoiceChip, 'Scripts & Cmds (1)'));
        await tester.pumpAndSettle();

        final withoutScripts = <ToolExecution>[
          updatedTools[0],
          updatedTools[1],
          updatedTools[3],
        ];
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: TrajectoryStepGroupCard(
                tools: withoutScripts,
                initiallyExpanded: true,
                alwaysShowHeader: true,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final allChip = tester.widget<ChoiceChip>(
          find.widgetWithText(ChoiceChip, 'All (3)'),
        );
        expect(allChip.selected, isTrue);
      },
    );

    testWidgets(
      'AllRunArtifactsView uses deduplicated counts in section headers',
      (tester) async {
        const editTool1 = ToolExecution(
          id: 'e1',
          name: 'edit_file',
          rawArgs: '{"path": "src/lib.rs"}',
          lifecycle: ToolLifecycleState.done,
        );
        const editTool2 = ToolExecution(
          id: 'e2',
          name: 'edit_file',
          rawArgs: '{"path": "src/lib.rs"}',
          lifecycle: ToolLifecycleState.done,
        );
        final editedList = <ParsedToolActivity>[
          ParsedToolActivity.classifyTool(editTool1),
          ParsedToolActivity.classifyTool(editTool2),
        ];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: AllRunArtifactsView(
                editedList: editedList,
                scriptsList: const <ParsedToolActivity>[],
                exploredList: const <ParsedToolActivity>[],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Edited Files (1)'), findsOneWidget);
        expect(find.text('Edited Files (2)'), findsNothing);
      },
    );
  });
}
