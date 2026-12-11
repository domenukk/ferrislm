import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_result_view.dart';
import 'package:ferrislm_app/src/features/tool/presentation/trajectory_step_group_card.dart';

void main() {
  group('TrajectoryStepGroupCard widget tests (L42.13)', () {
    testWidgets(
      'shows every tool step by default, surfaces failed and bookmarked steps when folded, and toggles fold/unfold',
      (WidgetTester tester) async {
        final tools = <ToolExecution>[
          const ToolExecution(
            id: 'step_1',
            name: 'fs_read',
            rawArgs: '{"path": "Cargo.toml"}',
            lifecycle: ToolLifecycleState.done,
            duration: Duration(milliseconds: 500),
          ),
          const ToolExecution(
            id: 'step_2',
            name: 'grep_search',
            rawArgs: '{"query": "SlotPool"}',
            lifecycle: ToolLifecycleState.done,
            duration: Duration(milliseconds: 800),
            isBookmarked: true,
          ),
          const ToolExecution(
            id: 'step_3',
            name: 'shell_exec',
            rawArgs: '{"cmd": "cargo check"}',
            lifecycle: ToolLifecycleState.failed,
            duration: Duration(milliseconds: 1200),
            isError: true,
          ),
          const ToolExecution(
            id: 'step_4',
            name: 'fs_write',
            rawArgs: '{"path": "fix.rs"}',
            lifecycle: ToolLifecycleState.done,
            duration: Duration(milliseconds: 900),
          ),
        ];

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: TrajectoryStepGroupCard(tools: tools),
              ),
            ),
          ),
        );

        // Total duration: 500 + 800 + 1200 + 900 = 3400ms = 3.4s
        expect(
          find.text('Executed 4 tool steps · 3.4s'),
          findsOneWidget,
        );

        // Unfolded by default: every step is visible and the chevron offers folding.
        expect(
          tester
              .widgetList<Tooltip>(find.byType(Tooltip))
              .map((Tooltip t) => t.message),
          contains(StringConstants.tapToCollapse),
        );
        expect(find.text('fs_read'), findsOneWidget);
        expect(find.text('grep_search'), findsOneWidget);
        expect(find.text('shell_exec'), findsOneWidget);
        expect(find.text('fs_write'), findsOneWidget);

        // Folding keeps the bookmarked ('grep_search') and failed ('shell_exec')
        // steps surfaced and hides the routine ones.
        await tester.tap(
          find.text('Executed 4 tool steps · 3.4s'),
        );
        await tester.pumpAndSettle();

        expect(find.text('fs_read'), findsNothing);
        expect(find.text('fs_write'), findsNothing);
        expect(find.text('grep_search'), findsOneWidget);
        expect(find.text('shell_exec'), findsOneWidget);

        // Unfold again.
        await tester.tap(
          find.text('Executed 4 tool steps · 3.4s'),
        );
        await tester.pumpAndSettle();

        expect(find.text('fs_read'), findsOneWidget);
        expect(find.text('fs_write'), findsOneWidget);
      },
    );

    testWidgets(
      'MessageBubble uses TrajectoryStepGroupCard when tools count > 3',
      (WidgetTester tester) async {
        final tools = List<ToolExecution>.generate(
          5,
          (i) => ToolExecution(
            id: 't_$i',
            name: 'tool_$i',
            rawArgs: '{}',
            lifecycle: ToolLifecycleState.done,
            duration: const Duration(milliseconds: 200),
          ),
        );

        final msg = ChatMessage(
          id: 'assistant_1',
          role: MessageRole.assistant,
          content: 'Completed investigation.',
          tools: tools,
          createdAt: DateTime(2026, 9, 17),
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(child: MessageBubble(message: msg)),
              ),
            ),
          ),
        );

        expect(find.byType(TrajectoryStepGroupCard), findsOneWidget);
        expect(
          find.text('Executed 5 tool steps · 1.0s'),
          findsOneWidget,
        );
        // Completed steps stay visible after the final answer arrives.
        expect(find.byType(ToolCard), findsNWidgets(5));
      },
    );
  });

  group(
    'ToolResultView vertical height cap & Show full output toggle (L42.13)',
    () {
      testWidgets(
        'caps long multi-line output by default and expands when Show full output is tapped',
        (WidgetTester tester) async {
          final longLines = List<String>.generate(
            25,
            (i) => 'Line ${i + 1}: compiler diagnostic output payload',
          ).join('\n');

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: ToolResultView(result: longLines),
                ),
              ),
            ),
          );

          // Verify 'Show full output' toggle button is displayed
          expect(find.text('Show full output'), findsOneWidget);
          expect(find.text('(25 lines)'), findsOneWidget);

          // Line 25 should not be visible while truncated
          expect(
            find.textContaining('Line 25: compiler diagnostic output payload'),
            findsNothing,
          );

          // Tap 'Show full output'
          await tester.tap(find.text('Show full output'));
          await tester.pumpAndSettle();

          expect(find.text('Show less'), findsOneWidget);
          expect(
            find.textContaining('Line 25: compiler diagnostic output payload'),
            findsOneWidget,
          );
        },
      );

      testWidgets(
        'summarizes explored/edited/scripts, supports Hide noise, and shows full scripts & files manifest when expanded',
        (WidgetTester tester) async {
          final tools = <ToolExecution>[
            const ToolExecution(
              id: 's1',
              name: 'view_file',
              rawArgs: '{"AbsolutePath": "/repo/src/main.rs"}',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 200),
            ),
            const ToolExecution(
              id: 's2',
              name: 'replace_file_content',
              rawArgs: '{"TargetFile": "/repo/src/lib.rs"}',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 300),
            ),
            const ToolExecution(
              id: 's3',
              name: 'run_command',
              rawArgs: '{"CommandLine": "cargo test --workspace"}',
              lifecycle: ToolLifecycleState.failed,
              isError: true,
              duration: Duration(milliseconds: 500),
            ),
            const ToolExecution(
              id: 's4',
              name: 'grep_search',
              rawArgs: '{"Query": "Engine::load"}',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 100),
            ),
          ];

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: TrajectoryStepGroupCard(tools: tools),
                ),
              ),
            ),
          );

          // Unfolded by default: every touched artifact is reachable from the single Run Artifacts
          // strip, and the per-category counts live on the filter chips.
          expect(
            find.byKey(
              const Key('run_artifact_script_cargo test --workspace'),
            ),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('run_artifact_edit_src/lib.rs')),
            findsOneWidget,
          );
          expect(find.text('Files Edited (1)'), findsOneWidget);
          expect(find.text('Files Read (2)'), findsOneWidget);
          // The chips replace the prose breakdown rather than repeating it.
          expect(
            find.text('Explored 2 files · Edited 1 file · Ran 1 script'),
            findsNothing,
          );
          // The artifacts are listed exactly once: the old Quick Manifest
          // repeated all three categories a second time.
          expect(find.textContaining('Edited Files ('), findsNothing);
          expect(find.textContaining('Read / Searched'), findsNothing);
          expect(
            find.textContaining('Executed Scripts & Commands'),
            findsNothing,
          );

          // Folding shows the prose breakdown and keeps the failed step surfaced.
          await tester.tap(
            find.text('Executed 4 tool steps · 1.1s'),
          );
          await tester.pumpAndSettle();
          expect(
            find.text('Explored 2 files · Edited 1 file · Ran 1 script'),
            findsOneWidget,
          );
          expect(find.text('Hide noise'), findsOneWidget);
          expect(find.text('run_command'), findsOneWidget);

          // 'Hide noise' hides even surfaced error steps.
          await tester.tap(find.text('Hide noise'));
          await tester.pumpAndSettle();
          expect(find.text('run_command'), findsNothing);
          expect(find.text('Show alerts'), findsOneWidget);

          // Tap the single-line minimize button to fold the entire group to 1 line
          await tester.tap(
            find.byKey(const Key('minimize_step_group_single_line_btn')),
          );
          await tester.pumpAndSettle();

          expect(
            find.text('Executed 4 tool steps · 1.1s'),
            findsOneWidget,
          );
          expect(
            find.text('Explored 2 files · Edited 1 file · Ran 1 script'),
            findsNothing,
          );
          expect(
            find.byKey(const Key('run_artifacts_summary_strip')),
            findsNothing,
          );
        },
      );

      testWidgets(
        'L165.B.5: tool chain shows completed shell output by default and folds a step to a 1-line row on tap',
        (WidgetTester tester) async {
          final tools = <ToolExecution>[
            const ToolExecution(
              id: 'c1',
              name: 'view_file',
              rawArgs: '{"AbsolutePath": "/repo/src/lib.rs"}',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 100),
              isCollapsed: false,
            ),
            const ToolExecution(
              id: 'c2',
              name: 'run_command',
              rawArgs: '{"CommandLine": "cargo test -p flm-runtime"}',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 400),
              isCollapsed: false,
              resultPreview: 'test result: ok. 14 passed; 0 failed',
            ),
          ];

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: TrajectoryStepGroupCard(
                    tools: tools,
                    alwaysShowHeader: true,
                  ),
                ),
              ),
            ),
          );

          // The chain and its completed shell step are unfolded: full output visible.
          expect(find.text('Executed 2 tool steps · 0.5s'), findsOneWidget);
          expect(
            find.textContaining('test result: ok. 14 passed; 0 failed'),
            findsOneWidget,
          );

          // Tapping the step folds it to a 1-line row with inline command & exit 0.
          final Finder shellCard = find.byKey(const Key('tool_card_c2'));
          await tester
              .tapAt(tester.getTopLeft(shellCard) + const Offset(24, 16));
          await tester.pumpAndSettle();

          expect(find.text(r'$ cargo test -p flm-runtime'), findsOneWidget);
          expect(find.text('exit 0'), findsOneWidget);
          expect(
            find.textContaining('test result: ok. 14 passed; 0 failed'),
            findsNothing,
          );
        },
      );

      testWidgets(
        'formats fast sub-100ms total durations in milliseconds instead of 0.0s',
        (WidgetTester tester) async {
          const List<ToolExecution> fastTools = <ToolExecution>[
            ToolExecution(
              id: 'f1',
              name: 'file_read',
              rawArgs: '{"path":"a.ts"}',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 2),
            ),
            ToolExecution(
              id: 'f2',
              name: 'file_read',
              rawArgs: '{"path":"b.ts"}',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 3),
            ),
            ToolExecution(
              id: 'f3',
              name: 'file_read',
              rawArgs: '{"path":"c.ts"}',
              lifecycle: ToolLifecycleState.done,
              duration: Duration(milliseconds: 1),
            ),
          ];

          await tester.pumpWidget(
            const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: TrajectoryStepGroupCard(
                    tools: fastTools,
                    alwaysShowHeader: true,
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(find.text('Executed 3 tool steps · 6ms'), findsOneWidget);
          expect(find.textContaining('0.0s'), findsNothing);
        },
      );
    },
  );
}
