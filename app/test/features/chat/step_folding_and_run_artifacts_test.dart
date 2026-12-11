import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';

void main() {
  group(
    'Full-insight step display and Run Artifacts visibility',
    () {
      testWidgets(
        'keeps reasoning and every tool step unfolded while the turn runs and after it completes, with run artifacts visible',
        (WidgetTester tester) async {
          Widget buildMessage(ChatMessage msg) {
            return ProviderScope(
              child: MaterialApp(
                home: Scaffold(
                  body: SingleChildScrollView(
                    child: MessageBubble(message: msg),
                  ),
                ),
              ),
            );
          }

          // 1. Thinking streams: the full trace is shown, not a 1-line preview.
          final ChatMessage phase1Thinking = ChatMessage(
            id: 'msg_1',
            role: MessageRole.assistant,
            content: '',
            isStreaming: true,
            reasoning: const ReasoningState(
              text: 'Analyzing workspace files\nand planning patch...',
              isGenerating: true,
            ),
            tools: const <ToolExecution>[],
            createdAt: DateTime(2026, 9, 24),
          );

          await tester.pumpWidget(buildMessage(phase1Thinking));
          await tester.pump();

          expect(
            find.bySemanticsLabel(StringConstants.hideReasoning),
            findsOneWidget,
          );
          expect(find.textContaining('and planning patch'), findsOneWidget);

          // 2. Tool step #1 arrives: reasoning stays visible, step #1 shows its output.
          const ToolExecution step1Read = ToolExecution(
            id: 'step_1',
            name: 'file_read',
            rawArgs: '{"path": "/repo/src/main.rs"}',
            resultPreview: 'fn main() { println!("hello"); }',
            lifecycle: ToolLifecycleState.running,
            duration: Duration(milliseconds: 120),
          );
          final ChatMessage phase2Step1 = phase1Thinking.copyWith(
            reasoning: phase1Thinking.reasoning.copyWith(isGenerating: false),
            tools: const <ToolExecution>[step1Read],
          );

          await tester.pumpWidget(buildMessage(phase2Step1));
          await tester.pump();

          expect(find.textContaining('and planning patch'), findsOneWidget);
          expect(
            find.textContaining('fn main() { println!("hello"); }'),
            findsOneWidget,
          );

          // 3. Tool step #2 arrives: step #1 is NOT folded away.
          final ToolExecution step1Done = step1Read.copyWith(
            lifecycle: ToolLifecycleState.done,
          );
          const ToolExecution step2Edit = ToolExecution(
            id: 'step_2',
            name: 'edit_file',
            rawArgs: '{"path": "/repo/src/lib.rs"}',
            resultPreview: '@@ -1,3 +1,4 @@\n+pub mod scheduler;',
            lifecycle: ToolLifecycleState.running,
            duration: Duration(milliseconds: 240),
          );
          final ChatMessage phase3Step2 = phase2Step1.copyWith(
            tools: <ToolExecution>[step1Done, step2Edit],
          );

          await tester.pumpWidget(buildMessage(phase3Step2));
          await tester.pump();

          expect(
              find.byKey(const Key('compact_file_pill_step_1')), findsNothing);
          expect(
            find.textContaining('fn main() { println!("hello"); }'),
            findsOneWidget,
          );
          expect(find.textContaining('@@ -1,3 +1,4 @@'), findsOneWidget);

          // 4. Tool step #3 arrives: all earlier steps stay unfolded.
          final ToolExecution step2Done = step2Edit.copyWith(
            lifecycle: ToolLifecycleState.done,
          );
          const ToolExecution step3Script = ToolExecution(
            id: 'step_3',
            name: 'python',
            rawArgs: '{"script": "python3 verify_tiers.py"}',
            resultPreview: 'All 14 tier tests passed.',
            lifecycle: ToolLifecycleState.running,
            duration: Duration(milliseconds: 350),
          );
          final ChatMessage phase4Step3 = phase3Step2.copyWith(
            tools: <ToolExecution>[step1Done, step2Done, step3Script],
          );

          await tester.pumpWidget(buildMessage(phase4Step3));
          await tester.pump();

          expect(find.textContaining('@@ -1,3 +1,4 @@'), findsOneWidget);
          expect(
              find.textContaining('All 14 tier tests passed.'), findsOneWidget);

          // 5. The final response arrives: nothing is folded automatically.
          final ToolExecution step3Done = step3Script.copyWith(
            lifecycle: ToolLifecycleState.done,
          );
          final ChatMessage phase5Final = phase4Step3.copyWith(
            content:
                'Implemented the unified tier scheduler and verified all tests.',
            isStreaming: false,
            tools: <ToolExecution>[step1Done, step2Done, step3Done],
          );

          await tester.pumpWidget(buildMessage(phase5Final));
          await tester.pump();

          expect(
            find.textContaining(
              'Implemented the unified tier scheduler and verified all tests.',
            ),
            findsOneWidget,
          );
          expect(
            find.bySemanticsLabel(StringConstants.hideReasoning),
            findsOneWidget,
          );
          expect(find.textContaining('and planning patch'), findsOneWidget);
          expect(
            find.textContaining('Executed 3 tool steps · 0.7s'),
            findsOneWidget,
          );
          expect(
            find.textContaining('fn main() { println!("hello"); }'),
            findsOneWidget,
          );
          expect(find.textContaining('@@ -1,3 +1,4 @@'), findsOneWidget);
          expect(
              find.textContaining('All 14 tier tests passed.'), findsOneWidget);

          // Run Artifacts stay reachable next to the unfolded steps.
          expect(
            find.byKey(const Key('run_artifacts_summary_strip')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('run_artifact_edit_src/lib.rs')),
            findsOneWidget,
          );
          expect(
            find.byKey(
              const Key('run_artifact_script_python3 verify_tiers.py'),
            ),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('run_artifact_read_src/main.rs')),
            findsOneWidget,
          );
        },
      );

      testWidgets(
        'UserTerminalPane folds completed agent file read/write/edit/script steps, keeps active step unfolded, and surfaces Terminal Run Artifacts Bar',
        (WidgetTester tester) async {
          final List<TerminalCommandBlock> blocks = <TerminalCommandBlock>[
            const TerminalCommandBlock(
              id: 1,
              command: 'file_read src/main.rs',
              stdout: 'fn main() {}\nline 2\nline 3',
              exitCode: 0,
              durationMs: 40,
              origin: TerminalExecutionOrigin.agentFileRead,
            ),
            const TerminalCommandBlock(
              id: 2,
              command: 'edit_file src/lib.rs',
              stdout: '@@ -1,2 +1,3 @@\n+pub mod tiers;',
              exitCode: 0,
              durationMs: 85,
              origin: TerminalExecutionOrigin.agentFileEdit,
            ),
            const TerminalCommandBlock(
              id: 3,
              command: 'pytest tests/test_tiers.py',
              stdout: 'collecting ... 4 passed in 0.12s',
              exitCode: null, // Currently running active step!
              durationMs: 120,
              origin: TerminalExecutionOrigin.agentPython,
            ),
          ];

          await tester.pumpWidget(
            MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  height: 640,
                  child: UserTerminalPane(
                    sessionId: 'term_1',
                    cwd: '/repo',
                    blocks: blocks,
                  ),
                ),
              ),
            ),
          );
          await tester.pump();

          // Prior completed steps (#1 and #2) are auto-folded showing "(N lines · Tap to unfold)"
          expect(
            find.byKey(const Key('terminal_block_folded_hint_1')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('terminal_block_folded_hint_2')),
            findsOneWidget,
          );
          expect(find.textContaining('fn main() {}'), findsNothing);
          expect(find.textContaining('@@ -1,2 +1,3 @@'), findsNothing);

          // Current active step (#3) is unfolded by default!
          expect(
            find.textContaining('collecting ... 4 passed in 0.12s'),
            findsOneWidget,
          );

          // Terminal Run Artifacts Bar is visible with chips for file edit (#2) and script (#3)
          expect(
            find.byKey(const Key('terminal_run_artifacts_bar_term_1')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('terminal_artifact_chip_2')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('terminal_artifact_chip_3')),
            findsOneWidget,
          );

          // Tapping artifact chip #2 unfolds block #2
          await tester.tap(find.byKey(const Key('terminal_artifact_chip_2')));
          await tester.pump();

          expect(find.textContaining('@@ -1,2 +1,3 @@'), findsOneWidget);
        },
      );
    },
  );
}
