import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_rust_terminal_ffi.dart';

void main() {
  late FakeRustTerminalFfi fakeFfi;

  setUp(() {
    fakeFfi = FakeRustTerminalFfi(
      scriptedResponses: <String, TerminalCommandExecutionResult>{
        '[x**2 for x in range(4)]': const TerminalCommandExecutionResult(
          stdout: 'Out[1]: [0, 1, 4, 9]',
          exitCode: 0,
          elapsedMs: 4,
          updatedCwd: '/workspace',
          engine: TerminalEngineKind.montyRepl,
        ),
        'sum(_)': const TerminalCommandExecutionResult(
          stdout: 'Out[2]: 14',
          exitCode: 0,
          elapsedMs: 3,
          updatedCwd: '/workspace',
          engine: TerminalEngineKind.montyRepl,
        ),
        'sum(agent_batch) * agent_factor': const TerminalCommandExecutionResult(
          stdout: 'Out[77]: 420',
          exitCode: 0,
          elapsedMs: 3,
          updatedCwd: '/workspace',
          engine: TerminalEngineKind.montyRepl,
        ),
        '%whos': const TerminalCommandExecutionResult(
          stdout: 'Variable       Type    Data/Info\n'
              '--------------------------------\n'
              'agent_batch    list    [10, 20, 30]\n'
              'agent_factor   int     7',
          exitCode: 0,
          elapsedMs: 2,
          updatedCwd: '/workspace',
          engine: TerminalEngineKind.montyRepl,
        ),
      },
      scriptedCompletions: <(String, String), TerminalCompletionSnapshot>{
        ('flm_box', 'man '): const TerminalCompletionSnapshot(
          replaceStartByte: 4,
          replaceEndByte: 4,
          commonPrefix: '',
          candidates: <TerminalCompletionCandidate>[
            TerminalCompletionCandidate(
              insertText: 'rg',
              displayLabel: 'rg',
              kind: TerminalCompletionKind.manPage,
              kindBadge: 'man',
              detail: 'Search workspace files with regex',
            ),
            TerminalCompletionCandidate(
              insertText: 'jj',
              displayLabel: 'jj',
              kind: TerminalCompletionKind.manPage,
              kindBadge: 'man',
              detail: 'Jujutsu version control',
            ),
          ],
        ),
        ('monty_repl', '%wh'): const TerminalCompletionSnapshot(
          replaceStartByte: 0,
          replaceEndByte: 3,
          commonPrefix: '%who',
          candidates: <TerminalCompletionCandidate>[
            TerminalCompletionCandidate(
              insertText: '%whos',
              displayLabel: '%whos',
              kind: TerminalCompletionKind.magic,
              kindBadge: 'magic',
              detail: 'List interactive variables with types and previews',
            ),
          ],
        ),
      },
    );
    TerminalFrbBindings.active = fakeFfi.toBindings();
  });

  tearDown(() async {
    await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    TerminalFrbBindings.active = null;
  });
  testWidgets(
    'UserTerminalPane renders Live Agent Activity Banner, supports sh & Python REPL switching, Tab autocomplete, Up/Down history, Ctrl+Z, Copy, and Comment / Send to AI',
    (WidgetTester tester) async {
      final List<String> submittedCommands = <String>[];
      final List<int> stoppedBlockIds = <int>[];
      TerminalEngineKind? selectedEngine;
      String? aiCommentPrompt;

      final List<TerminalCommandBlock> blocks = <TerminalCommandBlock>[
        const TerminalCommandBlock(
          id: 1,
          command: 'rg -n "ReclaimableMemoryBreakdown" crates/',
          stdout:
              'crates/flm-common/src/sys_mem.rs:122: pub struct ReclaimableMemoryBreakdown',
          exitCode: 0,
          durationMs: 12,
          engine: TerminalEngineKind.flmBox,
          origin: TerminalExecutionOrigin.userInteractive,
        ),
        const TerminalCommandBlock(
          id: 2,
          command:
              'python3 -c "import tools; tools.search_files(query=\'kda\')"',
          stdout: 'Scanning workspace...',
          exitCode: null, // Currently running agent command!
          durationMs: 340,
          engine: TerminalEngineKind.montyRepl,
          origin: TerminalExecutionOrigin.agentPython,
        ),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 900,
              height: 700,
              child: UserTerminalPane(
                sessionId: 's1',
                cwd: '/workspace',
                blocks: blocks,
                initialEngine: TerminalEngineKind.flmBox,
                onSubmitCommand: (String cmd) => submittedCommands.add(cmd),
                onStopBlock: (int id) => stoppedBlockIds.add(id),
                onEngineChanged: (TerminalEngineKind eng) =>
                    selectedEngine = eng,
                onFixWithAi: (TerminalCommandBlock b, String prompt) =>
                    aiCommentPrompt = prompt,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Verify Live Agent Execution Mirror Banner is visible when agent block is running
      expect(
        find.byKey(const Key('terminal_live_agent_banner_s1')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: find.byKey(const Key('terminal_live_agent_banner_s1')),
          matching: find.textContaining('tools.search_files'),
        ),
        findsOneWidget,
      );

      // 2. Verify Ctrl+Z suspend button on running block and in toolbar strip
      await tester.tap(find.byKey(const Key('terminal_ctrl_z_s1')));
      await tester.pumpAndSettle();
      expect(submittedCommands, contains('ctrl+z'));

      // 3. Verify Tab autocomplete & Up/Down history navigation in sh mode
      final Finder inputFinder = find.byKey(const Key('terminal_input_s1'));
      await tester.enterText(inputFinder, 'man ');
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('terminal_tab_key_s1')));
      await tester.pumpAndSettle();
      final TextField tfAfterTab = tester.widget<TextField>(inputFinder);
      expect(tfAfterTab.controller?.text, equals('man rg'));

      // Submit `man rg` and `jobs -l`, then cycle history with Up/Down buttons
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();
      expect(submittedCommands, contains('man rg'));

      await tester.enterText(inputFinder, 'jobs -l');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();
      expect(submittedCommands, contains('jobs -l'));

      // Up arrow restores 'jobs -l', second Up arrow restores 'man rg'
      await tester.tap(find.byKey(const Key('terminal_history_prev_s1')));
      await tester.pumpAndSettle();
      expect(tfAfterTab.controller?.text, equals('jobs -l'));

      await tester.tap(find.byKey(const Key('terminal_history_prev_s1')));
      await tester.pumpAndSettle();
      expect(tfAfterTab.controller?.text, equals('man rg'));

      await tester.tap(find.byKey(const Key('terminal_history_next_s1')));
      await tester.pumpAndSettle();
      expect(tfAfterTab.controller?.text, equals('jobs -l'));

      // 4. Switch engine to Python REPL (IPython) and verify `%whos` / `llm.chat(` suggestions
      await tester.tap(find.byKey(const Key('terminal_engine_selector_s1')));
      await tester.pumpAndSettle();
      await tester
          .tap(find.byKey(const Key('terminal_engine_option_monty_repl')));
      await tester.pumpAndSettle();
      expect(selectedEngine, equals(TerminalEngineKind.montyRepl));

      await tester.enterText(inputFinder, '%wh');
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(const Key('terminal_tab_key_s1')));
      await tester.pumpAndSettle();
      expect(tfAfterTab.controller?.text, equals('%whos'));

      // 5. Verify 1-tap Copy and Comment / Send to AI on TerminalCommandBlockCard #b_1
      await tester.tap(find.byKey(const Key('copy_block_button_1')));
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('comment_with_ai_button_1')));
      await tester.pumpAndSettle();
      final Finder commentInput =
          find.byKey(const Key('comment_with_ai_input_1'));
      expect(commentInput, findsOneWidget);
      await tester.enterText(
        commentInput,
        'Explain why this struct is in sys_mem.rs',
      );
      await tester.tap(find.byKey(const Key('comment_with_ai_submit_1')));
      await tester.pumpAndSettle();

      expect(aiCommentPrompt, isNotNull);
      expect(
        aiCommentPrompt,
        contains('Explain why this struct is in sys_mem.rs'),
      );
      expect(
        aiCommentPrompt,
        contains('ReclaimableMemoryBreakdown'),
      );
    },
  );
  testWidgets(
    'UserTerminalPane with iosAppStoreRestricted: true hides Full PTY and Sandboxed Shell from UI while keeping flm-box and Python REPL',
    (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 900,
              height: 700,
              child: UserTerminalPane(
                sessionId: 'ios_s1',
                cwd: '/workspace',
                iosAppStoreRestricted: true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester
          .tap(find.byKey(const Key('terminal_engine_selector_ios_s1')));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('terminal_engine_option_flm_box')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('terminal_engine_option_monty_repl')),
        findsOneWidget,
      );
      // Restricted non-App-Store engines must NOT be displayed in the UI at all!
      expect(
        find.byKey(const Key('terminal_engine_option_pty_host')),
        findsNothing,
      );
      expect(
        find.byKey(const Key('terminal_engine_option_sandboxed_shell')),
        findsNothing,
      );
    },
  );

  testWidgets(
    'UserTerminalPane in IPython (montyRepl) mode renders In [N]: / Out[N]: prompts, '
    'evaluates list comprehensions & _ last-result variable, and supports 1-tap submit button',
    (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: SizedBox(
              width: 900,
              height: 700,
              child: UserTerminalPane(
                sessionId: 'ipy_s1',
                cwd: '/workspace',
                initialEngine: TerminalEngineKind.montyRepl,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Prompt prefix in input bar starts at In [1]:
      expect(find.text('In [1]:'), findsOneWidget);

      // Submit a list comprehension via the 1-tap submit button
      final Finder inputFinder = find.byKey(const Key('terminal_input_ipy_s1'));
      await tester.enterText(inputFinder, '[x**2 for x in range(4)]');
      await tester.tap(find.byKey(const Key('terminal_submit_button_ipy_s1')));
      await tester.pumpAndSettle();

      expect(find.text('In [1]: [x**2 for x in range(4)]'), findsOneWidget);
      expect(find.text('Out[1]: [0, 1, 4, 9]'), findsOneWidget);
      // Input prompt advances to In [2]:
      expect(find.text('In [2]:'), findsOneWidget);

      // Evaluate sum(_) using IPython's last-result `_` variable
      await tester.enterText(inputFinder, 'sum(_)');
      await tester.tap(find.byKey(const Key('terminal_submit_button_ipy_s1')));
      await tester.pumpAndSettle();

      expect(find.text('In [2]: sum(_)'), findsOneWidget);
      expect(find.text('Out[2]: 14'), findsOneWidget);
      expect(find.text('In [3]:'), findsOneWidget);
    },
  );

  testWidgets(
    'UserTerminalPane automatically mirrors live agent executions, shares agent Python variables, '
    'accepts interactive stdin on running agent blocks, loads agent commands into prompt, '
    'and ToolCard opens the interactive console',
    (WidgetTester tester) async {
      TerminalWorkspaceCommandRunner.resetExecutedSnippetCommands();
      addTearDown(TerminalWorkspaceCommandRunner.resetExecutedSnippetCommands);

      final ProviderContainer container = ProviderContainer();
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 960,
                height: 760,
                child: Column(
                  children: <Widget>[
                    ToolCard(
                      tool: ToolExecution(
                        id: 'call_agent_py_1',
                        name: 'python',
                        rawArgs:
                            '{"code": "agent_batch = [10, 20, 30]\\nprint(sum(agent_batch))"}',
                        lifecycle: ToolLifecycleState.done,
                        resultPreview: '60',
                        duration: Duration(milliseconds: 25),
                      ),
                    ),
                    Expanded(
                      child: UserTerminalPane(
                        sessionId: 'live_s1',
                        cwd: '/workspace',
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Tap [Open in interactive console] on the chat ToolCard
      final Finder openConsoleBtn = find.byKey(
        const Key('tool_card_open_console_call_agent_py_1'),
      );
      expect(openConsoleBtn, findsOneWidget);
      await tester.tap(openConsoleBtn);
      await tester.pumpAndSettle();

      // Studio provider opened StudioTab.terminal and UserTerminalPane shows the agent block
      expect(container.read(studioProvider).isOpen, isTrue);
      expect(
        container.read(studioProvider).activeTab,
        equals(StudioTab.terminal),
      );
      expect(
        find.textContaining('agent_batch = [10, 20, 30]'),
        findsWidgets,
      );

      // 2. Agent starts a live streaming Python execution via TerminalBlockStarted + TerminalOutputDelta
      TerminalAgentToolDispatcher.recordTerminalBlockStarted(
        blockId: 77,
        origin: 'agent_python',
        command: 'agent_factor = 7\nprint("streaming step 1")',
        cwd: '/workspace',
      );
      TerminalAgentToolDispatcher.recordTerminalOutputDelta(
        blockId: 77,
        text: 'streaming step 1',
        isStderr: false,
      );
      await tester.pumpAndSettle();

      // Live Agent Banner is visible with [Interact] and [Stop]
      expect(
        find.byKey(const Key('terminal_live_agent_banner_live_s1')),
        findsOneWidget,
      );
      expect(find.textContaining('streaming step 1'), findsWidgets);

      // 3. Send interactive expression directly into the running agent block's stdin bar
      final Finder stdinInput = find.byKey(
        const Key('terminal_block_stdin_input_77'),
      );
      expect(stdinInput, findsOneWidget);
      await tester.ensureVisible(stdinInput);
      await tester.enterText(stdinInput, 'sum(agent_batch) * agent_factor');
      final Finder stdinSendBtn = find.byKey(
        const Key('terminal_block_stdin_send_77'),
      );
      await tester.ensureVisible(stdinSendBtn);
      await tester.tap(stdinSendBtn);
      await tester.pumpAndSettle();

      // Running block immediately shows the evaluated result (60 * 7 = 420)
      expect(find.textContaining('Out[77]: 420'), findsOneWidget);

      // 4. Tap [Interact] on the live agent banner to switch main console input to IPython
      await tester.tap(
        find.byKey(const Key('terminal_live_agent_interact_button_live_s1')),
      );
      await tester.pumpAndSettle();
      expect(find.text('In [1]:'), findsOneWidget);

      // Finish the live agent block
      TerminalAgentToolDispatcher.recordTerminalBlockFinished(
        blockId: 77,
        status: 'succeeded',
        durationMs: 95,
      );
      await tester.pumpAndSettle();

      // 5. Tap [Load into console input] (replay_in_console_button_77) to load agent code into prompt
      final Finder replayBtn = find.byKey(
        const Key('replay_in_console_button_77'),
      );
      await tester.ensureVisible(replayBtn);
      await tester.tap(replayBtn);
      await tester.pumpAndSettle();
      final TextField mainInput = tester.widget<TextField>(
        find.byKey(const Key('terminal_input_live_s1')),
      );
      expect(
        mainInput.controller?.text,
        contains('agent_factor = 7'),
      );

      // 6. Run `%whos` in the user console and verify agent_batch & agent_factor are live!
      await tester.enterText(
        find.byKey(const Key('terminal_input_live_s1')),
        '%whos',
      );
      await tester.tap(
        find.byKey(const Key('terminal_submit_button_live_s1')),
      );
      await tester.pumpAndSettle();
      expect(find.textContaining('agent_batch'), findsWidgets);
      expect(find.textContaining('agent_factor'), findsWidgets);
      // The `%whos` table itself lists the agent-defined variables with types.
      expect(
        find.textContaining(RegExp(r'agent_batch\s+list\s+\[10, 20, 30\]')),
        findsOneWidget,
      );
      expect(
        find.textContaining(RegExp(r'agent_factor\s+int\s+7')),
        findsOneWidget,
      );
    },
  );
}
