import 'package:ferrislm_app/src/features/terminal/terminal_agent_live_link.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_rust_terminal_ffi.dart';

const String _code = 'live_counter = 41\nlive_counter += 1\nprint("step")';

ToolExecution _pythonTool(ToolLifecycleState lifecycle) => ToolExecution(
      id: 'call_live_py',
      name: 'python',
      rawArgs:
          '{"code": "live_counter = 41\\nlive_counter += 1\\nprint(\\"step\\")"}',
      lifecycle: lifecycle,
    );

Future<void> _pumpPane(WidgetTester tester) async {
  tester.view.physicalSize = const Size(960, 760);
  tester.view.devicePixelRatio = 1.0;
  addTearDown(() {
    tester.view.resetPhysicalSize();
    tester.view.resetDevicePixelRatio();
  });
  await tester.pumpWidget(
    const ProviderScope(
      child: MaterialApp(
        home: Scaffold(
          body: UserTerminalPane(sessionId: 'rt', cwd: '/workspace'),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  final List<(String, String)> cancelled = <(String, String)>[];

  late FakeRustTerminalFfi fakeFfi;

  setUp(() {
    TerminalAgentToolDispatcher.resetLiveBlocks();
    fakeFfi = FakeRustTerminalFfi(
      scriptedResponses: <String, TerminalCommandExecutionResult>{
        'live_counter': const TerminalCommandExecutionResult(
          stdout: 'Out[3]: 42',
          exitCode: 0,
          elapsedMs: 3,
          updatedCwd: '/workspace',
          engine: TerminalEngineKind.montyRepl,
        ),
      },
    );
    TerminalFrbBindings.active = fakeFfi.toBindings();
    cancelled.clear();
    AgentConsoleLiveLink.cancelToolCallHook =
        (String conv, String callId) async => cancelled.add((conv, callId));
  });
  tearDown(() async {
    TerminalAgentToolDispatcher.resetLiveBlocks();
    await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    TerminalFrbBindings.active = null;
  });

  testWidgets(
    'agent python run streams live into the console as ONE entry even though '
    'it arrives as both tool events and terminal-hub events',
    (WidgetTester tester) async {
      await _pumpPane(tester);

      // 1. Chat tool event arrives first (ToolCallStarted).
      TerminalAgentToolDispatcher.syncToolExecution(
        _pythonTool(ToolLifecycleState.running),
        convId: 'conv_rt',
      );
      await tester.pumpAndSettle();
      expect(find.byType(TerminalCommandBlockCard), findsOneWidget);
      expect(find.textContaining('>>> live_counter = 41'), findsOneWidget);
      expect(find.byKey(const Key('terminal_live_agent_banner_rt')),
          findsOneWidget);

      // 2. The terminal hub reports the same execution -> adopted, not duplicated.
      TerminalAgentToolDispatcher.recordTerminalBlockStarted(
        blockId: 3,
        origin: 'agent_python',
        command: _code,
        cwd: '/workspace',
      );
      // Chat keeps re-syncing the tool while it runs; must not resurrect a copy.
      TerminalAgentToolDispatcher.syncToolExecution(
        _pythonTool(ToolLifecycleState.running),
        convId: 'conv_rt',
      );
      await tester.pumpAndSettle();
      expect(find.byType(TerminalCommandBlockCard), findsOneWidget);
      expect(find.byKey(const Key('terminal_block_card_3')), findsOneWidget);

      // 3. Output streams in real time; duplicated tool-stream copies are dropped
      //    and bursts are coalesced into a single frame.
      TerminalAgentToolDispatcher.appendToolStreamDelta(
        callId: 'call_live_py',
        text: 'step\n',
        isStderr: false,
      );
      for (int i = 1; i <= 3; i++) {
        TerminalAgentToolDispatcher.recordTerminalOutputDelta(
          blockId: 3,
          text: 'step $i\n',
          isStderr: false,
        );
      }
      await tester.pump(AgentConsoleLiveLink.flushInterval);
      await tester.pump();
      expect(find.textContaining('step 1\nstep 2\nstep 3'), findsOneWidget);
      expect(find.textContaining('step\nstep 1'), findsNothing);

      // 4. The agent's variables are mirrored exactly once (41 + 1 = 42, not 43)
      //    and the human can evaluate against them while the run is live.
      await tester.enterText(
        find.byKey(const Key('terminal_block_stdin_input_3')),
        'live_counter',
      );
      await tester.tap(find.byKey(const Key('terminal_block_stdin_send_3')));
      await tester.pumpAndSettle();
      expect(find.textContaining('Out[3]: 42'), findsOneWidget);
      expect(
        fakeFfi.execs.any(
          (RecordedTerminalExec e) =>
              e.engineKind == 'monty_repl' && e.command == 'live_counter',
        ),
        isTrue,
      );

      // 5. [Stop] in the console cancels the real agent tool call.
      await tester.tap(find.byKey(const Key('terminal_block_stop_3')));
      await tester.pumpAndSettle();
      expect(cancelled, contains(('conv_rt', 'call_live_py')));
    },
  );

  testWidgets(
    'terminal-hub completion is authoritative and late tool completion does not '
    'flip status or duplicate output',
    (WidgetTester tester) async {
      await _pumpPane(tester);
      TerminalAgentToolDispatcher.syncToolExecution(
        const ToolExecution(
          id: 'call_sh',
          name: 'shell',
          rawArgs: '{"command": "cargo test -p flm-common"}',
          lifecycle: ToolLifecycleState.running,
        ),
        convId: 'conv_rt',
      );
      TerminalAgentToolDispatcher.recordTerminalBlockStarted(
        blockId: 9,
        origin: 'agent_shell',
        command: 'cargo test -p flm-common',
        cwd: '/workspace',
      );
      TerminalAgentToolDispatcher.recordTerminalOutputDelta(
        blockId: 9,
        text: 'error: 1 test failed\n',
        isStderr: true,
      );
      TerminalAgentToolDispatcher.recordTerminalBlockFinished(
        blockId: 9,
        status: 'failed',
        durationMs: 1500,
      );
      TerminalAgentToolDispatcher.completeToolExecution(
        callId: 'call_sh',
        succeeded: true,
        resultPreview: 'summary',
        duration: const Duration(milliseconds: 1600),
      );
      await tester.pumpAndSettle();

      expect(find.byType(TerminalCommandBlockCard), findsOneWidget);
      expect(find.text('exit 1'), findsOneWidget);
      expect(find.text('1.5s'), findsOneWidget);
      expect(find.textContaining('error: 1 test failed'), findsOneWidget);
      expect(find.byKey(const Key('fix_with_ai_button_9')), findsOneWidget);
    },
  );

  testWidgets('a running console ToolCard offers "Watch live"', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: ToolCard(tool: _pythonTool(ToolLifecycleState.running)),
        ),
      ),
    );
    expect(find.text('Watch live'), findsOneWidget);
    expect(
      find.byKey(const Key('tool_card_open_console_call_live_py')),
      findsOneWidget,
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: ToolCard(tool: _pythonTool(ToolLifecycleState.done)),
        ),
      ),
    );
    expect(find.text('Watch live'), findsNothing);
    expect(
      find.byKey(const Key('tool_card_open_console_call_live_py')),
      findsOneWidget,
    );
  });
}
