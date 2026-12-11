import 'package:ferrislm_app/src/core/constants/terminal_constants.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_rust_terminal_ffi.dart';

Future<void> _pumpPane(
  WidgetTester tester, {
  TerminalEngineKind engine = TerminalEngineKind.montyRepl,
  List<TerminalCommandBlock> blocks = const <TerminalCommandBlock>[],
  Size size = const Size(900, 700),
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(() {
    tester.view.resetPhysicalSize();
    tester.view.resetDevicePixelRatio();
  });
  await tester.pumpWidget(
    ProviderScope(
      child: MaterialApp(
        home: Scaffold(
          body: UserTerminalPane(
            sessionId: 'ux',
            cwd: '/workspace',
            initialEngine: engine,
            blocks: blocks,
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

Finder get _input => find.byKey(const Key('terminal_input_ux'));

Future<void> _typeAndEnter(WidgetTester tester, String text) async {
  await tester.enterText(_input, text);
  await tester.sendKeyEvent(LogicalKeyboardKey.enter);
  await tester.pumpAndSettle();
}

String _inputText(WidgetTester tester) =>
    tester.widget<TextField>(_input).controller!.text;

void main() {
  late FakeRustTerminalFfi fakeFfi;

  setUp(() {
    fakeFfi = FakeRustTerminalFfi(
      scriptedResponses: <String, TerminalCommandExecutionResult>{
        'nums = [3, 1, 2]': const TerminalCommandExecutionResult(
          stdout: '',
          exitCode: 0,
          elapsedMs: 2,
          updatedCwd: '/workspace',
          engine: TerminalEngineKind.montyRepl,
        ),
        'for n in nums:\n    print(n * 10)':
            const TerminalCommandExecutionResult(
          stdout: '30\n10\n20',
          exitCode: 0,
          elapsedMs: 5,
          updatedCwd: '/workspace',
          engine: TerminalEngineKind.montyRepl,
        ),
        'undefined_thing + 1': const TerminalCommandExecutionResult(
          stdout: '',
          stderr: 'Traceback (most recent call last):\n'
              '  Cell In[3], line 1\n'
              "NameError: name 'undefined_thing' is not defined",
          exitCode: 1,
          elapsedMs: 4,
          updatedCwd: '/workspace',
          engine: TerminalEngineKind.montyRepl,
          diagnostics: <DiagnosticSlice>[
            DiagnosticSlice.typed(
              filePath: '<ipython-input-3>',
              line: 1,
              message: "NameError: name 'undefined_thing' is not defined",
              severityKind: DiagnosticSeverityKind.error,
              errorCode: 'NameError',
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

  group('TerminalInputBar.needsContinuation', () {
    test('Python: open brackets, block openers, and indented blocks continue',
        () {
      bool py(String s) =>
          TerminalInputBar.needsContinuation(s, isPython: true);
      expect(py('x = 1'), isFalse);
      expect(py('len(x'), isTrue);
      expect(py('data = {"a": [1, 2'), isTrue);
      expect(py('for i in range(3):'), isTrue);
      expect(py('for i in range(3):\n    print(i)'), isTrue);
      expect(py('for i in range(3):\n    print(i)\n'), isFalse);
      expect(py('s = """doc'), isTrue);
      expect(py("print('a(b')"), isFalse);
      expect(py('x = 1  # comment ('), isFalse);
    });

    test('Shell: trailing backslash, pipe, && and open quotes continue', () {
      bool sh(String s) =>
          TerminalInputBar.needsContinuation(s, isPython: false);
      expect(sh('ls -la'), isFalse);
      expect(sh('cargo test \\'), isTrue);
      expect(sh('rg foo |'), isTrue);
      expect(sh('cargo build &&'), isTrue);
      expect(sh('echo "unterminated'), isTrue);
    });
  });

  test('TerminalConstants.formatDuration renders human-friendly labels', () {
    expect(TerminalConstants.formatDuration(140), '140ms');
    expect(TerminalConstants.formatDuration(3210), '3.2s');
    expect(TerminalConstants.formatDuration(42000), '42s');
    expect(TerminalConstants.formatDuration(64000), '1m 04s');
  });

  testWidgets(
    'IPython console: Enter continues incomplete input with ...: prompts, '
    'runs for-loops, and reports NameError as a traceback',
    (WidgetTester tester) async {
      await _pumpPane(tester);

      await _typeAndEnter(tester, 'nums = [3, 1, 2]');
      expect(find.text('In [1]: nums = [3, 1, 2]'), findsOneWidget);

      // Block opener: Enter inserts newline + 4-space auto-indent, no execution.
      await _typeAndEnter(tester, 'for n in nums:');
      expect(_inputText(tester), 'for n in nums:\n    ');
      expect(find.text('In [2]:'), findsOneWidget);
      expect(find.text('   ...:'), findsOneWidget);

      await tester.enterText(_input, 'for n in nums:\n    print(n * 10)');
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();
      expect(_inputText(tester), endsWith('print(n * 10)\n    '));
      // Blank line terminates the block and runs it.
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();
      expect(_inputText(tester), isEmpty);
      expect(find.textContaining('30\n10\n20'), findsOneWidget);

      await _typeAndEnter(tester, 'undefined_thing + 1');
      expect(
        find.textContaining("NameError: name 'undefined_thing' is not defined"),
        findsOneWidget,
      );
      expect(find.textContaining('Cell In[3], line 1'), findsOneWidget);
      expect(find.byKey(const Key('fix_with_ai_button_1002')), findsOneWidget);

      // Shift+Enter always inserts a newline.
      await tester.enterText(_input, 'x = 1');
      await tester.sendKeyDownEvent(LogicalKeyboardKey.shift);
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.shift);
      await tester.pumpAndSettle();
      expect(_inputText(tester), 'x = 1\n');
    },
  );

  testWidgets(
    'Ctrl+C cancels the current input, empty-prompt suggestions show recent '
    'history, and history repeats are de-duplicated',
    (WidgetTester tester) async {
      await _pumpPane(tester, engine: TerminalEngineKind.flmBox);

      await _typeAndEnter(tester, 'echo hi');
      await _typeAndEnter(tester, 'echo hi');
      await _typeAndEnter(tester, 'pwd');

      // Empty prompt: most-recent distinct commands first.
      final Finder strip =
          find.byKey(const Key('terminal_autocomplete_strip_ux'));
      expect(
        find.descendant(of: strip, matching: find.text('pwd')),
        findsOneWidget,
      );
      expect(
        find.descendant(of: strip, matching: find.text('echo hi')),
        findsOneWidget,
      );

      // History: pwd -> echo hi (deduplicated) -> stays at oldest.
      await tester.tap(find.byKey(const Key('terminal_history_prev_ux')));
      await tester.pumpAndSettle();
      expect(_inputText(tester), 'pwd');
      await tester.tap(find.byKey(const Key('terminal_history_prev_ux')));
      await tester.pumpAndSettle();
      expect(_inputText(tester), 'echo hi');
      await tester.tap(find.byKey(const Key('terminal_history_prev_ux')));
      await tester.pumpAndSettle();
      expect(_inputText(tester), 'echo hi');

      await tester.tap(_input);
      await tester.sendKeyDownEvent(LogicalKeyboardKey.control);
      await tester.sendKeyEvent(LogicalKeyboardKey.keyC);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.control);
      await tester.pumpAndSettle();
      expect(_inputText(tester), isEmpty);
    },
  );

  testWidgets(
    'Search is hidden until toggled (header button or Ctrl+F) and Esc closes it',
    (WidgetTester tester) async {
      await _pumpPane(
        tester,
        engine: TerminalEngineKind.flmBox,
        blocks: const <TerminalCommandBlock>[
          TerminalCommandBlock(id: 1, command: 'cargo check', stdout: 'ok'),
          TerminalCommandBlock(id: 2, command: 'ls', stdout: 'Cargo.toml'),
        ],
      );
      final Finder searchField =
          find.byKey(const Key('terminal_search_field_ux'));
      expect(searchField, findsNothing);

      await tester.tap(find.byKey(const Key('terminal_search_toggle_ux')));
      await tester.pumpAndSettle();
      expect(searchField, findsOneWidget);
      await tester.enterText(searchField, 'cargo check');
      await tester.pumpAndSettle();
      expect(find.byType(TerminalCommandBlockCard), findsOneWidget);

      // Esc clears the query first, a second Esc closes the search bar.
      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await tester.pumpAndSettle();
      expect(find.byType(TerminalCommandBlockCard), findsNWidgets(2));
      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await tester.pumpAndSettle();
      expect(searchField, findsNothing);
      expect(find.byType(TerminalCommandBlockCard), findsNWidgets(2));

      await tester.tap(_input);
      await tester.sendKeyDownEvent(LogicalKeyboardKey.control);
      await tester.sendKeyEvent(LogicalKeyboardKey.keyF);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.control);
      await tester.pumpAndSettle();
      expect(searchField, findsOneWidget);
    },
  );

  testWidgets(
    'Console follows new output, offers "Latest" after scrolling up, and '
    'interleaves agent blocks chronologically',
    (WidgetTester tester) async {
      TerminalAgentToolDispatcher.resetLiveBlocks();
      addTearDown(TerminalAgentToolDispatcher.resetLiveBlocks);
      final List<TerminalCommandBlock> many = <TerminalCommandBlock>[
        for (int i = 1; i <= 25; i++)
          TerminalCommandBlock(
            id: i,
            command: 'echo line $i',
            stdout: 'line $i\nmore output $i',
          ),
      ];
      await _pumpPane(
        tester,
        engine: TerminalEngineKind.flmBox,
        blocks: many,
        size: const Size(800, 500),
      );
      final ScrollPosition pos = tester
          .state<ScrollableState>(
            find.byType(Scrollable).first,
          )
          .position;
      expect(pos.pixels, closeTo(pos.maxScrollExtent, 1.0));
      expect(find.byKey(const Key('terminal_jump_to_latest_ux')), findsNothing);

      await tester.drag(
          find.byType(SingleChildScrollView).first, const Offset(0, 400));
      await tester.pumpAndSettle();
      final Finder latest = find.byKey(const Key('terminal_jump_to_latest_ux'));
      expect(latest, findsOneWidget);
      await tester.tap(latest);
      await tester.pumpAndSettle();
      expect(pos.pixels, closeTo(pos.maxScrollExtent, 1.0));

      // A user command followed by an agent run stays in arrival order.
      await _typeAndEnter(tester, 'echo mine');
      TerminalAgentToolDispatcher.recordTerminalBlockStarted(
        blockId: 777,
        origin: 'agent_shell',
        command: 'echo agent',
        cwd: '/workspace',
      );
      await tester.pumpAndSettle();
      final double mineY = tester.getTopLeft(find.text('\$ echo mine')).dy;
      final double agentY = tester.getTopLeft(find.text('\$ echo agent')).dy;
      expect(agentY, greaterThan(mineY));
      expect(pos.pixels, closeTo(pos.maxScrollExtent, 1.0));
    },
  );
}
