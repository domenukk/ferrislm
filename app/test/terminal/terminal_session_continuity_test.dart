import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Terminal Session Continuity & Single Execution Invariants', () {
    final List<String> openedKinds = <String>[];
    final List<String> closedSessions = <String>[];
    final List<Map<String, String>> writtenInputs = <Map<String, String>>[];

    setUp(() async {
      openedKinds.clear();
      closedSessions.clear();
      writtenInputs.clear();
      await TerminalWorkspaceCommandRunner.resetPersistentPtySession();

      TerminalFrbBindings.active = TerminalFrbBindings(
        isInitialized: () => true,
        terminalOpen: ({required String kind}) async {
          openedKinds.add(kind);
          return 'persistent-session-${openedKinds.length}';
        },
        terminalWrite: ({required String id, required String input}) async {
          writtenInputs.add(<String, String>{'id': id, 'input': input});
          return 'Output for: $input';
        },
        terminalResize: ({
          required String id,
          required int cols,
          required int rows,
        }) async {},
        terminalStream: ({
          required String id,
          required BigInt sinceSeq,
        }) async =>
            const <String>[],
        terminalClose: ({required String id}) async {
          closedSessions.add(id);
        },
      );
    });

    tearDown(() async {
      TerminalFrbBindings.active = null;
      await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    });

    testWidgets(
        'executeAsync reuses persistent PTY session across sequential calls',
        (WidgetTester tester) async {
      late WidgetRef capturedRef;
      await tester.pumpWidget(
        ProviderScope(
          child: Consumer(
            builder: (BuildContext context, WidgetRef ref, _) {
              capturedRef = ref;
              return const SizedBox.shrink();
            },
          ),
        ),
      );

      final TerminalCommandExecutionResult res1 =
          await TerminalWorkspaceCommandRunner.executeAsync(
        ref: capturedRef,
        rawCommand: 'export FOO=bar',
        currentCwd: '/workspace',
        activeEngine: TerminalEngineKind.termuxBridge,
        blockNumber: 1,
      );
      expect(res1.exitCode, 0);
      expect(openedKinds.length, 1);
      expect(openedKinds.first, 'termux_bridge');
      expect(closedSessions.isEmpty, isTrue);
      // L181.B: openRustPtySession never injects a shell `cd` via terminalWrite; only the command is written.
      expect(writtenInputs.length, 1);
      expect(writtenInputs.first['id'], 'persistent-session-1');
      expect(writtenInputs.first['input'], 'export FOO=bar\n');

      final TerminalCommandExecutionResult res2 =
          await TerminalWorkspaceCommandRunner.executeAsync(
        ref: capturedRef,
        rawCommand: 'echo \$FOO',
        currentCwd: '/workspace',
        activeEngine: TerminalEngineKind.termuxBridge,
        blockNumber: 2,
      );
      expect(res2.exitCode, 0);
      // Session MUST be reused: terminalOpen is NOT called again
      expect(openedKinds.length, 1);
      // Session MUST NOT be destroyed between commands
      expect(closedSessions.isEmpty, isTrue);
      expect(writtenInputs.length, 2);
      expect(writtenInputs.last['id'], 'persistent-session-1');
      expect(writtenInputs.last['input'], 'echo \$FOO\n');
    });

    testWidgets('executeAsync routes to caller-provided ptySessionId directly',
        (WidgetTester tester) async {
      late WidgetRef capturedRef;
      await tester.pumpWidget(
        ProviderScope(
          child: Consumer(
            builder: (BuildContext context, WidgetRef ref, _) {
              capturedRef = ref;
              return const SizedBox.shrink();
            },
          ),
        ),
      );

      final TerminalCommandExecutionResult res =
          await TerminalWorkspaceCommandRunner.executeAsync(
        ref: capturedRef,
        rawCommand: 'whoami',
        currentCwd: '/workspace',
        activeEngine: TerminalEngineKind.termuxBridge,
        blockNumber: 1,
        ptySessionId: 'caller-owned-session-99',
      );
      expect(res.exitCode, 0);
      // Did NOT open a new session because caller provided one
      expect(openedKinds.isEmpty, isTrue);
      expect(closedSessions.isEmpty, isTrue);
      expect(writtenInputs.length, 1);
      expect(writtenInputs.first['id'], 'caller-owned-session-99');
      expect(writtenInputs.first['input'], 'whoami\n');
    });

    testWidgets('UserTerminalPane submits line without duplicating execution',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: UserTerminalPane(
                sessionId: 'term_interactive',
                cwd: '/workspace',
                initialEngine: TerminalEngineKind.termuxBridge,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Session was attached on initState
      expect(openedKinds.length, 1);
      expect(openedKinds.first, 'termux_bridge');

      final int writesBefore = writtenInputs.length;

      // Submit a command via the terminal text field
      final Finder inputFinder = find.byType(TextField);
      expect(inputFinder, findsOneWidget);

      await tester.enterText(inputFinder, 'pkg install -y zsh');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      // The command must be written EXACTLY ONCE to the persistent session (zero double-execution)
      final List<Map<String, String>> commandWrites = writtenInputs
          .sublist(writesBefore)
          .where((Map<String, String> w) =>
              w['input']!.contains('pkg install -y zsh'))
          .toList(growable: false);

      expect(commandWrites.length, 1);
      expect(commandWrites.first['input'], 'pkg install -y zsh\n');

      // Verify that no ephemeral session was created or closed
      expect(openedKinds.length, 1);
      expect(closedSessions.isEmpty, isTrue);
    });

    testWidgets(
        'closing UserTerminalPane tab destroys only its local session and preserves snippet session',
        (WidgetTester tester) async {
      late WidgetRef capturedRef;
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  Consumer(
                    builder: (BuildContext context, WidgetRef ref, _) {
                      capturedRef = ref;
                      return const SizedBox.shrink();
                    },
                  ),
                  const Expanded(
                    child: UserTerminalPane(
                      sessionId: 'term_tab_1',
                      cwd: '/workspace',
                      initialEngine: TerminalEngineKind.termuxBridge,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Tab session is persistent-session-1
      expect(openedKinds.length, 1);
      expect(closedSessions.isEmpty, isTrue);

      // Execute a snippet via executeAsync (opens snippet session, persistent-session-2)
      final TerminalCommandExecutionResult snipRes1 =
          await TerminalWorkspaceCommandRunner.executeAsync(
        ref: capturedRef,
        rawCommand: 'pkg list-installed',
        currentCwd: '/workspace',
        activeEngine: TerminalEngineKind.termuxBridge,
        blockNumber: 1,
      );
      expect(snipRes1.exitCode, 0);
      expect(openedKinds.length, 2);

      // Unmount / close UserTerminalPane tab
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: Consumer(
                builder: (BuildContext context, WidgetRef ref, _) {
                  capturedRef = ref;
                  return const SizedBox.shrink();
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Tab session was closed on dispose
      expect(closedSessions, contains('persistent-session-1'));
      // Snippet session (persistent-session-2) was NOT closed
      expect(closedSessions.contains('persistent-session-2'), isFalse);

      // Subsequent snippet execution continues to use persistent-session-2
      final TerminalCommandExecutionResult snipRes2 =
          await TerminalWorkspaceCommandRunner.executeAsync(
        ref: capturedRef,
        rawCommand: 'pkg list-all',
        currentCwd: '/workspace',
        activeEngine: TerminalEngineKind.termuxBridge,
        blockNumber: 2,
      );
      expect(snipRes2.exitCode, 0);
      expect(openedKinds.length, 2);
      expect(writtenInputs.last['id'], 'persistent-session-2');
      expect(writtenInputs.last['input'], 'pkg list-all\n');
    });
  });
}
