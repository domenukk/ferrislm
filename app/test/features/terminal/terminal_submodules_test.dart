import 'package:ferrislm_app/src/core/services/ssh_key_vault_service.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_agent_tool_dispatcher.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_workspace_command_runner.dart';
import 'package:ferrislm_app/src/features/terminal/widgets/terminal_command_block_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_rust_terminal_ffi.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() async {
    await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    TerminalFrbBindings.active = null;
  });

  group('TerminalFrbBindings & Rust SSOT Autocompletion', () {
    test(
      'defaultTerminalCompleteInput & defaultTerminalHighlightInput contain zero '
      'duplicate Dart tables and return empty when FRB is uninitialized',
      () {
        expect(
          defaultTerminalCompleteInput(
            engineId: 'sandboxed_shell',
            line: 'git s',
            cursorBytePos: 5,
          ),
          isEmpty,
        );
        expect(
          defaultTerminalCompleteSessionInput(
            engineId: 'monty_repl',
            line: '%wh',
            cursorBytePos: 3,
          ).candidates,
          isEmpty,
        );
        expect(
          defaultTerminalHighlightInput(
            engineId: 'monty_repl',
            line: 'def fib(n): return n',
          ),
          isEmpty,
        );
      },
    );

    test(
      'TerminalWorkspaceCommandRunner delegates shell, VCS, and Monty completions '
      'to Rust completeSessionInput / completeInput bindings',
      () {
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
          scriptedCompletions: <(String, String), TerminalCompletionSnapshot>{
            ('sandboxed_shell', 'jj '): const TerminalCompletionSnapshot(
              replaceStartByte: 3,
              replaceEndByte: 3,
              commonPrefix: '',
              candidates: <TerminalCompletionCandidate>[
                TerminalCompletionCandidate(
                  insertText: 'status',
                  displayLabel: 'status',
                  kind: TerminalCompletionKind.subcommand,
                  kindBadge: 'subcommand',
                  detail: 'Working copy status',
                ),
                TerminalCompletionCandidate(
                  insertText: 'log',
                  displayLabel: 'log',
                  kind: TerminalCompletionKind.subcommand,
                  kindBadge: 'subcommand',
                  detail: 'Revision graph',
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
                  detail: 'List live variables with types',
                ),
              ],
            ),
            ('monty_repl', 'llm.'): const TerminalCompletionSnapshot(
              replaceStartByte: 0,
              replaceEndByte: 4,
              commonPrefix: 'llm.',
              candidates: <TerminalCompletionCandidate>[
                TerminalCompletionCandidate(
                  insertText: 'llm.complete(',
                  displayLabel: 'llm.complete(...)',
                  kind: TerminalCompletionKind.bridge,
                  kindBadge: 'bridge',
                  detail: 'Run local completion',
                ),
                TerminalCompletionCandidate(
                  insertText: 'llm.models()',
                  displayLabel: 'llm.models()',
                  kind: TerminalCompletionKind.bridge,
                  kindBadge: 'bridge',
                  detail: 'List loaded models from active catalog',
                ),
              ],
            ),
          },
        );
        TerminalFrbBindings.active = fake.toBindings();

        final List<String>? jj = TerminalWorkspaceCommandRunner.completeInput(
          engineId: 'sandboxedShell',
          line: 'jj ',
          cursorBytePos: 3,
        );
        expect(jj, equals(<String>['jj status', 'jj log']));

        final List<String>? monty =
            TerminalWorkspaceCommandRunner.completeInput(
          engineId: 'monty',
          line: '%wh',
          cursorBytePos: 3,
        );
        expect(monty, contains('%whos'));

        final TerminalCompletionSnapshot llmSnap =
            TerminalWorkspaceCommandRunner.completeSessionInput(
          sessionId: 'sess-py-1',
          engine: TerminalEngineKind.montyRepl,
          line: 'llm.',
          cursorBytePos: 4,
        );
        expect(
          llmSnap.candidates
              .map((TerminalCompletionCandidate c) => c.insertText),
          containsAll(<String>['llm.complete(', 'llm.models()']),
        );
        expect(
          fake.completionQueries.last,
          equals(('sess-py-1', 'monty_repl', 'llm.', 4)),
        );
      },
    );

    test('createDefaultTerminalFrbBindings wires all Rust terminal endpoints',
        () {
      final TerminalFrbBindings bindings = createDefaultTerminalFrbBindings();
      expect(bindings.terminalOpenWithOptions, isNotNull);
      expect(bindings.terminalExec, isNotNull);
      expect(bindings.terminalSetCwd, isNotNull);
      expect(bindings.terminalInterrupt, isNotNull);
      expect(bindings.completeInput, isNotNull);
      expect(bindings.completeSessionInput, isNotNull);
      expect(bindings.highlightInput, isNotNull);
      expect(bindings.isInitialized, isNotNull);
    });

    test('terminalSelectedWorkspaceFilePathProvider defaults to null & updates',
        () {
      final ProviderContainer container = ProviderContainer();
      addTearDown(container.dispose);

      expect(container.read(terminalSelectedWorkspaceFilePathProvider), isNull);
      container.read(terminalSelectedWorkspaceFilePathProvider.notifier).state =
          'src/main.rs';
      expect(
        container.read(terminalSelectedWorkspaceFilePathProvider),
        equals('src/main.rs'),
      );
    });
  });

  group('TerminalSyntaxTextEditingController (Rust SSOT highlight spans)', () {
    testWidgets('highlights shell commands, pipes, and flags via Rust binding',
        (WidgetTester tester) async {
      final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
        onHighlight: ({required String engineId, required String line}) =>
            const <TerminalHighlightSpan>[
          TerminalHighlightSpan(
            startByte: 0,
            endByte: 3,
            kind: TerminalSyntaxTokenKind.commandOrBuiltin,
          ),
          TerminalHighlightSpan(
            startByte: 8,
            endByte: 9,
            kind: TerminalSyntaxTokenKind.operatorToken,
          ),
          TerminalHighlightSpan(
            startByte: 15,
            endByte: 21,
            kind: TerminalSyntaxTokenKind.stringLiteral,
          ),
          TerminalHighlightSpan(
            startByte: 22,
            endByte: 29,
            kind: TerminalSyntaxTokenKind.flagOrMagic,
          ),
        ],
      );
      TerminalFrbBindings.active = fake.toBindings();

      final TerminalSyntaxTextEditingController controller =
          TerminalSyntaxTextEditingController(
        text: 'git log | grep "feat" --color',
        engineKind: TerminalEngineKind.sandboxedShell,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (BuildContext context) {
                final TextSpan span = controller.buildTextSpan(
                  context: context,
                  style: const TextStyle(fontSize: 14),
                  withComposing: false,
                );
                expect(span.children, isNotNull);
                expect(span.children!.length, greaterThanOrEqualTo(4));
                expect(span.toPlainText(), 'git log | grep "feat" --color');
                return RichText(text: span);
              },
            ),
          ),
        ),
      );
      expect(
        fake.highlightQueries,
        contains(('sandboxed_shell', 'git log | grep "feat" --color')),
      );
    });

    testWidgets('highlights Monty/Python REPL keywords and bridge namespaces',
        (WidgetTester tester) async {
      final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
        onHighlight: ({required String engineId, required String line}) =>
            const <TerminalHighlightSpan>[
          TerminalHighlightSpan(
            startByte: 0,
            endByte: 6,
            kind: TerminalSyntaxTokenKind.keyword,
          ),
          TerminalHighlightSpan(
            startByte: 32,
            endByte: 42,
            kind: TerminalSyntaxTokenKind.variableOrNamespace,
          ),
        ],
      );
      TerminalFrbBindings.active = fake.toBindings();

      const String code = 'import json\ndef run():\n  return tools.list()';
      final TerminalSyntaxTextEditingController controller =
          TerminalSyntaxTextEditingController(
        text: code,
        engineKind: TerminalEngineKind.montyRepl,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (BuildContext context) {
                final TextSpan span = controller.buildTextSpan(
                  context: context,
                  style: const TextStyle(fontSize: 14),
                  withComposing: false,
                );
                expect(span.children, isNotNull);
                expect(span.children!.isNotEmpty, isTrue);
                expect(span.toPlainText(), equals(code));
                return RichText(text: span);
              },
            ),
          ),
        ),
      );
      expect(fake.highlightQueries, contains(('monty_repl', code)));
    });

    testWidgets('handles empty input and uninitialized FRB gracefully',
        (WidgetTester tester) async {
      final TerminalSyntaxTextEditingController emptyCtrl =
          TerminalSyntaxTextEditingController(
        text: '',
        engineKind: TerminalEngineKind.sandboxedShell,
      );
      final TerminalSyntaxTextEditingController plainCtrl =
          TerminalSyntaxTextEditingController(
        text: 'jj status',
        engineKind: TerminalEngineKind.flmBox,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (BuildContext context) {
                final TextSpan emptySpan = emptyCtrl.buildTextSpan(
                  context: context,
                  style: const TextStyle(fontSize: 14),
                  withComposing: false,
                );
                expect(emptySpan.text, isEmpty);
                final TextSpan plainSpan = plainCtrl.buildTextSpan(
                  context: context,
                  style: const TextStyle(fontSize: 14),
                  withComposing: false,
                );
                expect(plainSpan.toPlainText(), equals('jj status'));
                expect(plainSpan.children, hasLength(1));
                return RichText(text: plainSpan);
              },
            ),
          ),
        ),
      );
    });
  });

  group('Private Key Guard & Rust VCS Command Routing', () {
    test(
      'blocks private key reads before reaching FFI and routes VCS commands to Rust session',
      () async {
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
          scriptedResponses: <String, TerminalCommandExecutionResult>{
            'jj status': const TerminalCommandExecutionResult(
              stdout:
                  'The working copy has no changes.\nWorking copy : @ abc123',
              exitCode: 0,
              updatedCwd: '/workspace',
              engine: TerminalEngineKind.flmBox,
            ),
          },
        );
        TerminalFrbBindings.active = fake.toBindings();

        final TerminalCommandExecutionResult denied =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'cat ~/.ssh/id_ed25519',
          currentCwd: '/workspace',
          activeEngine: TerminalEngineKind.flmBox,
        );
        expect(denied.exitCode, equals(kExitCodePermissionDenied));
        expect(denied.stderr, contains('Write-Only SSH Key Vault'));
        expect(fake.execs, isEmpty);

        final TerminalCommandExecutionResult vcs =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'jj status',
          currentCwd: '/workspace',
          activeEngine: TerminalEngineKind.flmBox,
        );
        expect(vcs.exitCode, equals(0));
        expect(vcs.stdout, contains('Working copy : @ abc123'));
        expect(fake.execs.single.engineKind, equals('flm_box'));
        expect(fake.execs.single.command, equals('jj status'));
      },
    );
  });

  group(
      'TerminalWorkspaceCommandRunner Persistent Snippet Session & Termux Routing',
      () {
    test(
      'reuses persistent snippet session across Termux snippets, sends full multi-line block, '
      'and isolates it from interactive tab closeRustPtySession',
      () async {
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi();
        TerminalFrbBindings.active = fake.toBindings();

        // 1. Interactive terminal tab opens its own isolated canonical `termux_bridge` session.
        final String? tabSessionId =
            await TerminalWorkspaceCommandRunner.openRustPtySession(
          kind: 'termux',
          cwd: '/workspace',
        );
        expect(tabSessionId, equals('rust-termux_bridge-1'));

        // 2. First Termux snippet opens its own persistent session and passes full block intact.
        final TerminalCommandExecutionResult firstRes =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'pkg install jq\njq --version',
          currentCwd: '/workspace',
          activeEngine: TerminalEngineKind.termuxBridge,
        );
        expect(firstRes.exitCode, equals(0));
        expect(
          firstRes.stdout,
          equals('OUT[rust-termux_bridge-2]:pkg install jq\njq --version'),
        );

        // 3. Closing the interactive tab must NOT break the snippet session.
        await TerminalWorkspaceCommandRunner.closeRustPtySession(tabSessionId!);
        expect(
            fake.openSessionKinds.containsKey('rust-termux_bridge-1'), isFalse);
        expect(
            fake.openSessionKinds.containsKey('rust-termux_bridge-2'), isTrue);

        // 4. Second Termux snippet reuses the still-live snippet session.
        final TerminalCommandExecutionResult secondRes =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'uname -a',
          currentCwd: '/workspace',
          activeEngine: TerminalEngineKind.termuxBridge,
        );
        expect(secondRes.exitCode, equals(0));
        expect(
          secondRes.stdout,
          equals('OUT[rust-termux_bridge-2]:uname -a'),
        );

        // 5. Explicitly closing snippet session clears cache so next snippet opens a fresh session.
        await TerminalWorkspaceCommandRunner.closeRustPtySession(
          'rust-termux_bridge-2',
        );
        final TerminalCommandExecutionResult thirdRes =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'echo fresh',
          currentCwd: '/workspace',
          activeEngine: TerminalEngineKind.termuxBridge,
        );
        expect(thirdRes.exitCode, equals(0));
        expect(
          thirdRes.stdout,
          equals('OUT[rust-termux_bridge-3]:echo fresh'),
        );
      },
    );
  });

  group('TerminalAgentToolDispatcher', () {
    late SshKeyVaultService vault;
    late Map<String, String> workspaceFiles;

    setUp(() {
      vault = SshKeyVaultService();
      workspaceFiles = <String, String>{};
    });

    test(
      'executeAgentToolCall handles VFS workspace tools and fails loudly on python/shell when Rust WASM is unloaded',
      () {
        final Map<String, Object?> rootsRes =
            TerminalAgentToolDispatcher.executeAgentToolCall(
          toolName: 'workspace_roots',
          params: const <String, Object?>{},
          fallbackVault: vault,
          workspaceFiles: workspaceFiles,
        );
        expect(rootsRes['status'], equals('ok'));
        expect(rootsRes['roots'], isA<List<Object?>>());

        final Map<String, Object?> writeRes =
            TerminalAgentToolDispatcher.executeAgentToolCall(
          toolName: 'write_file',
          params: const <String, Object?>{
            'target_file': 'opfs://workspace/src/demo.rs',
            'code_content': 'fn val() -> i32 { 41 }\n',
          },
          fallbackVault: vault,
          workspaceFiles: workspaceFiles,
        );
        expect(writeRes['status'], equals('ok'));
        expect(writeRes['bytes_written'], equals(23));

        final Map<String, Object?> editRes =
            TerminalAgentToolDispatcher.executeAgentToolCall(
          toolName: 'edit_file',
          params: const <String, Object?>{
            'target_file': '/workspace/src/demo.rs',
            'target_content': '41',
            'replacement_content': '42',
          },
          fallbackVault: vault,
          workspaceFiles: workspaceFiles,
        );
        expect(editRes['status'], equals('ok'));

        final Map<String, Object?> readRes =
            TerminalAgentToolDispatcher.executeAgentToolCall(
          toolName: 'read_file',
          params: const <String, Object?>{
            'file_path': '/workspace/src/demo.rs',
          },
          fallbackVault: vault,
          workspaceFiles: workspaceFiles,
        );
        expect(readRes['status'], equals('ok'));
        expect(
          readRes['content'].toString(),
          contains('fn val() -> i32 { 42 }'),
        );

        final Map<String, Object?> listRes =
            TerminalAgentToolDispatcher.executeAgentToolCall(
          toolName: 'list_dir',
          params: const <String, Object?>{'dir_path': '/workspace/src'},
          fallbackVault: vault,
          workspaceFiles: workspaceFiles,
        );
        expect(listRes['status'], equals('ok'));
        expect(listRes['entries'], isA<List<Object?>>());

        // Without Rust WASM loaded, `python` and `shell` fail loudly (never fake output).
        final Map<String, Object?> pyRes =
            TerminalAgentToolDispatcher.executeAgentToolCall(
          toolName: 'python',
          params: const <String, Object?>{'code': '21 * 2'},
          fallbackVault: vault,
          workspaceFiles: workspaceFiles,
        );
        expect(pyRes['status'], equals('error'));
        expect(pyRes['exit_code'], equals(kExitCodeBackendUnavailable));
        expect(
          pyRes['stderr'].toString(),
          contains('TerminalBackendUnavailableError [ffi_uninitialized]'),
        );

        final Map<String, Object?> shellRes =
            TerminalAgentToolDispatcher.executeAgentToolCall(
          toolName: 'shell',
          params: const <String, Object?>{'command': 'pwd'},
          fallbackVault: vault,
          workspaceFiles: workspaceFiles,
        );
        expect(shellRes['status'], equals('error'));
        expect(shellRes['exit_code'], equals(kExitCodeBackendUnavailable));
        expect(
          shellRes['stderr'].toString(),
          contains('TerminalBackendUnavailableError [ffi_uninitialized]'),
        );
      },
    );

    test(
      'executeCodeBlockSnippet fails loudly with backend unavailable for rustc/cargo when FFI is uninitialized',
      () {
        final TerminalCommandExecutionResult verRes =
            TerminalWorkspaceCommandRunner.executeCodeBlockSnippet(
          rawCommand: 'rustc --version',
          currentCwd: '/workspace',
        );
        expect(verRes.exitCode, equals(kExitCodeBackendUnavailable));
        expect(verRes.isBackendUnavailable, isTrue);
        expect(
          verRes.stderr,
          contains('TerminalBackendUnavailableError [ffi_uninitialized]'),
        );

        final TerminalCommandExecutionResult cargoRes =
            TerminalWorkspaceCommandRunner.executeCodeBlockSnippet(
          rawCommand: 'cargo test',
          currentCwd: '/workspace',
        );
        expect(cargoRes.exitCode, equals(kExitCodeBackendUnavailable));
        expect(cargoRes.isBackendUnavailable, isTrue);
        expect(
          cargoRes.stderr,
          contains('TerminalBackendUnavailableError [ffi_uninitialized]'),
        );
      },
    );
  });
}
