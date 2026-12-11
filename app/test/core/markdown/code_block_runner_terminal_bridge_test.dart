import 'package:ferrislm_app/src/core/markdown/code_block_runner.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/services/ssh_key_vault_service.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_visualization.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

List<FlmHighlightedLine> _linesFor(String code) {
  final rawLines = code.split('\n');
  return <FlmHighlightedLine>[
    for (final line in rawLines)
      FlmHighlightedLine(
        spans: <FlmHighlightSpan>[
          FlmHighlightSpan(kind: FlmTokenKind.plain, text: line),
        ],
      ),
  ];
}

Widget _wrapModal({
  required String filenameOrLang,
  required String code,
  CodeBlockSecurityPolicy? securityPolicy,
  CodeBlockActionBridge? bridge,
}) {
  return ProviderScope(
    child: MaterialApp(
      home: Scaffold(
        body: SizedBox(
          width: 900,
          height: 700,
          child: CodeBlockExpandedModal(
            filenameOrLang,
            code,
            _linesFor(code),
            true,
            null,
            const Key('test_expanded_modal'),
            securityPolicy,
            bridge,
          ),
        ),
      ),
    ),
  );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    TerminalWorkspaceCommandRunner.resetExecutedSnippetCommands();
    CodeBlockRunner.activeSecurityPolicy = CodeBlockSecurityPolicy.unrestricted;
    CodeBlockRunner.activeBridge = null;
  });

  tearDown(() {
    TerminalWorkspaceCommandRunner.resetExecutedSnippetCommands();
    CodeBlockRunner.activeSecurityPolicy = CodeBlockSecurityPolicy.unrestricted;
    CodeBlockRunner.activeBridge = null;
  });

  group('L150.G.2 Terminal Bridge & Code Runner Status Chip SSOT', () {
    test(
      'resolvePrimaryStatusChip and resolveStatusChips reflect language and security policy SSOT',
      () {
        expect(
          CodeBlockRunner.resolvePrimaryStatusChip(
            language: 'bash',
            code: 'pwd',
            securityPolicy: CodeBlockSecurityPolicy.unrestricted,
          ),
          equals(CodeBlockStatusChipKind.runInTerminal),
        );
        expect(
          CodeBlockRunner.resolvePrimaryStatusChip(
            language: 'bash',
            code: 'pwd',
            securityPolicy: CodeBlockSecurityPolicy.unrestricted,
          ).label,
          equals(CodeBlockRunner.runInTerminalChipLabel),
        );
        expect(
          CodeBlockRunner.resolveStatusChips(
            language: 'bash',
            code: 'pwd',
            securityPolicy: CodeBlockSecurityPolicy.unrestricted,
          ),
          equals(const <CodeBlockStatusChipKind>[
            CodeBlockStatusChipKind.runInTerminal,
            CodeBlockStatusChipKind.copyToClipboard,
          ]),
        );

        expect(
          CodeBlockRunner.resolvePrimaryStatusChip(
            language: 'json',
            code: '{"ok": true}',
            securityPolicy: CodeBlockSecurityPolicy.unrestricted,
          ),
          equals(CodeBlockStatusChipKind.copyToClipboard),
        );
        expect(
          CodeBlockRunner.resolveStatusChips(
            language: 'json',
            code: '{"ok": true}',
            securityPolicy: CodeBlockSecurityPolicy.unrestricted,
          ),
          equals(const <CodeBlockStatusChipKind>[
            CodeBlockStatusChipKind.copyToClipboard,
          ]),
        );

        expect(
          CodeBlockRunner.resolvePrimaryStatusChip(
            language: 'bash',
            code: 'pwd',
            securityPolicy: CodeBlockSecurityPolicy.restricted,
          ),
          equals(CodeBlockStatusChipKind.executionRestricted),
        );
        expect(
          CodeBlockRunner.resolvePrimaryStatusChip(
            language: 'bash',
            code: 'pwd',
            securityPolicy: CodeBlockSecurityPolicy.scriptOnlyNoShell,
          ),
          equals(CodeBlockStatusChipKind.executionRestricted),
        );
        expect(
          CodeBlockRunner.resolvePrimaryStatusChip(
            language: 'python',
            code: 'print(1)',
            securityPolicy: CodeBlockSecurityPolicy.scriptOnlyNoShell,
          ),
          equals(CodeBlockStatusChipKind.runInTerminal),
        );
      },
    );

    testWidgets(
      'clicking run on a bash snippet routes execution through TerminalWorkspaceCommandRunner',
      (WidgetTester tester) async {
        final TerminalFrbBindings? previousBindings =
            TerminalFrbBindings.active;
        TerminalFrbBindings.active = TerminalFrbBindings(
          isInitialized: () => true,
          terminalOpen: ({required String kind}) async => 'session-bridge-1',
          terminalOpenWithOptions: ({
            required String kind,
            String? cwd,
            int? cols,
            int? rows,
          }) async =>
              'session-bridge-1',
          terminalExec: ({
            required String id,
            required String command,
          }) async =>
              const TerminalCommandExecutionResult(
            stdout: 'hello terminal bridge\n/workspace',
            exitCode: 0,
            elapsedMs: 2,
            updatedCwd: '/workspace',
          ),
          terminalWrite: ({required String id, required String input}) async =>
              'hello terminal bridge\n/workspace',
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
          terminalClose: ({required String id}) async {},
        );
        addTearDown(() async {
          await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
          TerminalFrbBindings.active = previousBindings;
        });

        final executedCallbacks = <String>[];
        final vault = SshKeyVaultService();
        final bridge = CodeBlockActionBridge(
          securityPolicy: CodeBlockSecurityPolicy.unrestricted,
          initialCwd: '/workspace',
          vault: vault,
          onTerminalCommandExecuted:
              (String cmd, TerminalCommandExecutionResult res) {
            executedCallbacks.add('$cmd=>${res.exitCode}:${res.stdout}');
          },
        );

        const bashSnippet = 'echo "hello terminal bridge"\npwd';
        await tester.pumpWidget(
          _wrapModal(
            filenameOrLang: 'bash',
            code: bashSnippet,
            bridge: bridge,
          ),
        );

        expect(
          find.byKey(const Key('code_status_chip_run_in_terminal')),
          findsOneWidget,
        );
        expect(find.text('Run in terminal'), findsOneWidget);
        expect(
          find.byKey(const Key('code_status_chip_copy_to_clipboard')),
          findsOneWidget,
        );
        expect(find.text('Copy to clipboard'), findsOneWidget);
        expect(
          find.byKey(const Key('code_status_chip_execution_restricted')),
          findsNothing,
        );

        final runBtnFinder = find.byKey(
          const Key('code_expanded_modal_run_button'),
        );
        expect(runBtnFinder, findsOneWidget);
        await tester.tap(runBtnFinder);
        await tester.pumpAndSettle();

        expect(
          TerminalWorkspaceCommandRunner.executedSnippetCommands,
          equals(const <String>['echo "hello terminal bridge"\npwd']),
        );
        expect(
          executedCallbacks,
          equals(const <String>[
            'echo "hello terminal bridge"\npwd=>0:hello terminal bridge\n/workspace',
          ]),
        );
        expect(
          find.byKey(const Key('code_run_output_drawer')),
          findsOneWidget,
        );
        expect(
          find.textContaining('hello terminal bridge'),
          findsWidgets,
        );
      },
    );

    testWidgets(
      'calm inline status chips render accurately for non-runnable and diff blocks and integrate with InteractiveFileDiffModal',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          _wrapModal(
            filenameOrLang: 'json',
            code: '{\n  "model": "qwen3"\n}',
          ),
        );

        expect(
          find.byKey(const Key('code_status_chip_copy_to_clipboard')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('code_status_chip_run_in_terminal')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('code_expanded_modal_run_button')),
          findsNothing,
        );

        FileInspection? openedInspection;
        String? appliedPath;
        String? appliedCode;
        const diffSnippet =
            '--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,2 +1,2 @@\n-fn old() {}\n+fn updated() {}';
        final bridge = CodeBlockActionBridge(
          onOpenDiffModal: (FileInspection inspection) {
            openedInspection = inspection;
          },
          onApplyToWorkspaceEditor: (String path, String code) {
            appliedPath = path;
            appliedCode = code;
          },
        );

        await tester.pumpWidget(
          _wrapModal(
            filenameOrLang: 'diff',
            code: diffSnippet,
            bridge: bridge,
          ),
        );

        final diffChip = find.byKey(
          const Key('code_status_chip_open_diff_modal'),
        );
        final editChip = find.byKey(
          const Key('code_status_chip_apply_to_editor'),
        );
        expect(diffChip, findsOneWidget);
        expect(editChip, findsOneWidget);

        await tester.tap(editChip);
        await tester.pump();
        expect(appliedPath, equals('scripts/old.py'));
        expect(appliedCode, equals(diffSnippet));

        await tester.tap(diffChip);
        await tester.pumpAndSettle();

        expect(openedInspection, isNotNull);
        expect(openedInspection!.title, equals('src/lib.rs'));
        expect(
          openedInspection!.lines.any(
            (InspectedFileLine l) =>
                l.kind == DiffLineKind.added && l.text == 'fn updated() {}',
          ),
          isTrue,
        );
        expect(
          openedInspection!.lines.any(
            (InspectedFileLine l) =>
                l.kind == DiffLineKind.removed && l.text == 'fn old() {}',
          ),
          isTrue,
        );
        expect(find.byType(InteractiveFileDiffModal), findsOneWidget);
      },
    );

    testWidgets(
      'Gate R: disallowing execution in security policy disables run button and displays Execution restricted chip without executing command',
      (WidgetTester tester) async {
        final executedCallbacks = <String>[];
        final restrictedBridge = CodeBlockActionBridge(
          securityPolicy: CodeBlockSecurityPolicy.restricted,
          onTerminalCommandExecuted:
              (String cmd, TerminalCommandExecutionResult res) {
            executedCallbacks.add(cmd);
          },
        );

        await tester.pumpWidget(
          _wrapModal(
            filenameOrLang: 'bash',
            code: 'echo "must not execute"',
            securityPolicy: CodeBlockSecurityPolicy.restricted,
            bridge: restrictedBridge,
          ),
        );

        expect(
          find.byKey(const Key('code_status_chip_execution_restricted')),
          findsOneWidget,
        );
        expect(find.text('Execution restricted'), findsOneWidget);
        expect(
          find.byKey(const Key('code_status_chip_run_in_terminal')),
          findsNothing,
        );

        final runBtnFinder = find.byKey(
          const Key('code_expanded_modal_run_button'),
        );
        expect(runBtnFinder, findsOneWidget);
        final IconButton runBtn = tester.widget<IconButton>(runBtnFinder);
        expect(
          runBtn.onPressed,
          isNull,
          reason:
              'Run button must be disabled when security policy disallows execution',
        );

        await tester.tap(runBtnFinder, warnIfMissed: false);
        await tester.pumpAndSettle();

        expect(
          TerminalWorkspaceCommandRunner.executedSnippetCommands,
          isEmpty,
          reason: 'Restricted bash snippet must not execute in terminal runner',
        );
        expect(executedCallbacks, isEmpty);
        expect(find.byKey(const Key('code_run_output_drawer')), findsNothing);

        final directRes = await CodeBlockRunner.executeSnippetAsync(
          language: 'bash',
          code: 'echo "must not execute"',
          securityPolicy: CodeBlockSecurityPolicy.restricted,
          bridge: restrictedBridge,
          routeShellToTerminal: true,
        );
        expect(
          directRes.exitCode,
          equals(CodeBlockRunner.executionRestrictedExitCode),
        );
        expect(
          directRes.stderr,
          equals(CodeBlockRunner.executionRestrictedMessage),
        );
        expect(
          TerminalWorkspaceCommandRunner.executedSnippetCommands,
          isEmpty,
        );
      },
    );
  });
}
