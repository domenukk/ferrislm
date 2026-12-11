import 'dart:async';
import 'dart:convert';

import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/rust/api/terminal.dart' as frb_terminal;
import 'package:ferrislm_app/src/rust/api/workspace.dart' as frb_workspace;
import 'package:ferrislm_app/src/rust/frb_generated.dart'
    show RustLib, RustLibApi;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_rust_terminal_ffi.dart';

class _MockTerminalRustLibApi implements RustLibApi {
  final List<(String, String?, int?, int?)> openWithOptsCalls =
      <(String, String?, int?, int?)>[];
  final List<(String, String)> execCalls = <(String, String)>[];
  final List<(String, String)> setCwdCalls = <(String, String)>[];
  final List<String> interruptCalls = <String>[];
  final List<(String, int, int)> resizeCalls = <(String, int, int)>[];
  final List<String> closeCalls = <String>[];
  final List<(String?, String, String, int)> completeCalls =
      <(String?, String, String, int)>[];
  final List<(String, String)> highlightCalls = <(String, String)>[];

  @override
  Future<String> crateApiTerminalTerminalOpenWithOptions({
    required String kind,
    String? cwd,
    int? cols,
    int? rows,
  }) async {
    openWithOptsCalls.add((kind, cwd, cols, rows));
    return 'frb-$kind-${openWithOptsCalls.length}';
  }

  @override
  Future<frb_terminal.TerminalExecResultDto> crateApiTerminalTerminalExec({
    required String id,
    required String command,
  }) async {
    execCalls.add((id, command));
    return frb_terminal.TerminalExecResultDto(
      blockId: BigInt.from(execCalls.length),
      engineId: 'monty_repl',
      stdout: 'Out[1]: 13',
      stderr: 'warning: sample diagnostic',
      exitCode: 0,
      elapsedMs: BigInt.from(19),
      cwd: '/workspace/sub',
      diagnostics: const <frb_terminal.TerminalDiagnosticDto>[
        frb_terminal.TerminalDiagnosticDto(
          filePath: 'src/calc.py',
          line: 12,
          column: 5,
          severity: frb_terminal.TerminalDiagnosticSeverityDto.warning,
          errorCode: 'W001',
          message: 'sample diagnostic',
        ),
      ],
    );
  }

  @override
  Future<String> crateApiTerminalTerminalSetCwd({
    required String id,
    required String cwd,
  }) async {
    setCwdCalls.add((id, cwd));
    return cwd;
  }

  @override
  Future<bool> crateApiTerminalTerminalInterrupt({required String id}) async {
    interruptCalls.add(id);
    return true;
  }

  @override
  Future<void> crateApiTerminalTerminalResize({
    required String id,
    required int cols,
    required int rows,
  }) async {
    resizeCalls.add((id, cols, rows));
  }

  @override
  Future<List<String>> crateApiTerminalTerminalStream({
    required String id,
    required BigInt sinceSeq,
  }) async =>
      <String>[
        jsonEncode(<String, Object>{
          'seq': sinceSeq.toInt() + 1,
          'text': 'chunk-out\n',
          'is_stderr': false,
        }),
        jsonEncode(<String, Object>{
          'seq': sinceSeq.toInt() + 2,
          'text': 'chunk-err\n',
          'is_stderr': true,
        }),
      ];

  @override
  Future<void> crateApiTerminalTerminalClose({required String id}) async {
    closeCalls.add(id);
  }

  @override
  frb_terminal.TerminalCompletionResultDto
      crateApiTerminalTerminalCompleteSessionInput({
    String? id,
    required String engineId,
    required String line,
    required BigInt cursorBytePos,
  }) {
    completeCalls.add((id, engineId, line, cursorBytePos.toInt()));
    final List<int> bytes = utf8.encode(line);
    final int pctIdx = line.lastIndexOf('%');
    final int replaceStart =
        pctIdx >= 0 ? utf8.encode(line.substring(0, pctIdx)).length : 0;
    return frb_terminal.TerminalCompletionResultDto(
      replaceStart: BigInt.from(replaceStart),
      replaceEnd: BigInt.from(bytes.length),
      commonPrefix: '%timeit',
      candidates: const <frb_terminal.TerminalCompletionItemDto>[
        frb_terminal.TerminalCompletionItemDto(
          insertText: '%timeit',
          displayLabel: '%timeit',
          kind: frb_terminal.TerminalCompletionKindDto.magic,
          kindBadge: 'magic',
          detail: 'Measure real Monty execution time',
        ),
      ],
    );
  }

  @override
  List<frb_terminal.TerminalHighlightSpanDto>
      crateApiTerminalHighlightTerminalInput({
    required String engineId,
    required String line,
  }) {
    highlightCalls.add((engineId, line));
    final List<int> bytes = utf8.encode(line);
    final int commentEnd = line.indexOf('\n');
    if (commentEnd > 0) {
      final int commentEndByte =
          utf8.encode(line.substring(0, commentEnd)).length;
      final int secondStart = commentEndByte + 1;
      return <frb_terminal.TerminalHighlightSpanDto>[
        frb_terminal.TerminalHighlightSpanDto(
          startByte: BigInt.zero,
          endByte: BigInt.from(commentEndByte),
          kind: frb_terminal.TerminalHighlightKindDto.comment,
        ),
        frb_terminal.TerminalHighlightSpanDto(
          startByte: BigInt.from(secondStart),
          endByte: BigInt.from(bytes.length),
          kind: frb_terminal.TerminalHighlightKindDto.operator_,
        ),
      ];
    }
    return <frb_terminal.TerminalHighlightSpanDto>[
      frb_terminal.TerminalHighlightSpanDto(
        startByte: BigInt.zero,
        endByte: BigInt.from(bytes.length),
        kind: frb_terminal.TerminalHighlightKindDto.keyword,
      ),
    ];
  }

  @override
  Future<List<frb_workspace.WorkspaceRoot>>
      crateApiWorkspaceWorkspaceRoots() async =>
          const <frb_workspace.WorkspaceRoot>[];

  @override
  Object? noSuchMethod(Invocation invocation) =>
      throw UnimplementedError('Unexpected FRB call: ${invocation.memberName}');
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() async {
    await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    TerminalWorkspaceCommandRunner.resetExecutedSnippetCommands();
    TerminalFrbBindings.active = null;
  });

  group('L181.B — All Terminal Kinds & Injection-Safe CWD Routing', () {
    test(
      'canonicalizes all 5 engines + bash accurately and rejects unknown kinds loudly',
      () async {
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi();
        TerminalFrbBindings.active = fake.toBindings();

        const List<(String, String)> kindCases = <(String, String)>[
          ('monty_repl', 'monty_repl'),
          ('monty', 'monty_repl'),
          ('python3', 'monty_repl'),
          ('ipython', 'monty_repl'),
          ('flm_box', 'flm_box'),
          ('box', 'flm_box'),
          ('pty_host', 'pty_host'),
          ('pty', 'pty_host'),
          ('sandboxed_shell', 'sandboxed_shell'),
          ('bash', 'bash'),
          ('sh', 'bash'),
          ('termux_bridge', 'termux_bridge'),
          ('termux', 'termux_bridge'),
        ];

        for (final (String input, String expectedWire) in kindCases) {
          expect(
            TerminalEngineKind.canonicalizeOpenKind(input),
            equals(expectedWire),
          );
          final String? sid =
              await TerminalWorkspaceCommandRunner.openRustPtySession(
            kind: input,
            cwd: '/workspace',
          );
          expect(sid, isNotNull);
          expect(fake.opens.last.kind, equals(expectedWire));
        }

        for (final String bogus in <String>[
          '',
          'shell',
          'powershell',
          'fish',
          'unknown_engine',
        ]) {
          expect(
            () => TerminalEngineKind.parseWire(bogus),
            throwsA(isA<UnsupportedTerminalKindException>()),
          );
          await expectLater(
            TerminalWorkspaceCommandRunner.openRustPtySession(kind: bogus),
            throwsA(isA<UnsupportedTerminalKindException>()),
          );
        }
      },
    );

    test(
      'forwards special-character cwd via terminalOpenWithOptions / terminalSetCwd without shell cd injection',
      () async {
        const String trickyCwd =
            "/workspace/dir with spaces 'single' \"double\" \$(touch pwn); echo bad";

        // 1. Direct terminalOpenWithOptions + terminalSetCwd path.
        final FakeRustTerminalFfi directFake = FakeRustTerminalFfi();
        TerminalFrbBindings.active = directFake.toBindings();
        final String? sid1 =
            await TerminalWorkspaceCommandRunner.openRustPtySession(
          kind: 'flm_box',
          cwd: trickyCwd,
          cols: 132,
          rows: 40,
        );
        expect(sid1, equals('rust-flm_box-1'));
        expect(directFake.opens.single.cwd, equals(trickyCwd));
        expect(directFake.opens.single.cols, equals(132));
        expect(directFake.opens.single.rows, equals(40));
        expect(directFake.writes, isEmpty);

        const String nextCwd = '/workspace/next; rm -rf /';
        final String? updated =
            await TerminalWorkspaceCommandRunner.setRustSessionCwd(
          sid1!,
          nextCwd,
        );
        expect(updated, equals(nextCwd));
        expect(directFake.setCwds.single, equals((sid1, nextCwd)));
        expect(directFake.writes, isEmpty);

        // 2. Fallback terminalOpen + terminalResize + terminalSetCwd path.
        final FakeRustTerminalFfi fallbackFake = FakeRustTerminalFfi();
        TerminalFrbBindings.active = fallbackFake.toBindings(
          includeOpenWithOptions: false,
        );
        final String? sid2 =
            await TerminalWorkspaceCommandRunner.openRustPtySession(
          kind: 'pty_host',
          cwd: trickyCwd,
        );
        expect(sid2, equals('rust-pty_host-1'));
        expect(fallbackFake.setCwds.single, equals((sid2, trickyCwd)));
        expect(fallbackFake.writes, isEmpty);
      },
    );

    testWidgets(
      'UserTerminalPane opens exact canonical kind on engine switch and never collapses to bash',
      (WidgetTester tester) async {
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi();
        TerminalFrbBindings.active = fake.toBindings();

        tester.view.physicalSize = const Size(1100, 760);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: UserTerminalPane(
                  sessionId: 'kinds',
                  cwd: '/workspace',
                  initialEngine: TerminalEngineKind.sandboxedShell,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(fake.opens.last.kind, equals('sandboxed_shell'));

        for (final TerminalEngineKind target in <TerminalEngineKind>[
          TerminalEngineKind.flmBox,
          TerminalEngineKind.montyRepl,
          TerminalEngineKind.ptyHost,
          TerminalEngineKind.termuxBridge,
        ]) {
          await tester
              .tap(find.byKey(const Key('terminal_engine_selector_kinds')));
          await tester.pumpAndSettle();
          await tester.tap(
            find.byKey(Key('terminal_engine_option_${target.wireName}')),
          );
          await tester.pumpAndSettle();
          expect(fake.opens.last.kind, equals(target.wireName));
        }
        // Prior 4 sessions were cleanly closed on switch.
        expect(fake.closes, hasLength(4));
      },
    );
  });

  group('L181.B — Indentation-Preserving Multi-Line Snippet Execution', () {
    test(
      'executeCodeBlockSnippetAsync preserves leading indentation and multi-line Python blocks verbatim',
      () async {
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
          onExec: ({
            required String sessionId,
            required String engineKind,
            required String cwd,
            required int blockId,
            required String command,
          }) =>
              TerminalCommandExecutionResult(
            stdout: 'Out[$blockId]: ok(${command.split('\n').length} lines)',
            exitCode: 0,
            elapsedMs: 6,
            updatedCwd: cwd,
            blockId: blockId,
            engine: TerminalEngineKind.parseWire(engineKind),
          ),
        );
        TerminalFrbBindings.active = fake.toBindings();

        // 1. Multi-line `def` with nested 4-space and 8-space indentation + CRLF.
        const String fibRaw = '\r\ndef fib(n):\r\n'
            '    if n < 2:\r\n'
            '        return n\r\n'
            '    return fib(n - 1) + fib(n - 2)\r\n'
            'fib(7)\r\n\r\n';
        const String fibExpected = 'def fib(n):\n'
            '    if n < 2:\n'
            '        return n\n'
            '    return fib(n - 1) + fib(n - 2)\n'
            'fib(7)';

        final TerminalCommandExecutionResult fibRes =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: fibRaw,
          currentCwd: '/workspace',
          activeEngine: TerminalEngineKind.montyRepl,
        );
        expect(fibRes.exitCode, equals(0));
        expect(fake.execs, hasLength(1));
        expect(fake.execs.single.engineKind, equals('monty_repl'));
        expect(fake.execs.single.command, equals(fibExpected));

        // 2. Snippet starting directly with leading 4-space indentation MUST retain those 4 spaces.
        const String indentedRaw =
            '\n    if ready:\n        total += 1\n    return total\n';
        const String indentedExpected =
            '    if ready:\n        total += 1\n    return total';

        final TerminalCommandExecutionResult indentedRes =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: indentedRaw,
          currentCwd: '/workspace',
          activeEngine: TerminalEngineKind.montyRepl,
        );
        expect(indentedRes.exitCode, equals(0));
        expect(fake.execs, hasLength(2));
        expect(fake.execs.last.command, equals(indentedExpected));
        expect(fake.execs.last.command.startsWith('    if ready:'), isTrue);
      },
    );
  });

  group('L181.B — Structured Result Rendering, Tabular Figures & Interrupt',
      () {
    testWidgets(
      'renders structured exitCode, stderr, diagnostics, updated cwd, and tabular figures, '
      'and forwards Ctrl+C to terminalInterrupt while running',
      (WidgetTester tester) async {
        final Completer<TerminalCommandExecutionResult> slowCmd =
            Completer<TerminalCommandExecutionResult>();
        late final FakeRustTerminalFfi fake;
        fake = FakeRustTerminalFfi(
          onExec: ({
            required String sessionId,
            required String engineKind,
            required String cwd,
            required int blockId,
            required String command,
          }) {
            if (command == 'cargo check') {
              return const TerminalCommandExecutionResult(
                stdout: 'Checking flm-agent v0.1.0',
                stderr: 'error[E0425]: cannot find value `missing` in scope',
                exitCode: 101,
                elapsedMs: 245,
                updatedCwd: '/workspace/crates/flm-agent',
                blockId: 1,
                engine: TerminalEngineKind.ptyHost,
                diagnostics: <DiagnosticSlice>[
                  DiagnosticSlice.typed(
                    filePath: 'src/lib.rs',
                    line: 42,
                    column: 9,
                    severityKind: DiagnosticSeverityKind.error,
                    errorCode: 'E0425',
                    message: 'cannot find value `missing` in scope',
                  ),
                ],
              );
            }
            return TerminalCommandExecutionResult(
              stdout: '',
              exitCode: 0,
              updatedCwd: cwd,
              blockId: blockId,
              engine: TerminalEngineKind.ptyHost,
            );
          },
        );
        final TerminalFrbBindings base = fake.toBindings();
        TerminalFrbBindings.active = TerminalFrbBindings(
          isInitialized: base.isInitialized,
          terminalOpen: base.terminalOpen,
          terminalOpenWithOptions: base.terminalOpenWithOptions,
          terminalExec: ({required String id, required String command}) {
            if (command == 'sleep 30') {
              return slowCmd.future;
            }
            return base.terminalExec!(id: id, command: command);
          },
          terminalWrite: base.terminalWrite,
          terminalSetCwd: base.terminalSetCwd,
          terminalInterrupt: base.terminalInterrupt,
          terminalResize: base.terminalResize,
          terminalStream: base.terminalStream,
          terminalClose: base.terminalClose,
          completeInput: base.completeInput,
          completeSessionInput: base.completeSessionInput,
          highlightInput: base.highlightInput,
        );

        final List<(DiagnosticSlice, StudioTab)> tappedDiagnostics =
            <(DiagnosticSlice, StudioTab)>[];

        tester.view.physicalSize = const Size(1100, 760);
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
                  sessionId: 'struct',
                  cwd: '/workspace',
                  initialEngine: TerminalEngineKind.ptyHost,
                  onDiagnosticTap: (DiagnosticSlice s, StudioTab tab) =>
                      tappedDiagnostics.add((s, tab)),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder input = find.byKey(const Key('terminal_input_struct'));
        await tester.enterText(input, 'cargo check');
        await tester
            .tap(find.byKey(const Key('terminal_submit_button_struct')));
        await tester.pumpAndSettle();

        // stdout, stderr, exit 101 chip, 245ms duration, and updated cwd all render.
        expect(
            find.textContaining('Checking flm-agent v0.1.0'), findsOneWidget);
        expect(
          find.textContaining('error[E0425]: cannot find value `missing`'),
          findsOneWidget,
        );
        final Finder exitFinder = find.text('exit 101');
        expect(exitFinder, findsOneWidget);
        final Text exitText = tester.widget<Text>(exitFinder);
        expect(
          exitText.style?.fontFeatures,
          contains(const FontFeature.tabularFigures()),
        );

        final Finder durationFinder = find.text('245ms');
        expect(durationFinder, findsOneWidget);
        final Text durationText = tester.widget<Text>(durationFinder);
        expect(
          durationText.style?.fontFeatures,
          contains(const FontFeature.tabularFigures()),
        );

        // Live cwd updated from `/workspace` to `/workspace/crates/flm-agent`.
        expect(find.textContaining('flm-agent'), findsWidgets);

        // Clickable diagnostic chip invokes onDiagnosticTap with exact file/line/column.
        final Finder diagChip = find.text('src/lib.rs:42:9');
        expect(diagChip, findsOneWidget);
        await tester.tap(diagChip);
        await tester.pumpAndSettle();
        expect(tappedDiagnostics, hasLength(1));
        expect(tappedDiagnostics.single.$1.filePath, equals('src/lib.rs'));
        expect(tappedDiagnostics.single.$1.line, equals(42));
        expect(tappedDiagnostics.single.$1.column, equals(9));
        expect(
          tappedDiagnostics.single.$1.severityKind,
          equals(DiagnosticSeverityKind.error),
        );
        expect(tappedDiagnostics.single.$1.errorCode, equals('E0425'));

        // Start a slow command and press Ctrl+C -> calls non-blocking terminalInterrupt.
        await tester.enterText(input, 'sleep 30');
        await tester
            .tap(find.byKey(const Key('terminal_submit_button_struct')));
        await tester.pump();

        await tester.tap(input);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.control);
        await tester.sendKeyEvent(LogicalKeyboardKey.keyC);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.control);
        await tester.pump();
        expect(fake.interrupts, equals(<String>['rust-pty_host-1']));

        slowCmd.complete(
          const TerminalCommandExecutionResult(
            stdout: '',
            stderr: '^C',
            exitCode: 130,
            elapsedMs: 50,
            updatedCwd: '/workspace/crates/flm-agent',
            engine: TerminalEngineKind.ptyHost,
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('exit 130'), findsOneWidget);
      },
    );
  });

  group('L181.B — Fail-Loud Uninitialized FFI (Zero Toy Fallback)', () {
    test(
      'sync and async execution fail loudly across all engines when FFI is uninitialized',
      () async {
        TerminalFrbBindings.active = null;
        const List<(TerminalEngineKind, String)> probes =
            <(TerminalEngineKind, String)>[
          (TerminalEngineKind.montyRepl, '1 + 1'),
          (TerminalEngineKind.montyRepl, '%timeit sum(range(100))'),
          (TerminalEngineKind.montyRepl, 'llm.models()'),
          (TerminalEngineKind.flmBox, 'jj status'),
          (TerminalEngineKind.sandboxedShell, 'ls -la'),
          (TerminalEngineKind.ptyHost, 'uname -a'),
          (TerminalEngineKind.termuxBridge, 'pkg list-installed'),
        ];

        for (final (TerminalEngineKind eng, String cmd) in probes) {
          final TerminalCommandExecutionResult syncRes =
              TerminalWorkspaceCommandRunner.executeCodeBlockSnippet(
            rawCommand: cmd,
            currentCwd: '/workspace',
            activeEngine: eng,
          );
          expect(syncRes.exitCode, equals(kExitCodeBackendUnavailable));
          expect(syncRes.stdout, isEmpty);
          expect(
            syncRes.backendUnavailable,
            equals(TerminalBackendUnavailableReason.ffiUninitialized),
          );
          expect(syncRes.stderr,
              contains('TerminalBackendUnavailableError [ffi_uninitialized]'));
          expect(syncRes.stderr, contains(eng.wireName));

          final TerminalCommandExecutionResult asyncRes =
              await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
            rawCommand: cmd,
            currentCwd: '/workspace',
            activeEngine: eng,
          );
          expect(asyncRes.exitCode, equals(kExitCodeBackendUnavailable));
          expect(asyncRes.stdout, isEmpty);
          expect(
            asyncRes.backendUnavailable,
            equals(TerminalBackendUnavailableReason.ffiUninitialized),
          );
          expect(asyncRes.stderr,
              contains('TerminalBackendUnavailableError [ffi_uninitialized]'));
        }
      },
    );

    testWidgets(
      'UserTerminalPane renders explicit backend-unavailable exit badge & diagnostic when FFI is uninitialized',
      (WidgetTester tester) async {
        TerminalFrbBindings.active = null;
        tester.view.physicalSize = const Size(960, 720);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });
        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: UserTerminalPane(
                  sessionId: 'uninit',
                  cwd: '/workspace',
                  initialEngine: TerminalEngineKind.montyRepl,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('terminal_input_uninit')),
          '21 * 2',
        );
        await tester.pump();
        await tester.tap(
          find.byKey(const Key('terminal_submit_button_uninit')),
        );
        await tester.pumpAndSettle();

        expect(find.byType(TerminalCommandBlockCard), findsOneWidget);
        final TerminalCommandBlockCard card =
            tester.widget<TerminalCommandBlockCard>(
          find.byType(TerminalCommandBlockCard),
        );
        expect(card.block.exitCode, equals(kExitCodeBackendUnavailable));
        expect(card.block.status, equals(TerminalBlockStatus.failed));
        expect(card.block.stdout, isEmpty);
        expect(find.text('exit $kExitCodeBackendUnavailable'), findsOneWidget);
        expect(
          find.textContaining(
            'TerminalBackendUnavailableError [ffi_uninitialized]',
          ),
          findsOneWidget,
        );
        expect(find.textContaining('42'), findsNothing);
      },
    );
  });

  group('L181.B — Direct FRB Mock Bridge (Completion, Highlight & Stream DTOs)',
      () {
    testWidgets(
      'defaultTerminalFrbBindings maps FRB exec, UTF-8 completion, UTF-8 highlight, and stream DTOs end-to-end',
      (WidgetTester tester) async {
        final _MockTerminalRustLibApi mockApi = _MockTerminalRustLibApi();
        RustLib.initMock(api: mockApi);
        addTearDown(RustLib.dispose);
        TerminalFrbBindings.active = createDefaultTerminalFrbBindings();

        final String? sid =
            await TerminalWorkspaceCommandRunner.openRustPtySession(
          kind: 'monty',
          cwd: '/workspace',
          cols: 100,
          rows: 30,
        );
        expect(sid, equals('frb-monty_repl-1'));
        expect(
          mockApi.openWithOptsCalls.single,
          equals(('monty_repl', '/workspace', 100, 30)),
        );

        final TerminalCommandExecutionResult exec =
            await TerminalWorkspaceCommandRunner.execRustSessionCommand(
          sessionId: sid!,
          command: 'fib(7)',
          fallbackCwd: '/workspace',
          engine: TerminalEngineKind.montyRepl,
        );
        expect(exec.stdout, equals('Out[1]: 13'));
        expect(exec.stderr, equals('warning: sample diagnostic'));
        expect(exec.exitCode, equals(0));
        expect(exec.elapsedMs, equals(19));
        expect(exec.updatedCwd, equals('/workspace/sub'));
        expect(exec.engine, equals(TerminalEngineKind.montyRepl));
        expect(exec.diagnostics, hasLength(1));
        expect(
          exec.diagnostics.single.severityKind,
          equals(DiagnosticSeverityKind.warning),
        );

        // Multi-byte UTF-8 prefix (`# café\n` = 8 bytes vs 7 UTF-16 code units).
        const String utf8Line = '# café\n%tim';
        final List<String>? completed =
            TerminalWorkspaceCommandRunner.completeInput(
          engineId: 'monty_repl',
          line: utf8Line,
        );
        expect(completed, equals(<String>['# café\n%timeit']));
        expect(
          mockApi.completeCalls.last.$4,
          equals(utf8.encode(utf8Line).length),
        );

        // Multi-byte UTF-8 highlight spans map cleanly back to Dart UTF-16 slices.
        const String hlLine = '# café\n|>';
        final TerminalSyntaxTextEditingController ctrl =
            TerminalSyntaxTextEditingController(
          text: hlLine,
          engineKind: TerminalEngineKind.montyRepl,
        );
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext context) {
                  final TextSpan span = ctrl.buildTextSpan(
                    context: context,
                    style: const TextStyle(fontSize: 13),
                    withComposing: false,
                  );
                  expect(span.toPlainText(), equals(hlLine));
                  expect(span.children, isNotNull);
                  return RichText(text: span);
                },
              ),
            ),
          ),
        );
        expect(mockApi.highlightCalls, contains(('monty_repl', hlLine)));

        // Decoded structured stream chunks preserve sequence and isStderr flag.
        final List<TerminalStreamChunk> chunks =
            await TerminalWorkspaceCommandRunner.streamDecodedChunks(
          sid,
          sinceSeq: 5,
        );
        expect(chunks, hasLength(2));
        expect(chunks[0], isA<TerminalDecodedChunk>());
        final TerminalDecodedChunk c0 = chunks[0] as TerminalDecodedChunk;
        final TerminalDecodedChunk c1 = chunks[1] as TerminalDecodedChunk;
        expect(
            (c0.seq, c0.text, c0.isStderr), equals((6, 'chunk-out\n', false)));
        expect(
            (c1.seq, c1.text, c1.isStderr), equals((7, 'chunk-err\n', true)));

        expect(
          await TerminalWorkspaceCommandRunner.interruptRustPtySession(sid),
          isTrue,
        );
        await TerminalWorkspaceCommandRunner.resizeRustPty(
          sid,
          cols: 140,
          rows: 48,
        );
        await TerminalWorkspaceCommandRunner.closeRustPtySession(sid);
        expect(mockApi.interruptCalls, equals(<String>[sid]));
        expect(
            mockApi.resizeCalls, equals(<(String, int, int)>[(sid, 140, 48)]));
        expect(mockApi.closeCalls, equals(<String>[sid]));
      },
    );
  });

  group(
    'L181.B — Emoji Surrogate-Pair SSOT Completion/Highlight & Live Pane Sync',
    () {
      testWidgets(
        'UserTerminalPane structured completion preserves trailing text around 4-byte emoji 🚀 and clamps mid-surrogate carets without U+FFFD',
        (WidgetTester tester) async {
          const String midLine = 'print("🚀", my_v)';
          const String eolLine = 'msg = "🚀"; my_v';
          // Verify UTF-16 code unit layout: '🚀' is at indices 7 (0xD83D) and 8 (0xDE80);
          // caret 16 sits right after 'my_v' and before ')'; UTF-8 bytes are 14..18.
          expect(midLine.length, equals(17));
          expect(TerminalUtf8Bounds.utf16OffsetToUtf8Byte(midLine, 16), 18);
          // Mid-surrogate caret 8 (low surrogate 0xDE80) clamps to scalar start 7 (byte 7).
          expect(TerminalUtf8Bounds.clampUtf16Offset(midLine, 8), equals(7));
          expect(TerminalUtf8Bounds.utf16OffsetToUtf8Byte(midLine, 8), 7);

          final List<(String?, String, String, int)> seenCompletions =
              <(String?, String, String, int)>[];
          final FakeRustTerminalFfi fake = FakeRustTerminalFfi();
          final TerminalFrbBindings base = fake.toBindings();
          TerminalFrbBindings.active = TerminalFrbBindings(
            isInitialized: base.isInitialized,
            terminalOpen: base.terminalOpen,
            terminalOpenWithOptions: base.terminalOpenWithOptions,
            terminalExec: base.terminalExec,
            terminalWrite: base.terminalWrite,
            terminalSetCwd: base.terminalSetCwd,
            terminalInterrupt: base.terminalInterrupt,
            terminalResize: base.terminalResize,
            terminalStream: base.terminalStream,
            terminalClose: base.terminalClose,
            highlightInput: ({required String engineId, required String line}) {
              expect(line.contains('\uFFFD'), isFalse);
              if (line.startsWith('print("🚀"')) {
                return const <TerminalHighlightSpan>[
                  TerminalHighlightSpan(
                    startByte: 0,
                    endByte: 5,
                    kind: TerminalSyntaxTokenKind.commandOrBuiltin,
                  ),
                  TerminalHighlightSpan(
                    startByte: 6,
                    endByte: 12,
                    kind: TerminalSyntaxTokenKind.stringLiteral,
                  ),
                ];
              }
              return const <TerminalHighlightSpan>[];
            },
            completeSessionInput: ({
              String? id,
              required String engineId,
              required String line,
              required int cursorBytePos,
            }) {
              expect(line.contains('\uFFFD'), isFalse);
              seenCompletions.add((id, engineId, line, cursorBytePos));
              if (line == midLine && cursorBytePos == 18) {
                return const TerminalCompletionSnapshot(
                  replaceStartByte: 14,
                  replaceEndByte: 18,
                  commonPrefix: 'my_var',
                  candidates: <TerminalCompletionCandidate>[
                    TerminalCompletionCandidate(
                      insertText: 'my_var',
                      displayLabel: 'my_var',
                      kind: TerminalCompletionKind.variable,
                      kindBadge: 'int',
                      detail: '42',
                    ),
                  ],
                );
              }
              if (line == eolLine && cursorBytePos == 18) {
                return const TerminalCompletionSnapshot(
                  replaceStartByte: 14,
                  replaceEndByte: 18,
                  commonPrefix: 'my_var',
                  candidates: <TerminalCompletionCandidate>[
                    TerminalCompletionCandidate(
                      insertText: 'my_var',
                      displayLabel: 'my_var',
                      kind: TerminalCompletionKind.variable,
                      kindBadge: 'int',
                      detail: '42',
                    ),
                  ],
                );
              }
              return TerminalCompletionSnapshot.empty;
            },
          );

          await tester.pumpWidget(
            const ProviderScope(
              child: MaterialApp(
                home: Scaffold(
                  body: SizedBox(
                    width: 960,
                    height: 640,
                    child: UserTerminalPane(
                      sessionId: 'emoji_pane',
                      cwd: '/workspace',
                      initialEngine: TerminalEngineKind.montyRepl,
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          final Finder inputFinder =
              find.byKey(const Key('terminal_input_emoji_pane'));
          final TextField tf = tester.widget<TextField>(inputFinder);
          final TextEditingController ctrl = tf.controller!;

          // 1. Mid-surrogate caret 8 clamps to byte 7 (never 10 from 3-byte U+FFFD).
          await tester.tap(inputFinder);
          ctrl.value = const TextEditingValue(
            text: midLine,
            selection: TextSelection.collapsed(offset: 8),
          );
          await tester.pump();
          expect(seenCompletions.last.$4, equals(7));

          // 2. Mid-line caret 16 before ')' + hardware Tab -> exact 'print("🚀", my_var)' @ caret 18.
          ctrl.value = const TextEditingValue(
            text: midLine,
            selection: TextSelection.collapsed(offset: 16),
          );
          await tester.pump();
          expect(seenCompletions.last.$4, equals(18));
          await tester.sendKeyEvent(LogicalKeyboardKey.tab);
          await tester.pump();
          expect(ctrl.text, equals('print("🚀", my_var)'));
          expect(ctrl.selection.baseOffset, equals(18));
          expect(ctrl.text.contains('\uFFFD'), isFalse);

          // 3. EOL after 4-byte emoji + toolbar Tab keycap -> exact 'msg = "🚀"; my_var' @ EOL.
          ctrl.value = const TextEditingValue(
            text: eolLine,
            selection: TextSelection.collapsed(offset: eolLine.length),
          );
          await tester.pump();
          expect(seenCompletions.last.$4, equals(18));
          await tester
              .tap(find.byKey(const Key('terminal_tab_key_emoji_pane')));
          await tester.pump();
          expect(ctrl.text, equals('msg = "🚀"; my_var'));
          expect(ctrl.selection.baseOffset, equals(ctrl.text.length));

          // 4. Emoji highlight spans + mid-scalar byte clamp + lone surrogate safety (zero U+FFFD).
          final List<InlineSpan> exactEmojiSpans =
              TerminalSyntaxTextEditingController.renderSpansFromUtf8Bounds(
            code: 'print("🚀", my_var) # 🚀 ok',
            rustSpans: const <TerminalHighlightSpan>[
              TerminalHighlightSpan(
                startByte: 0,
                endByte: 5,
                kind: TerminalSyntaxTokenKind.commandOrBuiltin,
              ),
              TerminalHighlightSpan(
                startByte: 6,
                endByte: 12,
                kind: TerminalSyntaxTokenKind.stringLiteral,
              ),
              TerminalHighlightSpan(
                startByte: 22,
                endByte: 31,
                kind: TerminalSyntaxTokenKind.comment,
              ),
            ],
            baseStyle: const TextStyle(fontSize: 13),
          );
          final String joined = exactEmojiSpans
              .whereType<TextSpan>()
              .map((TextSpan s) => s.text ?? '')
              .join();
          expect(joined, equals('print("🚀", my_var) # 🚀 ok'));
          expect(joined.contains('\uFFFD'), isFalse);
          expect(
            (exactEmojiSpans[2] as TextSpan).text,
            equals('"🚀"'),
          );

          // Mid-emoji byte span (8..10 inside 4-byte 🚀 7..11) clamps without U+FFFD.
          final List<InlineSpan> midScalarSpans =
              TerminalSyntaxTextEditingController.renderSpansFromUtf8Bounds(
            code: midLine,
            rustSpans: const <TerminalHighlightSpan>[
              TerminalHighlightSpan(
                startByte: 8,
                endByte: 10,
                kind: TerminalSyntaxTokenKind.stringLiteral,
              ),
            ],
            baseStyle: const TextStyle(fontSize: 13),
          );
          final String midJoined = midScalarSpans
              .whereType<TextSpan>()
              .map((TextSpan s) => s.text ?? '')
              .join();
          expect(midJoined, equals(midLine));
          expect(midJoined.contains('\uFFFD'), isFalse);

          // Unpaired lone high/low surrogates never encode to 3-byte U+FFFD.
          final String loneSurrogate =
              String.fromCharCodes(<int>[0x61, 0xD83D, 0x62, 0xDE80, 0x63]);
          expect(
            TerminalUtf8Bounds.stripLoneSurrogates(loneSurrogate),
            equals('abc'),
          );
          expect(
            TerminalUtf8Bounds.utf8ByteLength(loneSurrogate),
            equals(3),
          );
        },
      );

      testWidgets(
        'UserTerminalPane wires didUpdateWidget setRustSessionCwd, viewport resizeRustPty, and incremental in-flight streamDecodedChunks',
        (WidgetTester tester) async {
          tester.view.physicalSize = const Size(1400, 900);
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.resetPhysicalSize);
          addTearDown(tester.view.resetDevicePixelRatio);
          final Completer<TerminalCommandExecutionResult> inflight =
              Completer<TerminalCommandExecutionResult>();
          final FakeRustTerminalFfi fake = FakeRustTerminalFfi();
          final TerminalFrbBindings base = fake.toBindings();
          String? activeSid;
          TerminalFrbBindings.active = TerminalFrbBindings(
            isInitialized: base.isInitialized,
            terminalOpen: base.terminalOpen,
            terminalOpenWithOptions: ({
              required String kind,
              String? cwd,
              int? cols,
              int? rows,
            }) async {
              final String sid = await base.terminalOpenWithOptions!(
                kind: kind,
                cwd: cwd,
                cols: cols,
                rows: rows,
              );
              activeSid = sid;
              return sid;
            },
            terminalExec: ({required String id, required String command}) {
              if (command == 'stream_job') {
                return inflight.future;
              }
              return base.terminalExec!(id: id, command: command);
            },
            terminalWrite: base.terminalWrite,
            terminalSetCwd: base.terminalSetCwd,
            terminalInterrupt: base.terminalInterrupt,
            terminalResize: base.terminalResize,
            terminalStream: base.terminalStream,
            terminalClose: base.terminalClose,
            completeInput: base.completeInput,
            completeSessionInput: base.completeSessionInput,
            highlightInput: base.highlightInput,
          );

          Widget buildHost({
            required String cwd,
            required double width,
            required double height,
          }) {
            return ProviderScope(
              child: MaterialApp(
                home: Scaffold(
                  body: Align(
                    alignment: Alignment.topLeft,
                    child: SizedBox(
                      width: width,
                      height: height,
                      child: UserTerminalPane(
                        sessionId: 'sync_pane',
                        cwd: cwd,
                        initialEngine: TerminalEngineKind.flmBox,
                      ),
                    ),
                  ),
                ),
              ),
            );
          }

          // 1. Initial mount opens session at /workspace/alpha.
          await tester.pumpWidget(
            buildHost(cwd: '/workspace/alpha', width: 800, height: 500),
          );
          await tester.pumpAndSettle();
          expect(activeSid, isNotNull);
          final String sid = activeSid!;
          final int initialResizes = fake.resizes.length;

          // 2. Updating widget.cwd triggers setRustSessionCwd on the open session.
          await tester.pumpWidget(
            buildHost(cwd: '/workspace/beta', width: 800, height: 500),
          );
          await tester.pumpAndSettle();
          expect(
            fake.setCwds,
            contains((sid, '/workspace/beta')),
          );
          expect(fake.sessionCwds[sid], equals('/workspace/beta'));

          // 3. Changing viewport dimensions triggers resizeRustPty with updated cols/rows.
          await tester.pumpWidget(
            buildHost(cwd: '/workspace/beta', width: 1200, height: 760),
          );
          await tester.pumpAndSettle();
          expect(fake.resizes.length, greaterThan(initialResizes));
          final (String resizedSid, int resizedCols, int resizedRows) =
              fake.resizes.last;
          expect(resizedSid, equals(sid));
          expect(resizedCols, greaterThan(120));
          expect(resizedRows, greaterThan(30));

          // 4. While _submitLine awaits completion, streamDecodedChunks updates the running block live!
          final Finder inputFinder =
              find.byKey(const Key('terminal_input_sync_pane'));
          await tester.enterText(inputFinder, 'stream_job');
          await tester.testTextInput.receiveAction(TextInputAction.done);
          await tester.pump();

          fake.sessionStreamLines[sid] = <String>[
            '{"seq":1,"text":"live_step_1\\n","is_stderr":false}',
            '{"seq":2,"text":"live_warn_1\\n","is_stderr":true}',
          ];
          await tester.pump(const Duration(milliseconds: 60));
          await tester.pump();
          expect(find.textContaining('live_step_1'), findsOneWidget);
          expect(find.textContaining('live_warn_1'), findsOneWidget);

          fake.sessionStreamLines[sid]!.add(
            '{"seq":3,"text":"live_step_2\\n","is_stderr":false}',
          );
          await tester.pump(const Duration(milliseconds: 60));
          await tester.pump();
          expect(find.textContaining('live_step_2'), findsOneWidget);

          final TerminalCommandBlock runningBlock = tester
              .widget<TerminalCommandBlockCard>(
                find.byType(TerminalCommandBlockCard),
              )
              .block;
          expect(runningBlock.status, equals(TerminalBlockStatus.running));
          expect(runningBlock.stdout, equals('live_step_1\nlive_step_2\n'));
          expect(runningBlock.stderr, equals('live_warn_1\n'));

          inflight.complete(
            const TerminalCommandExecutionResult(
              stdout: 'live_step_1\nlive_step_2\nfinal_done',
              stderr: 'live_warn_1\n',
              exitCode: 0,
              elapsedMs: 125,
              updatedCwd: '/workspace/beta',
              blockId: 77,
              engine: TerminalEngineKind.flmBox,
            ),
          );
          await tester.pumpAndSettle();
          final TerminalCommandBlock finishedBlock = tester
              .widget<TerminalCommandBlockCard>(
                find.byType(TerminalCommandBlockCard),
              )
              .block;
          expect(finishedBlock.status, equals(TerminalBlockStatus.succeeded));
          expect(
            finishedBlock.stdout,
            equals('live_step_1\nlive_step_2\nfinal_done'),
          );
          expect(finishedBlock.stderr, equals('live_warn_1\n'));
          expect(finishedBlock.durationMs, equals(125));
        },
      );
    },
  );
}
