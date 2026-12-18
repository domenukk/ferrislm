import 'dart:io';

import 'package:ferrislm_app/src/core/services/flm_native_library.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/rust/api/app.dart' as frb_app;
import 'package:ferrislm_app/src/rust/api/dto.dart' as frb_dto;
import 'package:ferrislm_app/src/rust/frb_generated.dart'
    hide TerminalEngineKind;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../support/test_fonts.dart';

void main() {
  late Directory tempStore;
  late String wsRoot;

  setUpAll(() async {
    await loadRealTestFonts();
    tempStore = await Directory.systemTemp.createTemp('flm_real_ffi_term_e2e_');
    wsRoot = '${tempStore.path}/flm_workspace';
    await Directory(wsRoot).create(recursive: true);

    final extLib = resolveNativeFlmFfiExternalLibrary();
    expect(
      extLib,
      isNotNull,
      reason:
          'Compiled native libflm_ffi must be present for real FFI E2E test',
    );
    await RustLib.init(externalLibrary: extLib);
    FrbBackendService.initializeDefaultFrbBindings();
    await frb_app.initApp(
      cfg: frb_dto.AppConfig(
        storeDir: tempStore.path,
        maxConversations: BigInt.from(16),
        snapshotIntervalTurns: BigInt.from(5),
        defaultPreset: 'assistant',
        maxTurnTokens: 1024,
        maxAttachmentBytes: BigInt.from(1024 * 1024),
        autoTitle: false,
      ),
    );
  });

  tearDownAll(() async {
    await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    await frb_app.shutdownApp();
    TerminalFrbBindings.active = null;
    FrbBackendFfiBindings.active = null;
    final dynamic instance = RustLib.instance;
    instance.resetState();
    if (tempStore.existsSync()) {
      for (int attempt = 0; attempt < 5; attempt++) {
        try {
          await tempStore.delete(recursive: true);
          break;
        } on FileSystemException catch (err) {
          final int? code = err.osError?.errorCode;
          // ENOTEMPTY on macOS (66) / Linux (39) when an async SQLite/PTY file
          // finishes unlinking right after shutdownApp().
          final bool transientNotEmpty = code == 66 || code == 39;
          if (!transientNotEmpty || attempt == 4) {
            rethrow;
          }
          await Future<void>.delayed(
            Duration(milliseconds: 50 * (attempt + 1)),
          );
        }
      }
    }
  });

  test(
    'Real libflm_ffi multi-engine execution: IPython REPL, shared flm-box VFS, '
    'structured stderr/exitCode/diagnostics, paths with spaces, PtyHost, and live Rust Tab completion',
    () async {
      // 1. IPython (`montyRepl`): listcomp, `_` variable, multi-line `def`, `%pwd`, `%env`, `%timeit`, `!cmd`.
      final r1 =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
        rawCommand: '[x**2 for x in range(5)]',
        currentCwd: wsRoot,
        activeEngine: TerminalEngineKind.montyRepl,
        blockNumber: 1,
      );
      expect(r1.exitCode, equals(0), reason: 'stderr=${r1.stderr}');
      expect(r1.stdout.trim(), equals('Out[1]: [0, 1, 4, 9, 16]'));

      final r2 =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
        rawCommand: 'sum(_)',
        currentCwd: wsRoot,
        activeEngine: TerminalEngineKind.montyRepl,
        blockNumber: 2,
      );
      expect(r2.exitCode, equals(0), reason: 'stderr=${r2.stderr}');
      expect(r2.stdout.trim(), equals('Out[2]: 30'));

      final rDef =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
        rawCommand:
            'def cube(n):\n    return n * n * n\nlive_repl_var = cube(4)\nprint("log_ok")\nlive_repl_var',
        currentCwd: wsRoot,
        activeEngine: TerminalEngineKind.montyRepl,
        blockNumber: 3,
      );
      expect(rDef.exitCode, equals(0), reason: 'stderr=${rDef.stderr}');
      expect(rDef.stdout, contains('log_ok'));
      expect(rDef.stdout, contains('Out[3]: 64'));

      final rMagics =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
        rawCommand: '%timeit -n 3 sum(range(10))',
        currentCwd: wsRoot,
        activeEngine: TerminalEngineKind.montyRepl,
        blockNumber: 4,
      );
      expect(rMagics.exitCode, equals(0));
      expect(rMagics.stdout, contains('3 loop(s)'));

      final rBang =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
        rawCommand: '!echo bridge_verified > shared_e2e.txt',
        currentCwd: wsRoot,
        activeEngine: TerminalEngineKind.montyRepl,
        blockNumber: 5,
      );
      expect(rBang.exitCode, equals(0), reason: 'stderr=${rBang.stderr}');

      // Live Rust completion returns the interactive `live_repl_var` defined above.
      final pyComps = await TerminalWorkspaceCommandRunner.completeInputAsync(
        engineId: TerminalEngineKind.montyRepl.wireName,
        line: 'live_repl_',
      );
      expect(pyComps, contains('live_repl_var'));

      // 2. Explicit `flmBox` runs pure-Rust `flm-box`, reads `shared_e2e.txt`, and completes `rg --line-number`.
      await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
      final rBox =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
        rawCommand: 'cat shared_e2e.txt && help',
        currentCwd: wsRoot,
        activeEngine: TerminalEngineKind.flmBox,
        blockNumber: 6,
      );
      expect(rBox.exitCode, equals(0), reason: 'stderr=${rBox.stderr}');
      expect(rBox.stdout, contains('bridge_verified'));
      expect(rBox.stdout, contains('Job Control:'));

      final shComps = await TerminalWorkspaceCommandRunner.completeInputAsync(
        engineId: TerminalEngineKind.flmBox.wireName,
        line: 'rg --l',
      );
      expect(shComps, contains('rg --line-number'));

      // 3. `sandboxedShell`: exact non-zero exitCode, separate stderr, diagnostics, `cd` update, and CWD with spaces.
      await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
      final rFail =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
        rawCommand:
            'printf "out_only\\n"; printf "error[E0425]: missing sym\\n --> src/main.rs:19:5\\n" >&2; exit 42',
        currentCwd: wsRoot,
        activeEngine: TerminalEngineKind.sandboxedShell,
        blockNumber: 7,
      );
      expect(rFail.exitCode, equals(42));
      expect(rFail.stdout.trim(), equals('out_only'));
      expect(rFail.stderr, contains('error[E0425]'));
      expect(
        rFail.diagnostics.any(
          (DiagnosticSlice d) => d.filePath == 'src/main.rs' && d.line == 19,
        ),
        isTrue,
      );

      final Directory subDir = Directory('$wsRoot/sub_e2e')..createSync();
      final rCd =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
        rawCommand: 'cd sub_e2e',
        currentCwd: wsRoot,
        activeEngine: TerminalEngineKind.sandboxedShell,
        blockNumber: 8,
      );
      expect(rCd.exitCode, equals(0));
      expect(rCd.updatedCwd.replaceAll(r'\', '/'), endsWith('/sub_e2e'));
      expect(Directory(rCd.updatedCwd).existsSync(), isTrue);
      expect(subDir.existsSync(), isTrue);

      final Directory spaceDir = Directory('$wsRoot/folder with spaces')
        ..createSync();
      await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
      final rSpaces =
          await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
        rawCommand: 'pwd',
        currentCwd: spaceDir.path,
        activeEngine: TerminalEngineKind.sandboxedShell,
        blockNumber: 9,
      );
      expect(rSpaces.exitCode, equals(0));
      expect(rSpaces.stdout.trim(), endsWith('folder with spaces'));

      // 4. Explicit `ptyHost` runs persistent OS PTY keeping exported variables across calls.
      if (!Platform.isWindows) {
        await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
        final p1 =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'export REAL_PTY_CHECK=persistent_ok',
          currentCwd: wsRoot,
          activeEngine: TerminalEngineKind.ptyHost,
          blockNumber: 10,
        );
        expect(p1.exitCode, equals(0));
        final p2 =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: r'echo "val=$REAL_PTY_CHECK"',
          currentCwd: wsRoot,
          activeEngine: TerminalEngineKind.ptyHost,
          blockNumber: 11,
        );
        expect(p2.exitCode, equals(0));
        expect(p2.stdout.trim(), equals('val=persistent_ok'));
      }
      await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    },
  );

  testWidgets(
    'UserTerminalPane handles ANSI SGR colored output, Ctrl+R reverse history search, '
    'diagnostic taps, and 1.5x accessibility text scaling on 360dp mobile without overflow',
    (WidgetTester tester) async {
      const int defaultFfiPumpRounds = 5;
      const Duration ffiPollDelay = Duration(milliseconds: 50);
      const Duration ffiCommandSettleDelay = Duration(milliseconds: 250);

      final Directory crateDir = Directory('$wsRoot/crates/flm-agent')
        ..createSync(recursive: true);

      Future<void> pumpRealFfi([int rounds = defaultFfiPumpRounds]) async {
        for (int i = 0; i < rounds; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(ffiPollDelay),
          );
          await tester.pump();
        }
      }

      Future<void> settleRealFfiSubmission() async {
        await tester.runAsync(
          () => Future<void>.delayed(ffiCommandSettleDelay),
        );
        await tester.pump();
      }

      DiagnosticSlice? tappedSlice;
      const List<TerminalCommandBlock> seedBlocks = <TerminalCommandBlock>[
        TerminalCommandBlock(
          id: 1,
          command: 'cargo check',
          stdout: '\x1B[1;32mCompiling\x1B[0m \x1B[38;5;39mflm-agent\x1B[0m',
          stderr: 'error[E0308]: mismatched types',
          exitCode: 101,
          engine: TerminalEngineKind.sandboxedShell,
          diagnostics: <DiagnosticSlice>[
            DiagnosticSlice(
              filePath: 'crates/flm-agent/src/lib.rs',
              line: 42,
              column: 9,
              message: 'mismatched types',
              severity: 'error',
            ),
          ],
        ),
      ];

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: MediaQuery(
              data: const MediaQueryData(
                size: Size(360, 780),
                textScaler: TextScaler.linear(1.5),
              ),
              child: Scaffold(
                body: SizedBox(
                  width: 360,
                  height: 780,
                  child: UserTerminalPane(
                    sessionId: 'ansi_s1',
                    cwd: crateDir.path,
                    blocks: seedBlocks,
                    initialEngine: TerminalEngineKind.montyRepl,
                    onDiagnosticTap: (DiagnosticSlice s, StudioTab _) =>
                        tappedSlice = s,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      await pumpRealFfi();
      expect(tester.takeException(), isNull);

      // Raw ESC `[` sequences are stripped while text renders cleanly.
      expect(find.textContaining('Compiling flm-agent'), findsOneWidget);
      expect(find.textContaining('\x1B['), findsNothing);

      // Diagnostic chip tap navigates with exact file/line/column.
      final Finder diagChip = find.byKey(const Key('diagnostic_chip_1_0'));
      await tester.ensureVisible(diagChip);
      await tester.tap(diagChip);
      await tester.pump();
      expect(tappedSlice?.line, equals(42));
      expect(tappedSlice?.column, equals(9));

      // Execute two IPython commands (`%timeit` measures real runtime, never hardcoded `1.24 µs`),
      // then invoke `Ctrl+R` reverse history search to recall the first command.
      final Finder input = find.byKey(const Key('terminal_input_ansi_s1'));
      await tester.enterText(input, 'alpha_val = 21 * 2');
      await tester.tap(find.byKey(const Key('terminal_submit_button_ansi_s1')));
      await settleRealFfiSubmission();

      await tester.enterText(input, '%timeit -n 3 -r 2 alpha_val + 1');
      await tester.tap(find.byKey(const Key('terminal_submit_button_ansi_s1')));
      await settleRealFfiSubmission();
      expect(find.textContaining('us per loop'), findsOneWidget);
      expect(find.textContaining('1.24 µs'), findsNothing);

      await tester.tap(input);
      await tester.pump();
      await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
      await tester.sendKeyDownEvent(LogicalKeyboardKey.keyR);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.keyR);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
      await tester.pump();

      expect(
        find.byKey(const Key('terminal_reverse_search_bar_ansi_s1')),
        findsOneWidget,
      );
      await tester.enterText(
        find.byKey(const Key('terminal_reverse_search_input_ansi_s1')),
        'alpha_val =',
      );
      await tester.pump();
      await tester
          .tap(find.byKey(const Key('terminal_reverse_search_accept_ansi_s1')));
      await tester.pump();

      final TextField tf = tester.widget<TextField>(input);
      expect(tf.controller?.text, equals('alpha_val = 21 * 2'));

      await pumpRealFfi();
      await tester.pumpWidget(const SizedBox.shrink());
      await pumpRealFfi();
    },
  );

  testWidgets(
    'Mounted UserTerminalPane drives real libflm_ffi across IPython REPL, '
    'Sandboxed Shell non-zero exit + sliced diagnostic chip, CWD update, and live Rust Tab completion',
    (WidgetTester tester) async {
      DiagnosticSlice? clickedDiag;
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 960,
                height: 720,
                child: UserTerminalPane(
                  sessionId: 'real_ui_1',
                  cwd: wsRoot,
                  initialEngine: TerminalEngineKind.montyRepl,
                  onDiagnosticTap: (DiagnosticSlice s, StudioTab _) =>
                      clickedDiag = s,
                ),
              ),
            ),
          ),
        ),
      );
      Future<void> pumpRealFfi([int rounds = 5]) async {
        for (int i = 0; i < rounds; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 50)),
          );
          await tester.pump();
        }
      }

      Future<void> pumpUntil(
        bool Function() predicate, {
        int maxRounds = 60,
      }) async {
        for (int i = 0; i < maxRounds; i++) {
          if (predicate()) return;
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 50)),
          );
          await tester.pump();
        }
      }

      List<String> renderedTexts() => tester
          .widgetList<Text>(find.byType(Text))
          .map((Text w) => w.data ?? w.textSpan?.toPlainText() ?? '')
          .toList();

      await pumpRealFfi();

      final Finder input = find.byKey(const Key('terminal_input_real_ui_1'));
      final Finder submit =
          find.byKey(const Key('terminal_submit_button_real_ui_1'));

      // 1. Submit IPython list comprehension -> real MontyReplEngine computes Out[1].
      await tester.enterText(
          input, 'ui_squares = [n**2 for n in range(4)]\nui_squares');
      await tester.tap(submit);
      await pumpUntil(
        () => renderedTexts()
            .any((String s) => s.contains('Out[1]: [0, 1, 4, 9]')),
      );
      final List<String> allRenderedTexts = renderedTexts();
      expect(
        allRenderedTexts.any((String s) => s.contains('Out[1]: [0, 1, 4, 9]')),
        isTrue,
        reason: 'actual Text widgets: $allRenderedTexts',
      );
      expect(find.byType(SelectionArea), findsWidgets);

      // 2. Submit `sum(_)` -> real MontyReplEngine binds `_` and returns Out[2]: 14.
      await tester.enterText(input, 'sum(_)');
      await tester.tap(submit);
      await pumpUntil(
        () => renderedTexts().any((String s) => s.contains('Out[2]: 14')),
      );
      final List<String> afterSum = renderedTexts();
      expect(
        afterSum.any((String s) => s.contains('Out[2]: 14')),
        isTrue,
        reason: 'actual Text widgets after sum(_): $afterSum',
      );

      // 3. Type `ui_sq` -> async Rust FFI completion proposes `ui_squares` and Tab accepts it.
      await tester.enterText(input, 'ui_sq');
      await pumpRealFfi();
      await tester.tap(find.byKey(const Key('terminal_tab_key_real_ui_1')));
      await tester.pump();
      final TextField tfAfterTab = tester.widget<TextField>(input);
      expect(tfAfterTab.controller?.text, equals('ui_squares'));

      // 4. Switch engine dropdown to Sandboxed Shell and submit a failing compiler error command.
      await tester
          .tap(find.byKey(const Key('terminal_engine_selector_real_ui_1')));
      await tester.pumpAndSettle();
      await tester
          .tap(find.byKey(const Key('terminal_engine_option_sandboxed_shell')));
      await pumpRealFfi();

      await tester.enterText(
        input,
        'printf "error[E0425]: unresolved\\n --> src/ui_test.rs:77:3\\n" >&2; exit 17',
      );
      await tester.tap(submit);
      final Finder chipFinder = find.text('src/ui_test.rs:77:3');
      await pumpUntil(() => chipFinder.evaluate().isNotEmpty);

      // Failed badge `exit 17` and clickable Rust-sliced diagnostic chip `src/ui_test.rs:77:3` appear!
      expect(find.textContaining('17'), findsWidgets);
      expect(chipFinder, findsOneWidget);
      await tester.ensureVisible(chipFinder);
      await tester.tap(chipFinder);
      await tester.pump();
      expect(clickedDiag?.filePath, equals('src/ui_test.rs'));
      expect(clickedDiag?.line, equals(77));
      expect(clickedDiag?.column, equals(3));

      // Cleanly unmount so dispose() calls terminalClose before teardown.
      await tester.pumpWidget(const SizedBox.shrink());
      await pumpRealFfi();
    },
  );

  testWidgets(
    'Mounted UserTerminalPane Live VT100 mode drives real /usr/bin/vim alternate screen '
    'and interactive python3 input() via compiled libflm_ffi without mobile overflow',
    (WidgetTester tester) async {
      Future<void> pumpVt100([int rounds = 6]) async {
        for (int i = 0; i < rounds; i++) {
          await tester.runAsync(
            () => Future<void>.delayed(const Duration(milliseconds: 45)),
          );
          await tester.pump();
        }
      }

      // 1. Mount UserTerminalPane in Live VT100 mode running real `/usr/bin/vim` on 360dp @ 1.5x first to prove zero overflow,
      //    then edit and save a real file on disk!
      final String vimFile = '$wsRoot/flutter_vt100_vim.txt';
      final GlobalKey<TerminalVt100ViewState> vimKey =
          GlobalKey<TerminalVt100ViewState>();

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: MediaQuery(
              data: const MediaQueryData(
                size: Size(360, 780),
                textScaler: TextScaler.linear(1.5),
              ),
              child: Scaffold(
                body: SizedBox(
                  width: 360,
                  height: 780,
                  child: UserTerminalPane(
                    sessionId: 'vt100_vim_1',
                    cwd: wsRoot,
                    initialEngine: TerminalEngineKind.ptyHost,
                    initialLiveVt100: true,
                    initialVt100Program: '/usr/bin/vim',
                    initialVt100Args: <String>[
                      '-u',
                      'NONE',
                      '-i',
                      'NONE',
                      '-N',
                      '-n',
                      vimFile,
                    ],
                    vt100PollInterval: Duration.zero,
                    vt100ViewKey: vimKey,
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      for (int attempt = 0; attempt < 25; attempt++) {
        await pumpVt100(2);
        await tester.runAsync(() async => vimKey.currentState?.pollNow());
        await tester.pump();
        if (vimKey.currentState?.currentFrame?.alternateScreen == true) {
          break;
        }
      }
      expect(tester.takeException(), isNull);

      expect(
        find.byKey(const Key('terminal_vt100_alt_screen_badge_vt100_vim_1')),
        findsOneWidget,
      );
      expect(vimKey.currentState?.currentFrame?.alternateScreen, isTrue);

      await tester.runAsync(
        () async => vimKey.currentState?.sendRaw('iFlutter VT100 Vim OK!'),
      );
      for (int attempt = 0; attempt < 20; attempt++) {
        await pumpVt100(2);
        await tester.runAsync(() async => vimKey.currentState?.pollNow());
        await tester.pump();
        if ((vimKey.currentState?.currentFrame?.plainText() ?? '')
            .contains('Flutter VT100 Vim OK!')) {
          break;
        }
      }
      expect(
        vimKey.currentState?.currentFrame?.plainText(),
        contains('Flutter VT100 Vim OK!'),
      );

      // Tap the touch `Esc` key widget, wait for Vim to leave Insert mode, then send `:wq\r`.
      final Finder escKey =
          find.byKey(const Key('terminal_vt100_key_esc_vt100_vim_1'));
      await tester.ensureVisible(escKey);
      await tester.tap(escKey);
      for (int attempt = 0; attempt < 30; attempt++) {
        await pumpVt100(2);
        await tester.runAsync(() async => vimKey.currentState?.pollNow());
        await tester.pump();
        final String frameText =
            vimKey.currentState?.currentFrame?.plainText() ?? '';
        if (!frameText.contains('-- INSERT --')) {
          break;
        }
      }
      await tester.runAsync(
        () async => vimKey.currentState?.sendRaw(':wq\r'),
      );
      for (int attempt = 0; attempt < 60; attempt++) {
        await pumpVt100(2);
        await tester.runAsync(() async => vimKey.currentState?.pollNow());
        await tester.pump();
        if (vimKey.currentState?.currentFrame?.processAlive == false) {
          break;
        }
      }
      expect(
        vimKey.currentState?.currentFrame?.processAlive,
        isFalse,
        reason:
            'vim did not exit after Esc + :wq; frame:\n${vimKey.currentState?.currentFrame?.plainText()}',
      );
      expect(vimKey.currentState?.currentFrame?.exitCode, equals(0));
      expect(File(vimFile).existsSync(), isTrue);
      expect(
          File(vimFile).readAsStringSync(), equals('Flutter VT100 Vim OK!\n'));

      // 2. Mount UserTerminalPane driving real interactive `/usr/bin/python3` mid-command `input()`.
      final GlobalKey<TerminalVt100ViewState> pyKey =
          GlobalKey<TerminalVt100ViewState>();
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 900,
                height: 640,
                child: UserTerminalPane(
                  sessionId: 'vt100_py_1',
                  cwd: wsRoot,
                  initialEngine: TerminalEngineKind.ptyHost,
                  initialLiveVt100: true,
                  initialVt100Program: '/usr/bin/python3',
                  initialVt100Args: const <String>[
                    '-u',
                    '-c',
                    "name = input('AskName> '); print('Answer=' + name)",
                  ],
                  vt100PollInterval: Duration.zero,
                  vt100ViewKey: pyKey,
                ),
              ),
            ),
          ),
        ),
      );
      for (int attempt = 0; attempt < 25; attempt++) {
        await pumpVt100(2);
        await tester.runAsync(() async => pyKey.currentState?.pollNow());
        await tester.pump();
        if ((pyKey.currentState?.currentFrame?.plainText() ?? '')
            .contains('AskName>')) {
          break;
        }
      }
      expect(
        pyKey.currentState?.currentFrame?.plainText(),
        contains('AskName>'),
      );
      await tester.runAsync(
        () async => pyKey.currentState?.sendRaw('dominik_tui\r'),
      );
      for (int attempt = 0; attempt < 25; attempt++) {
        await pumpVt100(2);
        await tester.runAsync(() async => pyKey.currentState?.pollNow());
        await tester.pump();
        if (pyKey.currentState?.currentFrame?.processAlive == false) {
          break;
        }
      }
      expect(
        pyKey.currentState?.currentFrame?.plainText(),
        contains('Answer=dominik_tui'),
      );

      // Toggle header button back to Command Blocks and back to Live VT100!
      await tester.tap(
        find.byKey(const Key('terminal_vt100_toggle_vt100_py_1')),
      );
      await pumpVt100(3);
      expect(
          find.byKey(const Key('terminal_input_vt100_py_1')), findsOneWidget);

      await tester.pumpWidget(const SizedBox.shrink());
      await pumpVt100(3);
    },
    skip: Platform.isWindows,
  );
}
