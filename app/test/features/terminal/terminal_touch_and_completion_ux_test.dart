import 'package:ferrislm_app/src/core/constants/terminal_constants.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_completion_helper.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_local_syntax_highlighter.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_rust_terminal_ffi.dart';

Future<void> _pumpTerminalPane(
  WidgetTester tester, {
  String sessionId = 'touch_ux',
  TerminalEngineKind engine = TerminalEngineKind.montyRepl,
  Size size = const Size(900, 700),
  FakeViewPadding viewInsets = FakeViewPadding.zero,
  TargetPlatform platform = TargetPlatform.linux,
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  tester.view.viewInsets = viewInsets;
  addTearDown(() {
    tester.view.resetPhysicalSize();
    tester.view.resetDevicePixelRatio();
    tester.view.resetViewInsets();
  });
  await tester.pumpWidget(
    ProviderScope(
      child: MaterialApp(
        theme: ThemeData(platform: platform),
        home: Scaffold(
          body: UserTerminalPane(
            key: ValueKey<String>(sessionId),
            sessionId: sessionId,
            cwd: '/workspace',
            initialEngine: engine,
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() async {
    await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    TerminalFrbBindings.active = null;
  });

  group('Ghost-text suffix helper & swipe threshold', () {
    test('computes single-line suffix at EOL and handles UTF-8 emoji offsets',
        () {
      const TerminalCompletionSnapshot pySnap = TerminalCompletionSnapshot(
        replaceStartByte: 4,
        replaceEndByte: 7,
        commonPrefix: 'print()',
        candidates: <TerminalCompletionCandidate>[
          TerminalCompletionCandidate(
            insertText: 'print()',
            displayLabel: 'print()',
            kind: TerminalCompletionKind.builtin,
            kindBadge: 'fn',
            detail: 'Print objects to stdout',
          ),
          TerminalCompletionCandidate(
            insertText: 'printf()',
            displayLabel: 'printf()',
            kind: TerminalCompletionKind.builtin,
            kindBadge: 'fn',
            detail: 'Formatted print',
          ),
        ],
      );
      expect(
        TerminalInputAssistHelper.computeGhostSuffix(
          'x = pri',
          const TextSelection.collapsed(offset: 7),
          pySnap,
          0,
        ),
        equals('nt()'),
      );
      expect(
        TerminalInputAssistHelper.computeGhostSuffix(
          'x = pri',
          const TextSelection.collapsed(offset: 7),
          pySnap,
          1,
        ),
        equals('ntf()'),
      );
      // Mid-text caret, non-collapsed selection, and multiline suppress ghost text.
      expect(
        TerminalInputAssistHelper.computeGhostSuffix(
          'x = pri',
          const TextSelection.collapsed(offset: 5),
          pySnap,
          0,
        ),
        isNull,
      );
      expect(
        TerminalInputAssistHelper.computeGhostSuffix(
          'x = pri',
          const TextSelection(baseOffset: 4, extentOffset: 7),
          pySnap,
          0,
        ),
        isNull,
      );
      expect(
        TerminalInputAssistHelper.computeGhostSuffix(
          'a = 1\npri',
          const TextSelection.collapsed(offset: 9),
          pySnap,
          0,
        ),
        isNull,
      );

      // 4-byte emoji UTF-8 byte offset (`msg = "🚀"; my_v` -> bytes 14..18).
      const String emojiLine = 'msg = "🚀"; my_v';
      const TerminalCompletionSnapshot emojiSnap = TerminalCompletionSnapshot(
        replaceStartByte: 14,
        replaceEndByte: 18,
        commonPrefix: 'my_var',
        candidates: <TerminalCompletionCandidate>[
          TerminalCompletionCandidate(
            insertText: 'my_var',
            displayLabel: 'my_var',
            kind: TerminalCompletionKind.variable,
            kindBadge: 'var',
            detail: '42',
          ),
        ],
      );
      expect(
        TerminalInputAssistHelper.computeGhostSuffix(
          emojiLine,
          TextSelection.collapsed(offset: emojiLine.length),
          emojiSnap,
          0,
        ),
        equals('ar'),
      );
    });

    test('evaluates swipe-right distance and velocity thresholds', () {
      expect(
        TerminalInputAssistHelper.isSwipeRightAccept(
          dragDeltaX: 31.9,
          primaryVelocity: 100.0,
        ),
        isFalse,
      );
      expect(
        TerminalInputAssistHelper.isSwipeRightAccept(
          dragDeltaX: 32.0,
          primaryVelocity: 0.0,
        ),
        isTrue,
      );
      expect(
        TerminalInputAssistHelper.isSwipeRightAccept(
          dragDeltaX: 8.0,
          primaryVelocity: 280.0,
        ),
        isTrue,
      );
    });
  });

  group('TerminalSmartInputFormatter', () {
    const TerminalSmartInputFormatter pyFmt =
        TerminalSmartInputFormatter(isPython: true);

    test(
        'auto-closes delimiter pairs, skips closing char, and removes empty pairs on Backspace',
        () {
      final TextEditingValue opened = pyFmt.formatEditUpdate(
        const TextEditingValue(
          text: 'print',
          selection: TextSelection.collapsed(offset: 5),
        ),
        const TextEditingValue(
          text: 'print(',
          selection: TextSelection.collapsed(offset: 6),
        ),
      );
      expect(opened.text, equals('print()'));
      expect(
          opened.selection, equals(const TextSelection.collapsed(offset: 6)));

      // Typing closing ')' skips over the existing ')'.
      final TextEditingValue skipped = pyFmt.formatEditUpdate(
        opened,
        const TextEditingValue(
          text: 'print())',
          selection: TextSelection.collapsed(offset: 7),
        ),
      );
      expect(skipped.text, equals('print()'));
      expect(
        skipped.selection,
        equals(const TextSelection.collapsed(offset: 7)),
      );

      // Backspace on empty pair '(|)' removes both delimiters.
      final TextEditingValue removed = pyFmt.formatEditUpdate(
        opened,
        const TextEditingValue(
          text: 'print)',
          selection: TextSelection.collapsed(offset: 5),
        ),
      );
      expect(removed.text, equals('print'));
      expect(
        removed.selection,
        equals(const TextSelection.collapsed(offset: 5)),
      );

      // Python f-string prefix `f"` auto-closes cleanly.
      final TextEditingValue fString = pyFmt.formatEditUpdate(
        const TextEditingValue(
          text: 'f',
          selection: TextSelection.collapsed(offset: 1),
        ),
        const TextEditingValue(
          text: 'f"',
          selection: TextSelection.collapsed(offset: 2),
        ),
      );
      expect(fString.text, equals('f""'));
      expect(
        fString.selection,
        equals(const TextSelection.collapsed(offset: 2)),
      );
    });

    test(
        'respects Python comments, strings, multi-char pastes, and IME composing',
        () {
      // Inside a comment: do not auto-close '('.
      final TextEditingValue inComment = pyFmt.formatEditUpdate(
        const TextEditingValue(
          text: '# note ',
          selection: TextSelection.collapsed(offset: 7),
        ),
        const TextEditingValue(
          text: '# note (',
          selection: TextSelection.collapsed(offset: 8),
        ),
      );
      expect(inComment.text, equals('# note ('));

      // Inside a string: do not auto-close '('.
      final TextEditingValue inString = pyFmt.formatEditUpdate(
        const TextEditingValue(
          text: 's = "hi ',
          selection: TextSelection.collapsed(offset: 8),
        ),
        const TextEditingValue(
          text: 's = "hi (',
          selection: TextSelection.collapsed(offset: 9),
        ),
      );
      expect(inString.text, equals('s = "hi ('));

      // Multi-char paste passes through unchanged.
      const TextEditingValue pasted = TextEditingValue(
        text: 'for x in (1, 2',
        selection: TextSelection.collapsed(offset: 14),
      );
      expect(
        pyFmt.formatEditUpdate(TextEditingValue.empty, pasted),
        equals(pasted),
      );

      // Active IME composing range passes through unchanged.
      const TextEditingValue composing = TextEditingValue(
        text: '(',
        selection: TextSelection.collapsed(offset: 1),
        composing: TextRange(start: 0, end: 1),
      );
      expect(
        pyFmt.formatEditUpdate(TextEditingValue.empty, composing),
        equals(composing),
      );
    });
  });

  group('Local Python & Shell fallback hints when Rust FFI is uninitialized',
      () {
    test(
        'provides Python builtins/keywords/magics and shell commands with detail hints',
        () {
      TerminalFrbBindings.active = null;
      final TextEditingController ctrl = TextEditingController(text: 'pri');
      addTearDown(ctrl.dispose);

      final TerminalCompletionSnapshot pyBuiltin =
          TerminalCompletionHelper.computeStructuredSnapshot(
        controller: ctrl,
        activeEngine: TerminalEngineKind.montyRepl,
      );
      expect(pyBuiltin.candidates.first.insertText, equals('print()'));
      expect(pyBuiltin.candidates.first.kindBadge, equals('fn'));
      expect(pyBuiltin.candidates.first.detail, isNotEmpty);

      ctrl.text = 'async d';
      ctrl.selection = TextSelection.collapsed(offset: ctrl.text.length);
      final TerminalCompletionSnapshot pyAsync =
          TerminalCompletionHelper.computeStructuredSnapshot(
        controller: ctrl,
        activeEngine: TerminalEngineKind.montyRepl,
      );
      expect(pyAsync.candidates.first.insertText, equals('async def '));
      expect(pyAsync.candidates.first.kindBadge, equals('kw'));

      ctrl.text = '%ti';
      ctrl.selection = TextSelection.collapsed(offset: ctrl.text.length);
      final TerminalCompletionSnapshot pyMagic =
          TerminalCompletionHelper.computeStructuredSnapshot(
        controller: ctrl,
        activeEngine: TerminalEngineKind.montyRepl,
      );
      expect(pyMagic.candidates.first.insertText, equals('%timeit'));
      expect(pyMagic.candidates.first.kindBadge, equals('magic'));

      ctrl.text = 'pyt';
      ctrl.selection = TextSelection.collapsed(offset: ctrl.text.length);
      final TerminalCompletionSnapshot shellCmds =
          TerminalCompletionHelper.computeStructuredSnapshot(
        controller: ctrl,
        activeEngine: TerminalEngineKind.sandboxedShell,
      );
      expect(
        shellCmds.candidates
            .map((TerminalCompletionCandidate c) => c.insertText),
        containsAll(<String>['python3', 'pytest']),
      );
      expect(shellCmds.candidates.first.kindBadge, equals('cmd'));
      expect(shellCmds.candidates.first.detail, isNotEmpty);
    });
  });

  group('Inline ghost text, swipe-right, keyboard Tab/ArrowRight & popup UX',
      () {
    testWidgets(
      'renders inline ghost suffix without mutating controller.text and accepts via swipe-right on input bar and popup row',
      (WidgetTester tester) async {
        TerminalFrbBindings.active = null;
        await _pumpTerminalPane(
          tester,
          sessionId: 'swipe_s1',
          engine: TerminalEngineKind.montyRepl,
          size: const Size(420, 760),
          platform: TargetPlatform.android,
        );

        final Finder inputFinder =
            find.byKey(const Key('terminal_input_swipe_s1'));
        final TextEditingController ctrl =
            tester.widget<TextField>(inputFinder).controller!;

        await tester.enterText(inputFinder, 'pri');
        await tester.pumpAndSettle();

        // Ghost suffix renders inline while controller.text stays untouched.
        expect(ctrl.text, equals('pri'));
        final Finder ghostFinder =
            find.byKey(TerminalConstants.ghostTextOverlayKey('swipe_s1'));
        expect(ghostFinder, findsOneWidget);
        expect(tester.widget<Text>(ghostFinder).data, equals('nt()'));
        expect(
          find.byKey(TerminalConstants.ghostTextCueKey('swipe_s1')),
          findsOneWidget,
        );
        expect(
          find.descendant(
            of: find.byKey(TerminalConstants.ghostTextCueKey('swipe_s1')),
            matching: find.text(TerminalConstants.ghostCueSwipeLabel),
          ),
          findsOneWidget,
        );
        expect(TerminalConstants.ghostCueSwipeLabel, equals('→'));

        // Compact headerless popover shows 14px SVG kind icon (with tooltip) + detail,
        // without the chunky 'fn' text pill or tutorial header banner.
        final Finder popupFinder =
            find.byKey(TerminalConstants.completionPopupKey('swipe_s1'));
        expect(popupFinder, findsOneWidget);
        expect(
          find.descendant(
            of: popupFinder,
            matching: find.byType(OnboardingSvgIcon),
          ),
          findsWidgets,
        );
        expect(
          find.descendant(of: popupFinder, matching: find.byTooltip('fn')),
          findsOneWidget,
        );
        expect(
          find.descendant(of: popupFinder, matching: find.text('fn')),
          findsNothing,
        );
        expect(
          find.descendant(
            of: popupFinder,
            matching: find.text('Print objects to stdout'),
          ),
          findsOneWidget,
        );
        expect(find.textContaining('Python Completions'), findsNothing);
        expect(find.textContaining('Swipe →'), findsNothing);

        // Duplicate candidate chips are omitted from TerminalAutocompleteStrip while popup is open.
        final Finder stripFinder =
            find.byKey(const Key('terminal_autocomplete_strip_swipe_s1'));
        expect(
          find.descendant(of: stripFinder, matching: find.text('print()')),
          findsNothing,
        );

        // Small horizontal drag (< 32px) does NOT accept completion.
        await tester.drag(inputFinder, const Offset(16, 0));
        await tester.pumpAndSettle();
        expect(ctrl.text, equals('pri'));

        // Swipe right across TerminalInputBar (>= 32px) accepts `print()`.
        await tester.drag(inputFinder, const Offset(80, 0));
        await tester.pumpAndSettle();
        expect(ctrl.text, equals('print()'));

        // Swipe right across a specific TerminalCompletionPopup row accepts that row.
        await tester.enterText(inputFinder, '%');
        await tester.pumpAndSettle();
        final Finder secondRow =
            find.byKey(TerminalConstants.completionPopupRowKey('swipe_s1', 1));
        expect(secondRow, findsOneWidget);
        await tester.drag(secondRow, const Offset(80, 0));
        await tester.pumpAndSettle();
        expect(ctrl.text, equals('%who'));
      },
    );

    testWidgets(
      'ArrowRight accepts ghost suffix only at EOL (mid-text moves caret), Tab accepts cycled candidate, and Escape dismisses popup',
      (WidgetTester tester) async {
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
          scriptedCompletions: <(String, String), TerminalCompletionSnapshot>{
            ('monty_repl', 'en'): const TerminalCompletionSnapshot(
              replaceStartByte: 0,
              replaceEndByte: 2,
              commonPrefix: 'en',
              candidates: <TerminalCompletionCandidate>[
                TerminalCompletionCandidate(
                  insertText: 'enumerate()',
                  displayLabel: 'enumerate()',
                  kind: TerminalCompletionKind.builtin,
                  kindBadge: 'fn',
                  detail: 'Yield (index, value) pairs',
                ),
                TerminalCompletionCandidate(
                  insertText: 'encode()',
                  displayLabel: 'encode()',
                  kind: TerminalCompletionKind.builtin,
                  kindBadge: 'fn',
                  detail: 'Encode string bytes',
                ),
              ],
            ),
          },
        );
        TerminalFrbBindings.active = fake.toBindings();
        await _pumpTerminalPane(
          tester,
          sessionId: 'kbd_s1',
          engine: TerminalEngineKind.montyRepl,
        );

        final Finder inputFinder =
            find.byKey(const Key('terminal_input_kbd_s1'));
        final TextEditingController ctrl =
            tester.widget<TextField>(inputFinder).controller!;

        await tester.tap(inputFinder);
        await tester.enterText(inputFinder, 'en');
        await tester.pumpAndSettle();

        // Mid-text ArrowRight moves caret from 1 -> 2 without accepting completion.
        ctrl.selection = const TextSelection.collapsed(offset: 1);
        await tester.pump();
        expect(
          find.byKey(TerminalConstants.ghostTextOverlayKey('kbd_s1')),
          findsNothing,
        );
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
        await tester.pump();
        expect(ctrl.text, equals('en'));

        // At EOL (`offset == 2`), ArrowRight accepts active ghost completion.
        ctrl.selection = const TextSelection.collapsed(offset: 2);
        await tester.pump();
        expect(
          find.byKey(TerminalConstants.ghostTextOverlayKey('kbd_s1')),
          findsOneWidget,
        );
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowRight);
        await tester.pumpAndSettle();
        expect(ctrl.text, equals('enumerate()'));

        // Cycle highlighted candidate with Ctrl+N, then Tab accepts the 2nd item (`encode()`).
        await tester.enterText(inputFinder, 'en');
        await tester.pumpAndSettle();
        await tester.sendKeyDownEvent(LogicalKeyboardKey.control);
        await tester.sendKeyEvent(LogicalKeyboardKey.keyN);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.control);
        await tester.pump();
        await tester.sendKeyEvent(LogicalKeyboardKey.tab);
        await tester.pumpAndSettle();
        expect(ctrl.text, equals('encode()'));

        // Escape dismisses popup for the current query; Hints button re-opens it.
        await tester.enterText(inputFinder, 'en');
        await tester.pumpAndSettle();
        final Finder popupFinder =
            find.byKey(TerminalConstants.completionPopupKey('kbd_s1'));
        expect(popupFinder, findsOneWidget);
        await tester.sendKeyEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(popupFinder, findsNothing);

        await tester.tap(
          find.byKey(TerminalConstants.completionPopupToggleKey('kbd_s1')),
        );
        await tester.pumpAndSettle();
        expect(popupFinder, findsOneWidget);
      },
    );

    testWidgets(
      'clamps completion popup rows under simulated landscape soft keyboard viewInsets without overflow',
      (WidgetTester tester) async {
        expect(
          TerminalCompletionPopup.computeMaxVisibleRows(
            viewportHeight: 390,
            keyboardInset: 200,
            candidateCount: 6,
          ),
          equals(1),
        );
        expect(
          TerminalCompletionPopup.computeMaxVisibleRows(
            viewportHeight: 844,
            keyboardInset: 0,
            candidateCount: 6,
          ),
          equals(4),
        );

        TerminalFrbBindings.active = null;
        await _pumpTerminalPane(
          tester,
          sessionId: 'ime_s1',
          engine: TerminalEngineKind.montyRepl,
          size: const Size(740, 390),
          viewInsets: const FakeViewPadding(bottom: 190),
          platform: TargetPlatform.android,
        );

        final Finder inputFinder =
            find.byKey(const Key('terminal_input_ime_s1'));
        await tester.enterText(inputFinder, '%');
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        final Finder popupFinder =
            find.byKey(TerminalConstants.completionPopupKey('ime_s1'));
        expect(popupFinder, findsOneWidget);
        final Size popupSize = tester.getSize(popupFinder);
        // Header (26) + 1 clamped row (30) + bottom pad (4) = 60 px.
        expect(popupSize.height, lessThanOrEqualTo(64.0));
      },
    );

    testWidgets(
      'touch accessory bar inserts/wraps Python pairs, nudges caret across emoji, inserts indented newline, dedents 4 spaces, and has zero overflow at 360 dp',
      (WidgetTester tester) async {
        TerminalFrbBindings.active = null;
        await _pumpTerminalPane(
          tester,
          sessionId: 'acc_py',
          engine: TerminalEngineKind.montyRepl,
          size: const Size(360, 780),
          platform: TargetPlatform.android,
        );
        expect(tester.takeException(), isNull);

        final Finder inputFinder =
            find.byKey(const Key('terminal_input_acc_py'));
        final TextEditingController ctrl =
            tester.widget<TextField>(inputFinder).controller!;

        // 1. Tapping `()` with empty selection places caret strictly inside `(|)`.
        final Finder parensKey =
            find.byKey(TerminalConstants.symbolKey('acc_py', 'parens'));
        await tester.ensureVisible(parensKey);
        await tester.tap(parensKey);
        await tester.pump();
        expect(ctrl.text, equals('()'));
        expect(
            ctrl.selection, equals(const TextSelection.collapsed(offset: 1)));

        // 2. Tapping `()` with selected text wraps selection: `items` -> `(items)`.
        ctrl.value = const TextEditingValue(
          text: 'items',
          selection: TextSelection(baseOffset: 0, extentOffset: 5),
        );
        await tester.pump();
        await tester.tap(parensKey);
        await tester.pump();
        expect(ctrl.text, equals('(items)'));
        expect(
          ctrl.selection,
          equals(const TextSelection(baseOffset: 1, extentOffset: 6)),
        );

        // 3. `←` / `→` nudges caret by 1 Unicode scalar across 4-byte emoji `🚀`.
        ctrl.value = const TextEditingValue(
          text: 'a🚀b',
          selection: TextSelection.collapsed(offset: 4),
        );
        await tester.pump();
        final Finder leftKey =
            find.byKey(TerminalConstants.caretLeftKey('acc_py'));
        final Finder rightKey =
            find.byKey(TerminalConstants.caretRightKey('acc_py'));
        await tester.ensureVisible(leftKey);
        await tester.tap(leftKey); // 4 -> 3 (right after 🚀)
        await tester
            .tap(leftKey); // 3 -> 1 (right before 🚀, skipping low surrogate)
        await tester.pump();
        expect(
            ctrl.selection, equals(const TextSelection.collapsed(offset: 1)));
        await tester.ensureVisible(rightKey);
        await tester.tap(rightKey); // 1 -> 3 (across 🚀)
        await tester.pump();
        expect(
            ctrl.selection, equals(const TextSelection.collapsed(offset: 3)));

        // 4. `↵` inserts newline + 4-space auto-indent after `:`.
        ctrl.value = const TextEditingValue(
          text: 'def run():',
          selection: TextSelection.collapsed(offset: 10),
        );
        await tester.pump();
        final Finder newlineKey =
            find.byKey(TerminalConstants.newlineKey('acc_py'));
        await tester.ensureVisible(newlineKey);
        await tester.tap(newlineKey);
        await tester.pump();
        expect(ctrl.text, equals('def run():\n    '));

        // 5. `⇤` dedents 4 spaces on the current line.
        final Finder dedentKey =
            find.byKey(TerminalConstants.dedentKey('acc_py'));
        await tester.ensureVisible(dedentKey);
        await tester.tap(dedentKey);
        await tester.pump();
        expect(ctrl.text, equals('def run():\n'));

        // 6. Popup open at 360 dp renders cleanly with zero RenderFlex overflow.
        await tester.enterText(inputFinder, 'pri');
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);

        // 7. Verify Shell engine renders shell symbols (`|`, `&&`) and hides Python `⇤`.
        await _pumpTerminalPane(
          tester,
          sessionId: 'acc_sh',
          engine: TerminalEngineKind.sandboxedShell,
          size: const Size(360, 780),
          platform: TargetPlatform.android,
        );
        expect(
          find.byKey(TerminalConstants.symbolKey('acc_sh', 'pipe')),
          findsOneWidget,
        );
        expect(
          find.byKey(TerminalConstants.symbolKey('acc_sh', 'and')),
          findsOneWidget,
        );
        expect(
          find.byKey(TerminalConstants.dedentKey('acc_sh')),
          findsNothing,
        );
        expect(tester.takeException(), isNull);
      },
    );
  });

  group('TerminalSyntaxTextEditingController local highlighter, brackets & IME',
      () {
    testWidgets(
      'highlights Python/Shell fallback tokens, matching brackets, and IME composing underline with exact 1:1 UTF-16 length',
      (WidgetTester tester) async {
        TerminalFrbBindings.active = null;
        const String pyCode = 'def f(x): return len("hi") # ok';
        final TerminalSyntaxTextEditingController pyCtrl =
            TerminalSyntaxTextEditingController(
          text: pyCode,
          engineKind: TerminalEngineKind.montyRepl,
        );
        addTearDown(pyCtrl.dispose);
        // Place caret immediately after opening '(' at index 5 -> matches ')' at index 7.
        pyCtrl.value = const TextEditingValue(
          text: pyCode,
          selection: TextSelection.collapsed(offset: 6),
          composing: TextRange(start: 10, end: 16), // 'return'
        );

        const String shCode = 'python3 -m pytest "tests/" | rg "\$HOME" # run';
        final TerminalSyntaxTextEditingController shCtrl =
            TerminalSyntaxTextEditingController(
          text: shCode,
          engineKind: TerminalEngineKind.sandboxedShell,
        );
        addTearDown(shCtrl.dispose);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext context) {
                  final TextSpan pySpan = pyCtrl.buildTextSpan(
                    context: context,
                    style: const TextStyle(fontSize: 13),
                    withComposing: true,
                  );
                  expect(pySpan.toPlainText(), equals(pyCode));
                  expect(pySpan.toPlainText().length, equals(pyCode.length));
                  final List<TextSpan> pyChildren =
                      pySpan.children!.whereType<TextSpan>().toList();
                  expect(
                    pyChildren.any(
                      (TextSpan s) =>
                          s.text == 'def' &&
                          s.style?.color == TerminalConstants.syntaxKeyword,
                    ),
                    isTrue,
                  );
                  expect(
                    pyChildren.any(
                      (TextSpan s) =>
                          s.text == 'len' &&
                          s.style?.color == TerminalConstants.syntaxBuiltin,
                    ),
                    isTrue,
                  );
                  // Matching bracket pair '(' and ')' carry bracketMatchBackground.
                  expect(
                    pyChildren
                        .where(
                          (TextSpan s) =>
                              (s.text == '(' || s.text == ')') &&
                              s.style?.backgroundColor ==
                                  TerminalConstants.bracketMatchBackground,
                        )
                        .length,
                    equals(2),
                  );
                  // IME composing range preserves underline.
                  expect(
                    pyChildren.any(
                      (TextSpan s) =>
                          s.text == 'return' &&
                          s.style?.decoration == TextDecoration.underline,
                    ),
                    isTrue,
                  );

                  final TextSpan shSpan = shCtrl.buildTextSpan(
                    context: context,
                    style: const TextStyle(fontSize: 13),
                    withComposing: false,
                  );
                  expect(shSpan.toPlainText(), equals(shCode));
                  final List<TextSpan> shChildren =
                      shSpan.children!.whereType<TextSpan>().toList();
                  expect(
                    shChildren.any(
                      (TextSpan s) =>
                          s.text == 'python3' &&
                          s.style?.color == TerminalConstants.syntaxBuiltin,
                    ),
                    isTrue,
                  );
                  expect(
                    shChildren.any(
                      (TextSpan s) =>
                          s.text == '-m' &&
                          s.style?.color == TerminalConstants.syntaxMagic,
                    ),
                    isTrue,
                  );
                  return RichText(text: pySpan);
                },
              ),
            ),
          ),
        );

        // Brackets inside strings and comments are ignored by matcher.
        expect(
          TerminalLocalSyntaxHighlighter.findMatchingBracketPair(
            's = "("',
            6,
            isPython: true,
          ),
          isNull,
        );
        expect(
          TerminalLocalSyntaxHighlighter.findMatchingBracketPair(
            'x = (1 + [2])',
            13,
            isPython: true,
          ),
          equals((4, 12)),
        );
      },
    );

    testWidgets(
      'auto-dismisses popup on swipe-right accept and exact single-match tokens, and uses clean async detail copy',
      (WidgetTester tester) async {
        final TextEditingController probeCtrl =
            TextEditingController(text: 'pri');
        addTearDown(probeCtrl.dispose);
        final TerminalCompletionSnapshot asyncShellSnap =
            TerminalCompletionHelper.resolveEffectiveSnapshot(
          controller: probeCtrl,
          activeEngine: TerminalEngineKind.sandboxedShell,
          sessionId: null,
          commandHistory: const <String>[],
          asyncRustSuggestions: const <String>['printenv'],
          asyncSuggestionInput: 'pri',
        );
        expect(
            asyncShellSnap.candidates.single.detail, equals('Shell command'));
        expect(
          asyncShellSnap.candidates.single.detail.toLowerCase(),
          isNot(contains('rust')),
        );
        final TerminalCompletionSnapshot asyncPySnap =
            TerminalCompletionHelper.resolveEffectiveSnapshot(
          controller: probeCtrl,
          activeEngine: TerminalEngineKind.montyRepl,
          sessionId: null,
          commandHistory: const <String>[],
          asyncRustSuggestions: const <String>['print'],
          asyncSuggestionInput: 'pri',
        );
        expect(asyncPySnap.candidates.single.detail, equals('Python symbol'));

        final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
          scriptedCompletions: <(String, String), TerminalCompletionSnapshot>{
            ('sandboxed_shell', 'pri'): const TerminalCompletionSnapshot(
              replaceStartByte: 0,
              replaceEndByte: 3,
              commonPrefix: 'print',
              candidates: <TerminalCompletionCandidate>[
                TerminalCompletionCandidate(
                  insertText: 'printenv',
                  displayLabel: 'printenv',
                  kind: TerminalCompletionKind.applet,
                  kindBadge: 'cmd',
                  detail: 'Print environment variables',
                ),
                TerminalCompletionCandidate(
                  insertText: 'printf',
                  displayLabel: 'printf',
                  kind: TerminalCompletionKind.applet,
                  kindBadge: 'cmd',
                  detail: 'Format and print text',
                ),
              ],
            ),
            ('sandboxed_shell', 'printenv'): const TerminalCompletionSnapshot(
              replaceStartByte: 0,
              replaceEndByte: 8,
              commonPrefix: 'printenv',
              candidates: <TerminalCompletionCandidate>[
                TerminalCompletionCandidate(
                  insertText: 'printenv',
                  displayLabel: 'printenv',
                  kind: TerminalCompletionKind.applet,
                  kindBadge: 'cmd',
                  detail: 'Print environment variables',
                ),
              ],
            ),
          },
        );
        TerminalFrbBindings.active = fake.toBindings();
        await _pumpTerminalPane(
          tester,
          sessionId: 'exact_s1',
          engine: TerminalEngineKind.sandboxedShell,
          platform: TargetPlatform.android,
        );

        final Finder inputFinder =
            find.byKey(const Key('terminal_input_exact_s1'));
        final Finder popupFinder =
            find.byKey(TerminalConstants.completionPopupKey('exact_s1'));

        await tester.tap(inputFinder);
        await tester.enterText(inputFinder, 'pri');
        await tester.pumpAndSettle();
        expect(popupFinder, findsOneWidget);

        // Swipe right accepts `printenv` and immediately dismisses the popup.
        await tester.drag(inputFinder, const Offset(80, 0));
        await tester.pumpAndSettle();
        expect(
          tester.widget<TextField>(inputFinder).controller!.text,
          equals('printenv'),
        );
        expect(popupFinder, findsNothing);

        // Typing an exact completed match directly does not pop open automatically.
        await tester.enterText(inputFinder, '');
        await tester.pumpAndSettle();
        await tester.enterText(inputFinder, 'printenv');
        await tester.pumpAndSettle();
        expect(popupFinder, findsNothing);
      },
    );
  });
}
