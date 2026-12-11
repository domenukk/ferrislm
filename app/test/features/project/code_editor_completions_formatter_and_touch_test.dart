import 'dart:convert';

import 'package:ferrislm_app/src/core/constants/rich_editor_constants.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge_io.dart'
    as markdown_io;
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/rich_editor_widget.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

ProjectFileItem _sampleItem(String name, String content) => ProjectFileItem(
      name: name,
      path: name,
      isDirectory: false,
      sizeBytes: content.length,
      content: content,
    );

List<TextSpan> _flattenSpans(TextSpan root) {
  final List<TextSpan> leaves = <TextSpan>[];
  void walk(InlineSpan span) {
    if (span is TextSpan) {
      if (span.children != null && span.children!.isNotEmpty) {
        for (final InlineSpan child in span.children!) {
          walk(child);
        }
      } else if (span.text != null) {
        leaves.add(span);
      }
    }
  }

  walk(root);
  return leaves;
}

TextSpan? _spanAtOffset(TextSpan root, int targetOffset) {
  int pos = 0;
  for (final TextSpan leaf in _flattenSpans(root)) {
    final String text = leaf.text ?? '';
    final int end = pos + text.length;
    if (targetOffset >= pos && targetOffset < end) {
      return leaf;
    }
    pos = end;
  }
  return null;
}

Future<void> _pumpEditor(
  WidgetTester tester, {
  required ProjectFileItem item,
  required TextEditingController controller,
  Size surfaceSize = const Size(960, 720),
  bool vimModeEnabled = false,
  ThemeData? theme,
  double? width,
  double? height,
}) async {
  tester.view.physicalSize = surfaceSize;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);

  await tester.pumpWidget(
    MaterialApp(
      theme: theme ?? AppTheme.dark(),
      home: Scaffold(
        body: SizedBox(
          width: width ?? surfaceSize.width,
          height: height ?? surfaceSize.height,
          child: FlmRichCodeEditor(
            item: item,
            controller: controller,
            wordWrap: true,
            onWordWrapChanged: (_) {},
            onSave: () {},
            vimModeEnabled: vimModeEnabled,
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  group('Multi-language completions, snippets & in-file symbols', () {
    test('Python returns def snippet, builtins, and live in-file symbols', () {
      const String source = 'xy = 1\ncompute_metrics = 42\ncom';
      final EditorCompletionSnapshot? symSnap = computeEditorCompletions(
        value: TextEditingValue(
          text: source,
          selection: const TextSelection.collapsed(offset: source.length),
        ),
        profile: CodeLanguageProfile.python,
      );
      expect(symSnap, isNotNull);
      expect(symSnap!.prefix, equals('com'));
      expect(
        symSnap.items.any(
          (EditorCompletionItem i) =>
              i.label == 'compute_metrics' &&
              i.kind == EditorCompletionKind.symbol &&
              i.detail == RichEditorConstants.symbolInFileDetail,
        ),
        isTrue,
      );
      // Half-typed token at cursor and <3-char symbols must be excluded.
      expect(
        symSnap.items.any((EditorCompletionItem i) => i.label == 'com'),
        isFalse,
      );
      expect(
        symSnap.items.any((EditorCompletionItem i) => i.label == 'xy'),
        isFalse,
      );

      final EditorCompletionSnapshot? defSnap = computeEditorCompletions(
        value: const TextEditingValue(
          text: 'de',
          selection: TextSelection.collapsed(offset: 2),
        ),
        profile: CodeLanguageProfile.python,
      );
      expect(defSnap, isNotNull);
      expect(defSnap!.items.first.label, equals('def name(args):'));
      expect(defSnap.items.first.kind, equals(EditorCompletionKind.snippet));

      final EditorCompletionSnapshot? printSnap = computeEditorCompletions(
        value: const TextEditingValue(
          text: 'pri',
          selection: TextSelection.collapsed(offset: 3),
        ),
        profile: CodeLanguageProfile.python,
      );
      expect(printSnap, isNotNull);
      final EditorCompletionItem printItem = printSnap!.items.firstWhere(
        (EditorCompletionItem i) => i.label == 'print()',
      );
      final TextEditingValue appliedPrint = applyEditorCompletion(
        const TextEditingValue(
          text: 'pri',
          selection: TextSelection.collapsed(offset: 3),
        ),
        printSnap,
        printItem,
      );
      expect(appliedPrint.text, equals('print()'));
      expect(appliedPrint.selection.baseOffset, equals(6));
    });

    test('supports Rust, Dart, TS/JS, HTML, CSS, Markdown, Shell/TOML/YAML/SQL',
        () {
      final EditorCompletionSnapshot? rustSnap = computeEditorCompletions(
        value: const TextEditingValue(
          text: 'ma',
          selection: TextSelection.collapsed(offset: 2),
        ),
        profile: CodeLanguageProfile.rust,
      );
      expect(
        rustSnap?.items.any((EditorCompletionItem i) => i.label == 'match'),
        isTrue,
      );

      final EditorCompletionSnapshot? rustFn = computeEditorCompletions(
        value: const TextEditingValue(
          text: 'fn',
          selection: TextSelection.collapsed(offset: 2),
        ),
        profile: CodeLanguageProfile.rust,
      );
      expect(rustFn?.items.first.label, equals('fn'));

      final EditorCompletionSnapshot? tsSnap = computeEditorCompletions(
        value: const TextEditingValue(
          text: 'fet',
          selection: TextSelection.collapsed(offset: 3),
        ),
        profile: CodeLanguageProfile.javascript,
      );
      expect(tsSnap?.items.first.label, equals('fetch()'));

      final EditorCompletionSnapshot? htmlBare = computeEditorCompletions(
        value: const TextEditingValue(
          text: 'div',
          selection: TextSelection.collapsed(offset: 3),
        ),
        profile: CodeLanguageProfile.html,
      );
      expect(htmlBare?.items.first.label, equals('<div>'));

      final EditorCompletionSnapshot? htmlTag = computeEditorCompletions(
        value: const TextEditingValue(
          text: '<di',
          selection: TextSelection.collapsed(offset: 3),
        ),
        profile: CodeLanguageProfile.html,
      );
      expect(htmlTag, isNotNull);
      expect(htmlTag!.replaceStart, equals(0));
      final TextEditingValue appliedHtml = applyEditorCompletion(
        const TextEditingValue(
          text: '<di',
          selection: TextSelection.collapsed(offset: 3),
        ),
        htmlTag,
        htmlTag.items.first,
      );
      expect(appliedHtml.text, equals('<div></div>'));
      expect(appliedHtml.selection.baseOffset, equals(5));

      final EditorCompletionSnapshot? mdSnap = computeEditorCompletions(
        value: const TextEditingValue(
          text: '##',
          selection: TextSelection.collapsed(offset: 2),
        ),
        profile: CodeLanguageProfile.markdown,
      );
      expect(mdSnap?.items.first.label, equals('## '));

      final EditorCompletionSnapshot? cssSnap = computeEditorCompletions(
        value: const TextEditingValue(
          text: 'disp',
          selection: TextSelection.collapsed(offset: 4),
        ),
        profile: CodeLanguageProfile.css,
      );
      expect(
        cssSnap?.items.any(
          (EditorCompletionItem i) => i.label == 'display: flex;',
        ),
        isTrue,
      );

      final EditorCompletionSnapshot? sqlSnap = computeEditorCompletions(
        value: const TextEditingValue(
          text: 'sel',
          selection: TextSelection.collapsed(offset: 3),
        ),
        profile: CodeLanguageProfile.sql,
      );
      expect(sqlSnap?.items.first.label, equals('SELECT'));
    });

    test(
      'preserves current line indentation on multi-line snippets and places caret accurately at cursorBackOffset',
      () {
        const String buf = 'def run():\n    tr';
        final TextEditingValue val = TextEditingValue(
          text: buf,
          selection: const TextSelection.collapsed(offset: buf.length),
        );
        final EditorCompletionSnapshot? snap = computeEditorCompletions(
          value: val,
          profile: CodeLanguageProfile.python,
        );
        expect(snap, isNotNull);
        final EditorCompletionItem trySnippet = snap!.items.firstWhere(
          (EditorCompletionItem i) => i.label == 'try/except',
        );
        final TextEditingValue applied =
            applyEditorCompletion(val, snap, trySnippet);
        expect(
          applied.text,
          equals(
            'def run():\n    try:\n        \n    except Exception as err:\n        ',
          ),
        );
        // Caret must sit right after `def run():\n    try:\n        `.
        const String expectedBeforeCaret = 'def run():\n    try:\n        ';
        expect(
          applied.selection.baseOffset,
          equals(expectedBeforeCaret.length),
        );

        final String? ghost = computeEditorGhostSuffix(val, snap, trySnippet);
        expect(ghost, equals('y:'));
      },
    );
  });

  group('CodeEditorFormatter', () {
    test('formats valid JSON and returns error without altering invalid JSON',
        () {
      const String raw = '{"b":1,"a":[true,false]}';
      final EditorFormatResult pretty =
          CodeEditorFormatter.format(raw, CodeLanguageProfile.json);
      expect(pretty.hasError, isFalse);
      expect(pretty.changed, isTrue);
      expect(
        pretty.formatted,
        equals('{\n  "b": 1,\n  "a": [\n    true,\n    false\n  ]\n}\n'),
      );

      final EditorFormatResult idempotent = CodeEditorFormatter.format(
        pretty.formatted,
        CodeLanguageProfile.json,
      );
      expect(idempotent.hasError, isFalse);
      expect(idempotent.changed, isFalse);

      const String broken = '{"b": [1, 2}';
      final EditorFormatResult err =
          CodeEditorFormatter.format(broken, CodeLanguageProfile.json);
      expect(err.hasError, isTrue);
      expect(err.changed, isFalse);
      expect(err.formatted, equals(broken));
      expect(err.errorMessage, contains('Invalid JSON'));
    });

    test(
      'formats brace languages while preserving quotes, comments, and Rust lifetimes',
      () {
        const String messyRust =
            "fn parse<'a>(s: &'a str) {   \n\tlet msg = \"{not_a_block}\";\n// } ignored comment\n/* multi {\n* line }\n*/\nif true {\nreturn;\n} else {\nprintln!(\"{}\", msg);\n}\n\n\n\n}";
        final EditorFormatResult res =
            CodeEditorFormatter.format(messyRust, CodeLanguageProfile.rust);
        expect(res.hasError, isFalse);
        expect(res.changed, isTrue);
        expect(
          res.formatted,
          equals(
            "fn parse<'a>(s: &'a str) {\n"
            '    let msg = "{not_a_block}";\n'
            '    // } ignored comment\n'
            '    /* multi {\n'
            '     * line }\n'
            '     */\n'
            '    if true {\n'
            '        return;\n'
            '    } else {\n'
            '        println!("{}", msg);\n'
            '    }\n'
            '\n'
            '}\n',
          ),
        );

        const String messyTs =
            'function hi() {\nconst t = `keep {\n  raw\n}`;\nreturn t;\n}';
        final EditorFormatResult tsRes = CodeEditorFormatter.format(
          messyTs,
          CodeLanguageProfile.javascript,
        );
        expect(
          tsRes.formatted,
          equals(
            'function hi() {\n  const t = `keep {\n  raw\n}`;\n  return t;\n}\n',
          ),
        );
      },
    );

    test('formats Python tabs->spaces and preserves Markdown 2-space breaks',
        () {
      const String messyPy = 'def f():   \n\treturn 1  \n\n\n\nx = 2';
      final EditorFormatResult pyRes =
          CodeEditorFormatter.format(messyPy, CodeLanguageProfile.python);
      expect(pyRes.formatted, equals('def f():\n    return 1\n\nx = 2\n'));

      const String messyMd = 'Line one  \nLine two   \nLine three \n\n\n\nEnd';
      final EditorFormatResult mdRes =
          CodeEditorFormatter.format(messyMd, CodeLanguageProfile.markdown);
      expect(
        mdRes.formatted,
        equals('Line one  \nLine two  \nLine three\n\nEnd\n'),
      );
    });
  });

  group('Touch Code Accessory Bar', () {
    test('wraps selection, inserts pairs with caret inside, and nudges caret',
        () {
      final EditorTouchSymbol parens =
          editorTouchSymbolsForProfile(CodeLanguageProfile.python).firstWhere(
        (EditorTouchSymbol s) => s.label == '()',
      );

      final TextEditingValue wrapped = applyEditorTouchSymbol(
        const TextEditingValue(
          text: 'print value',
          selection: TextSelection(baseOffset: 6, extentOffset: 11),
        ),
        parens,
      );
      expect(wrapped.text, equals('print (value)'));
      expect(wrapped.selection.baseOffset, equals(13));

      final TextEditingValue paired = applyEditorTouchSymbol(
        const TextEditingValue(
          text: 'print',
          selection: TextSelection.collapsed(offset: 5),
        ),
        parens,
      );
      expect(paired.text, equals('print()'));
      expect(paired.selection.baseOffset, equals(6));

      final EditorTouchSymbol mdLink =
          editorTouchSymbolsForProfile(CodeLanguageProfile.markdown).firstWhere(
        (EditorTouchSymbol s) => s.label == '[]()',
      );
      final TextEditingValue linked = applyEditorTouchSymbol(
        const TextEditingValue(
          text: 'docs',
          selection: TextSelection(baseOffset: 0, extentOffset: 4),
        ),
        mdLink,
      );
      expect(linked.text, equals('[docs]()'));
      expect(linked.selection.baseOffset, equals(7));

      final TextEditingValue left = nudgeEditorCaret(paired, -1);
      expect(left.selection.baseOffset, equals(5));
      final TextEditingValue right = nudgeEditorCaret(left, 1);
      expect(right.selection.baseOffset, equals(6));
    });

    testWidgets('renders with zero overflow at 360 dp phone width',
        (WidgetTester tester) async {
      final SyntaxHighlightingTextEditingController controller =
          SyntaxHighlightingTextEditingController(
        text: 'def alpha():\n    return 1\n',
        filenameOrLang: 'main.py',
      );
      addTearDown(controller.dispose);

      await _pumpEditor(
        tester,
        item: _sampleItem('main.py', controller.text),
        controller: controller,
        surfaceSize: const Size(360, 640),
      );

      // Open Find/Replace bar AND trigger completions via the compact overflow menu at 360 dp.
      await tester.tap(find.byKey(RichEditorConstants.findReplaceToggleKey));
      await tester.pumpAndSettle();
      await tester.tap(find.byKey(RichEditorConstants.moreToolsMenuKey));
      await tester.pumpAndSettle();
      await tester
          .tap(find.byKey(RichEditorConstants.completionTriggerButtonKey));
      await tester.pumpAndSettle();

      expect(find.byKey(RichEditorConstants.touchBarKey), findsOneWidget);
      expect(
          find.byKey(RichEditorConstants.completionPopupKey), findsOneWidget);
      // No duplicate ghost suggestion pill while the completion popup is visible.
      expect(
          find.byKey(RichEditorConstants.touchBarGhostPillKey), findsNothing);
      // Undo & Redo stay in the top toolbar only (no duplicates in touch bar).
      expect(
        find.byKey(RichEditorConstants.touchBarActionKey('undo')),
        findsNothing,
      );
      expect(
        find.byKey(RichEditorConstants.touchBarActionKey('redo')),
        findsNothing,
      );
      expect(tester.takeException(), isNull);

      // Tap () in touch bar to wrap selected text.
      controller.value = const TextEditingValue(
        text: 'value',
        selection: TextSelection(baseOffset: 0, extentOffset: 5),
      );
      await tester.pumpAndSettle();
      await tester
          .tap(find.byKey(RichEditorConstants.touchBarActionKey('parens')));
      await tester.pumpAndSettle();
      expect(controller.text, equals('(value)'));

      // Nudge caret left by 1 char.
      final int before = controller.selection.baseOffset;
      await tester
          .tap(find.byKey(RichEditorConstants.touchBarActionKey('left')));
      await tester.pumpAndSettle();
      expect(controller.selection.baseOffset, equals(before - 1));
    });
  });

  group('Completion popup swipe-right-to-accept, keyboard & IME clamping', () {
    testWidgets(
      'auto-opens on 2+ chars, accepts via swipe right on popup row and touch-bar pill',
      (WidgetTester tester) async {
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: '',
          filenameOrLang: 'script.py',
        );
        addTearDown(controller.dispose);

        await _pumpEditor(
          tester,
          item: _sampleItem('script.py', ''),
          controller: controller,
        );

        await tester.enterText(
          find.byKey(RichEditorConstants.editorFieldKey),
          'de',
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsOneWidget,
        );
        // Touch-bar ghost pill is suppressed while the completion popup fits.
        expect(
          find.byKey(RichEditorConstants.touchBarGhostPillKey),
          findsNothing,
        );
        // Floating popover clamps width on wide panes instead of spanning full width.
        expect(
          tester
              .getSize(find.byKey(RichEditorConstants.completionPopupKey))
              .width,
          lessThanOrEqualTo(RichEditorConstants.completionPopupMaxWidth),
        );

        // Swipe right on popup row 0 (`def name(args):`).
        await tester.drag(
          find.byKey(RichEditorConstants.completionRowKey(0)),
          const Offset(64.0, 0.0),
        );
        await tester.pumpAndSettle();

        expect(controller.text, equals('def name(args):\n    '));
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsNothing,
        );

        // Constrain viewport height so the popup cannot fit, then type `pri`
        // and swipe right on the fallback touch-bar ghost pill (`print()`).
        tester.view.viewInsets = const FakeViewPadding(bottom: 580);
        await tester.pumpAndSettle();
        const String nextBuf = 'def name(args):\n    pri';
        controller.value = const TextEditingValue(
          text: nextBuf,
          selection: TextSelection.collapsed(offset: nextBuf.length),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsNothing,
        );
        expect(
          find.byKey(RichEditorConstants.touchBarGhostPillKey),
          findsOneWidget,
        );

        // A left swipe on the pill must not accept (it belongs to the
        // horizontally scrolling touch bar, not the ghost suggestion).
        await tester.drag(
          find.byKey(RichEditorConstants.touchBarGhostPillKey),
          const Offset(-64.0, 0.0),
        );
        await tester.pumpAndSettle();
        expect(controller.text, equals(nextBuf));

        await tester.drag(
          find.byKey(RichEditorConstants.touchBarGhostPillKey),
          const Offset(64.0, 0.0),
        );
        await tester.pumpAndSettle();

        expect(controller.text, equals('def name(args):\n    print()'));
        expect(controller.selection.baseOffset,
            equals(controller.text.length - 1));
      },
    );

    testWidgets(
      'supports ArrowDown/ArrowUp, Tab, Escape, re-open on prefix change, and Ctrl+Space',
      (WidgetTester tester) async {
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: '',
          filenameOrLang: 'script.py',
        );
        addTearDown(controller.dispose);

        await _pumpEditor(
          tester,
          item: _sampleItem('script.py', ''),
          controller: controller,
        );

        await tester.tap(find.byKey(RichEditorConstants.editorFieldKey));
        await tester.enterText(
          find.byKey(RichEditorConstants.editorFieldKey),
          'de',
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsOneWidget,
        );

        // Escape dismisses popup.
        await tester.sendKeyEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsNothing,
        );

        // Changing prefix (`de` -> `def`) re-opens popup automatically.
        controller.value = const TextEditingValue(
          text: 'def',
          selection: TextSelection.collapsed(offset: 3),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsOneWidget,
        );

        // ArrowDown moves selection from row 0 (`def name(args):`) to row 1 (`def`).
        await tester.sendKeyEvent(LogicalKeyboardKey.arrowDown);
        await tester.pumpAndSettle();

        // Tab accepts selected item (`def `).
        await tester.sendKeyEvent(LogicalKeyboardKey.tab);
        await tester.pumpAndSettle();
        expect(controller.text, equals('def '));
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsNothing,
        );

        // When popup is closed, Tab indents normally.
        await tester.sendKeyEvent(LogicalKeyboardKey.tab);
        await tester.pumpAndSettle();
        expect(controller.text, equals('def     '));

        // Ctrl+Space manually triggers completion popup even on empty prefix.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.space);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pumpAndSettle();
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'clamps completion popup visible rows to 1 under heavy FlutterView IME inset',
      (WidgetTester tester) async {
        expect(
          CodeEditorCompletionPopup.computeClampedRowCount(
            totalItems: 10,
            viewportHeight: 844,
            imeBottomInset: 0,
          ),
          equals(4),
        );
        expect(
          CodeEditorCompletionPopup.computeClampedRowCount(
            totalItems: 10,
            viewportHeight: 620,
            imeBottomInset: 480,
          ),
          equals(1),
        );

        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: '',
          filenameOrLang: 'script.py',
        );
        addTearDown(controller.dispose);

        await _pumpEditor(
          tester,
          item: _sampleItem('script.py', ''),
          controller: controller,
          surfaceSize: const Size(390, 620),
        );
        tester.view.viewInsets = const FakeViewPadding(bottom: 380);
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(RichEditorConstants.moreToolsMenuKey));
        await tester.pumpAndSettle();
        await tester
            .tap(find.byKey(RichEditorConstants.completionTriggerButtonKey));
        await tester.pumpAndSettle();

        final Size popupSize =
            tester.getSize(find.byKey(RichEditorConstants.completionPopupKey));
        expect(
          popupSize.height,
          closeTo(RichEditorConstants.completionRowHeight, 0.5),
        );
        expect(
          find.byKey(RichEditorConstants.touchBarGhostPillKey),
          findsNothing,
        );
        expect(tester.takeException(), isNull);

        // Extreme sliver height (480px IME on 620px screen): hides popup cleanly
        // with zero RenderFlex overflow while keeping the touch-bar ghost pill.
        tester.view.viewInsets = const FakeViewPadding(bottom: 480);
        await tester.pumpAndSettle();
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsNothing,
        );
        expect(
          find.byKey(RichEditorConstants.touchBarGhostPillKey),
          findsOneWidget,
        );
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'keeps multiple code lines visible with single-row footer and zero overflow on 390x844 phone with 290 dp IME inset',
      (WidgetTester tester) async {
        const String script = 'import math\n'
            'x = 1\n'
            'y = 2\n'
            'z = x + y\n'
            'de';
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: 'import math\nx = 1\ny = 2\nz = x + y\n',
          filenameOrLang: 'script.py',
        );
        addTearDown(controller.dispose);

        await _pumpEditor(
          tester,
          item: _sampleItem('script.py', controller.text),
          controller: controller,
          surfaceSize: const Size(390, 844),
        );
        tester.view.viewInsets = const FakeViewPadding(bottom: 290);
        await tester.pumpAndSettle();

        controller.value = const TextEditingValue(
          text: script,
          selection: TextSelection.collapsed(offset: script.length),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsOneWidget,
        );
        expect(
          find.byKey(RichEditorConstants.touchBarGhostPillKey),
          findsNothing,
        );

        // Multiple lines of code remain visible above the popup + touch bar + IME.
        final Size editorSize =
            tester.getSize(find.byKey(RichEditorConstants.editorFieldKey));
        expect(
          editorSize.height,
          greaterThanOrEqualTo(RichEditorConstants.gutterLineHeight * 6),
        );

        // Single-row compact footer aligns status (`5:3` · `Py`) with `Revert` & `Save`.
        expect(find.text('5:3'), findsOneWidget);
        expect(find.text('Py'), findsOneWidget);
        final double statusY = tester
            .getCenter(find.byKey(RichEditorConstants.cursorPositionLabelKey))
            .dy;
        final double revertY = tester
            .getCenter(find.byKey(RichEditorConstants.revertButtonKey))
            .dy;
        final double saveY =
            tester.getCenter(find.byKey(RichEditorConstants.saveButtonKey)).dy;
        expect((statusY - revertY).abs(), lessThan(4.0));
        expect((statusY - saveY).abs(), lessThan(4.0));
      },
    );

    testWidgets(
      'Escape dismisses completion popup and enters Vim NORMAL without conflict',
      (WidgetTester tester) async {
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: '',
          filenameOrLang: 'main.rs',
        );
        addTearDown(controller.dispose);

        await _pumpEditor(
          tester,
          item: _sampleItem('main.rs', ''),
          controller: controller,
          vimModeEnabled: true,
        );

        await tester.tap(find.byKey(RichEditorConstants.editorFieldKey));
        await tester.enterText(
          find.byKey(RichEditorConstants.editorFieldKey),
          'ma',
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsOneWidget,
        );

        await tester.sendKeyEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(
          find.byKey(RichEditorConstants.completionPopupKey),
          findsNothing,
        );
        expect(find.textContaining('VIM: NORMAL'), findsOneWidget);
      },
    );
  });

  group('Highlighting, Find navigation, Format button, Redo & borderless UI',
      () {
    testWidgets(
      'highlights matching bracket pair, Find matches, and IME composing underline with 1:1 UTF-16 length',
      (WidgetTester tester) async {
        const String code = 'fn demo() { let emoji = "🦀"; demo(); }';
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: code,
          filenameOrLang: 'demo.rs',
          findQuery: 'demo',
          cursorOffset: 8, // adjacent to '(' at index 7
        );
        controller.value = TextEditingValue(
          text: code,
          selection: const TextSelection.collapsed(offset: 8),
          composing: const TextRange(start: 16, end: 21), // `emoji`
        );
        addTearDown(controller.dispose);

        late TextSpan builtDark;
        late Color darkPrimary;
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Builder(
              builder: (BuildContext context) {
                darkPrimary = Theme.of(context).colorScheme.primary;
                builtDark = controller.buildTextSpan(
                  context: context,
                  style: const TextStyle(fontSize: 12.5),
                  withComposing: true,
                );
                return const SizedBox.shrink();
              },
            ),
          ),
        );

        // Exact 1:1 UTF-16 length & content invariant.
        expect(builtDark.toPlainText(), equals(code));
        expect(builtDark.toPlainText().length, equals(code.length));

        final Color expectedBracketBg = darkPrimary.withValues(
          alpha: RichEditorConstants.darkBracketMatchAlpha,
        );
        expect(
          _spanAtOffset(builtDark, 7)?.style?.backgroundColor,
          equals(expectedBracketBg),
        );
        expect(
          _spanAtOffset(builtDark, 8)?.style?.backgroundColor,
          equals(expectedBracketBg),
        );
        expect(
          _spanAtOffset(builtDark, 3)?.style?.backgroundColor,
          equals(RichEditorConstants.darkFindMatchBg),
        );
        expect(
          _spanAtOffset(builtDark, 16)?.style?.decoration,
          equals(TextDecoration.underline),
        );

        // When withComposing is false, composing underline is omitted.
        late TextSpan withoutComposing;
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Builder(
              builder: (BuildContext context) {
                withoutComposing = controller.buildTextSpan(
                  context: context,
                  style: const TextStyle(fontSize: 12.5),
                  withComposing: false,
                );
                return const SizedBox.shrink();
              },
            ),
          ),
        );
        expect(withoutComposing.toPlainText().length, equals(code.length));
        expect(
          _spanAtOffset(withoutComposing, 16)?.style?.decoration,
          isNot(equals(TextDecoration.underline)),
        );
      },
    );

    testWidgets(
      'Find Next/Prev jump across matches, Format button shows SnackBar feedback, Redo button restores edits, and chrome is borderless',
      (WidgetTester tester) async {
        const String jsonSrc = '{"x":1,"y":1,"z":1}';
        final SyntaxHighlightingTextEditingController controller =
            SyntaxHighlightingTextEditingController(
          text: jsonSrc,
          filenameOrLang: 'data.json',
        );
        addTearDown(controller.dispose);

        await _pumpEditor(
          tester,
          item: _sampleItem('data.json', jsonSrc),
          controller: controller,
          theme: AppTheme.dark().copyWith(platform: TargetPlatform.linux),
        );

        // Borderless header toolbar check.
        final Container toolbar = tester.widget<Container>(
          find.byKey(RichEditorConstants.toolbarKey),
        );
        final BoxDecoration? toolbarDec = toolbar.decoration as BoxDecoration?;
        expect(toolbarDec?.border, isNull);

        // Existing fallbackIcon queries remain green via OnboardingSvgIcon.
        expect(find.byIcon(Icons.undo_rounded), findsOneWidget);
        expect(find.byIcon(Icons.redo_rounded), findsOneWidget);
        expect(find.byIcon(Icons.search_rounded), findsOneWidget);
        expect(find.byIcon(Icons.auto_fix_high_rounded), findsOneWidget);

        // Open Find/Replace bar and step Next/Prev through `1` matches.
        await tester.tap(find.byKey(RichEditorConstants.findReplaceToggleKey));
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(RichEditorConstants.findInputKey),
          '1',
        );
        await tester.pumpAndSettle();
        expect(find.text('3 matches'), findsOneWidget);

        await tester.tap(find.byKey(RichEditorConstants.findNextButtonKey));
        await tester.pumpAndSettle();
        expect(controller.selection,
            equals(const TextSelection(baseOffset: 5, extentOffset: 6)));
        expect(find.text('1/3 matches'), findsOneWidget);

        await tester.tap(find.byKey(RichEditorConstants.findNextButtonKey));
        await tester.pumpAndSettle();
        expect(controller.selection,
            equals(const TextSelection(baseOffset: 11, extentOffset: 12)));
        expect(find.text('2/3 matches'), findsOneWidget);

        await tester.tap(find.byKey(RichEditorConstants.findPrevButtonKey));
        await tester.pumpAndSettle();
        expect(controller.selection,
            equals(const TextSelection(baseOffset: 5, extentOffset: 6)));

        // Format valid JSON via toolbar button.
        await tester.tap(find.byKey(RichEditorConstants.formatButtonKey));
        await tester.pumpAndSettle();
        expect(controller.text, contains('\n  "x": 1,'));
        expect(
          find.text(RichEditorConstants.formattedDocumentMessage),
          findsOneWidget,
        );
        ScaffoldMessenger.of(tester.element(find.byType(Scaffold)))
            .clearSnackBars();
        await tester.pumpAndSettle();

        // Format again -> Already formatted.
        await tester.tap(find.byKey(RichEditorConstants.formatButtonKey));
        await tester.pumpAndSettle();
        expect(
          find.text(RichEditorConstants.alreadyFormattedMessage),
          findsOneWidget,
        );
        ScaffoldMessenger.of(tester.element(find.byType(Scaffold)))
            .clearSnackBars();
        await tester.pumpAndSettle();

        // Invalid JSON -> error SnackBar without modifying text.
        controller.text = '{"broken": }';
        await tester.pumpAndSettle();
        await tester.tap(find.byKey(RichEditorConstants.formatButtonKey));
        await tester.pumpAndSettle();
        expect(controller.text, equals('{"broken": }'));
        expect(find.textContaining('Invalid JSON'), findsOneWidget);

        // Undo -> Redo round-trip via toolbar buttons.
        await tester.tap(find.byKey(RichEditorConstants.editorFieldKey));
        await tester.enterText(
          find.byKey(RichEditorConstants.editorFieldKey),
          '{"step": 1}',
        );
        await tester.pump(const Duration(milliseconds: 600));
        await tester.enterText(
          find.byKey(RichEditorConstants.editorFieldKey),
          '{"step": 2}',
        );
        await tester.pump(const Duration(milliseconds: 600));
        expect(controller.text, equals('{"step": 2}'));

        await tester.tap(find.byKey(RichEditorConstants.undoButtonKey));
        await tester.pumpAndSettle();
        expect(controller.text, equals('{"step": 1}'));

        await tester.tap(find.byKey(RichEditorConstants.redoButtonKey));
        await tester.pumpAndSettle();
        expect(controller.text, equals('{"step": 2}'));
      },
    );

    testWidgets(
      'preserves syntax highlight colors on files with trailing LF, double LF, and CRLF line endings',
      (WidgetTester tester) async {
        final String Function(String, String)? prevOverride =
            markdown_io.debugOverrideHighlightSourceFileJson;
        addTearDown(() {
          markdown_io.debugOverrideHighlightSourceFileJson = prevOverride;
          RustMarkdownBridge.clearCaches();
        });
        RustMarkdownBridge.clearCaches();
        // Mirrors Rust `flm_markdown::highlight`: strips line terminators and omits trailing empty line after final newline.
        markdown_io.debugOverrideHighlightSourceFileJson =
            (String filenameOrLang, String code) {
          return jsonEncode(<Map<String, Object?>>[
            <String, Object?>{
              'spans': <Map<String, Object?>>[
                <String, Object?>{
                  'kind': 'Comment',
                  'text': '#!/usr/bin/env python3'
                },
              ],
            },
            <String, Object?>{
              'spans': <Map<String, Object?>>[
                <String, Object?>{'kind': 'Keyword', 'text': 'def'},
                <String, Object?>{'kind': 'Plain', 'text': ' greet(): '},
                <String, Object?>{'kind': 'String', 'text': '"hi"'},
              ],
            },
          ]);
        };

        const List<String> samples = <String>[
          '#!/usr/bin/env python3\ndef greet(): "hi"\n',
          '#!/usr/bin/env python3\ndef greet(): "hi"\n\n',
          '#!/usr/bin/env python3\r\ndef greet(): "hi"\r\n',
        ];
        final Color expectedComment =
            FlmTokenKind.comment.colorForBrightness(isDark: true);
        final Color expectedKeyword =
            FlmTokenKind.keyword.colorForBrightness(isDark: true);
        final Color expectedString =
            FlmTokenKind.string.colorForBrightness(isDark: true);

        for (final String sample in samples) {
          final SyntaxHighlightingTextEditingController ctrl =
              SyntaxHighlightingTextEditingController(
            text: sample,
            filenameOrLang: 'script.py',
          );
          addTearDown(ctrl.dispose);

          late TextSpan built;
          await tester.pumpWidget(
            MaterialApp(
              theme: ThemeData.dark(),
              home: Scaffold(
                body: Builder(
                  builder: (BuildContext context) {
                    built = ctrl.buildTextSpan(
                      context: context,
                      style: const TextStyle(color: Colors.white),
                      withComposing: false,
                    );
                    return RichText(text: built);
                  },
                ),
              ),
            ),
          );
          expect(built.toPlainText(), equals(sample));
          expect(built.toPlainText().length, equals(sample.length));
          final List<TextSpan> leaves = _flattenSpans(built);
          expect(
            leaves.any(
              (TextSpan s) =>
                  s.text == '#!/usr/bin/env python3' &&
                  s.style?.color == expectedComment,
            ),
            isTrue,
          );
          expect(
            leaves.any(
              (TextSpan s) =>
                  s.text == 'def' && s.style?.color == expectedKeyword,
            ),
            isTrue,
          );
          expect(
            leaves.any(
              (TextSpan s) =>
                  s.text == '"hi"' && s.style?.color == expectedString,
            ),
            isTrue,
          );
        }
      },
    );
  });
}
