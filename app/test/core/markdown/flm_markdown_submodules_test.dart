import 'package:ferrislm_app/src/core/markdown/flm_code_block_collapse_bar.dart';
import 'package:ferrislm_app/src/core/markdown/flm_code_block_header.dart';
import 'package:ferrislm_app/src/core/markdown/flm_inline_code_span_chip.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_block_builders.dart'
    show FlmMarkdownBlockBuilders;
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('FlmCodeBlockHeader', () {
    testWidgets('renders filename, line count, and action buttons',
        (WidgetTester tester) async {
      bool ran = false;
      bool saved = false;
      bool expanded = false;
      bool wrapToggled = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: FlmCodeBlockHeader(
              lineCount: 42,
              filenameOrLang: 'rust',
              code: 'fn main() {}',
              embeddedInWorkbench: false,
              canRun: true,
              canSaveToWorkspace: true,
              wrapEnabled: false,
              onRun: () => ran = true,
              onSaveToWorkspace: () => saved = true,
              onExpand: () => expanded = true,
              onToggleWordWrap: () => wrapToggled = true,
            ),
          ),
        ),
      );

      expect(find.text('rust · 42 lines'), findsOneWidget);
      expect(find.byKey(const Key('code_run_button')), findsOneWidget);
      expect(find.byKey(const Key('code_save_to_workspace_button')),
          findsOneWidget);
      expect(find.byKey(const Key('code_expand_button')), findsOneWidget);
      expect(find.byKey(const Key('code_word_wrap_toggle')), findsOneWidget);
      expect(find.byKey(const Key('code_copy_button')), findsOneWidget);

      await tester.tap(find.byKey(const Key('code_run_button')));
      expect(ran, isTrue);

      await tester.tap(find.byKey(const Key('code_save_to_workspace_button')));
      expect(saved, isTrue);

      await tester.tap(find.byKey(const Key('code_expand_button')));
      expect(expanded, isTrue);

      await tester.tap(find.byKey(const Key('code_word_wrap_toggle')));
      expect(wrapToggled, isTrue);
    });

    testWidgets('hides Run and Save buttons when disabled',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: FlmCodeBlockHeader(
              lineCount: 1,
              filenameOrLang: '',
              code: 'echo hello',
              embeddedInWorkbench: true,
              canRun: false,
              canSaveToWorkspace: false,
              wrapEnabled: true,
              onRun: null,
              onSaveToWorkspace: null,
              onExpand: null,
              onToggleWordWrap: null,
            ),
          ),
        ),
      );

      expect(find.text('1 line'), findsOneWidget);
      expect(find.byKey(const Key('code_run_button')), findsNothing);
      expect(
          find.byKey(const Key('code_save_to_workspace_button')), findsNothing);
      expect(find.byKey(const Key('code_expand_button')), findsOneWidget);
      expect(find.byKey(const Key('code_word_wrap_toggle')), findsOneWidget);
    });
  });

  group('FlmCodeBlockCollapseBar', () {
    testWidgets('renders collapsed state and toggles to expanded',
        (WidgetTester tester) async {
      bool toggled = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: FlmCodeBlockCollapseBar(
              isExpanded: false,
              initialVisibleLines: 8,
              totalLines: 32,
              visibleCount: 8,
              onToggle: () => toggled = true,
            ),
          ),
        ),
      );

      expect(
        find.text('Show all 32 lines (24 more)'),
        findsOneWidget,
      );
      expect(find.byIcon(Icons.unfold_more_rounded), findsOneWidget);

      await tester.tap(find.byKey(const Key('code_inline_collapse_toggle')));
      expect(toggled, isTrue);
    });

    testWidgets('renders expanded state with collapse label',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: FlmCodeBlockCollapseBar(
              isExpanded: true,
              initialVisibleLines: 8,
              totalLines: 32,
              visibleCount: 32,
              onToggle: () {},
            ),
          ),
        ),
      );

      expect(find.text('Collapse to 8 lines'), findsOneWidget);
      expect(find.byIcon(Icons.unfold_less_rounded), findsOneWidget);
    });
  });

  group('FlmInlineCodeSpanChip', () {
    testWidgets('renders non-file inline code span without file decorations',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: FlmInlineCodeSpanChip(
              code: 'variable_name',
              isFileRef: false,
              codeBg: Colors.black12,
              codeBorder: Colors.transparent,
              codeFg: Colors.white,
            ),
          ),
        ),
      );

      expect(find.text('variable_name'), findsOneWidget);
      expect(find.byIcon(Icons.insert_drive_file_outlined), findsNothing);
      expect(find.byIcon(Icons.terminal_rounded), findsNothing);
    });

    testWidgets('renders script file reference with terminal icon',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: FlmInlineCodeSpanChip(
              code: 'scripts/deploy.py',
              isFileRef: true,
              codeBg: Colors.black26,
              codeBorder: Colors.blueGrey,
              codeFg: Colors.tealAccent,
            ),
          ),
        ),
      );

      expect(find.text('deploy.py'), findsOneWidget);
      expect(find.byIcon(Icons.terminal_rounded), findsOneWidget);
      expect(find.byKey(const Key('inline_code_file_pill_scripts/deploy.py')),
          findsOneWidget);
    });

    testWidgets('renders standard document file reference with file icon',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: FlmInlineCodeSpanChip(
              code: 'README.md',
              isFileRef: true,
              codeBg: Colors.black26,
              codeBorder: Colors.blueGrey,
              codeFg: Colors.cyanAccent,
            ),
          ),
        ),
      );

      expect(find.text('README.md'), findsOneWidget);
      expect(find.byIcon(Icons.insert_drive_file_outlined), findsOneWidget);
      expect(find.byKey(const Key('inline_code_file_pill_README.md')),
          findsOneWidget);
    });

    test(
      'recognizes .html, .css, and trailing-slash workspace directories uniformly',
      () {
        expect(
          FlmMarkdownBlockBuilders.looksLikeWorkspaceFile('index.html'),
          isTrue,
        );
        expect(
          FlmMarkdownBlockBuilders.looksLikeWorkspaceFile('styles.css'),
          isTrue,
        );
        expect(
          FlmMarkdownBlockBuilders.looksLikeWorkspaceDirectory('Kanban/'),
          isTrue,
        );
        expect(
          FlmMarkdownBlockBuilders.looksLikeWorkspaceDirectory('/api/state'),
          isFalse,
        );
        expect(
          FlmInlineCodeSpanChip.formatFilenameOnlyLabel('Kanban/'),
          equals('Kanban/'),
        );
      },
    );
  });
}
