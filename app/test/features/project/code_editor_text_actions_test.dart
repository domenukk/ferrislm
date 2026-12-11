import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/code_editor_actions.dart';

void main() {
  group('CodeEditorTextActions & Upgraded Python Editor + Smart Formatting',
      () {
    test(
      'auto-indents Python blocks after colon, preserves nested indent, and dedents after return/pass/break',
      () {
        const CodeLanguageProfile py = CodeLanguageProfile.python;

        // 1. Pressing Enter after `def evaluate_batch(samples):` indents by 4 spaces
        const String line1 = 'def evaluate_batch(samples):';
        final TextEditingValue afterDefEnter =
            CodeEditorTextActions.applySmartInputUpdate(
          const TextEditingValue(
            text: line1,
            selection: TextSelection.collapsed(offset: line1.length),
          ),
          const TextEditingValue(
            text: '$line1\n',
            selection: TextSelection.collapsed(offset: line1.length + 1),
          ),
          py,
        );
        expect(
          afterDefEnter.text,
          equals('def evaluate_batch(samples):\n    '),
        );
        expect(
          afterDefEnter.selection.baseOffset,
          equals(afterDefEnter.text.length),
        );

        // 2. Typing a nested `for s in samples:` and pressing Enter indents to 8 spaces
        final String withFor = '${afterDefEnter.text}for s in samples:';
        final TextEditingValue afterForEnter =
            CodeEditorTextActions.applySmartInputUpdate(
          TextEditingValue(
            text: withFor,
            selection: TextSelection.collapsed(offset: withFor.length),
          ),
          TextEditingValue(
            text: '$withFor\n',
            selection: TextSelection.collapsed(offset: withFor.length + 1),
          ),
          py,
        );
        expect(
          afterForEnter.text,
          equals(
            'def evaluate_batch(samples):\n    for s in samples:\n        ',
          ),
        );

        // 3. Typing `return total` at 8 spaces and pressing Enter dedents to 4 spaces
        final String withReturn = '${afterForEnter.text}return total';
        final TextEditingValue afterReturnEnter =
            CodeEditorTextActions.applySmartInputUpdate(
          TextEditingValue(
            text: withReturn,
            selection: TextSelection.collapsed(offset: withReturn.length),
          ),
          TextEditingValue(
            text: '$withReturn\n',
            selection: TextSelection.collapsed(offset: withReturn.length + 1),
          ),
          py,
        );
        expect(
          afterReturnEnter.text,
          equals(
            'def evaluate_batch(samples):\n    for s in samples:\n        return total\n    ',
          ),
        );
      },
    );

    test(
      'supports bracket auto-pairing, overtype skip, smart backspace at indent stop, multi-line block indent/outdent, and comment toggling',
      () {
        const CodeLanguageProfile py = CodeLanguageProfile.python;

        // 1. Auto-close '(' -> '()' with cursor inside
        final TextEditingValue paired =
            CodeEditorTextActions.applySmartInputUpdate(
          const TextEditingValue(
            text: 'print',
            selection: TextSelection.collapsed(offset: 5),
          ),
          const TextEditingValue(
            text: 'print(',
            selection: TextSelection.collapsed(offset: 6),
          ),
          py,
        );
        expect(paired.text, equals('print()'));
        expect(paired.selection.baseOffset, equals(6));

        // 2. Overtype ')' skips over closing paren
        final TextEditingValue overtyped =
            CodeEditorTextActions.applySmartInputUpdate(
          paired,
          const TextEditingValue(
            text: 'print())',
            selection: TextSelection.collapsed(offset: 7),
          ),
          py,
        );
        expect(overtyped.text, equals('print()'));
        expect(overtyped.selection.baseOffset, equals(7));

        // 3. Smart Backspace inside empty '()' deletes both parens
        final TextEditingValue deletedPair =
            CodeEditorTextActions.applySmartInputUpdate(
          paired,
          const TextEditingValue(
            text: 'print)',
            selection: TextSelection.collapsed(offset: 5),
          ),
          py,
        );
        expect(deletedPair.text, equals('print'));
        expect(deletedPair.selection.baseOffset, equals(5));

        // 4. Smart Backspace at 4-space indent stop deletes all 4 spaces
        const String indentedLine = 'def f():\n    ';
        final TextEditingValue unindented =
            CodeEditorTextActions.applySmartInputUpdate(
          const TextEditingValue(
            text: indentedLine,
            selection: TextSelection.collapsed(offset: indentedLine.length),
          ),
          TextEditingValue(
            text: indentedLine.substring(0, indentedLine.length - 1),
            selection: TextSelection.collapsed(offset: indentedLine.length - 1),
          ),
          py,
        );
        expect(unindented.text, equals('def f():\n'));

        // 5. Multi-line block indent, outdent, and `# ` comment toggle
        const String multiLine = 'x = 1\ny = 2';
        final TextEditingValue blockIndented =
            CodeEditorTextActions.indentSelection(
          const TextEditingValue(
            text: multiLine,
            selection:
                TextSelection(baseOffset: 0, extentOffset: multiLine.length),
          ),
          py,
        );
        expect(blockIndented.text, equals('    x = 1\n    y = 2'));

        final TextEditingValue commented =
            CodeEditorTextActions.toggleLineComment(blockIndented, py);
        expect(commented.text, equals('    # x = 1\n    # y = 2'));

        final TextEditingValue uncommented =
            CodeEditorTextActions.toggleLineComment(commented, py);
        expect(uncommented.text, equals('    x = 1\n    y = 2'));

        final TextEditingValue blockOutdented =
            CodeEditorTextActions.outdentSelection(uncommented, py);
        expect(blockOutdented.text, equals('x = 1\ny = 2'));
      },
    );
  });
}
