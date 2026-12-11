import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_payload_preview.dart';
import 'package:ferrislm_app/src/features/tool/presentation/tool_payload_field_table.dart';

Widget _host(ToolPayloadPreview preview) => MaterialApp(
      home: Scaffold(
        body: SingleChildScrollView(
          child: ToolPayloadFieldTable(preview: preview),
        ),
      ),
    );

void main() {
  group('ToolPayloadFieldTable full-value display', () {
    testWidgets('short values render in full without a fold toggle',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        _host(ToolPayloadPreview.fromRaw('{"cmd":"cargo test"}')),
      );

      expect(find.text('cargo test'), findsOneWidget);
      expect(find.byKey(FoldablePayloadValue.toggleKey), findsNothing);
    });

    testWidgets(
        'a long value folds to its head and the toggle reveals all of it',
        (WidgetTester tester) async {
      final List<String> lines = List<String>.generate(
        ToolPayloadPreview.maxValueLines + 8,
        (int i) => 'patch line $i',
      );
      final String patch = lines.join(r'\n');
      await tester.pumpWidget(
        _host(ToolPayloadPreview.fromRaw('{"patch":"$patch"}')),
      );

      final String lastLine = lines.last;
      expect(find.textContaining(lastLine), findsNothing);
      expect(find.textContaining('patch line 0'), findsOneWidget);
      expect(
        find.textContaining(
          '${StringConstants.showFullValue} (${lines.length} ${StringConstants.linesUnit}',
        ),
        findsOneWidget,
      );

      await tester.tap(find.byKey(FoldablePayloadValue.toggleKey));
      await tester.pumpAndSettle();

      expect(find.textContaining(lastLine), findsOneWidget);
      expect(find.text(StringConstants.showLessOutput), findsOneWidget);

      await tester.tap(find.byKey(FoldablePayloadValue.toggleKey));
      await tester.pumpAndSettle();

      expect(find.textContaining(lastLine), findsNothing);
    });
  });
}
