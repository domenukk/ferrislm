import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/tool/models/tool_payload_preview.dart';

void main() {
  group('ToolPayloadPreview.fromRaw', () {
    test('projects a complete JSON object into humanized labelled rows', () {
      final ToolPayloadPreview preview = ToolPayloadPreview.fromRaw(
        '{"path":"crates/flm-compute/src/radix_kv.rs",'
        '"start_line":1,"end_line":120}',
      );

      expect(
        preview,
        const ToolPayloadFields(<ToolPayloadField>[
          ToolPayloadField(
            label: 'Path',
            value: 'crates/flm-compute/src/radix_kv.rs',
          ),
          ToolPayloadField(label: 'Start line', value: '1'),
          ToolPayloadField(label: 'End line', value: '120'),
        ]),
      );
    });

    test('unescapes newlines inside a value instead of printing a literal', () {
      final ToolPayloadPreview preview = ToolPayloadPreview.fromRaw(
        r'{"diff":"@@ -42,4 +42,6 @@\n   assert!(ok);"}',
      );

      expect(preview, isA<ToolPayloadFields>());
      final ToolPayloadField field =
          (preview as ToolPayloadFields).fields.single;
      expect(field.label, 'Diff');
      expect(field.value, '@@ -42,4 +42,6 @@\n   assert!(ok);');
      expect(field.value, isNot(contains(r'\n')));
    });

    test('keeps a partially streamed payload as raw text', () {
      const String partial = '{"path":"crates/flm-comp';
      expect(ToolPayloadPreview.fromRaw(partial),
          const ToolPayloadRawText(partial));
    });

    test('keeps a non-object payload as raw text', () {
      expect(
        ToolPayloadPreview.fromRaw('cargo test --workspace'),
        const ToolPayloadRawText('cargo test --workspace'),
      );
      expect(ToolPayloadPreview.fromRaw('[1,2,3]'),
          const ToolPayloadRawText('[1,2,3]'));
      expect(ToolPayloadPreview.fromRaw('{}'), const ToolPayloadRawText('{}'));
      expect(ToolPayloadPreview.fromRaw('   '), const ToolPayloadRawText(''));
    });

    test('keeps an over-long value in full and marks it foldable', () {
      final String long = 'x' * (ToolPayloadPreview.maxValueLength + 50);
      final ToolPayloadPreview preview =
          ToolPayloadPreview.fromRaw('{"body":"$long"}');

      final ToolPayloadField field =
          (preview as ToolPayloadFields).fields.single;
      expect(field.value, long);
      expect(ToolPayloadPreview.isFoldable(field.value), isTrue);
      final String folded = ToolPayloadPreview.foldedPreview(field.value);
      expect(
        folded.length,
        ToolPayloadPreview.maxValueLength +
            ToolPayloadPreview.truncationSuffix.length,
      );
      expect(folded, endsWith(ToolPayloadPreview.truncationSuffix));
    });

    test('keeps an over-long multi-line value in full and folds by lines', () {
      final String manyLines = List<String>.generate(
        ToolPayloadPreview.maxValueLines + 5,
        (int i) => 'line$i',
      ).join(r'\n');
      final ToolPayloadPreview preview =
          ToolPayloadPreview.fromRaw('{"diff":"$manyLines"}');

      final ToolPayloadField field =
          (preview as ToolPayloadFields).fields.single;
      expect(
        field.value.split('\n').length,
        ToolPayloadPreview.maxValueLines + 5,
      );
      expect(ToolPayloadPreview.isFoldable(field.value), isTrue);
      final String folded = ToolPayloadPreview.foldedPreview(field.value);
      expect(
        folded.split('\n').length,
        ToolPayloadPreview.maxValueLines + 1,
      );
      expect(folded, endsWith(ToolPayloadPreview.truncationSuffix));
    });

    test('short values are not foldable', () {
      expect(ToolPayloadPreview.isFoldable('cargo test'), isFalse);
      final String twelveLines = List<String>.generate(
        ToolPayloadPreview.maxValueLines,
        (int i) => 'l$i',
      ).join('\n');
      expect(ToolPayloadPreview.isFoldable(twelveLines), isFalse);
    });

    test('renders booleans, nulls and nested values without JSON noise', () {
      final ToolPayloadPreview preview = ToolPayloadPreview.fromRaw(
        '{"recursive":true,"limit":null,"globs":["*.rs","*.toml"]}',
      );

      expect(
        (preview as ToolPayloadFields).fields,
        const <ToolPayloadField>[
          ToolPayloadField(label: 'Recursive', value: 'true'),
          ToolPayloadField(label: 'Limit', value: ''),
          ToolPayloadField(label: 'Globs', value: '["*.rs","*.toml"]'),
        ],
      );
    });

    test('fieldsFromMap is the same projection fromRaw uses', () {
      const Map<String, dynamic> map = <String, dynamic>{
        'exit_code': 0,
        'lines_read': 120,
      };

      expect(
        ToolPayloadPreview.fieldsFromMap(map),
        const <ToolPayloadField>[
          ToolPayloadField(label: 'Exit code', value: '0'),
          ToolPayloadField(label: 'Lines read', value: '120'),
        ],
      );
      expect(
        ToolPayloadPreview.fromRaw('{"exit_code":0,"lines_read":120}'),
        ToolPayloadFields(ToolPayloadPreview.fieldsFromMap(map)),
      );
    });

    test('fieldsFromMap renders long values exactly as fromRaw does', () {
      final String long = 'y' * (ToolPayloadPreview.maxValueLength + 10);

      expect(
        ToolPayloadPreview.fieldsFromMap(<String, dynamic>{'body': long}),
        (ToolPayloadPreview.fromRaw('{"body":"$long"}') as ToolPayloadFields)
            .fields,
      );
    });

    test('no rendered label carries snake_case or JSON punctuation', () {
      final ToolPayloadPreview preview = ToolPayloadPreview.fromRaw(
        '{"path":"a.rs","start_line":1,"end_line":2,"expected_sha256":"ab"}',
      );

      for (final ToolPayloadField field
          in (preview as ToolPayloadFields).fields) {
        expect(field.label, isNot(contains('_')));
        expect(field.label, isNot(contains('"')));
        expect(field.label, isNot(isEmpty));
        expect(field.label[0], field.label[0].toUpperCase());
      }
    });
  });
}
