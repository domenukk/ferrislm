import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

const List<String> _kMigratedWebServiceFiles = <String>[
  'lib/src/core/services/attachment_file_picker_web.dart',
  'lib/src/core/services/attachment_store_web.dart',
  'lib/src/core/services/file_picker_web.dart',
  'lib/src/core/services/runtime_permission_service_web.dart',
  'lib/src/core/services/tts_service_web.dart',
  'lib/src/core/services/voice_dictation_web.dart',
];

final RegExp _kBannedLegacyWebImportPattern = RegExp(
  r'''^\s*(?:import|export)\s+['"]dart:(?:html|js|js_util)['"]''',
  multiLine: true,
);

void main() {
  group('L182.B package:web migration invariants', () {
    test('zero dart:html, dart:js, or dart:js_util imports across app/', () {
      final List<String> violations = <String>[];
      for (final String dirName in const <String>[
        'lib',
        'test',
        'integration_test',
      ]) {
        final Directory root = Directory(dirName);
        if (!root.existsSync()) {
          continue;
        }
        for (final FileSystemEntity entity in root.listSync(recursive: true)) {
          if (entity is! File || !entity.path.endsWith('.dart')) {
            continue;
          }
          final String source = entity.readAsStringSync();
          if (_kBannedLegacyWebImportPattern.hasMatch(source)) {
            violations.add(entity.path);
          }
        }
      }
      expect(
        violations,
        isEmpty,
        reason:
            'Legacy dart:html / dart:js / dart:js_util imports are forbidden; use package:web + dart:js_interop instead.',
      );
    });

    test(
      'all 6 migrated web service implementations import package:web and contain zero as dynamic or avoid_web_libraries_in_flutter ignores',
      () {
        for (final String relPath in _kMigratedWebServiceFiles) {
          final File file = File(relPath);
          expect(file.existsSync(), isTrue, reason: 'Missing $relPath');
          final String content = file.readAsStringSync();
          expect(
            content.contains("import 'package:web/web.dart'"),
            isTrue,
            reason: '$relPath must import package:web/web.dart',
          );
          expect(
            content.contains('as dynamic'),
            isFalse,
            reason: '$relPath must not contain `as dynamic` casts',
          );
          expect(
            content.contains('avoid_web_libraries_in_flutter'),
            isFalse,
            reason: '$relPath must not suppress avoid_web_libraries_in_flutter',
          );
        }
      },
    );
  });
}
