import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/timeline/timeline_models.dart';

/// VCS sigils that must never leak into a user-facing change label.
///
/// `FileChange.changeType` used to be a `String` carrying `'~ modified'` /
/// `'+ added'` / `'- deleted'`, which the rewind dialog rendered verbatim as
/// `~ modified src/foo.dart`. The sigils mean nothing to a reader of a
/// confirmation dialog, so the enum labels must stay prose.
const List<String> _vcsSigils = <String>['~', '+', '-', '*', '?'];

void main() {
  group('FileChangeType labels', () {
    test('carry no VCS sigil', () {
      for (final type in FileChangeType.values) {
        for (final sigil in _vcsSigils) {
          expect(
            type.label.contains(sigil),
            isFalse,
            reason: 'FileChangeType.${type.name} label "${type.label}" '
                'must not contain the VCS sigil "$sigil"',
          );
        }
      }
    });

    test('are non-empty, lowercase and single-word', () {
      for (final type in FileChangeType.values) {
        expect(type.label, isNotEmpty);
        expect(type.label, equals(type.label.toLowerCase()));
        expect(type.label.trim(), equals(type.label));
        expect(type.label.split(' ').length, equals(1));
      }
    });

    test('are distinct across every variant', () {
      final labels = FileChangeType.values.map((t) => t.label).toSet();
      expect(labels.length, equals(FileChangeType.values.length));
    });
  });
}
