import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:flutter_test/flutter_test.dart';

/// Internal prompt-assembly zone identifiers (`Zone 0a`, `Zone 1b`, ...) are an
/// implementation detail of context assembly. They carry no meaning for the
/// reader of the Context sheet, and on a phone they are what pushes every row
/// label past the available width into an ellipsis.
final RegExp _internalZoneIdentifier = RegExp(r'\(Zone \d[a-z]?\)');

/// Upper bound on a zone label, chosen so the longest label still fits beside
/// its token count on a 360 dp phone without ellipsizing.
const int _maxZoneLabelChars = 32;

void main() {
  group('ContextZoneCategory labels', () {
    test('expose no internal zone identifiers', () {
      for (final category in ContextZoneCategory.values) {
        expect(
          _internalZoneIdentifier.hasMatch(category.label),
          isFalse,
          reason: '${category.name} leaks an internal zone identifier: '
              '"${category.label}"',
        );
      }
    });

    test('stay short enough to render beside a token count on a phone', () {
      for (final category in ContextZoneCategory.values) {
        expect(
          category.label.length,
          lessThanOrEqualTo(_maxZoneLabelChars),
          reason: '${category.name} label is ${category.label.length} chars '
              '("${category.label}") and will ellipsize on a 360 dp phone',
        );
      }
    });

    test('are distinct, non-empty, and never duplicate the short label', () {
      final seen = <String>{};
      for (final category in ContextZoneCategory.values) {
        expect(category.label, isNotEmpty, reason: category.name);
        expect(category.shortLabel, isNotEmpty, reason: category.name);
        expect(
          seen.add(category.label),
          isTrue,
          reason: 'duplicate label "${category.label}" on ${category.name}',
        );
      }
    });
  });
}
