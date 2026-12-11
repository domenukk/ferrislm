import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';

/// Separator between hints in a palette footer.
const String _hintSeparator = '•';

/// A hint is `<key> <action>`, so it needs at least two whitespace-separated
/// tokens. `Navigate` alone told the reader what they could do but not how.
const int _minTokensPerHint = 2;

void main() {
  test('every command palette footer hint names the key that triggers it', () {
    final List<String> hints = StudioAndAttachmentStrings
        .desktopCommandFooterShortcuts
        .split(_hintSeparator)
        .map((String hint) => hint.trim())
        .where((String hint) => hint.isNotEmpty)
        .toList(growable: false);

    expect(
      hints,
      isNotEmpty,
      reason: 'the footer must teach at least one shortcut',
    );

    for (final String hint in hints) {
      expect(
        hint.split(RegExp(r'\s+')).length,
        greaterThanOrEqualTo(_minTokensPerHint),
        reason: '"$hint" names an action but not the key that triggers it',
      );
    }
  });
}
