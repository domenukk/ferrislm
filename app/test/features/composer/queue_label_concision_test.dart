import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';

/// Labels rendered inside the queue sheet or on the queue pill, next to a
/// header that already reads "Queue (n)".
const Map<String, String> _queueSurfaceLabels = <String, String>{
  'addStepToQueue': StringConstants.addStepToQueue,
  'pauseQueue': StringConstants.pauseQueue,
  'resumeQueue': StringConstants.resumeQueue,
  'clearQueue': StringConstants.clearQueue,
  'queueMessagesQueued': StringConstants.queueMessagesQueued,
};

/// The noun the surface is already titled with, matched as a whole word so
/// that "2 queued" — which reads naturally under a "Queue (2)" header — is not
/// mistaken for the redundant noun.
final RegExp _surfaceNoun = RegExp(r'\bqueue\b', caseSensitive: false);

void main() {
  group('Queue surface labels', () {
    test('do not repeat the noun the surface is titled with', () {
      for (final entry in _queueSurfaceLabels.entries) {
        expect(
          _surfaceNoun.hasMatch(entry.value),
          isFalse,
          reason: 'StringConstants.${entry.key} is "${entry.value}", but the '
              'sheet header already reads '
              '"${StringConstants.queueSheetTitle} (n)". Repeating the noun '
              'is the widest part of the label and says nothing.',
        );
      }
    });

    test('are non-empty and free of trailing punctuation', () {
      for (final entry in _queueSurfaceLabels.entries) {
        expect(entry.value, isNotEmpty);
        expect(entry.value.trim(), equals(entry.value));
        expect(entry.value.endsWith('.'), isFalse);
      }
    });
  });
}
