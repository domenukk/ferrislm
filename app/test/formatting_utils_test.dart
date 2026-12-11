import 'package:ferrislm_app/src/core/utils/formatting_utils.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('FormattingUtils.formatCompactNumber', () {
    test('formats zero and negative numbers', () {
      expect(FormattingUtils.formatCompactNumber(0), '0');
      expect(FormattingUtils.formatCompactNumber(-5), '0');
    });

    test('formats sub-thousand integers directly', () {
      expect(FormattingUtils.formatCompactNumber(1), '1');
      expect(FormattingUtils.formatCompactNumber(42), '42');
      expect(FormattingUtils.formatCompactNumber(999), '999');
    });

    test('formats thousands with single decimal or whole numbers', () {
      expect(FormattingUtils.formatCompactNumber(1000), '1k');
      expect(FormattingUtils.formatCompactNumber(1420), '1.4k');
      expect(FormattingUtils.formatCompactNumber(3850), '3.9k');
      expect(FormattingUtils.formatCompactNumber(5120), '5.1k');
      expect(FormattingUtils.formatCompactNumber(9999), '10k');
      expect(FormattingUtils.formatCompactNumber(10000), '10k');
      expect(FormattingUtils.formatCompactNumber(284000), '284k');
      expect(FormattingUtils.formatCompactNumber(412000), '412k');
      expect(FormattingUtils.formatCompactNumber(580000), '580k');
    });

    test('formats millions with single decimal or whole numbers', () {
      expect(FormattingUtils.formatCompactNumber(1000000), '1M');
      expect(FormattingUtils.formatCompactNumber(1200000), '1.2M');
      expect(FormattingUtils.formatCompactNumber(15400000), '15M');
      expect(FormattingUtils.formatCompactNumber(250000000), '250M');
    });
  });

  group('FormattingUtils byte and duration formatting', () {
    test('formats bytes correctly', () {
      expect(FormattingUtils.formatBytes(500), '500 B');
      expect(FormattingUtils.formatBytes(2048), '2.0 KB');
      expect(FormattingUtils.formatBytes(1048576 * 5), '5.0 MB');
      expect(FormattingUtils.formatBytes(1073741824 * 3), '3.00 GB');
    });

    test('formats duration remaining correctly', () {
      expect(FormattingUtils.formatDurationRemaining(0), '0s remaining');
      expect(FormattingUtils.formatDurationRemaining(44), '44s remaining');
      expect(FormattingUtils.formatDurationRemaining(120), '2m remaining');
      expect(FormattingUtils.formatDurationRemaining(125), '2m 5s remaining');
      expect(FormattingUtils.formatDurationRemaining(3600), '1h remaining');
      expect(FormattingUtils.formatDurationRemaining(3665), '1h 1m remaining');
    });

    test('formats timestamp as human-friendly short UTC date and time', () {
      final dtWithZeroMillis = DateTime.utc(2026, 10, 3, 10, 45);
      expect(
        FormattingUtils.formatTimestamp(dtWithZeroMillis),
        'Oct 3, 2026 · 10:45:00 UTC',
      );

      final dtWithExactSeconds = DateTime.utc(2026, 10, 3, 10, 45, 12);
      expect(
        FormattingUtils.formatTimestamp(dtWithExactSeconds),
        'Oct 3, 2026 · 10:45:12 UTC',
      );
    });
  });
}
