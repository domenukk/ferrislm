import 'package:ferrislm_app/src/core/utils/formatting_utils.dart';

/// Formats [MessageStats] scalars for display, returning `null` whenever the
/// backend did not report the value so callers render an explicit placeholder
/// instead of a fabricated `0`.
abstract final class TurnStatsFormatting {
  /// Fraction digits for the TTFT readout.
  static const int _ttftFractionDigits = 1;

  /// Unit suffix for millisecond readouts.
  static const String _millisecondsUnit = 'ms';

  /// Noun for the experts-loaded-from-disk readout.
  static const String _expertsUnit = 'experts';

  /// Human-readable byte count, or `null` when [bytes] was not reported.
  static String? bytes(int? bytes) =>
      bytes == null ? null : FormattingUtils.formatBytes(bytes);

  /// `N experts` label, or `null` when [count] was not reported.
  static String? expertCount(int? count) =>
      count == null ? null : '$count $_expertsUnit';

  /// Decode throughput readout, or `null` when the rate is unknown (`<= 0`).
  static String? tokensPerSecond(double tokensPerSecond) => tokensPerSecond > 0
      ? FormattingUtils.formatTokensPerSecond(tokensPerSecond)
      : null;

  /// Time-to-first-token readout, or `null` when unknown (`<= 0`).
  static String? ttft(double ttftMs) => ttftMs > 0
      ? '${ttftMs.toStringAsFixed(_ttftFractionDigits)} $_millisecondsUnit'
      : null;
}
