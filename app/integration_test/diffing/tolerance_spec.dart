import '../constants/diff_constants.dart';

/// Named per-check tolerance specification for image comparison.
class ToleranceSpec {
  final String name;
  final double maxDiffFraction;
  final int maxChannelDelta;

  const ToleranceSpec({
    required this.name,
    required this.maxDiffFraction,
    this.maxChannelDelta = DiffConstants.maxAcceptableChannelDelta,
  });

  /// 0% tolerance — exact byte-for-byte pixel match required.
  const ToleranceSpec.strict()
      : name = DiffConstants.toleranceStrict,
        maxDiffFraction = DiffConstants.strictToleranceMaxDiffFraction,
        maxChannelDelta = 0;

  /// Standard tolerance allowing up to 1% anti-aliasing / font raster variance.
  const ToleranceSpec.standard()
      : name = DiffConstants.toleranceStandard,
        maxDiffFraction = DiffConstants.standardToleranceMaxDiffFraction,
        maxChannelDelta = DiffConstants.maxAcceptableChannelDelta;

  /// Relaxed tolerance for complex dynamic visual layouts (up to 5%).
  const ToleranceSpec.relaxed()
      : name = DiffConstants.toleranceRelaxed,
        maxDiffFraction = DiffConstants.relaxedToleranceMaxDiffFraction,
        maxChannelDelta = DiffConstants.maxAcceptableChannelDelta;

  /// Structural layout-only tolerance (up to 10%).
  const ToleranceSpec.layoutOnly()
      : name = DiffConstants.toleranceLayoutOnly,
        maxDiffFraction = DiffConstants.layoutToleranceMaxDiffFraction,
        maxChannelDelta = DiffConstants.maxAcceptableChannelDelta;
}
