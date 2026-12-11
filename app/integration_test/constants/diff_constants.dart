/// Image diffing tolerances, colors, and dimensional limits.
abstract final class DiffConstants {
  // Named Per-Check Tolerance Specs
  static const String toleranceStrict = 'strict';
  static const String toleranceStandard = 'standard';
  static const String toleranceRelaxed = 'relaxed';
  static const String toleranceLayoutOnly = 'layout_only';

  // Tolerance Values (Fraction of Discrepant Pixels)
  static const double strictToleranceMaxDiffFraction = 0.0;
  static const double standardToleranceMaxDiffFraction = 0.03;
  static const double relaxedToleranceMaxDiffFraction = 0.05;
  static const double layoutToleranceMaxDiffFraction = 0.10;

  // Max Channel Value Difference (0-255) Before Pixel is Flagged
  static const int maxAcceptableChannelDelta = 16;

  // Diff Highlight Color Components (RGBA)
  static const int highlightRed = 255;
  static const int highlightGreen = 0;
  static const int highlightBlue = 128;
  static const int highlightAlpha = 255;

  // Triptych Border & Spacing
  static const int triptychDividerWidthPx = 4;
  static const int dividerRed = 80;
  static const int dividerGreen = 80;
  static const int dividerBlue = 80;
  static const int dividerAlpha = 255;

  // Maximum Image Resolution Guard
  static const int maxImageDimensionPx = 2048;
}
