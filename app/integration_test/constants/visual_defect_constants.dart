/// Visual defect detection constants and threshold limits.
abstract final class VisualDefectConstants {
  // WCAG AA Accessibility Contrast Ratios
  static const double wcagNormalTextMinContrast = 4.5;
  static const double wcagLargeTextMinContrast = 3.0;
  static const double largeTextThresholdPt = 18.0;
  static const double largeTextBoldThresholdPt = 14.0;

  // Minimum Interactive Touch Target Size (Material / A11y Guidelines)
  static const double minTouchTargetDimensionDp = 48.0;

  // Visual Defect Indicator Maximum Allowed (Overflow Yellow/Black Tape)
  static const int maxOverflowIndicatorsAllowed = 0;

  // Uniformity & Blank Frame Detection Limits
  static const double minPixelVarianceThreshold = 0.0001;
  static const double minColorVariationRatio = 0.01;

  // Max Viewport Bounds Overflow Margin (in dp)
  static const double viewportBoundsTolerance = 1.0;

  // Maximum Frame Raster/Paint Budget
  static const Duration maxFramePaintBudget = Duration(milliseconds: 17);
}
