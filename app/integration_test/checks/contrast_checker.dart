import 'dart:math' as math;
import 'dart:ui';

import '../constants/visual_defect_constants.dart';

/// Evaluates WCAG AA relative luminance and color contrast ratios.
abstract final class ContrastChecker {
  /// Computes sRGB linearized channel component.
  static double linearizeComponent(double channelValue) {
    if (channelValue <= 0.04045) {
      return channelValue / 12.92;
    }
    return math.pow((channelValue + 0.055) / 1.055, 2.4).toDouble();
  }

  /// Computes relative luminance from sRGB [Color] per WCAG 2.1 specs.
  static double relativeLuminance(Color color) {
    final r = linearizeComponent(color.red / 255.0);
    final g = linearizeComponent(color.green / 255.0);
    final b = linearizeComponent(color.blue / 255.0);
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }

  /// Computes the contrast ratio between two colors (ranging from 1.0 to 21.0).
  static double contrastRatio(Color foreground, Color background) {
    final lum1 = relativeLuminance(foreground);
    final lum2 = relativeLuminance(background);
    final lighter = math.max(lum1, lum2);
    final darker = math.min(lum1, lum2);
    return (lighter + 0.05) / (darker + 0.05);
  }

  /// Validates whether a color pair passes WCAG AA for given font size & weight.
  static bool passesWcagAA(
    Color foreground,
    Color background, {
    double fontSize = 14.0,
    bool isBold = false,
  }) {
    final ratio = contrastRatio(foreground, background);
    final isLargeText = fontSize >=
            VisualDefectConstants.largeTextThresholdPt ||
        (isBold && fontSize >= VisualDefectConstants.largeTextBoldThresholdPt);

    final minRatio = isLargeText
        ? VisualDefectConstants.wcagLargeTextMinContrast
        : VisualDefectConstants.wcagNormalTextMinContrast;

    return ratio >= minRatio;
  }
}
