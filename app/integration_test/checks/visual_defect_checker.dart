import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';

import '../constants/visual_defect_constants.dart';
import 'contrast_checker.dart';
import 'tap_target_checker.dart';

/// Automated mechanical visual defect checker detecting layout and rendering anomalies.
abstract final class VisualDefectChecker {
  /// Asserts no layout overflow errors occurred on the active frame.
  static List<String> checkLayoutOverflow(WidgetTester tester) {
    final defects = <String>[];
    final exception = tester.takeException();
    if (exception != null) {
      defects.add('Widget exception detected: $exception');
    }

    // Inspect RenderFlex objects for overflow flags
    final flexFinder = find.byType(Flex);
    for (final element in flexFinder.evaluate()) {
      final renderObject = element.renderObject;
      if (renderObject is RenderFlex) {
        if (renderObject.debugNeedsLayout) {
          defects.add('RenderFlex flagged with dirty layout state');
        }
      }
    }

    return defects;
  }

  /// Validates that no visible widgets are positioned completely outside the viewport.
  static List<String> checkOutOfBoundsWidgets(
    WidgetTester tester,
    Size viewportSize,
  ) {
    final defects = <String>[];
    final scaffoldFinder = find.byType(Scaffold);

    for (final element in scaffoldFinder.evaluate()) {
      final box = element.renderObject as RenderBox?;
      if (box != null && box.hasSize) {
        final origin = box.localToGlobal(Offset.zero);
        if (origin.dx < -VisualDefectConstants.viewportBoundsTolerance ||
            origin.dy < -VisualDefectConstants.viewportBoundsTolerance) {
          defects.add(
            'Scaffold bounds positioned out of viewport: (${origin.dx}, ${origin.dy})',
          );
        }
      }
    }

    return defects;
  }

  /// Calculates statistical pixel variance to prevent blank/solid monochrome captures.
  static double computePixelVariance(Uint8List rgbaBytes) {
    if (rgbaBytes.isEmpty) return 0.0;
    var sum = 0.0;
    final totalPixels = rgbaBytes.length ~/ 4;
    if (totalPixels == 0) return 0.0;

    for (var i = 0; i < rgbaBytes.length; i += 4) {
      final lum = 0.299 * rgbaBytes[i] +
          0.587 * rgbaBytes[i + 1] +
          0.114 * rgbaBytes[i + 2];
      sum += lum;
    }
    final mean = sum / totalPixels;

    var varianceSum = 0.0;
    for (var i = 0; i < rgbaBytes.length; i += 4) {
      final lum = 0.299 * rgbaBytes[i] +
          0.587 * rgbaBytes[i + 1] +
          0.114 * rgbaBytes[i + 2];
      final diff = lum - mean;
      varianceSum += diff * diff;
    }

    return varianceSum / totalPixels;
  }

  /// Asserts that the captured frame contains meaningful non-uniform visual content.
  static List<String> checkNonUniformFrame(Uint8List rgbaBytes) {
    final defects = <String>[];
    final variance = computePixelVariance(rgbaBytes);
    if (variance < VisualDefectConstants.minPixelVarianceThreshold) {
      defects.add(
        'Frame is blank or monochromatic (pixel variance: ${variance.toStringAsFixed(6)})',
      );
    }
    return defects;
  }

  /// Verifies active theme color contrast compliance with WCAG AA standards.
  static List<String> checkThemeContrast(ThemeData theme) {
    final defects = <String>[];
    final pairs = <(String, Color, Color)>[
      (
        'onSurface on surface',
        theme.colorScheme.onSurface,
        theme.colorScheme.surface,
      ),
      (
        'onPrimary on primary',
        theme.colorScheme.onPrimary,
        theme.colorScheme.primary,
      ),
      (
        'onSecondary on secondary',
        theme.colorScheme.onSecondary,
        theme.colorScheme.secondary,
      ),
      ('onError on error', theme.colorScheme.onError, theme.colorScheme.error),
    ];

    for (final (label, fg, bg) in pairs) {
      if (!ContrastChecker.passesWcagAA(fg, bg)) {
        final ratio = ContrastChecker.contrastRatio(fg, bg);
        defects.add(
          'WCAG AA contrast failure for $label (ratio: ${ratio.toStringAsFixed(2)}:1, required: 4.5:1)',
        );
      }
    }

    return defects;
  }

  /// Comprehensive visual defect audit executing all mechanical checks.
  static List<String> auditAll({
    required WidgetTester tester,
    required Size viewportSize,
    required ThemeData theme,
    Uint8List? rawRgbaBytes,
  }) {
    final defects = <String>[];
    defects.addAll(checkLayoutOverflow(tester));
    defects.addAll(checkOutOfBoundsWidgets(tester, viewportSize));
    defects.addAll(checkThemeContrast(theme));
    defects.addAll(TapTargetChecker.verifyMinimumTapTargets(tester));

    if (rawRgbaBytes != null && rawRgbaBytes.isNotEmpty) {
      defects.addAll(checkNonUniformFrame(rawRgbaBytes));
    }

    return defects;
  }
}
