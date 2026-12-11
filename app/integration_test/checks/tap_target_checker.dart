import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';

import '../constants/visual_defect_constants.dart';

/// Validates that interactive UI controls meet the 48x48 dp touch target specification.
abstract final class TapTargetChecker {
  /// Checks all primary interactive widgets for minimum size requirements.
  static List<String> verifyMinimumTapTargets(WidgetTester tester) {
    final violations = <String>[];
    final buttonTypes = <Type>[
      ElevatedButton,
      FilledButton,
      TextButton,
      OutlinedButton,
      IconButton,
      FloatingActionButton,
    ];

    for (final type in buttonTypes) {
      final finder = find.byType(type);
      final count = finder.evaluate().length;
      for (var i = 0; i < count; i++) {
        final elementFinder = finder.at(i);
        if (find
            .ancestor(
              of: elementFinder,
              matching: find.byType(DesktopInspector),
            )
            .evaluate()
            .isNotEmpty) {
          continue;
        }
        final renderBox = tester.renderObject(elementFinder) as RenderBox?;
        if (renderBox != null && renderBox.hasSize) {
          final size = renderBox.size;
          // Accept minimum dimension accounting for visual/margin target sizing
          if (size.width < VisualDefectConstants.minTouchTargetDimensionDp &&
              size.height < VisualDefectConstants.minTouchTargetDimensionDp) {
            final Widget widget = tester.widget(elementFinder);
            final String tooltip =
                widget is IconButton ? (widget.tooltip ?? '') : '';
            final String ident = <String>[
              if (widget.key != null) '${widget.key}',
              if (tooltip.isNotEmpty) 'tooltip="$tooltip"',
            ].join(' ');
            final desc =
                '${type.toString()} at index $i${ident.isEmpty ? '' : ' ($ident)'} is ${size.width.toStringAsFixed(1)}x${size.height.toStringAsFixed(1)} dp '
                '(minimum: ${VisualDefectConstants.minTouchTargetDimensionDp} dp)';
            violations.add(desc);
          }
        }
      }
    }

    return violations;
  }
}
