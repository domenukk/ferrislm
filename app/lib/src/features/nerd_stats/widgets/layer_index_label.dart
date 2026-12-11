import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:flutter/material.dart';

/// Fixed-width monospace `L00`-style decoder layer label shared by the expert
/// heatmap rows and the per-layer timing rows.
class LayerIndexLabel extends StatelessWidget {
  /// Creates a layer label for the 0-based [layerIndex].
  const LayerIndexLabel({
    super.key,
    required this.layerIndex,
    this.width = defaultWidth,
  });

  /// Default column width reserved for the label.
  static const double defaultWidth = 34.0;

  /// Minimum digit count of the zero-padded index (`L07`, `L12`).
  static const int _indexDigits = 2;

  /// 0-based decoder layer index.
  final int layerIndex;

  /// Column width reserved for the label.
  final double width;

  /// Formats [layerIndex] as a zero-padded `L00` label.
  static String format(int layerIndex) =>
      'L${layerIndex.toString().padLeft(_indexDigits, '0')}';

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return SizedBox(
      width: width,
      child: Text(
        format(layerIndex),
        style: theme.textTheme.labelSmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}
