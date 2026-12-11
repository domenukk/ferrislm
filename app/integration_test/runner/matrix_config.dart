import 'package:flutter/material.dart';

import '../constants/viewport_constants.dart';

/// Single test matrix permutation of breakpoint, theme mode, and text scaling factor.
class MatrixPermutation {
  final String breakpointName;
  final Size viewportSize;
  final ThemeMode themeMode;
  final double textScale;

  const MatrixPermutation({
    required this.breakpointName,
    required this.viewportSize,
    required this.themeMode,
    required this.textScale,
  });

  String get themeName => themeMode == ThemeMode.dark
      ? ViewportConstants.themeDark
      : ViewportConstants.themeLight;
}

/// Helper building matrix permutations across all device viewports, themes, and scales.
abstract final class MatrixConfig {
  /// Standard smoke test permutations (representative sample).
  static const List<MatrixPermutation> smokeMatrix = <MatrixPermutation>[
    MatrixPermutation(
      breakpointName: ViewportConstants.breakpointDesktop,
      viewportSize: ViewportConstants.desktopSize,
      themeMode: ThemeMode.light,
      textScale: ViewportConstants.standardTextScale,
    ),
    MatrixPermutation(
      breakpointName: ViewportConstants.breakpointTablet,
      viewportSize: ViewportConstants.tabletSize,
      themeMode: ThemeMode.dark,
      textScale: ViewportConstants.standardTextScale,
    ),
    MatrixPermutation(
      breakpointName: ViewportConstants.breakpointMobile,
      viewportSize: ViewportConstants.mobileSize,
      themeMode: ThemeMode.light,
      textScale: ViewportConstants.largeTextScale,
    ),
  ];

  /// Exhaustive matrix permutations (3 breakpoints x 2 themes x 2 scales = 12 cells).
  static List<MatrixPermutation> fullMatrix() {
    final list = <MatrixPermutation>[];
    const breakpoints = <(String, Size)>[
      (ViewportConstants.breakpointDesktop, ViewportConstants.desktopSize),
      (ViewportConstants.breakpointTablet, ViewportConstants.tabletSize),
      (ViewportConstants.breakpointMobile, ViewportConstants.mobileSize),
    ];
    const themes = <ThemeMode>[ThemeMode.light, ThemeMode.dark];
    const scales = <double>[
      ViewportConstants.standardTextScale,
      ViewportConstants.largeTextScale,
    ];

    for (final (name, size) in breakpoints) {
      for (final theme in themes) {
        for (final scale in scales) {
          list.add(
            MatrixPermutation(
              breakpointName: name,
              viewportSize: size,
              themeMode: theme,
              textScale: scale,
            ),
          );
        }
      }
    }

    return list;
  }
}
