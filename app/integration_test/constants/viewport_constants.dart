import 'dart:ui';

/// Deterministic viewport dimensions, breakpoint thresholds, and text scales.
abstract final class ViewportConstants {
  // Fixed Viewport Sizes
  static const Size desktopSize = Size(1280.0, 800.0);
  static const Size tabletSize = Size(820.0, 1180.0);
  static const Size mobileSize = Size(390.0, 844.0);

  // Breakpoint Width Limits
  static const double phoneBreakpoint = 600.0;
  static const double tabletBreakpoint = 1000.0;

  // Device Pixel Ratios
  static const double standardPixelRatio = 1.0;
  static const double retinaPixelRatio = 2.0;

  // Text Scaling Factors
  static const double standardTextScale = 1.0;
  static const double largeTextScale = 2.0;

  // Animation & Clock Settling
  static const Duration frameIdleDuration = Duration(milliseconds: 50);
  static const Duration maxSettleTimeout = Duration(seconds: 5);
  static const Duration virtualStepDelay = Duration(milliseconds: 100);

  // Breakpoint Enum / Name Constants
  static const String breakpointDesktop = 'desktop';
  static const String breakpointTablet = 'tablet';
  static const String breakpointMobile = 'mobile';

  // Theme Names
  static const String themeLight = 'light';
  static const String themeDark = 'dark';
}
