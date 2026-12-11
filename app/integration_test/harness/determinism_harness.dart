import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import '../constants/viewport_constants.dart';
import 'virtual_clock.dart';

/// Test environment harness guaranteeing bit-level deterministic execution.
class DeterminismHarness {
  final VirtualClock clock;

  DeterminismHarness({VirtualClock? clock}) : clock = clock ?? VirtualClock();

  /// Configures viewport dimensions, pixel ratio, and text scale on [tester].
  void configureViewport(
    WidgetTester tester, {
    required Size size,
    double pixelRatio = ViewportConstants.standardPixelRatio,
    double textScale = ViewportConstants.standardTextScale,
  }) {
    tester.view.physicalSize = Size(
      size.width * pixelRatio,
      size.height * pixelRatio,
    );
    tester.view.devicePixelRatio = pixelRatio;
    tester.platformDispatcher.textScaleFactorTestValue = textScale;
  }

  /// Sets desktop viewport (1280x800).
  void setDesktopViewport(
    WidgetTester tester, {
    double pixelRatio = ViewportConstants.standardPixelRatio,
    double textScale = ViewportConstants.standardTextScale,
  }) {
    configureViewport(
      tester,
      size: ViewportConstants.desktopSize,
      pixelRatio: pixelRatio,
      textScale: textScale,
    );
  }

  /// Sets tablet viewport (820x1180).
  void setTabletViewport(
    WidgetTester tester, {
    double pixelRatio = ViewportConstants.standardPixelRatio,
    double textScale = ViewportConstants.standardTextScale,
  }) {
    configureViewport(
      tester,
      size: ViewportConstants.tabletSize,
      pixelRatio: pixelRatio,
      textScale: textScale,
    );
  }

  /// Sets mobile phone viewport (390x844).
  void setMobileViewport(
    WidgetTester tester, {
    double pixelRatio = ViewportConstants.standardPixelRatio,
    double textScale = ViewportConstants.standardTextScale,
  }) {
    configureViewport(
      tester,
      size: ViewportConstants.mobileSize,
      pixelRatio: pixelRatio,
      textScale: textScale,
    );
  }

  /// Wraps [child] in deterministic animations-disabled and text-scaled [MediaQuery].
  Widget wrapWithDeterministicEnvironment({
    required Widget child,
    required Size size,
    ThemeMode themeMode = ThemeMode.light,
    double textScale = ViewportConstants.standardTextScale,
  }) {
    return MediaQuery(
      data: MediaQueryData(
        size: size,
        devicePixelRatio: ViewportConstants.standardPixelRatio,
        textScaler: TextScaler.linear(textScale),
        disableAnimations: true,
        platformBrightness:
            themeMode == ThemeMode.dark ? Brightness.dark : Brightness.light,
      ),
      child: child,
    );
  }

  /// Waits until scheduled frames and microtasks have settled deterministically.
  Future<void> settleUI(
    WidgetTester tester, {
    Duration timeout = ViewportConstants.maxSettleTimeout,
  }) async {
    await tester.pump();
    await tester.pump(ViewportConstants.frameIdleDuration);
    clock.advanceBy(ViewportConstants.frameIdleDuration);
  }

  /// Resets test viewport to platform defaults after test completion.
  void resetViewport(WidgetTester tester) {
    tester.view.resetPhysicalSize();
    tester.view.resetDevicePixelRatio();
    tester.platformDispatcher.clearTextScaleFactorTestValue();
  }
}
