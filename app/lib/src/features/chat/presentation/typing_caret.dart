import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/app_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';

/// Animated live typing caret indicator shown during active streaming tokens.
class TypingCaret extends StatefulWidget {
  const TypingCaret({super.key});

  @override
  State<TypingCaret> createState() => _TypingCaretState();
}

class _TypingCaretState extends State<TypingCaret> {
  static const int _tickIntervalMs = 64;

  final ValueNotifier<double> _opacity = ValueNotifier<double>(1.0);
  Timer? _blinkTimer;
  double _phase = 0.0;

  bool get _shouldDisableAnimation {
    final bool reducedMotion =
        MediaQuery.maybeOf(context)?.disableAnimations ?? false;
    final bool isTest =
        WidgetsBinding.instance.runtimeType.toString().contains('Test');
    return reducedMotion || isTest;
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_shouldDisableAnimation) {
      _blinkTimer?.cancel();
      _blinkTimer = null;
      _opacity.value = 1.0;
    } else if (_blinkTimer == null) {
      final int halfPeriodMs = AppConstants.caretBlinkPeriodMs;
      final double step =
          halfPeriodMs > 0 ? (_tickIntervalMs / (halfPeriodMs * 2)) : 0.05;
      _blinkTimer = Timer.periodic(
        const Duration(milliseconds: _tickIntervalMs),
        (_) {
          if (!mounted) return;
          _phase = (_phase + step) % 1.0;
          _opacity.value = 0.5 + 0.5 * math.cos(_phase * 2.0 * math.pi);
        },
      );
    }
  }

  @override
  void dispose() {
    _blinkTimer?.cancel();
    _blinkTimer = null;
    _opacity.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final Widget caret = Container(
      width: ThemeConstants.typingCaretWidth,
      height: ThemeConstants.typingCaretHeight,
      margin: const EdgeInsets.only(left: LayoutConstants.spacingMicro),
      color: theme.colorScheme.primary,
    );

    if (_shouldDisableAnimation) {
      return caret;
    }

    return RepaintBoundary(
      child: ValueListenableBuilder<double>(
        valueListenable: _opacity,
        builder: (BuildContext context, double opacity, Widget? child) {
          return Opacity(opacity: opacity, child: child);
        },
        child: caret,
      ),
    );
  }
}
