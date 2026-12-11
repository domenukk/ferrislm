import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';
import '../services/ferris_sound_effects.dart';

/// Floating damage, critical hit, and status condition popup entry.
@immutable
class PocketCombatFloater {
  final String text;
  final String? badgeText;
  final Color color;
  final bool isPlayerTarget;
  final DateTime createdAt;
  final Duration lifetime;
  final double scale;

  PocketCombatFloater({
    required this.text,
    this.badgeText,
    required this.color,
    required this.isPlayerTarget,
    DateTime? createdAt,
    this.lifetime = const Duration(milliseconds: 950),
    this.scale = 1.0,
  }) : createdAt = createdAt ?? DateTime.now();

  double get progress {
    final int elapsedMs = DateTime.now().difference(createdAt).inMilliseconds;
    return (elapsedMs / lifetime.inMilliseconds).clamp(0.0, 1.0);
  }

  bool get isExpired => progress >= 1.0;
}

/// Dynamic screen shake wrapper with retro CRT/LCD decaying vibration.
class PocketScreenShake extends StatefulWidget {
  final Widget child;
  final double shakeIntensity;
  final Key? shakeKey;

  const PocketScreenShake({
    super.key,
    required this.child,
    this.shakeIntensity = 0.0,
    this.shakeKey,
  });

  @override
  State<PocketScreenShake> createState() => _PocketScreenShakeState();
}

class _PocketScreenShakeState extends State<PocketScreenShake>
    with SingleTickerProviderStateMixin {
  late final AnimationController _controller;

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 280),
    );
    if (widget.shakeIntensity > 0.0) {
      _controller.forward(from: 0.0);
    }
  }

  @override
  void didUpdateWidget(covariant PocketScreenShake oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.shakeIntensity > 0.0 &&
        (widget.shakeIntensity != oldWidget.shakeIntensity ||
            widget.shakeKey != oldWidget.shakeKey)) {
      _controller.forward(from: 0.0);
    }
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (widget.shakeIntensity <= 0.0) {
      return widget.child;
    }
    return AnimatedBuilder(
      animation: _controller,
      builder: (context, child) {
        final double t = _controller.value;
        if (t >= 1.0) return child!;
        final double decay = 1.0 - t;
        final double amp = widget.shakeIntensity * decay * 7.5;
        final double dx = math.sin(t * math.pi * 10.0) * amp;
        final double dy = math.cos(t * math.pi * 8.0) * (amp * 0.7);
        return Transform.translate(
          offset: Offset(dx, dy),
          child: child,
        );
      },
      child: widget.child,
    );
  }
}

/// Floating combat popups overlay rendering rising damage numbers and badges.
class PocketCombatFloaterOverlay extends StatelessWidget {
  final List<PocketCombatFloater> floaters;
  final bool isLandscape;

  const PocketCombatFloaterOverlay({
    super.key,
    required this.floaters,
    this.isLandscape = false,
  });

  static const double _floaterVerticalStaggerPx = 26.0;

  @override
  Widget build(BuildContext context) {
    if (floaters.isEmpty) {
      return const SizedBox.shrink();
    }
    int playerIdx = 0;
    int enemyIdx = 0;
    final List<Widget> children = <Widget>[];
    for (final PocketCombatFloater floater in floaters) {
      final int stackIndex = floater.isPlayerTarget ? playerIdx++ : enemyIdx++;
      children.add(_buildSingleFloater(context, floater, stackIndex));
    }
    return IgnorePointer(
      child: Stack(children: children),
    );
  }

  Widget _buildSingleFloater(
    BuildContext context,
    PocketCombatFloater floater,
    int stackIndex,
  ) {
    final double p = floater.progress;
    final double opacity = (1.0 - p * p).clamp(0.0, 1.0);
    final double staggerOffset = stackIndex * _floaterVerticalStaggerPx;
    final double floatOffset = floater.isPlayerTarget
        ? (-32.0 * p - staggerOffset)
        : (-32.0 * p + staggerOffset);
    final double scale = floater.scale * (p < 0.2 ? 0.7 + p * 1.5 : 1.0);

    // Align toward enemy sprite (top right) or player sprite (bottom left)
    final Alignment baseAlign = floater.isPlayerTarget
        ? (isLandscape
            ? const Alignment(-0.45, 0.45)
            : const Alignment(-0.35, 0.52))
        : (isLandscape
            ? const Alignment(0.45, -0.45)
            : const Alignment(0.35, -0.42));

    return Align(
      alignment: baseAlign,
      child: Transform.translate(
        offset: Offset(0.0, floatOffset),
        child: Transform.scale(
          scale: scale,
          child: Opacity(
            opacity: opacity,
            child: Container(
              padding:
                  const EdgeInsets.symmetric(horizontal: 5.0, vertical: 2.0),
              decoration: BoxDecoration(
                color: const Color(0xFF101810),
                borderRadius: BorderRadius.circular(4.0),
                border: Border.all(color: floater.color, width: 1.5),
                boxShadow: <BoxShadow>[
                  BoxShadow(
                    color: floater.color.withValues(alpha: 0.45),
                    blurRadius: 4.0,
                    offset: const Offset(1.0, 1.5),
                  ),
                ],
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  if (floater.badgeText != null)
                    Padding(
                      padding: const EdgeInsets.only(bottom: 1.0),
                      child: Text(
                        floater.badgeText!,
                        style: TextStyle(
                          fontFamily: ThemeConstants.monospaceFontFamily,
                          fontFamilyFallback:
                              ThemeConstants.monospaceFontFallback,
                          fontSize: 8.5,
                          fontWeight: FontWeight.w900,
                          color: floater.color,
                          letterSpacing: 0.4,
                        ),
                      ),
                    ),
                  Text(
                    floater.text,
                    style: TextStyle(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontSize: 10.5,
                      fontWeight: FontWeight.w900,
                      color: floater.color,
                      letterSpacing: 0.5,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// Authentic 3-wobble CrabPod capture suspense overlay (`Wobble 1... 2... 3... Gotcha!`).
class PocketPodWobbleSuspenseOverlay extends StatefulWidget {
  final bool isSuccess;
  final String speciesName;
  final bool soundEnabled;
  final VoidCallback onFinished;

  const PocketPodWobbleSuspenseOverlay({
    super.key,
    required this.isSuccess,
    required this.speciesName,
    this.soundEnabled = true,
    required this.onFinished,
  });

  @override
  State<PocketPodWobbleSuspenseOverlay> createState() =>
      _PocketPodWobbleSuspenseOverlayState();
}

class _PocketPodWobbleSuspenseOverlayState
    extends State<PocketPodWobbleSuspenseOverlay>
    with SingleTickerProviderStateMixin {
  late final AnimationController _animController;
  int _wobbleStage = 0; // 0=throw, 1=wobble1, 2=wobble2, 3=wobble3, 4=resolved
  bool _isTestEnv = false;

  @override
  void initState() {
    super.initState();
    _isTestEnv =
        WidgetsBinding.instance.runtimeType.toString().contains('Test');
    _animController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 1450),
    );

    if (!_isTestEnv) {
      _animController.addListener(_onTick);
      _animController.forward().then((_) {
        if (mounted) {
          widget.onFinished();
        }
      });
    } else {
      // In tests, resolve immediately
      _wobbleStage = widget.isSuccess ? 4 : 5;
    }
  }

  void _onTick() {
    final double t = _animController.value;
    int nextStage = 0;
    if (t < 0.22) {
      nextStage = 0;
    } else if (t < 0.44) {
      nextStage = 1;
    } else if (t < 0.68) {
      nextStage = 2;
    } else if (t < 0.88) {
      nextStage = 3;
    } else {
      nextStage = widget.isSuccess ? 4 : 5;
    }

    if (nextStage != _wobbleStage) {
      setState(() {
        _wobbleStage = nextStage;
      });
      if (nextStage >= 1 && nextStage <= 3) {
        FerrisSoundEffectsService.instance.play(
          FerrisSoundCue.pocketPodWobble,
          enabled: widget.soundEnabled,
          isTestEnvironment: _isTestEnv,
        );
      }
    }
  }

  @override
  void dispose() {
    _animController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final String prompt = switch (_wobbleStage) {
      0 => '* CRAB-POD THROWN! *',
      1 => '* WOBBLE... *',
      2 => '* WOBBLE... WOBBLE... *',
      3 => '* WOBBLE... WOBBLE... HOLDING... *',
      4 => '★ GOTCHA! ${widget.speciesName.toUpperCase()} CAUGHT! ★',
      _ => '! OH NO! ${widget.speciesName.toUpperCase()} BROKE FREE !',
    };

    final Color bannerColor = _wobbleStage == 4
        ? const Color(0xFF16A34A)
        : (_wobbleStage == 5
            ? const Color(0xFFDC2626)
            : const Color(0xFF101810));

    return Positioned.fill(
      child: Container(
        color: const Color(0x66101810),
        alignment: Alignment.center,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            CustomPaint(
              size: const Size(80.0, 80.0),
              painter: _PocketPodSuspensePainter(
                stage: _wobbleStage,
                progress: _animController.value,
              ),
            ),
            const SizedBox(height: 12.0),
            Container(
              padding:
                  const EdgeInsets.symmetric(horizontal: 10.0, vertical: 4.0),
              decoration: BoxDecoration(
                color: const Color(0xFFEFF8E0),
                borderRadius: BorderRadius.circular(4.0),
                border: Border.all(color: bannerColor, width: 2.0),
                boxShadow: const <BoxShadow>[
                  BoxShadow(
                    color: Color(0xFF101810),
                    offset: Offset(2.0, 2.0),
                  ),
                ],
              ),
              child: Text(
                prompt,
                textAlign: TextAlign.center,
                style: TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 10.5,
                  fontWeight: FontWeight.w900,
                  color: bannerColor,
                  letterSpacing: 0.5,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

/// Custom painter for the rocking CrabPod and victory star / escape burst particles.
class _PocketPodSuspensePainter extends CustomPainter {
  final int stage;
  final double progress;

  const _PocketPodSuspensePainter({
    required this.stage,
    required this.progress,
  });

  static final Paint _outlinePaint = Paint()
    ..color = const Color(0xFF101810)
    ..style = PaintingStyle.stroke
    ..strokeWidth = 3.0;

  static final Paint _topPaint = Paint()
    ..color = const Color(0xFFE11D48)
    ..style = PaintingStyle.fill;

  static final Paint _botPaint = Paint()
    ..color = const Color(0xFFEFF8E0)
    ..style = PaintingStyle.fill;

  static final Paint _inkFillPaint = Paint()
    ..color = const Color(0xFF101810)
    ..style = PaintingStyle.fill;

  static final Paint _starPaint = Paint()
    ..color = const Color(0xFFFACC15)
    ..style = PaintingStyle.fill;

  static final Paint _buttonBgPaint = Paint()..style = PaintingStyle.fill;

  @override
  void paint(Canvas canvas, Size size) {
    final Offset center = Offset(size.width * 0.5, size.height * 0.5);
    final double radius = size.width * 0.35;

    // Rock angle based on stage
    double rockAngle = 0.0;
    if (stage == 1) {
      rockAngle = -0.32 * math.sin((progress - 0.22) / 0.22 * math.pi);
    } else if (stage == 2) {
      rockAngle = 0.32 * math.sin((progress - 0.44) / 0.24 * math.pi);
    } else if (stage == 3) {
      rockAngle = -0.20 * math.sin((progress - 0.68) / 0.20 * math.pi);
    }

    canvas.save();
    canvas.translate(center.dx, center.dy);
    canvas.rotate(rockAngle);

    // Top dome
    canvas.drawArc(
      Rect.fromCircle(center: Offset.zero, radius: radius),
      math.pi,
      math.pi,
      true,
      _topPaint,
    );
    // Bottom dome
    canvas.drawArc(
      Rect.fromCircle(center: Offset.zero, radius: radius),
      0.0,
      math.pi,
      true,
      _botPaint,
    );
    // Outline
    canvas.drawCircle(Offset.zero, radius, _outlinePaint);

    // Center band
    canvas.drawLine(Offset(-radius, 0.0), Offset(radius, 0.0), _outlinePaint);

    // Center latch button
    _buttonBgPaint.color =
        stage == 4 ? const Color(0xFFFACC15) : const Color(0xFFEFF8E0);
    canvas.drawCircle(Offset.zero, radius * 0.35, _buttonBgPaint);
    canvas.drawCircle(Offset.zero, radius * 0.35, _outlinePaint);
    canvas.drawCircle(
      Offset.zero,
      radius * 0.16,
      _inkFillPaint,
    );

    canvas.restore();

    // Victory star particles
    if (stage == 4) {
      for (int i = 0; i < 8; i++) {
        final double theta = i * (math.pi / 4.0);
        final double dist = radius * 1.55 + 4.0 * math.sin(theta * 2.0);
        final Offset starPos =
            center + Offset(math.cos(theta) * dist, math.sin(theta) * dist);
        canvas.drawCircle(starPos, 3.5, _starPaint);
      }
    }
  }

  @override
  bool shouldRepaint(covariant _PocketPodSuspensePainter oldDelegate) =>
      oldDelegate.stage != stage || oldDelegate.progress != progress;
}
