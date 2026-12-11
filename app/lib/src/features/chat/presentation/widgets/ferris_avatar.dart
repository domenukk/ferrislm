import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/models/ferris_mood.dart';
import '../../../../core/providers/ferris_mood_provider.dart';
import '../../../../core/widgets/animated_ferris_mascot.dart';
import 'ferris_avatar/ferris_avatar_aurora.dart';
import 'ferris_avatar/ferris_avatar_physics.dart';
import 'ferris_avatar/ferris_avatar_sparkles.dart';
import 'ferris_avatar/ferris_tap_animation_variant.dart';

export 'ferris_avatar/ferris_avatar_aurora.dart';
export 'ferris_avatar/ferris_avatar_physics.dart';
export 'ferris_avatar/ferris_avatar_sparkles.dart';
export 'ferris_avatar/ferris_tap_animation_variant.dart';

/// Interactive Assistant Mascot Avatar with C1-continuous spring-damper tap physics
/// (squash/wiggle, double-hop, crab scuttle, and 360° backflips), MoE chain light
/// effects, and a sustained happy state when tapped multiple times.
class FerrisAvatar extends ConsumerStatefulWidget {
  /// Diameter of the outer avatar container.
  final double size;

  /// Whether the assistant message is actively streaming tokens.
  final bool isStreaming;

  /// Whether this avatar belongs to the most recent assistant message.
  final bool isLatestAssistant;

  /// Optional custom tap callback.
  final VoidCallback? onTap;

  static const double defaultSize = 30.0;
  static const double mascotRatio = 0.94;
  static const int comboStreakThreshold = 3;
  static const int supernovaComboThreshold = 5;
  static const Duration comboResetTimeout = Duration(milliseconds: 2400);
  static const Duration sustainedHappyDuration = Duration(seconds: 30);

  const FerrisAvatar({
    super.key,
    this.size = defaultSize,
    this.isStreaming = false,
    this.isLatestAssistant = true,
    this.onTap,
  });

  @override
  ConsumerState<FerrisAvatar> createState() => _FerrisAvatarState();
}

class _FerrisAvatarState extends ConsumerState<FerrisAvatar>
    with TickerProviderStateMixin {
  late final AnimationController _physicsTicker;
  late final AnimationController _sparkleController;

  static const int _passiveStreamingTickMs = 64;
  static const double _passiveStreamingDtSeconds = 0.064;

  final AvatarSpringPhysics _physics = AvatarSpringPhysics();
  final ValueNotifier<int> _paintTick = ValueNotifier<int>(0);
  Duration? _lastTickElapsed;
  Timer? _passiveStreamingTimer;

  int _comboCount = 0;
  int _variantCounter = 0;
  FerrisTapAnimationVariant _activeVariant =
      FerrisTapAnimationVariant.squashWiggle;
  bool _isSustainedHappy = false;
  Timer? _comboTimer;
  Timer? _sustainedHappyTimer;
  Timer? _doubleHopSecondBounceTimer;
  List<SparkleParticle> _sparkles = const <SparkleParticle>[];

  bool get _isTestEnv {
    if (AnimatedFerrisMascot.debugForceAnimationInTests) {
      return false;
    }
    final type = WidgetsBinding.instance.runtimeType.toString();
    return type.contains('Test');
  }

  @override
  void initState() {
    super.initState();

    _physicsTicker = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 4000),
    )..addListener(_onPhysicsTick);

    if (!_isTestEnv && widget.isStreaming) {
      _syncAnimationDriver();
    }

    _sparkleController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: 650),
    );
  }

  bool get _disableAnimations =>
      mounted && (MediaQuery.maybeDisableAnimationsOf(context) ?? false);

  bool get _isInteractivePhysics =>
      AnimatedFerrisMascot.debugForceAnimationInTests ||
      _comboCount > 0 ||
      _isSustainedHappy;

  void _syncAnimationDriver() {
    if (_isTestEnv) return;
    if (_disableAnimations) {
      _passiveStreamingTimer?.cancel();
      _passiveStreamingTimer = null;
      if (_physicsTicker.isAnimating) {
        _physicsTicker.stop();
        _lastTickElapsed = null;
      }
      if (_sparkleController.isAnimating) {
        _sparkleController.stop();
      }
      return;
    }
    if (widget.isStreaming && !_isInteractivePhysics) {
      if (_physicsTicker.isAnimating) {
        _physicsTicker.stop();
        _lastTickElapsed = null;
      }
      _passiveStreamingTimer ??= Timer.periodic(
        const Duration(milliseconds: _passiveStreamingTickMs),
        (_) {
          if (!mounted) return;
          if (!widget.isStreaming || _isInteractivePhysics) {
            _syncAnimationDriver();
            return;
          }
          stepAvatarPhysics(_passiveStreamingDtSeconds);
          _paintTick.value++;
        },
      );
      return;
    }
    _passiveStreamingTimer?.cancel();
    _passiveStreamingTimer = null;
    if (!_physicsTicker.isAnimating) {
      _physicsTicker.repeat();
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _syncAnimationDriver();
  }

  @override
  void didUpdateWidget(covariant FerrisAvatar oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (_isTestEnv) return;
    if (widget.isStreaming != oldWidget.isStreaming) {
      _syncAnimationDriver();
    }
  }

  void _onPhysicsTick() {
    if (!mounted) return;
    final elapsed = _physicsTicker.lastElapsedDuration;
    double dt = 0.0166;
    if (elapsed != null && _lastTickElapsed != null) {
      final diffMicros = (elapsed - _lastTickElapsed!).inMicroseconds;
      if (diffMicros > 0 && diffMicros < 100000) {
        dt = diffMicros / 1000000.0;
      }
    }
    _lastTickElapsed = elapsed;
    stepAvatarPhysics(dt);
    final bool atRest = _physics.isAtRest(
      isStreaming: widget.isStreaming,
      comboCount: _comboCount,
    );
    if (atRest && _physicsTicker.isAnimating) {
      _physics.snapToRest();
      _physicsTicker.stop();
      _lastTickElapsed = null;
      _paintTick.value++;
      return;
    }
    _paintTick.value++;
  }

  /// Advances the continuous avatar spring-damper physics by [dt] seconds.
  void stepAvatarPhysics(double dt) {
    _physics.step(
      dt,
      isStreaming: widget.isStreaming,
      comboCount: _comboCount,
    );
  }

  @override
  void dispose() {
    _passiveStreamingTimer?.cancel();
    _passiveStreamingTimer = null;
    _comboTimer?.cancel();
    _sustainedHappyTimer?.cancel();
    _doubleHopSecondBounceTimer?.cancel();
    _physicsTicker.removeListener(_onPhysicsTick);
    _physicsTicker.dispose();
    _sparkleController.dispose();
    _paintTick.dispose();
    super.dispose();
  }

  void _handleTap() {
    _comboCount++;
    _variantCounter++;
    _comboTimer?.cancel();
    if (!_isTestEnv) {
      _comboTimer = Timer(FerrisAvatar.comboResetTimeout, () {
        if (mounted) {
          setState(() {
            _comboCount = 0;
          });
          _syncAnimationDriver();
        }
      });
    }

    // Cycle through the varied tap animations using smooth velocity impulses
    const variants = FerrisTapAnimationVariant.values;
    _activeVariant = variants[(_variantCounter - 1) % variants.length];
    final double dirSign = _variantCounter.isEven ? 1.0 : -1.0;

    _physics.applyVariantImpulse(_activeVariant, dirSign: dirSign);

    if (_activeVariant == FerrisTapAnimationVariant.doubleHop) {
      _doubleHopSecondBounceTimer?.cancel();
      if (!_isTestEnv) {
        _doubleHopSecondBounceTimer = Timer(
          const Duration(milliseconds: 190),
          () {
            if (mounted) {
              _physics.applyDoubleHopSecondBounce();
            }
          },
        );
      }
    }

    // If tapped enough times, keep Ferris in a sustained happy mood for a while!
    if (_comboCount >= FerrisAvatar.comboStreakThreshold) {
      _isSustainedHappy = true;
      _sustainedHappyTimer?.cancel();
      if (!_isTestEnv) {
        _sustainedHappyTimer = Timer(FerrisAvatar.sustainedHappyDuration, () {
          if (mounted) {
            setState(() {
              _isSustainedHappy = false;
            });
            _syncAnimationDriver();
          }
        });
      }
    }

    // Haptics based on combo level
    if (!_isTestEnv) {
      if (_comboCount >= FerrisAvatar.supernovaComboThreshold) {
        HapticFeedback.heavyImpact();
      } else if (_comboCount >= FerrisAvatar.comboStreakThreshold) {
        HapticFeedback.mediumImpact();
      } else {
        HapticFeedback.lightImpact();
      }
    }

    // Trigger mood provider play (which also enters sustained happy after 3+ taps)
    try {
      ref.read(ferrisMoodProvider.notifier).triggerInteractivePlay();
    } on StateError catch (err, stackTrace) {
      debugPrint(
        '[FerrisAvatar] triggerInteractivePlay StateError: $err\n$stackTrace',
      );
    }

    _sparkles = generateAvatarSparkles();

    if (!_isTestEnv && !_disableAnimations) {
      _passiveStreamingTimer?.cancel();
      _passiveStreamingTimer = null;
      if (!_physicsTicker.isAnimating) {
        _physicsTicker.repeat();
      }
      _sparkleController.forward(from: 0.0);
    }

    if (mounted) {
      setState(() {});
    }
    widget.onTap?.call();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final mascotSize = widget.size * FerrisAvatar.mascotRatio;

    final FerrisMood? effectiveMoodOverride = _resolveEffectiveMoodOverride();

    return RepaintBoundary(
      child: SizedBox(
        width: widget.size,
        height: widget.size,
        child: Stack(
          clipBehavior: Clip.none,
          alignment: Alignment.center,
          children: <Widget>[
            // Radial Sparkle Particle Burst
            Positioned(
              left: -widget.size * 0.5,
              top: -widget.size * 0.5,
              width: widget.size * 2.0,
              height: widget.size * 2.0,
              child: IgnorePointer(
                child: RepaintBoundary(
                  child: AnimatedBuilder(
                    animation: _sparkleController,
                    builder: (BuildContext context, Widget? _) {
                      final double progress = _sparkleController.value;
                      if (_sparkles.isEmpty ||
                          progress <= 0.0 ||
                          progress >= 1.0) {
                        return const SizedBox.shrink();
                      }
                      return CustomPaint(
                        size: Size(widget.size * 2.0, widget.size * 2.0),
                        painter: SparkleBurstPainter(
                          particles: _sparkles,
                          progress: progress,
                        ),
                      );
                    },
                  ),
                ),
              ),
            ),
            // Mascot Container with C1-Continuous Spring-Damper Physics & Chain Aurora Light
            Semantics(
              button: true,
              label: ToolActionConstants.ferrisMascotAvatarLabel,
              onTap: _handleTap,
              child: GestureDetector(
                key: const Key(ToolActionConstants.ferrisAvatarTapKey),
                onTap: _handleTap,
                behavior: HitTestBehavior.opaque,
                child: RepaintBoundary(
                  child: AnimatedBuilder(
                    animation: _paintTick,
                    builder: (BuildContext context, Widget? child) =>
                        _buildPhysicsContainer(theme, child),
                    child: Center(
                      child: AnimatedFerrisMascot(
                        size: mascotSize,
                        moodOverride: effectiveMoodOverride,
                        showGlow: widget.isStreaming,
                        enableTapToPlay: false,
                        animateWhenIdle: widget.isStreaming,
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  FerrisMood? _resolveEffectiveMoodOverride() {
    bool providerSustainedHappy = false;
    try {
      providerSustainedHappy = ref.watch(
        ferrisMoodProvider.select((s) => s.isSustainedHappy),
      );
    } on StateError catch (err, stackTrace) {
      debugPrint(
        '[FerrisAvatar] ferrisMoodProvider watch StateError: $err\n$stackTrace',
      );
      providerSustainedHappy = false;
    }

    final bool isHappyActive = _isSustainedHappy ||
        providerSustainedHappy ||
        _comboCount >= FerrisAvatar.comboStreakThreshold;

    if (widget.isStreaming) {
      return FerrisMood.streaming;
    }
    if (isHappyActive || _comboCount > 0) {
      return FerrisMood.responseArrived;
    }
    if (widget.isLatestAssistant) {
      return null;
    }
    return FerrisMood.idle;
  }

  Widget _buildPhysicsContainer(ThemeData theme, Widget? child) {
    final double auroraT = _physics.chainAuroraIntensity.clamp(0.0, 1.0);

    return Transform(
      transform: Matrix4.identity()
        ..translate(_physics.dx, _physics.dy)
        ..rotateZ(_physics.rollAngle + _physics.tiltAngle)
        ..scale(_physics.scaleX, _physics.scaleY),
      alignment: Alignment.center,
      child: CustomPaint(
        foregroundPainter: ChainAuroraArcPainter(
          intensity: auroraT,
          phase: _physics.auroraPhase,
        ),
        child: SizedBox(
          width: widget.size,
          height: widget.size,
          child: child,
        ),
      ),
    );
  }
}
