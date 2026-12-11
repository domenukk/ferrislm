import 'dart:async';

import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../constants/app_constants.dart';
import '../models/ferris_mood.dart';
import '../providers/ferris_mood_provider.dart';
import 'ferris_mascot_painter.dart';

export 'ferris_mascot_painter.dart';

/// Interactive hardware-accelerated vector mascot widget for FerrisLM.
///
/// Features real forward kinematics where Ferris's left and right pincer tips
/// physically anchor and drive the endpoints of the 8-node catenary MoE AI
/// Attention Chain, plus secret easter-egg animations:
/// - **Supernova Orb Glow**: Blazing plasma shockwaves, lightning arcs from the
///   orb to Ferris's claws, and starry '✦ ✦' eyes.
/// - **Slinky Wave Cascade**: Claws tilt the chain like a ramp to roll and flick
///   the glowing token orb into a high arc.
/// - **Crab Rave Scuttle**: Side-to-side scuttle with snapping pincers and an
///   equalizer chain wave.
class AnimatedFerrisMascot extends ConsumerStatefulWidget {
  /// Logical width and height of the mascot canvas.
  final double size;

  /// Optional mood override. If null, watches [ferrisMoodProvider].
  final FerrisMood? moodOverride;

  /// Optional secret mode override. If null, watches [ferrisMoodProvider].
  final FerrisSecretMode? secretModeOverride;

  /// Optional cosmetic loadout override (for live wardrobe previews).
  /// If null, uses the equipped cosmetics from [ferrisMoodProvider].
  final FerrisCosmeticLoadout? cosmeticsOverride;

  /// Whether to display an ambient brand glow behind the mascot.
  final bool showGlow;

  /// Optional custom glow color override.
  final Color? glowColor;

  /// Whether tapping the mascot triggers an interactive secret play reaction.
  final bool enableTapToPlay;

  /// Whether the mascot should run its continuous 60fps breathing loop even
  /// when its mood is [FerrisMood.idle]. Defaults to `true` for hero/header
  /// mascots; set to `false` on historical message list avatars to avoid
  /// continuous off-screen/historical vsync ticks.
  final bool animateWhenIdle;

  /// Whether this mascot animates at all.
  ///
  /// Set to `false` for thumbnails rendered in bulk — wardrobe cosmetic grids
  /// and save-slot cards put dozens of mascots on screen at once, and giving
  /// each one its own vsync ticker drops the whole screen's frame rate. A
  /// static mascot still paints its full cosmetic loadout, just frozen on a
  /// flattering frame.
  final bool isAnimated;

  /// Test override flag allowing unit tests to force continuous ticker animation.
  static bool debugForceAnimationInTests = false;

  static final Set<Object> _activeAnimatingInstances = <Object>{};

  /// Number of currently animating [AnimatedFerrisMascot] tickers.
  static int get debugActiveAnimatingCount => _activeAnimatingInstances.length;

  /// Frame the painter is frozen on when [isAnimated] is `false`.
  static const double _staticPreviewPhase = 0.32;
  static const int _loopDurationMs = 5000;
  static const double _defaultFrameDtSeconds = 0.0166;
  static const double _staticBootstrapDtSeconds = 0.016;
  static const int _maxValidDtMicros = 200000;
  static const double _microsPerSecond = 1000000.0;
  static const double _supernovaGlowAlpha = 0.55;
  static const double _defaultGlowAlpha = 0.28;
  static const String _mascotSemanticsLabel = 'FerrisLM Mascot';
  static const String _testBindingMarker = 'Test';

  const AnimatedFerrisMascot({
    super.key,
    this.size = 64.0,
    this.moodOverride,
    this.secretModeOverride,
    this.cosmeticsOverride,
    this.showGlow = false,
    this.glowColor,
    this.enableTapToPlay = true,
    this.animateWhenIdle = true,
    this.isAnimated = true,
  });

  @override
  ConsumerState<AnimatedFerrisMascot> createState() =>
      _AnimatedFerrisMascotState();
}

class _AnimatedFerrisMascotState extends ConsumerState<AnimatedFerrisMascot>
    with SingleTickerProviderStateMixin {
  static const int _passiveTickMs = 64;
  static const double _passiveTickDtSeconds = 0.064;

  late final AnimationController _controller;
  final FerrisPhysicsState _physicsState = FerrisPhysicsState();
  final ValueNotifier<int> _paintTick = ValueNotifier<int>(0);
  Duration? _lastElapsed;
  Timer? _passiveTimer;

  bool get _isTestBinding {
    final String bindingType = WidgetsBinding.instance.runtimeType.toString();
    return bindingType.contains(AnimatedFerrisMascot._testBindingMarker);
  }

  bool _shouldAnimateForState(FerrisMascotState mascotState) {
    if (!widget.isAnimated) {
      return false;
    }
    if (AnimatedFerrisMascot.debugForceAnimationInTests) {
      return true;
    }
    if (_isTestBinding) {
      return false;
    }
    if (!widget.animateWhenIdle) {
      final FerrisMood effectiveMood = widget.moodOverride ?? mascotState.mood;
      final FerrisSecretMode effectiveSecret =
          widget.secretModeOverride ?? mascotState.secretMode;
      if (effectiveMood == FerrisMood.idle &&
          effectiveSecret == FerrisSecretMode.none &&
          !mascotState.isSustainedHappy) {
        return false;
      }
    }
    return true;
  }

  bool _isPassiveMascotState(FerrisMascotState mascotState) {
    if (AnimatedFerrisMascot.debugForceAnimationInTests) {
      return false;
    }
    final FerrisMood effectiveMood = widget.moodOverride ?? mascotState.mood;
    final FerrisSecretMode effectiveSecret =
        widget.secretModeOverride ?? mascotState.secretMode;
    final FerrisCompanionPose activePose =
        (widget.cosmeticsOverride ?? mascotState.cosmetics).activePose;
    final bool isPassivePose = activePose == FerrisCompanionPose.chill ||
        activePose == FerrisCompanionPose.still ||
        activePose == FerrisCompanionPose.nap;
    return effectiveSecret == FerrisSecretMode.none &&
        isPassivePose &&
        !mascotState.isSustainedHappy &&
        mascotState.chainPlayCombo == 0 &&
        (effectiveMood == FerrisMood.streaming ||
            effectiveMood == FerrisMood.thinking ||
            effectiveMood == FerrisMood.idle);
  }

  void _syncTickerWithState(
    FerrisMascotState mascotState, {
    bool readMediaQuery = true,
  }) {
    final bool disableAnimations = readMediaQuery &&
        mounted &&
        (MediaQuery.maybeDisableAnimationsOf(context) ?? false);
    final bool shouldAnimate =
        !disableAnimations && _shouldAnimateForState(mascotState);
    if (!shouldAnimate) {
      _passiveTimer?.cancel();
      _passiveTimer = null;
      if (_controller.isAnimating) {
        _controller.stop();
        _lastElapsed = null;
      }
      AnimatedFerrisMascot._activeAnimatingInstances.remove(this);
      return;
    }
    AnimatedFerrisMascot._activeAnimatingInstances.add(this);
    if (_isPassiveMascotState(mascotState)) {
      if (_controller.isAnimating) {
        _controller.stop();
        _lastElapsed = null;
      }
      _passiveTimer ??= Timer.periodic(
        const Duration(milliseconds: _passiveTickMs),
        (_) => _onPassiveTick(),
      );
    } else {
      _passiveTimer?.cancel();
      _passiveTimer = null;
      if (!_controller.isAnimating) {
        _controller.repeat();
      }
    }
  }

  void _onPassiveTick() {
    if (!mounted) return;
    final FerrisMascotState mascotState = _readMascotStateFromRef();
    if (!_shouldAnimateForState(mascotState) ||
        !_isPassiveMascotState(mascotState)) {
      _syncTickerWithState(mascotState);
      return;
    }
    final FerrisMood effectiveMood = widget.moodOverride ?? mascotState.mood;
    final FerrisSecretMode effectiveSecret =
        widget.secretModeOverride ?? mascotState.secretMode;
    _physicsState.step(
      _passiveTickDtSeconds,
      mood: effectiveMood,
      secretMode: effectiveSecret,
      keystrokeCounter: mascotState.keystrokeCounter,
    );
    _paintTick.value++;
  }

  @override
  void initState() {
    super.initState();
    _controller = AnimationController(
      vsync: this,
      duration: const Duration(
        milliseconds: AnimatedFerrisMascot._loopDurationMs,
      ),
    )..addListener(_onTick);
    final FerrisMascotState initialState = _readMascotStateFromRef();
    if (_shouldAnimateForState(initialState)) {
      _syncTickerWithState(initialState, readMediaQuery: false);
    }
  }

  @override
  void didUpdateWidget(covariant AnimatedFerrisMascot oldWidget) {
    super.didUpdateWidget(oldWidget);
    _syncTickerWithState(_readMascotStateFromRef());
  }

  void _onTick() {
    if (!mounted) return;
    final Duration? elapsed = _controller.lastElapsedDuration;
    double dt = AnimatedFerrisMascot._defaultFrameDtSeconds;
    if (elapsed != null && _lastElapsed != null) {
      final int diffMicros = (elapsed - _lastElapsed!).inMicroseconds;
      if (diffMicros > 0 &&
          diffMicros < AnimatedFerrisMascot._maxValidDtMicros) {
        dt = diffMicros / AnimatedFerrisMascot._microsPerSecond;
      }
    }
    _lastElapsed = elapsed;

    final FerrisMascotState mascotState = _readMascotStateFromRef();
    if (!_shouldAnimateForState(mascotState) ||
        _isPassiveMascotState(mascotState)) {
      _syncTickerWithState(mascotState);
      return;
    }
    final FerrisMood effectiveMood = widget.moodOverride ?? mascotState.mood;
    final FerrisSecretMode effectiveSecret =
        widget.secretModeOverride ?? mascotState.secretMode;
    _physicsState.step(
      dt,
      mood: effectiveMood,
      secretMode: effectiveSecret,
      keystrokeCounter: mascotState.keystrokeCounter,
    );
    _paintTick.value++;
  }

  FerrisMascotState _readMascotStateFromRef() {
    try {
      return ref.read(ferrisMoodProvider);
    } on StateError catch (err, stackTrace) {
      debugPrint(
          '[AnimatedFerrisMascot] ferrisMoodProvider read StateError (fallback to idle): $err\n$stackTrace');
      return const FerrisMascotState(mood: FerrisMood.idle);
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _syncTickerWithState(_readMascotStateFromRef());
  }

  @override
  void dispose() {
    _passiveTimer?.cancel();
    _passiveTimer = null;
    AnimatedFerrisMascot._activeAnimatingInstances.remove(this);
    _controller.removeListener(_onTick);
    _controller.dispose();
    _paintTick.dispose();
    super.dispose();
  }

  FerrisMascotState _readMascotStateSafely(BuildContext context) {
    try {
      // Historical message bubbles pin moodOverride and animateWhenIdle=false;
      // select only cosmetics/overlay flags so they do not rebuild on every
      // keystroke or mood transition across the active conversation.
      if (widget.moodOverride != null && !widget.animateWhenIdle) {
        final (cosmetics, isOverlayOpen, hasBgSession) = ref.watch(
          ferrisMoodProvider.select(
            (FerrisMascotState s) => (
              s.cosmetics,
              s.isGameOverlayOpen,
              s.hasBackgroundGameSession,
            ),
          ),
        );
        final state = FerrisMascotState(
          mood: widget.moodOverride!,
          secretMode: widget.secretModeOverride ?? FerrisSecretMode.none,
          cosmetics: cosmetics,
          isGameOverlayOpen: isOverlayOpen,
          hasBackgroundGameSession: hasBgSession,
        );
        _syncTickerWithState(state);
        return state;
      }
      final state = ref.watch(ferrisMoodProvider);
      _syncTickerWithState(state);
      return state;
    } on StateError catch (err, stackTrace) {
      debugPrint(
          '[AnimatedFerrisMascot] ferrisMoodProvider watch StateError (fallback to idle): $err\n$stackTrace');
      return const FerrisMascotState(mood: FerrisMood.idle);
    }
  }

  void _triggerInteractivePlaySafely() {
    try {
      ref.read(ferrisMoodProvider.notifier).triggerInteractivePlay();
    } on StateError catch (err, stackTrace) {
      debugPrint(
          '[AnimatedFerrisMascot] triggerInteractivePlay StateError: $err\n$stackTrace');
    }
  }

  @override
  Widget build(BuildContext context) {
    final mascotState = _readMascotStateSafely(context);
    final effectiveMood = widget.moodOverride ?? mascotState.mood;
    final secretMode = widget.secretModeOverride ?? mascotState.secretMode;
    final bool isSupernova = secretMode == FerrisSecretMode.supernovaOrb;

    if (!_controller.isAnimating && _physicsState.smoothedNodes.isEmpty) {
      _physicsState.step(
        AnimatedFerrisMascot._staticBootstrapDtSeconds,
        mood: effectiveMood,
        secretMode: secretMode,
        keystrokeCounter: mascotState.keystrokeCounter,
      );
    }

    final Color effectiveGlowColor = widget.glowColor ??
        (isSupernova
            ? ThemeConstants.ferrisCyanGlow.withValues(
                alpha: AnimatedFerrisMascot._supernovaGlowAlpha,
              )
            : ThemeConstants.ferrisOrangeBase.withValues(
                alpha: AnimatedFerrisMascot._defaultGlowAlpha,
              ));

    final Widget mascotCanvas = Stack(
      alignment: Alignment.center,
      children: <Widget>[
        Image.asset(
          AppConstants.brandIconAsset,
          width: widget.size,
          height: widget.size,
          semanticLabel: StringConstants.ferrisMascotIcon,
          frameBuilder: (
            BuildContext context,
            Widget child,
            int? frame,
            bool wasSynchronouslyLoaded,
          ) =>
              SizedBox(width: widget.size, height: widget.size),
          errorBuilder:
              (BuildContext context, Object error, StackTrace? stackTrace) =>
                  SizedBox(width: widget.size, height: widget.size),
        ),
        RepaintBoundary(
          child: AnimatedBuilder(
            animation: _paintTick,
            builder: (BuildContext context, Widget? _) {
              return CustomPaint(
                size: Size(widget.size, widget.size),
                painter: FerrisMascotPainter(
                  phase: widget.isAnimated
                      ? _controller.value
                      : AnimatedFerrisMascot._staticPreviewPhase,
                  mood: effectiveMood,
                  secretMode: secretMode,
                  keystrokeCounter: mascotState.keystrokeCounter,
                  chainPlayCombo: mascotState.chainPlayCombo,
                  showGlow: widget.showGlow,
                  glowColor: effectiveGlowColor,
                  physicsState: _physicsState,
                  cosmetics: widget.cosmeticsOverride ?? mascotState.cosmetics,
                ),
              );
            },
          ),
        ),
      ],
    );

    if (!widget.enableTapToPlay) {
      return Semantics(
        label: AnimatedFerrisMascot._mascotSemanticsLabel,
        child: mascotCanvas,
      );
    }

    return Semantics(
      button: true,
      label: AnimatedFerrisMascot._mascotSemanticsLabel,
      child: InkWell(
        customBorder: const CircleBorder(),
        onTap: () {
          _triggerInteractivePlaySafely();
          _syncTickerWithState(_readMascotStateFromRef());
        },
        child: mascotCanvas,
      ),
    );
  }
}
