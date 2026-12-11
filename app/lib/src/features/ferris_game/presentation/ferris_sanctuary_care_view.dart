import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/ferris_sanctuary_care_constants.dart';
import '../../../core/widgets/animated_ferris_mascot.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_game_provider.dart';
import 'ferris_daily_quests_dialog.dart';
import 'ferris_game_portal_banners.dart';
import 'ferris_logbook_dialog.dart';
import 'ferris_sanctuary_dock_widgets.dart';
import 'ferris_sanctuary_stage_painter.dart';

export '../../../core/constants/ferris_sanctuary_care_constants.dart';
export 'ferris_sanctuary_dock_widgets.dart';
export 'ferris_sanctuary_stage_painter.dart';

/// Visual, animation-driven Cozy Den Companion Sanctuary stage.
/// Features a full-bleed warm Tidepool Habitat backdrop, interactive
/// bioluminescent care bursts, and a unified 5-action care dock.
class FerrisSanctuaryCareView extends ConsumerStatefulWidget {
  const FerrisSanctuaryCareView({super.key});

  @override
  ConsumerState<FerrisSanctuaryCareView> createState() =>
      _FerrisSanctuaryCareViewState();
}

class _FerrisSanctuaryCareViewState
    extends ConsumerState<FerrisSanctuaryCareView>
    with TickerProviderStateMixin {
  late final AnimationController _stageController;
  late final AnimationController _wiggleController;
  final FocusNode _focusNode = FocusNode();
  final List<TapTreatBurst> _tapBursts = <TapTreatBurst>[];
  int _careStreak = 0;
  int _selectedDockIndex = 0;
  Timer? _cooldownTicker;
  bool _tickersEnabled = true;

  static const Duration _cooldownTickInterval = Duration(seconds: 1);
  static const int _maxConcurrentTapBursts = 8;

  int get _currentStageElapsedMs =>
      _stageController.lastElapsedDuration?.inMilliseconds ?? 0;

  void _pruneExpiredTapBursts() {
    if (_tapBursts.isEmpty) return;
    final int nowMs = _currentStageElapsedMs;
    _tapBursts.removeWhere((TapTreatBurst b) => b.progressAt(nowMs) == null);
  }

  /// Repaints the dock once per second while any care action is cooling down.
  /// Driven strictly from lifecycle/listener callbacks (never from `build`).
  void _syncCooldownTicker(FerrisGameState game) {
    if (!mounted || !_tickersEnabled) {
      _cooldownTicker?.cancel();
      _cooldownTicker = null;
      return;
    }
    final int nowMs = DateTime.now().millisecondsSinceEpoch;
    final bool anyCooling = FerrisCompanionAction.values.any(
      (FerrisCompanionAction action) =>
          game.careCooldownRemaining(action, nowMs) > Duration.zero,
    );
    if (anyCooling && _cooldownTicker == null) {
      _cooldownTicker = Timer.periodic(_cooldownTickInterval, (_) {
        if (!mounted || !_tickersEnabled) {
          _cooldownTicker?.cancel();
          _cooldownTicker = null;
          return;
        }
        final FerrisGameState latest = ref.read(ferrisGameProvider);
        final int tickNowMs = DateTime.now().millisecondsSinceEpoch;
        final bool stillCooling = FerrisCompanionAction.values.any(
          (FerrisCompanionAction action) =>
              latest.careCooldownRemaining(action, tickNowMs) > Duration.zero,
        );
        if (!stillCooling) {
          _cooldownTicker?.cancel();
          _cooldownTicker = null;
        }
        setState(() {});
      });
    } else if (!anyCooling && _cooldownTicker != null) {
      _cooldownTicker?.cancel();
      _cooldownTicker = null;
    }
  }

  @override
  void initState() {
    super.initState();
    _stageController = AnimationController(
      vsync: this,
      duration: const Duration(
        milliseconds: FerrisSanctuaryCareConstants.stageLoopDurationMs,
      ),
    )..addListener(_pruneExpiredTapBursts);
    _wiggleController = AnimationController(
      vsync: this,
      duration: const Duration(
        milliseconds: FerrisSanctuaryCareConstants.cooldownWiggleDurationMs,
      ),
    );
    final bool isTest =
        WidgetsBinding.instance.runtimeType.toString().contains('Test');
    if (!isTest || AnimatedFerrisMascot.debugForceAnimationInTests) {
      _stageController.repeat();
    } else {
      _stageController.value = FerrisSanctuaryCareConstants.testStagePhase;
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      _focusNode.requestFocus();
      _syncCooldownTicker(ref.read(ferrisGameProvider));
    });
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final bool enabled = TickerMode.of(context);
    if (enabled != _tickersEnabled) {
      _tickersEnabled = enabled;
      _syncCooldownTicker(ref.read(ferrisGameProvider));
    }
  }

  void _appendTapBurst({
    required Offset normPos,
    required Color color,
    required bool isTreat,
  }) {
    _pruneExpiredTapBursts();
    if (_tapBursts.length >= _maxConcurrentTapBursts) {
      _tapBursts.removeAt(0);
    }
    _tapBursts.add(
      TapTreatBurst(
        normPos: Offset(
          normPos.dx.clamp(0.15, 0.85),
          normPos.dy.clamp(0.15, 0.85),
        ),
        createdAtElapsedMs: _currentStageElapsedMs,
        color: color,
        isTreat: isTreat,
      ),
    );
  }

  void _triggerCareInteraction(
    FerrisGameNotifier notifier,
    FerrisCompanionAction action, {
    Offset normPos = const Offset(0.5, 0.44),
    bool fromStageTap = false,
  }) {
    final FerrisGameState game = ref.read(ferrisGameProvider);
    final int targetIdx = FerrisCompanionAction.values.indexOf(action);
    if (!game.canPerformCareAction(action)) {
      notifier.notifyLowEnergyForAction(action);
      if (_selectedDockIndex != targetIdx) {
        setState(() => _selectedDockIndex = targetIdx);
      }
      return;
    }
    final int beforePetCount = game.petInteractionsCount;

    notifier.performCompanionAction(action);

    final FerrisGameState after = ref.read(ferrisGameProvider);
    final bool succeeded = after.petInteractionsCount > beforePetCount;
    if (!succeeded) {
      final bool isCuddleCooldownStageTap = fromStageTap &&
          action == FerrisCompanionAction.petHead &&
          (game.careReadyAtEpochMs[action] ?? 0) > 0;
      if (isCuddleCooldownStageTap) {
        _wiggleController.forward(from: 0.0);
        setState(() {
          _selectedDockIndex = targetIdx;
          _appendTapBurst(
            normPos: normPos,
            color: action.accentColor,
            isTreat: false,
          );
        });
      } else if (_selectedDockIndex != targetIdx) {
        setState(() => _selectedDockIndex = targetIdx);
      }
      return;
    }

    setState(() {
      _selectedDockIndex = targetIdx;
      _careStreak++;
      _appendTapBurst(
        normPos: normPos,
        color: action.accentColor,
        isTreat: action == FerrisCompanionAction.feedRustTreat,
      );
    });
  }

  @override
  void dispose() {
    _cooldownTicker?.cancel();
    _focusNode.dispose();
    _wiggleController.dispose();
    _stageController.removeListener(_pruneExpiredTapBursts);
    _stageController.dispose();
    super.dispose();
  }

  KeyEventResult _handleKeyEvent(
    BuildContext context,
    FerrisGameNotifier notifier,
    KeyEvent event,
  ) {
    if (event is! KeyDownEvent) return KeyEventResult.ignored;

    final bool hasLevelUpBanner =
        FerrisPortalBannerScope.hasLevelUpBannerOf(context);
    if (hasLevelUpBanner &&
        (event.logicalKey == LogicalKeyboardKey.space ||
            event.logicalKey == LogicalKeyboardKey.enter ||
            event.logicalKey == LogicalKeyboardKey.escape ||
            event.logicalKey == LogicalKeyboardKey.keyB)) {
      return KeyEventResult.ignored;
    }

    if (event.logicalKey == LogicalKeyboardKey.keyQ) {
      unawaited(FerrisDailyQuestsDialog.show(context));
      return KeyEventResult.handled;
    }
    if (event.logicalKey == LogicalKeyboardKey.keyL) {
      unawaited(FerrisLogbookDialog.show(context));
      return KeyEventResult.handled;
    }

    if (event.logicalKey == LogicalKeyboardKey.arrowLeft ||
        event.logicalKey == LogicalKeyboardKey.keyA) {
      setState(() {
        _selectedDockIndex =
            (_selectedDockIndex - 1 + FerrisCompanionAction.values.length) %
                FerrisCompanionAction.values.length;
      });
      return KeyEventResult.handled;
    }
    if (event.logicalKey == LogicalKeyboardKey.arrowRight ||
        event.logicalKey == LogicalKeyboardKey.keyD) {
      setState(() {
        _selectedDockIndex =
            (_selectedDockIndex + 1) % FerrisCompanionAction.values.length;
      });
      return KeyEventResult.handled;
    }

    if (event.logicalKey == LogicalKeyboardKey.enter ||
        event.logicalKey == LogicalKeyboardKey.space ||
        event.logicalKey == LogicalKeyboardKey.keyZ) {
      final FerrisCompanionAction action =
          FerrisCompanionAction.values[_selectedDockIndex];
      _triggerCareInteraction(notifier, action);
      return KeyEventResult.handled;
    }

    // Leave Digit1..Digit5 unhandled so Portal tab-switching works identically across all 5 tabs!
    return KeyEventResult.ignored;
  }

  Widget _buildStageCanvas({
    required FerrisGameState game,
    required FerrisGameNotifier notifier,
    required FerrisGameThemePalette palette,
    required FerrisCompanionPose activePose,
  }) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final double stageSize =
            math.min(constraints.maxWidth, constraints.maxHeight);
        final double mascotSize = math.min(
          stageSize,
          (stageSize * FerrisSanctuaryCareConstants.mascotScaleFactor).clamp(
            FerrisSanctuaryCareConstants.mascotMinSize,
            FerrisSanctuaryCareConstants.mascotMaxSize,
          ),
        );

        return GestureDetector(
          key: const Key(FerrisSanctuaryCareConstants.heroMascotTapKey),
          behavior: HitTestBehavior.opaque,
          onTapUp: (details) {
            final double nx = constraints.maxWidth > 0
                ? details.localPosition.dx / constraints.maxWidth
                : 0.5;
            final double ny = constraints.maxHeight > 0
                ? details.localPosition.dy / constraints.maxHeight
                : 0.44;
            _triggerCareInteraction(
              notifier,
              FerrisCompanionAction.petHead,
              normPos: Offset(nx, ny),
              fromStageTap: true,
            );
          },
          child: ClipRRect(
            borderRadius: BorderRadius.circular(18.0),
            child: Stack(
              fit: StackFit.expand,
              children: <Widget>[
                // Living Tidepool Habitat CustomPainter filling the full stage canvas
                RepaintBoundary(
                  child: AnimatedBuilder(
                    animation: _stageController,
                    builder: (context, _) => CustomPaint(
                      painter: SanctuaryHabitatBackdropPainter(
                        happiness: game.happiness,
                        activePose: activePose,
                        phase: _stageController.value * 2 * math.pi,
                        rawControllerValue: _stageController.value,
                        isDark: palette.isDark,
                        isLightsOut: palette.isLightsOut,
                      ),
                    ),
                  ),
                ),
                Center(
                  child: RepaintBoundary(
                    child: SizedBox(
                      width: stageSize,
                      height: stageSize,
                      child: Stack(
                        alignment: Alignment.center,
                        children: <Widget>[
                          AnimatedBuilder(
                            animation: _stageController,
                            builder: (context, _) {
                              return CustomPaint(
                                size: Size(stageSize, stageSize),
                                painter: SanctuaryHaloStagePainter(
                                  happiness: game.happiness,
                                  energy: game.energy,
                                  levelProgress: game.levelProgress,
                                  activePose: activePose,
                                  phase: _stageController.value * 2 * math.pi,
                                  rawControllerValue: _stageController.value,
                                  elapsedMs: _currentStageElapsedMs,
                                  tapBursts: _tapBursts,
                                  isDark: palette.isDark,
                                ),
                              );
                            },
                          ),
                          GestureDetector(
                            key: const Key(
                              FerrisSanctuaryCareConstants.mascotTouchTargetKey,
                            ),
                            onTap: () => _triggerCareInteraction(
                              notifier,
                              FerrisCompanionAction.petHead,
                              fromStageTap: true,
                            ),
                            child: AnimatedBuilder(
                              animation: _wiggleController,
                              builder: (BuildContext context, Widget? child) {
                                final double t = _wiggleController.value;
                                final double damp = 1.0 - t;
                                final double angle = t == 0.0
                                    ? 0.0
                                    : math.sin(t * math.pi * 4.0) *
                                        damp *
                                        FerrisSanctuaryCareConstants
                                            .cooldownWiggleMaxRadians;
                                final double scale = t == 0.0
                                    ? 1.0
                                    : 1.0 +
                                        math.sin(t * math.pi * 2.0) *
                                            damp *
                                            FerrisSanctuaryCareConstants
                                                .cooldownWiggleScaleAmp;
                                return Transform(
                                  key: const Key(
                                    FerrisSanctuaryCareConstants
                                        .cooldownWiggleTransformKey,
                                  ),
                                  alignment: Alignment.center,
                                  transform: Matrix4.identity()
                                    ..rotateZ(angle)
                                    ..scaleByDouble(scale, scale, 1.0, 1.0),
                                  child: child,
                                );
                              },
                              child: AnimatedFerrisMascot(
                                size: mascotSize,
                                showGlow: true,
                                cosmeticsOverride: game.equippedCosmetics,
                                enableTapToPlay: false,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final palette = FerrisGameThemePalette.of(context);
    ref.watch(
      ferrisGameProvider.select(
        (FerrisGameState s) => (
          s.equippedCosmetics,
          s.happiness,
          s.energy,
          s.resonance,
          s.level,
          s.xp,
          s.computeTokens,
          s.goldenSparks,
          s.overclockTicksRemaining,
          s.careReadyAtEpochMs,
        ),
      ),
    );
    final FerrisGameState game = ref.read(ferrisGameProvider);
    final notifier = ref.read(ferrisGameProvider.notifier);
    final FerrisCompanionPose activePose = game.equippedCosmetics.activePose;
    ref.listen<Map<FerrisCompanionAction, int>>(
      ferrisGameProvider.select((FerrisGameState s) => s.careReadyAtEpochMs),
      (Map<FerrisCompanionAction, int>? _, Map<FerrisCompanionAction, int> __) {
        if (mounted) {
          _syncCooldownTicker(ref.read(ferrisGameProvider));
        }
      },
    );

    return Focus(
      focusNode: _focusNode,
      autofocus: true,
      onKeyEvent: (node, event) => _handleKeyEvent(context, notifier, event),
      child: ColoredBox(
        color: palette.scaffoldBg,
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: FerrisSanctuaryCareConstants.outerPaddingH,
            vertical: FerrisSanctuaryCareConstants.outerPaddingV,
          ),
          child: Column(
            children: <Widget>[
              SanctuaryVitalsHudBar(
                palette: palette,
                game: game,
                activePose: activePose,
                careStreak: _careStreak,
                onToggleNoDancing: notifier.toggleNoDancing,
              ),
              const SizedBox(height: FerrisSanctuaryCareConstants.sectionGap),
              Expanded(
                child: _buildStageCanvas(
                  game: game,
                  notifier: notifier,
                  palette: palette,
                  activePose: activePose,
                ),
              ),
              const SizedBox(height: FerrisSanctuaryCareConstants.sectionGap),
              SanctuaryCareDock(
                palette: palette,
                game: game,
                activePose: activePose,
                selectedDockIndex: _selectedDockIndex,
                onSelectDockIndex: (idx) {
                  setState(() => _selectedDockIndex = idx);
                },
                onTriggerCareAction: (action) {
                  _triggerCareInteraction(notifier, action);
                },
              ),
            ],
          ),
        ),
      ),
    );
  }
}
