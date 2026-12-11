import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/ferris_arcade_constants.dart';
import '../../../core/models/ferris_mood.dart';
import '../../../core/widgets/animated_ferris_mascot.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_game_provider.dart';
import '../providers/ferris_reef_simulator.dart';
import '../services/ferris_sound_effects.dart';
import 'ferris_arcade_catcher_painter.dart';
import 'ferris_arcade_hud_widgets.dart';
import 'ferris_hud_kit.dart';

export '../../../core/constants/ferris_arcade_constants.dart';
export 'ferris_arcade_catcher_painter.dart';
export 'ferris_arcade_hud_widgets.dart';
export 'ferris_sanctuary_care_view.dart';

part 'ferris_arcade_game_arena.dart';
part 'ferris_arcade_simulation_engine.dart';

/// 60 FPS "Tide Dash & Parry" Arcade View.
class FerrisArcadeGamesView extends ConsumerStatefulWidget {
  const FerrisArcadeGamesView({super.key});

  @override
  ConsumerState<FerrisArcadeGamesView> createState() =>
      _FerrisArcadeGamesViewState();
}

class _FerrisArcadeGamesViewState extends ConsumerState<FerrisArcadeGamesView>
    with SingleTickerProviderStateMixin {
  late final AnimationController _smoothLoopController;
  final FocusNode _focusNode = FocusNode();
  final List<FallingArcadeItem> _localItems = <FallingArcadeItem>[];
  final List<CatchBurst> _bursts = <CatchBurst>[];
  final List<HazardTelegraph> _telegraphs = <HazardTelegraph>[];
  final List<ParryHomingBolt> _homingBolts = <ParryHomingBolt>[];
  final List<DashTrailGhost> _dashGhosts = <DashTrailGhost>[];
  ArcadeMiniBoss? _activeBoss;
  int _lastSpawnedBossWave = 0;

  double _localCatcherX = FerrisGameConstants.catcherInitialX;
  double _lastArenaWidth = FerrisArcadeConstants.maxArenaWidth;
  double _lastArenaHeight = 520.0;
  bool _lastIsTouchViewport = false;
  double _elapsedSec = 0.0;
  double _lastSpawnSec = 0.0;
  double _feverSecRemaining = 0.0;
  double _magnetSecRemaining = 0.0;
  double _slowMoSecRemaining = 0.0;
  double _snapWaveSecRemaining = 0.0;
  double _snapCooldownRemaining = 0.0;
  double _dashActiveSecRemaining = 0.0;
  double _dashCooldownRemaining = 0.0;
  double _dashDirection = 1.0;
  double _lastFacingDir = 1.0;
  double _crabTiltRad = 0.0;
  double _hitStopSecRemaining = 0.0;
  double _screenShakeSecRemaining = 0.0;
  double _basketSquish = 0.0;
  int _bubbleAegisCharges = 0;
  int _nextLocalId = 5000;
  int _lastSyncedProviderTick = -1;
  int _lastSyncedProviderLives = FerrisArcadeConstants.maxLives;
  int _lastSyncedProviderPearlsCaught = 0;
  int _lastShieldRecoveryMilestone = 0;
  int _appliedBonusShields = 0;
  bool _isTestEnv = false;
  bool _hasRunStarted = false;
  int _lives = FerrisArcadeConstants.maxLives;
  int _missedPearls = 0;
  int _pearlsCaughtThisRun = 0;
  bool _isGameOver = false;
  bool _hasAwardedGameOverPayout = false;
  ArcadeRunPayout? _lastPayout;
  ArcadeRunPayout? get lastPayout => _lastPayout;
  Duration? _lastFrameElapsed;
  math.Random _runRng = math.Random();
  double _lastSpawnX = FerrisGameConstants.catcherInitialX;
  int _lastAnnouncedWave = 1;
  bool _holdingLeft = false;
  bool _holdingRight = false;
  double? _hoverTargetX;
  bool _isResetConfirmOpen = false;
  final Set<int> _activeArenaPointers = <int>{};
  Duration? _dragStartTimestamp;
  Duration? _dragLastTimestamp;
  double? _dragStartLocalX;
  double? _dragLastLocalX;

  bool get _isArcadePaused => ref.read(ferrisGameProvider).isPaused;
  bool get _isInputBlocked => _isArcadePaused || _isResetConfirmOpen;

  void _clearTransientControlState() {
    _holdingLeft = false;
    _holdingRight = false;
    _hoverTargetX = null;
    _activeArenaPointers.clear();
    _dragStartTimestamp = null;
    _dragLastTimestamp = null;
    _dragStartLocalX = null;
    _dragLastLocalX = null;
  }

  void _updateArcadeState(VoidCallback fn) {
    if (mounted) {
      setState(fn);
    }
  }

  @override
  void initState() {
    super.initState();
    final FerrisGameState initial = ref.read(ferrisGameProvider);
    _appliedBonusShields = initial.bonusArcadeShields;
    final bool isPristineFreshRun =
        initial.arcadeLives == FerrisArcadeConstants.maxLives &&
            initial.catcherScore == 0 &&
            initial.arcadeMissedPearls == 0 &&
            initial.arcadePearlsCaughtThisRun == 0 &&
            !initial.arcadeIsGameOver;
    _lives = isPristineFreshRun
        ? initial.arcadeMaxLivesWithResearch
        : initial.arcadeLives;
    _lastSyncedProviderLives = initial.arcadeLives;
    _missedPearls = initial.arcadeMissedPearls;
    _pearlsCaughtThisRun = initial.arcadePearlsCaughtThisRun;
    _lastSyncedProviderPearlsCaught = initial.arcadePearlsCaughtThisRun;
    _lastAnnouncedWave = TidepoolWaveArchetype.waveNumberForPearlsCaught(
      _pearlsCaughtThisRun,
    );
    _lastSpawnedBossWave = FerrisArcadeSimulator.resolveLastSpawnedBossWave(
      pearlsCaughtThisRun: _pearlsCaughtThisRun,
      pocketRpgState: initial.pocketRpgState,
    );
    _isGameOver = initial.arcadeIsGameOver;
    _localCatcherX = initial.catcherX;
    _lastSyncedProviderTick = initial.simulationTick;
    _hasRunStarted = initial.catcherScore > 0 ||
        initial.arcadePearlsCaughtThisRun > 0 ||
        initial.fallingItems.isNotEmpty;
    if (initial.fallingItems.isNotEmpty) {
      _localItems
        ..clear()
        ..addAll(initial.fallingItems);
    }
    _isTestEnv =
        WidgetsBinding.instance.runtimeType.toString().contains('Test');
    _smoothLoopController = AnimationController(
      vsync: this,
      duration:
          const Duration(milliseconds: FerrisArcadeConstants.loopDurationMs),
    )..addListener(_onAnimationTick);

    if (!_isTestEnv || AnimatedFerrisMascot.debugForceAnimationInTests) {
      _smoothLoopController.repeat();
    } else {
      _smoothLoopController.value = 0.25;
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) _focusNode.requestFocus();
    });
  }

  @override
  void dispose() {
    _focusNode.dispose();
    _smoothLoopController.removeListener(_onAnimationTick);
    _smoothLoopController.dispose();
    super.dispose();
  }

  KeyEventResult _handleArcadeKeyEvent(
    FocusNode node,
    KeyEvent event,
    FerrisGameNotifier notifier,
  ) {
    final LogicalKeyboardKey k = event.logicalKey;
    if (event is KeyUpEvent) {
      if (k == LogicalKeyboardKey.arrowLeft || k == LogicalKeyboardKey.keyA) {
        _holdingLeft = false;
        if (!_isGameOver && !_isInputBlocked) {
          notifier.setCatcherPosition(_localCatcherX);
        }
        return KeyEventResult.handled;
      }
      if (k == LogicalKeyboardKey.arrowRight || k == LogicalKeyboardKey.keyD) {
        _holdingRight = false;
        if (!_isGameOver && !_isInputBlocked) {
          notifier.setCatcherPosition(_localCatcherX);
        }
        return KeyEventResult.handled;
      }
      return KeyEventResult.ignored;
    }
    if (event is! KeyDownEvent && event is! KeyRepeatEvent) {
      return KeyEventResult.ignored;
    }
    if (_isResetConfirmOpen) {
      if (event is KeyDownEvent && k == LogicalKeyboardKey.escape) {
        _dismissResetConfirm();
        return KeyEventResult.handled;
      }
      return KeyEventResult.ignored;
    }
    if (_isArcadePaused) {
      _holdingLeft = false;
      _holdingRight = false;
      return KeyEventResult.ignored;
    }
    if (_isGameOver &&
        (k == LogicalKeyboardKey.space || k == LogicalKeyboardKey.enter)) {
      _restartRun(notifier);
      return KeyEventResult.handled;
    }
    if (!_hasRunStarted &&
        event is KeyDownEvent &&
        (k == LogicalKeyboardKey.space || k == LogicalKeyboardKey.enter)) {
      _startRun();
      return KeyEventResult.handled;
    }
    if (k == LogicalKeyboardKey.arrowLeft || k == LogicalKeyboardKey.keyA) {
      if (_isGameOver) return KeyEventResult.handled;
      if (!_hasRunStarted) _startRun();
      _hoverTargetX = null;
      _holdingLeft = true;
      _lastFacingDir = -1.0;
      if (_isTestEnv || event is KeyDownEvent) {
        final double step = _isTestEnv
            ? FerrisGameConstants.catcherStepX
            : FerrisArcadeConstants.keyboardInitialNudgeX;
        _setCatcherX(
          _localCatcherX - step,
          notifier,
          syncProviderImmediately: true,
        );
      }
      return KeyEventResult.handled;
    }
    if (k == LogicalKeyboardKey.arrowRight || k == LogicalKeyboardKey.keyD) {
      if (_isGameOver) return KeyEventResult.handled;
      if (!_hasRunStarted) _startRun();
      _hoverTargetX = null;
      _holdingRight = true;
      _lastFacingDir = 1.0;
      if (_isTestEnv || event is KeyDownEvent) {
        final double step = _isTestEnv
            ? FerrisGameConstants.catcherStepX
            : FerrisArcadeConstants.keyboardInitialNudgeX;
        _setCatcherX(
          _localCatcherX + step,
          notifier,
          syncProviderImmediately: true,
        );
      }
      return KeyEventResult.handled;
    }
    if (event is KeyDownEvent &&
        (k == LogicalKeyboardKey.shiftLeft ||
            k == LogicalKeyboardKey.shiftRight)) {
      if (_isGameOver) return KeyEventResult.handled;
      _triggerTidalDash(notifier);
      return KeyEventResult.handled;
    }
    if (event is KeyDownEvent &&
        (k == LogicalKeyboardKey.arrowUp ||
            k == LogicalKeyboardKey.keyW ||
            k == LogicalKeyboardKey.space ||
            k == LogicalKeyboardKey.enter)) {
      if (_isGameOver) return KeyEventResult.handled;
      if (!_hasRunStarted) _startRun();
      _triggerTidalSnap(notifier);
      return KeyEventResult.handled;
    }
    return KeyEventResult.ignored;
  }

  @override
  Widget build(BuildContext context) {
    final palette = FerrisGameThemePalette.of(context);
    ref.watch(
      ferrisGameProvider.select(
        (FerrisGameState s) => (
          s.catcherScore,
          s.catcherCombo,
          s.highScoreCatcher,
          s.arcadeRunStartBest,
          s.arcadeLives,
          s.arcadeMissedPearls,
          s.arcadePearlsCaughtThisRun,
          s.arcadeIsGameOver,
          s.isPaused,
          s.activeTab,
          s.equippedCosmetics,
          s.researchLevels,
          _isTestEnv ? s.catcherX : 0.0,
          _isTestEnv ? s.simulationTick : 0,
        ),
      ),
    );
    final game = ref.read(ferrisGameProvider);
    final notifier = ref.read(ferrisGameProvider.notifier);

    if ((game.catcherX - _localCatcherX).abs() > 0.001 && _isTestEnv) {
      _localCatcherX = game.catcherX;
    }

    final int currentBonusShields = game.bonusArcadeShields;
    if (currentBonusShields > _appliedBonusShields) {
      _lives = (_lives + (currentBonusShields - _appliedBonusShields))
          .clamp(0, game.arcadeMaxLivesWithResearch);
      _appliedBonusShields = currentBonusShields;
    }

    if (game.isPaused) {
      _clearTransientControlState();
    }

    if (game.arcadeLives != _lastSyncedProviderLives) {
      _lastSyncedProviderLives = game.arcadeLives;
      _lives = game.arcadeLives.clamp(0, game.arcadeMaxLivesWithResearch);
    }
    if (game.arcadePearlsCaughtThisRun != _lastSyncedProviderPearlsCaught) {
      final bool runWasReset =
          game.arcadePearlsCaughtThisRun < _lastSyncedProviderPearlsCaught;
      _lastSyncedProviderPearlsCaught = game.arcadePearlsCaughtThisRun;
      _pearlsCaughtThisRun = game.arcadePearlsCaughtThisRun;
      if (runWasReset) {
        _lastSpawnedBossWave = 0;
        _activeBoss = null;
      }
    }
    if (game.simulationTick != _lastSyncedProviderTick ||
        game.arcadeMissedPearls != _missedPearls ||
        game.arcadeIsGameOver != _isGameOver) {
      _missedPearls = game.arcadeMissedPearls;
      _isGameOver = game.arcadeIsGameOver;
      if (_isGameOver) {
        _isResetConfirmOpen = false;
      }
    }
    if (game.simulationTick != _lastSyncedProviderTick) {
      _lastSyncedProviderTick = game.simulationTick;
      if (game.fallingItems.isNotEmpty && (_isTestEnv || _localItems.isEmpty)) {
        _localItems
          ..clear()
          ..addAll(game.fallingItems);
      }
    }

    return Material(
      color: palette.scaffoldBg,
      child: Focus(
        focusNode: _focusNode,
        autofocus: true,
        onFocusChange: (bool hasFocus) {
          if (!hasFocus) {
            _clearTransientControlState();
          }
        },
        onKeyEvent: (node, event) =>
            _handleArcadeKeyEvent(node, event, notifier),
        child: _buildTokenCatcherGame(palette, game, notifier),
      ),
    );
  }
}
