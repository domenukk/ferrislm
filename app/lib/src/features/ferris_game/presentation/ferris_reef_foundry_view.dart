import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/reef_foundry_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/widgets/animated_ferris_mascot.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../providers/ferris_game_provider.dart';
import '../providers/ferris_reef_simulator.dart';
import '../providers/reef_tide_run.dart';
import '../services/ferris_sound_effects.dart';
import 'reef_foundry_controls_bar.dart';
import 'reef_foundry_header_bar.dart';
import 'reef_foundry_lagoon_canvas.dart';
import 'reef_foundry_popovers.dart';
import 'reef_tide_draft_modal.dart';
import 'reef_tide_run_end_card.dart';

export 'reef_foundry_controls_bar.dart';
export 'reef_foundry_header_bar.dart';
export 'reef_foundry_lagoon_canvas.dart';
export 'reef_foundry_popovers.dart';

part 'reef_foundry_tide_controller.dart';

/// Organic Bioluminescent Ocean Reef Foundry with explicit Sandbox / Tide Run
/// dual-state isolation, playable weekly draft cards, wave-defense mechanics,
/// live congestion telemetry, and a square-cell tidal lagoon canvas.
class FerrisReefFoundryView extends ConsumerStatefulWidget {
  const FerrisReefFoundryView({
    super.key,
    this.enableTideRunTimer = false,
  });

  final bool enableTideRunTimer;

  @override
  ConsumerState<FerrisReefFoundryView> createState() =>
      _FerrisReefFoundryViewState();
}

class _FerrisReefFoundryViewState extends ConsumerState<FerrisReefFoundryView>
    with SingleTickerProviderStateMixin {
  static const int _animDurationMs = ReefFoundryConstants.animDurationMs;
  static const double _testStaticAnimValue =
      ReefFoundryConstants.testStaticAnimValue;
  static const Color _ochreAccentColor = ReefFoundryConstants.ochreAccentColor;
  static const String _textInputHideMethod = 'TextInput.hide';
  static const int _maxConcurrentBoardBursts = 8;
  static const int _tideRunAutosaveTickInterval = 12;
  static const Duration _tideRunPersistDebounce = Duration(seconds: 3);

  late final AnimationController _animController;
  late final FerrisGameNotifier _gameNotifier;
  final FocusNode _focusNode = FocusNode(debugLabel: 'FerrisReefFoundryView');
  int _cursorCol = -1;
  int _cursorRow = -1;
  int _hoverCol = -1;
  int _hoverRow = -1;
  final List<ReefBoardBurstEvent> _boardBursts = <ReefBoardBurstEvent>[];

  TideRunState? _tideRunState;
  DraftCardKind? _selectedTideCard;
  TideMapLayout _selectedTideMap = TideMapLayout.openLagoon;
  GridDirection _tidePlaceDirection = GridDirection.east;
  bool _tideEraseMode = false;
  ReefSimSpeed _simSpeed = ReefSimSpeed.normal;
  Timer? _driveTimer;
  Timer? _tidePersistTimer;
  bool _tideRunDirtyForPersist = false;
  bool _isPersistingOwnTideState = false;
  Object? _lastObservedRawActiveTide;
  int _lastObservedPersistedBest = 0;
  bool _showingEndCard = false;
  int _tideBestScore = 0;

  static TideRunState? _sanitizeRestoredTideRun(TideRunState? restored) {
    if (restored == null ||
        restored.outcome == TideRunOutcome.flooded ||
        restored.outcome == TideRunOutcome.completed) {
      return null;
    }
    if (restored.outcome == TideRunOutcome.pausedForDraft &&
        restored.currentDraftOptions.isEmpty) {
      return restored.copyWith(
        outcome: TideRunOutcome.inProgress,
        selectedDraftIndex: 0,
      );
    }
    return restored;
  }

  bool get _isTestEnv =>
      WidgetsBinding.instance.runtimeType.toString().contains('Test');

  int get _currentAnimElapsedMs =>
      _animController.lastElapsedDuration?.inMilliseconds ?? 0;

  void _pruneExpiredBoardBursts() {
    if (_boardBursts.isEmpty) return;
    final int nowMs = _currentAnimElapsedMs;
    _boardBursts.removeWhere(
      (ReefBoardBurstEvent b) => b.progressAt(nowMs) == null,
    );
  }

  void _persistTideRunState() {
    _tidePersistTimer?.cancel();
    _tidePersistTimer = null;
    _tideRunDirtyForPersist = false;
    _isPersistingOwnTideState = true;
    try {
      _gameNotifier.saveActiveTideRunState(
        _tideRunState,
        bestScore: _tideBestScore,
      );
      _lastObservedRawActiveTide = ref
          .read(ferrisGameProvider)
          .pocketRpgState[FerrisGameState.jsonKeyActiveTideRun];
      _lastObservedPersistedBest = _gameNotifier.persistedTideRunBestScore;
    } finally {
      _isPersistingOwnTideState = false;
    }
  }

  void _scheduleThrottledTidePersist({required bool forceImmediate}) {
    final TideRunState? tide = _tideRunState;
    if (forceImmediate ||
        tide == null ||
        tide.outcome != TideRunOutcome.inProgress ||
        tide.tick % _tideRunAutosaveTickInterval == 0) {
      _persistTideRunState();
      return;
    }
    _tideRunDirtyForPersist = true;
    if (_isTestEnv) return;
    _tidePersistTimer ??= Timer(_tideRunPersistDebounce, () {
      _tidePersistTimer = null;
      if (mounted && _tideRunDirtyForPersist) {
        _persistTideRunState();
      }
    });
  }

  void _syncDriveTimer() {
    _driveTimer?.cancel();
    _driveTimer = null;
    if (_isTestEnv || !mounted) return;
    if (_simSpeed == ReefSimSpeed.paused) return;
    if (ref.read(ferrisGameProvider).isPaused) return;

    final TideRunState? tide = _tideRunState;
    if (tide != null) {
      if (tide.outcome != TideRunOutcome.inProgress) return;
      final int intervalMs = _simSpeed == ReefSimSpeed.fast
          ? ReefFoundryConstants.tideRunFastTickIntervalMs
          : ReefFoundryConstants.tideRunTickIntervalMs;
      _driveTimer = Timer.periodic(Duration(milliseconds: intervalMs), (_) {
        if (!mounted ||
            _tideRunState == null ||
            _tideRunState!.outcome != TideRunOutcome.inProgress ||
            _simSpeed == ReefSimSpeed.paused ||
            ref.read(ferrisGameProvider).isPaused) {
          _driveTimer?.cancel();
          _driveTimer = null;
          return;
        }
        _stepTideRun();
      });
      return;
    }

    if (_simSpeed == ReefSimSpeed.fast) {
      _driveTimer = Timer.periodic(
        const Duration(
          milliseconds: ReefFoundryConstants.sandboxFastExtraTickIntervalMs,
        ),
        (_) {
          if (!mounted ||
              _tideRunState != null ||
              _simSpeed != ReefSimSpeed.fast) {
            _driveTimer?.cancel();
            _driveTimer = null;
            return;
          }
          final FerrisGameState cur = ref.read(ferrisGameProvider);
          if (!cur.isPaused) {
            ref.read(ferrisGameProvider.notifier).stepSimulation();
          }
        },
      );
    }
  }

  void _updateView(VoidCallback fn) => setState(fn);

  @override
  void initState() {
    super.initState();
    _gameNotifier = ref.read(ferrisGameProvider.notifier);
    _lastObservedRawActiveTide = ref
        .read(ferrisGameProvider)
        .pocketRpgState[FerrisGameState.jsonKeyActiveTideRun];
    _tideBestScore = _gameNotifier.persistedTideRunBestScore;
    _lastObservedPersistedBest = _tideBestScore;
    final TideRunState? restored =
        _sanitizeRestoredTideRun(_gameNotifier.restoreActiveTideRunState());
    if (restored != null) {
      _tideRunState = restored;
      _selectedTideMap = restored.mapLayout;
    } else if (widget.enableTideRunTimer) {
      _tideRunState = _createInitialTideRunState();
    }
    _animController = AnimationController(
      vsync: this,
      duration: const Duration(milliseconds: _animDurationMs),
    )..addListener(_pruneExpiredBoardBursts);
    if (!_isTestEnv || AnimatedFerrisMascot.debugForceAnimationInTests) {
      _animController.repeat();
    } else {
      _animController.value = _testStaticAnimValue;
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) return;
      _gameNotifier.ensureAutoFeedDefaultOffUntilOptIn();
      _syncDriveTimer();
      unawaited(
        SystemChannels.textInput.invokeMethod<void>(_textInputHideMethod),
      );
      _focusNode.requestFocus();
    });
  }

  @override
  void dispose() {
    _driveTimer?.cancel();
    _tidePersistTimer?.cancel();
    if (_tideRunDirtyForPersist) {
      _tideRunDirtyForPersist = false;
      final TideRunState? pendingTide = _tideRunState;
      final int pendingBest = _tideBestScore;
      final FerrisGameNotifier notifier = _gameNotifier;
      Future<void>.microtask(() {
        if (notifier.mounted) {
          notifier.saveActiveTideRunState(pendingTide, bestScore: pendingBest);
        }
      });
    }
    _focusNode.dispose();
    _animController.removeListener(_pruneExpiredBoardBursts);
    _animController.dispose();
    super.dispose();
  }

  void _spawnBoardBurst(int col, int row, Color color) {
    setState(() {
      _pruneExpiredBoardBursts();
      if (_boardBursts.length >= _maxConcurrentBoardBursts) {
        _boardBursts.removeAt(0);
      }
      _boardBursts.add(
        ReefBoardBurstEvent(
          col: col.clamp(0, FerrisGameConstants.gridCols - 1),
          row: row.clamp(0, FerrisGameConstants.gridRows - 1),
          createdAtElapsedMs: _currentAnimElapsedMs,
          color: color,
        ),
      );
    });
  }

  void _updateHoverCell(int col, int row) {
    final int clampedCol = col.clamp(0, FerrisGameConstants.gridCols - 1);
    final int clampedRow = row.clamp(0, FerrisGameConstants.gridRows - 1);
    if (_hoverCol != clampedCol || _hoverRow != clampedRow) {
      setState(() {
        _hoverCol = clampedCol;
        _hoverRow = clampedRow;
      });
    }
  }

  void _clearHoverCell() {
    if (_hoverCol != -1 || _hoverRow != -1) {
      setState(() {
        _hoverCol = -1;
        _hoverRow = -1;
      });
    }
  }

  void _updateFocusedCursor(int col, int row) {
    final int clampedCol = col.clamp(0, FerrisGameConstants.gridCols - 1);
    final int clampedRow = row.clamp(0, FerrisGameConstants.gridRows - 1);
    if (_cursorCol != clampedCol || _cursorRow != clampedRow) {
      setState(() {
        _cursorCol = clampedCol;
        _cursorRow = clampedRow;
      });
    }
  }

  void _onGameStateChanged(
    FerrisGameState? previous,
    FerrisGameState next,
  ) {
    // Sync or clear local Tide Run state whenever an external reset, slot load,
    // or disk hydration updates persisted Tide Run metadata.
    if (!_isPersistingOwnTideState) {
      final Object? nextRawTide =
          next.pocketRpgState[FerrisGameState.jsonKeyActiveTideRun];
      final int nextBest = safeJsonInt(
        next.pocketRpgState[FerrisGameState.jsonKeyTideRunBestScore],
        0,
        min: 0,
      );
      if (!identical(nextRawTide, _lastObservedRawActiveTide)) {
        _lastObservedRawActiveTide = nextRawTide;
        _lastObservedPersistedBest = nextBest;
        final TideRunState? synced = _sanitizeRestoredTideRun(
          nextRawTide is Map
              ? TideRunState.tryFromJson(nextRawTide.cast<String, Object?>())
              : null,
        );
        _tidePersistTimer?.cancel();
        _tidePersistTimer = null;
        _tideRunDirtyForPersist = false;
        setState(() {
          _tideRunState = synced;
          _tideBestScore = nextBest;
          if (synced != null) {
            _selectedTideMap = synced.mapLayout;
          }
          _selectedTideCard = null;
          _tideEraseMode = false;
          _showingEndCard = false;
          _cursorCol = -1;
          _cursorRow = -1;
        });
        _syncDriveTimer();
        return;
      }
      if (nextBest != _lastObservedPersistedBest) {
        _lastObservedPersistedBest = nextBest;
        _tideBestScore = nextBest;
      }
    }

    // Strict Dual-State Isolation: ignore hidden Sandbox ticks during Tide Run!
    if (_tideRunState != null) return;

    if (previous != null &&
        next.simulationTick > previous.simulationTick &&
        next.totalTokensRefined == previous.totalTokensRefined) {
      final Set<int> survivingIds = next.packets.map((p) => p.id).toSet();
      for (final PacketEntity prevPacket in previous.packets) {
        if (prevPacket.isBug || survivingIds.contains(prevPacket.id)) continue;
        final ReefTile t = previous.tileAt(prevPacket.col, prevPacket.row);
        final int outC = prevPacket.col + t.direction.dx;
        final int outR = prevPacket.row + t.direction.dy;
        final bool fellOffBorder = outC < 0 ||
            outC >= FerrisGameConstants.gridCols ||
            outR < 0 ||
            outR >= FerrisGameConstants.gridRows;
        if (fellOffBorder) {
          _spawnBoardBurst(
            prevPacket.col,
            prevPacket.row,
            ReefFoundryConstants.fizzleSlateColor,
          );
          break;
        }
      }
    }

    if (previous != null &&
        next.computeTokens > previous.computeTokens &&
        previous.computeTokens > 0) {
      _spawnBoardBurst(
        FerrisGameConstants.coreNestCol,
        FerrisGameConstants.coreNestRow,
        ReefFoundryConstants.tokenGoldBurst,
      );
      FerrisSoundEffectsService.instance.play(
        FerrisSoundCue.covePacketCash,
        enabled: next.soundEnabled,
        isTestEnvironment: _isTestEnv,
      );
    }
  }

  void _cycleSimulationSpeed(
      FerrisGameState game, FerrisGameNotifier notifier) {
    final ReefSimSpeed currentEffective =
        game.isPaused ? ReefSimSpeed.paused : _simSpeed;
    final ReefSimSpeed nextSpeed = currentEffective.next;
    setState(() {
      _simSpeed = nextSpeed;
    });
    if (_tideRunState == null) {
      final bool shouldBePaused = nextSpeed == ReefSimSpeed.paused;
      if (game.isPaused != shouldBePaused) {
        notifier.togglePauseInGame();
      }
    } else if (game.isPaused && nextSpeed != ReefSimSpeed.paused) {
      notifier.togglePauseInGame();
    }
    _syncDriveTimer();
  }

  void _toggleTideRun(FerrisGameThemePalette palette) {
    if (_tideRunState == null) {
      _launchTideRun(_selectedTideMap);
    } else {
      _requestExitTideRunToSandbox(palette);
    }
  }

  Widget _buildHeaderBar({
    required FerrisGameThemePalette palette,
    required FerrisGameState game,
    required FerrisGameState effectiveGame,
    required FerrisGameNotifier notifier,
    required int pearlsPerMin,
    required int sparksPerMin,
    required ReefTile? focusedStation,
    required bool hasBuildableFocusedStation,
  }) {
    final TideRunState? tideRun = _tideRunState;
    final ReefSimSpeed effectiveSpeed =
        game.isPaused ? ReefSimSpeed.paused : _simSpeed;

    return ReefFoundryHeaderBar(
      palette: palette,
      game: effectiveGame,
      pearlsPerMin: pearlsPerMin,
      sparksPerMin: sparksPerMin,
      tideRunState: tideRun,
      cursorCol: _cursorCol,
      cursorRow: _cursorRow,
      simSpeed: effectiveSpeed,
      isTideEraseMode: _tideEraseMode,
      onToggleTideRun: () => _toggleTideRun(palette),
      onSelectSandboxMode: () => _requestExitTideRunToSandbox(palette),
      onOpenTideLauncher: () => showReefTideLauncherPopover(
        context: context,
        palette: palette,
        selectedMap: _selectedTideMap,
        earnedStars: _computeEarnedTideStars(game),
        hasActiveRun: tideRun != null,
        activeWeek: tideRun?.week ?? 1,
        activeScore: tideRun?.score ?? 0,
        onFinishAndCashOut: tideRun != null ? _finishAndCashOutTideRun : null,
        onAbortToSandbox: tideRun != null ? _exitTideRunToSandbox : null,
        onLaunchRun: _launchTideRun,
      ),
      onCycleSpeed: () => _cycleSimulationSpeed(game, notifier),
      onOpenBlueprints: () => showReefBlueprintsPopover(
        context: context,
        palette: palette,
        playerLevel: game.level,
        availableShells: game.computeTokens,
        currentGrid: game.gridTiles,
        onApplyBlueprint: notifier.applyBlueprint,
      ),
      onOpenAutoPilot: () => showReefAutoPilotPopover(
        context: context,
        palette: palette,
        initialEnabledRules: game.enabledAutoRules,
        onToggleRule: notifier.toggleAutoPilotRuleWithOptIn,
      ),
      onOpenStrategyGuide: () => showReefStrategyGuidePopover(
        context: context,
        palette: palette,
      ),
      onStepSimulation: () {
        if (_tideRunState != null) {
          _stepTideRun(persistImmediately: true);
          return;
        }
        notifier.stepSimulation(forceWhenPaused: true);
      },
      onRotateNode: () {
        if (_tideRunState != null) {
          if (hasBuildableFocusedStation && focusedStation != null) {
            _spawnBoardBurst(
              focusedStation.col,
              focusedStation.row,
              focusedStation.kind.accentColor,
            );
            setState(() {
              _tideRunState = _tideRunState!.rotateTile(
                focusedStation.col,
                focusedStation.row,
              );
            });
            _persistTideRunState();
          } else {
            setState(() {
              _tidePlaceDirection = _tidePlaceDirection.rotatedClockwise;
            });
          }
          return;
        }
        if (hasBuildableFocusedStation && focusedStation != null) {
          _spawnBoardBurst(
            focusedStation.col,
            focusedStation.row,
            focusedStation.kind.accentColor,
          );
          notifier.rotateGridTile(focusedStation.col, focusedStation.row);
        } else {
          notifier.rotateBuildDirection();
        }
      },
      onUpgradeNode: () {
        if (_tideRunState != null) {
          if (focusedStation != null) {
            _spawnBoardBurst(
              focusedStation.col,
              focusedStation.row,
              focusedStation.kind.accentColor,
            );
            _upgradeTideStation(focusedStation.col, focusedStation.row);
          }
          return;
        }
        if (hasBuildableFocusedStation && focusedStation != null) {
          _spawnBoardBurst(
            focusedStation.col,
            focusedStation.row,
            focusedStation.kind.accentColor,
          );
          notifier.upgradeGridTile(focusedStation.col, focusedStation.row);
        } else {
          notifier.upgradeBestPlacedNode();
        }
      },
      onEraseModeToggle: () {
        if (_tideRunState != null) {
          setState(() {
            _tideEraseMode = !_tideEraseMode;
            if (_tideEraseMode) {
              _selectedTideCard = null;
            }
          });
          return;
        }
        notifier.selectBuildNodeKind(
          game.selectedBuildKind == ReefNodeKind.empty
              ? ReefNodeKind.quantizer
              : ReefNodeKind.empty,
        );
      },
    );
  }

  Widget _buildLagoonCanvas({
    required FerrisGameThemePalette palette,
    required FerrisGameState game,
    required FerrisGameState effectiveGame,
    required FerrisGameNotifier notifier,
    required Set<int> disconnectedTiles,
    required ({
      int fromCol,
      int fromRow,
      int toCol,
      int toRow
    })? onboardingArrow,
  }) {
    final TideRunState? tideRun = _tideRunState;
    final ReefNodeKind? previewKind = tideRun != null
        ? (_tideEraseMode
            ? null
            : (_selectedTideCard != null
                ? _selectedTideCard!.nodeKind
                : (tideRun.canPlaceStream() ? ReefNodeKind.conveyor : null)))
        : (game.selectedBuildKind.isBuildablePaletteItem
            ? game.selectedBuildKind
            : null);
    final GridDirection previewDir =
        tideRun != null ? _tidePlaceDirection : game.selectedBuildDirection;

    return ReefFoundryLagoonCanvas(
      palette: palette,
      game: effectiveGame,
      animController: _animController,
      cursorCol: _cursorCol,
      cursorRow: _cursorRow,
      hoverCol: _hoverCol,
      hoverRow: _hoverRow,
      boardBursts: _boardBursts,
      currentElapsedMs: () => _currentAnimElapsedMs,
      tideStationQueues: tideRun?.stationQueues,
      tideMapLayout: tideRun?.mapLayout,
      clearedRocks: tideRun?.clearedRocks ?? const <String>{},
      disconnectedTileIndices: disconnectedTiles,
      previewNodeKind: previewKind,
      previewDirection: previewDir,
      highlightDredgeTargets:
          tideRun != null && _selectedTideCard == DraftCardKind.dredge,
      onboardingArrow: onboardingArrow,
      onHover: _updateHoverCell,
      onHoverExit: _clearHoverCell,
      onTapTile: (col, row) {
        final bool wasAlreadyFocused = _cursorCol == col && _cursorRow == row;
        _updateFocusedCursor(col, row);
        // Strict Dual-State Isolation: Tide Run taps NEVER touch Sandbox notifier!
        if (_tideRunState != null) {
          _handleTideTileTap(col, row, isSecondTap: wasAlreadyFocused);
          return;
        }
        final ReefTile tappedTile = effectiveGame.tileAt(col, row);
        _spawnBoardBurst(
          col,
          row,
          tappedTile.kind != ReefNodeKind.empty
              ? tappedTile.kind.accentColor
              : game.selectedBuildKind.accentColor,
        );
        final bool isEraseMode = game.selectedBuildKind == ReefNodeKind.empty;
        final bool isReadyCapacitor =
            tappedTile.kind == ReefNodeKind.capacitor &&
                tappedTile.charge >=
                    FerrisGameConstants.capacitorReadyChargeThreshold;
        if (tappedTile.kind == ReefNodeKind.empty ||
            tappedTile.kind == ReefNodeKind.coreNest ||
            isEraseMode ||
            isReadyCapacitor ||
            notifier.hasBugNearTile(col, row) ||
            wasAlreadyFocused) {
          notifier.onGridTileTapped(col, row);
        } else {
          notifier.inspectOccupiedTile(col, row);
        }
      },
      onDragConnect: (fromCol, fromRow, toCol, toRow) {
        if (_tideRunState != null) {
          _connectTideTiles(fromCol, fromRow, toCol, toRow);
          _spawnBoardBurst(toCol, toRow, ReefFoundryConstants.tealLineColor);
          _updateFocusedCursor(toCol, toRow);
          return;
        }
        notifier.dragConnectTiles(fromCol, fromRow, toCol, toRow);
        _spawnBoardBurst(toCol, toRow, ReefFoundryConstants.coralLineColor);
        _updateFocusedCursor(toCol, toRow);
      },
      onLongPressTile: (col, row) {
        _updateFocusedCursor(col, row);
        _spawnBoardBurst(col, row, _ochreAccentColor);
        if (_tideRunState != null) {
          _upgradeTideStation(col, row);
          return;
        }
        notifier.upgradeGridTile(col, row);
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final FerrisGameThemePalette palette = FerrisGameThemePalette.of(context);
    final FerrisGameState game = ref.watch(ferrisGameProvider);
    final FerrisGameNotifier notifier = ref.read(ferrisGameProvider.notifier);

    ref.listen<FerrisGameState>(ferrisGameProvider, _onGameStateChanged);
    ref.listen<bool>(
      ferrisGameProvider.select((FerrisGameState s) => s.isPaused),
      (bool? previous, bool next) {
        if (next && _tideRunDirtyForPersist) {
          _persistTideRunState();
        }
        _syncDriveTimer();
      },
    );

    final TideRunState? tideRun = _tideRunState;
    final FerrisGameState effectiveGame =
        tideRun?.toCanvasGameState(game) ?? game;
    final productionRates = FerrisReefSimulator.computePearlsPerMinute(
      effectiveGame.gridTiles,
      moodMultiplier:
          game.effectiveFoundryMultiplier * game.coveDeliveryMultiplier,
      packets: effectiveGame.packets,
    );
    final int pearlsPerMin = productionRates.pearlsPerMinute.round();
    final int sparksPerMin = productionRates.sparksPerMinute.round();
    final networkStats = FerrisReefSimulator.inspectNetworkStats(
      effectiveGame.gridTiles,
      effectiveGame.packets,
    );
    final Set<int> disconnectedTiles =
        FerrisReefProductionCalculator.findDisconnectedOrLoopingTiles(
      effectiveGame.gridTiles,
    );
    final ({int fromCol, int fromRow, int toCol, int toRow})? onboardingArrow =
        tideRun == null
            ? FerrisReefProductionCalculator.findStarterOnboardingGap(
                effectiveGame.gridTiles,
              )
            : null;

    final ReefTile? focusedStation = (_cursorCol >= 0 && _cursorRow >= 0)
        ? effectiveGame.tileAt(_cursorCol, _cursorRow)
        : null;
    final bool hasBuildableFocusedStation =
        focusedStation != null && focusedStation.kind.isBuildablePaletteItem;
    final ReefNodeKind portraitExplainKind =
        (focusedStation != null && focusedStation.kind != ReefNodeKind.empty)
            ? focusedStation.kind
            : game.selectedBuildKind;

    return Material(
      color: palette.boardBg,
      child: Focus(
        focusNode: _focusNode,
        autofocus: true,
        onKeyEvent: (node, event) =>
            _handleReefKeyEvent(node, event, game, notifier),
        child: Stack(
          children: <Widget>[
            Padding(
              padding: const EdgeInsets.fromLTRB(10.0, 2.0, 10.0, 4.0),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: <Widget>[
                  _buildHeaderBar(
                    palette: palette,
                    game: game,
                    effectiveGame: effectiveGame,
                    notifier: notifier,
                    pearlsPerMin: pearlsPerMin,
                    sparksPerMin: sparksPerMin,
                    focusedStation: focusedStation,
                    hasBuildableFocusedStation: hasBuildableFocusedStation,
                  ),
                  Expanded(
                    child: LayoutBuilder(
                      builder: (BuildContext ctx, BoxConstraints constraints) {
                        final bool isCompactW = constraints.maxWidth <
                            ReefFoundryConstants.compactControlsBreakpoint;
                        final double hPad = isCompactW ? 10.0 : 4.0;
                        final double usableW =
                            math.max(120.0, constraints.maxWidth - hPad * 2);
                        final double boardHAtFullW =
                            usableW / ReefFoundryConstants.boardAspectRatio;
                        final double textScale = MediaQuery.textScalerOf(ctx)
                            .scale(1.0)
                            .clamp(
                              1.0,
                              ReefFoundryConstants.maxPortraitStripTextScale,
                            );
                        final double minPortraitStripSpace =
                            ReefFoundryConstants.portraitStripBaseHeight *
                                    textScale +
                                ReefFoundryConstants.portraitStripGap +
                                ReefFoundryConstants.boardVerticalPadding * 2;
                        final bool showPortraitStrip = constraints.maxHeight >
                            boardHAtFullW + minPortraitStripSpace;

                        final Widget board = Padding(
                          padding: EdgeInsets.symmetric(
                            horizontal: hPad,
                            vertical: ReefFoundryConstants.boardVerticalPadding,
                          ),
                          child: AspectRatio(
                            aspectRatio: ReefFoundryConstants.boardAspectRatio,
                            child: _buildLagoonCanvas(
                              palette: palette,
                              game: game,
                              effectiveGame: effectiveGame,
                              notifier: notifier,
                              disconnectedTiles: disconnectedTiles,
                              onboardingArrow: onboardingArrow,
                            ),
                          ),
                        );
                        if (!showPortraitStrip) {
                          return Center(child: board);
                        }
                        return Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: <Widget>[
                            board,
                            const SizedBox(
                              height: ReefFoundryConstants.portraitStripGap,
                            ),
                            Flexible(
                              child: SingleChildScrollView(
                                child: Padding(
                                  padding:
                                      EdgeInsets.symmetric(horizontal: hPad),
                                  child: ReefPortraitStatusCard(
                                    palette: palette,
                                    effectiveGame: effectiveGame,
                                    focusedStation: focusedStation,
                                    selectedBuildKind: game.selectedBuildKind,
                                    selectedKindExplanation:
                                        ReefFoundryControlsBar
                                            .dockItemPlayfulExplanation(
                                      portraitExplainKind,
                                    ),
                                    tideRunState: tideRun,
                                    connectedRoutes:
                                        productionRates.connectedRoutes,
                                    activeSynergyCount:
                                        networkStats.activeSynergyCount,
                                    unlinkedCount: disconnectedTiles.length,
                                    topSynergyLabel:
                                        networkStats.topSynergyLabel,
                                  ),
                                ),
                              ),
                            ),
                          ],
                        );
                      },
                    ),
                  ),
                  const SizedBox(height: 3.0),
                  ReefFoundryControlsBar(
                    palette: palette,
                    game: game,
                    notifier: notifier,
                    tideRunState: tideRun,
                    selectedTideCard: _selectedTideCard,
                    onSelectTideCard: (DraftCardKind? card) {
                      setState(() {
                        _selectedTideCard = card;
                        if (card != null) {
                          _tideEraseMode = false;
                        }
                      });
                    },
                    onPlaceStream: _placeTideStream,
                    onSelectDraftCard: _selectTideDraftCard,
                    onConfirmDraftCard: _confirmTideDraftCard,
                    onUpgradeStation: _upgradeTideStation,
                    onCashOutTideRun: _finishAndCashOutTideRun,
                    onExitTideRun: () => _requestExitTideRunToSandbox(palette),
                  ),
                ],
              ),
            ),
            if (tideRun != null &&
                tideRun.outcome == TideRunOutcome.pausedForDraft &&
                tideRun.currentDraftOptions.isNotEmpty)
              Positioned.fill(
                child: ReefTideDraftModal(
                  week: tideRun.week,
                  options: tideRun.currentDraftOptions,
                  selectedIndex: tideRun.selectedDraftIndex,
                  onSelect: _selectTideDraftCard,
                  onConfirm: _confirmTideDraftCard,
                ),
              ),
          ],
        ),
      ),
    );
  }
}
