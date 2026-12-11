part of 'ferris_arcade_games_view.dart';

/// Arena rendering, aspect-balanced desktop framing, ready overlay,
/// and gesture surface extension for [FerrisArcadeGamesView].
extension _FerrisArcadeGameArenaExt on _FerrisArcadeGamesViewState {
  Widget _buildTokenCatcherGame(
    FerrisGameThemePalette palette,
    FerrisGameState game,
    FerrisGameNotifier notifier,
  ) {
    final int currentScore = game.catcherScore;
    final int bestScore = game.highScoreCatcher;
    final bool isNewBest =
        currentScore > 0 && currentScore > game.arcadeRunStartBest;
    final int waveNumber =
        TidepoolWaveArchetype.waveNumberForPearlsCaught(_pearlsCaughtThisRun);
    final TidepoolWaveArchetype waveArchetype =
        FerrisReefSimulator.resolveWaveArchetype(waveNumber);
    final int gracePipsRemaining =
        (FerrisArcadeConstants.missedPearlsPerShieldLoss - _missedPearls)
            .clamp(0, FerrisArcadeConstants.missedPearlsPerShieldLoss);
    final double comboMult =
        FerrisArcadeSimulator.comboMultiplierFor(game.catcherCombo);

    return LayoutBuilder(
      builder: (context, outerConstraints) {
        final bool isTouchViewport = outerConstraints.maxWidth <
            FerrisArcadeConstants.touchHintBreakpoint;
        _lastIsTouchViewport = isTouchViewport;

        return Stack(
          fit: StackFit.expand,
          children: <Widget>[
            // Full-bleed underwater lagoon frame flanking the centered reef stage
            AnimatedBuilder(
              animation: _smoothLoopController,
              builder: (context, _) => CustomPaint(
                painter: ArcadeLagoonFramePainter(
                  subTickPhase: _smoothLoopController.value,
                  waveArchetype: waveArchetype,
                  isDark: palette.isDark,
                  isFeverActive: _feverSecRemaining > 0.0,
                ),
              ),
            ),
            Padding(
              padding: const EdgeInsets.fromLTRB(10.0, 6.0, 10.0, 8.0),
              child: Center(
                child: ConstrainedBox(
                  constraints: const BoxConstraints(
                    maxWidth: FerrisArcadeConstants.maxArenaWidth,
                  ),
                  child: Container(
                    decoration: BoxDecoration(
                      color: palette.boardBg,
                      borderRadius: BorderRadius.circular(
                        FerrisArcadeConstants.arenaBorderRadius,
                      ),
                      border: Border.all(
                        color: _feverSecRemaining > 0.0
                            ? ArcadeEffectsPainter.feverGold
                                .withValues(alpha: 0.72)
                            : palette.subtleBorder.withValues(alpha: 0.8),
                        width: _feverSecRemaining > 0.0 ? 1.8 : 1.0,
                      ),
                    ),
                    clipBehavior: Clip.antiAlias,
                    child: LayoutBuilder(
                      builder: (context, constraints) {
                        final bool isCompactWidth = constraints.maxWidth <
                            FerrisArcadeConstants.compactWidthBreakpoint;
                        return Column(
                          children: <Widget>[
                            _buildTokenCatcherTopHud(
                              palette: palette,
                              game: game,
                              notifier: notifier,
                              currentScore: currentScore,
                              bestScore: bestScore,
                              isNewBest: isNewBest,
                              waveNumber: waveNumber,
                              waveArchetype: waveArchetype,
                              comboMult: comboMult,
                              gracePipsRemaining: gracePipsRemaining,
                              isCompactWidth: isCompactWidth,
                            ),
                            Expanded(
                              child: LayoutBuilder(
                                builder: (context, arenaConstraints) {
                                  if (arenaConstraints.maxWidth.isFinite &&
                                      arenaConstraints.maxWidth > 120.0) {
                                    _lastArenaWidth = arenaConstraints.maxWidth;
                                  }
                                  if (arenaConstraints.maxHeight.isFinite &&
                                      arenaConstraints.maxHeight > 120.0) {
                                    _lastArenaHeight =
                                        arenaConstraints.maxHeight;
                                  }
                                  return ClipRect(
                                    child: _buildTokenCatcherArenaSurface(
                                      palette: palette,
                                      game: game,
                                      notifier: notifier,
                                      arenaW: arenaConstraints.maxWidth,
                                      arenaH: arenaConstraints.maxHeight,
                                      currentScore: currentScore,
                                      bestScore: bestScore,
                                      isNewBest: isNewBest,
                                      waveNumber: waveNumber,
                                      waveArchetype: waveArchetype,
                                      isTouchViewport: isTouchViewport,
                                    ),
                                  );
                                },
                              ),
                            ),
                          ],
                        );
                      },
                    ),
                  ),
                ),
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _buildTokenCatcherTopHud({
    required FerrisGameThemePalette palette,
    required FerrisGameState game,
    required FerrisGameNotifier notifier,
    required int currentScore,
    required int bestScore,
    required bool isNewBest,
    required int waveNumber,
    required TidepoolWaveArchetype waveArchetype,
    required double comboMult,
    required int gracePipsRemaining,
    required bool isCompactWidth,
  }) {
    return Container(
      padding: EdgeInsets.symmetric(
        horizontal: isCompactWidth
            ? FerrisArcadeConstants.topHudCompactPaddingH
            : FerrisArcadeConstants.topHudPaddingH,
        vertical: FerrisArcadeConstants.topHudPaddingV,
      ),
      decoration: BoxDecoration(
        color: palette.cardBg.withValues(alpha: 0.78),
        border: Border(
          bottom: BorderSide(
            color: palette.subtleBorder,
            width: FerrisArcadeConstants.topHudSubtleBorderWidth,
          ),
        ),
      ),
      child: AnimatedBuilder(
        animation: _smoothLoopController,
        builder: (context, _) => ArcadeTopHudBar(
          palette: palette,
          currentScore: currentScore,
          bestScore: bestScore,
          isNewBest: isNewBest,
          waveNumber: waveNumber,
          pearlsCaughtInWave:
              _pearlsCaughtThisRun % TidepoolWaveArchetype.pearlsPerWave,
          waveArchetype: waveArchetype,
          catcherCombo: game.catcherCombo,
          comboMult: comboMult,
          feverSecRemaining: _feverSecRemaining,
          feverMaxDurationSec: FerrisArcadeConstants.feverDurationSec *
              game.arcadeFeverDurationMultiplier,
          magnetSecRemaining: _magnetSecRemaining,
          slowMoSecRemaining: _slowMoSecRemaining,
          bubbleAegisCharges: _bubbleAegisCharges,
          lives: _lives,
          gracePipsRemaining: gracePipsRemaining,
          isCompactWidth: isCompactWidth,
          snapCooldownRemaining: _snapCooldownRemaining,
          dashCooldownRemaining: _dashCooldownRemaining,
          isGameOver: _isGameOver,
          isPaused: game.isPaused || _isResetConfirmOpen,
          onRestartRun: () => _requestRestartRun(notifier),
          onTriggerSnap: () => _triggerTidalSnap(notifier),
          onTriggerDash: () => _triggerTidalDash(notifier),
        ),
      ),
    );
  }

  Widget _buildTokenCatcherArenaSurface({
    required FerrisGameThemePalette palette,
    required FerrisGameState game,
    required FerrisGameNotifier notifier,
    required double arenaW,
    required double arenaH,
    required int currentScore,
    required int bestScore,
    required bool isNewBest,
    required int waveNumber,
    required TidepoolWaveArchetype waveArchetype,
    required bool isTouchViewport,
  }) {
    return MouseRegion(
      onExit: (_) => _hoverTargetX = null,
      onHover: (event) {
        if (_isInputBlocked || _isGameOver) return;
        if (arenaW > 0 && arenaW.isFinite) {
          final CatcherHorizontalBounds bounds =
              FerrisArcadeSimulator.computeCatcherHorizontalBounds(arenaW);
          final double targetX = (event.localPosition.dx / arenaW).clamp(
            bounds.minX,
            bounds.maxX,
          );
          _hoverTargetX = targetX;
          if (_isTestEnv) {
            final double maxStep =
                FerrisGameConstants.catcherMaxHoverStepPerEvent;
            final double steppedX = _localCatcherX +
                (targetX - _localCatcherX).clamp(-maxStep, maxStep);
            _setCatcherX(steppedX, notifier, syncProviderImmediately: true);
          }
        }
      },
      child: Listener(
        behavior: HitTestBehavior.translucent,
        onPointerDown: (PointerDownEvent event) {
          _activeArenaPointers.add(event.pointer);
          if (_activeArenaPointers.length == 2 &&
              !_isInputBlocked &&
              !_isGameOver) {
            if (!_hasRunStarted) _startRun();
            _triggerTidalSnap(notifier);
          }
        },
        onPointerUp: (PointerUpEvent event) {
          _activeArenaPointers.remove(event.pointer);
        },
        onPointerCancel: (PointerCancelEvent event) {
          _activeArenaPointers.remove(event.pointer);
        },
        child: GestureDetector(
          key: const Key(FerrisArcadeConstants.arenaKey),
          behavior: HitTestBehavior.opaque,
          onTapDown: (TapDownDetails details) {
            if (_isInputBlocked || _isGameOver) return;
            if (arenaW > 0 && arenaW.isFinite) {
              if (!_hasRunStarted) {
                _startRun();
                return;
              }
              _hoverTargetX = null;
              _setCatcherX(
                details.localPosition.dx / arenaW,
                notifier,
                syncProviderImmediately: true,
              );
            }
          },
          onHorizontalDragStart: (DragStartDetails details) {
            if (_isInputBlocked || _isGameOver) return;
            final Duration ts = details.sourceTimeStamp ??
                WidgetsBinding.instance.currentSystemFrameTimeStamp;
            _dragStartTimestamp = ts;
            _dragLastTimestamp = ts;
            _dragStartLocalX = details.localPosition.dx;
            _dragLastLocalX = details.localPosition.dx;
          },
          onHorizontalDragUpdate: (DragUpdateDetails details) {
            if (_isInputBlocked || _isGameOver) return;
            if (arenaW > 0 && arenaW.isFinite) {
              if (!_hasRunStarted) _startRun();
              _hoverTargetX = null;
              _dragLastTimestamp = details.sourceTimeStamp ??
                  WidgetsBinding.instance.currentSystemFrameTimeStamp;
              _dragLastLocalX = details.localPosition.dx;
              if (details.delta.dx != 0.0) {
                _lastFacingDir = details.delta.dx > 0.0 ? 1.0 : -1.0;
              }
              _setCatcherX(details.localPosition.dx / arenaW, notifier);
            }
          },
          onHorizontalDragEnd: (DragEndDetails details) {
            final Duration? startTs = _dragStartTimestamp;
            final Duration? lastTs = _dragLastTimestamp;
            final double? startX = _dragStartLocalX;
            final double? endX = _dragLastLocalX;
            _dragStartTimestamp = null;
            _dragLastTimestamp = null;
            _dragStartLocalX = null;
            _dragLastLocalX = null;
            if (_isInputBlocked || _isGameOver) return;
            if (startTs == null ||
                lastTs == null ||
                startX == null ||
                endX == null) {
              return;
            }
            final int elapsedMs = (lastTs - startTs).inMilliseconds;
            final double vx = details.velocity.pixelsPerSecond.dx;
            if (FerrisArcadeSimulator.isDashFlickGesture(
              velocityPxPerSec: vx,
              netDeltaPx: endX - startX,
              durationMs: elapsedMs,
            )) {
              _triggerTidalDash(
                notifier,
                directionOverride: vx > 0.0 ? 1.0 : -1.0,
              );
            }
          },
          onHorizontalDragCancel: () {
            _dragStartTimestamp = null;
            _dragLastTimestamp = null;
            _dragStartLocalX = null;
            _dragLastLocalX = null;
          },
          child: _buildTokenCatcherArenaStack(
            palette: palette,
            game: game,
            notifier: notifier,
            arenaW: arenaW,
            arenaH: arenaH,
            currentScore: currentScore,
            bestScore: bestScore,
            isNewBest: isNewBest,
            waveNumber: waveNumber,
            waveArchetype: waveArchetype,
            isTouchViewport: isTouchViewport,
          ),
        ),
      ),
    );
  }

  Offset _computeShakeOffset() {
    if (_screenShakeSecRemaining <= 0.0) return Offset.zero;
    final double ratio = (_screenShakeSecRemaining /
            FerrisArcadeConstants.screenShakeDurationSec)
        .clamp(0.0, 1.0);
    final double amp = FerrisArcadeConstants.screenShakeAmplitudePx * ratio;
    final double phase = _elapsedSec * 58.0;
    return Offset(math.sin(phase) * amp, math.cos(phase * 1.3) * amp * 0.6);
  }

  Widget _buildTokenCatcherArenaStack({
    required FerrisGameThemePalette palette,
    required FerrisGameState game,
    required FerrisGameNotifier notifier,
    required double arenaW,
    required double arenaH,
    required int currentScore,
    required int bestScore,
    required bool isNewBest,
    required int waveNumber,
    required TidepoolWaveArchetype waveArchetype,
    required bool isTouchViewport,
  }) {
    final band = _computeDynamicCatchBand(isTouchOverride: isTouchViewport);
    return AnimatedBuilder(
      animation: _smoothLoopController,
      builder: (context, _) {
        final Offset shake = _computeShakeOffset();
        return Transform.translate(
          offset: shake,
          child: Stack(
            children: <Widget>[
              CustomPaint(
                size: Size(arenaW, arenaH),
                painter: TokenCatcherArenaPainter(
                  items: _isGameOver
                      ? const <FallingArcadeItem>[]
                      : List<FallingArcadeItem>.unmodifiable(_localItems),
                  bursts: _bursts,
                  telegraphs: _isGameOver
                      ? const <HazardTelegraph>[]
                      : List<HazardTelegraph>.unmodifiable(_telegraphs),
                  homingBolts: _isGameOver
                      ? const <ParryHomingBolt>[]
                      : List<ParryHomingBolt>.unmodifiable(_homingBolts),
                  dashGhosts: _isGameOver
                      ? const <DashTrailGhost>[]
                      : List<DashTrailGhost>.unmodifiable(_dashGhosts),
                  activeBoss: _isGameOver ? null : _activeBoss,
                  elapsedSec: _elapsedSec,
                  catcherX: _localCatcherX,
                  catcherCenterNormalizedY: band.centerY,
                  subTickPhase: _smoothLoopController.value,
                  equippedHat: game.equippedCosmetics.hat,
                  waveNumber: waveNumber,
                  waveArchetype: waveArchetype,
                  feverSecRemaining: _feverSecRemaining,
                  magnetSecRemaining: _magnetSecRemaining,
                  slowMoSecRemaining: _slowMoSecRemaining,
                  bubbleAegisCharges: _bubbleAegisCharges,
                  caughtComboCount: game.catcherCombo,
                  snapWaveProgress: (_snapWaveSecRemaining /
                          FerrisArcadeConstants.snapWaveDurationSec)
                      .clamp(0.0, 1.0),
                ),
              ),
              _buildCatcherMascotOverlay(
                game,
                arenaW,
                _localCatcherX,
                isTouchViewport,
              ),
              if (_activeBoss != null &&
                  !_activeBoss!.isDefeated &&
                  !_isGameOver)
                _buildBossBannerOverlay(palette, _activeBoss!),
              if (_hasRunStarted &&
                  !_isGameOver &&
                  !game.isPaused &&
                  !_isResetConfirmOpen &&
                  currentScore == 0 &&
                  _elapsedSec < FerrisArcadeConstants.runIntroHintDurationSec)
                _buildControlsHintChip(palette, isTouchViewport),
              if (isTouchViewport)
                Positioned(
                  bottom: FerrisArcadeConstants.directionButtonBottom,
                  left: FerrisArcadeConstants.directionButtonMarginH,
                  right: FerrisArcadeConstants.directionButtonMarginH,
                  child: ArcadeDirectionButtons(
                    palette: palette,
                    isDisabled:
                        game.isPaused || _isGameOver || _isResetConfirmOpen,
                    onMoveLeft: () {
                      if (_isInputBlocked || _isGameOver) return;
                      if (!_hasRunStarted) _startRun();
                      _hoverTargetX = null;
                      _lastFacingDir = -1.0;
                      _setCatcherX(
                        _localCatcherX - FerrisGameConstants.catcherStepX,
                        notifier,
                        syncProviderImmediately: true,
                      );
                    },
                    onMoveRight: () {
                      if (_isInputBlocked || _isGameOver) return;
                      if (!_hasRunStarted) _startRun();
                      _hoverTargetX = null;
                      _lastFacingDir = 1.0;
                      _setCatcherX(
                        _localCatcherX + FerrisGameConstants.catcherStepX,
                        notifier,
                        syncProviderImmediately: true,
                      );
                    },
                    onHoldLeftChanged: (bool held) {
                      if (held) {
                        if (_isInputBlocked || _isGameOver) return;
                        if (!_hasRunStarted) _startRun();
                        _hoverTargetX = null;
                        _holdingLeft = true;
                        _lastFacingDir = -1.0;
                        if (_isTestEnv) {
                          _setCatcherX(
                            _localCatcherX - FerrisGameConstants.catcherStepX,
                            notifier,
                            syncProviderImmediately: true,
                          );
                        }
                      } else {
                        _holdingLeft = false;
                        if (!_isGameOver && !_isInputBlocked) {
                          notifier.setCatcherPosition(_localCatcherX);
                        }
                      }
                    },
                    onHoldRightChanged: (bool held) {
                      if (held) {
                        if (_isInputBlocked || _isGameOver) return;
                        if (!_hasRunStarted) _startRun();
                        _hoverTargetX = null;
                        _holdingRight = true;
                        _lastFacingDir = 1.0;
                        if (_isTestEnv) {
                          _setCatcherX(
                            _localCatcherX + FerrisGameConstants.catcherStepX,
                            notifier,
                            syncProviderImmediately: true,
                          );
                        }
                      } else {
                        _holdingRight = false;
                        if (!_isGameOver && !_isInputBlocked) {
                          notifier.setCatcherPosition(_localCatcherX);
                        }
                      }
                    },
                  ),
                ),
              if (!_hasRunStarted &&
                  !_isGameOver &&
                  !game.isPaused &&
                  !_isResetConfirmOpen)
                _buildReadyToDiveOverlay(palette, isTouchViewport),
              if (game.isPaused && !_isGameOver && !_isResetConfirmOpen)
                _buildPausedOverlay(palette, notifier),
              if (_isResetConfirmOpen && !_isGameOver)
                _buildResetConfirmOverlay(
                  palette,
                  notifier,
                  waveNumber,
                  currentScore,
                ),
              if (_isGameOver)
                Positioned.fill(
                  child: ArcadeGameOverCard(
                    palette: palette,
                    isNewBest: isNewBest,
                    currentScore: currentScore,
                    bestScore: bestScore,
                    waveNumber: waveNumber,
                    payout: _lastPayout,
                    onPlayAgain: () => _restartRun(notifier),
                  ),
                ),
            ],
          ),
        );
      },
    );
  }

  Widget _buildBossBannerOverlay(
    FerrisGameThemePalette palette,
    ArcadeMiniBoss boss,
  ) {
    return Positioned(
      top: 8.0,
      left: 16.0,
      right: 16.0,
      child: IgnorePointer(
        child: Center(
          child: Container(
            key: const Key(FerrisArcadeConstants.bossBarKey),
            padding:
                const EdgeInsets.symmetric(horizontal: 10.0, vertical: 4.0),
            decoration: BoxDecoration(
              color: palette.cardBg.withValues(alpha: 0.82),
              borderRadius: BorderRadius.circular(999.0),
            ),
            child: Text(
              '${FerrisArcadeConstants.bossTitle} · ${boss.hp}/${boss.maxHp} HP · Parry to crack!',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: const TextStyle(
                color: FerrisHudAccents.amber,
                fontSize: 11.0,
                fontWeight: FontWeight.w800,
                fontFeatures: ArcadeScoreStyle.digits,
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildControlsHintChip(
    FerrisGameThemePalette palette,
    bool isTouchViewport,
  ) {
    return Positioned(
      top: 10.0,
      left: 16.0,
      right: 16.0,
      child: IgnorePointer(
        child: Center(
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: 10.0,
              vertical: 4.5,
            ),
            decoration: BoxDecoration(
              color: palette.cardBg.withValues(alpha: 0.78),
              borderRadius: BorderRadius.circular(999.0),
            ),
            child: Text(
              isTouchViewport
                  ? FerrisArcadeConstants.touchControlsHint
                  : FerrisArcadeConstants.desktopControlsHint,
              textAlign: TextAlign.center,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontSize: 11.0,
                fontWeight: FontWeight.w600,
                color: palette.secondaryText,
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildReadyToDiveOverlay(
    FerrisGameThemePalette palette,
    bool isTouchViewport,
  ) {
    return Positioned.fill(
      child: GestureDetector(
        key: const Key(FerrisArcadeConstants.readyOverlayKey),
        behavior: HitTestBehavior.translucent,
        onTap: _startRun,
        child: Center(
          child: SingleChildScrollView(
            padding: const EdgeInsets.symmetric(vertical: 8.0),
            child: Container(
              constraints: const BoxConstraints(maxWidth: 330.0),
              margin: const EdgeInsets.symmetric(horizontal: 16.0),
              padding: const EdgeInsets.symmetric(
                horizontal: 22.0,
                vertical: 18.0,
              ),
              decoration: BoxDecoration(
                color: palette.cardBg.withValues(alpha: 0.90),
                borderRadius: BorderRadius.circular(20.0),
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Text(
                    FerrisArcadeConstants.readyTitle,
                    textAlign: TextAlign.center,
                    style: TextStyle(
                      fontFamily: 'Roboto',
                      color: palette.primaryText,
                      fontSize: 18.0,
                      fontWeight: FontWeight.w900,
                    ),
                  ),
                  const SizedBox(height: 6.0),
                  Text(
                    isTouchViewport
                        ? FerrisArcadeConstants.readySubtitleTouch
                        : FerrisArcadeConstants.readySubtitleDesktop,
                    textAlign: TextAlign.center,
                    style: TextStyle(
                      fontFamily: 'Roboto',
                      color: palette.secondaryText,
                      fontSize: 12.0,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 14.0),
                  Wrap(
                    alignment: WrapAlignment.center,
                    spacing: 12.0,
                    runSpacing: 8.0,
                    children: <Widget>[
                      _buildReadyHintItem(
                        palette: palette,
                        glyph: FerrisSvgGlyph.shell,
                        accent: FerrisHudAccents.amber,
                        label: FerrisArcadeConstants.readyHintCatch,
                      ),
                      _buildReadyHintItem(
                        palette: palette,
                        glyph: FerrisSvgGlyph.waveTide,
                        accent: FerrisHudAccents.lagoon,
                        label: FerrisArcadeConstants.readyHintParry,
                      ),
                      _buildReadyHintItem(
                        palette: palette,
                        glyph: FerrisSvgGlyph.energyBolt,
                        accent: FerrisHudAccents.coral,
                        label: FerrisArcadeConstants.readyHintCombo,
                      ),
                    ],
                  ),
                  const SizedBox(height: 14.0),
                  FilledButton.icon(
                    key: const Key(FerrisArcadeConstants.diveStartButtonKey),
                    style: FilledButton.styleFrom(
                      backgroundColor: FerrisHudAccents.coral,
                      foregroundColor: Colors.white,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 20.0,
                        vertical: 10.0,
                      ),
                    ),
                    icon: const Icon(Icons.play_arrow_rounded, size: 19.0),
                    label: const Text(
                      FerrisArcadeConstants.readyDiveButtonLabel,
                      style: TextStyle(
                        fontFamily: 'Roboto',
                        fontWeight: FontWeight.w800,
                        letterSpacing: 0.6,
                      ),
                    ),
                    onPressed: _startRun,
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildPausedOverlay(
    FerrisGameThemePalette palette,
    FerrisGameNotifier notifier,
  ) {
    return Positioned.fill(
      child: Listener(
        behavior: HitTestBehavior.opaque,
        child: Container(
          key: const Key(FerrisArcadeConstants.pausedOverlayKey),
          color: Colors.black54,
          alignment: Alignment.center,
          child: SingleChildScrollView(
            padding: const EdgeInsets.symmetric(
              horizontal: 16.0,
              vertical: 10.0,
            ),
            child: Container(
              constraints: const BoxConstraints(maxWidth: 300.0),
              padding: const EdgeInsets.symmetric(
                horizontal: 22.0,
                vertical: 18.0,
              ),
              decoration: BoxDecoration(
                color: palette.cardBg.withValues(alpha: 0.94),
                borderRadius: BorderRadius.circular(18.0),
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  const Icon(
                    Icons.pause_circle_rounded,
                    size: 36.0,
                    color: FerrisHudAccents.amber,
                  ),
                  const SizedBox(height: 6.0),
                  Text(
                    FerrisArcadeConstants.pausedTitle,
                    textAlign: TextAlign.center,
                    style: TextStyle(
                      fontFamily: 'Roboto',
                      color: palette.primaryText,
                      fontSize: 18.0,
                      fontWeight: FontWeight.w900,
                      letterSpacing: 1.0,
                    ),
                  ),
                  const SizedBox(height: 4.0),
                  Text(
                    FerrisArcadeConstants.pausedSubtitle,
                    textAlign: TextAlign.center,
                    style: TextStyle(
                      fontFamily: 'Roboto',
                      color: palette.secondaryText,
                      fontSize: 12.0,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                  const SizedBox(height: 14.0),
                  Wrap(
                    alignment: WrapAlignment.center,
                    spacing: 10.0,
                    runSpacing: 8.0,
                    children: <Widget>[
                      FilledButton.icon(
                        key: const Key(
                          FerrisArcadeConstants.pausedResumeButtonKey,
                        ),
                        style: FilledButton.styleFrom(
                          backgroundColor: FerrisHudAccents.coral,
                          foregroundColor: Colors.white,
                          padding: const EdgeInsets.symmetric(
                            horizontal: 18.0,
                            vertical: 10.0,
                          ),
                        ),
                        icon: const Icon(Icons.play_arrow_rounded, size: 18.0),
                        label: const Text(
                          FerrisArcadeConstants.resumeRunLabel,
                          style: TextStyle(
                            fontFamily: 'Roboto',
                            fontWeight: FontWeight.w800,
                            letterSpacing: 0.5,
                          ),
                        ),
                        onPressed: () {
                          notifier.togglePauseInGame();
                          _focusNode.requestFocus();
                        },
                      ),
                      TextButton(
                        key: const Key(
                          FerrisArcadeConstants.pausedResetButtonKey,
                        ),
                        onPressed: () => _requestRestartRun(notifier),
                        child: Text(
                          FerrisArcadeConstants.resetConfirmAcceptLabel,
                          style: TextStyle(
                            fontFamily: 'Roboto',
                            color: palette.secondaryText,
                            fontWeight: FontWeight.w700,
                            fontSize: 12.0,
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildResetConfirmOverlay(
    FerrisGameThemePalette palette,
    FerrisGameNotifier notifier,
    int waveNumber,
    int currentScore,
  ) {
    return Positioned.fill(
      child: Listener(
        behavior: HitTestBehavior.opaque,
        child: Container(
          key: const Key(FerrisArcadeConstants.resetConfirmOverlayKey),
          color: Colors.black54,
          alignment: Alignment.center,
          child: SingleChildScrollView(
            padding:
                const EdgeInsets.symmetric(horizontal: 16.0, vertical: 10.0),
            child: Container(
              constraints: const BoxConstraints(maxWidth: 310.0),
              padding: const EdgeInsets.symmetric(
                horizontal: 22.0,
                vertical: 18.0,
              ),
              decoration: BoxDecoration(
                color: palette.cardBg.withValues(alpha: 0.96),
                borderRadius: BorderRadius.circular(18.0),
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  const Icon(
                    Icons.restart_alt_rounded,
                    size: 34.0,
                    color: FerrisHudAccents.rose,
                  ),
                  const SizedBox(height: 6.0),
                  Text(
                    FerrisArcadeConstants.resetConfirmTitle,
                    textAlign: TextAlign.center,
                    style: TextStyle(
                      fontFamily: 'Roboto',
                      color: palette.primaryText,
                      fontSize: 16.5,
                      fontWeight: FontWeight.w900,
                    ),
                  ),
                  const SizedBox(height: 5.0),
                  Text(
                    'Wave $waveNumber · Score $currentScore will be cleared.',
                    textAlign: TextAlign.center,
                    style: TextStyle(
                      fontFamily: 'Roboto',
                      color: palette.secondaryText,
                      fontSize: 12.0,
                      fontWeight: FontWeight.w600,
                      fontFeatures: ArcadeScoreStyle.digits,
                    ),
                  ),
                  const SizedBox(height: 14.0),
                  Wrap(
                    alignment: WrapAlignment.center,
                    spacing: 10.0,
                    runSpacing: 8.0,
                    children: <Widget>[
                      TextButton(
                        key: const Key(
                          FerrisArcadeConstants.resetConfirmCancelButtonKey,
                        ),
                        onPressed: _dismissResetConfirm,
                        child: Text(
                          FerrisArcadeConstants.resetConfirmCancelLabel,
                          style: TextStyle(
                            fontFamily: 'Roboto',
                            color: palette.primaryText,
                            fontWeight: FontWeight.w800,
                            fontSize: 12.0,
                          ),
                        ),
                      ),
                      FilledButton(
                        key: const Key(
                          FerrisArcadeConstants.resetConfirmAcceptButtonKey,
                        ),
                        style: FilledButton.styleFrom(
                          backgroundColor: FerrisHudAccents.rose,
                          foregroundColor: Colors.white,
                          padding: const EdgeInsets.symmetric(
                            horizontal: 16.0,
                            vertical: 9.0,
                          ),
                        ),
                        onPressed: () =>
                            _restartRun(notifier, resumeIfPaused: true),
                        child: const Text(
                          FerrisArcadeConstants.resetConfirmAcceptLabel,
                          style: TextStyle(
                            fontFamily: 'Roboto',
                            fontWeight: FontWeight.w800,
                            fontSize: 12.0,
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildReadyHintItem({
    required FerrisGameThemePalette palette,
    required FerrisSvgGlyph glyph,
    required Color accent,
    required String label,
  }) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        FerrisSvgIcon(glyph: glyph, size: 13.5, color: accent),
        const SizedBox(width: 4.0),
        Text(
          label,
          style: TextStyle(
            fontFamily: 'Roboto',
            fontSize: 11.0,
            fontWeight: FontWeight.w700,
            color: palette.primaryText,
          ),
        ),
      ],
    );
  }

  Widget _buildCatcherMascotOverlay(
    FerrisGameState game,
    double arenaW,
    double activeCatcherX,
    bool isTouchViewport,
  ) {
    final double safeW = (arenaW.isFinite && arenaW > 0.0) ? arenaW : 0.0;
    final CatcherHorizontalBounds bounds =
        FerrisArcadeSimulator.computeCatcherHorizontalBounds(safeW);
    final double safeX = (activeCatcherX.isFinite ? activeCatcherX : 0.5)
        .clamp(bounds.minX, bounds.maxX);
    final double safeSquish =
        (_basketSquish.isFinite ? _basketSquish : 0.0).clamp(0.0, 1.0);
    final double safeTilt =
        _crabTiltRad.isFinite ? _crabTiltRad.clamp(-0.35, 0.35) : 0.0;
    final double bottomOffset =
        _resolveMascotBottomOffset(isTouchOverride: isTouchViewport);
    return Positioned(
      left:
          (safeX * safeW - FerrisArcadeConstants.mascotDisplaySize * 0.5).clamp(
        0.0,
        math.max(0.0, safeW - FerrisArcadeConstants.mascotDisplaySize),
      ),
      bottom: bottomOffset,
      child: IgnorePointer(
        child: Transform.rotate(
          angle: safeTilt,
          alignment: Alignment.bottomCenter,
          child: Transform.scale(
            scaleX: 1.0 + safeSquish * 0.25,
            scaleY: 1.0 - safeSquish * 0.18,
            alignment: Alignment.bottomCenter,
            child: AnimatedFerrisMascot(
              size: FerrisArcadeConstants.mascotDisplaySize,
              moodOverride: FerrisMood.idle,
              secretModeOverride: FerrisSecretMode.none,
              showGlow: true,
              cosmeticsOverride: game.equippedCosmetics.copyWith(
                activePose: FerrisCompanionPose.chill,
              ),
              enableTapToPlay: false,
            ),
          ),
        ),
      ),
    );
  }
}
