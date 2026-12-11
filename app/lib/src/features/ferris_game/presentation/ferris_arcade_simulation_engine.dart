part of 'ferris_arcade_games_view.dart';

/// Simulation loop engine, Tidal Dash, Sonic Claw Parry, Homing Bolts,
/// Telegraphed Hazards, and Wave Mini-Boss extension for [FerrisArcadeGamesView].
extension _FerrisArcadeSimulationEngineExt on _FerrisArcadeGamesViewState {
  double _resolveMascotBottomOffset({bool? isTouchOverride}) {
    final bool isTouch = isTouchOverride ?? _lastIsTouchViewport;
    return isTouch
        ? FerrisArcadeConstants.mascotBottomOffsetTouch
        : FerrisArcadeConstants.mascotBottomOffset;
  }

  ({double centerY, double top, double bottom}) _computeDynamicCatchBand({
    bool? isTouchOverride,
  }) {
    final double safeH = (_lastArenaHeight.isFinite && _lastArenaHeight > 120.0)
        ? _lastArenaHeight
        : 520.0;
    final double bottomOffset =
        _resolveMascotBottomOffset(isTouchOverride: isTouchOverride);
    final double centerY = (1.0 -
            (bottomOffset + FerrisArcadeConstants.mascotDisplaySize * 0.5) /
                safeH)
        .clamp(0.45, 0.92);
    final double halfBand =
        ((FerrisArcadeConstants.mascotDisplaySize * 0.52) / safeH)
            .clamp(0.075, 0.14);
    return (
      centerY: centerY,
      top: (centerY - halfBand).clamp(0.35, 0.86),
      bottom: (centerY + halfBand).clamp(0.65, 0.955),
    );
  }

  void _startRun() {
    if (_isInputBlocked || _hasRunStarted) return;
    _updateArcadeState(() {
      _hasRunStarted = true;
      _lastFrameElapsed = null;
    });
    _focusNode.requestFocus();
  }

  void _requestRestartRun(FerrisGameNotifier notifier) {
    final FerrisGameState game = ref.read(ferrisGameProvider);
    final bool hasActiveProgress =
        !_isGameOver && (game.catcherScore > 0 || _pearlsCaughtThisRun > 0);
    if (!hasActiveProgress) {
      _restartRun(notifier);
      return;
    }
    _updateArcadeState(() {
      _isResetConfirmOpen = true;
      _clearTransientControlState();
    });
  }

  void _dismissResetConfirm() {
    if (!_isResetConfirmOpen) return;
    _updateArcadeState(() {
      _isResetConfirmOpen = false;
      _lastFrameElapsed = null;
    });
    _focusNode.requestFocus();
  }

  void _restartRun(
    FerrisGameNotifier notifier, {
    bool resumeIfPaused = false,
  }) {
    final FerrisGameState game = ref.read(ferrisGameProvider);
    final int maxLivesWithBonus = game.arcadeMaxLivesWithResearch;
    _updateArcadeState(() {
      _lives = maxLivesWithBonus;
      _lastSyncedProviderLives = maxLivesWithBonus;
      _appliedBonusShields = game.bonusArcadeShields;
      _localCatcherX = FerrisGameConstants.catcherInitialX;
      _missedPearls = 0;
      _pearlsCaughtThisRun = 0;
      _lastSyncedProviderPearlsCaught = 0;
      _feverSecRemaining = 0.0;
      _magnetSecRemaining = 0.0;
      _slowMoSecRemaining = 0.0;
      _snapWaveSecRemaining = 0.0;
      _snapCooldownRemaining = 0.0;
      _dashActiveSecRemaining = 0.0;
      _dashCooldownRemaining = 0.0;
      _crabTiltRad = 0.0;
      _hitStopSecRemaining = 0.0;
      _screenShakeSecRemaining = 0.0;
      _bubbleAegisCharges = 0;
      _lastShieldRecoveryMilestone = 0;
      _isGameOver = false;
      _isResetConfirmOpen = false;
      _hasRunStarted = true;
      _hasAwardedGameOverPayout = false;
      _lastPayout = null;
      _elapsedSec = 0.0;
      _lastSpawnSec = 0.0;
      _lastFrameElapsed = null;
      _runRng = math.Random(DateTime.now().microsecondsSinceEpoch);
      _lastSpawnX = FerrisGameConstants.catcherInitialX;
      _lastAnnouncedWave = 1;
      _lastSpawnedBossWave = 0;
      _activeBoss = null;
      _clearTransientControlState();
      _localItems.clear();
      _bursts.clear();
      _telegraphs.clear();
      _homingBolts.clear();
      _dashGhosts.clear();
    });
    notifier.resetArcadeCatcherRun();
    notifier.savePocketRpgState(const <String, Object?>{
      FerrisArcadeConstants.jsonKeyLastBossWave: 0,
      FerrisArcadeConstants.jsonKeyLastBossPearls: 0,
    });
    if (resumeIfPaused && ref.read(ferrisGameProvider).isPaused) {
      notifier.togglePauseInGame();
    }
    _focusNode.requestFocus();
  }

  /// Active Movement Skill: Tidal Dash (`Shift` / Quick Flick / Dash Button).
  /// Instant velocity burst with brief hazard invulnerability, bubble trail,
  /// and crisp crab tilt (`0.8s` cooldown).
  void _triggerTidalDash(
    FerrisGameNotifier notifier, {
    double? directionOverride,
  }) {
    if (_isInputBlocked || _isGameOver || _dashCooldownRemaining > 0.0) return;
    if (!_hasRunStarted) {
      _hasRunStarted = true;
    }
    final double dir = directionOverride != null && directionOverride != 0.0
        ? directionOverride.sign
        : (_holdingRight ? 1.0 : (_holdingLeft ? -1.0 : _lastFacingDir));
    final band = _computeDynamicCatchBand();
    _updateArcadeState(() {
      _dashDirection = dir;
      _lastFacingDir = dir;
      _dashActiveSecRemaining = FerrisArcadeConstants.dashDurationSec;
      _dashCooldownRemaining = FerrisArcadeConstants.dashCooldownSec;
      _crabTiltRad = dir * 0.28;
      _dashGhosts.add(
        DashTrailGhost(
          normalizedX: _localCatcherX,
          normalizedY: band.centerY,
          createdAtSec: _elapsedSec,
          direction: dir,
        ),
      );
    });
    if (_isTestEnv) {
      _setCatcherX(
        _localCatcherX + dir * FerrisArcadeConstants.dashDistanceX,
        notifier,
        syncProviderImmediately: true,
      );
    }
    FerrisSoundEffectsService.instance.play(
      FerrisSoundCue.tideSurge,
      enabled: ref.read(ferrisGameProvider).soundEnabled,
      isTestEnvironment: _isTestEnv,
    );
  }

  /// Active Skill-Shot: Sonic Claw Parry (`Space` / `Up` / `W` / 2-Finger Tap).
  /// Vacuums nearby pearls with full power-up activation and active Fever
  /// parity, and parries nearby Spiky Urchins into Golden Homing Bolts.
  void _triggerTidalSnap(FerrisGameNotifier notifier) {
    if (_isInputBlocked || _isGameOver || _snapCooldownRemaining > 0.0) return;
    final FerrisGameState game = ref.read(ferrisGameProvider);
    final band = _computeDynamicCatchBand();
    final SonicClawParryResult parryResult =
        FerrisArcadeSimulator.simulateSonicClawParry(
      currentItems: _localItems,
      catcherX: _localCatcherX,
      catcherCenterY: band.centerY,
      nextItemId: _nextLocalId,
      elapsedSec: _elapsedSec,
      feverSecRemaining: _feverSecRemaining,
      feverMultiplier: FerrisArcadeConstants.feverScoreMultiplier,
    );

    final int totalCaught = parryResult.totalCaught;
    final bool comboTriggeredFever = totalCaught > 0 &&
        game.catcherCombo < FerrisArcadeConstants.feverComboThreshold &&
        (game.catcherCombo + totalCaught) >=
            FerrisArcadeConstants.feverComboThreshold;
    final bool anyFeverActivated =
        parryResult.feverActivated || comboTriggeredFever;
    if (comboTriggeredFever) {
      _bursts.add(
        CatchBurst(
          normalizedPos: Offset(_localCatcherX, band.top - 0.06),
          label: ArcadeCallout.fever.text,
          color: FerrisHudAccents.amber,
          createdAtSec: _elapsedSec,
        ),
      );
    }

    final int maxLivesWithBonus = game.arcadeMaxLivesWithResearch;
    int shieldsRecovered = 0;
    if (totalCaught > 0) {
      final int milestone = (game.catcherCombo + totalCaught) ~/
          FerrisArcadeConstants.shieldRecoveryComboStep;
      if (milestone > _lastShieldRecoveryMilestone) {
        _lastShieldRecoveryMilestone = milestone;
        if (_lives < maxLivesWithBonus) {
          shieldsRecovered = 1;
          _bursts.add(
            CatchBurst(
              normalizedPos: Offset(_localCatcherX, band.top),
              label: ArcadeCallout.shieldRecovered.text,
              color: FerrisHudAccents.lagoon,
              createdAtSec: _elapsedSec,
            ),
          );
        }
      }
    }

    final int heartRestoreCount =
        shieldsRecovered + (parryResult.shieldActivated ? 1 : 0);
    final int nextLives = (_lives + heartRestoreCount).clamp(
      0,
      maxLivesWithBonus,
    );
    final bool vitalsChanged =
        nextLives != _lives || parryResult.shieldActivated;

    _updateArcadeState(() {
      _nextLocalId = parryResult.nextId;
      _snapWaveSecRemaining = FerrisArcadeConstants.snapWaveDurationSec;
      _snapCooldownRemaining = FerrisArcadeConstants.snapCooldownSec;
      _bursts.addAll(parryResult.bursts);
      _homingBolts.addAll(parryResult.homingBolts);
      if (parryResult.parryCount > 0) {
        _hitStopSecRemaining = FerrisArcadeConstants.hitStopDurationSec;
        _screenShakeSecRemaining = FerrisArcadeConstants.screenShakeDurationSec;
        _basketSquish = 1.0;
      } else if (parryResult.caughtCount > 0) {
        _basketSquish = 1.0;
      }
      if (anyFeverActivated) {
        _feverSecRemaining = FerrisArcadeConstants.feverDurationSec *
            game.arcadeFeverDurationMultiplier;
      }
      if (parryResult.magnetActivated) {
        _magnetSecRemaining = FerrisArcadeConstants.magnetDurationSec;
      }
      if (parryResult.slowMoActivated) {
        _slowMoSecRemaining = FerrisArcadeConstants.slowMoDurationSec;
      }
      if (parryResult.shieldActivated) {
        _bubbleAegisCharges = 1;
      }
      if (nextLives != _lives) {
        _lives = nextLives;
        _lastSyncedProviderLives = nextLives;
      }
      _localItems
        ..clear()
        ..addAll(parryResult.remainingItems);
    });

    if (parryResult.parryCount > 0) {
      FerrisSoundEffectsService.instance.play(
        FerrisSoundCue.arcadeParryBlast,
        enabled: game.soundEnabled,
        isTestEnvironment: _isTestEnv,
      );
    }

    if (totalCaught > 0) {
      _pearlsCaughtThisRun += totalCaught;
      _lastSyncedProviderPearlsCaught = _pearlsCaughtThisRun;
      notifier.commitArcadeCatcherOutcome(
        rawScoreDelta: parryResult.rawScoreDelta,
        caughtCount: totalCaught,
        xpDelta: parryResult.xpDelta,
        happinessDelta: parryResult.happinessDelta,
        hitHazard: false,
        liveItems: List<FallingArcadeItem>.unmodifiable(_localItems),
        liveCatcherX: _localCatcherX,
        starfishCaughtDelta: parryResult.starfishCaughtCount,
        feverActivated: anyFeverActivated,
      );
    }
    if (vitalsChanged) {
      notifier.updateArcadeRunVitalState(
        lives: _lives,
        missedPearls: _missedPearls,
        isGameOver: _isGameOver,
        liveItems: List<FallingArcadeItem>.unmodifiable(_localItems),
      );
    }
  }

  void _onAnimationTick() {
    if (_isTestEnv && !AnimatedFerrisMascot.debugForceAnimationInTests) {
      return;
    }
    final FerrisGameState game = ref.read(ferrisGameProvider);
    if (!_hasRunStarted ||
        _isGameOver ||
        _isResetConfirmOpen ||
        game.isPaused ||
        game.activeTab != FerrisSanctuaryTab.arcade) {
      _lastFrameElapsed = null;
      return;
    }
    final Duration? frameElapsed = _smoothLoopController.lastElapsedDuration;
    final Duration? previousFrame = _lastFrameElapsed;
    _lastFrameElapsed = frameElapsed;
    if (frameElapsed == null || previousFrame == null) return;
    final double dt = ((frameElapsed - previousFrame).inMicroseconds /
            Duration.microsecondsPerSecond)
        .clamp(0.0, FerrisArcadeConstants.maxFrameDtSec);

    if (_screenShakeSecRemaining > 0.0) {
      _screenShakeSecRemaining = math.max(0.0, _screenShakeSecRemaining - dt);
    }
    if (_hitStopSecRemaining > 0.0) {
      _hitStopSecRemaining = math.max(0.0, _hitStopSecRemaining - dt);
      return;
    }

    final FerrisGameNotifier notifier = ref.read(ferrisGameProvider.notifier);
    _updateCatcherMotionAndDash(notifier, dt);
    _advanceArcadeTimers(dt);
    _advanceTelegraphsAndBoss(game, notifier, dt);
    _advanceHomingBolts(notifier, dt);
    _spawnWaveOrbsIfDue(game);
    _stepCatcherSimulation(game, dt);
  }

  void _updateCatcherMotionAndDash(FerrisGameNotifier notifier, double dt) {
    final band = _computeDynamicCatchBand();
    double targetTilt = 0.0;
    if (_dashActiveSecRemaining > 0.0) {
      final double dashStep = _dashDirection *
          (FerrisArcadeConstants.dashDistanceX /
              FerrisArcadeConstants.dashDurationSec) *
          dt;
      _setCatcherX(_localCatcherX + dashStep, notifier);
      targetTilt = _dashDirection * 0.28;
      if (_dashGhosts.isEmpty ||
          (_elapsedSec - _dashGhosts.last.createdAtSec) >= 0.032) {
        _dashGhosts.add(
          DashTrailGhost(
            normalizedX: _localCatcherX,
            normalizedY: band.centerY,
            createdAtSec: _elapsedSec,
            direction: _dashDirection,
          ),
        );
      }
    } else {
      final double moveDir =
          (_holdingRight ? 1.0 : 0.0) - (_holdingLeft ? 1.0 : 0.0);
      if (moveDir != 0.0) {
        _lastFacingDir = moveDir;
        targetTilt = moveDir * 0.14;
        _setCatcherX(
          _localCatcherX +
              moveDir * FerrisArcadeConstants.keyboardMoveSpeedPerSec * dt,
          notifier,
        );
      } else if (_hoverTargetX != null) {
        final double delta = _hoverTargetX! - _localCatcherX;
        if (delta.abs() > 0.002) {
          final double maxStep =
              FerrisArcadeConstants.hoverTrackSpeedPerSec * dt;
          final double step = delta.clamp(-maxStep, maxStep);
          _lastFacingDir = step >= 0.0 ? 1.0 : -1.0;
          targetTilt = (step / math.max(0.001, maxStep)) * 0.12;
          _setCatcherX(_localCatcherX + step, notifier);
        }
      }
    }
    _crabTiltRad += (targetTilt - _crabTiltRad) * math.min(1.0, dt * 14.0);
  }

  void _advanceArcadeTimers(double dt) {
    _elapsedSec += dt;
    if (_feverSecRemaining > 0.0) {
      _feverSecRemaining = math.max(0.0, _feverSecRemaining - dt);
    }
    if (_magnetSecRemaining > 0.0) {
      _magnetSecRemaining = math.max(0.0, _magnetSecRemaining - dt);
    }
    if (_slowMoSecRemaining > 0.0) {
      _slowMoSecRemaining = math.max(0.0, _slowMoSecRemaining - dt);
    }
    if (_snapWaveSecRemaining > 0.0) {
      _snapWaveSecRemaining = math.max(0.0, _snapWaveSecRemaining - dt);
    }
    if (_snapCooldownRemaining > 0.0) {
      _snapCooldownRemaining = math.max(0.0, _snapCooldownRemaining - dt);
    }
    if (_dashActiveSecRemaining > 0.0) {
      _dashActiveSecRemaining = math.max(0.0, _dashActiveSecRemaining - dt);
    }
    if (_dashCooldownRemaining > 0.0) {
      _dashCooldownRemaining = math.max(0.0, _dashCooldownRemaining - dt);
    }
    if (_basketSquish > 0.0) {
      _basketSquish = math.max(0.0, _basketSquish - dt * 5.0);
    }

    _bursts.removeWhere(
      (b) =>
          (_elapsedSec - b.createdAtSec) >
          FerrisArcadeConstants.burstLifetimeSec,
    );
    _dashGhosts.removeWhere(
      (g) =>
          (_elapsedSec - g.createdAtSec) >
          FerrisArcadeConstants.dashTrailLifetimeSec,
    );
  }

  void _advanceTelegraphsAndBoss(
    FerrisGameState game,
    FerrisGameNotifier notifier,
    double dt,
  ) {
    // Tick top-lane danger telegraphs; drop Spiky Urchin when warning expires
    if (_telegraphs.isNotEmpty) {
      final List<HazardTelegraph> remaining = <HazardTelegraph>[];
      for (final HazardTelegraph t in _telegraphs) {
        final HazardTelegraph ticked = t.tick(dt);
        if (ticked.remainingSec <= 0.0) {
          if (_localItems.length < FerrisGameConstants.maxFallingItems + 2) {
            _localItems.add(
              FallingArcadeItem(
                id: ticked.id,
                kind: FallingOrbKind.segfaultBomb,
                x: ticked.laneX,
                y: 0.04,
                vy: ticked.dropVy,
              ),
            );
          }
        } else {
          remaining.add(ticked);
        }
      }
      _telegraphs
        ..clear()
        ..addAll(remaining);
    }

    // Spawn Every-5th-Wave Mini-Boss: Abyssal Urchin King
    final int waveNumber =
        TidepoolWaveArchetype.waveNumberForPearlsCaught(_pearlsCaughtThisRun);
    if (_activeBoss == null &&
        waveNumber >= FerrisArcadeConstants.bossWaveInterval &&
        waveNumber % FerrisArcadeConstants.bossWaveInterval == 0 &&
        waveNumber > _lastSpawnedBossWave) {
      _lastSpawnedBossWave = waveNumber;
      notifier.savePocketRpgState(<String, Object?>{
        FerrisArcadeConstants.jsonKeyLastBossWave: waveNumber,
        FerrisArcadeConstants.jsonKeyLastBossPearls: _pearlsCaughtThisRun,
      });
      final int bossHp = (FerrisArcadeConstants.bossBaseHp +
              (waveNumber ~/ FerrisArcadeConstants.bossWaveInterval) -
              1)
          .clamp(FerrisArcadeConstants.bossBaseHp,
              FerrisArcadeConstants.bossMaxHp);
      _activeBoss = ArcadeMiniBoss(
        waveNumber: waveNumber,
        x: 0.50,
        y: FerrisArcadeConstants.bossHoverY,
        hp: bossHp,
        maxHp: bossHp,
        phaseSec: 0.0,
        volleyCooldownSec: 1.4,
      );
      _bursts.add(
        CatchBurst(
          normalizedPos: const Offset(0.50, 0.24),
          label: 'BOSS! PARRY BOLTS!',
          color: FerrisHudAccents.rose,
          createdAtSec: _elapsedSec,
        ),
      );
    }

    final ArcadeMiniBoss? boss = _activeBoss;
    if (boss != null && !boss.isDefeated) {
      final CatcherHorizontalBounds bounds =
          FerrisArcadeSimulator.computeCatcherHorizontalBounds(_lastArenaWidth);
      final double nextPhase = boss.phaseSec + dt;
      final double nextX = 0.50 + math.sin(nextPhase * 1.35) * 0.30;
      double nextVolley = boss.volleyCooldownSec - dt;
      if (nextVolley <= 0.0) {
        nextVolley = FerrisArcadeConstants.bossVolleyIntervalSec;
        final double speedScale = FerrisReefSimulator.calculateSpeedScale(
          elapsedSec: _elapsedSec,
          score: game.catcherScore,
          waveNumber: waveNumber,
        );
        for (final double offset in const <double>[-0.14, 0.14]) {
          final double lx = (nextX + offset).clamp(bounds.minX, bounds.maxX);
          _telegraphs.add(
            HazardTelegraph(
              id: _nextLocalId++,
              laneX: lx,
              remainingSec: FerrisArcadeConstants.telegraphDurationSec,
              totalSec: FerrisArcadeConstants.telegraphDurationSec,
              dropVy: 0.42 * speedScale,
              fromBoss: true,
            ),
          );
        }
      }
      _activeBoss = boss.copyWith(
        x: nextX,
        phaseSec: nextPhase,
        volleyCooldownSec: nextVolley,
        hitFlashSec: math.max(0.0, boss.hitFlashSec - dt),
      );
    }
  }

  void _advanceHomingBolts(FerrisGameNotifier notifier, double dt) {
    if (_homingBolts.isEmpty) return;
    final List<ParryHomingBolt> survivingBolts = <ParryHomingBolt>[];
    int bonusScore = 0;
    int shatteredCount = 0;

    for (final ParryHomingBolt bolt in _homingBolts) {
      // Pick homing target: active Mini-Boss first, otherwise nearest falling urchin
      double? targetX;
      final ArcadeMiniBoss? boss = _activeBoss;
      if (boss != null && !boss.isDefeated) {
        targetX = boss.x;
      } else {
        double bestDist = double.infinity;
        for (final FallingArcadeItem item in _localItems) {
          if (item.kind.isHazard && item.y < bolt.y) {
            final double dist =
                (item.x - bolt.x).abs() + (item.y - bolt.y).abs();
            if (dist < bestDist) {
              bestDist = dist;
              targetX = item.x;
            }
          }
        }
      }

      double nextVx = bolt.vx;
      if (targetX != null) {
        final double dx = targetX - bolt.x;
        nextVx = (dx * 4.5).clamp(
          -FerrisArcadeConstants.homingBoltSteerSpeedX,
          FerrisArcadeConstants.homingBoltSteerSpeedX,
        );
      }
      final double nextX = (bolt.x + nextVx * dt).clamp(0.06, 0.94);
      final double nextY = bolt.y + bolt.vy * dt;
      if (nextY < -0.05) continue;

      // Check collision with active Mini-Boss
      if (boss != null &&
          !boss.isDefeated &&
          (nextX - boss.x).abs() <= 0.11 &&
          (nextY - boss.y).abs() <= 0.09) {
        final int nextHp = boss.hp - 1;
        _hitStopSecRemaining = FerrisArcadeConstants.hitStopDurationSec;
        _screenShakeSecRemaining = FerrisArcadeConstants.screenShakeDurationSec;
        if (nextHp <= 0) {
          _activeBoss = null;
          _feverSecRemaining = FerrisArcadeConstants.feverDurationSec *
              ref.read(ferrisGameProvider).arcadeFeverDurationMultiplier;
          _bursts.add(
            CatchBurst(
              normalizedPos: Offset(boss.x, boss.y),
              label: ArcadeCallout.bossDefeated.text,
              color: FerrisHudAccents.amber,
              createdAtSec: _elapsedSec,
            ),
          );
          notifier.awardArcadeBossDefeat(
            waveNumber: boss.waveNumber,
            shellsBonus: FerrisArcadeConstants.bossDefeatShellBonus,
            sparksBonus: FerrisArcadeConstants.bossDefeatSparkBonus,
          );
        } else {
          _activeBoss = boss.copyWith(hp: nextHp, hitFlashSec: 0.24);
          bonusScore += FerrisArcadeConstants.parryBossHitBonus;
          shatteredCount++;
          _bursts.add(
            CatchBurst(
              normalizedPos: Offset(boss.x, boss.y),
              label: ArcadeCallout.bossHit.text,
              color: FerrisHudAccents.amber,
              createdAtSec: _elapsedSec,
            ),
          );
        }
        continue;
      }

      // Check collision with falling Spiky Urchins
      int hitUrchinIdx = -1;
      for (int i = 0; i < _localItems.length; i++) {
        final FallingArcadeItem item = _localItems[i];
        if (item.kind.isHazard &&
            (item.x - nextX).abs() <= 0.09 &&
            (item.y - nextY).abs() <= 0.09) {
          hitUrchinIdx = i;
          break;
        }
      }
      if (hitUrchinIdx >= 0) {
        final FallingArcadeItem hit = _localItems.removeAt(hitUrchinIdx);
        bonusScore += FerrisArcadeConstants.parryBoltShatterBonus;
        shatteredCount++;
        _screenShakeSecRemaining = math.max(_screenShakeSecRemaining, 0.12);
        _bursts.add(
          CatchBurst(
            normalizedPos: Offset(hit.x, hit.y),
            label: ArcadeCallout.shatter.text,
            color: FerrisHudAccents.amber,
            createdAtSec: _elapsedSec,
          ),
        );
        continue;
      }

      survivingBolts.add(bolt.copyWith(x: nextX, y: nextY, vx: nextVx));
    }

    _homingBolts
      ..clear()
      ..addAll(survivingBolts);

    if (bonusScore > 0) {
      _pearlsCaughtThisRun += shatteredCount;
      _lastSyncedProviderPearlsCaught = _pearlsCaughtThisRun;
      notifier.commitArcadeCatcherOutcome(
        rawScoreDelta: bonusScore,
        caughtCount: shatteredCount,
        xpDelta: shatteredCount * 15,
        happinessDelta: 0.04,
        hitHazard: false,
        liveItems: List<FallingArcadeItem>.unmodifiable(_localItems),
        liveCatcherX: _localCatcherX,
      );
    }
  }

  void _spawnWaveOrbsIfDue(FerrisGameState game) {
    final int waveNumber =
        TidepoolWaveArchetype.waveNumberForPearlsCaught(_pearlsCaughtThisRun);
    if (waveNumber > _lastAnnouncedWave) {
      _lastAnnouncedWave = waveNumber;
      final TidepoolWaveArchetype archetype =
          FerrisReefSimulator.resolveWaveArchetype(waveNumber);
      _bursts.add(
        CatchBurst(
          normalizedPos: const Offset(0.50, 0.24),
          label: 'WAVE $waveNumber',
          color: archetype.badgeAccent,
          createdAtSec: _elapsedSec,
        ),
      );
    }
    final double asymptoticIntensity =
        FerrisReefSimulator.calculateAsymptoticIntensity(
      elapsedSec: _elapsedSec,
      score: game.catcherScore,
      waveNumber: waveNumber,
    );
    final double speedScale = FerrisReefSimulator.calculateSpeedScale(
      elapsedSec: _elapsedSec,
      score: game.catcherScore,
      waveNumber: waveNumber,
    );
    final double effectiveSpawnInterval =
        (FerrisArcadeConstants.spawnIntervalSec /
                (1.0 + 0.85 * asymptoticIntensity))
            .clamp(
      FerrisArcadeConstants.minSpawnIntervalSec,
      FerrisArcadeConstants.spawnIntervalSec,
    );

    if (_localItems.length < FerrisGameConstants.maxFallingItems &&
        (_elapsedSec - _lastSpawnSec) >= effectiveSpawnInterval) {
      _lastSpawnSec = _elapsedSec;
      final int id = _nextLocalId++;
      FallingOrbKind kind = FerrisReefSimulator.selectSpawnKindForWave(
        id: id,
        waveNumber: waveNumber,
        asymptoticIntensity: asymptoticIntensity,
      );
      if (kind == FallingOrbKind.magnetWhirlpool && _magnetSecRemaining > 0.0) {
        kind = FallingOrbKind.attentionOrb;
      } else if (kind == FallingOrbKind.moeStar && _feverSecRemaining > 2.5) {
        kind = FallingOrbKind.goldenTensor;
      }
      final CatcherHorizontalBounds bounds =
          FerrisArcadeSimulator.computeCatcherHorizontalBounds(_lastArenaWidth);
      final double spawnMinX = math.max(0.12, bounds.minX);
      final double spawnMaxX = math.min(0.88, bounds.maxX);
      final double spanX = math.max(0.10, spawnMaxX - spawnMinX);
      final double rawX = spawnMinX + _runRng.nextDouble() * spanX;
      final double maxReachDelta = kind.isHazard
          ? spanX
          : (FerrisArcadeConstants.earlyWaveMaxHorizontalStep +
                  0.42 * asymptoticIntensity)
              .clamp(FerrisArcadeConstants.earlyWaveMaxHorizontalStep, spanX);
      final double laneX = (_lastSpawnX +
              (rawX - _lastSpawnX).clamp(-maxReachDelta, maxReachDelta))
          .clamp(spawnMinX, spawnMaxX);
      if (!kind.isHazard) {
        _lastSpawnX = laneX;
      }
      final double baseVy = switch (kind) {
        FallingOrbKind.moeStar => 0.42,
        FallingOrbKind.goldenTensor => 0.35,
        FallingOrbKind.attentionOrb => 0.31,
        FallingOrbKind.magnetWhirlpool => 0.32,
        FallingOrbKind.tidalSlowMo => 0.29,
        FallingOrbKind.bubbleAegis => 0.27,
        FallingOrbKind.segfaultBomb => 0.40,
      };
      if (kind.isHazard) {
        // Telegraphed 0.6s top-lane warning before fast Spiky Urchin drops
        _telegraphs.add(
          HazardTelegraph(
            id: id,
            laneX: laneX,
            remainingSec: FerrisArcadeConstants.telegraphDurationSec,
            totalSec: FerrisArcadeConstants.telegraphDurationSec,
            dropVy: baseVy * speedScale,
          ),
        );
      } else {
        _localItems.add(
          FallingArcadeItem(
            id: id,
            kind: kind,
            x: laneX,
            y: 0.04,
            vy: baseVy * speedScale,
          ),
        );
        // Diagonal Pearl Current Sweep arc ribbon rewarding Tidal Dash saves
        if (id % 7 == 0 &&
            _localItems.length + 3 <= FerrisGameConstants.maxFallingItems) {
          final double sweepDir = laneX > 0.55 ? -1.0 : 1.0;
          double cursorX = laneX;
          for (int k = 1; k <= 3; k++) {
            cursorX = (cursorX + sweepDir * 0.11).clamp(
              bounds.minX,
              bounds.maxX,
            );
            _localItems.add(
              FallingArcadeItem(
                id: _nextLocalId++,
                kind: k == 3
                    ? FallingOrbKind.goldenTensor
                    : FallingOrbKind.attentionOrb,
                x: cursorX,
                y: 0.04 - k * 0.075,
                vy: 0.32 * speedScale,
              ),
            );
          }
          _lastSpawnX = cursorX;
        }
      }
    }
  }

  void _stepCatcherSimulation(FerrisGameState game, double dt) {
    final band = _computeDynamicCatchBand();
    final CatcherHorizontalBounds bounds =
        FerrisArcadeSimulator.computeCatcherHorizontalBounds(_lastArenaWidth);
    final double feverBonus =
        _feverSecRemaining > 0.0 ? FerrisArcadeConstants.feverNetBonus : 1.0;
    final double magnetBonus = game.arcadePaddleMagnetMultiplier;
    final double pearlCatchRadius =
        FerrisGameConstants.catcherCatchRadius * feverBonus * magnetBonus;
    final double hazardHitRadius =
        FerrisArcadeSimulator.computeHazardHitRadius(_lastArenaWidth);

    final stepped = FerrisReefSimulator.stepTokenCatcher(
      currentItems: _localItems,
      catcherX: _localCatcherX.clamp(bounds.minX, bounds.maxX),
      tick: 0,
      nextItemId: _nextLocalId,
      dt: dt,
      elapsedSec: _elapsedSec,
      feverSecRemaining: _feverSecRemaining,
      magnetSecRemaining: _magnetSecRemaining,
      slowMoSecRemaining: _slowMoSecRemaining,
      bubbleAegisCharges: _bubbleAegisCharges,
      isInvulnerable: _dashActiveSecRemaining > 0.0,
      catchRadius: pearlCatchRadius,
      hazardHitRadius: hazardHitRadius,
      feverMultiplier: FerrisArcadeConstants.feverScoreMultiplier,
      magnetPullSpeed: FerrisArcadeConstants.magnetPullSpeed,
      slowMoSpeedMultiplier: FerrisArcadeConstants.slowMoSpeedMultiplier,
      minCatcherX: bounds.minX,
      maxCatcherX: bounds.maxX,
      catchBandTop: band.top,
      catchBandBottom: band.bottom,
      missFloorY: FerrisArcadeConstants.missFloorY,
      equippedHat: game.equippedCosmetics.hat,
    );

    _nextLocalId = stepped.nextId;
    _localItems
      ..clear()
      ..addAll(stepped.items);
    _bursts.addAll(stepped.bursts);

    final bool comboTriggeredFever = !stepped.hitHazard &&
        stepped.missedPearls == 0 &&
        game.catcherCombo < FerrisArcadeConstants.feverComboThreshold &&
        (game.catcherCombo + stepped.caughtCount) >=
            FerrisArcadeConstants.feverComboThreshold;
    final bool anyFeverTrigger = stepped.feverActivated || comboTriggeredFever;
    if (comboTriggeredFever) {
      _bursts.add(
        CatchBurst(
          normalizedPos: Offset(_localCatcherX, band.top - 0.06),
          label: ArcadeCallout.fever.text,
          color: FerrisHudAccents.amber,
          createdAtSec: _elapsedSec,
        ),
      );
    }

    _applyCatcherPowerUpsAndMisses(
      game: game,
      caughtCount: stepped.caughtCount,
      aegisBlocked: stepped.aegisBlocked,
      feverActivated: anyFeverTrigger,
      magnetActivated: stepped.magnetActivated,
      slowMoActivated: stepped.slowMoActivated,
      shieldActivated: stepped.shieldActivated,
      hitHazard: stepped.hitHazard,
      missedPearls: stepped.missedPearls,
    );

    _resolveLivesAndCommitOutcome(
      game: game,
      caughtCount: stepped.caughtCount,
      starfishCaughtCount: stepped.starfishCaughtCount,
      feverActivated: anyFeverTrigger,
      shieldActivated: stepped.shieldActivated,
      scoreDelta: stepped.scoreDelta,
      xpDelta: stepped.xpDelta,
      happinessDelta: stepped.happinessDelta,
      hitHazard: stepped.hitHazard,
      missedPearls: stepped.missedPearls,
      livesLost: stepped.livesLost,
    );
  }

  void _applyCatcherPowerUpsAndMisses({
    required FerrisGameState game,
    required int caughtCount,
    required bool aegisBlocked,
    required bool feverActivated,
    required bool magnetActivated,
    required bool slowMoActivated,
    required bool shieldActivated,
    required bool hitHazard,
    required int missedPearls,
  }) {
    if (caughtCount > 0) {
      _basketSquish = 1.0;
    }
    if (aegisBlocked && _bubbleAegisCharges > 0) {
      _bubbleAegisCharges--;
    }
    if (feverActivated) {
      _feverSecRemaining = FerrisArcadeConstants.feverDurationSec *
          game.arcadeFeverDurationMultiplier;
    }
    if (magnetActivated) {
      _magnetSecRemaining = FerrisArcadeConstants.magnetDurationSec;
    }
    if (slowMoActivated) {
      _slowMoSecRemaining = FerrisArcadeConstants.slowMoDurationSec;
    }
    if (shieldActivated) {
      final int maxLivesWithBonus = game.arcadeMaxLivesWithResearch;
      _bubbleAegisCharges = 1;
      if (_lives < maxLivesWithBonus) {
        _lives = math.min(maxLivesWithBonus, _lives + 1);
      }
    }
    if (hitHazard || missedPearls > 0) {
      _lastShieldRecoveryMilestone = 0;
    }
    if (hitHazard) {
      _screenShakeSecRemaining = FerrisArcadeConstants.screenShakeDurationSec;
    }
    if (missedPearls > 0) {
      _missedPearls += missedPearls;
      if (_feverSecRemaining > 0.0) {
        _feverSecRemaining = math.max(
          0.0,
          _feverSecRemaining -
              FerrisArcadeConstants.feverMissDrainSec * missedPearls,
        );
      }
    }
  }

  void _resolveLivesAndCommitOutcome({
    required FerrisGameState game,
    required int caughtCount,
    required int starfishCaughtCount,
    required bool feverActivated,
    required bool shieldActivated,
    required int scoreDelta,
    required int xpDelta,
    required double happinessDelta,
    required bool hitHazard,
    required int missedPearls,
    required int livesLost,
  }) {
    final int maxLivesWithBonus = game.arcadeMaxLivesWithResearch;
    final bool comboBroken = hitHazard || missedPearls > 0;
    final int projectedCombo =
        comboBroken ? 0 : (game.catcherCombo + caughtCount);
    int shieldsRecovered = 0;
    if (!comboBroken && caughtCount > 0) {
      final int milestone =
          projectedCombo ~/ FerrisArcadeConstants.shieldRecoveryComboStep;
      if (milestone > _lastShieldRecoveryMilestone) {
        _lastShieldRecoveryMilestone = milestone;
        if (_lives < maxLivesWithBonus) {
          shieldsRecovered = 1;
          _bursts.add(
            CatchBurst(
              normalizedPos: Offset(
                _localCatcherX,
                _computeDynamicCatchBand().top,
              ),
              label: ArcadeCallout.shieldRecovered.text,
              color: FerrisHudAccents.lagoon,
              createdAtSec: _elapsedSec,
            ),
          );
        }
      }
    }

    int additionalLivesLost = 0;
    if (_missedPearls >= FerrisArcadeConstants.missedPearlsPerShieldLoss) {
      additionalLivesLost +=
          _missedPearls ~/ FerrisArcadeConstants.missedPearlsPerShieldLoss;
      _missedPearls =
          _missedPearls % FerrisArcadeConstants.missedPearlsPerShieldLoss;
    }
    final int totalLivesLost = livesLost + additionalLivesLost;

    final FerrisGameNotifier notifier = ref.read(ferrisGameProvider.notifier);
    final int nextLives = (_lives - totalLivesLost + shieldsRecovered)
        .clamp(0, maxLivesWithBonus);
    final bool triggeringGameOver = nextLives <= 0 && !_isGameOver;
    final int committedCaughtCount =
        (hitHazard || triggeringGameOver) ? 0 : caughtCount;
    if (committedCaughtCount > 0) {
      _pearlsCaughtThisRun += committedCaughtCount;
      _lastSyncedProviderPearlsCaught = _pearlsCaughtThisRun;
    }

    if (caughtCount > 0 || comboBroken) {
      notifier.commitArcadeCatcherOutcome(
        rawScoreDelta: triggeringGameOver ? 0 : scoreDelta,
        caughtCount: committedCaughtCount,
        xpDelta: triggeringGameOver ? 0 : xpDelta,
        happinessDelta: happinessDelta,
        hitHazard: hitHazard,
        missedPearl: missedPearls > 0,
        liveItems: List<FallingArcadeItem>.unmodifiable(_localItems),
        liveCatcherX: _localCatcherX,
        starfishCaughtDelta:
            (hitHazard || triggeringGameOver) ? 0 : starfishCaughtCount,
        feverActivated: !hitHazard && !triggeringGameOver && feverActivated,
      );
    }

    if (totalLivesLost > 0 ||
        shieldsRecovered > 0 ||
        missedPearls > 0 ||
        shieldActivated) {
      final FerrisGameState latestGame = ref.read(ferrisGameProvider);
      _updateArcadeState(() {
        _lives = nextLives;
        _lastSyncedProviderLives = nextLives;
        if (triggeringGameOver) {
          _isGameOver = true;
          _isResetConfirmOpen = false;
          _localItems.clear();
          _telegraphs.clear();
          _homingBolts.clear();
          _activeBoss = null;
          _lastSpawnedBossWave = 0;
          _awardGameOverPayout(latestGame, notifier);
        }
      });
      if (triggeringGameOver) {
        notifier.savePocketRpgState(const <String, Object?>{
          FerrisArcadeConstants.jsonKeyLastBossWave: 0,
          FerrisArcadeConstants.jsonKeyLastBossPearls: 0,
        });
      }
      notifier.updateArcadeRunVitalState(
        lives: _lives,
        missedPearls: _missedPearls,
        isGameOver: _isGameOver,
        liveItems: List<FallingArcadeItem>.unmodifiable(_localItems),
      );
    }
  }

  void _awardGameOverPayout(
    FerrisGameState game,
    FerrisGameNotifier notifier,
  ) {
    if (_hasAwardedGameOverPayout) return;
    _hasAwardedGameOverPayout = true;
    final int waveReached =
        TidepoolWaveArchetype.waveNumberForPearlsCaught(_pearlsCaughtThisRun);
    final payout = FerrisArcadeSimulator.calculateArcadePayout(
      finalScore: game.catcherScore,
      achievedMilestones: game.achievedArcadeMilestones,
      finalWaveOverride: waveReached,
    );
    _lastPayout = payout;
    notifier.awardArcadeRunEndMilestones(payout);
  }

  void _setCatcherX(
    double normalizedX,
    FerrisGameNotifier notifier, {
    bool syncProviderImmediately = false,
  }) {
    if (!normalizedX.isFinite) return;
    final CatcherHorizontalBounds bounds =
        FerrisArcadeSimulator.computeCatcherHorizontalBounds(_lastArenaWidth);
    final double clamped = normalizedX.clamp(bounds.minX, bounds.maxX);
    if (_isTestEnv) {
      _updateArcadeState(() => _localCatcherX = clamped);
    } else {
      _localCatcherX = clamped;
    }
    final double currentProviderX = ref.read(ferrisGameProvider).catcherX;
    if (syncProviderImmediately ||
        _isTestEnv ||
        (clamped - currentProviderX).abs() >= 0.025) {
      notifier.setCatcherPosition(clamped);
    }
  }
}
