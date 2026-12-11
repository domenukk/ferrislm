import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../core/constants/ferris_arcade_constants.dart';
import '../constants/ferris_game_constants.dart';
import '../models/ferris_game_models.dart';
import '../presentation/ferris_hud_kit.dart';

typedef ArcadeCatchStepResult = ({
  List<FallingArcadeItem> items,
  int scoreDelta,
  int xpDelta,
  double happinessDelta,
  int caughtCount,
  int starfishCaughtCount,
  bool hitHazard,
  int nextId,
  int livesLost,
  int missedPearls,
  bool aegisBlocked,
  bool feverActivated,
  bool magnetActivated,
  bool slowMoActivated,
  bool shieldActivated,
  List<CatchBurst> bursts,
});

/// Pure deterministic simulation engine for Tide Dash & Parry Arcade,
/// asymptotic wave difficulty scaling, and run payout calculation.
abstract final class FerrisArcadeSimulator {
  const FerrisArcadeSimulator._();

  /// End-of-run payout result containing Shells (computeTokens), milestone Sparks,
  /// and newly achieved wave milestones.
  static const List<int> arcadeWaveMilestones = <int>[5, 10, 15, 20];
  static const int sparksPerWaveMilestone = 5;
  static const double asymptoticTimeScaleSec = 90.0;
  static const double asymptoticScoreScale = 360.0;
  static const double asymptoticWaveScale = 0.25;
  static const double maxSpeedScaleBoost = 1.25;

  /// Resolves wave archetype by cycling endlessly through all known archetypes.
  static TidepoolWaveArchetype resolveWaveArchetype(int waveNumber) {
    final int index =
        (math.max(1, waveNumber) - 1) % TidepoolWaveArchetype.values.length;
    return TidepoolWaveArchetype.values[index];
  }

  /// Calculates asymptotic difficulty progression in [0.0, 1.0).
  static double calculateAsymptoticIntensity({
    required double elapsedSec,
    required int score,
    required int waveNumber,
  }) {
    final double safeElapsed =
        (elapsedSec.isFinite && elapsedSec > 0.0) ? elapsedSec : 0.0;
    final double timeProgression = safeElapsed / asymptoticTimeScaleSec;
    final double scoreProgression = math.max(0, score) / asymptoticScoreScale;
    final double waveProgression =
        math.max(0, waveNumber - 1) * asymptoticWaveScale;
    final double raw = timeProgression + scoreProgression + waveProgression;
    if (!raw.isFinite || raw <= 0.0) return 0.0;
    return (raw / (1.0 + raw)).clamp(0.0, 0.9999);
  }

  /// Calculates falling speed scale asymptotically (no hard clamp at score 408).
  static double calculateSpeedScale({
    required double elapsedSec,
    required int score,
    required int waveNumber,
  }) {
    final double intensity = calculateAsymptoticIntensity(
      elapsedSec: elapsedSec,
      score: score,
      waveNumber: waveNumber,
    );
    return 1.0 + maxSpeedScaleBoost * intensity;
  }

  /// Selects spawn kind for a wave, cycling archetypes with rising hazard intensity.
  static FallingOrbKind selectSpawnKindForWave({
    required int id,
    required int waveNumber,
    double asymptoticIntensity = 0.0,
  }) {
    final archetype = resolveWaveArchetype(waveNumber);
    FallingOrbKind kind = archetype.selectSpawnKind(id);
    if (!kind.isHazard) {
      final int waveCycle =
          (math.max(1, waveNumber) - 1) ~/ TidepoolWaveArchetype.values.length;
      final double safeIntensity =
          (asymptoticIntensity.isFinite ? asymptoticIntensity : 0.0)
              .clamp(0.0, 1.0);
      final int extraHazardPips =
          (waveCycle + (safeIntensity * 2.0).floor()).clamp(0, 4);
      if (extraHazardPips > 0 &&
          ((id.abs() * 5 + math.max(1, waveNumber)) % 12) < extraHazardPips) {
        kind = FallingOrbKind.segfaultBomb;
      }
    }
    return kind;
  }

  /// Canonical combo multiplier used by both gameplay scoring and HUD display.
  static double comboMultiplierFor(int combo) =>
      combo >= 20 ? 2.5 : (combo >= 10 ? 2.0 : (combo >= 5 ? 1.5 : 1.0));

  /// Computes the tight, sprite-accurate normalized horizontal hurtbox radius
  /// for Spiky Urchin hazards (`~32px / arenaWidth`), strictly decoupled from
  /// Fever and `Tidepool Pull` magnet research multipliers.
  static double computeHazardHitRadius(double arenaWidth) {
    if (!arenaWidth.isFinite || arenaWidth <= 0.0) {
      return FerrisArcadeConstants.defaultHazardHitRadius;
    }
    return (FerrisArcadeConstants.hazardSpriteHitHalfWidthPx / arenaWidth)
        .clamp(
      FerrisArcadeConstants.minHazardHitRadius,
      FerrisArcadeConstants.maxHazardHitRadius,
    );
  }

  /// Computes consistent normalized horizontal clamp bounds `[minX, maxX]` so
  /// Ferris's mascot sprite (`mascotDisplaySize`), Bubble Aegis, effects, and
  /// simulation hitbox share the exact same center on every viewport width
  /// (including narrow 320–395px phones).
  static CatcherHorizontalBounds computeCatcherHorizontalBounds(
    double arenaWidth,
  ) {
    if (!arenaWidth.isFinite || arenaWidth <= 0.0) {
      return const CatcherHorizontalBounds(
        minX: FerrisArcadeConstants.minCatcherX,
        maxX: FerrisArcadeConstants.maxCatcherX,
      );
    }
    final double spriteHalfNorm =
        (FerrisArcadeConstants.mascotDisplaySize * 0.5) / arenaWidth;
    final double minX =
        math.max(FerrisArcadeConstants.minCatcherX, spriteHalfNorm).clamp(
              FerrisArcadeConstants.minCatcherX,
              FerrisArcadeConstants.minNormalizedCatcherMarginMax,
            );
    final double maxX = (1.0 - minX).clamp(
      FerrisArcadeConstants.maxNormalizedCatcherMarginMin,
      FerrisArcadeConstants.maxCatcherX,
    );
    return CatcherHorizontalBounds(minX: minX, maxX: maxX);
  }

  /// Resolves the highest boss wave already spawned/defeated within the current
  /// Arcade run so toggling tabs, minimizing the overlay, or restarting the
  /// view mid-wave cannot re-spawn the same Wave-5/10/15 mini-boss.
  static int resolveLastSpawnedBossWave({
    required int pearlsCaughtThisRun,
    required Map<String, Object?> pocketRpgState,
  }) {
    final int safePearls = math.max(0, pearlsCaughtThisRun);
    if (safePearls <= 0) return 0;
    final Object? rawWave =
        pocketRpgState[FerrisArcadeConstants.jsonKeyLastBossWave];
    final Object? rawPearls =
        pocketRpgState[FerrisArcadeConstants.jsonKeyLastBossPearls];
    final int persistedWave = rawWave is num ? rawWave.toInt() : 0;
    final int persistedPearls = rawPearls is num ? rawPearls.toInt() : 0;
    if (persistedWave <= 0 || persistedPearls <= 0) return 0;
    if (safePearls < persistedPearls) return 0;
    return persistedWave;
  }

  /// Returns true only when a drag-end gesture is a short, intentional,
  /// high-velocity flick rather than a normal repositioning drag.
  static bool isDashFlickGesture({
    required double velocityPxPerSec,
    required double netDeltaPx,
    required int durationMs,
  }) {
    if (!velocityPxPerSec.isFinite || !netDeltaPx.isFinite) return false;
    if (durationMs < 0 ||
        durationMs > FerrisArcadeConstants.dashFlickMaxDurationMs) {
      return false;
    }
    if (velocityPxPerSec.abs() <
        FerrisArcadeConstants.dashFlickVelocityPxPerSec) {
      return false;
    }
    if (netDeltaPx * velocityPxPerSec <= 0.0) return false;
    final double absDelta = netDeltaPx.abs();
    return absDelta >= FerrisArcadeConstants.dashFlickMinDistancePx &&
        absDelta <= FerrisArcadeConstants.dashFlickMaxDistancePx;
  }

  /// Evaluates a Sonic Claw Parry pulse, applying the exact same power-up
  /// activations (`bubbleAegis`, `magnetWhirlpool`, `tidalSlowMo`, `moeStar`)
  /// and active Fever score multiplier (`>= 1.5×`) as normal catches.
  static SonicClawParryResult simulateSonicClawParry({
    required List<FallingArcadeItem> currentItems,
    required double catcherX,
    required double catcherCenterY,
    required int nextItemId,
    required double elapsedSec,
    double feverSecRemaining = 0.0,
    double feverMultiplier = FerrisArcadeConstants.feverScoreMultiplier,
  }) {
    final double safeCatcherX = catcherX.isFinite ? catcherX : 0.5;
    final double safeCatcherY = catcherCenterY.isFinite ? catcherCenterY : 0.82;
    final double safeElapsed =
        (elapsedSec.isFinite && elapsedSec >= 0.0) ? elapsedSec : 0.0;
    final double safeFeverRemaining =
        (feverSecRemaining.isFinite && feverSecRemaining > 0.0)
            ? feverSecRemaining
            : 0.0;
    final double safeFeverMult =
        (feverMultiplier.isFinite && feverMultiplier > 0.0)
            ? feverMultiplier
            : FerrisArcadeConstants.feverScoreMultiplier;
    final double vacuumMult = safeFeverRemaining > 0.0
        ? FerrisArcadeConstants.snapVacuumBonusMultiplier * safeFeverMult
        : FerrisArcadeConstants.snapVacuumBonusMultiplier;

    final List<FallingArcadeItem> remaining = <FallingArcadeItem>[];
    final List<CatchBurst> bursts = <CatchBurst>[];
    final List<ParryHomingBolt> bolts = <ParryHomingBolt>[];
    int idCounter = nextItemId;
    int rawScoreDelta = 0;
    int caughtCount = 0;
    int parryCount = 0;
    int starfishCaughtCount = 0;
    int xpDelta = 0;
    double happinessDelta = 0.0;
    bool feverActivated = false;
    bool magnetActivated = false;
    bool slowMoActivated = false;
    bool shieldActivated = false;

    for (final FallingArcadeItem item in currentItems) {
      final double itemX = item.x.isFinite ? item.x : 0.5;
      final double itemY = item.y.isFinite ? item.y : 0.04;
      final double dx = (itemX - safeCatcherX).abs();
      final double dy = (itemY - safeCatcherY).abs();

      if (!item.kind.isHazard &&
          dx <= FerrisArcadeConstants.snapVacuumRadius &&
          dy <= FerrisArcadeConstants.snapVacuumVerticalRadius) {
        final int reward = (item.kind.tokenReward * vacuumMult).round();
        caughtCount++;
        rawScoreDelta += reward;
        xpDelta += item.kind.xpReward;
        happinessDelta += item.kind.happinessDelta;
        if (item.kind == FallingOrbKind.moeStar) {
          starfishCaughtCount++;
          feverActivated = true;
        }
        magnetActivated |= item.kind == FallingOrbKind.magnetWhirlpool;
        slowMoActivated |= item.kind == FallingOrbKind.tidalSlowMo;
        shieldActivated |= item.kind == FallingOrbKind.bubbleAegis;
        bursts.add(
          _buildBurst(
            itemX,
            itemY,
            resolveCatchBurstLabel(item.kind, reward),
            item.kind.color,
            safeElapsed,
          ),
        );
      } else if (item.kind.isHazard &&
          dx <= FerrisArcadeConstants.snapParryRadius &&
          dy <= FerrisArcadeConstants.snapParryVerticalRadius) {
        parryCount++;
        rawScoreDelta += FerrisArcadeConstants.parryScoreBonus;
        xpDelta += FerrisArcadeConstants.snapParryXpBonus;
        happinessDelta += FerrisArcadeConstants.snapParryHappinessBonus;
        bolts.add(
          ParryHomingBolt(
            id: idCounter++,
            x: itemX,
            y: math.max(0.10, itemY - 0.04),
            vx: 0.0,
            vy: -FerrisArcadeConstants.homingBoltSpeedY,
            createdAtSec: safeElapsed,
          ),
        );
        bursts.add(
          _buildBurst(
            itemX,
            itemY,
            ArcadeCallout.parry.text,
            FerrisHudAccents.amber,
            safeElapsed,
          ),
        );
      } else {
        remaining.add(item);
      }
    }

    return SonicClawParryResult(
      remainingItems: remaining,
      bursts: bursts,
      homingBolts: bolts,
      nextId: idCounter,
      rawScoreDelta: rawScoreDelta,
      caughtCount: caughtCount,
      parryCount: parryCount,
      starfishCaughtCount: starfishCaughtCount,
      xpDelta: xpDelta,
      happinessDelta: happinessDelta,
      feverActivated: feverActivated,
      magnetActivated: magnetActivated,
      slowMoActivated: slowMoActivated,
      shieldActivated: shieldActivated,
    );
  }

  /// Evaluates end-of-run payout:
  /// - Shells proportional to final score (1 Shell per score point)
  /// - Sparks for first-time wave milestones (5, 10, 15, 20).
  /// When [finalWaveOverride] is supplied by live runs (pearl-count waves), it
  /// overrides the score-derived wave so Fever multipliers never skip waves.
  static ArcadeRunPayout calculateArcadePayout({
    required int finalScore,
    required Set<int> achievedMilestones,
    int? finalWaveOverride,
  }) {
    final int finalWave = finalWaveOverride != null && finalWaveOverride >= 1
        ? finalWaveOverride
        : TidepoolWaveArchetype.waveNumberForScore(finalScore);
    final List<int> newlyAchieved = <int>[];
    for (final milestone in arcadeWaveMilestones) {
      if (finalWave >= milestone && !achievedMilestones.contains(milestone)) {
        newlyAchieved.add(milestone);
      }
    }
    return ArcadeRunPayout(
      finalScore: finalScore,
      finalWave: finalWave,
      shellsAwarded: math.max(0, finalScore),
      sparksAwarded: newlyAchieved.length * sparksPerWaveMilestone,
      newMilestones: List<int>.unmodifiable(newlyAchieved),
    );
  }

  /// Unified step function for the Tide Dash & Parry simulation.
  /// Used by both 60 FPS animation loop in production and deterministic tests.
  /// Cosmetics are strictly stat-neutral; expanded pearl catch radius from
  /// Fever or Research is preserved for collectibles while Spiky Urchin
  /// hazards use the tight, decoupled [hazardHitRadius].
  static ArcadeCatchStepResult simulateArcadeCatchStep({
    required List<FallingArcadeItem> currentItems,
    required double catcherX,
    required int tick,
    required int nextItemId,
    FerrisHatVariant equippedHat = FerrisHatVariant.none,
    double? dt,
    double elapsedSec = 0.0,
    double feverSecRemaining = 0.0,
    double magnetSecRemaining = 0.0,
    double slowMoSecRemaining = 0.0,
    int bubbleAegisCharges = 0,
    bool isInvulnerable = false,
    double catchRadius = FerrisGameConstants.catcherCatchRadius,
    double hazardHitRadius = FerrisArcadeConstants.defaultHazardHitRadius,
    double feverMultiplier = FerrisArcadeConstants.feverScoreMultiplier,
    double magnetPullSpeed = 1.40,
    double slowMoSpeedMultiplier = 0.50,
    double minCatcherX = FerrisArcadeConstants.minCatcherX,
    double maxCatcherX = FerrisArcadeConstants.maxCatcherX,
    double catchBandTop = FerrisArcadeConstants.catchBandTop,
    double catchBandBottom = 0.92,
    double missFloorY = FerrisArcadeConstants.missFloorY,
  }) {
    final _ArcadeStepAcc acc = _ArcadeStepAcc(nextItemId);
    final double safeMinX =
        minCatcherX.isFinite ? minCatcherX : FerrisArcadeConstants.minCatcherX;
    final double safeMaxX = (maxCatcherX.isFinite && maxCatcherX >= safeMinX)
        ? maxCatcherX
        : FerrisArcadeConstants.maxCatcherX;
    final double safeCatcherX =
        (catcherX.isFinite ? catcherX : 0.5).clamp(safeMinX, safeMaxX);
    final double? safeDt = (dt != null && dt.isFinite && dt >= 0.0)
        ? dt
        : (dt == null ? null : 0.0);
    final double safeElapsed =
        (elapsedSec.isFinite && elapsedSec >= 0.0) ? elapsedSec : 0.0;
    final double safeFeverMult =
        (feverMultiplier.isFinite && feverMultiplier > 0.0)
            ? feverMultiplier
            : FerrisArcadeConstants.feverScoreMultiplier;
    final double pearlCatchRadius = (catchRadius.isFinite && catchRadius > 0.0)
        ? catchRadius
        : FerrisGameConstants.catcherCatchRadius;
    final double effectiveHazardHitRadius =
        (hazardHitRadius.isFinite && hazardHitRadius > 0.0)
            ? hazardHitRadius
            : FerrisArcadeConstants.defaultHazardHitRadius;
    final double slowMoScale = (slowMoSecRemaining.isFinite &&
            slowMoSecRemaining > 0.0 &&
            slowMoSpeedMultiplier.isFinite &&
            slowMoSpeedMultiplier > 0.0)
        ? slowMoSpeedMultiplier
        : 1.0;

    for (final item in currentItems) {
      final (double currentItemX, double nextY) = _advanceItemPosition(
        item,
        safeDt,
        safeElapsed,
        slowMoScale,
        magnetSecRemaining,
        safeCatcherX,
        magnetPullSpeed.isFinite ? magnetPullSpeed : 1.40,
        safeMinX,
        safeMaxX,
      );
      final double hitRadius =
          item.kind.isHazard ? effectiveHazardHitRadius : pearlCatchRadius;
      final bool caught = nextY >= catchBandTop &&
          nextY <= catchBandBottom &&
          (currentItemX - safeCatcherX).abs() <= hitRadius;

      if (caught) {
        _applyCaughtItem(
          acc: acc,
          item: item,
          currentItemX: currentItemX,
          nextY: nextY,
          bubbleAegisCharges: bubbleAegisCharges,
          isInvulnerable: isInvulnerable,
          feverSecRemaining:
              feverSecRemaining.isFinite ? feverSecRemaining : 0.0,
          feverMultiplier: safeFeverMult,
          elapsedSec: safeElapsed,
        );
      } else if (nextY < missFloorY) {
        acc.updated.add(item.copyWith(x: currentItemX, y: nextY));
      } else if (!item.kind.isHazard) {
        acc.missedPearls++;
        acc.bursts.add(
          _buildBurst(
            currentItemX,
            catchBandBottom,
            ArcadeCallout.missed.text,
            FerrisHudAccents.rose,
            safeElapsed,
          ),
        );
      }
    }

    if (safeDt == null &&
        tick % 3 == 0 &&
        acc.updated.length < FerrisGameConstants.maxFallingItems) {
      acc.updated.add(_spawnTickItem(tick.abs(), acc.idCounter++));
    }

    return acc.toResult();
  }

  static void _applyCaughtItem({
    required _ArcadeStepAcc acc,
    required FallingArcadeItem item,
    required double currentItemX,
    required double nextY,
    required int bubbleAegisCharges,
    required bool isInvulnerable,
    required double feverSecRemaining,
    required double feverMultiplier,
    required double elapsedSec,
  }) {
    if (item.kind.isHazard) {
      if (isInvulnerable) {
        acc.bursts.add(
          _buildBurst(
            currentItemX,
            nextY,
            ArcadeCallout.dashDodge.text,
            FerrisHudAccents.lagoon,
            elapsedSec,
          ),
        );
      } else if (bubbleAegisCharges > 0) {
        acc.aegisBlocked = true;
        acc.bursts.add(
          _buildBurst(
            currentItemX,
            nextY,
            ArcadeCallout.blocked.text,
            const Color(0xFF38BDF8),
            elapsedSec,
          ),
        );
      } else {
        acc.hitHazard = true;
        acc.livesLost++;
        acc.scoreDelta += item.kind.tokenReward;
        acc.happinessDelta += item.kind.happinessDelta;
        acc.bursts.add(
          _buildBurst(
            currentItemX,
            nextY,
            ArcadeCallout.shieldLost.text,
            FerrisHudAccents.rose,
            elapsedSec,
          ),
        );
      }
      return;
    }

    if (item.kind == FallingOrbKind.moeStar) {
      acc.feverActivated = true;
      acc.starfishCaughtCount++;
    }
    acc.magnetActivated |= item.kind == FallingOrbKind.magnetWhirlpool;
    acc.slowMoActivated |= item.kind == FallingOrbKind.tidalSlowMo;
    acc.shieldActivated |= item.kind == FallingOrbKind.bubbleAegis;
    final int itemReward = feverSecRemaining > 0.0
        ? (item.kind.tokenReward * feverMultiplier).round()
        : item.kind.tokenReward;
    acc.caughtCount++;
    acc.scoreDelta += itemReward;
    acc.xpDelta += item.kind.xpReward;
    acc.happinessDelta += item.kind.happinessDelta;
    acc.bursts.add(
      _buildBurst(
        currentItemX,
        nextY,
        resolveCatchBurstLabel(item.kind, itemReward),
        item.kind.color,
        elapsedSec,
      ),
    );
  }

  static (double, double) _advanceItemPosition(
    FallingArcadeItem item,
    double? dt,
    double elapsedSec,
    double slowMoScale,
    double magnetSecRemaining,
    double catcherX,
    double magnetPullSpeed,
    double minCatcherX,
    double maxCatcherX,
  ) {
    final double itemVy = item.vy.isFinite ? item.vy : 0.065;
    final double itemY = item.y.isFinite ? item.y : 0.04;
    final double stepY = dt != null ? itemVy * slowMoScale * dt : itemVy;
    final double nextY = itemY + (stepY.isFinite ? stepY : 0.0);
    double currentItemX =
        (item.x.isFinite ? item.x : 0.5).clamp(minCatcherX, maxCatcherX);

    if (dt != null &&
        (item.kind == FallingOrbKind.goldenTensor ||
            item.kind == FallingOrbKind.moeStar)) {
      final double sway = math.sin(elapsedSec * 2.8 + item.id) * 0.11 * dt;
      if (sway.isFinite) {
        currentItemX = (currentItemX + sway).clamp(minCatcherX, maxCatcherX);
      }
    }

    if (magnetSecRemaining.isFinite &&
        magnetSecRemaining > 0.0 &&
        !item.kind.isHazard &&
        nextY >= FerrisArcadeConstants.magnetMinPullY) {
      final double dx = catcherX - currentItemX;
      if (dx.abs() <= FerrisArcadeConstants.magnetActiveHorizontalRadius) {
        final double pullDt = dt ?? (1.0 / 60.0);
        final double rawPull = dx * magnetPullSpeed * pullDt;
        if (rawPull.isFinite) {
          final double pull = rawPull.clamp(
            -FerrisArcadeConstants.magnetMaxPullStep,
            FerrisArcadeConstants.magnetMaxPullStep,
          );
          currentItemX = (currentItemX + pull).clamp(minCatcherX, maxCatcherX);
        }
      }
    }
    return (currentItemX, nextY);
  }

  /// Canonical burst label for caught collectibles and power-up orbs.
  static String resolveCatchBurstLabel(FallingOrbKind kind, int itemReward) {
    final ArcadeCallout? callout = switch (kind) {
      FallingOrbKind.moeStar => ArcadeCallout.fever,
      FallingOrbKind.magnetWhirlpool => ArcadeCallout.magnet,
      FallingOrbKind.tidalSlowMo => ArcadeCallout.freeze,
      FallingOrbKind.bubbleAegis => ArcadeCallout.shield,
      _ => null,
    };
    return callout?.text ?? '+$itemReward';
  }

  static CatchBurst _buildBurst(
    double x,
    double y,
    String label,
    Color color,
    double createdAtSec,
  ) =>
      CatchBurst(
        normalizedPos: Offset(x, y),
        label: label,
        color: color,
        createdAtSec: createdAtSec,
      );

  static FallingArcadeItem _spawnTickItem(int tick, int id) {
    final double spawnX = 0.12 + ((tick * 37) % 76) / 100.0;
    final FallingOrbKind kind = switch (tick % 9) {
      0 => FallingOrbKind.moeStar,
      3 || 6 => FallingOrbKind.goldenTensor,
      7 => FallingOrbKind.segfaultBomb,
      _ => FallingOrbKind.attentionOrb,
    };
    return FallingArcadeItem(
      id: id,
      x: spawnX,
      y: 0.04,
      vy: 0.065 + (tick % 4) * 0.012,
      kind: kind,
    );
  }

  /// Alias for [simulateArcadeCatchStep] to preserve compatibility with existing callers.
  static ArcadeCatchStepResult stepTokenCatcher({
    required List<FallingArcadeItem> currentItems,
    required double catcherX,
    required int tick,
    required int nextItemId,
    FerrisHatVariant equippedHat = FerrisHatVariant.none,
    double? dt,
    double elapsedSec = 0.0,
    double feverSecRemaining = 0.0,
    double magnetSecRemaining = 0.0,
    double slowMoSecRemaining = 0.0,
    int bubbleAegisCharges = 0,
    bool isInvulnerable = false,
    double catchRadius = FerrisGameConstants.catcherCatchRadius,
    double hazardHitRadius = FerrisArcadeConstants.defaultHazardHitRadius,
    double feverMultiplier = FerrisArcadeConstants.feverScoreMultiplier,
    double magnetPullSpeed = 1.40,
    double slowMoSpeedMultiplier = 0.50,
    double minCatcherX = FerrisArcadeConstants.minCatcherX,
    double maxCatcherX = FerrisArcadeConstants.maxCatcherX,
    double catchBandTop = FerrisArcadeConstants.catchBandTop,
    double catchBandBottom = 0.92,
    double missFloorY = FerrisArcadeConstants.missFloorY,
  }) =>
      simulateArcadeCatchStep(
        currentItems: currentItems,
        catcherX: catcherX,
        tick: tick,
        nextItemId: nextItemId,
        equippedHat: equippedHat,
        dt: dt,
        elapsedSec: elapsedSec,
        feverSecRemaining: feverSecRemaining,
        magnetSecRemaining: magnetSecRemaining,
        slowMoSecRemaining: slowMoSecRemaining,
        bubbleAegisCharges: bubbleAegisCharges,
        isInvulnerable: isInvulnerable,
        catchRadius: catchRadius,
        hazardHitRadius: hazardHitRadius,
        feverMultiplier: feverMultiplier,
        magnetPullSpeed: magnetPullSpeed,
        slowMoSpeedMultiplier: slowMoSpeedMultiplier,
        minCatcherX: minCatcherX,
        maxCatcherX: maxCatcherX,
        catchBandTop: catchBandTop,
        catchBandBottom: catchBandBottom,
        missFloorY: missFloorY,
      );
}

final class _ArcadeStepAcc {
  final List<FallingArcadeItem> updated = <FallingArcadeItem>[];
  final List<CatchBurst> bursts = <CatchBurst>[];
  int scoreDelta = 0;
  int xpDelta = 0;
  int caughtCount = 0;
  int starfishCaughtCount = 0;
  int idCounter;
  int livesLost = 0;
  int missedPearls = 0;
  double happinessDelta = 0.0;
  bool hitHazard = false;
  bool aegisBlocked = false;
  bool feverActivated = false;
  bool magnetActivated = false;
  bool slowMoActivated = false;
  bool shieldActivated = false;

  _ArcadeStepAcc(this.idCounter);

  ArcadeCatchStepResult toResult() => (
        items: updated,
        scoreDelta: scoreDelta,
        xpDelta: xpDelta,
        happinessDelta: happinessDelta,
        caughtCount: caughtCount,
        starfishCaughtCount: starfishCaughtCount,
        hitHazard: hitHazard,
        nextId: idCounter,
        livesLost: livesLost,
        missedPearls: missedPearls,
        aegisBlocked: aegisBlocked,
        feverActivated: feverActivated,
        magnetActivated: magnetActivated,
        slowMoActivated: slowMoActivated,
        shieldActivated: shieldActivated,
        bursts: bursts,
      );
}
