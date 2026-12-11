import 'dart:math' as math;

import 'package:flutter/material.dart';

import 'ferris_game_enums.dart';

/// Falling sea pearl, power-up, or spiky urchin in Tide Dash & Parry.
@immutable
class FallingArcadeItem {
  final int id;
  final double x;
  final double y;
  final double vy;
  final FallingOrbKind kind;

  const FallingArcadeItem({
    required this.id,
    required this.x,
    required this.y,
    required this.vy,
    required this.kind,
  });

  FallingArcadeItem copyWith({
    double? x,
    double? y,
    double? vy,
    FallingOrbKind? kind,
  }) {
    return FallingArcadeItem(
      id: id,
      x: x ?? this.x,
      y: y ?? this.y,
      vy: vy ?? this.vy,
      kind: kind ?? this.kind,
    );
  }
}

/// Top-lane danger telegraph warning 0.6s before a fast Spiky Urchin drops.
@immutable
class HazardTelegraph {
  final int id;
  final double laneX;
  final double remainingSec;
  final double totalSec;
  final double dropVy;
  final bool fromBoss;

  const HazardTelegraph({
    required this.id,
    required this.laneX,
    required this.remainingSec,
    required this.totalSec,
    required this.dropVy,
    this.fromBoss = false,
  });

  double get progress =>
      totalSec > 0.0 ? (1.0 - (remainingSec / totalSec)).clamp(0.0, 1.0) : 1.0;

  HazardTelegraph tick(double dt) => HazardTelegraph(
        id: id,
        laneX: laneX,
        remainingSec: math.max(0.0, remainingSec - dt),
        totalSec: totalSec,
        dropVy: dropVy,
        fromBoss: fromBoss,
      );
}

/// Golden homing bolt launched upward when Ferris parries a Spiky Urchin.
@immutable
class ParryHomingBolt {
  final int id;
  final double x;
  final double y;
  final double vx;
  final double vy;
  final double createdAtSec;

  const ParryHomingBolt({
    required this.id,
    required this.x,
    required this.y,
    required this.vx,
    required this.vy,
    required this.createdAtSec,
  });

  ParryHomingBolt copyWith({
    double? x,
    double? y,
    double? vx,
    double? vy,
  }) {
    return ParryHomingBolt(
      id: id,
      x: x ?? this.x,
      y: y ?? this.y,
      vx: vx ?? this.vx,
      vy: vy ?? this.vy,
      createdAtSec: createdAtSec,
    );
  }
}

/// Bubble ghost left behind during a Tidal Dash burst.
@immutable
class DashTrailGhost {
  final double normalizedX;
  final double normalizedY;
  final double createdAtSec;
  final double direction;

  const DashTrailGhost({
    required this.normalizedX,
    required this.normalizedY,
    required this.createdAtSec,
    required this.direction,
  });
}

/// Every-5th-Wave Mini-Boss: Abyssal Urchin King hovering across the top lane.
@immutable
class ArcadeMiniBoss {
  final int waveNumber;
  final double x;
  final double y;
  final int hp;
  final int maxHp;
  final double phaseSec;
  final double volleyCooldownSec;
  final double hitFlashSec;

  const ArcadeMiniBoss({
    required this.waveNumber,
    required this.x,
    required this.y,
    required this.hp,
    required this.maxHp,
    required this.phaseSec,
    required this.volleyCooldownSec,
    this.hitFlashSec = 0.0,
  });

  bool get isDefeated => hp <= 0;

  double get hpFraction => maxHp > 0 ? (hp / maxHp).clamp(0.0, 1.0) : 0.0;

  ArcadeMiniBoss copyWith({
    double? x,
    double? y,
    int? hp,
    double? phaseSec,
    double? volleyCooldownSec,
    double? hitFlashSec,
  }) {
    return ArcadeMiniBoss(
      waveNumber: waveNumber,
      x: x ?? this.x,
      y: y ?? this.y,
      hp: hp ?? this.hp,
      maxHp: maxHp,
      phaseSec: phaseSec ?? this.phaseSec,
      volleyCooldownSec: volleyCooldownSec ?? this.volleyCooldownSec,
      hitFlashSec: hitFlashSec ?? this.hitFlashSec,
    );
  }
}

/// Named wave archetypes for Tide Dash & Parry Arcade.
enum TidepoolWaveArchetype {
  calmTide(
    minWave: 1,
    title: 'Calm Tide',
    subtitle: 'Gentle Pearl Drift',
    waterTopColor: Color(0xFF22110D),
    waterMidColor: Color(0xFF170E0D),
    waterBottomColor: Color(0xFF120907),
    causticTint: Color(0xFFE86F4A),
    badgeAccent: Color(0xFFE86F4A),
  ),
  scallopCurrent(
    minWave: 2,
    title: 'Scallop Current',
    subtitle: 'Golden Shell Stream',
    waterTopColor: Color(0xFF26150E),
    waterMidColor: Color(0xFF1A100D),
    waterBottomColor: Color(0xFF140B08),
    causticTint: Color(0xFFF4A836),
    badgeAccent: Color(0xFFF4A836),
  ),
  urchinReef(
    minWave: 3,
    title: 'Urchin Reef',
    subtitle: 'Spiky Hazard Eddies',
    waterTopColor: Color(0xFF241118),
    waterMidColor: Color(0xFF180C12),
    waterBottomColor: Color(0xFF13090C),
    causticTint: Color(0xFFFB7185),
    badgeAccent: Color(0xFFE58E6B),
  ),
  starlightSurge(
    minWave: 4,
    title: 'Starlight Surge',
    subtitle: 'Bioluminescent Fever Tide',
    waterTopColor: Color(0xFF1D151B),
    waterMidColor: Color(0xFF13131A),
    waterBottomColor: Color(0xFF120B09),
    causticTint: Color(0xFF4EB8B2),
    badgeAccent: Color(0xFF4EB8B2),
  );

  static const int scorePerWave = 120;
  static const int pearlsPerWave = 10;

  final int minWave;
  final String title;
  final String subtitle;
  final Color waterTopColor;
  final Color waterMidColor;
  final Color waterBottomColor;
  final Color causticTint;
  final Color badgeAccent;

  const TidepoolWaveArchetype({
    required this.minWave,
    required this.title,
    required this.subtitle,
    required this.waterTopColor,
    required this.waterMidColor,
    required this.waterBottomColor,
    required this.causticTint,
    required this.badgeAccent,
  });

  static int waveNumberForScore(int catcherScore) =>
      1 + (math.max(0, catcherScore) ~/ scorePerWave);

  /// Drives live wave progression strictly from actual pearls caught so
  /// Fever/Combo score multipliers never teleport waves during a single run.
  static int waveNumberForPearlsCaught(int pearlsCaught) =>
      1 + (math.max(0, pearlsCaught) ~/ pearlsPerWave);

  static TidepoolWaveArchetype forWaveNumber(int waveNumber) =>
      switch (waveNumber) {
        <= 1 => TidepoolWaveArchetype.calmTide,
        2 => TidepoolWaveArchetype.scallopCurrent,
        3 => TidepoolWaveArchetype.urchinReef,
        _ => TidepoolWaveArchetype.starlightSurge,
      };

  String formatBadgeLabel(int waveNumber) => 'Wave $waveNumber · $title';

  FallingOrbKind selectSpawnKind(int spawnId) {
    final int slot = spawnId % 12;
    return switch (this) {
      TidepoolWaveArchetype.calmTide => switch (slot) {
          0 || 6 => FallingOrbKind.moeStar,
          2 => FallingOrbKind.magnetWhirlpool,
          4 => FallingOrbKind.segfaultBomb,
          7 => FallingOrbKind.tidalSlowMo,
          10 => FallingOrbKind.bubbleAegis,
          1 || 5 || 8 => FallingOrbKind.goldenTensor,
          _ => FallingOrbKind.attentionOrb,
        },
      TidepoolWaveArchetype.scallopCurrent => switch (slot) {
          0 || 5 => FallingOrbKind.moeStar,
          2 => FallingOrbKind.magnetWhirlpool,
          3 || 8 => FallingOrbKind.segfaultBomb,
          7 => FallingOrbKind.tidalSlowMo,
          11 => FallingOrbKind.bubbleAegis,
          1 || 4 || 6 || 9 => FallingOrbKind.goldenTensor,
          _ => FallingOrbKind.attentionOrb,
        },
      TidepoolWaveArchetype.urchinReef => switch (slot) {
          0 || 5 => FallingOrbKind.moeStar,
          1 => FallingOrbKind.bubbleAegis,
          2 || 6 || 8 => FallingOrbKind.segfaultBomb,
          3 => FallingOrbKind.tidalSlowMo,
          7 => FallingOrbKind.magnetWhirlpool,
          4 || 10 => FallingOrbKind.goldenTensor,
          _ => FallingOrbKind.attentionOrb,
        },
      TidepoolWaveArchetype.starlightSurge => switch (slot) {
          0 || 3 || 7 => FallingOrbKind.moeStar,
          1 => FallingOrbKind.bubbleAegis,
          2 || 6 || 9 => FallingOrbKind.segfaultBomb,
          4 => FallingOrbKind.magnetWhirlpool,
          5 => FallingOrbKind.tidalSlowMo,
          8 || 11 => FallingOrbKind.goldenTensor,
          _ => FallingOrbKind.attentionOrb,
        },
    };
  }
}

/// Visual burst spawned at a catch, fever activation, parry, dash, or sting point.
@immutable
class CatchBurst {
  final Offset normalizedPos;
  final String label;
  final Color color;
  final double createdAtSec;

  const CatchBurst({
    required this.normalizedPos,
    required this.label,
    required this.color,
    required this.createdAtSec,
  });
}

/// Short word painted above an Arcade Catcher burst.
enum ArcadeCallout {
  fever('FEVER 1.5×'),
  magnet('MAGNET'),
  freeze('FREEZE'),
  shield('SHIELD'),
  blocked('BLOCKED'),
  dashDodge('DASH!'),
  parry('PARRY! +30'),
  shatter('SHATTER! +25'),
  bossHit('CRACK! +40'),
  bossDefeated('KING CRACKED! +150'),
  shieldLost('-1 \u2665'),
  shieldRecovered('+1 \u2665'),
  missed('MISSED');

  const ArcadeCallout(this.text);

  final String text;
}

/// Strongly-typed outcome of a Sonic Claw Parry pulse, sharing identical
/// power-up activation and active Fever multiplier rules with normal catches.
@immutable
class SonicClawParryResult {
  final List<FallingArcadeItem> remainingItems;
  final List<CatchBurst> bursts;
  final List<ParryHomingBolt> homingBolts;
  final int nextId;
  final int rawScoreDelta;
  final int caughtCount;
  final int parryCount;
  final int starfishCaughtCount;
  final int xpDelta;
  final double happinessDelta;
  final bool feverActivated;
  final bool magnetActivated;
  final bool slowMoActivated;
  final bool shieldActivated;

  const SonicClawParryResult({
    required this.remainingItems,
    required this.bursts,
    required this.homingBolts,
    required this.nextId,
    required this.rawScoreDelta,
    required this.caughtCount,
    required this.parryCount,
    required this.starfishCaughtCount,
    required this.xpDelta,
    required this.happinessDelta,
    required this.feverActivated,
    required this.magnetActivated,
    required this.slowMoActivated,
    required this.shieldActivated,
  });

  int get totalCaught => caughtCount + parryCount;
}

/// Strongly-typed horizontal bounds keeping Ferris's sprite, Bubble Aegis,
/// effects, and hitbox centered identically at every arena width.
@immutable
class CatcherHorizontalBounds {
  final double minX;
  final double maxX;

  const CatcherHorizontalBounds({
    required this.minX,
    required this.maxX,
  });
}

/// Results and currency payouts earned upon completing an Arcade run.
@immutable
class ArcadeRunPayout {
  final int finalScore;
  final int finalWave;
  final int shellsAwarded;
  final int sparksAwarded;
  final List<int> newMilestones;

  const ArcadeRunPayout({
    required this.finalScore,
    required this.finalWave,
    required this.shellsAwarded,
    required this.sparksAwarded,
    required this.newMilestones,
  });
}
