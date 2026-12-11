import 'dart:io';
import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_enums.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_pocket_starter_modal.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_simulator.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';

abstract final class _FerrisPacingConstants {
  const _FerrisPacingConstants._();

  // Test groups and names
  static const String groupTitle =
      'L156.G.1: Headless Pacing Playtest & Seed Telemetry';
  static const String testTitlePacingTelemetry =
      'Seeded headless playtest over 20 seeds outputs measured telemetry table';
  static const String testTitleAccountLv30Pacing =
      'Account Lv30 requires meaningful number of runs (>= 25 runs)';
  static const String testTitleGym2StarterLockAndCombat =
      'Untrained Lv5 starter cannot defeat Gym 2 and Gym 2 is locked with 0 badges';
  static const String testTitleArcadeDifficulty180s =
      'Arcade difficulty scales smoothly at 180s without hard clamping at score 408';
  static const String testTitleGateR =
      'Gate R: Builder without building actions fails improvement assertion';

  // Seed configuration
  static const int seedStart = 101;
  static const int seedEnd = 120;
  static const int seedCount = 20;

  // Tide Run limits & parameters
  static const int maxIdleWeeksBounded = 3;
  static const int minGreedyStarsEarned = 1;
  static const int maxSimulationTicks = 600;
  static const double simulationDt = TideRunConstants.defaultSecondsPerTick;

  // Account level 30 thresholds
  static const int targetAccountLevel = 30;
  static const int expectedCumulativeXpLv30 = 23200;
  static const int minRunsToLv30Threshold = 25;

  // Gym 2 parameters
  static const int gym2TrainerIndex = 1;
  static const int gym2ExpectedBaseLevel = 8;
  static const int starterUntrainedLevel = PocketJourneyConstants.starterLevel;
  static const int combatEvolutionStage = 1;
  static const int maxCombatTurns = 50;
  static const double baseAttackScalar = 0.62;
  static const double baseDefenseScalar = 0.28;
  static const double minAttackDamage = 8.0;
  static const double enemyBaseDmgClamp = 24.0;
  static const double enemyOffenseScalar = 0.45;
  static const double enemyDefenseReductionScalar = 0.22;
  static const int minEnemyDamage = 5;
  static const int initialHpLevelMultiplier = 6;
  static const String expectedGym2TrainerName = 'WAUWOBOT & TUX';

  // Arcade pacing parameters
  static const double arcadeElapsedEarlySec = 60.0;
  static const int arcadeScoreEarly = 300;
  static const int arcadeWaveEarly = 4;

  static const double arcadeElapsedMidSec = 120.0;
  static const int arcadeScoreMid = 600;
  static const int arcadeWaveMid = 7;

  static const double arcadeElapsedLateSec = 180.0;
  static const int arcadeScoreLate = 1000;
  static const int arcadeWaveLate = 10;

  static const int arcadeScoreClampBaseline = 408;
  static const int arcadeScoreClampBeyond = 409;
  static const int arcadeScoreHigh = 800;

  // Telemetry table formatting tokens
  static const String tableHeader =
      '| Seed | Idle Weeks | Idle Score | Greedy Weeks | Greedy Score | Greedy Stars |';
  static const String tableDivider =
      '|:----:|:----------:|:----------:|:------------:|:------------:|:------------:|';
  static const String summaryDivider =
      '|------------------------------------------------------------------------------|';

  // Card priorities
  static const int priorityStreams = 100;
  static const int priorityUpgrade = 80;
  static const int priorityCoral = 60;
  static const int priorityPrism = 50;
  static const int priorityFork = 40;
  static const int priorityGeyser = 30;
  static const int priorityGuard = 20;
  static const int priorityMoe = 10;
  static const int priorityDredge = 5;
}

void main() {
  group(_FerrisPacingConstants.groupTitle, () {
    test(_FerrisPacingConstants.testTitlePacingTelemetry, () {
      final idleWeeksList = <int>[];
      final idleScoresList = <int>[];
      final greedyWeeksList = <int>[];
      final greedyScoresList = <int>[];
      final greedyStarsList = <int>[];
      final greedyXpList = <int>[];

      stdout.writeln();
      stdout.writeln(_FerrisPacingConstants.tableHeader);
      stdout.writeln(_FerrisPacingConstants.tableDivider);

      for (int s = _FerrisPacingConstants.seedStart;
          s <= _FerrisPacingConstants.seedEnd;
          s++) {
        // 1. Idle Bot
        final idleOutcome = _simulateIdleBot(seed: s);
        idleWeeksList.add(idleOutcome.weeksSurvived);
        idleScoresList.add(idleOutcome.score);

        // Assert idle bot floods within bounded number of weeks (bounded <= 3 weeks across all 20 seeds)
        expect(
          idleOutcome.weeksSurvived,
          lessThanOrEqualTo(_FerrisPacingConstants.maxIdleWeeksBounded),
        );
        expect(idleOutcome.outcome, equals(TideRunOutcome.flooded));

        // 2. Greedy Builder Bot
        final greedyOutcome = _simulateGreedyBuilderBot(seed: s);
        final greedyResults = TideRunResults.fromRun(
          state: greedyOutcome,
          previousBestScore: 0,
        );

        greedyWeeksList.add(greedyOutcome.weeksSurvived);
        greedyScoresList.add(greedyOutcome.score);
        greedyStarsList.add(greedyResults.starsEarned);
        greedyXpList.add(greedyResults.xpEarned);

        stdout.writeln(
          '| ${s.toString().padRight(4)} '
          '| ${idleOutcome.weeksSurvived.toString().padRight(10)} '
          '| ${idleOutcome.score.toString().padRight(10)} '
          '| ${greedyOutcome.weeksSurvived.toString().padRight(12)} '
          '| ${greedyOutcome.score.toString().padRight(12)} '
          '| ${greedyResults.starsEarned.toString().padRight(12)} |',
        );
      }

      expect(
        idleWeeksList.length,
        equals(_FerrisPacingConstants.seedCount),
      );

      final double meanIdleWeeks =
          idleWeeksList.reduce((a, b) => a + b) / idleWeeksList.length;
      final double meanGreedyWeeks =
          greedyWeeksList.reduce((a, b) => a + b) / greedyWeeksList.length;
      final double meanGreedyScore =
          greedyScoresList.reduce((a, b) => a + b) / greedyScoresList.length;
      final double meanGreedyStars =
          greedyStarsList.reduce((a, b) => a + b) / greedyStarsList.length;
      final double meanGreedyXp =
          greedyXpList.reduce((a, b) => a + b) / greedyXpList.length;
      final double runsToLv30 =
          _FerrisPacingConstants.expectedCumulativeXpLv30 / meanGreedyXp;

      stdout.writeln(_FerrisPacingConstants.summaryDivider);
      stdout.writeln(
        '| Summary: Mean Idle Weeks: ${meanIdleWeeks.toStringAsFixed(2)} | '
        'Mean Greedy Weeks: ${meanGreedyWeeks.toStringAsFixed(2)} | '
        'Mean Greedy Score: ${meanGreedyScore.toStringAsFixed(1)} | '
        'Mean Stars: ${meanGreedyStars.toStringAsFixed(2)} | '
        'Runs to Lv30: ${runsToLv30.toStringAsFixed(1)} |',
      );
      stdout.writeln();

      // Asserts greedy builder survives strictly longer than the idle bot
      expect(meanGreedyWeeks, greaterThan(meanIdleWeeks));
      expect(meanGreedyScore, greaterThan(0));
      expect(
        meanGreedyStars,
        greaterThanOrEqualTo(
          _FerrisPacingConstants.minGreedyStarsEarned.toDouble(),
        ),
      );
      for (final stars in greedyStarsList) {
        expect(
          stars,
          greaterThanOrEqualTo(_FerrisPacingConstants.minGreedyStarsEarned),
        );
      }
    });

    test(_FerrisPacingConstants.testTitleAccountLv30Pacing, () {
      int cumulativeXp = 0;
      for (int lvl = 1;
          lvl < _FerrisPacingConstants.targetAccountLevel;
          lvl++) {
        final int threshold = FerrisGameConstants.baseXpPerLevel +
            (lvl - 1) * FerrisGameConstants.xpGrowthPerLevel;
        cumulativeXp += threshold;
      }

      // Assert cumulative XP to Lv30 equals SSOT 23,200 XP
      expect(
        cumulativeXp,
        equals(_FerrisPacingConstants.expectedCumulativeXpLv30),
      );

      final greedyXpList = <int>[];
      for (int s = _FerrisPacingConstants.seedStart;
          s <= _FerrisPacingConstants.seedEnd;
          s++) {
        final greedyState = _simulateGreedyBuilderBot(seed: s);
        final results = TideRunResults.fromRun(
          state: greedyState,
          previousBestScore: 0,
        );
        greedyXpList.add(results.xpEarned);
      }

      final double meanGreedyXp =
          greedyXpList.reduce((a, b) => a + b) / greedyXpList.length;
      final double runsToLv30 = cumulativeXp / meanGreedyXp;

      // Assert that reaching Lv30 requires a meaningful number of runs (>= 25 runs)
      expect(
        runsToLv30,
        greaterThanOrEqualTo(
          _FerrisPacingConstants.minRunsToLv30Threshold.toDouble(),
        ),
      );
    });

    test(_FerrisPacingConstants.testTitleGym2StarterLockAndCombat, () {
      // 1. Assert Gym 2 is locked when player has 0 badges
      final bool isGym2Unlocked = RivalTrainerSpec.isTrainerUnlocked(
        _FerrisPacingConstants.gym2TrainerIndex,
        const <String>{},
      );
      expect(isGym2Unlocked, isFalse);

      final gym2 =
          RivalTrainerSpec.allTrainers[_FerrisPacingConstants.gym2TrainerIndex];
      expect(gym2.name, equals(_FerrisPacingConstants.expectedGym2TrainerName));
      expect(
        gym2.baseLevel,
        equals(_FerrisPacingConstants.gym2ExpectedBaseLevel),
      );

      // 2. Assert that untrained Lv5 starter across all choices faints against Gym 2's Lv8 roster with eBPF hazard
      for (final starter in PocketJourneyConstants.starters) {
        final combatOutcome = _simulateStarterCombatVsGym2(starter: starter);
        expect(
          combatOutcome.playerWon,
          isFalse,
          reason: '${starter.displayName} at Lv5 should not defeat Gym 2',
        );
        expect(combatOutcome.playerFainted, isTrue);
      }
    });

    test(_FerrisPacingConstants.testTitleArcadeDifficulty180s, () {
      final double scale60 = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: _FerrisPacingConstants.arcadeElapsedEarlySec,
        score: _FerrisPacingConstants.arcadeScoreEarly,
        waveNumber: _FerrisPacingConstants.arcadeWaveEarly,
      );
      final double scale120 = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: _FerrisPacingConstants.arcadeElapsedMidSec,
        score: _FerrisPacingConstants.arcadeScoreMid,
        waveNumber: _FerrisPacingConstants.arcadeWaveMid,
      );
      final double scale180 = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: _FerrisPacingConstants.arcadeElapsedLateSec,
        score: _FerrisPacingConstants.arcadeScoreLate,
        waveNumber: _FerrisPacingConstants.arcadeWaveLate,
      );

      // Assert difficulty scaling strictly rises
      expect(scale180, greaterThan(scale120));
      expect(scale120, greaterThan(scale60));

      // Assert asymptotic scaling without hard clamping at score 408
      final double scaleAt408 = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: _FerrisPacingConstants.arcadeElapsedLateSec,
        score: _FerrisPacingConstants.arcadeScoreClampBaseline,
        waveNumber: _FerrisPacingConstants.arcadeWaveLate,
      );
      final double scaleAt409 = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: _FerrisPacingConstants.arcadeElapsedLateSec,
        score: _FerrisPacingConstants.arcadeScoreClampBeyond,
        waveNumber: _FerrisPacingConstants.arcadeWaveLate,
      );
      final double scaleAt800 = FerrisReefSimulator.calculateSpeedScale(
        elapsedSec: _FerrisPacingConstants.arcadeElapsedLateSec,
        score: _FerrisPacingConstants.arcadeScoreHigh,
        waveNumber: _FerrisPacingConstants.arcadeWaveLate,
      );

      expect(scaleAt409, greaterThan(scaleAt408));
      expect(scaleAt800, greaterThan(scaleAt408));
      expect(
        scale180,
        lessThan(1.0 + FerrisReefSimulator.maxSpeedScaleBoost),
      );
    });

    test(_FerrisPacingConstants.testTitleGateR, () {
      final idleState =
          _simulateIdleBot(seed: _FerrisPacingConstants.seedStart);
      final passiveState = _simulatePassiveBuilderBot(
        seed: _FerrisPacingConstants.seedStart,
      );

      // Without building actions, passive builder produces identical result to idle bot
      expect(passiveState.weeksSurvived, equals(idleState.weeksSurvived));
      expect(passiveState.score, equals(idleState.score));

      // Gate R: asserting improvement over idle bot fails when builder takes no building actions
      final bool hasWeekImprovement =
          passiveState.weeksSurvived > idleState.weeksSurvived;
      final bool hasScoreImprovement = passiveState.score > idleState.score;
      expect(hasWeekImprovement, isFalse);
      expect(hasScoreImprovement, isFalse);
    });
  });
}

TideRunState _simulateIdleBot({required int seed}) {
  TideRunState state = TideRunState.initial(seed: seed);
  for (int t = 0; t < _FerrisPacingConstants.maxSimulationTicks; t++) {
    if (state.outcome == TideRunOutcome.flooded ||
        state.outcome == TideRunOutcome.completed) {
      break;
    }
    state = state.step(dtSeconds: _FerrisPacingConstants.simulationDt);
    if (state.outcome == TideRunOutcome.pausedForDraft) {
      state = state.confirmDraftCard();
    }
  }
  return state;
}

TideRunState _simulatePassiveBuilderBot({required int seed}) {
  TideRunState state = TideRunState.initial(seed: seed);
  for (int t = 0; t < _FerrisPacingConstants.maxSimulationTicks; t++) {
    if (state.outcome == TideRunOutcome.flooded ||
        state.outcome == TideRunOutcome.completed) {
      break;
    }
    state = state.step(dtSeconds: _FerrisPacingConstants.simulationDt);
    if (state.outcome == TideRunOutcome.pausedForDraft) {
      state = state.confirmDraftCard();
    }
  }
  return state;
}

TideRunState _simulateGreedyBuilderBot({required int seed}) {
  TideRunState state = TideRunState.initial(seed: seed);

  for (int t = 0; t < _FerrisPacingConstants.maxSimulationTicks; t++) {
    if (state.outcome == TideRunOutcome.flooded ||
        state.outcome == TideRunOutcome.completed) {
      break;
    }
    state = state.step(dtSeconds: _FerrisPacingConstants.simulationDt);
    if (state.outcome == TideRunOutcome.pausedForDraft) {
      state = _handleGreedyDraft(state);
      state = _applyGreedyUpgrades(state);
      state = _connectGreedyHarvesters(state);
    }
  }
  return state;
}

TideRunState _handleGreedyDraft(TideRunState state) {
  if (state.currentDraftOptions.isEmpty) return state;

  int bestIdx = 0;
  int bestPriority = -1;

  for (int i = 0; i < state.currentDraftOptions.length; i++) {
    final opt = state.currentDraftOptions[i];
    final int prio = _draftPriority(opt);
    if (prio > bestPriority) {
      bestPriority = prio;
      bestIdx = i;
    }
  }

  return state.selectDraftCard(bestIdx).confirmDraftCard();
}

int _draftPriority(DraftCardKind kind) => switch (kind) {
      DraftCardKind.streams => _FerrisPacingConstants.priorityStreams,
      DraftCardKind.upgrade => _FerrisPacingConstants.priorityUpgrade,
      DraftCardKind.coral => _FerrisPacingConstants.priorityCoral,
      DraftCardKind.prism => _FerrisPacingConstants.priorityPrism,
      DraftCardKind.fork => _FerrisPacingConstants.priorityFork,
      DraftCardKind.geyser => _FerrisPacingConstants.priorityGeyser,
      DraftCardKind.guard => _FerrisPacingConstants.priorityGuard,
      DraftCardKind.moe => _FerrisPacingConstants.priorityMoe,
      DraftCardKind.dredge => _FerrisPacingConstants.priorityDredge,
    };

TideRunState _applyGreedyUpgrades(TideRunState state) {
  TideRunState current = state;
  while (current.canPlaceCard(DraftCardKind.upgrade)) {
    String? worstKey;
    int maxQueue = -1;
    for (final entry in current.stationQueues.entries) {
      if (entry.value.queueCount > maxQueue) {
        maxQueue = entry.value.queueCount;
        worstKey = entry.key;
      }
    }
    if (worstKey == null) break;
    final q = current.stationQueues[worstKey]!;
    final upgraded = current.upgradeStation(q.col, q.row);
    if (upgraded == null) break;
    current = upgraded;
  }
  return current;
}

TideRunState _connectGreedyHarvesters(TideRunState state) {
  TideRunState current = state;

  for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
    for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
      if (current.grid[r][c].kind != ReefNodeKind.harvester) continue;

      final dir = current.grid[r][c].direction;
      final int exitCol = c + dir.dx;
      final int exitRow = r + dir.dy;

      if (exitCol < 0 ||
          exitCol >= FerrisGameConstants.gridCols ||
          exitRow < 0 ||
          exitRow >= FerrisGameConstants.gridRows) {
        continue;
      }

      if (_leadsToCove(current, exitCol, exitRow)) continue;

      final path = _findPathToCoveOrStream(current, exitCol, exitRow);
      if (path == null || path.isEmpty) continue;

      for (int i = 0; i < path.length - 1; i++) {
        final from = path[i];
        if (current.grid[from.y][from.x].kind == ReefNodeKind.conveyor &&
            _leadsToCove(current, from.x, from.y)) {
          continue;
        }
        if (current.availableStreams <= 0) break;
        final to = path[i + 1];
        final stepDir = _directionBetween(from, to);
        final placed = current.placeStream(from.x, from.y, stepDir);
        if (placed != null) {
          current = placed;
        }
      }
    }
  }

  return current;
}

bool _leadsToCove(TideRunState state, int startCol, int startRow) {
  int currC = startCol;
  int currR = startRow;
  final visited = <String>{};

  while (currC >= 0 &&
      currC < FerrisGameConstants.gridCols &&
      currR >= 0 &&
      currR < FerrisGameConstants.gridRows) {
    if (currC == FerrisGameConstants.coreNestCol &&
        currR == FerrisGameConstants.coreNestRow) {
      return true;
    }
    final tile = state.grid[currR][currC];
    if (tile.kind == ReefNodeKind.coreNest) return true;
    if (tile.kind != ReefNodeKind.conveyor &&
        tile.kind != ReefNodeKind.quantizer &&
        tile.kind != ReefNodeKind.splitter &&
        tile.kind != ReefNodeKind.prism) {
      return false;
    }

    final key = '$currC,$currR';
    if (visited.contains(key)) return false;
    visited.add(key);

    currC += tile.direction.dx;
    currR += tile.direction.dy;
  }

  return false;
}

List<math.Point<int>>? _findPathToCoveOrStream(
  TideRunState state,
  int startCol,
  int startRow,
) {
  final start = math.Point<int>(startCol, startRow);
  final queue = <List<math.Point<int>>>[
    [start]
  ];
  final visited = <math.Point<int>>{start};

  while (queue.isNotEmpty) {
    final currentPath = queue.removeAt(0);
    final curr = currentPath.last;

    if (curr.x == FerrisGameConstants.coreNestCol &&
        curr.y == FerrisGameConstants.coreNestRow) {
      return currentPath;
    }

    if (_leadsToCove(state, curr.x, curr.y)) {
      return currentPath;
    }

    for (final next in <math.Point<int>>[
      math.Point<int>(curr.x + 1, curr.y),
      math.Point<int>(curr.x - 1, curr.y),
      math.Point<int>(curr.x, curr.y + 1),
      math.Point<int>(curr.x, curr.y - 1),
    ]) {
      if (next.x < 0 ||
          next.x >= FerrisGameConstants.gridCols ||
          next.y < 0 ||
          next.y >= FerrisGameConstants.gridRows) {
        continue;
      }
      if (state.mapLayout.isRock(next.x, next.y)) continue;
      if (state.grid[next.y][next.x].kind == ReefNodeKind.harvester) continue;
      if (state.grid[next.y][next.x].kind == ReefNodeKind.conveyor &&
          !_leadsToCove(state, next.x, next.y)) {
        continue;
      }
      if (visited.contains(next)) continue;

      visited.add(next);
      queue.add([...currentPath, next]);
    }
  }

  return null;
}

GridDirection _directionBetween(math.Point<int> from, math.Point<int> to) {
  final dx = to.x - from.x;
  final dy = to.y - from.y;
  if (dx > 0) return GridDirection.east;
  if (dx < 0) return GridDirection.west;
  if (dy > 0) return GridDirection.south;
  return GridDirection.north;
}

({bool playerWon, bool playerFainted}) _simulateStarterCombatVsGym2({
  required MultiverseFerrisId starter,
}) {
  PocketBattleStateRegistry.reset();

  const int playerLv = _FerrisPacingConstants.starterUntrainedLevel;
  const int stage = _FerrisPacingConstants.combatEvolutionStage;
  int playerHp = starter.baseHp +
      playerLv * _FerrisPacingConstants.initialHpLevelMultiplier;

  final gym2 =
      RivalTrainerSpec.allTrainers[_FerrisPacingConstants.gym2TrainerIndex];
  final int enemyLv = gym2.baseLevel;

  int currentEnemyIdx = 0;
  MultiverseFerrisId enemySpecies = gym2.roster[currentEnemyIdx];
  int enemyHp = enemySpecies.baseHp +
      enemyLv * _FerrisPacingConstants.initialHpLevelMultiplier;

  for (int turn = 0; turn < _FerrisPacingConstants.maxCombatTurns; turn++) {
    if (playerHp <= 0) {
      return (playerWon: false, playerFainted: true);
    }
    if (enemyHp <= 0) {
      currentEnemyIdx++;
      if (currentEnemyIdx >= gym2.roster.length) {
        return (playerWon: true, playerFainted: false);
      }
      enemySpecies = gym2.roster[currentEnemyIdx];
      enemyHp = enemySpecies.baseHp +
          enemyLv * _FerrisPacingConstants.initialHpLevelMultiplier;

      // Apply eBPF entry hazard if active
      if (PocketBattleStateRegistry.playerTracepointHazard) {
        final int hazardDmg = math.max(
          1,
          (playerHp * PocketBattleStateRegistry.tracepointDamageFraction)
              .round(),
        );
        playerHp = math.max(0, playerHp - hazardDmg);
        if (playerHp <= 0) {
          return (playerWon: false, playerFainted: true);
        }
      }
    }

    // 1. Select player's highest damaging move against enemy
    int maxPlayerDmg = -1;
    for (final move in starter.moves) {
      if (move.category == MoveCategory.support) continue;
      final double typeMult = move.type.effectivenessAgainst(enemySpecies.type);
      final double stabMult = move.type == starter.type ? 1.25 : 1.0;
      final bool isSpecial = move.category == MoveCategory.special;
      final int offense = isSpecial
          ? starter.spcAt(playerLv, stage)
          : starter.atkAt(playerLv, stage);
      final int defStat = isSpecial
          ? enemySpecies.spcAt(enemyLv, stage)
          : enemySpecies.defAt(enemyLv, stage);
      final int rawDmg = math.max(
        _FerrisPacingConstants.minAttackDamage.round(),
        (((move.power + offense * _FerrisPacingConstants.baseAttackScalar) *
                    stabMult *
                    typeMult) -
                (defStat * _FerrisPacingConstants.baseDefenseScalar))
            .round(),
      );
      if (rawDmg > maxPlayerDmg) {
        maxPlayerDmg = rawDmg;
      }
    }

    // 2. Select enemy's best move against player
    MultiverseMove enemyMove = enemySpecies.moves.first;
    int maxEnemyDmg = -1;
    for (final move in enemySpecies.moves) {
      final double typeMult = move.type.effectivenessAgainst(starter.type);
      final bool isSpecial = move.category == MoveCategory.special;
      final int offense = isSpecial
          ? enemySpecies.spcAt(enemyLv, stage)
          : enemySpecies.atkAt(enemyLv, stage);
      final int defStat = isSpecial
          ? starter.spcAt(playerLv, stage)
          : starter.defAt(playerLv, stage);
      final int rawDmg = (((math.max(
                        _FerrisPacingConstants.enemyBaseDmgClamp,
                        move.power.toDouble(),
                      ) +
                      offense * _FerrisPacingConstants.enemyOffenseScalar) *
                  typeMult) -
              (defStat * _FerrisPacingConstants.enemyDefenseReductionScalar))
          .round();
      if (rawDmg > maxEnemyDmg) {
        maxEnemyDmg = rawDmg;
        enemyMove = move;
      }
    }

    // 3. Turn order by Speed
    final bool playerFirst =
        starter.spdAt(playerLv, stage) >= enemySpecies.spdAt(enemyLv, stage);

    if (playerFirst) {
      enemyHp = math.max(0, enemyHp - maxPlayerDmg);
      if (enemyHp > 0) {
        if (enemyMove.setsTracepoint) {
          PocketBattleStateRegistry.playerTracepointHazard = true;
        }
        playerHp = math.max(
          0,
          playerHp -
              math.max(
                _FerrisPacingConstants.minEnemyDamage,
                maxEnemyDmg,
              ),
        );
      }
    } else {
      if (enemyMove.setsTracepoint) {
        PocketBattleStateRegistry.playerTracepointHazard = true;
      }
      playerHp = math.max(
        0,
        playerHp -
            math.max(
              _FerrisPacingConstants.minEnemyDamage,
              maxEnemyDmg,
            ),
      );
      if (playerHp > 0) {
        enemyHp = math.max(0, enemyHp - maxPlayerDmg);
      }
    }
  }

  return (playerWon: false, playerFainted: playerHp <= 0);
}
