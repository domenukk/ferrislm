import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_blueprints.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_reef_production_calculator.dart';

void main() {
  group('FerrisReefProductionCalculator Unit Tests', () {
    List<ReefTile> createEmptyGrid() {
      final List<ReefTile> grid = <ReefTile>[];
      for (int r = 0; r < FerrisGameConstants.gridRows; r++) {
        for (int c = 0; c < FerrisGameConstants.gridCols; c++) {
          grid.add(
            ReefTile(
              col: c,
              row: r,
              kind: ReefNodeKind.empty,
              direction: GridDirection.east,
              level: 1,
            ),
          );
        }
      }
      return grid;
    }

    void setTile(
      List<ReefTile> grid,
      int c,
      int r, {
      required ReefNodeKind kind,
      GridDirection direction = GridDirection.east,
      int level = 1,
    }) {
      grid[r * FerrisGameConstants.gridCols + c] = ReefTile(
        col: c,
        row: r,
        kind: kind,
        direction: direction,
        level: level,
      );
    }

    test('isPoweredBySurge detects adjacent and co-located capacitor tiles',
        () {
      final List<ReefTile> grid = createEmptyGrid();
      // Initially, no surge power anywhere
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(grid, 2, 2), isFalse);

      // Place capacitor at (2, 2)
      setTile(grid, 2, 2, kind: ReefNodeKind.capacitor);
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(grid, 2, 2), isTrue);

      // Orthogonal neighbors should be powered
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(grid, 2, 1), isTrue);
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(grid, 2, 3), isTrue);
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(grid, 1, 2), isTrue);
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(grid, 3, 2), isTrue);

      // Diagonal neighbors should NOT be powered
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(grid, 1, 1), isFalse);
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(grid, 3, 3), isFalse);

      // Boundary test at top-left (0, 0)
      final List<ReefTile> cornerGrid = createEmptyGrid();
      setTile(cornerGrid, 0, 0, kind: ReefNodeKind.capacitor);
      expect(FerrisReefProductionCalculator.isPoweredBySurge(cornerGrid, 0, 0),
          isTrue);
      expect(FerrisReefProductionCalculator.isPoweredBySurge(cornerGrid, 1, 0),
          isTrue);
      expect(FerrisReefProductionCalculator.isPoweredBySurge(cornerGrid, 0, 1),
          isTrue);
      expect(FerrisReefProductionCalculator.isPoweredBySurge(cornerGrid, 1, 1),
          isFalse);
    });

    test('hasIndustrialDistrict detects adjacent identical node types', () {
      final List<ReefTile> grid = createEmptyGrid();
      setTile(grid, 2, 1, kind: ReefNodeKind.quantizer);
      expect(
        FerrisReefProductionCalculator.hasIndustrialDistrict(
          grid,
          2,
          1,
          ReefNodeKind.quantizer,
        ),
        isFalse,
      );

      // Place another quantizer to the right (3, 1)
      setTile(grid, 3, 1, kind: ReefNodeKind.quantizer);
      expect(
        FerrisReefProductionCalculator.hasIndustrialDistrict(
          grid,
          2,
          1,
          ReefNodeKind.quantizer,
        ),
        isTrue,
      );
      expect(
        FerrisReefProductionCalculator.hasIndustrialDistrict(
          grid,
          3,
          1,
          ReefNodeKind.quantizer,
        ),
        isTrue,
      );

      // Check different kind returns false
      expect(
        FerrisReefProductionCalculator.hasIndustrialDistrict(
          grid,
          2,
          1,
          ReefNodeKind.prism,
        ),
        isFalse,
      );
    });

    test(
        'resolveSecondaryBranchDirection resolves orthogonal output candidates',
        () {
      final List<ReefTile> grid = createEmptyGrid();
      // Place splitter at (1, 1) facing East
      setTile(grid, 1, 1,
          kind: ReefNodeKind.splitter, direction: GridDirection.east);

      // No adjacent populated tiles => null
      expect(
        FerrisReefProductionCalculator.resolveSecondaryBranchDirection(
          grid,
          1,
          1,
          GridDirection.east,
        ),
        isNull,
      );

      // Place a conveyor to the South (1, 2) (clockwise candidate)
      setTile(grid, 1, 2,
          kind: ReefNodeKind.conveyor, direction: GridDirection.east);
      expect(
        FerrisReefProductionCalculator.resolveSecondaryBranchDirection(
          grid,
          1,
          1,
          GridDirection.east,
        ),
        equals(GridDirection.south),
      );

      // Place an empty tile at (1, 2) and conveyor to North (1, 0) (counter-clockwise candidate)
      setTile(grid, 1, 2, kind: ReefNodeKind.empty);
      setTile(grid, 1, 0,
          kind: ReefNodeKind.conveyor, direction: GridDirection.east);
      expect(
        FerrisReefProductionCalculator.resolveSecondaryBranchDirection(
          grid,
          1,
          1,
          GridDirection.east,
        ),
        equals(GridDirection.north),
      );

      // Harvester is not a valid output destination
      setTile(grid, 1, 0,
          kind: ReefNodeKind.harvester, direction: GridDirection.east);
      expect(
        FerrisReefProductionCalculator.resolveSecondaryBranchDirection(
          grid,
          1,
          1,
          GridDirection.east,
        ),
        isNull,
      );
    });

    test('computePearlsPerMinute calculates rates for blueprint presets', () {
      final List<ReefTile> starterGrid =
          FerrisReefBlueprints.buildBlueprintGrid(
              FoundryBlueprintPreset.starterPipeline);
      final rates =
          FerrisReefProductionCalculator.computePearlsPerMinute(starterGrid);

      expect(rates.pearlsPerMinute, greaterThan(12.0));
      expect(rates.sparksPerMinute, greaterThanOrEqualTo(1.0));
      expect(rates.xpPerMinute, greaterThan(8.0));
      expect(rates.connectedRoutes, greaterThan(0));
    });

    test(
        'computePearlsPerMinute scales with mood multiplier and detects surge power',
        () {
      final List<ReefTile> starterGrid =
          FerrisReefBlueprints.buildBlueprintGrid(
              FoundryBlueprintPreset.starterPipeline);

      final normalRates = FerrisReefProductionCalculator.computePearlsPerMinute(
        starterGrid,
        moodMultiplier: 1.0,
      );

      final ecstaticRates =
          FerrisReefProductionCalculator.computePearlsPerMinute(
        starterGrid,
        moodMultiplier: 2.0,
      );

      expect(ecstaticRates.pearlsPerMinute,
          greaterThan(normalRates.pearlsPerMinute));

      // Test surge power detection on an isolated harvester
      final List<ReefTile> isolatedGrid = createEmptyGrid();
      setTile(isolatedGrid, 1, 1,
          kind: ReefNodeKind.harvester, direction: GridDirection.east);
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(isolatedGrid, 1, 1),
          isFalse);

      setTile(isolatedGrid, 2, 1,
          kind: ReefNodeKind.capacitor, direction: GridDirection.east);
      expect(
          FerrisReefProductionCalculator.isPoweredBySurge(isolatedGrid, 1, 1),
          isTrue);
    });

    test(
        'computePearlsPerMinute applies congestion penalty when nodes are congested',
        () {
      final List<ReefTile> starterGrid =
          FerrisReefBlueprints.buildBlueprintGrid(
              FoundryBlueprintPreset.starterPipeline);

      final unconstrainedRates =
          FerrisReefProductionCalculator.computePearlsPerMinute(starterGrid);

      // Create heavy simulated packets concentrated on active starter Coral tile (4, 0)
      final List<PacketEntity> congestedPackets = List<PacketEntity>.generate(
        15,
        (int i) => PacketEntity(
          id: i,
          col: 4,
          row: 0,
          progress: 0.5,
          valueMultiplier: 1.0,
        ),
      );

      final congestedRates =
          FerrisReefProductionCalculator.computePearlsPerMinute(
        starterGrid,
        packets: congestedPackets,
      );

      expect(
        congestedRates.pearlsPerMinute,
        lessThan(unconstrainedRates.pearlsPerMinute),
      );
    });

    test(
        'Gate R: Board-edge dead ends and closed infinite loops yield 0/min and are flagged as disconnected',
        () {
      // 1. Border-dropping Clam at (5, 2) pointing East off grid edge
      final List<ReefTile> edgeGrid = createEmptyGrid();
      setTile(
        edgeGrid,
        FerrisGameConstants.coreNestCol,
        FerrisGameConstants.coreNestRow,
        kind: ReefNodeKind.coreNest,
      );
      setTile(edgeGrid, 5, 2,
          kind: ReefNodeKind.harvester, direction: GridDirection.east);

      final edgeRates =
          FerrisReefProductionCalculator.computePearlsPerMinute(edgeGrid);
      expect(edgeRates.connectedRoutes, equals(0));
      expect(edgeRates.pearlsPerMinute, equals(0.0));
      expect(edgeRates.sparksPerMinute, equals(0.0));
      expect(
        FerrisReefProductionCalculator.findDisconnectedOrLoopingTiles(edgeGrid),
        contains(2 * FerrisGameConstants.gridCols + 5),
      );

      // 2. Closed 4-tile infinite loop: (0,1) -> (1,1) -> (1,2) -> (0,2) -> (0,1)
      final List<ReefTile> loopGrid = createEmptyGrid();
      setTile(
        loopGrid,
        FerrisGameConstants.coreNestCol,
        FerrisGameConstants.coreNestRow,
        kind: ReefNodeKind.coreNest,
      );
      setTile(loopGrid, 0, 1,
          kind: ReefNodeKind.harvester, direction: GridDirection.east);
      setTile(loopGrid, 1, 1,
          kind: ReefNodeKind.quantizer, direction: GridDirection.south);
      setTile(loopGrid, 1, 2,
          kind: ReefNodeKind.conveyor, direction: GridDirection.west);
      setTile(loopGrid, 0, 2,
          kind: ReefNodeKind.conveyor, direction: GridDirection.north);

      final loopRates =
          FerrisReefProductionCalculator.computePearlsPerMinute(loopGrid);
      expect(loopRates.connectedRoutes, equals(0));
      expect(loopRates.pearlsPerMinute, equals(0.0));
      final Set<int> loopDisconnected =
          FerrisReefProductionCalculator.findDisconnectedOrLoopingTiles(
        loopGrid,
      );
      expect(loopDisconnected, contains(1 * FerrisGameConstants.gridCols + 0));
      expect(loopDisconnected, contains(1 * FerrisGameConstants.gridCols + 1));
    });

    test(
        'findStarterOnboardingGap locates the 1-tile starter gap and clears once bridged',
        () {
      final List<ReefTile> starterGrid =
          FerrisReefBlueprints.buildBlueprintGrid(
        FoundryBlueprintPreset.starterPipeline,
      );
      final gap =
          FerrisReefProductionCalculator.findStarterOnboardingGap(starterGrid);
      expect(gap, isNotNull);
      expect(gap!.fromCol, equals(2));
      expect(gap.fromRow, equals(1));
      expect(gap.toCol, equals(4));
      expect(gap.toRow, equals(1));

      // Bridge (3, 1) with a Current pointing East into (4, 1)
      final List<ReefTile> bridged = List<ReefTile>.from(starterGrid);
      setTile(bridged, 3, 1,
          kind: ReefNodeKind.conveyor, direction: GridDirection.east);
      expect(
        FerrisReefProductionCalculator.findStarterOnboardingGap(bridged),
        isNull,
      );
    });

    test(
        'computeConstructedPassiveYield scales accurately across wall-clock durations',
        () {
      final List<ReefTile> quantizerGrid =
          FerrisReefBlueprints.buildBlueprintGrid(
              FoundryBlueprintPreset.quantizerLoop);

      // Less than tick interval (e.g. 100ms) returns 0
      final zeroYield =
          FerrisReefProductionCalculator.computeConstructedPassiveYield(
        quantizerGrid,
        elapsed: const Duration(milliseconds: 100),
      );
      expect(zeroYield.earnedPearls, equals(0));
      expect(zeroYield.earnedSparks, equals(0));
      expect(zeroYield.earnedXp, equals(0));

      // 10 minutes elapsed
      final tenMinYield =
          FerrisReefProductionCalculator.computeConstructedPassiveYield(
        quantizerGrid,
        elapsed: const Duration(minutes: 10),
      );
      expect(tenMinYield.earnedPearls, greaterThan(0));
      expect(tenMinYield.equivalentTicks, greaterThan(500));
      expect(tenMinYield.refinedPacketsCount, greaterThan(0));

      // 1 hour vs 10 minutes (~6x)
      final oneHourYield =
          FerrisReefProductionCalculator.computeConstructedPassiveYield(
        quantizerGrid,
        elapsed: const Duration(hours: 1),
      );
      expect(
          oneHourYield.earnedPearls, greaterThan(tenMinYield.earnedPearls * 5));

      // 8 hour cap: 12 hours must yield the exact same as 8 hours
      final eightHourYield =
          FerrisReefProductionCalculator.computeConstructedPassiveYield(
        quantizerGrid,
        elapsed: const Duration(hours: 8),
      );
      final twelveHourYield =
          FerrisReefProductionCalculator.computeConstructedPassiveYield(
        quantizerGrid,
        elapsed: const Duration(hours: 12),
      );

      expect(twelveHourYield.earnedPearls, equals(eightHourYield.earnedPearls));
      expect(twelveHourYield.earnedSparks, equals(eightHourYield.earnedSparks));
      expect(twelveHourYield.earnedXp, equals(eightHourYield.earnedXp));
      expect(twelveHourYield.equivalentTicks,
          equals(eightHourYield.equivalentTicks));
    });

    test(
        'computeConstructedPassiveYield executes under 5 milliseconds (zero CPU)',
        () {
      final List<ReefTile> grid = FerrisReefBlueprints.buildBlueprintGrid(
          FoundryBlueprintPreset.moeTurretFortress);

      final Stopwatch stopwatch = Stopwatch()..start();
      for (int i = 0; i < 100; i++) {
        FerrisReefProductionCalculator.computeConstructedPassiveYield(
          grid,
          elapsed: const Duration(hours: 4),
          moodMultiplier: 1.2,
        );
      }
      stopwatch.stop();

      // 100 evaluations should easily take < 50ms (average < 0.5ms each)
      expect(stopwatch.elapsedMilliseconds, lessThan(50));
    });
  });
}
