import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_foundry_controls_bar.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';

void main() {
  group('ReefFoundryControlsBar Submodules Unit Tests', () {
    const FerrisGameThemePalette darkPalette = FerrisGameThemePalette.dark;

    test(
        'dockItemShortTitle and dockItemPlayfulRole return clean Ocean Reef labels with zero trademarks',
        () {
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.harvester),
          equals('Clam'));
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.conveyor),
          equals('Current'));
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.quantizer),
          equals('Coral'));
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.splitter),
          equals('Eddy'));
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.turret),
          equals('Anemone'));
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.capacitor),
          equals('Geyser'));
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.prism),
          equals('Prism'));
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.moeRouter),
          equals('Tide Gate'));
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.empty),
          equals('Clear'));
      expect(ReefFoundryControlsBar.dockItemShortTitle(ReefNodeKind.coreNest),
          equals('Ferris Cove'));

      expect(ReefFoundryControlsBar.dockItemPlayfulRole(ReefNodeKind.harvester),
          equals('Spawn'));
      expect(ReefFoundryControlsBar.dockItemPlayfulRole(ReefNodeKind.conveyor),
          equals('Flow'));
      expect(ReefFoundryControlsBar.dockItemPlayfulRole(ReefNodeKind.splitter),
          equals('Split'));
      expect(ReefFoundryControlsBar.dockItemPlayfulRole(ReefNodeKind.turret),
          equals('3×3'));
      expect(ReefFoundryControlsBar.dockItemPlayfulRole(ReefNodeKind.capacitor),
          equals('2× Area'));

      for (final ReefNodeKind kind in ReefNodeKind.values) {
        final String exp =
            ReefFoundryControlsBar.dockItemPlayfulExplanation(kind);
        expect(exp, isNot(contains('SimCity')));
        expect(exp, isNot(contains('Mini Metro')));
        expect(exp, isNot(contains('Grand Central')));
        expect(exp, isNot(contains('MoE')));
      }
      expect(
        ReefFoundryControlsBar.dockItemPlayfulExplanation(ReefNodeKind.turret),
        contains('+${FerrisGameConstants.turretZapBonusSparks} Sparks'),
      );
    });

    test('MiniMetroDockGlyphPainter shouldRepaint depends on node kind', () {
      const p1 = MiniMetroDockGlyphPainter(kind: ReefNodeKind.quantizer);
      const p2 = MiniMetroDockGlyphPainter(kind: ReefNodeKind.quantizer);
      const p3 = MiniMetroDockGlyphPainter(kind: ReefNodeKind.prism);

      expect(p1.shouldRepaint(p2), isFalse);
      expect(p1.shouldRepaint(p3), isTrue);
    });

    testWidgets('ReefTideRunHeaderPill renders idle summary layout cleanly',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: Column(
              children: <Widget>[
                ReefTideRunHeaderPill(
                  week: 1,
                  score: 0,
                  budget: 12,
                  palette: darkPalette,
                  isNarrow: false,
                  isIdleSummary: true,
                  sparksPerMin: 18,
                ),
                ReefTideRunHeaderPill(
                  week: 1,
                  score: 0,
                  budget: 12,
                  palette: darkPalette,
                  isNarrow: true,
                  isIdleSummary: true,
                  sparksPerMin: 18,
                ),
              ],
            ),
          ),
        ),
      );

      expect(find.text('+18/m'), findsNWidgets(2));
      expect(find.text(' · Tide Run'), findsOneWidget);
      expect(find.text(' · Tide'), findsOneWidget);
    });

    testWidgets('ReefTideRunHeaderPill renders week, score, and budget',
        (WidgetTester tester) async {
      await tester.pumpWidget(
        const MaterialApp(
          home: Scaffold(
            body: Column(
              children: <Widget>[
                ReefTideRunHeaderPill(
                  week: 3,
                  score: 340,
                  budget: 45,
                  palette: darkPalette,
                  isNarrow: false,
                ),
                ReefTideRunHeaderPill(
                  week: 3,
                  score: 340,
                  budget: 45,
                  palette: darkPalette,
                  isNarrow: true,
                ),
              ],
            ),
          ),
        ),
      );

      expect(find.text('W3 · '), findsNWidgets(2));
      expect(find.text(' 340 · '), findsNWidgets(2));
      expect(find.text(' 45'), findsNWidgets(2));
      expect(find.byType(FerrisSvgIcon), findsWidgets);
    });

    testWidgets(
        'InlineStationInspector renders CoreNest, Unlinked, and Synergies',
        (WidgetTester tester) async {
      final List<ReefTile> grid = List<ReefTile>.generate(
        FerrisGameConstants.gridRows * FerrisGameConstants.gridCols,
        (int i) => ReefTile(
          col: i % FerrisGameConstants.gridCols,
          row: i ~/ FerrisGameConstants.gridCols,
          kind: ReefNodeKind.empty,
          direction: GridDirection.east,
          level: 1,
        ),
      );

      // Tile 0: CoreNest
      const ReefTile coreTile = ReefTile(
        col: 0,
        row: 0,
        kind: ReefNodeKind.coreNest,
        direction: GridDirection.east,
        level: 1,
      );

      // Tile 1: Harvester pointing East to empty tile
      const ReefTile unlinkedHarvester = ReefTile(
        col: 1,
        row: 0,
        kind: ReefNodeKind.harvester,
        direction: GridDirection.east,
        level: 2,
      );

      // Tile 2: Harvester pointing East to Quantizer (Synergy)
      const ReefTile connectedHarvester = ReefTile(
        col: 2,
        row: 0,
        kind: ReefNodeKind.harvester,
        direction: GridDirection.east,
        level: 1,
      );
      // Place quantizer at (3, 0)
      grid[0 * FerrisGameConstants.gridCols + 3] = const ReefTile(
        col: 3,
        row: 0,
        kind: ReefNodeKind.quantizer,
        direction: GridDirection.east,
        level: 1,
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Column(
              children: <Widget>[
                const InlineStationInspector(
                  tile: coreTile,
                  gridTiles: <ReefTile>[],
                  palette: darkPalette,
                ),
                InlineStationInspector(
                  tile: unlinkedHarvester,
                  gridTiles: grid,
                  palette: darkPalette,
                ),
                InlineStationInspector(
                  tile: connectedHarvester,
                  gridTiles: grid,
                  palette: darkPalette,
                ),
                InlineStationInspector(
                  tile: unlinkedHarvester,
                  gridTiles: grid,
                  palette: darkPalette,
                  tideQueue: const StationQueueState(
                    col: 1,
                    row: 0,
                    queueCount: 5,
                    level: 1,
                    overflowSeconds: 6.0,
                  ),
                ),
              ],
            ),
          ),
        ),
      );

      expect(
        find.text('Ferris Cove · Collects pearls for Shells, Sparks & XP'),
        findsOneWidget,
      );
      expect(
        find.text('Clam Lv.2 (+1) · Unlinked · Drag to connect'),
        findsOneWidget,
      );
      expect(
        find.text(
          'Clam Lv.1 (+1) · Synergy: Clam + Coral: Reef Bloom (×3.5 Value)',
        ),
        findsOneWidget,
      );
      expect(
        find.text('Clam +1 · Queue 5/4 · Flood in 9.0s!'),
        findsOneWidget,
      );
    });

    testWidgets('CircularControlBadge handles tap callbacks and active styling',
        (WidgetTester tester) async {
      bool tapped = false;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: CircularControlBadge(
              buttonKey: const Key('sound_toggle_badge'),
              icon: Icons.volume_up_rounded,
              label: 'Audio ON',
              accentColor: Colors.tealAccent,
              isActive: true,
              palette: darkPalette,
              onTap: () {
                tapped = true;
              },
            ),
          ),
        ),
      );

      expect(find.text('Audio ON'), findsOneWidget);
      expect(find.byIcon(Icons.volume_up_rounded), findsOneWidget);

      await tester.tap(find.byKey(const Key('sound_toggle_badge')));
      await tester.pump();

      expect(tapped, isTrue);
    });
  });
}
