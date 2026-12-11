import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/chat/models/message_stats.dart';
import 'package:ferrislm_app/src/features/chat/presentation/stats_popover.dart';
import 'package:ferrislm_app/src/features/nerd_stats/presentation/turn_nerd_stats_modal.dart';
import 'package:ferrislm_app/src/features/nerd_stats/presentation/turn_stats_formatting.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/expert_activation_heatmap.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/layer_timings_breakdown.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/unreported_metric.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

/// A backend-reported 2 layers × 3 experts routing matrix (3 of 6 pairs routed).
const List<List<int>> kReportedHeatmap = <List<int>>[
  <int>[3, 0, 1],
  <int>[0, 2, 0],
];

const List<LayerTimingBreakdownModel> kReportedTimings =
    <LayerTimingBreakdownModel>[
  LayerTimingBreakdownModel(
    layerIdx: 0,
    attentionUs: 400,
    moeRoutingUs: 80,
    moeDispatchUs: 900,
    repairIoUs: 0,
  ),
  LayerTimingBreakdownModel(
    layerIdx: 1,
    attentionUs: 410,
    moeRoutingUs: 85,
    moeDispatchUs: 950,
    repairIoUs: 210,
  ),
];

const MessageStats kFullyReportedStats = MessageStats(
  tokensPerSecond: 42.6,
  totalDuration: Duration(milliseconds: 1450),
  ttftMs: 92.0,
  promptTokens: 164,
  completionTokens: 62,
  totalTokens: 226,
  modelId: 'edge0-8b',
  weightsFormat: 'Q4_K_M affine group=64 (SafeTensors)',
  peakRssBytes: 1181116006,
  peakVramBytes: 419430400,
  expertsLoadedFromDiskCount: 4,
  bytesStreamedFromDisk: 29360128,
  expertActivationHeatmap: kReportedHeatmap,
  layerTimings: kReportedTimings,
);

/// Stats as produced when the backend reports only what the wire carries
/// today: throughput/tokens, but no model id, weights format, heatmap or
/// layer timings.
const MessageStats kWireOnlyStats = MessageStats(
  tokensPerSecond: 32.5,
  totalDuration: Duration(milliseconds: 1500),
  ttftMs: 120.0,
  promptTokens: 40,
  completionTokens: 50,
  totalTokens: 90,
);

/// Enlarges the test viewport so lazily built list children are all laid out.
void useTallViewport(WidgetTester tester) {
  tester.view.physicalSize = const Size(1200, 2600);
  tester.view.devicePixelRatio = 1.0;
  addTearDown(() {
    tester.view.resetPhysicalSize();
    tester.view.resetDevicePixelRatio();
  });
}

Future<void> pumpInScaffold(WidgetTester tester, Widget child) async {
  useTallViewport(tester);
  await tester.pumpWidget(MaterialApp(home: Scaffold(body: child)));
  await tester.pumpAndSettle();
}

void expectNotReportedSections() {
  expect(
    find.byKey(ExpertActivationHeatmap.notReportedKey, skipOffstage: false),
    findsOneWidget,
  );
  expect(
    find.byKey(LayerTimingsBreakdown.notReportedKey, skipOffstage: false),
    findsOneWidget,
  );
  expect(
    find.byKey(ExpertActivationHeatmap.gridKey, skipOffstage: false),
    findsNothing,
  );
  expect(
    find.byKey(LayerTimingsBreakdown.listKey, skipOffstage: false),
    findsNothing,
  );
  expect(
    find.byType(ExpertActivationHeatmapCell, skipOffstage: false),
    findsNothing,
  );
  expect(find.byType(LayerTimingRow, skipOffstage: false), findsNothing);
  expect(
    find.text(StringConstants.metricNotReportedByBackend, skipOffstage: false),
    findsNWidgets(2),
  );
}

void expectReportedSections() {
  expect(
    find.byKey(ExpertActivationHeatmap.notReportedKey, skipOffstage: false),
    findsNothing,
  );
  expect(
    find.byKey(LayerTimingsBreakdown.notReportedKey, skipOffstage: false),
    findsNothing,
  );
  expect(
    find.byType(ExpertActivationHeatmapCell, skipOffstage: false),
    findsNWidgets(6),
  );
  expect(find.byType(LayerTimingRow, skipOffstage: false), findsNWidgets(2));
  expect(
    find.textContaining('3 / 6 pairs routed', skipOffstage: false),
    findsOneWidget,
  );
}

void main() {
  group('MessageStats model', () {
    test('defaults carry no fabricated identity, memory or introspection', () {
      const MessageStats stats = MessageStats();
      expect(stats.modelId, isNull);
      expect(stats.weightsFormat, isNull);
      expect(stats.peakRssBytes, isNull);
      expect(stats.peakVramBytes, isNull);
      expect(stats.expertsLoadedFromDiskCount, isNull);
      expect(stats.bytesStreamedFromDisk, isNull);
      expect(stats.expertActivationHeatmap, isEmpty);
      expect(stats.layerTimings, isEmpty);
      expect(stats.hasExpertActivationHeatmap, isFalse);
      expect(stats.hasLayerTimings, isFalse);
    });

    test('exposes reported lists verbatim', () {
      expect(kFullyReportedStats.expertActivationHeatmap, kReportedHeatmap);
      expect(kFullyReportedStats.layerTimings, kReportedTimings);
      expect(kFullyReportedStats.hasExpertActivationHeatmap, isTrue);
      expect(kFullyReportedStats.hasLayerTimings, isTrue);
      expect(kReportedTimings.last.totalUs, 410 + 85 + 950 + 210);
    });

    test('copyWith preserves unreported (null) metrics', () {
      final MessageStats copy = kWireOnlyStats.copyWith(
        totalDuration: const Duration(seconds: 2),
      );
      expect(copy.totalDuration, const Duration(seconds: 2));
      expect(copy.modelId, isNull);
      expect(copy.peakRssBytes, isNull);
      expect(copy.expertActivationHeatmap, isEmpty);
    });
  });

  group('TurnStatsFormatting', () {
    test('maps unreported scalars to null instead of a fake zero', () {
      expect(TurnStatsFormatting.bytes(null), isNull);
      expect(TurnStatsFormatting.expertCount(null), isNull);
      expect(TurnStatsFormatting.tokensPerSecond(0.0), isNull);
      expect(TurnStatsFormatting.ttft(0.0), isNull);
    });

    test('formats reported scalars', () {
      expect(TurnStatsFormatting.bytes(1181116006), '1.10 GB');
      expect(TurnStatsFormatting.expertCount(4), '4 experts');
      expect(TurnStatsFormatting.tokensPerSecond(32.5), '32.5 tok/s');
      expect(TurnStatsFormatting.ttft(120.0), '120.0 ms');
    });
  });

  group('ExpertActivationSummary', () {
    test('empty matrix has zero pairs and a safe divisor', () {
      final ExpertActivationSummary summary =
          ExpertActivationSummary.fromHeatmap(const <List<int>>[]);
      expect(summary.routedPairs, 0);
      expect(summary.totalPairs, 0);
      expect(summary.maxCount, 1);
    });

    test('counts routed pairs and the maximum', () {
      final ExpertActivationSummary summary =
          ExpertActivationSummary.fromHeatmap(kReportedHeatmap);
      expect(summary.routedPairs, 3);
      expect(summary.totalPairs, 6);
      expect(summary.maxCount, 3);
      expect(summary.routedPairsLabel, '3 / 6 pairs routed');
    });
  });

  group('TurnNerdStatsModal', () {
    testWidgets(
      'renders calm empty state with zero repeated Not-reported cards when no turn metrics exist',
      (WidgetTester tester) async {
        await pumpInScaffold(
          tester,
          const TurnNerdStatsModal(stats: MessageStats()),
        );

        expect(
          find.byKey(TurnNerdStatsModal.emptyStateKey, skipOffstage: false),
          findsOneWidget,
        );
        expect(
          find.text(TurnNerdStatsModal.emptyStateTitle, skipOffstage: false),
          findsOneWidget,
        );
        expect(
          find.text(StringConstants.metricNotReported, skipOffstage: false),
          findsNothing,
        );
        expect(
          find.textContaining('edge0-8b', skipOffstage: false),
          findsNothing,
        );
        expect(
          find.textContaining('Q4_K_M', skipOffstage: false),
          findsNothing,
        );
        expect(
          find.byType(ExpertActivationHeatmapCell, skipOffstage: false),
          findsNothing,
        );
        expect(find.byType(LayerTimingRow, skipOffstage: false), findsNothing);
      },
    );

    testWidgets(
      'renders not-reported placeholders for missing fields on partial wire stats',
      (WidgetTester tester) async {
        await pumpInScaffold(
          tester,
          const TurnNerdStatsModal(stats: kWireOnlyStats),
        );

        expectNotReportedSections();

        expect(
          find.descendant(
            of: find.byKey(const Key('nerd_stats_model_identity')),
            matching: find.byType(UnreportedMetric),
          ),
          findsOneWidget,
        );
        expect(
          find.text(StringConstants.metricNotReported, skipOffstage: false),
          findsWidgets,
        );
        expect(
          find.textContaining('edge0-8b', skipOffstage: false),
          findsNothing,
        );
        expect(
          find.textContaining('Q4_K_M', skipOffstage: false),
          findsNothing,
        );
        expect(
          find.byKey(const Key('nerd_stats_summary_rss'), skipOffstage: false),
          findsOneWidget,
        );
        expect(
          find.byKey(
            const Key('nerd_stats_summary_streaming'),
            skipOffstage: false,
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets('renders a real 2×3 heatmap as 6 cells and 2 timing rows', (
      WidgetTester tester,
    ) async {
      await pumpInScaffold(
        tester,
        const TurnNerdStatsModal(stats: kFullyReportedStats),
      );

      expectReportedSections();
      expect(
        find.textContaining('edge0-8b', skipOffstage: false),
        findsWidgets,
      );
      expect(find.byType(UnreportedMetric, skipOffstage: false), findsNothing);

      // Tapping a cell surfaces its exact routing count.
      await tester.tap(
        find.byType(ExpertActivationHeatmapCell, skipOffstage: false).first,
      );
      await tester.pumpAndSettle();
      expect(
        find.byKey(
          ExpertActivationHeatmap.selectedCellInfoKey,
          skipOffstage: false,
        ),
        findsOneWidget,
      );
      expect(
        find.textContaining('Routed 3 times', skipOffstage: false),
        findsOneWidget,
      );
    });
  });

  group('StatsPopover', () {
    testWidgets(
      'renders placeholder for null modelId and not-reported sections',
      (WidgetTester tester) async {
        await pumpInScaffold(tester, const StatsPopover(stats: kWireOnlyStats));

        expectNotReportedSections();

        // Reported wire metrics are shown verbatim.
        expect(find.text('32.5 tok/s'), findsOneWidget);
        expect(find.text('120.0 ms'), findsOneWidget);
        expect(find.text('90'), findsOneWidget);

        // Model checkpoint row exists but its value is the typed placeholder.
        expect(find.text(StringConstants.statModelCheckpoint), findsOneWidget);
        expect(
          find.byType(UnreportedMetric, skipOffstage: false),
          findsWidgets,
        );
        expect(
          find.text(StringConstants.metricNotReported, skipOffstage: false),
          findsWidgets,
        );
        expect(
            find.textContaining('edge0-8b', skipOffstage: false), findsNothing);
        // Host and stream rows are always present with Not-reported placeholders.
        expect(
          find.text(StringConstants.statPeakRss, skipOffstage: false),
          findsOneWidget,
        );
        expect(
          find.text(StringConstants.statPeakVram, skipOffstage: false),
          findsOneWidget,
        );
        expect(
          find.text(
            StringConstants.statExpertsLoadedFromDisk,
            skipOffstage: false,
          ),
          findsOneWidget,
        );
        expect(
          find.text(
            StringConstants.statDiskStreamedVolume,
            skipOffstage: false,
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets('renders a real 2×3 heatmap as 6 cells and 2 timing rows', (
      WidgetTester tester,
    ) async {
      await pumpInScaffold(
        tester,
        const StatsPopover(stats: kFullyReportedStats),
      );

      expectReportedSections();
      expect(find.text('edge0-8b'), findsOneWidget);
      expect(find.text('Q4_K_M affine group=64 (SafeTensors)'), findsOneWidget);
      expect(find.byType(UnreportedMetric, skipOffstage: false), findsNothing);
    });
  });
}
