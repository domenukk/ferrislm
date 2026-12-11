import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/blocked_metric_card.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/moe_heatmap_painter.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/routing_ribbon_widget.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('Blocked Metrics Widgets (Honest Handling L18.20)', () {
    testWidgets(
      'BlockedMetricCard renders explicit badge and never fakes 0.0',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: BlockedMetricCard(
                label: kLabelExpertLru,
                blockedStatus: kBlockedStatusL13_6,
                blockedReason: kBlockedReasonL13_6,
              ),
            ),
          ),
        );

        expect(find.text(kLabelExpertLru), findsOneWidget);
        expect(find.text(kBlockedStatusL13_6), findsOneWidget);
        expect(find.text(kBlockedReasonL13_6), findsOneWidget);
        expect(find.text('0.0'), findsNothing);
        expect(find.text('0%'), findsNothing);
      },
    );

    testWidgets('MoeHeatmapWidget renders 24x128 header and blocked status', (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        const MaterialApp(home: Scaffold(body: MoeHeatmapWidget())),
      );

      expect(find.text(kLabelMoeHeatmap), findsOneWidget);
      expect(find.text(kBlockedStatusL13_5), findsAtLeastNWidgets(1));
      expect(find.text(kBlockedReasonL13_5), findsOneWidget);
    });

    testWidgets('RoutingRibbonWidget renders blocked badge and details', (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        const MaterialApp(home: Scaffold(body: RoutingRibbonWidget())),
      );

      expect(find.text(kLabelRoutingRibbon), findsOneWidget);
      expect(find.text(kBlockedStatusL13_5), findsAtLeastNWidgets(1));
      expect(find.text(kBlockedReasonL13_5), findsOneWidget);
    });
  });
}
