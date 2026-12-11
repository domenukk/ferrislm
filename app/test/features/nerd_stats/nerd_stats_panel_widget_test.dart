import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('NerdStatsPanel Widget (L18.18–L18.21)', () {
    testWidgets(
      'Panel displays toggle switch; metrics hidden when OFF by default',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(home: Scaffold(body: NerdStatsPanel())),
          ),
        );

        expect(find.text(kNerdStatsToggleTitle), findsOneWidget);
        expect(find.text(kNerdStatsToggleSubtitle), findsOneWidget);

        // When OFF, sections are not rendered
        expect(find.text(kSectionAvailableMetrics), findsNothing);
        expect(find.text(kSectionSparklines), findsNothing);
        expect(find.text(kSectionBlockedMetrics), findsNothing);
      },
    );

    testWidgets(
      'Toggling switch reveals available metrics, sparklines, and blocked cards',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              nerdStatsEnabledProvider.overrideWith((_) => true),
            ],
            child: const MaterialApp(home: Scaffold(body: NerdStatsPanel())),
          ),
        );

        await tester.pumpAndSettle();

        expect(find.text(kNerdStatsToggleTitle), findsOneWidget);
        expect(find.text(kSectionAvailableMetrics), findsOneWidget);
        expect(find.text(kSectionSparklines), findsOneWidget);
        expect(find.text(kSectionBlockedMetrics), findsOneWidget);
        expect(find.text(kSectionTraceExport), findsOneWidget);

        // Verify available metric labels
        expect(find.text(kLabelDecodeSpeed), findsAtLeastNWidgets(1));
        expect(find.text(kLabelPrefillSpeed), findsOneWidget);
        expect(find.text(kLabelTtft), findsOneWidget);
        expect(find.text(kLabelLatencyP50), findsAtLeastNWidgets(1));
        expect(find.text(kLabelHostRss), findsAtLeastNWidgets(1));

        // Verify trace export button
        expect(find.text(kExportTraceButtonLabel), findsOneWidget);
      },
    );
  });
}
