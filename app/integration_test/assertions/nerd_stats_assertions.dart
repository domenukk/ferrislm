import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/blocked_metric_card.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_hud.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';

/// Behavioural verification assertions for developer nerd stats (L18.18 - L18.21).
abstract final class NerdStatsAssertions {
  /// Asserts that developer nerd stats telemetry is disabled and hidden by default.
  static void assertNerdStatsDisabledByDefault(WidgetTester tester) {
    expect(
      find.byType(NerdStatsPanel),
      findsNothing,
      reason: 'Nerd stats panel must be disabled by default (L18.18)',
    );
    expect(
      find.byType(NerdStatsHud),
      findsNothing,
      reason: 'Nerd stats HUD must not be visible by default (L18.18)',
    );
  }

  /// Asserts that blocked metric renders explicit badge and never fakes a zero.
  static void assertBlockedMetricsHonest(WidgetTester tester) {
    expect(
      find.byType(BlockedMetricCard),
      findsWidgets,
      reason: 'Blocked metrics must render explicit BlockedMetricCard',
    );
    expect(
      find.text(kBlockedStatusL13),
      findsWidgets,
      reason: 'Blocked metrics must display "unavailable — see L13" badge',
    );
    expect(
      find.text('0.00% hit rate'),
      findsNothing,
      reason: 'Blocked expert hit rate must never be fabricated as 0.00%',
    );
  }

  /// Asserts that trace export dialogue lists blocked metrics honestly.
  static void assertTraceExportHonesty(
    List<String> blockedMetrics,
    String? expertHitRate,
  ) {
    expect(
      blockedMetrics,
      contains('expert_hit_rate'),
      reason: 'Trace export must explicitly declare expert_hit_rate as blocked',
    );
    expect(
      expertHitRate,
      isNull,
      reason: 'Trace export must report null for blocked metrics, never 0.0',
    );
  }
}
