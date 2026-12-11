import 'package:ferrislm_app/src/core/constants/nerd_stats_constants.dart';
import 'package:ferrislm_app/src/features/nerd_stats/models/nerd_stats_data.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_hud.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('NerdStatsHud Widget (L18.19)', () {
    testWidgets('HUD is invisible when nerd stats is disabled', (
      WidgetTester tester,
    ) async {
      await tester.pumpWidget(
        const ProviderScope(
          child: MaterialApp(
            home: Scaffold(body: Stack(children: <Widget>[NerdStatsHud()])),
          ),
        ),
      );

      expect(find.byType(Card), findsNothing);
    });

    testWidgets('HUD displays live telemetry and toggles expansion', (
      WidgetTester tester,
    ) async {
      final NerdStatsData mockData = NerdStatsData.initial().copyWith(
        tokensPerSecond: 32.4,
        ttftMs: 180.0,
        interTokenLatencyP50Ms: 30.5,
        turnTokensIn: 256,
        turnTokensOut: 64,
        contextUsed: 320,
        hostRssMb: 850.0,
        thermalState: DeviceThermalState.nominal,
      );

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            nerdStatsEnabledProvider.overrideWith((_) => true),
            nerdStatsNotifierProvider.overrideWith(
              (Ref ref) => _MockNerdStatsNotifier(mockData),
            ),
          ],
          child: const MaterialApp(
            home: Scaffold(body: Stack(children: <Widget>[NerdStatsHud()])),
          ),
        ),
      );

      await tester.pumpAndSettle();

      expect(find.text('32.4 tok/s'), findsOneWidget);
      expect(find.text('TTFT: 180 ms'), findsOneWidget);
      expect(find.text('p50: 31 ms'), findsOneWidget);
      expect(find.text(DeviceThermalState.nominal.displayName), findsOneWidget);

      // Tap to expand HUD
      await tester.tap(find.byType(InkWell));
      await tester.pumpAndSettle();

      expect(find.text('320 / 4096'), findsOneWidget);
      expect(find.text('256 in / 64 out'), findsOneWidget);
      expect(find.text('850 MB'), findsOneWidget);
    });

    testWidgets(
      'HUD displays "unknown" rather than placeholder numbers when unmeasured (L67.7.4)',
      (WidgetTester tester) async {
        final NerdStatsData unmeasuredData = NerdStatsData.initial().copyWith(
          tokensPerSecond: 0.0,
          ttftMs: 0.0,
          interTokenLatencyP50Ms: 0.0,
          activeSessions: 1,
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              nerdStatsEnabledProvider.overrideWith((_) => true),
              nerdStatsNotifierProvider.overrideWith(
                (Ref ref) => _MockNerdStatsNotifier(unmeasuredData),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(body: Stack(children: <Widget>[NerdStatsHud()])),
            ),
          ),
        );

        await tester.pumpAndSettle();

        expect(find.text(kValuePlaceholderDash), findsOneWidget);
        expect(find.text('$kLabelTtftPrefix$kValuePlaceholderDash'),
            findsOneWidget);
        expect(find.text('$kLabelP50Prefix$kValuePlaceholderDash'),
            findsOneWidget);
        expect(find.textContaining('0.0 tok/s'), findsNothing);
        expect(find.textContaining('TTFT: 0 ms'), findsNothing);
      },
    );

    testWidgets(
      'HUD displays clean "Idle · awaiting turn" state when activeSessions == 0 and no turns have run',
      (WidgetTester tester) async {
        final NerdStatsData idleData = NerdStatsData.initial().copyWith(
          activeSessions: 0,
          contextUsed: 900,
          contextBudget: 131072,
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              nerdStatsEnabledProvider.overrideWith((_) => true),
              nerdStatsNotifierProvider.overrideWith(
                (Ref ref) => _MockNerdStatsNotifier(idleData),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(body: Stack(children: <Widget>[NerdStatsHud()])),
            ),
          ),
        );

        await tester.pumpAndSettle();

        expect(find.text('Idle · awaiting turn'), findsOneWidget);
        expect(find.text('Ctx: 900 / 131072'), findsOneWidget);
        expect(find.text('unknown'), findsNothing);
        expect(find.text('TTFT: unknown'), findsNothing);
      },
    );
  });
}

class _MockNerdStatsNotifier extends StateNotifier<NerdStatsData>
    implements NerdStatsNotifier {
  _MockNerdStatsNotifier(super.state);

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}
