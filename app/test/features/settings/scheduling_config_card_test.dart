import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/scheduling_config_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;

void main() {
  group('L150.B.1 SchedulingConfigCard & SchedulingLimitsPatch Tests', () {
    late BrowserSettingsConfigGateway gateway;

    setUp(() {
      gateway = BrowserSettingsConfigGateway();
    });

    tearDown(() {
      gateway.dispose();
    });

    testWidgets(
      'renders default scheduling ladder and persists quantum tokens, priority weights, and max concurrent runs via gateway',
      (WidgetTester tester) async {
        ConfigSchedulingSectionDto? latestCallbackValue;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: SchedulingConfigCard(
                    gateway: gateway,
                    onChanged: (ConfigSchedulingSectionDto next) {
                      latestCallbackValue = next;
                    },
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(SchedulingConfigCard.cardKey), findsOneWidget);
        expect(
          find.text('Concurrency & Task Priority'),
          findsOneWidget,
        );
        expect(find.text('64 tokens'), findsOneWidget);
        expect(find.text('4x'), findsOneWidget);
        expect(find.text('2x'), findsOneWidget);
        expect(find.text('1x'), findsOneWidget);

        // 1. Adjust quantum tokens slider
        final Slider quantumSlider = tester.widget<Slider>(
          find.byKey(SchedulingConfigCard.quantumTokensSliderKey),
        );
        expect(quantumSlider.onChanged, isNotNull);
        quantumSlider.onChanged!(128.0);
        await tester.pumpAndSettle();

        expect(find.text('128 tokens'), findsOneWidget);
        expect(latestCallbackValue?.quantumTokens, 128);

        final frb_config.ConfigOverviewDto snapAfterQuantum =
            await gateway.snapshot();
        expect(snapAfterQuantum.scheduling.quantumTokens, BigInt.from(128));
        expect(snapAfterQuantum.tomlText, contains('[scheduling]'));
        expect(snapAfterQuantum.tomlText, contains('quantum_tokens = 128'));

        // 2. Adjust interactive weight slider
        final Slider interactiveSlider = tester.widget<Slider>(
          find.byKey(SchedulingConfigCard.interactiveWeightSliderKey),
        );
        expect(interactiveSlider.onChanged, isNotNull);
        interactiveSlider.onChanged!(6.0);
        await tester.pumpAndSettle();

        expect(find.text('6x'), findsOneWidget);
        final frb_config.ConfigOverviewDto snapAfterWeight =
            await gateway.snapshot();
        expect(snapAfterWeight.scheduling.interactiveWeight, 6);
        expect(snapAfterWeight.tomlText, contains('interactive_weight = 6'));

        // 3. Select max_concurrent_runs = 4 in segmented button
        await tester.ensureVisible(find.text('4'));
        await tester.pumpAndSettle();
        await tester.tap(find.text('4'));
        await tester.pumpAndSettle();

        final frb_config.ConfigOverviewDto snapAfterConcurrency =
            await gateway.snapshot();
        expect(
          snapAfterConcurrency.scheduling.maxConcurrentRuns,
          BigInt.from(4),
        );
        expect(
          snapAfterConcurrency.tomlText,
          contains('max_concurrent_runs = 4'),
        );

        // 4. Switch back to Auto (unlimited) -> clears max_concurrent_runs
        final Finder autoFinder = find.textContaining('Auto');
        await tester.ensureVisible(autoFinder.first);
        await tester.pumpAndSettle();
        await tester.tap(autoFinder.first);
        await tester.pumpAndSettle();

        final frb_config.ConfigOverviewDto snapAfterAuto =
            await gateway.snapshot();
        expect(snapAfterAuto.scheduling.maxConcurrentRuns, isNull);
        expect(
          snapAfterAuto.tomlText,
          isNot(contains('max_concurrent_runs')),
        );
      },
    );

    test(
      'Gate R: SchedulingLimitsPatch rejects quantum_tokens = 0, zero weights, and max_concurrent_runs = 0',
      () async {
        final SchedulingLimitsPatch zeroQuantum =
            SettingsSchedulingPatch.schedulingLimits(
          quantumTokens: 0,
          interactiveWeight: 4,
          backgroundWeight: 2,
          bulkWeight: 1,
        );
        expect(zeroQuantum.validate, throwsArgumentError);
        await expectLater(
          () => gateway.applyPatch(zeroQuantum),
          throwsArgumentError,
        );

        final SchedulingLimitsPatch zeroInteractive =
            SettingsSchedulingPatch.schedulingLimits(
          quantumTokens: 64,
          interactiveWeight: 0,
          backgroundWeight: 2,
          bulkWeight: 1,
        );
        expect(zeroInteractive.validate, throwsArgumentError);

        final SchedulingLimitsPatch zeroConcurrency =
            SettingsSchedulingPatch.schedulingLimits(
          quantumTokens: 64,
          interactiveWeight: 4,
          backgroundWeight: 2,
          bulkWeight: 1,
          maxConcurrentRuns: 0,
        );
        expect(zeroConcurrency.validate, throwsArgumentError);
      },
    );

    testWidgets(
      'uses compact Auto segment label at 800px tablet width and full Auto (unlimited) label on wide desktop',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(800, 900));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  padding: const EdgeInsets.all(16),
                  child: SchedulingConfigCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Auto'), findsOneWidget);
        expect(find.text('Auto (unlimited)'), findsNothing);

        await tester.binding.setSurfaceSize(const Size(1280, 900));
        await tester.pumpAndSettle();

        expect(find.text('Auto (unlimited)'), findsOneWidget);
      },
    );
  });
}
