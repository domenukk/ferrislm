import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/engine_moe_config_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;

void main() {
  group('L150.B.2 EngineMoeConfigCard & EngineMoePatch Tests', () {
    late BrowserSettingsConfigGateway gateway;

    setUp(() {
      gateway = BrowserSettingsConfigGateway();
    });

    tearDown(() {
      gateway.dispose();
    });

    testWidgets(
      'renders default Class R values, toggles Class S preset (top_p_experts = 0.90, max_cold_experts_per_layer = 24), and switches to Custom on min_k / max_k adjustment',
      (WidgetTester tester) async {
        ConfigEngineMoeDto? latestCallbackValue;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: EngineMoeConfigCard(
                    gateway: gateway,
                    onChanged: (ConfigEngineMoeDto next) {
                      latestCallbackValue = next;
                    },
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(EngineMoeConfigCard.cardKey), findsOneWidget);
        expect(
          find.text(EngineMoeConfigCard.cardTitle),
          findsOneWidget,
        );
        expect(find.text('2 experts'), findsOneWidget);
        expect(find.text('6 experts'), findsOneWidget);
        expect(find.text('Off (Full top-k)'), findsOneWidget);
        expect(find.text('256 (In-Memory)'), findsOneWidget);

        final SegmentedButton<EngineMoePreset> initialPresetSelector =
            tester.widget<SegmentedButton<EngineMoePreset>>(
          find.byKey(EngineMoeConfigCard.presetSelectorKey),
        );
        expect(
          initialPresetSelector.selected,
          equals(<EngineMoePreset>{EngineMoePreset.classR}),
        );

        // 1. Toggle Class S preset
        final Finder classSFinder = find.textContaining('Disk-Streamed');
        await tester.ensureVisible(classSFinder.first);
        await tester.pumpAndSettle();
        await tester.tap(classSFinder.first);
        await tester.pumpAndSettle();

        expect(latestCallbackValue, equals(ConfigEngineMoeDto.classS));
        expect(find.text('0.90'), findsOneWidget);
        expect(find.text('24 / layer'), findsOneWidget);

        final frb_config.ConfigOverviewDto snapAfterClassS =
            await gateway.snapshot();
        final ConfigEngineMoeDto moeAfterClassS =
            ConfigOverviewDtoEngineMoeExtension(snapAfterClassS).engineMoe;
        expect(moeAfterClassS.preset, EngineMoePreset.classS);
        expect(moeAfterClassS.topPExperts, closeTo(0.90, 1e-4));
        expect(moeAfterClassS.maxColdExpertsPerLayer, 24);
        expect(moeAfterClassS.localityBiasDelta, closeTo(0.03, 1e-4));
        expect(
          moeAfterClassS.singletonMissWeightFloor,
          closeTo(0.04, 1e-4),
        );
        expect(snapAfterClassS.tomlText, contains('[engine.moe]'));
        expect(snapAfterClassS.tomlText, contains('top_p_experts = 0.9'));
        expect(
          snapAfterClassS.tomlText,
          contains('max_cold_experts_per_layer = 24'),
        );

        // 2. Adjust min_k via stepper -> switches preset to Custom and persists
        final Finder minKIncFinder = find.byKey(
          EngineMoeConfigCard.minKIncrementButtonKey,
        );
        await tester.ensureVisible(minKIncFinder);
        await tester.pumpAndSettle();
        await tester.tap(minKIncFinder);
        await tester.pumpAndSettle();

        expect(find.text('3 experts'), findsOneWidget);
        final SegmentedButton<EngineMoePreset> customPresetSelector =
            tester.widget<SegmentedButton<EngineMoePreset>>(
          find.byKey(EngineMoeConfigCard.presetSelectorKey),
        );
        expect(
          customPresetSelector.selected,
          equals(<EngineMoePreset>{EngineMoePreset.custom}),
        );

        // 3. Adjust max_k via slider -> persists custom min_k and max_k
        final Slider maxKSlider = tester.widget<Slider>(
          find.byKey(EngineMoeConfigCard.maxKSliderKey),
        );
        expect(maxKSlider.onChanged, isNotNull);
        maxKSlider.onChanged!(8.0);
        await tester.pumpAndSettle();

        expect(find.text('8 experts'), findsOneWidget);
        final frb_config.ConfigOverviewDto snapAfterCustom =
            await gateway.snapshot();
        final ConfigEngineMoeDto moeAfterCustom =
            ConfigOverviewDtoEngineMoeExtension(snapAfterCustom).engineMoe;
        expect(moeAfterCustom.minK, 3);
        expect(moeAfterCustom.maxK, 8);
        expect(moeAfterCustom.preset, EngineMoePreset.custom);
        expect(snapAfterCustom.tomlText, contains('min_k = 3'));
        expect(snapAfterCustom.tomlText, contains('max_k = 8'));
      },
    );

    test(
      'Gate R: EngineMoePatch.validate() rejects min_k > max_k, min_k <= 0, max_k > 64, and out-of-range top_p_experts',
      () async {
        final EngineMoePatch invertedBounds = SettingsEngineMoePatch.engineMoe(
          minK: 8,
          maxK: 4,
          topPExperts: 0.90,
          maxColdExpertsPerLayer: 24,
        );
        expect(invertedBounds.validate, throwsArgumentError);
        await expectLater(
          () => gateway.applyPatch(invertedBounds),
          throwsArgumentError,
        );

        final EngineMoePatch zeroMinK = SettingsEngineMoePatch.engineMoe(
          minK: 0,
          maxK: 6,
        );
        expect(zeroMinK.validate, throwsArgumentError);
        await expectLater(
          () => gateway.applyPatch(zeroMinK),
          throwsArgumentError,
        );

        final EngineMoePatch excessiveMaxK = SettingsEngineMoePatch.engineMoe(
          minK: 2,
          maxK: 65,
        );
        expect(excessiveMaxK.validate, throwsArgumentError);

        final EngineMoePatch invalidTopP = SettingsEngineMoePatch.engineMoe(
          minK: 2,
          maxK: 6,
          topPExperts: 0.01,
        );
        expect(invalidTopP.validate, throwsArgumentError);

        final EngineMoePatch zeroColdExperts = SettingsEngineMoePatch.engineMoe(
          minK: 2,
          maxK: 6,
          maxColdExpertsPerLayer: 0,
        );
        expect(zeroColdExperts.validate, throwsArgumentError);
      },
    );
  });
}
