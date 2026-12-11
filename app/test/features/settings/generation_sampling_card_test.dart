import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/models_backend_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/generation_sampling_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('L150.F.3 GenerationSamplingCard & SamplingDefaultsPatch Tests', () {
    late BrowserSettingsConfigGateway gateway;

    setUp(() {
      gateway = BrowserSettingsConfigGateway();
    });

    tearDown(() {
      gateway.dispose();
    });

    testWidgets(
      'GenerationSamplingCard renders in ModelsBackendSettingsPage with default values',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              settingsProvider.overrideWith(
                (ref) => ConfigProjectionNotifier(gateway: gateway),
              ),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: ModelsBackendSettingsPage(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.scrollUntilVisible(
          find.byKey(GenerationSamplingCard.cardKey),
          300.0,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.pumpAndSettle();

        expect(find.byKey(GenerationSamplingCard.cardKey), findsOneWidget);
        expect(find.text(GenerationSamplingCard.cardTitle), findsOneWidget);
        expect(
          find.byKey(GenerationSamplingCard.presetCodingKey),
          findsOneWidget,
        );
        expect(
          find.byKey(GenerationSamplingCard.presetBalancedKey),
          findsOneWidget,
        );
        expect(
          find.byKey(GenerationSamplingCard.presetCreativeKey),
          findsOneWidget,
        );
        expect(
          find.byKey(GenerationSamplingCard.temperatureSliderKey),
          findsOneWidget,
        );
        expect(
          find.byKey(GenerationSamplingCard.topPSliderKey),
          findsOneWidget,
        );
        expect(
          find.byKey(GenerationSamplingCard.topKSliderKey),
          findsOneWidget,
        );
        expect(
          find.byKey(GenerationSamplingCard.maxTokensSelectorKey),
          findsOneWidget,
        );
        expect(
          find.byKey(GenerationSamplingCard.resetDefaultsButtonKey),
          findsOneWidget,
        );

        final frb_config.ConfigOverviewDto snap = await gateway.snapshot();
        expect(snap.samplingDefaults.temperature, closeTo(0.7, 1e-4));
        expect(snap.samplingDefaults.topP, closeTo(0.9, 1e-4));
        expect(snap.samplingDefaults.topK, 40);
        expect(snap.samplingDefaults.maxTokens, 4096);
      },
    );

    testWidgets(
      'adjusting presets, temperature, top_p, top_k, and max_output_tokens round-trips to agent.toml ([sampling])',
      (WidgetTester tester) async {
        ConfigSamplingSectionDto? latestCallbackValue;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: GenerationSamplingCard(
                    gateway: gateway,
                    onChanged: (ConfigSamplingSectionDto next) {
                      latestCallbackValue = next;
                    },
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('0.70'), findsOneWidget);
        expect(find.text('0.90'), findsOneWidget);
        expect(find.text('40'), findsOneWidget);

        // 1. Tap Creative Writing preset (1.1)
        await tester.tap(find.byKey(GenerationSamplingCard.presetCreativeKey));
        await tester.pumpAndSettle();

        expect(find.text('1.10'), findsOneWidget);
        expect(latestCallbackValue?.temperature, closeTo(1.1, 1e-4));
        final frb_config.ConfigOverviewDto snapCreative =
            await gateway.snapshot();
        expect(snapCreative.samplingDefaults.temperature, closeTo(1.1, 1e-4));
        expect(snapCreative.tomlText, contains('[sampling]'));
        expect(snapCreative.tomlText, contains('temperature = 1.1'));

        // 2. Tap Deterministic Coding preset (0.0)
        await tester.tap(find.byKey(GenerationSamplingCard.presetCodingKey));
        await tester.pumpAndSettle();

        expect(find.text('0.00'), findsOneWidget);
        final frb_config.ConfigOverviewDto snapCoding =
            await gateway.snapshot();
        expect(snapCoding.samplingDefaults.temperature, closeTo(0.0, 1e-4));
        expect(snapCoding.tomlText, contains('temperature = 0.0'));

        // 3. Adjust temperature slider to 1.25
        final Slider tempSlider = tester.widget<Slider>(
          find.byKey(GenerationSamplingCard.temperatureSliderKey),
        );
        tempSlider.onChanged!(1.25);
        await tester.pumpAndSettle();

        expect(find.text('1.25'), findsOneWidget);
        final frb_config.ConfigOverviewDto snapTemp = await gateway.snapshot();
        expect(snapTemp.samplingDefaults.temperature, closeTo(1.25, 1e-4));
        expect(snapTemp.tomlText, contains('temperature = 1.25'));

        // 4. Adjust Top-P slider to 0.85
        final Slider topPSlider = tester.widget<Slider>(
          find.byKey(GenerationSamplingCard.topPSliderKey),
        );
        topPSlider.onChanged!(0.85);
        await tester.pumpAndSettle();

        expect(find.text('0.85'), findsOneWidget);
        final frb_config.ConfigOverviewDto snapTopP = await gateway.snapshot();
        expect(snapTopP.samplingDefaults.topP, closeTo(0.85, 1e-4));
        expect(snapTopP.tomlText, contains('top_p = 0.85'));

        // 5. Adjust Top-K slider to 64
        final Slider topKSlider = tester.widget<Slider>(
          find.byKey(GenerationSamplingCard.topKSliderKey),
        );
        topKSlider.onChanged!(64.0);
        await tester.pumpAndSettle();

        expect(find.text('64'), findsOneWidget);
        final frb_config.ConfigOverviewDto snapTopK = await gateway.snapshot();
        expect(snapTopK.samplingDefaults.topK, 64);
        expect(snapTopK.tomlText, contains('top_k = 64'));

        // 6. Select Max Output Tokens = 8192
        await tester.ensureVisible(find.text('8192'));
        await tester.pumpAndSettle();
        await tester.tap(find.text('8192'));
        await tester.pumpAndSettle();

        final frb_config.ConfigOverviewDto snapMaxTokens =
            await gateway.snapshot();
        expect(snapMaxTokens.samplingDefaults.maxTokens, 8192);
        expect(snapMaxTokens.tomlText, contains('max_output_tokens = 8192'));

        // 7. Reset to defaults button restores 0.7 / 0.9 / 40 / 4096
        await tester.ensureVisible(
          find.byKey(GenerationSamplingCard.resetDefaultsButtonKey),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(GenerationSamplingCard.resetDefaultsButtonKey),
        );
        await tester.pumpAndSettle();

        final frb_config.ConfigOverviewDto snapReset = await gateway.snapshot();
        expect(snapReset.samplingDefaults.temperature, closeTo(0.7, 1e-4));
        expect(snapReset.samplingDefaults.topP, closeTo(0.9, 1e-4));
        expect(snapReset.samplingDefaults.topK, 40);
        expect(snapReset.samplingDefaults.maxTokens, 4096);
      },
    );

    test(
      'Gate R: setting temperature > 2.0 or < 0.0 rejects with a bounds error',
      () async {
        expect(
          ConfigSamplingSectionDto.validate(temperature: 2.5),
          equals(ConfigSamplingSectionDto.temperatureBoundsError),
        );
        expect(
          ConfigSamplingSectionDto.validate(temperature: -0.1),
          equals(ConfigSamplingSectionDto.temperatureBoundsError),
        );

        final SamplingDefaultsPatch tooHighTemp =
            SettingsSamplingDefaultsPatch.samplingDefaults(
          temperature: 2.5,
          topP: 0.9,
          topK: 40,
          maxTokens: 4096,
        );
        expect(tooHighTemp.validate, throwsArgumentError);
        await expectLater(
          () => gateway.applyPatch(tooHighTemp),
          throwsArgumentError,
        );

        final SamplingDefaultsPatch negativeTemp =
            SettingsSamplingDefaultsPatch.samplingDefaults(
          temperature: -0.1,
          topP: 0.9,
          topK: 40,
          maxTokens: 4096,
        );
        expect(negativeTemp.validate, throwsArgumentError);
        await expectLater(
          () => gateway.applyPatch(negativeTemp),
          throwsArgumentError,
        );

        final SamplingDefaultsPatch zeroTopP =
            SettingsSamplingDefaultsPatch.samplingDefaults(
          temperature: 0.7,
          topP: 0.0,
        );
        expect(zeroTopP.validate, throwsArgumentError);

        final SamplingDefaultsPatch zeroTopK =
            SettingsSamplingDefaultsPatch.samplingDefaults(
          temperature: 0.7,
          topK: 0,
        );
        expect(zeroTopK.validate, throwsArgumentError);

        final SamplingDefaultsPatch zeroMaxTokens =
            SettingsSamplingDefaultsPatch.samplingDefaults(
          temperature: 0.7,
          maxTokens: 0,
        );
        expect(zeroMaxTokens.validate, throwsArgumentError);
      },
    );
  });
}
