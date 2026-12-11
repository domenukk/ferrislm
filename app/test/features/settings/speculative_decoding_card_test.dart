import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/models_backend_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/cpu_execution_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/engine_moe_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/speculative_decoding_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeSpeculativeGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _FakeSpeculativeGateway({
    String initialToml = 'schema_version = 1\n',
  }) : _dto = _buildDto(initialToml);

  frb_config.ConfigOverviewDto _dto;
  final List<SpeculativeDecodingPatch> appliedSpeculativePatches =
      <SpeculativeDecodingPatch>[];
  final List<SettingsPatch> appliedSettingsPatches = <SettingsPatch>[];
  final StreamController<frb_config.ConfigOverviewDto> _updates =
      StreamController<frb_config.ConfigOverviewDto>.broadcast();

  static frb_config.ConfigOverviewDto _buildDto(String tomlText) {
    return TomlConfigMutator.copyDto(
      TomlConfigMutator.defaultDto(),
      tomlText: tomlText,
    );
  }

  void updateToml(String tomlText) {
    _dto = _buildDto(tomlText);
    _updates.add(_dto);
  }

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async => _dto;

  @override
  Future<frb_config.ConfigOverviewDto> handleTierPatch(dynamic patch) async {
    if (patch is SpeculativeDecodingPatch) {
      appliedSpeculativePatches.add(patch);
      final String nextToml = patch.applyToTomlText(_dto.tomlText);
      _dto = _buildDto(nextToml);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    appliedSettingsPatches.add(patch);
    if (patch is RawTomlPatch) {
      _dto = _buildDto(patch.toml);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() => _updates.stream;

  void dispose() {
    _updates.close();
  }
}

void main() {
  group('L151.B.2 SpeculativeDecodingCard & SpeculativeDecodingPatch Tests',
      () {
    testWidgets(
      'renders default SpeculativeDecodingCard with Disabled mode selected',
      (WidgetTester tester) async {
        final _FakeSpeculativeGateway gateway = _FakeSpeculativeGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: SpeculativeDecodingCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(SpeculativeDecodingCard.cardKey), findsOneWidget);
        expect(
          find.text(SpeculativeDecodingCard.cardTitle),
          findsOneWidget,
        );

        // Verify segmented button has Disabled selected
        final SegmentedButton<SpeculativeModeUi> modeButton =
            tester.widget<SegmentedButton<SpeculativeModeUi>>(
          find.byKey(SpeculativeDecodingCard.modeSegmentedButtonKey),
        );
        expect(
          modeButton.selected,
          equals(<SpeculativeModeUi>{SpeculativeModeUi.disabled}),
        );

        // When disabled, mode-specific fields and sliders are hidden
        expect(
          find.byKey(SpeculativeDecodingCard.ngramPathFieldKey),
          findsNothing,
        );
        expect(
          find.byKey(SpeculativeDecodingCard.draftModelFieldKey),
          findsNothing,
        );
        expect(
          find.byKey(SpeculativeDecodingCard.draftMaxSliderKey),
          findsNothing,
        );
      },
    );

    testWidgets(
      'selecting Draft Model mode reveals draft model text field and drafting tunables',
      (WidgetTester tester) async {
        final _FakeSpeculativeGateway gateway = _FakeSpeculativeGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: SpeculativeDecodingCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Tap Draft Model segment
        final Finder draftModelSegment = find.text('Draft Model');
        await tester.tap(draftModelSegment);
        await tester.pumpAndSettle();

        expect(gateway.appliedSpeculativePatches, isNotEmpty);
        expect(
          gateway.appliedSpeculativePatches.last.mode,
          equals(SpeculativeModeUi.draftModel),
        );

        // Verify draft model field and tunables are now displayed
        expect(
          find.byKey(SpeculativeDecodingCard.draftModelFieldKey),
          findsOneWidget,
        );
        expect(
          find.byKey(SpeculativeDecodingCard.draftMaxSliderKey),
          findsOneWidget,
        );
        expect(
          find.byKey(SpeculativeDecodingCard.draftMinSliderKey),
          findsOneWidget,
        );
        expect(
          find.byKey(SpeculativeDecodingCard.draftPMinSliderKey),
          findsOneWidget,
        );

        // Enter companion model identifier and submit
        await tester.enterText(
          find.byKey(SpeculativeDecodingCard.draftModelFieldKey),
          'hf:Qwen/Qwen2.5-0.5B',
        );
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();

        final frb_config.ConfigOverviewDto snap = await gateway.snapshot();
        expect(
            snap.speculativeConfig.mode, equals(SpeculativeModeUi.draftModel));
        expect(
            snap.speculativeConfig.draftModel, equals('hf:Qwen/Qwen2.5-0.5B'));
        expect(snap.tomlText, contains('[speculative]'));
        expect(
          snap.tomlText,
          contains('draft_model = "hf:Qwen/Qwen2.5-0.5B"'),
        );
      },
    );

    testWidgets(
      'selecting N-Gram Cache mode reveals n-gram path field and persists to TOML',
      (WidgetTester tester) async {
        final _FakeSpeculativeGateway gateway = _FakeSpeculativeGateway(
          initialToml:
              '# Global speculative settings\n[speculative]\ndraft_max = 5\n',
        );
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: SpeculativeDecodingCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Tap N-Gram Cache segment
        final Finder ngramSegment = find.text('N-Gram Cache');
        await tester.tap(ngramSegment);
        await tester.pumpAndSettle();

        expect(
          find.byKey(SpeculativeDecodingCard.ngramPathFieldKey),
          findsOneWidget,
        );

        // Enter n-gram corpus cache path
        await tester.enterText(
          find.byKey(SpeculativeDecodingCard.ngramPathFieldKey),
          '/var/cache/corpus.ngram',
        );
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();

        final frb_config.ConfigOverviewDto snap = await gateway.snapshot();
        expect(
            snap.speculativeConfig.mode, equals(SpeculativeModeUi.ngramStatic));
        expect(snap.speculativeConfig.ngramStatic,
            equals('/var/cache/corpus.ngram'));
        expect(snap.tomlText,
            contains('ngram_static = "/var/cache/corpus.ngram"'));
        expect(snap.tomlText, contains('# Global speculative settings'));
      },
    );

    testWidgets(
      'toggling Disabled mode clears draft model and n-gram cache in TOML',
      (WidgetTester tester) async {
        final _FakeSpeculativeGateway gateway = _FakeSpeculativeGateway(
          initialToml:
              '[speculative]\ndraft_model = "hf:Qwen/Qwen2.5-0.5B"\ndraft_max = 5\n',
        );
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: SpeculativeDecodingCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify initial mode is Draft Model from TOML
        final SegmentedButton<SpeculativeModeUi> initialButton =
            tester.widget<SegmentedButton<SpeculativeModeUi>>(
          find.byKey(SpeculativeDecodingCard.modeSegmentedButtonKey),
        );
        expect(
          initialButton.selected,
          equals(<SpeculativeModeUi>{SpeculativeModeUi.draftModel}),
        );

        // Tap Disabled
        final Finder disabledSegment = find.text('Disabled');
        await tester.tap(disabledSegment);
        await tester.pumpAndSettle();

        final frb_config.ConfigOverviewDto snap = await gateway.snapshot();
        expect(snap.speculativeConfig.mode, equals(SpeculativeModeUi.disabled));
        expect(snap.tomlText, isNot(contains('draft_model = ')));
      },
    );

    test(
        'Gate R: draft_min > draft_max or draft_p_min > 1.0 rejects with ArgumentError',
        () {
      // 1. draft_min > draft_max rejection in DTO and Patch
      expect(
        () => ConfigSpeculativeSectionDto.checked(draftMin: 8, draftMax: 4),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => ConfigSpeculativeSectionDto(draftMin: 8, draftMax: 4).validate(),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => ConfigSpeculativeSectionDto.validateBounds(
            draftMin: 8, draftMax: 4),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => SpeculativeDecodingPatch(draftMin: 8, draftMax: 4),
        throwsA(isA<ArgumentError>()),
      );

      // 2. draft_p_min > 1.0 rejection
      expect(
        () => ConfigSpeculativeSectionDto.checked(draftPMin: 1.5),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => ConfigSpeculativeSectionDto(draftPMin: 1.5).validate(),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => ConfigSpeculativeSectionDto.validateBounds(draftPMin: 1.5),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => SpeculativeDecodingPatch(draftPMin: 1.5),
        throwsA(isA<ArgumentError>()),
      );

      // 3. Negative draft_p_min rejection
      expect(
        () => SpeculativeDecodingPatch(draftPMin: -0.1),
        throwsA(isA<ArgumentError>()),
      );

      // 4. draft_max bounds (1..=16)
      expect(
        () => SpeculativeDecodingPatch(draftMax: 0),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => SpeculativeDecodingPatch(draftMax: 17),
        throwsA(isA<ArgumentError>()),
      );

      // 5. draft_min < 1 rejection
      expect(
        () => SpeculativeDecodingPatch(draftMin: 0),
        throwsA(isA<ArgumentError>()),
      );

      // 6. Empty patch with no fields/flags rejects
      expect(
        () => SpeculativeDecodingPatch(),
        throwsA(isA<ArgumentError>()),
      );
    });

    test('SpeculativeDecodingPatch structured JSON serialization', () {
      final SpeculativeDecodingPatch p1 =
          SpeculativeDecodingPatch(mode: SpeculativeModeUi.disabled);
      expect(
        structuredConfigPatchJson(p1),
        equals(<String, Object?>{
          'kind': 'speculative_decoding',
          'mode': 'disabled',
          'ngram_static': const <String, Object?>{'op': 'keep'},
          'draft_model': const <String, Object?>{'op': 'keep'},
          'draft_max': const <String, Object?>{'op': 'keep'},
          'draft_min': const <String, Object?>{'op': 'keep'},
          'draft_p_min': const <String, Object?>{'op': 'keep'},
        }),
      );

      final SpeculativeDecodingPatch p2 = SpeculativeDecodingPatch(
        mode: SpeculativeModeUi.draftModel,
        draftModel: 'hf:Qwen/Qwen2.5-0.5B',
        draftMax: 6,
        draftMin: 2,
        draftPMin: 0.65,
      );
      expect(
        structuredConfigPatchJson(p2),
        equals(<String, Object?>{
          'kind': 'speculative_decoding',
          'mode': 'draft_model',
          'ngram_static': const <String, Object?>{'op': 'keep'},
          'draft_model': <String, Object?>{
            'op': 'set',
            'value': 'hf:Qwen/Qwen2.5-0.5B',
          },
          'draft_max': <String, Object?>{'op': 'set', 'value': 6},
          'draft_min': <String, Object?>{'op': 'set', 'value': 2},
          'draft_p_min': <String, Object?>{'op': 'set', 'value': 0.65},
        }),
      );

      final SpeculativeDecodingPatch p3 = SpeculativeDecodingPatch(
        mode: SpeculativeModeUi.ngramStatic,
        ngramStatic: '/tmp/test.ngram',
        clearDraftModel: true,
      );
      expect(
        structuredConfigPatchJson(p3),
        equals(<String, Object?>{
          'kind': 'speculative_decoding',
          'mode': 'ngram_static',
          'ngram_static': <String, Object?>{
            'op': 'set',
            'value': '/tmp/test.ngram',
          },
          'draft_model': const <String, Object?>{'op': 'clear'},
          'draft_max': const <String, Object?>{'op': 'keep'},
          'draft_min': const <String, Object?>{'op': 'keep'},
          'draft_p_min': const <String, Object?>{'op': 'keep'},
        }),
      );
    });

    testWidgets(
      'ModelsBackendSettingsPage mounts SpeculativeDecodingCard directly following CpuExecutionConfigCard',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);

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

        // Scroll to find cards
        await tester.scrollUntilVisible(
          find.byKey(SpeculativeDecodingCard.cardKey),
          300.0,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.pumpAndSettle();

        expect(find.byKey(EngineMoeConfigCard.cardKey), findsOneWidget);
        expect(find.byKey(CpuExecutionConfigCard.cardKey), findsOneWidget);
        expect(find.byKey(SpeculativeDecodingCard.cardKey), findsOneWidget);

        final double cpuTop =
            tester.getTopLeft(find.byKey(CpuExecutionConfigCard.cardKey)).dy;
        final double specTop =
            tester.getTopLeft(find.byKey(SpeculativeDecodingCard.cardKey)).dy;
        expect(specTop, greaterThan(cpuTop));
      },
    );

    testWidgets(
      'preserves typed draft model and n-gram path text when a slider is adjusted before pressing Enter',
      (WidgetTester tester) async {
        final _FakeSpeculativeGateway gateway = _FakeSpeculativeGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: SpeculativeDecodingCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // 1. Select Draft Model mode, type text without pressing Enter, then move slider
        await tester.tap(find.text('Draft Model'));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(SpeculativeDecodingCard.draftModelFieldKey),
          'hf:Qwen/Qwen2.5-0.5B-Instruct',
        );
        await tester.pump();

        final Slider draftMaxSlider = tester.widget<Slider>(
          find.byKey(SpeculativeDecodingCard.draftMaxSliderKey),
        );
        draftMaxSlider.onChanged!(8.0);
        await tester.pumpAndSettle();

        final TextField draftModelField = tester.widget<TextField>(
          find.byKey(SpeculativeDecodingCard.draftModelFieldKey),
        );
        expect(
          draftModelField.controller?.text,
          equals('hf:Qwen/Qwen2.5-0.5B-Instruct'),
        );
        final frb_config.ConfigOverviewDto snapAfterDraftSlider =
            await gateway.snapshot();
        expect(
          snapAfterDraftSlider.speculativeConfig.draftModel,
          equals('hf:Qwen/Qwen2.5-0.5B-Instruct'),
        );
        expect(snapAfterDraftSlider.speculativeConfig.draftMax, equals(8));

        // 2. Select N-Gram Cache mode, type path without pressing Enter, then move slider
        await tester.tap(find.text('N-Gram Cache'));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(SpeculativeDecodingCard.ngramPathFieldKey),
          '/var/cache/unsubmitted.ngram',
        );
        await tester.pump();

        final Slider draftMinSlider = tester.widget<Slider>(
          find.byKey(SpeculativeDecodingCard.draftMinSliderKey),
        );
        draftMinSlider.onChanged!(3.0);
        await tester.pumpAndSettle();

        final TextField ngramField = tester.widget<TextField>(
          find.byKey(SpeculativeDecodingCard.ngramPathFieldKey),
        );
        expect(
          ngramField.controller?.text,
          equals('/var/cache/unsubmitted.ngram'),
        );
        final frb_config.ConfigOverviewDto snapAfterNgramSlider =
            await gateway.snapshot();
        expect(
          snapAfterNgramSlider.speculativeConfig.ngramStatic,
          equals('/var/cache/unsubmitted.ngram'),
        );
        expect(snapAfterNgramSlider.speculativeConfig.draftMin, equals(3));
      },
    );
  });
}
