import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/models_backend_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/adapters_and_placement_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/cpu_execution_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/engine_moe_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/generation_sampling_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/speculative_decoding_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeAdaptersPlacementGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _FakeAdaptersPlacementGateway({
    String initialToml = 'schema_version = 1\n',
  }) : _dto = _buildDto(initialToml);

  frb_config.ConfigOverviewDto _dto;
  final List<AdaptersAndPlacementPatch> appliedPatches =
      <AdaptersAndPlacementPatch>[];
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
    if (patch is AdaptersAndPlacementPatch) {
      appliedPatches.add(patch);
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
  group('L151.B.3 AdaptersAndPlacementCard & Patch Acceptance Tests', () {
    testWidgets(
      'renders default AdaptersAndPlacementCard with None mode and empty lists',
      (WidgetTester tester) async {
        final _FakeAdaptersPlacementGateway gateway =
            _FakeAdaptersPlacementGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: AdaptersAndPlacementCard(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(AdaptersAndPlacementCard.cardKey), findsOneWidget);
        expect(
          find.byKey(AdaptersAndPlacementCard.splitModeSegmentedButtonKey),
          findsOneWidget,
        );
        expect(
          find.byKey(AdaptersAndPlacementCard.workerLayerRangeFieldKey),
          findsOneWidget,
        );
        expect(
          find.byKey(AdaptersAndPlacementCard.controlVectorLayersFieldKey),
          findsOneWidget,
        );
        expect(find.text('No control vectors active.'), findsOneWidget);
        expect(find.text('No remote peers configured.'), findsOneWidget);
      },
    );

    testWidgets(
      'switching split_mode applies patch and persists to TOML',
      (WidgetTester tester) async {
        final _FakeAdaptersPlacementGateway gateway =
            _FakeAdaptersPlacementGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: AdaptersAndPlacementCard(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Tap 'Layer' mode
        await tester.tap(find.text('Layer'));
        await tester.pumpAndSettle();

        expect(gateway.appliedPatches.isNotEmpty, isTrue);
        expect(gateway.appliedPatches.last.splitMode, SplitModeUi.layer);
        expect(gateway._dto.tomlText, contains('[engine.placement]'));
        expect(gateway._dto.tomlText, contains('split_mode = "layer"'));

        // Tap 'Row' mode
        await tester.tap(find.text('Row'));
        await tester.pumpAndSettle();

        expect(gateway.appliedPatches.last.splitMode, SplitModeUi.row);
        expect(gateway._dto.tomlText, contains('split_mode = "row"'));
      },
    );

    testWidgets(
      'configuring worker layer range updates TOML',
      (WidgetTester tester) async {
        final _FakeAdaptersPlacementGateway gateway =
            _FakeAdaptersPlacementGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: AdaptersAndPlacementCard(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(AdaptersAndPlacementCard.workerLayerRangeFieldKey),
          '0..16',
        );
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();

        expect(gateway.appliedPatches.isNotEmpty, isTrue);
        expect(
          gateway.appliedPatches.last.workerLayerRange,
          const LayerRangeDto(start: 0, end: 16),
        );
        expect(gateway._dto.tomlText, contains('[placement]'));
        expect(gateway._dto.tomlText, contains('layer_range = "0..16"'));
      },
    );

    testWidgets(
      'adding and removing control vector updates list and TOML',
      (WidgetTester tester) async {
        final _FakeAdaptersPlacementGateway gateway =
            _FakeAdaptersPlacementGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: AdaptersAndPlacementCard(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Tap Add Vector
        await tester.tap(
            find.byKey(AdaptersAndPlacementCard.addControlVectorButtonKey));
        await tester.pumpAndSettle();

        // Enter path
        await tester.enterText(
          find.byKey(AdaptersAndPlacementCard.controlVectorPathFieldKey),
          'vectors/honesty.gguf',
        );
        await tester.pumpAndSettle();

        // Confirm Add
        await tester.tap(find
            .byKey(AdaptersAndPlacementCard.confirmAddControlVectorButtonKey));
        await tester.pumpAndSettle();

        expect(gateway.appliedPatches.isNotEmpty, isTrue);
        expect(gateway._dto.tomlText, contains('[adapters]'));
        expect(gateway._dto.tomlText, contains('vectors/honesty.gguf'));
        expect(find.text('vectors/honesty.gguf'), findsOneWidget);

        // Configure control vector layers
        await tester.enterText(
          find.byKey(AdaptersAndPlacementCard.controlVectorLayersFieldKey),
          '[10, 24]',
        );
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();

        expect(gateway._dto.tomlText,
            contains('control_vector_layers = [10, 24]'));

        // Remove vector
        await tester.tap(find.byKey(const Key('adapters_remove_cv_0')));
        await tester.pumpAndSettle();

        expect(find.text('vectors/honesty.gguf'), findsNothing);
      },
    );

    testWidgets(
      'adding remote peer updates list and TOML',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1200, 1600);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final _FakeAdaptersPlacementGateway gateway =
            _FakeAdaptersPlacementGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: AdaptersAndPlacementCard(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Tap Add Peer
        await tester
            .tap(find.byKey(AdaptersAndPlacementCard.addRemotePeerButtonKey));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(AdaptersAndPlacementCard.remotePeerUrlFieldKey),
          'http://127.0.0.1:9001',
        );
        await tester.enterText(
          find.byKey(AdaptersAndPlacementCard.remotePeerLayersFieldKey),
          '16..32',
        );
        await tester.pumpAndSettle();

        await tester.tap(
            find.byKey(AdaptersAndPlacementCard.confirmAddRemotePeerButtonKey));
        await tester.pumpAndSettle();

        expect(gateway.appliedPatches.isNotEmpty, isTrue);
        expect(gateway._dto.tomlText, contains('http://127.0.0.1:9001'));
        expect(gateway._dto.tomlText, contains('16..32'));
        expect(find.text('http://127.0.0.1:9001'), findsOneWidget);
        expect(find.text('Layers 16..32'), findsOneWidget);
      },
    );

    test(
      'Gate R: inverted layer range start >= end or empty vector path rejects with ArgumentError',
      () {
        // Inverted or equal layer range start >= end
        expect(
          () => LayerRangeDto.checked(24, 10),
          throwsA(isA<ArgumentError>()),
        );
        expect(
          () => LayerRangeDto.checked(10, 10),
          throwsA(isA<ArgumentError>()),
        );
        expect(
          () => LayerRangeDto.parse('24..10'),
          throwsA(isA<ArgumentError>()),
        );
        expect(
          () => LayerRangeDto.parse('[24, 10]'),
          throwsA(isA<ArgumentError>()),
        );
        expect(
          () => LayerRangeDto.parse('10..10'),
          throwsA(isA<ArgumentError>()),
        );

        // Empty or blank control vector path
        expect(
          () => ControlVectorEntryDto.checked(path: '', scale: 1.0),
          throwsA(isA<ArgumentError>()),
        );
        expect(
          () => ControlVectorEntryDto.checked(path: '   ', scale: 1.0),
          throwsA(isA<ArgumentError>()),
        );

        // Out of bounds control vector scale (-2.0..2.0)
        expect(
          () => ControlVectorEntryDto.checked(path: 'vec.gguf', scale: 2.5),
          throwsA(isA<ArgumentError>()),
        );
        expect(
          () => ControlVectorEntryDto.checked(path: 'vec.gguf', scale: -2.5),
          throwsA(isA<ArgumentError>()),
        );

        // Patch validator checks
        expect(
          () => AdaptersAndPlacementPatch(
            controlVectorLayers: const LayerRangeDto(start: 24, end: 10),
          ).validate(),
          throwsA(isA<ArgumentError>()),
        );
        expect(
          () => AdaptersAndPlacementPatch(
            workerLayerRange: const LayerRangeDto(start: 24, end: 10),
          ).validate(),
          throwsA(isA<ArgumentError>()),
        );
        expect(
          () => AdaptersAndPlacementPatch(
            controlVectors: const <ControlVectorEntryDto>[
              ControlVectorEntryDto(path: '', scale: 1.0),
            ],
          ).validate(),
          throwsA(isA<ArgumentError>()),
        );
      },
    );

    test('Structured JSON serialization for placement and adapters', () {
      final AdaptersAndPlacementPatch patchPlacement =
          AdaptersAndPlacementPatch(
        splitMode: SplitModeUi.layer,
        workerLayerRange: const LayerRangeDto(start: 0, end: 16),
      );
      expect(
        structuredConfigPatchJson(patchPlacement),
        equals(<String, Object?>{
          'kind': 'placement_and_adapters',
          'split_mode': 'layer',
          'layer_range': <String, Object?>{'op': 'set', 'value': '0..16'},
          'control_vector_layers': const <String, Object?>{'op': 'keep'},
        }),
      );

      final AdaptersAndPlacementPatch patchAdapters = AdaptersAndPlacementPatch(
        controlVectors: const <ControlVectorEntryDto>[
          ControlVectorEntryDto(path: 'vectors/honesty.gguf', scale: 0.70),
        ],
        controlVectorLayers: const LayerRangeDto(start: 10, end: 24),
      );
      expect(
        structuredConfigPatchJson(patchAdapters),
        equals(<String, Object?>{
          'kind': 'placement_and_adapters',
          'layer_range': const <String, Object?>{'op': 'keep'},
          'control_vectors': <Map<String, Object?>>[
            <String, Object?>{'path': 'vectors/honesty.gguf', 'scale': 0.7},
          ],
          'control_vector_layers': <String, Object?>{
            'op': 'set',
            'value': <int>[10, 24],
          },
        }),
      );
    });

    testWidgets(
      'ModelsBackendSettingsPage mounts AdaptersAndPlacementCard directly following SpeculativeDecodingCard',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1400, 2400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final _FakeAdaptersPlacementGateway gateway =
            _FakeAdaptersPlacementGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              settingsProvider.overrideWith((ref) => SettingsNotifier()),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: ModelsBackendSettingsPage(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(EngineMoeConfigCard), findsOneWidget);
        expect(find.byType(CpuExecutionConfigCard), findsOneWidget);
        expect(find.byType(SpeculativeDecodingCard), findsOneWidget);
        expect(find.byType(AdaptersAndPlacementCard), findsOneWidget);
        expect(find.byType(GenerationSamplingCard), findsOneWidget);

        final double speculativeY =
            tester.getTopLeft(find.byType(SpeculativeDecodingCard)).dy;
        final double adaptersY =
            tester.getTopLeft(find.byType(AdaptersAndPlacementCard)).dy;
        final double samplingY =
            tester.getTopLeft(find.byType(GenerationSamplingCard)).dy;

        expect(
          speculativeY < adaptersY,
          isTrue,
          reason:
              'SpeculativeDecodingCard must precede AdaptersAndPlacementCard',
        );
        expect(
          adaptersY < samplingY,
          isTrue,
          reason:
              'AdaptersAndPlacementCard must precede GenerationSamplingCard',
        );
      },
    );

    testWidgets(
      'surfaces an error message when an invalid layer range is submitted',
      (WidgetTester tester) async {
        final _FakeAdaptersPlacementGateway gateway =
            _FakeAdaptersPlacementGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: AdaptersAndPlacementCard(),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
            find.byKey(AdaptersAndPlacementCard.errorBannerKey), findsNothing);

        await tester.enterText(
          find.byKey(AdaptersAndPlacementCard.workerLayerRangeFieldKey),
          'invalid',
        );
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();

        expect(
          find.byKey(AdaptersAndPlacementCard.errorBannerKey),
          findsOneWidget,
        );
        expect(
          find.text(
            'Invalid layer range "invalid" (expected start..end, e.g. 0..16).',
          ),
          findsOneWidget,
        );
      },
    );
  });
}
