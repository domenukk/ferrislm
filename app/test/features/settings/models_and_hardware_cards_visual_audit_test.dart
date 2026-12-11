import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/adapters_and_placement_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/cpu_execution_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/engine_moe_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/generation_sampling_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/hub_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/speculative_decoding_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAuditDir = '/tmp/ferrislm_visual_audit';

Future<void> _loadRealFonts() async {
  TestWidgetsFlutterBinding.ensureInitialized();
  final File regularFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
  );
  final File boldFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
  );
  final File monoFile = File(
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
  );
  if (!regularFile.existsSync()) {
    return;
  }
  final ByteData regularBytes = ByteData.sublistView(
    await regularFile.readAsBytes(),
  );
  final ByteData boldBytes = boldFile.existsSync()
      ? ByteData.sublistView(await boldFile.readAsBytes())
      : regularBytes;
  final ByteData monoBytes = monoFile.existsSync()
      ? ByteData.sublistView(await monoFile.readAsBytes())
      : regularBytes;

  for (final String family in <String>[
    'Roboto',
    'Inter',
    '.SF Pro Text',
    '.SF Pro Display',
    'sans-serif',
  ]) {
    final FontLoader loader = FontLoader(family)
      ..addFont(Future<ByteData>.value(regularBytes))
      ..addFont(Future<ByteData>.value(boldBytes));
    await loader.load();
  }
  for (final String monoFamily in <String>[
    'JetBrains Mono',
    'monospace',
    'Courier',
  ]) {
    final FontLoader monoLoader = FontLoader(monoFamily)
      ..addFont(Future<ByteData>.value(monoBytes));
    await monoLoader.load();
  }
}

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await tester.pump(const Duration(milliseconds: 100));
  final RenderRepaintBoundary boundary =
      boundaryKey.currentContext!.findRenderObject()! as RenderRepaintBoundary;
  late ui.Image image;
  late ByteData? byteData;
  await tester.runAsync(() async {
    image = await boundary.toImage(pixelRatio: 2.0);
    byteData = await image.toByteData(format: ui.ImageByteFormat.png);
    final Directory dir = Directory(_kAuditDir);
    if (!dir.existsSync()) {
      await dir.create(recursive: true);
    }
    final File outFile = File('${dir.path}/$filename');
    await outFile.writeAsBytes(byteData!.buffer.asUint8List(), flush: true);
    image.dispose();
  });
}

void main() {
  setUpAll(() async {
    await _loadRealFonts();
  });

  const Map<String, Size> viewports = <String, Size>{
    'desktop': Size(1280, 1650),
    'tablet': Size(768, 1750),
    'phone': Size(390, 2150),
    'ultra_narrow': Size(320, 2400),
  };

  for (final MapEntry<String, Size> entry in viewports.entries) {
    final String vpName = entry.key;
    final Size vpSize = entry.value;

    testWidgets(
      'HubConfigCard, EngineMoeConfigCard & CpuExecutionConfigCard visual audit ($vpName)',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vpSize);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey boundaryKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: boundaryKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        const HubConfigCard(
                          initialConfig: ConfigHubSectionDto(
                            endpoint: 'https://hf-mirror.com',
                            maxParallelFiles: 8,
                            hasToken: true,
                          ),
                          initialToken: 'hf_test_secret_token_value',
                        ),
                        const SizedBox(height: 16),
                        const EngineMoeConfigCard(
                          initialConfig: ConfigEngineMoeDto.classS,
                        ),
                        const SizedBox(height: 16),
                        const CpuExecutionConfigCard(
                          initialConfig: ConfigCpuSectionDto(
                            threads: 8,
                            threadsBatch: 16,
                            priority: CpuPriorityUi.high,
                            repack: true,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await _capturePng(
          tester,
          boundaryKey,
          'hub_moe_and_cpu_$vpName.png',
        );
        expect(tester.takeException(), isNull);
      },
    );

    testWidgets(
      'SpeculativeDecodingCard, AdaptersAndPlacementCard & GenerationSamplingCard visual audit ($vpName)',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vpSize);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final GlobalKey boundaryKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: RepaintBoundary(
                key: boundaryKey,
                child: Scaffold(
                  body: SingleChildScrollView(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        const SpeculativeDecodingCard(
                          initialConfig: ConfigSpeculativeSectionDto(
                            mode: SpeculativeModeUi.draftModel,
                            draftModel: 'qwen3-0.6b-q4_k_m',
                            draftMax: 8,
                            draftMin: 2,
                            draftPMin: 0.75,
                          ),
                        ),
                        const SizedBox(height: 16),
                        const AdaptersAndPlacementCard(
                          initialConfig: ConfigAdaptersAndPlacementDto(
                            splitMode: SplitModeUi.layer,
                            workerLayerRange: LayerRangeDto(
                              start: 0,
                              end: 16,
                            ),
                            controlVectorLayers: LayerRangeDto(
                              start: 8,
                              end: 24,
                            ),
                            controlVectors: <ControlVectorEntryDto>[
                              ControlVectorEntryDto(
                                path: 'vectors/concise_reasoning.gguf',
                                scale: 0.75,
                              ),
                              ControlVectorEntryDto(
                                path: 'vectors/safety_guard_v2_long_path.gguf',
                                scale: -0.50,
                              ),
                            ],
                            remotePeers: <PlacementRemotePeerDto>[
                              PlacementRemotePeerDto(
                                url: 'https://peer-node-01.internal.lan:11435',
                                layers: LayerRangeDto(
                                  start: 16,
                                  end: 32,
                                ),
                              ),
                            ],
                          ),
                        ),
                        const SizedBox(height: 16),
                        const GenerationSamplingCard(
                          initialConfig: ConfigSamplingSectionDto(
                            temperature: 0.20,
                            topP: 0.90,
                            topK: 40,
                            maxTokens: 4096,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await _capturePng(
          tester,
          boundaryKey,
          'speculative_adapters_and_sampling_$vpName.png',
        );
        expect(tester.takeException(), isNull);
        if (vpName == 'ultra_narrow') {
          expect(find.text('N-Gram'), findsOneWidget);
          expect(find.text('Draft'), findsOneWidget);
        }
      },
    );
  }

  testWidgets(
    'EngineMoeConfigCard, CpuExecutionConfigCard, SpeculativeDecodingCard, AdaptersAndPlacementCard & GenerationSamplingCard render errorBannerKey on gateway failure',
    (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(600, 2600));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      const _FailingConfigGateway failingGateway = _FailingConfigGateway();

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(failingGateway),
          ],
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: const Scaffold(
              body: SingleChildScrollView(
                child: Column(
                  children: <Widget>[
                    EngineMoeConfigCard(
                      gateway: failingGateway,
                      initialConfig: ConfigEngineMoeDto.classR,
                    ),
                    CpuExecutionConfigCard(
                      gateway: failingGateway,
                      initialConfig: ConfigCpuSectionDto(),
                    ),
                    SpeculativeDecodingCard(
                      gateway: failingGateway,
                      initialConfig: ConfigSpeculativeSectionDto(),
                    ),
                    AdaptersAndPlacementCard(
                      gateway: failingGateway,
                      initialConfig: ConfigAdaptersAndPlacementDto(),
                    ),
                    GenerationSamplingCard(
                      gateway: failingGateway,
                      initialConfig: ConfigSamplingSectionDto(),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byKey(EngineMoeConfigCard.errorBannerKey), findsNothing);
      expect(find.byKey(CpuExecutionConfigCard.errorBannerKey), findsNothing);
      expect(find.byKey(SpeculativeDecodingCard.errorBannerKey), findsNothing);
      expect(find.byKey(AdaptersAndPlacementCard.errorBannerKey), findsNothing);
      expect(find.byKey(GenerationSamplingCard.errorBannerKey), findsNothing);

      // 1. Trigger EngineMoeConfigCard apply failure
      await tester.tap(find.byKey(EngineMoeConfigCard.minKIncrementButtonKey));
      await tester.pumpAndSettle();
      expect(find.byKey(EngineMoeConfigCard.errorBannerKey), findsOneWidget);

      // 2. Trigger CpuExecutionConfigCard apply failure
      await tester.tap(find.byKey(CpuExecutionConfigCard.repackSwitchKey));
      await tester.pumpAndSettle();
      expect(find.byKey(CpuExecutionConfigCard.errorBannerKey), findsOneWidget);

      // 3. Trigger SpeculativeDecodingCard apply failure
      await tester.tap(find.text('N-Gram Cache'));
      await tester.pumpAndSettle();
      expect(
        find.byKey(SpeculativeDecodingCard.errorBannerKey),
        findsOneWidget,
      );

      // 4. Trigger AdaptersAndPlacementCard apply failure
      await tester.tap(find.text('Layer'));
      await tester.pumpAndSettle();
      expect(
        find.byKey(AdaptersAndPlacementCard.errorBannerKey),
        findsOneWidget,
      );

      // 5. Trigger GenerationSamplingCard apply failure
      final Finder presetCodingFinder =
          find.byKey(GenerationSamplingCard.presetCodingKey);
      await tester.ensureVisible(presetCodingFinder);
      await tester.pumpAndSettle();
      await tester.tap(presetCodingFinder);
      await tester.pumpAndSettle();
      expect(find.byKey(GenerationSamplingCard.errorBannerKey), findsOneWidget);
    },
  );
}

class _FailingConfigGateway implements SettingsConfigGateway {
  const _FailingConfigGateway();

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async {
    throw StateError('Snapshot unavailable');
  }

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    throw StateError('Failed to persist hardware/model patch');
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() =>
      const Stream<frb_config.ConfigOverviewDto>.empty();
}
