import 'dart:async';

import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/adapters_and_placement_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/embedded_server_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/embedded_server.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeClusterPlacementGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _FakeClusterPlacementGateway({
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
  group('L162.D.1 Cluster Pairing & Routing Card Tests', () {
    testWidgets(
      'pairing a flm-node://pair URI adds peer with role pills and persists to agent.toml',
      (WidgetTester tester) async {
        final _FakeClusterPlacementGateway gateway =
            _FakeClusterPlacementGateway();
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

        expect(find.text('No cluster peers paired.'), findsOneWidget);

        const String pairUri =
            'flm-node://pair?endpoint=http://192.168.1.42:8080/mcp&token=flm_sk_test123&name=dgx-spark&roles=routing,pipeline,mcp';
        final Finder pairField =
            find.byKey(AdaptersAndPlacementCard.clusterPairUriFieldKey);
        await tester.ensureVisible(pairField);
        await tester.enterText(pairField, pairUri);
        final Finder pairBtn =
            find.byKey(AdaptersAndPlacementCard.clusterPairNodeButtonKey);
        await tester.ensureVisible(pairBtn);
        await tester.tap(pairBtn);
        await tester.pumpAndSettle();

        expect(
          find.byKey(AdaptersAndPlacementCard.clusterPeersListKey),
          findsOneWidget,
        );
        expect(find.text('dgx-spark'), findsOneWidget);
        expect(find.text('http://192.168.1.42:8080'), findsOneWidget);
        expect(find.text('Routing'), findsOneWidget);
        expect(find.text('Pipeline'), findsOneWidget);
        expect(find.text('MCP'), findsOneWidget);
        expect(find.text('Healthy'), findsOneWidget);

        expect(gateway.appliedPatches.isNotEmpty, isTrue);
        expect(gateway._dto.tomlText, contains('[placement]'));
        expect(gateway._dto.tomlText, contains('slug = "dgx-spark"'));
        expect(
          gateway._dto.tomlText,
          contains('url = "http://192.168.1.42:8080"'),
        );
        expect(
          gateway._dto.tomlText,
          contains('roles = "routing,pipeline,mcp"'),
        );

        final ConfigAdaptersAndPlacementDto reparsed =
            ConfigAdaptersAndPlacementDto.fromToml(gateway._dto.tomlText);
        expect(reparsed.clusterPeers, hasLength(1));
        expect(reparsed.clusterPeers.single.slug, 'dgx-spark');
        expect(reparsed.clusterPeers.single.url, 'http://192.168.1.42:8080');
        expect(reparsed.clusterPeers.single.routing, isTrue);
        expect(reparsed.clusterPeers.single.pipeline, isTrue);
        expect(reparsed.clusterPeers.single.mcp, isTrue);

        // Remove paired peer
        final Finder removeBtn =
            find.byKey(AdaptersAndPlacementCard.removeClusterPeerButtonKey(0));
        await tester.ensureVisible(removeBtn);
        await tester.tap(removeBtn);
        await tester.pumpAndSettle();

        expect(find.text('No cluster peers paired.'), findsOneWidget);
        expect(gateway._dto.tomlText, isNot(contains('dgx-spark')));
      },
    );

    testWidgets(
      'selecting each ClusterRoutingModeUi updates card and round-trips [placement] routing_mode in TOML',
      (WidgetTester tester) async {
        final _FakeClusterPlacementGateway gateway =
            _FakeClusterPlacementGateway();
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
          find.byKey(AdaptersAndPlacementCard.clusterRoutingModeSelectorKey),
          findsOneWidget,
        );

        // Select Data-Parallel Request Router (PAIR)
        final Finder pairModeChip = find.byKey(
          AdaptersAndPlacementCard.clusterRoutingModeSegmentKey(
            ClusterRoutingModeUi.dataParallelPair,
          ),
        );
        await tester.ensureVisible(pairModeChip);
        await tester.tap(pairModeChip);
        await tester.pumpAndSettle();

        expect(
          gateway.appliedPatches.last.routingMode,
          ClusterRoutingModeUi.dataParallelPair,
        );
        expect(
          structuredConfigPatchJson(gateway.appliedPatches.last),
          equals(<String, Object?>{
            'kind': 'placement_and_adapters',
            'layer_range': const <String, Object?>{'op': 'keep'},
            'routing_mode': 'data_parallel_pair',
            'control_vector_layers': const <String, Object?>{'op': 'keep'},
          }),
        );
        expect(gateway._dto.tomlText, contains('[placement]'));
        expect(
          gateway._dto.tomlText,
          contains('routing_mode = "data_parallel_pair"'),
        );
        expect(
          ConfigAdaptersAndPlacementDto.fromToml(gateway._dto.tomlText)
              .routingMode,
          ClusterRoutingModeUi.dataParallelPair,
        );

        // Select Layer-Range Pipeline Sharding
        final Finder pipelineModeChip = find.byKey(
          AdaptersAndPlacementCard.clusterRoutingModeSegmentKey(
            ClusterRoutingModeUi.layerRangePipeline,
          ),
        );
        await tester.ensureVisible(pipelineModeChip);
        await tester.tap(pipelineModeChip);
        await tester.pumpAndSettle();

        expect(
          gateway.appliedPatches.last.routingMode,
          ClusterRoutingModeUi.layerRangePipeline,
        );
        expect(
          gateway._dto.tomlText,
          contains('routing_mode = "layer_range_pipeline"'),
        );
        expect(
          ConfigAdaptersAndPlacementDto.fromToml(gateway._dto.tomlText)
              .routingMode,
          ClusterRoutingModeUi.layerRangePipeline,
        );

        // Select Auto (PAIR + Pipeline)
        final Finder autoModeChip = find.byKey(
          AdaptersAndPlacementCard.clusterRoutingModeSegmentKey(
            ClusterRoutingModeUi.auto,
          ),
        );
        await tester.ensureVisible(autoModeChip);
        await tester.tap(autoModeChip);
        await tester.pumpAndSettle();

        expect(
          gateway.appliedPatches.last.routingMode,
          ClusterRoutingModeUi.auto,
        );
        expect(gateway._dto.tomlText, contains('routing_mode = "auto"'));
        expect(
          ConfigAdaptersAndPlacementDto.fromToml(gateway._dto.tomlText)
              .routingMode,
          ClusterRoutingModeUi.auto,
        );
      },
    );

    testWidgets(
      'rejects malformed http:// string without flm-node://pair? and displays error banner',
      (WidgetTester tester) async {
        expect(
          () => ClusterPairingUriValidator.parse('http://192.168.1.42:8080'),
          throwsArgumentError,
        );

        final _FakeClusterPlacementGateway gateway =
            _FakeClusterPlacementGateway();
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

        final Finder pairField =
            find.byKey(AdaptersAndPlacementCard.clusterPairUriFieldKey);
        await tester.ensureVisible(pairField);
        await tester.enterText(pairField, 'http://192.168.1.42:8080');
        final Finder pairBtn =
            find.byKey(AdaptersAndPlacementCard.clusterPairNodeButtonKey);
        await tester.ensureVisible(pairBtn);
        await tester.tap(pairBtn);
        await tester.pumpAndSettle();

        expect(
          find.byKey(AdaptersAndPlacementCard.errorBannerKey),
          findsOneWidget,
        );
        expect(gateway.appliedPatches, isEmpty);
      },
    );

    testWidgets(
      'EmbeddedServerCard displays and copies unified flm-node://pair?...&roles=routing,pipeline,mcp URI',
      (WidgetTester tester) async {
        String? copiedClipboardText;
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(
          SystemChannels.platform,
          (MethodCall call) async {
            if (call.method == 'Clipboard.setData') {
              final Map<dynamic, dynamic> args =
                  call.arguments as Map<dynamic, dynamic>;
              copiedClipboardText = args['text'] as String?;
            }
            return null;
          },
        );
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(
          const MethodChannel(EmbeddedServerConstants.serviceChannelName),
          (MethodCall call) async => true,
        );
        addTearDown(() {
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockMethodCallHandler(SystemChannels.platform, null);
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
              .setMockMethodCallHandler(
            const MethodChannel(EmbeddedServerConstants.serviceChannelName),
            null,
          );
          EmbeddedServerFfiBindings.active = null;
        });

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: EmbeddedServerCard(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder copyBtn =
            find.byKey(EmbeddedServerCard.copyMeshPairingUriButtonKey);
        expect(copyBtn, findsOneWidget);
        await tester.ensureVisible(copyBtn);
        await tester.tap(copyBtn);
        await tester.pumpAndSettle();

        expect(copiedClipboardText, isNotNull);
        expect(copiedClipboardText, startsWith('flm-node://pair?endpoint='));
        expect(copiedClipboardText, contains('&roles=routing,pipeline,mcp'));
      },
    );

    testWidgets(
      'renders 20 paired phones, activation_dtype, and topology with zero overflow at 360dp and 1280dp and persists TOML',
      (WidgetTester tester) async {
        const int phoneCount = 20;
        const int layersPerPhone = 3;
        final List<ClusterPeerEntryDto> twentyPeers =
            List<ClusterPeerEntryDto>.generate(
          phoneCount,
          (int idx) => ClusterPeerEntryDto(
            slug: 'phone-${idx.toString().padLeft(2, '0')}',
            url: 'http://192.168.1.${100 + idx}:8080',
            routing: false,
            pipeline: true,
            mcp: false,
            layers: LayerRangeDto(
              start: idx * layersPerPhone,
              end: (idx + 1) * layersPerPhone,
            ),
          ),
        );
        final String seededToml = ConfigAdaptersAndPlacementDto(
          routingMode: ClusterRoutingModeUi.layerRangePipeline,
          clusterPeers: twentyPeers,
        ).applyToTomlText('schema_version = 1\n');

        final _FakeClusterPlacementGateway gateway =
            _FakeClusterPlacementGateway(initialToml: seededToml);
        addTearDown(gateway.dispose);
        addTearDown(() async {
          await tester.binding.setSurfaceSize(null);
        });

        // 1. Mobile 360dp viewport — zero overflow, compact summary + collapsible list.
        await tester.binding.setSurfaceSize(const Size(360, 900));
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
        expect(tester.takeException(), isNull);

        expect(find.text('20 paired devices'), findsOneWidget);
        expect(find.text('Show all 20'), findsOneWidget);
        expect(find.text('phone-00'), findsOneWidget);
        expect(find.text('phone-03'), findsOneWidget);
        // Collapsed by default so 20 phones never expand into a giant wall.
        expect(find.text('phone-19'), findsNothing);

        // Select 8-bit (Q8) activation precision and Ring topology at 360dp.
        final Finder q8Chip = find.byKey(
          AdaptersAndPlacementCard.activationDtypeChipKey(
            WireActivationDTypeUi.q8_0,
          ),
        );
        await tester.ensureVisible(q8Chip);
        await tester.tap(q8Chip);
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(
          structuredConfigPatchJson(gateway.appliedPatches.last),
          containsPair('activation_dtype', 'q8_0'),
        );

        final Finder ringChip = find.byKey(
          AdaptersAndPlacementCard.pipelineTopologyChipKey(
            PipelineTopologyUi.ring,
          ),
        );
        await tester.ensureVisible(ringChip);
        await tester.tap(ringChip);
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(
          structuredConfigPatchJson(gateway.appliedPatches.last),
          containsPair('topology', 'ring'),
        );

        // Verify `[placement]` TOML persistence & round-trip.
        expect(gateway._dto.tomlText, contains('activation_dtype = "q8_0"'));
        expect(gateway._dto.tomlText, contains('topology = "ring"'));
        final ConfigAdaptersAndPlacementDto reparsed =
            ConfigAdaptersAndPlacementDto.fromToml(gateway._dto.tomlText);
        expect(reparsed.activationDtype, WireActivationDTypeUi.q8_0);
        expect(reparsed.topology, PipelineTopologyUi.ring);
        expect(reparsed.clusterPeers, hasLength(phoneCount));

        // Expand bounded scrollable list at 360dp — still zero overflow and bounded height.
        final Finder toggleBtn =
            find.byKey(AdaptersAndPlacementCard.clusterPeersToggleButtonKey);
        await tester.ensureVisible(toggleBtn);
        await tester.tap(toggleBtn);
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.text('Show fewer'), findsOneWidget);
        final Size expandedListSize = tester.getSize(
          find.byKey(AdaptersAndPlacementCard.clusterPeersListKey),
        );
        expect(expandedListSize.height, lessThan(420.0));

        // 2. Desktop 1280dp viewport — full labels ("Ring (Peer-to-Peer)"), zero overflow.
        await tester.binding.setSurfaceSize(const Size(1280, 900));
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(find.text('8-bit (Q8)'), findsOneWidget);
        expect(find.text('Ring (Peer-to-Peer)'), findsOneWidget);
        expect(find.text('Star (Direct)'), findsOneWidget);
        expect(find.text('20 paired devices'), findsOneWidget);
      },
    );
  });
}
