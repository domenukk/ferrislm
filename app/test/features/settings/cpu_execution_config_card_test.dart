import 'dart:async';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/models_backend_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/cpu_execution_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/engine_moe_config_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeCpuExecutionGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _FakeCpuExecutionGateway({
    String initialToml = 'schema_version = 1\n',
  }) : _dto = _buildDto(initialToml);

  frb_config.ConfigOverviewDto _dto;
  final List<CpuExecutionConfigPatch> appliedCpuPatches =
      <CpuExecutionConfigPatch>[];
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
    if (patch is CpuExecutionConfigPatch) {
      appliedCpuPatches.add(patch);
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
  group('L151.B.1 CpuExecutionConfigCard & CpuExecutionConfigPatch Tests', () {
    testWidgets(
      'renders default CPU controls with Auto threads, Normal priority, and repack enabled',
      (WidgetTester tester) async {
        final _FakeCpuExecutionGateway gateway = _FakeCpuExecutionGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: CpuExecutionConfigCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(CpuExecutionConfigCard.cardKey), findsOneWidget);
        expect(
          find.text(CpuExecutionConfigCard.cardTitle),
          findsOneWidget,
        );

        // Verify values display Auto by default
        expect(
          find.byKey(CpuExecutionConfigCard.decodeThreadsValueKey),
          findsOneWidget,
        );
        expect(
          find.byKey(CpuExecutionConfigCard.batchThreadsValueKey),
          findsOneWidget,
        );
        expect(find.text('Auto'), findsNWidgets(2));

        // Priority segmented button has Normal selected
        final SegmentedButton<CpuPriorityUi> priorityButton =
            tester.widget<SegmentedButton<CpuPriorityUi>>(
          find.byKey(CpuExecutionConfigCard.prioritySegmentedButtonKey),
        );
        expect(
          priorityButton.selected,
          equals(<CpuPriorityUi>{CpuPriorityUi.normal}),
        );

        // Repack switch is enabled by default
        final SwitchListTile repackSwitch = tester.widget<SwitchListTile>(
          find.byKey(CpuExecutionConfigCard.repackSwitchKey),
        );
        expect(repackSwitch.value, isTrue);
      },
    );

    testWidgets(
      'toggling thread priority to High dispatches CpuExecutionConfigPatch(priority: high)',
      (WidgetTester tester) async {
        final _FakeCpuExecutionGateway gateway = _FakeCpuExecutionGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: CpuExecutionConfigCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder highSegmentFinder = find.text('High (Realtime)');
        await tester.tap(highSegmentFinder);
        await tester.pumpAndSettle();

        expect(gateway.appliedCpuPatches, isNotEmpty);
        expect(
          gateway.appliedCpuPatches.last.priority,
          equals(CpuPriorityUi.high),
        );
      },
    );

    testWidgets(
      'toggling repack switch to false dispatches CpuExecutionConfigPatch(repack: false)',
      (WidgetTester tester) async {
        final _FakeCpuExecutionGateway gateway = _FakeCpuExecutionGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: CpuExecutionConfigCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder switchFinder =
            find.byKey(CpuExecutionConfigCard.repackSwitchKey);
        await tester.tap(switchFinder);
        await tester.pumpAndSettle();

        expect(gateway.appliedCpuPatches, isNotEmpty);
        expect(
          gateway.appliedCpuPatches.last.repack,
          isFalse,
        );
      },
    );

    testWidgets(
      'selecting decode threads dispatches CpuExecutionConfigPatch and round-trips to TOML',
      (WidgetTester tester) async {
        final _FakeCpuExecutionGateway gateway = _FakeCpuExecutionGateway(
          initialToml: '# System configuration\n[cpu]\npriority = "normal"\n',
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
                  child: CpuExecutionConfigCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder decodeDropdown =
            find.byKey(CpuExecutionConfigCard.decodeThreadsDropdownKey);
        await tester.tap(decodeDropdown);
        await tester.pumpAndSettle();

        // Select 4 threads from dropdown
        final Finder item4Finder = find.text('4 threads').last;
        await tester.tap(item4Finder);
        await tester.pumpAndSettle();

        expect(gateway.appliedCpuPatches, isNotEmpty);
        expect(gateway.appliedCpuPatches.last.threads, equals(4));

        final frb_config.ConfigOverviewDto snap = await gateway.snapshot();
        expect(snap.cpuConfig.threads, equals(4));
        expect(snap.tomlText, contains('threads = 4'));
        expect(snap.tomlText, contains('# System configuration'));
      },
    );

    testWidgets(
      'selecting Auto decode threads clears threads key in TOML and round-trips to null',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1600);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final _FakeCpuExecutionGateway gateway = _FakeCpuExecutionGateway(
          initialToml: '[cpu]\nthreads = 4\nthreads_batch = 8\n',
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
                  child: CpuExecutionConfigCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Open decode threads dropdown
        final Finder decodeDropdown =
            find.byKey(CpuExecutionConfigCard.decodeThreadsDropdownKey);
        await tester.tap(decodeDropdown);
        await tester.pumpAndSettle();

        // Drag dropdown list to scroll to top item (Auto)
        await tester.drag(find.text('4 threads').last, const Offset(0, 300));
        await tester.pumpAndSettle();

        // Select Auto from dropdown
        final Finder autoItem = find.text('Auto (recommended)').last;
        await tester.tap(autoItem);
        await tester.pumpAndSettle();

        expect(gateway.appliedCpuPatches, isNotEmpty);
        expect(gateway.appliedCpuPatches.last.clearThreads, isTrue);

        final frb_config.ConfigOverviewDto snap = await gateway.snapshot();
        expect(snap.cpuConfig.threads, isNull);
        expect(snap.tomlText, isNot(contains('threads = 4')));
        expect(snap.tomlText, contains('threads_batch = 8'));
      },
    );

    testWidgets(
      'selecting batch threads dispatches CpuExecutionConfigPatch and round-trips to TOML',
      (WidgetTester tester) async {
        final _FakeCpuExecutionGateway gateway = _FakeCpuExecutionGateway();
        addTearDown(gateway.dispose);

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: CpuExecutionConfigCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder batchDropdown =
            find.byKey(CpuExecutionConfigCard.batchThreadsDropdownKey);
        await tester.tap(batchDropdown);
        await tester.pumpAndSettle();

        // Select 8 threads from dropdown
        final Finder item8Finder = find.text('8 threads').last;
        await tester.tap(item8Finder);
        await tester.pumpAndSettle();

        expect(gateway.appliedCpuPatches, isNotEmpty);
        expect(gateway.appliedCpuPatches.last.threadsBatch, equals(8));

        final frb_config.ConfigOverviewDto snap = await gateway.snapshot();
        expect(snap.cpuConfig.threadsBatch, equals(8));
        expect(snap.tomlText, contains('threads_batch = 8'));
      },
    );

    test(
        'Gate R: setting threads = 0 or threadsBatch = 0 rejects with ArgumentError',
        () {
      // 1. ConfigCpuSectionDto bounds checks
      expect(
        () => ConfigCpuSectionDto.checked(threads: 0),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => ConfigCpuSectionDto(threads: 0).validate(),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => ConfigCpuSectionDto.validateBounds(threads: 0),
        throwsA(isA<ArgumentError>()),
      );

      expect(
        () => ConfigCpuSectionDto.checked(threadsBatch: 0),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => ConfigCpuSectionDto(threadsBatch: 0).validate(),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => ConfigCpuSectionDto.validateBounds(threadsBatch: 0),
        throwsA(isA<ArgumentError>()),
      );

      // 2. CpuExecutionConfigPatch bounds checks
      expect(
        () => CpuExecutionConfigPatch(threads: 0),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => CpuExecutionConfigPatch(threadsBatch: 0),
        throwsA(isA<ArgumentError>()),
      );

      // 3. Other bounds: negative or > 32
      expect(
        () => CpuExecutionConfigPatch(threads: -1),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => CpuExecutionConfigPatch(threads: 33),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => CpuExecutionConfigPatch(threadsBatch: -5),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => CpuExecutionConfigPatch(threadsBatch: 64),
        throwsA(isA<ArgumentError>()),
      );
      expect(
        () => CpuExecutionConfigPatch(pollUs: -100),
        throwsA(isA<ArgumentError>()),
      );

      // 4. Empty patch with no fields or clear flags rejects
      expect(
        () => CpuExecutionConfigPatch(),
        throwsA(isA<ArgumentError>()),
      );
    });

    test(
        'CpuExecutionConfigPatch structured JSON format matches flm-config expectations',
        () {
      final CpuExecutionConfigPatch p1 = CpuExecutionConfigPatch(threads: 4);
      expect(
        structuredConfigPatchJson(p1),
        equals(<String, Object?>{
          'kind': 'cpu_execution',
          'threads': <String, Object?>{'op': 'set', 'value': 4},
          'threads_batch': const <String, Object?>{'op': 'keep'},
          'poll_us': const <String, Object?>{'op': 'keep'},
        }),
      );

      final CpuExecutionConfigPatch p2 =
          CpuExecutionConfigPatch(clearThreads: true);
      expect(
        structuredConfigPatchJson(p2),
        equals(<String, Object?>{
          'kind': 'cpu_execution',
          'threads': const <String, Object?>{'op': 'clear'},
          'threads_batch': const <String, Object?>{'op': 'keep'},
          'poll_us': const <String, Object?>{'op': 'keep'},
        }),
      );

      final CpuExecutionConfigPatch p3 =
          CpuExecutionConfigPatch(threadsBatch: 8);
      expect(
        structuredConfigPatchJson(p3),
        equals(<String, Object?>{
          'kind': 'cpu_execution',
          'threads': const <String, Object?>{'op': 'keep'},
          'threads_batch': <String, Object?>{'op': 'set', 'value': 8},
          'poll_us': const <String, Object?>{'op': 'keep'},
        }),
      );

      final CpuExecutionConfigPatch p4 =
          CpuExecutionConfigPatch(priority: CpuPriorityUi.high);
      expect(
        structuredConfigPatchJson(p4),
        equals(<String, Object?>{
          'kind': 'cpu_execution',
          'threads': const <String, Object?>{'op': 'keep'},
          'threads_batch': const <String, Object?>{'op': 'keep'},
          'poll_us': const <String, Object?>{'op': 'keep'},
          'priority': 'high',
        }),
      );

      final CpuExecutionConfigPatch p5 = CpuExecutionConfigPatch(repack: false);
      expect(
        structuredConfigPatchJson(p5),
        equals(<String, Object?>{
          'kind': 'cpu_execution',
          'threads': const <String, Object?>{'op': 'keep'},
          'threads_batch': const <String, Object?>{'op': 'keep'},
          'poll_us': const <String, Object?>{'op': 'keep'},
          'repack': false,
        }),
      );

      final CpuExecutionConfigPatch pAll = CpuExecutionConfigPatch(
        threads: 4,
        threadsBatch: 8,
        priority: CpuPriorityUi.high,
        repack: false,
      );
      expect(
        structuredConfigPatchJson(pAll),
        equals(<String, Object?>{
          'kind': 'cpu_execution',
          'threads': <String, Object?>{'op': 'set', 'value': 4},
          'threads_batch': <String, Object?>{'op': 'set', 'value': 8},
          'poll_us': const <String, Object?>{'op': 'keep'},
          'priority': 'high',
          'repack': false,
        }),
      );
    });

    testWidgets(
      'ModelsBackendSettingsPage renders CpuExecutionConfigCard directly following EngineMoeConfigCard',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1200);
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

        // Scroll to find EngineMoeConfigCard and CpuExecutionConfigCard
        await tester.scrollUntilVisible(
          find.byKey(CpuExecutionConfigCard.cardKey),
          300.0,
          scrollable: find.byType(Scrollable).first,
        );
        await tester.pumpAndSettle();

        expect(find.byKey(EngineMoeConfigCard.cardKey), findsOneWidget);
        expect(find.byKey(CpuExecutionConfigCard.cardKey), findsOneWidget);

        final double moeTop =
            tester.getTopLeft(find.byKey(EngineMoeConfigCard.cardKey)).dy;
        final double cpuTop =
            tester.getTopLeft(find.byKey(CpuExecutionConfigCard.cardKey)).dy;
        expect(cpuTop, greaterThan(moeTop));
      },
    );
  });
}
