import 'dart:async';

import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/data/storage_retention_config_dto.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/developer_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/storage_retention_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/trajectory_maintenance_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart'
    hide ConfigStorageSectionDto;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeStorageRetentionGateway implements SettingsConfigGateway {
  _FakeStorageRetentionGateway({
    String initialToml = 'schema_version = 1\n',
  }) : _dto = _buildDto(initialToml);

  ConfigOverviewDto _dto;
  final List<RawTomlPatch> appliedRawTomlPatches = <RawTomlPatch>[];
  final StreamController<ConfigOverviewDto> _updates =
      StreamController<ConfigOverviewDto>.broadcast();

  ConfigOverviewDto get currentDto => _dto;

  static ConfigOverviewDto _buildDto(String tomlText) {
    final ConfigOverviewDto base = TomlConfigMutator.defaultDto();
    return ConfigOverviewDto(
      tomlText: tomlText,
      mcpJsonText: base.mcpJsonText,
      persistedPath: '/tmp/agent.toml',
      storeKind: 'native_filesystem',
      storeDescription: 'Filesystem (/tmp/agent.toml)',
      themeMode: base.themeMode,
      onboardingCompleted: true,
      settingsLastCategory: base.settingsLastCategory,
      workbenchLeftRailWidth: base.workbenchLeftRailWidth,
      defaultSessionMode: ConfigSessionMode.standard,
      ttsResponseMode: 'when_input_was_stt',
      defaultBackend: 'local',
      remoteEndpoint: base.remoteEndpoint,
      remoteDefaultModel: base.remoteDefaultModel,
      remoteProvider: base.remoteProvider,
      remoteResolvedEndpoint: base.remoteResolvedEndpoint,
      remoteModels: base.remoteModels,
      maxContextLength: base.maxContextLength,
      allowedModels: const <String>[],
      allowAgentConfigEdit: false,
      enabledTools: const <ConfigToolEntryDto>[],
      mcpServers: const <ConfigMcpServerEntryDto>[],
      autoresumePolicy: 'resume_prompt',
      temperature: 0.7,
      topP: 0.9,
      maxOutputTokens: 2048,
      seed: base.seed,
      activePreset: 'assistant',
      microphonePermissionGranted: false,
      backgroundServicePermissionGranted: false,
      provenance: const <ConfigProvenanceItemDto>[
        ConfigProvenanceItemDto(
          key: 'storage.retention_days',
          layer: 'user',
          sourceDetail: '/tmp/agent.toml',
        ),
        ConfigProvenanceItemDto(
          key: 'storage.snapshot_interval_turns',
          layer: 'workspace',
          sourceDetail: '.flm/agent.toml',
        ),
      ],
      extEntries: const <ConfigExtEntryDto>[],
      activeModelTiers: base.activeModelTiers,
      subagentRoleTiers: base.subagentRoleTiers,
      orchestratorSubagentMode: base.orchestratorSubagentMode,
      shell: base.shell,
      trajectoryMaintenance: base.trajectoryMaintenance,
      pythonSandbox: base.pythonSandbox,
      policy: base.policy,
      sandbox: base.sandbox,
      scheduling: base.scheduling,
      wgpuShaderBounds: base.wgpuShaderBounds,
      engineMoe: base.engineMoe,
      agentTunables: base.agentTunables,
    );
  }

  void updateToml(String tomlText) {
    _dto = _buildDto(tomlText);
    _updates.add(_dto);
  }

  @override
  Future<ConfigOverviewDto> snapshot() async => _dto;

  @override
  Future<ConfigOverviewDto> apply(SettingsPatch patch) async {
    if (patch is RawTomlPatch) {
      appliedRawTomlPatches.add(patch);
      _dto = _buildDto(patch.toml);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Stream<ConfigOverviewDto> updates() => _updates.stream;
}

Widget _wrapCard(_FakeStorageRetentionGateway gateway) {
  return ProviderScope(
    overrides: <Override>[
      settingsConfigGatewayProvider.overrideWithValue(gateway),
    ],
    child: const MaterialApp(
      home: Scaffold(
        body: SingleChildScrollView(
          child: StorageRetentionCard(),
        ),
      ),
    ),
  );
}

void main() {
  group('StorageRetentionCard (L150.F.2)', () {
    testWidgets(
      'renders StorageRetentionCard in DeveloperSettingsPage right after TrajectoryMaintenanceCard',
      (WidgetTester tester) async {
        final _FakeStorageRetentionGateway gateway =
            _FakeStorageRetentionGateway();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: DeveloperSettingsPage(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder trajectoryFinder = find.byType(TrajectoryMaintenanceCard);
        final Finder storageRetentionFinder = find.byType(StorageRetentionCard);

        expect(trajectoryFinder, findsOneWidget);
        expect(storageRetentionFinder, findsOneWidget);
        expect(
          find.text(TrajectoryMaintenanceCardConstants.title),
          findsOneWidget,
        );
        expect(
          find.text(StorageRetentionCard.headerTitle),
          findsOneWidget,
        );
        expect(find.text('Snapshot Cadence & Encryption'), findsOneWidget);
        // Shadowed retention chips removed so TrajectoryMaintenanceCard is sole SSoT.
        expect(
          find.byKey(StorageRetentionCard.retentionDaysSelectorKey),
          findsNothing,
        );

        final Offset trajectoryTopLeft = tester.getTopLeft(trajectoryFinder);
        final Offset storageRetentionTopLeft =
            tester.getTopLeft(storageRetentionFinder);
        expect(
          storageRetentionTopLeft.dy,
          greaterThan(trajectoryTopLeft.dy),
        );
      },
    );

    testWidgets(
      'omits shadowed retention chips and round-trips Every 10 turns snapshot cadence to agent.toml while preserving existing retention and encryption',
      (WidgetTester tester) async {
        final _FakeStorageRetentionGateway gateway =
            _FakeStorageRetentionGateway(
          initialToml:
              'schema_version = 1\n[storage]\nencrypted = true\nretention_days = 30\n',
        );
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        expect(
          find.byKey(StorageRetentionCard.encryptionBadgeKey),
          findsOneWidget,
        );
        expect(
          find.text(StorageRetentionCard.encryptedBadgeLabel),
          findsOneWidget,
        );
        expect(
          find.byKey(StorageRetentionCard.retentionDaysSelectorKey),
          findsNothing,
        );
        expect(
          find.byKey(StorageRetentionCard.snapshotCadenceSelectorKey),
          findsOneWidget,
        );

        // Select Every 10 turns snapshot cadence
        await tester.tap(find.byKey(StorageRetentionCard.snapshot10tKey));
        await tester.pumpAndSettle();

        expect(gateway.appliedRawTomlPatches, hasLength(1));
        final String persistedToml = gateway.currentDto.tomlText;
        expect(persistedToml, contains('[storage]'));
        expect(persistedToml, contains('retention_days = 30'));
        expect(persistedToml, contains('snapshot_interval_turns = 10'));
        expect(persistedToml, contains('encrypted = true'));
        expect(persistedToml, contains('[session]'));

        final ConfigStorageSectionDto resolved =
            gateway.currentDto.storageRetention;
        expect(resolved.retentionDays, 30);
        expect(resolved.snapshotIntervalTurns, 10);
        expect(resolved.isEncrypted, isTrue);

        final ChoiceChip snapshot10tChip = tester.widget<ChoiceChip>(
          find.byKey(StorageRetentionCard.snapshot10tKey),
        );
        expect(snapshot10tChip.selected, isTrue);
      },
    );

    testWidgets(
      'displays Unencrypted Store badge when [storage].encrypted is false and cycles 5t / 10t / 20t snapshot presets while preserving [session] retention_days',
      (WidgetTester tester) async {
        final _FakeStorageRetentionGateway gateway =
            _FakeStorageRetentionGateway(
          initialToml: 'schema_version = 1\n[session]\nretention_days = 90\n',
        );
        await tester.pumpWidget(_wrapCard(gateway));
        await tester.pumpAndSettle();

        expect(
          find.text(StorageRetentionCard.unencryptedBadgeLabel),
          findsOneWidget,
        );
        expect(find.text('Unencrypted Store'), findsOneWidget);
        expect(
          find.byKey(StorageRetentionCard.retentionDaysSelectorKey),
          findsNothing,
        );

        await tester.tap(find.byKey(StorageRetentionCard.snapshot5tKey));
        await tester.pumpAndSettle();
        expect(gateway.currentDto.storageRetention.snapshotIntervalTurns, 5);
        expect(gateway.currentDto.storageRetention.retentionDays, 90);

        await tester.tap(find.byKey(StorageRetentionCard.snapshot20tKey));
        await tester.pumpAndSettle();
        expect(gateway.currentDto.storageRetention.snapshotIntervalTurns, 20);
        expect(gateway.currentDto.storageRetention.retentionDays, 90);
      },
    );

    test(
      'Gate R: setting negative retention days (-1 or -7) fails validation and throws FormatException',
      () {
        expect(
          ConfigStorageSectionDto.validate(retentionDays: -1),
          equals('retention_days must be >= 0 (0 = keep forever)'),
        );
        expect(
          ConfigStorageSectionDto.validate(retentionDays: -7),
          equals('retention_days must be >= 0 (0 = keep forever)'),
        );
        expect(
          ConfigStorageSectionDto.validate(
            retentionDays: 30,
            snapshotIntervalTurns: 0,
          ),
          equals('snapshot_interval_turns must be >= 1'),
        );

        expect(
          () => StorageRetentionConfigPatch(retentionDays: -1),
          throwsA(isA<FormatException>()),
        );
        expect(
          () => StorageRetentionConfigPatch(
            retentionDays: -7,
            snapshotIntervalTurns: 10,
          ),
          throwsA(isA<FormatException>()),
        );
        expect(
          () => ConfigStorageSectionDto.applyToToml(
            'schema_version = 1\n',
            retentionDays: -1,
            snapshotIntervalTurns: 10,
          ),
          throwsA(isA<FormatException>()),
        );
      },
    );
  });
}
