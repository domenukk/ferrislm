import 'dart:async';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/data/storage_retention_config_dto.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/agent_loop_tunables_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/notification_preferences_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/rust_config_overview_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/storage_retention_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/trajectory_maintenance_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/web_sandbox_config_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart' as frb_config;
import 'package:ferrislm_app/src/rust/api/personal_assistant.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

const String _kAuditDir = '/tmp/ferrislm_visual_audit';

class _FakeAuditConfigGateway implements SettingsConfigGateway {
  _FakeAuditConfigGateway({
    required String initialToml,
    required List<frb_config.ConfigProvenanceItemDto> initialProvenance,
  })  : _provenance = initialProvenance,
        _dto = _buildDto(initialToml, initialProvenance);

  final List<frb_config.ConfigProvenanceItemDto> _provenance;
  frb_config.ConfigOverviewDto _dto;
  final List<SettingsPatch> appliedPatches = <SettingsPatch>[];
  final StreamController<frb_config.ConfigOverviewDto> _updates =
      StreamController<frb_config.ConfigOverviewDto>.broadcast();

  static frb_config.ConfigOverviewDto _buildDto(
    String tomlText,
    List<frb_config.ConfigProvenanceItemDto> provenance,
  ) {
    final frb_config.ConfigOverviewDto base = TomlConfigMutator.defaultDto();
    return frb_config.ConfigOverviewDto(
      tomlText: tomlText,
      mcpJsonText: base.mcpJsonText,
      persistedPath: '/home/user/.config/flm/agent.toml',
      storeKind: 'native_filesystem',
      storeDescription: 'Filesystem (/home/user/.config/flm/agent.toml)',
      themeMode: base.themeMode,
      onboardingCompleted: true,
      settingsLastCategory: base.settingsLastCategory,
      workbenchLeftRailWidth: base.workbenchLeftRailWidth,
      defaultSessionMode: base.defaultSessionMode,
      ttsResponseMode: base.ttsResponseMode,
      defaultBackend: base.defaultBackend,
      remoteEndpoint: base.remoteEndpoint,
      remoteDefaultModel: base.remoteDefaultModel,
      remoteProvider: base.remoteProvider,
      remoteResolvedEndpoint: base.remoteResolvedEndpoint,
      remoteModels: base.remoteModels,
      maxContextLength: base.maxContextLength,
      allowedModels: base.allowedModels,
      allowAgentConfigEdit: base.allowAgentConfigEdit,
      enabledTools: base.enabledTools,
      mcpServers: base.mcpServers,
      autoresumePolicy: base.autoresumePolicy,
      temperature: base.temperature,
      topP: base.topP,
      maxOutputTokens: base.maxOutputTokens,
      seed: base.seed,
      activePreset: base.activePreset,
      microphonePermissionGranted: base.microphonePermissionGranted,
      backgroundServicePermissionGranted:
          base.backgroundServicePermissionGranted,
      provenance: provenance,
      extEntries: base.extEntries,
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

  @override
  Future<frb_config.ConfigOverviewDto> snapshot() async => _dto;

  @override
  Future<frb_config.ConfigOverviewDto> apply(SettingsPatch patch) async {
    appliedPatches.add(patch);
    if (patch is RawTomlPatch) {
      _dto = _buildDto(patch.toml, _provenance);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Stream<frb_config.ConfigOverviewDto> updates() => _updates.stream;
}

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
    'desktop': Size(1280, 1550),
    'tablet': Size(768, 1650),
    'phone': Size(390, 2150),
    'ultra_narrow': Size(320, 2350),
  };

  for (final MapEntry<String, Size> entry in viewports.entries) {
    final String vpName = entry.key;
    final Size vpSize = entry.value;

    testWidgets(
      'Visual audit: StorageRetention, TrajectoryMaintenance, and WebSandbox ($vpName)',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vpSize);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final _FakeAuditConfigGateway gateway = _FakeAuditConfigGateway(
          initialToml: '''
[storage]
encrypted = true
retention_days = 90
snapshot_interval_turns = 10

[session]
retention_days = 90
''',
          initialProvenance: const <frb_config.ConfigProvenanceItemDto>[
            frb_config.ConfigProvenanceItemDto(
              key: 'storage.retention_days',
              layer: 'user',
              sourceDetail: '~/.config/flm/agent.toml',
            ),
            frb_config.ConfigProvenanceItemDto(
              key: 'storage.snapshot_interval_turns',
              layer: 'workspace',
              sourceDetail: '.flm/agent.toml',
            ),
          ],
        );

        final GlobalKey boundaryKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                body: RepaintBoundary(
                  key: boundaryKey,
                  child: SingleChildScrollView(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        StorageRetentionCard(
                          gateway: gateway,
                          initialConfig: const ConfigStorageSectionDto(
                            isEncrypted: true,
                            retentionDays: 90,
                            snapshotIntervalTurns: 10,
                          ),
                        ),
                        const SizedBox(height: 16),
                        const TrajectoryMaintenanceCard(
                          initialConfig: TrajectoryMaintenanceConfig(
                            compressionMode:
                                TrajectoryCompressionMode.compactDeltasAndZlib,
                            compressAfterDays: 14,
                            artifactCleanupPolicy:
                                ArtifactCleanupPolicy.pruneOldVersions,
                            retentionDays: 90,
                            preserveBookmarkedConversations: true,
                          ),
                        ),
                        const SizedBox(height: 16),
                        const WebSandboxConfigCard(
                          initialConfig: WebSandboxConfigDto(
                            backendMode: 'auto',
                            cdpEndpoint: 'ws://127.0.0.1:9222/devtools/browser',
                            userDataDir: '.flm/browser-profile',
                            allowJsEval: false,
                            allowExternalNavigation: true,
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

        expect(find.byKey(StorageRetentionCard.cardKey), findsOneWidget);
        expect(find.byKey(TrajectoryMaintenanceCard.cardKey), findsOneWidget);
        expect(find.byKey(WebSandboxConfigCard.cardKey), findsOneWidget);

        await _capturePng(
          tester,
          boundaryKey,
          'storage_sandbox_and_maintenance_$vpName.png',
        );
      },
    );

    testWidgets(
      'Visual audit: NotificationPreferences, AgentLoopTunables, and RustConfigOverview ($vpName)',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(vpSize);
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final _FakeAuditConfigGateway gateway = _FakeAuditConfigGateway(
          initialToml: '''
[notifications]
os_notifications_on_decision = true
cli_terminal_bell_on_decision = false
in_app_decision_banners = true

[agent]
max_turn_steps = 45
tool_timeout_secs = 180
async_upgrade_threshold_ms = 6000
''',
          initialProvenance: const <frb_config.ConfigProvenanceItemDto>[
            frb_config.ConfigProvenanceItemDto(
              key: 'notifications.os_notifications_on_decision',
              layer: 'user',
              sourceDetail: '~/.config/flm/agent.toml',
            ),
            frb_config.ConfigProvenanceItemDto(
              key: 'notifications.cli_terminal_bell_on_decision',
              layer: 'workspace',
              sourceDetail: '.flm/agent.toml',
            ),
            frb_config.ConfigProvenanceItemDto(
              key: 'agent.max_turn_steps',
              layer: 'workspace',
              sourceDetail: '.flm/agent.toml',
            ),
            frb_config.ConfigProvenanceItemDto(
              key: 'agent.tool_timeout_secs',
              layer: 'user',
              sourceDetail: '~/.config/flm/agent.toml',
            ),
            frb_config.ConfigProvenanceItemDto(
              key: 'agent.async_upgrade_threshold_ms',
              layer: 'workspace',
              sourceDetail: '.flm/agent.toml',
            ),
          ],
        );

        final GlobalKey boundaryKey = GlobalKey();
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: Scaffold(
                body: RepaintBoundary(
                  key: boundaryKey,
                  child: SingleChildScrollView(
                    padding: const EdgeInsets.all(16),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      children: <Widget>[
                        NotificationPreferencesCard(
                          gateway: gateway,
                          initialConfig: const ConfigNotificationDto(
                            systemNotifications: true,
                            sound: false,
                            attentionBanner: true,
                          ),
                        ),
                        const SizedBox(height: 16),
                        AgentLoopTunablesCard(
                          gateway: gateway,
                          initialConfig: const ConfigAgentTunablesDto(
                            maxTurnSteps: 45,
                            toolTimeoutSecs: 180,
                            asyncUpgradeThresholdMs: 6000,
                          ),
                        ),
                        const SizedBox(height: 16),
                        const RustConfigOverviewCard(
                          configPath: '/home/user/.config/flm/agent.toml',
                          storeDescription:
                              'RedbTrajectoryStore (~/.local/share/flm/trajectories.redb)',
                          provenance: <String, String>{
                            'agent.max_turn_steps': 'workspace',
                            'storage.retention_days': 'user',
                            'engine.moe_slot_pool': 'default',
                            'sampling.temperature': 'default',
                          },
                          extEntries: <ConfigExtEntryUiModel>[
                            ConfigExtEntryUiModel(
                              key: 'plugin.github.webhook_timeout_ms',
                              valueDisplay: '5000',
                              isDeclared: true,
                            ),
                            ConfigExtEntryUiModel(
                              key: 'experimental.custom_flag',
                              valueDisplay: 'true',
                              isDeclared: false,
                            ),
                          ],
                          toml: '''
[agent]
max_turn_steps = 45
tool_timeout_secs = 180

[storage]
encrypted = true
retention_days = 90
''',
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

        expect(find.byKey(NotificationPreferencesCard.cardKey), findsOneWidget);
        expect(find.byKey(AgentLoopTunablesCard.cardKey), findsOneWidget);
        expect(find.byKey(RustConfigOverviewCard.cardKey), findsOneWidget);

        await _capturePng(
          tester,
          boundaryKey,
          'notifications_agent_loop_and_rust_config_$vpName.png',
        );
      },
    );
  }

  testWidgets(
    'Interactive regression: WebSandboxConfigCard save & dispose, TrajectoryMaintenanceCard compact dropdowns, and AgentLoopTunablesCard 320px steppers',
    (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(320, 2200));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      final _FakeAuditConfigGateway gateway = _FakeAuditConfigGateway(
        initialToml: '''
[notifications]
os_notifications_on_decision = true
cli_terminal_bell_on_decision = false
in_app_decision_banners = true

[agent]
max_turn_steps = 45
tool_timeout_secs = 180
async_upgrade_threshold_ms = 6000
''',
        initialProvenance: const <frb_config.ConfigProvenanceItemDto>[
          frb_config.ConfigProvenanceItemDto(
            key: 'agent.max_turn_steps',
            layer: 'workspace',
            sourceDetail: '.flm/agent.toml',
          ),
        ],
      );

      WebSandboxConfigDto? savedSandbox;
      TrajectoryMaintenanceConfig? updatedMaintenance;

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: Scaffold(
              body: SingleChildScrollView(
                padding: const EdgeInsets.all(16),
                child: Column(
                  children: <Widget>[
                    TrajectoryMaintenanceCard(
                      initialConfig: const TrajectoryMaintenanceConfig(
                        compressionMode:
                            TrajectoryCompressionMode.compactDeltasAndZlib,
                        compressAfterDays: 14,
                        artifactCleanupPolicy:
                            ArtifactCleanupPolicy.pruneOldVersions,
                        retentionDays: 90,
                        preserveBookmarkedConversations: true,
                      ),
                      onChanged: (TrajectoryMaintenanceConfig next) {
                        updatedMaintenance = next;
                      },
                    ),
                    const SizedBox(height: 16),
                    WebSandboxConfigCard(
                      initialConfig: const WebSandboxConfigDto(
                        backendMode: 'auto',
                        cdpEndpoint: 'ws://127.0.0.1:9222/devtools/browser',
                        userDataDir: '.flm/browser-profile',
                        allowJsEval: false,
                        allowExternalNavigation: true,
                      ),
                      onSave: (WebSandboxConfigDto dto) async {
                        savedSandbox = dto;
                      },
                    ),
                    const SizedBox(height: 16),
                    NotificationPreferencesCard(
                      gateway: gateway,
                      initialConfig: const ConfigNotificationDto(
                        systemNotifications: true,
                        sound: false,
                        attentionBanner: true,
                      ),
                    ),
                    const SizedBox(height: 16),
                    AgentLoopTunablesCard(
                      gateway: gateway,
                      initialConfig: const ConfigAgentTunablesDto(
                        maxTurnSteps: 45,
                        toolTimeoutSecs: 180,
                        asyncUpgradeThresholdMs: 6000,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verify compact DropdownButtons in TrajectoryMaintenanceCard are expanded
      final DropdownButton<CompressAgeThreshold> compressDropdown =
          tester.widget<DropdownButton<CompressAgeThreshold>>(
        find.byKey(TrajectoryMaintenanceCard.compressAgeDropdownKey),
      );
      expect(compressDropdown.isExpanded, isTrue);

      final DropdownButton<RetentionAgeThreshold> retentionDropdown =
          tester.widget<DropdownButton<RetentionAgeThreshold>>(
        find.byKey(TrajectoryMaintenanceCard.retentionAgeDropdownKey),
      );
      expect(retentionDropdown.isExpanded, isTrue);

      await tester.tap(
        find.byKey(TrajectoryMaintenanceCard.preserveBookmarkedSwitchKey),
      );
      await tester.pumpAndSettle();
      expect(updatedMaintenance?.preserveBookmarkedConversations, isFalse);

      // Verify WebSandboxConfigCard edits, save, and status message
      await tester.enterText(
        find.byKey(WebSandboxConfigCard.cdpUrlFieldKey),
        'ws://127.0.0.1:9333/devtools/browser',
      );
      await tester.tap(find.byKey(WebSandboxConfigCard.saveButtonKey));
      await tester.pumpAndSettle();
      expect(
        savedSandbox?.cdpEndpoint,
        'ws://127.0.0.1:9333/devtools/browser',
      );
      expect(find.byKey(WebSandboxConfigCard.statusTextKey), findsOneWidget);

      // Verify compact Reset button on NotificationPreferencesCard and AgentLoopTunablesCard
      expect(find.text('Reset'), findsNWidgets(2));

      // Unmount widget tree to verify WebSandboxConfigCard.dispose() cleans up controllers cleanly
      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pumpAndSettle();
    },
  );
}
