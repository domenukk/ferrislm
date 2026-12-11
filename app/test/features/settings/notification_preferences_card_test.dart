import 'dart:async';

import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/appearance_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/notification_preferences_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart'
    hide ConfigNotificationDto;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _FakeNotificationSettingsGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _FakeNotificationSettingsGateway({
    ConfigNotificationDto initialPrefs = const ConfigNotificationDto(),
  }) : _dto = _buildDto(initialPrefs);

  ConfigOverviewDto _dto;
  final List<NotificationSettingsPatch> appliedNotificationPatches =
      <NotificationSettingsPatch>[];
  final StreamController<ConfigOverviewDto> _updates =
      StreamController<ConfigOverviewDto>.broadcast();

  static ConfigOverviewDto _buildDto(ConfigNotificationDto prefs) {
    final String tomlText = prefs.applyToTomlText('');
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
          key: 'notifications.os_notifications_on_decision',
          layer: 'user',
          sourceDetail: '/tmp/agent.toml',
        ),
        ConfigProvenanceItemDto(
          key: 'notifications.cli_terminal_bell_on_decision',
          layer: 'workspace',
          sourceDetail: '.flm/agent.toml',
        ),
        ConfigProvenanceItemDto(
          key: 'notifications.in_app_decision_banners',
          layer: 'default',
          sourceDetail: null,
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

  @override
  Future<ConfigOverviewDto> snapshot() async => _dto;

  @override
  Future<ConfigOverviewDto> apply(SettingsPatch patch) async {
    if (patch is RawTomlPatch) {
      final ConfigNotificationDto parsed =
          ConfigNotificationDto.fromTomlText(patch.toml);
      _dto = _buildDto(parsed);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Future<ConfigOverviewDto> handleTierPatch(dynamic patch) async {
    if (patch is NotificationSettingsPatch) {
      appliedNotificationPatches.add(patch);
      _dto = _buildDto(patch.toDto());
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Stream<ConfigOverviewDto> updates() => _updates.stream;
}

Widget _wrapAppearancePage(
  _FakeNotificationSettingsGateway gateway,
  NotificationCoordinator coordinator,
) {
  return ProviderScope(
    overrides: <Override>[
      settingsConfigGatewayProvider.overrideWithValue(gateway),
      notificationCoordinatorProvider.overrideWith((ref) => coordinator),
    ],
    child: const MaterialApp(
      home: Scaffold(
        body: AppearanceSettingsPage(),
      ),
    ),
  );
}

void main() {
  group('NotificationPreferencesCard (L150.C.1)', () {
    testWidgets(
      'renders NotificationPreferencesCard as Notifications with system & banner switches, omits no-op sound toggle, and shows provenance badges',
      (WidgetTester tester) async {
        final _FakeNotificationSettingsGateway gateway =
            _FakeNotificationSettingsGateway();
        final NotificationCoordinator coordinator = NotificationCoordinator();

        await tester.pumpWidget(_wrapAppearancePage(gateway, coordinator));
        await tester.pumpAndSettle();

        expect(
          find.byKey(NotificationPreferencesCard.cardKey),
          findsOneWidget,
        );
        expect(
          find.text(NotificationPreferencesCardConstants.cardTitle),
          findsOneWidget,
        );
        expect(find.text('Notifications'), findsOneWidget);
        expect(find.text('Notifications & Sound'), findsNothing);

        // No-op sound switch is cleanly removed from the card UI.
        expect(
          find.byKey(NotificationPreferencesCard.soundSwitchKey),
          findsNothing,
        );

        final SwitchListTile sysTile = tester.widget<SwitchListTile>(
          find.byKey(NotificationPreferencesCard.systemSwitchKey),
        );
        final SwitchListTile bannerTile = tester.widget<SwitchListTile>(
          find.byKey(NotificationPreferencesCard.bannerSwitchKey),
        );
        expect(sysTile.value, isTrue);
        expect(bannerTile.value, isTrue);

        expect(coordinator.state.systemNotificationsEnabled, isTrue);
        expect(coordinator.state.attentionBannerEnabled, isTrue);

        expect(find.text('user'), findsOneWidget);
        expect(find.text('default'), findsNothing);
      },
    );

    testWidgets(
      'toggling system and banner switches updates NotificationCoordinator, persists [notifications] in agent.toml, and supports Reset Defaults',
      (WidgetTester tester) async {
        final _FakeNotificationSettingsGateway gateway =
            _FakeNotificationSettingsGateway();
        final NotificationCoordinator coordinator = NotificationCoordinator();

        await tester.pumpWidget(_wrapAppearancePage(gateway, coordinator));
        await tester.pumpAndSettle();

        expect(
          find.byKey(NotificationPreferencesCard.soundSwitchKey),
          findsNothing,
        );

        // Toggle System Notifications off in UI.
        await tester.tap(
          find.byKey(NotificationPreferencesCard.systemSwitchKey),
        );
        await tester.pumpAndSettle();
        expect(coordinator.state.systemNotificationsEnabled, isFalse);
        expect(gateway.appliedNotificationPatches, hasLength(1));
        expect(
          gateway.appliedNotificationPatches.last.systemNotifications,
          isFalse,
        );
        expect(
          gateway.appliedNotificationPatches.last.attentionBanner,
          isTrue,
        );

        // Toggle In-App Banners off as well.
        await tester.tap(
          find.byKey(NotificationPreferencesCard.bannerSwitchKey),
        );
        await tester.pumpAndSettle();
        expect(coordinator.state.attentionBannerEnabled, isFalse);

        final ConfigOverviewDto mutedDto = await gateway.snapshot();
        expect(mutedDto.tomlText, contains('[notifications]'));
        expect(
          mutedDto.tomlText,
          contains('os_notifications_on_decision = false'),
        );
        expect(
          mutedDto.tomlText,
          contains('in_app_decision_banners = false'),
        );

        // Reset defaults restores both active notification flags to true.
        await tester.tap(
          find.byKey(NotificationPreferencesCard.resetDefaultsKey),
        );
        await tester.pumpAndSettle();

        expect(coordinator.state.systemNotificationsEnabled, isTrue);
        expect(coordinator.state.attentionBannerEnabled, isTrue);

        // Coordinator sound suppression state still operates deterministically.
        expect(coordinator.playCompletionChime(), isTrue);
        expect(coordinator.state.completionChimeCount, 1);
        coordinator.updatePreferences(sound: false);
        expect(coordinator.playCompletionChime(), isFalse);
        expect(coordinator.state.completionChimeCount, 1);
      },
    );

    test(
      'NotificationSettingsPatch wire policy and TOML roundtrip',
      () {
        final NotificationSettingsPatch patch =
            SettingsNotificationPatch.notificationSettings(
          systemNotifications: false,
          sound: false,
          attentionBanner: true,
        );
        expect(
          structuredConfigPatchJson(patch),
          equals(<String, Object?>{
            'kind': 'notification_settings',
            'system_notifications': false,
            'sound': false,
            'attention_banner': true,
          }),
        );
        final String toml =
            patch.toDto().applyToTomlText('schema_version = 1\n');
        final ConfigNotificationDto roundtripped =
            ConfigNotificationDto.fromTomlText(toml);
        expect(roundtripped.systemNotifications, isFalse);
        expect(roundtripped.sound, isFalse);
        expect(roundtripped.attentionBanner, isTrue);
      },
    );
  });
}
