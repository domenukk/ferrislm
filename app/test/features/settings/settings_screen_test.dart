import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/utils/platform_utils.dart';
import 'package:ferrislm_app/src/features/settings/presentation/backend_picker.dart';
import 'package:ferrislm_app/src/features/settings/presentation/permission_policy_manager.dart';
import 'package:ferrislm_app/src/features/settings/presentation/preset_manager.dart';
import 'package:ferrislm_app/src/features/settings/presentation/privacy_statement_dialog.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/storage_gauge.dart';

void main() {
  group('L18.14 Settings & Backend Configuration Tests', () {
    test('PlatformUtils.isValidTlsEndpoint enforces strict TLS rules', () {
      // Loopback allowed over HTTP / WS
      expect(PlatformUtils.isValidTlsEndpoint('http://localhost:8080'), isTrue);
      expect(PlatformUtils.isValidTlsEndpoint('http://127.0.0.1:8080'), isTrue);
      expect(PlatformUtils.isValidTlsEndpoint('http://[::1]:8080'), isTrue);
      expect(
        PlatformUtils.isValidTlsEndpoint('ws://localhost:8080/ws'),
        isTrue,
      );

      // Non-loopback strictly requires HTTPS / WSS
      expect(PlatformUtils.isValidTlsEndpoint('http://api.flm.org'), isFalse);
      expect(
        PlatformUtils.isValidTlsEndpoint('http://192.168.1.10:8080'),
        isFalse,
      );
      expect(PlatformUtils.isValidTlsEndpoint('https://api.flm.org'), isTrue);
      expect(PlatformUtils.isValidTlsEndpoint('wss://api.flm.org/ws'), isTrue);
      expect(PlatformUtils.isValidTlsEndpoint('ftp://api.flm.org'), isFalse);
      expect(PlatformUtils.isValidTlsEndpoint(''), isFalse);
    });

    testWidgets(
      'BackendPicker shows error when non-TLS remote URL is entered',
      (tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: BackendPicker(
                  isRemote: true,
                  remoteUrl: 'http://remote-server.com',
                  bearerToken: '',
                  onToggleRemote: (_) {},
                  onUrlChanged: (_) {},
                  onTokenChanged: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.tlsRequiredError), findsOneWidget);
      },
    );

    testWidgets('PresetManager allows selecting different system presets', (
      tester,
    ) async {
      String? selectedPreset;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: PresetManager(
              activePreset: 'default',
              availablePresets: const ['default', 'coder', 'creative'],
              onSelectPreset: (p) => selectedPreset = p,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('Default'), findsOneWidget);
      expect(find.text('Coder'), findsOneWidget);
      expect(find.text('Creative'), findsOneWidget);

      await tester.tap(find.text('Coder'));
      expect(selectedPreset, equals('coder'));
    });

    testWidgets('PermissionPolicyManager renders permission switches', (
      tester,
    ) async {
      String? toggledTool;
      bool? toggledAllowed;

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: PermissionPolicyManager(
              permissions: const {'web_search': true, 'shell_exec': false},
              onTogglePermission: (tool, allowed) {
                toggledTool = tool;
                toggledAllowed = allowed;
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('web_search'), findsOneWidget);
      expect(find.text('shell_exec'), findsOneWidget);

      await tester.tap(find.widgetWithText(SwitchListTile, 'shell_exec'));
      expect(toggledTool, equals('shell_exec'));
      expect(toggledAllowed, isTrue);
    });

    testWidgets('StorageGauge displays formatted bytes and clear button', (
      tester,
    ) async {
      var cleared = false;
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: StorageGauge(
              usedBytes: 1024 * 1024 * 512, // 512 MB
              onClearCache: () => cleared = true,
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text('512.0 MB'), findsOneWidget);
      expect(find.text(StringConstants.clearCacheButton), findsOneWidget);

      await tester.tap(find.text(StringConstants.clearCacheButton));
      expect(cleared, isTrue);
    });

    testWidgets('PrivacyStatementDialog displays privacy policy', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (ctx) => FilledButton(
                onPressed: () => PrivacyStatementDialog.show(ctx),
                child: const Text('Open Privacy'),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('Open Privacy'));
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.privacySectionTitle), findsOneWidget);
      expect(find.text(StringConstants.privacyBody), findsOneWidget);
      expect(find.text('OK'), findsOneWidget);

      await tester.tap(find.text('OK'));
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.privacyBody), findsNothing);
    });

    testWidgets(
      'SettingsScreen two-pane shell lists every category and swaps pages',
      (tester) async {
        tester.view.physicalSize = const Size(1024, 1600);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          const ProviderScope(child: MaterialApp(home: SettingsScreen())),
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.settingsTitle), findsOneWidget);
        for (final SettingsCategory category in SettingsCategory.values) {
          expect(find.byKey(category.tileKey), findsOneWidget);
        }
        // Appearance is the default page.
        expect(
          find.text(StringConstants.appearanceSectionTitle),
          findsOneWidget,
        );

        await tester.tap(find.byKey(SettingsCategory.modelsAndBackend.tileKey));
        await tester.pumpAndSettle();
        expect(find.text(StringConstants.backendSectionTitle), findsOneWidget);
        expect(find.text(StringConstants.appearanceSectionTitle), findsNothing);

        await tester.tap(find.byKey(SettingsCategory.assistant.tileKey));
        await tester.pumpAndSettle();
        expect(find.text(StringConstants.presetSectionTitle), findsOneWidget);

        await tester.tap(find.byKey(SettingsCategory.toolsAndAgents.tileKey));
        await tester.pumpAndSettle();
        expect(
          find.text(StringConstants.mcpServersSectionTitle),
          findsOneWidget,
        );
        // No config store is wired in this shell test, so the snapshot never arrives and the
        // built-in tools card stays behind the SettingsLoadState gate.
        expect(
          find.byKey(const Key('agent_tools_config_pending')),
          findsOneWidget,
        );
        expect(
          find.text(StringConstants.builtInToolsSectionTitle),
          findsNothing,
        );

        await tester.tap(
          find.byKey(SettingsCategory.securityAndPrivacy.tileKey),
        );
        await tester.pumpAndSettle();
        expect(
          find.text(StringConstants.defaultSessionModeTitle),
          findsOneWidget,
        );

        await tester.tap(find.byKey(SettingsCategory.developer.tileKey));
        await tester.pumpAndSettle();
        expect(find.text(StringConstants.demoModeTitle), findsOneWidget);
      },
    );

    testWidgets('SettingsScreen on a phone pushes the category page', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(
        const ProviderScope(child: MaterialApp(home: SettingsScreen())),
      );
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.appearanceSectionTitle), findsNothing);
      await tester.tap(find.byKey(SettingsCategory.appearance.tileKey));
      await tester.pumpAndSettle();

      expect(find.byType(SettingsCategoryScreen), findsOneWidget);
      expect(find.text(StringConstants.appearanceSectionTitle), findsOneWidget);
    });
  });
}
