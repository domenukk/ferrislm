import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/security_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/presentation/memory_budget_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_category_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L150.A.2 SettingsScreen Two-Pane Navigation', () {
    testWidgets(
      'navigates across all two-pane categories and updates selected page content',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1024);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            secureTokenStorageProvider.overrideWithValue(
              KeystoreSecureTokenStorage(
                forceVolatileTestMode: true,
                customMasterKey: Uint8List.fromList(
                  List<int>.filled(32, 0x5A),
                ),
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container.read(settingsProvider.notifier).initialLoad;

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: SettingsScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify two-pane layout container is present
        expect(
          find.byKey(const Key('settings_category_left_pane')),
          findsOneWidget,
        );

        // Verify all 6 canonical SettingsCategory tiles exist
        for (final SettingsCategory category in SettingsCategory.values) {
          expect(find.byKey(category.tileKey), findsOneWidget);
        }

        // 1. Initial page is Appearance
        expect(
          container.read(settingsCategoryProvider),
          equals(SettingsCategory.appearance),
        );
        expect(
          find.text(StringConstants.appearanceSectionTitle),
          findsOneWidget,
        );

        // 2. Navigate to Models & Backend
        await tester.tap(find.byKey(SettingsCategory.modelsAndBackend.tileKey));
        await tester.pumpAndSettle();
        expect(
          container.read(settingsCategoryProvider),
          equals(SettingsCategory.modelsAndBackend),
        );
        expect(
          find.byKey(MemoryBudgetCard.cardKey),
          findsOneWidget,
        );
        expect(
          find.text(ToolActionConstants.memoryHardwareTitle),
          findsOneWidget,
        );
        expect(find.text('Memory & Hardware'), findsOneWidget);
        expect(
          find.byKey(const Key('memory_budget_slider')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('settings_allowed_models_card')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('settings_resources_max_rss_gib')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('settings_resources_vram_headroom_mib')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('settings_resources_class_s_chunk_size')),
          findsNothing,
        );

        // 3. Navigate to Assistant
        await tester.tap(find.byKey(SettingsCategory.assistant.tileKey));
        await tester.pumpAndSettle();
        expect(
          container.read(settingsCategoryProvider),
          equals(SettingsCategory.assistant),
        );
        expect(find.text(StringConstants.presetSectionTitle), findsOneWidget);

        // 4. Navigate to Tools & Agents
        await tester.tap(find.byKey(SettingsCategory.toolsAndAgents.tileKey));
        await tester.pumpAndSettle();
        expect(
          container.read(settingsCategoryProvider),
          equals(SettingsCategory.toolsAndAgents),
        );
        expect(
          find.byKey(const Key('settings_shell_execution_card')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('settings_shell_enabled_on_mobile')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('settings_shell_full_shell')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('settings_shell_default_engine')),
          findsOneWidget,
        );

        // 5. Navigate to Security & Privacy
        await tester.tap(
          find.byKey(SettingsCategory.securityAndPrivacy.tileKey),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(settingsCategoryProvider),
          equals(SettingsCategory.securityAndPrivacy),
        );
        expect(
          find.byKey(const Key('settings_default_session_mode_card')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('settings_privacy_redaction_card')),
          findsOneWidget,
        );
        expect(
          find.text(SecuritySettingsConstants.privacyCardTitle),
          findsOneWidget,
        );
        expect(find.text('Privacy & Network'), findsOneWidget);
        expect(
          find.text(SecuritySettingsConstants.networkQuarantineTitle),
          findsOneWidget,
        );
        expect(find.text('Block Local Network Access'), findsOneWidget);
        expect(
          find.byKey(const Key('settings_privacy_redact_secrets_in_logs')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('settings_microphone_permission_switch')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('settings_privacy_network_quarantine_strict')),
          findsOneWidget,
        );

        // 6. Navigate to Developer
        await tester.tap(find.byKey(SettingsCategory.developer.tileKey));
        await tester.pumpAndSettle();
        expect(
          container.read(settingsCategoryProvider),
          equals(SettingsCategory.developer),
        );
        expect(find.text(StringConstants.demoModeTitle), findsOneWidget);
      },
    );

    testWidgets(
      'phone layout renders category list and pushes category screen upon tap',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            settingsConfigGatewayProvider.overrideWithValue(gateway),
            secureTokenStorageProvider.overrideWithValue(
              KeystoreSecureTokenStorage(
                forceVolatileTestMode: true,
                customMasterKey: Uint8List.fromList(
                  List<int>.filled(32, 0x5A),
                ),
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await container.read(settingsProvider.notifier).initialLoad;

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: SettingsScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Two-pane container not present on compact phone screen
        expect(
          find.byKey(const Key('settings_category_left_pane')),
          findsNothing,
        );

        // Tap Security & Privacy to push category screen
        await tester.tap(
          find.byKey(SettingsCategory.securityAndPrivacy.tileKey),
        );
        await tester.pumpAndSettle();

        expect(find.byType(SettingsCategoryScreen), findsOneWidget);
        expect(
          find.byKey(const Key('settings_default_session_mode_card')),
          findsOneWidget,
        );
      },
    );
  });
}
