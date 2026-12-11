import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/agent_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/security_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/presentation/memory_budget_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L150.A.2 SettingsScreen IA & ConfigOverviewDto Parity', () {
    testWidgets(
      'renders SettingsScreen two-pane navigation and updates controls via typed ConfigOverviewDto',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 1600);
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

        // Verify Settings header and icon-only 48 dp Setup button.
        expect(find.text(StringConstants.settingsTitle), findsOneWidget);
        expect(find.text('Settings'), findsOneWidget);
        final Finder setupButton = find.byKey(
          const Key(AgentSettingsConstants.settingsLaunchOnboardingButtonKey),
        );
        expect(setupButton, findsOneWidget);
        final Size setupSize = tester.getSize(setupButton);
        expect(
          setupSize.width,
          greaterThanOrEqualTo(LayoutConstants.minTouchTargetSize),
        );
        expect(
          setupSize.height,
          greaterThanOrEqualTo(LayoutConstants.minTouchTargetSize),
        );
        expect(
          find.descendant(of: setupButton, matching: find.byType(Text)),
          findsNothing,
        );

        // Verify categories exist in the SettingsScreen category pane.
        for (final SettingsCategory cat in SettingsCategory.values) {
          expect(find.byKey(cat.tileKey), findsOneWidget);
        }

        // 1. Models & Backend: verify Memory & Hardware + Default Context Window controls
        await tester.tap(find.byKey(SettingsCategory.modelsAndBackend.tileKey));
        await tester.pumpAndSettle();

        await tester.ensureVisible(find.byKey(MemoryBudgetCard.cardKey));
        await tester.pumpAndSettle();

        expect(
          find.text(ToolActionConstants.memoryHardwareTitle),
          findsOneWidget,
        );
        expect(find.text('Memory & Hardware'), findsOneWidget);
        expect(
          find.byKey(MemoryBudgetCard.sliderKey),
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

        final Slider ramSlider = tester.widget<Slider>(
          find.byKey(MemoryBudgetCard.sliderKey),
        );
        final double targetSliderVal =
            ((ramSlider.min + ramSlider.max) / 2.0).clamp(
          ramSlider.min,
          ramSlider.max,
        );
        ramSlider.onChanged!(targetSliderVal);
        await tester.pumpAndSettle();
        expect(
          container.read(settingsProvider).customMaxRamBytes,
          isNotNull,
        );

        await tester.ensureVisible(
          find.text(StringConstants.contextWindowSectionTitle),
        );
        await tester.pumpAndSettle();
        expect(find.text('Default Context Window'), findsOneWidget);

        // 2. Tools & Agents: verify shell switches and interpreter dropdown
        await tester.tap(find.byKey(SettingsCategory.toolsAndAgents.tileKey));
        await tester.pumpAndSettle();

        await tester.ensureVisible(
          find.byKey(const Key('settings_shell_execution_card')),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('settings_shell_enabled_on_mobile')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('settings_shell_full_shell')),
          findsOneWidget,
        );

        await tester.tap(
          find.byKey(const Key('settings_shell_enabled_on_mobile')),
        );
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const Key('settings_shell_default_engine')),
        );
        await tester.pumpAndSettle();
        await tester.tap(find.text('Zsh').last);
        await tester.pumpAndSettle();

        // 3. Security & Privacy: verify session mode and privacy controls
        await tester.tap(
          find.byKey(SettingsCategory.securityAndPrivacy.tileKey),
        );
        await tester.pumpAndSettle();

        expect(
          find.text(SecuritySettingsConstants.privacyCardTitle),
          findsOneWidget,
        );
        expect(
          find.text(SecuritySettingsConstants.networkQuarantineTitle),
          findsOneWidget,
        );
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

        // Switch to anonymous execution mode
        await tester.ensureVisible(
          find.byKey(const Key('default_session_mode_anonymous')),
        );
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(const Key('default_session_mode_anonymous')),
        );
        await tester.pumpAndSettle();

        expect(
          container.read(agentConfigProvider).config.defaultMode,
          equals(SessionExecutionMode.anonymous),
        );

        final ConfigOverviewDto snapshot = await gateway.snapshot();
        expect(
          snapshot.defaultSessionMode,
          equals(ConfigSessionMode.anonymous),
        );
      },
    );
  });
}
