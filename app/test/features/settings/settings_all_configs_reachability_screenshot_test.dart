import '../../support/test_fonts.dart';
import 'dart:io';
import 'dart:ui' as ui;

import 'package:ferrislm_app/src/core/constants/security_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/model/presentation/cloud_tier_controls.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/presentation/memory_budget_card.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'recording_config_gateway.dart';

String get _artifactScreenshotDir =>
    Platform.environment['FLM_SCREENSHOT_DIR'] ?? Directory.systemTemp.path;

Future<void> _loadTestFonts() => loadRealTestFonts();

Future<void> _capturePng(
  WidgetTester tester,
  GlobalKey boundaryKey,
  String filename,
) async {
  await tester.pump();
  await tester.runAsync(() async {
    final Directory dir = Directory(_artifactScreenshotDir);
    if (!dir.existsSync()) {
      dir.createSync(recursive: true);
    }
    final RenderRepaintBoundary boundary = boundaryKey.currentContext!
        .findRenderObject()! as RenderRepaintBoundary;
    final ui.Image image = await boundary.toImage(pixelRatio: 1.5);
    final ByteData? byteData =
        await image.toByteData(format: ui.ImageByteFormat.png);
    image.dispose();
    if (byteData != null) {
      final File outFile = File('$_artifactScreenshotDir/$filename');
      await outFile.writeAsBytes(byteData.buffer.asUint8List(), flush: true);
    }
  });
}

void main() {
  setUpAll(() async {
    await _loadTestFonts();
  });

  testWidgets(
    'Every app setting and configuration is reachable across Chat and all 6 Settings categories with visual screenshot verification',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1400, 1100);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final RecordingConfigGateway gateway = RecordingConfigGateway(
        current: copyDto(
          baseConfigDto,
          defaultBackend: 'local',
          remoteEndpoint: 'https://generativelanguage.googleapis.com',
          allowedModels: const <String>[
            'mock-35b-multimodal',
            'mock-8b-text',
          ],
        ),
      );
      final ProviderContainer container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(MockBackendService()),
          settingsProvider.overrideWith(
            (ref) => ConfigProjectionNotifier(gateway: gateway),
          ),
        ],
      );
      addTearDown(container.dispose);

      await container.read(settingsProvider.notifier).initialLoad;

      final GlobalKey repaintKey = GlobalKey();

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: RepaintBoundary(
            key: repaintKey,
            child: MaterialApp(
              debugShowCheckedModeBanner: false,
              theme: AppTheme.dark(),
              home: const AdaptiveScaffold(),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Verify quick-access Tune Assistant pill & single NavigationRail Settings action (zero duplicate gear in AppBar)
      expect(
        find.byKey(const Key('chat_appbar_tune_assistant_button')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('chat_appbar_open_settings_button')),
        findsNothing,
      );
      final Finder navRailSettingsButton = find.descendant(
        of: find.byType(NavigationRail),
        matching: find.byIcon(Icons.settings_outlined),
      );
      expect(navRailSettingsButton, findsOneWidget);

      // Tap chat_appbar_tune_assistant_button to open Persona & Sampling sheet right from Chat
      await tester.tap(
        find.byKey(const Key('chat_appbar_tune_assistant_button')),
      );
      await tester.pumpAndSettle();
      expect(find.text(StringConstants.tuneAssistantTitle), findsOneWidget);
      await _capturePng(
        tester,
        repaintKey,
        'settings_01_chat_persona_and_sampling_sheet.png',
      );

      // Close sheet and tap NavigationRail Settings button to jump to SettingsScreen
      Navigator.of(tester.element(find.byType(AdaptiveScaffold))).pop();
      await tester.pumpAndSettle();

      await tester.tap(navRailSettingsButton);
      await tester.pumpAndSettle();

      // 2. Category 1: Appearance
      await tester.tap(find.byKey(SettingsCategory.appearance.tileKey));
      await tester.pumpAndSettle();
      expect(find.text(StringConstants.appearanceSectionTitle), findsOneWidget);
      expect(
        find.byKey(const Key('appearance_workspace_layout_card')),
        findsOneWidget,
      );
      await _capturePng(
        tester,
        repaintKey,
        'settings_02_appearance_and_layout.png',
      );

      // 3. Category 2: Models & Hardware (Top: Quick Hub + BackendPicker + ActiveTierAssignmentBar + Tier List)
      await tester.tap(find.byKey(SettingsCategory.modelsAndBackend.tileKey));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('settings_models_quick_hub_card')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_open_lora_adapters_entry')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_open_training_studio_entry')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_open_model_benchmark_entry')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_unified_model_tier_list_card')),
        findsOneWidget,
      );
      // (a) Verify unconfigured OS NPU and unconfigured remote models are not shown by default, while local models are listed cleanly
      expect(find.text('Apple Foundation Models (3B ANE)'), findsNothing);
      expect(find.text('Android AICore Gemini Nano'), findsNothing);
      expect(find.text('Local'), findsWidgets);
      // (c) Verify unified ActiveTierAssignmentBar & clean size tier tags (Medium, XLarge)
      expect(
        find.descendant(
          of: find.byKey(const Key('settings_unified_model_tier_list_card')),
          matching: find.byType(ActiveTierAssignmentBar),
        ),
        findsOneWidget,
      );
      expect(find.text('Medium'), findsWidgets);
      expect(find.text('XLarge'), findsWidgets);
      await tester.ensureVisible(
        find.byKey(const Key('settings_unified_model_tier_list_card')),
      );
      await tester.pumpAndSettle();
      await _capturePng(
        tester,
        repaintKey,
        'settings_03a_models_backend_and_tiers.png',
      );

      // Scroll down in Models & Hardware to verify BackendPicker, unified MemoryBudgetCard, HubConfigCard, ContextWindowSelector, StorageGauge
      await tester.ensureVisible(find.byKey(MemoryBudgetCard.cardKey));
      await tester.pumpAndSettle();
      expect(find.text(StringConstants.backendSectionTitle), findsOneWidget);
      expect(
        find.byKey(const Key('memory_budget_slider')),
        findsOneWidget,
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
      expect(
        find.text(ToolActionConstants.memoryHardwareTitle),
        findsOneWidget,
      );
      expect(find.text('Memory & Hardware'), findsOneWidget);
      await _capturePng(
        tester,
        repaintKey,
        'settings_03b_models_memory_hf_and_storage.png',
      );

      await tester.ensureVisible(find.byKey(const Key('hf_mirror_url_field')));
      await tester.pumpAndSettle();
      expect(find.byKey(const Key('hf_mirror_url_field')), findsOneWidget);
      await tester.ensureVisible(
        find.text(StringConstants.contextWindowSectionTitle),
      );
      await tester.pumpAndSettle();
      expect(find.text('Default Context Window'), findsOneWidget);
      expect(
        find.byKey(const Key('settings_allowed_models_card')),
        findsNothing,
      );
      await _capturePng(
        tester,
        repaintKey,
        'settings_03c_models_hf_mirror_and_allowlist.png',
      );

      // 4. Category 3: Assistant (Presets + Memory Vault + TTS + Autoresume + Heartbeat)
      await tester.tap(find.byKey(SettingsCategory.assistant.tileKey));
      await tester.pumpAndSettle();
      expect(find.text(StringConstants.presetSectionTitle), findsOneWidget);
      await _capturePng(
        tester,
        repaintKey,
        'settings_04_assistant_sampling_tts_autoresume.png',
      );

      // 5. Category 4: Tools & Agents (MCP Servers + Registry + Traffic Inspector + Shell & Execution Engine + Agent Tools + Policy + Embedded Server)
      await tester.tap(find.byKey(SettingsCategory.toolsAndAgents.tileKey));
      await tester.pumpAndSettle();
      expect(find.text(StringConstants.mcpServersSectionTitle), findsOneWidget);
      expect(
        find.byKey(const Key('settings_open_mcp_registry_button')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_open_mcp_traffic_inspector_button')),
        findsOneWidget,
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
      await _capturePng(
        tester,
        repaintKey,
        'settings_05a_tools_mcp_shell_and_sandbox.png',
      );

      await tester.ensureVisible(
        find.byKey(const Key('settings_embedded_server_card')),
      );
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('settings_embedded_server_card')),
        findsOneWidget,
      );
      await _capturePng(
        tester,
        repaintKey,
        'settings_05b_tools_policy_and_embedded_server.png',
      );

      // 6. Category 5: Security & Privacy (Default Session Mode + Privacy/Redaction/Quarantine + Device Permissions + Allowlists)
      await tester.tap(find.byKey(SettingsCategory.securityAndPrivacy.tileKey));
      await tester.pumpAndSettle();
      expect(
          find.text(StringConstants.defaultSessionModeTitle), findsOneWidget);
      expect(
        find.byKey(const Key('settings_privacy_redaction_card')),
        findsOneWidget,
      );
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
        find.byKey(const Key('settings_privacy_network_quarantine_strict')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_device_permissions_card')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_microphone_permission_switch')),
        findsNothing,
      );
      expect(
        find.byKey(const Key('settings_background_service_permission_switch')),
        findsOneWidget,
      );
      await _capturePng(
        tester,
        repaintKey,
        'settings_06_security_privacy_and_permissions.png',
      );

      // 7. Category 6: Developer (Demo Mode + Nerd Stats + Notification History + Export/Import + Storage/JJ Analyzer + Connection Snippets + Rust agent.toml Overview)
      await tester.tap(find.byKey(SettingsCategory.developer.tileKey));
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('settings_developer_quick_actions_card')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('developer_open_turn_nerd_stats_button')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('developer_open_notification_history_button')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('developer_export_import_state_button')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('developer_open_storage_analyzer_button')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_developer_connection_snippets_card')),
        findsNothing,
      );
      final Finder inspectTomlTile = find.byKey(
        const Key('rust_config_inspect_toml_tile'),
      );
      await tester.ensureVisible(inspectTomlTile);
      await tester.pumpAndSettle();
      await tester.tap(inspectTomlTile);
      await tester.pumpAndSettle();
      expect(
        find.byKey(const Key('rust_config_toml_preview')),
        findsOneWidget,
      );
      await _capturePng(
        tester,
        repaintKey,
        'settings_07_developer_toml_snippets_and_backup.png',
      );

      // 8. Verify Settings live search bar finds static + dynamic runtime settings (models, personas, MCP servers, tools)
      await tester.enterText(
        find.byKey(const Key('settings_search_field')),
        'LoRA',
      );
      await tester.pumpAndSettle();
      expect(
        find.text('LoRA Adapters & Training / Distillation Studio'),
        findsOneWidget,
      );
      await _capturePng(
        tester,
        repaintKey,
        'settings_08_live_search_discovery.png',
      );

      // Also verify dynamic search finds live persona presets ('Helpful Assistant')
      await tester.enterText(
        find.byKey(const Key('settings_search_field')),
        'Helpful Assistant',
      );
      await tester.pumpAndSettle();
      expect(find.textContaining('Persona Preset:'), findsOneWidget);
    },
  );
}
