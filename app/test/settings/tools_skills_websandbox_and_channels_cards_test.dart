import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_search_entry.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/tools_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/channels_and_webhooks_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/skills_config_card.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/web_sandbox_config_card.dart';
import 'package:ferrislm_app/src/rust/api/personal_assistant.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  setUp(() {
    resetPersonalAssistantInMemoryStateForTests();
  });

  tearDown(() {
    resetPersonalAssistantInMemoryStateForTests();
  });

  testWidgets(
    'SkillsConfigCard audits, installs from VCS, and removes progressive disclosure skills',
    (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(1280, 1400));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: const Scaffold(
              body: SingleChildScrollView(child: SkillsConfigCard()),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('settings_skills_config_card')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_skill_audit_badge_git-commit-audit')),
        findsOneWidget,
      );

      await tester.enterText(
        find.byKey(const Key('settings_skills_install_url_field')),
        'https://example.com/skills/cargo-nextest.git',
      );
      await tester.enterText(
        find.byKey(const Key('settings_skills_install_slug_field')),
        'cargo-nextest',
      );
      await tester.tap(find.byKey(const Key('settings_skills_install_button')));
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('settings_skill_audit_badge_cargo-nextest')),
        findsOneWidget,
      );
      final List<SkillAuditEntryDto> afterInstall = await listSkillsAuditDto();
      expect(
        afterInstall.any((SkillAuditEntryDto s) => s.name == 'cargo-nextest'),
        isTrue,
      );

      await tester.tap(
        find.byKey(const Key('settings_skill_remove_button_cargo-nextest')),
      );
      await tester.pumpAndSettle();

      final List<SkillAuditEntryDto> afterRemove = await listSkillsAuditDto();
      expect(
        afterRemove.any((SkillAuditEntryDto s) => s.name == 'cargo-nextest'),
        isFalse,
      );
    },
  );

  testWidgets(
    'WebSandboxConfigCard configures backend mode, CDP endpoint, profile dir, and JS eval / navigation switches',
    (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(1280, 1200));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: const Scaffold(
              body: SingleChildScrollView(child: WebSandboxConfigCard()),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('settings_web_sandbox_config_card')),
        findsOneWidget,
      );

      await tester.enterText(
        find.byKey(const Key('settings_web_sandbox_cdp_url_field')),
        'ws://127.0.0.1:9222/devtools/browser/abc',
      );
      await tester.enterText(
        find.byKey(const Key('settings_web_sandbox_user_data_dir_field')),
        '.flm/browser-profile',
      );
      await tester.tap(
        find.byKey(const Key('settings_web_sandbox_allow_js_eval_switch')),
      );
      await tester.pumpAndSettle();

      await tester.tap(
        find.byKey(const Key('settings_web_sandbox_save_button')),
      );
      await tester.pumpAndSettle();
      expect(find.textContaining('Browser sandbox settings saved'),
          findsOneWidget);

      final WebSandboxConfigDto saved = await getWebSandboxConfigDto();
      expect(
        saved.cdpEndpoint,
        equals('ws://127.0.0.1:9222/devtools/browser/abc'),
      );
      expect(saved.userDataDir, equals('.flm/browser-profile'));
      expect(saved.allowJsEval, isTrue);
    },
  );

  testWidgets(
    'ChannelsAndWebhooksCard enforces closed-by-default allowed_sender_ids and manages webhook endpoints',
    (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(1280, 1800));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: const Scaffold(
              body: SingleChildScrollView(child: ChannelsAndWebhooksCard()),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('settings_channels_and_webhooks_card')),
        findsOneWidget,
      );

      // Enable Telegram without allowed_sender_ids -> fail-closed error appears
      await tester.tap(
        find.byKey(const Key('settings_channel_enabled_telegram')),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(
          const Key('settings_channel_empty_allowlist_warning_telegram'),
        ),
        findsOneWidget,
      );

      // Populate allowed_sender_ids and enable Telegram
      await tester.enterText(
        find.byKey(const Key('settings_channel_token_telegram')),
        'TELEGRAM_BOT_TOKEN',
      );
      await tester.enterText(
        find.byKey(const Key('settings_channel_allowed_users_telegram')),
        '@alice, 987654321',
      );
      await tester.tap(
        find.byKey(const Key('settings_channel_enabled_telegram')),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(
          const Key('settings_channel_empty_allowlist_warning_telegram'),
        ),
        findsNothing,
      );

      // Add a webhook endpoint
      await tester.enterText(
        find.byKey(const Key('settings_webhook_new_hook_id_field')),
        'github_ci',
      );
      await tester.enterText(
        find.byKey(const Key('settings_webhook_new_secret_field')),
        'GITHUB_WEBHOOK_SECRET',
      );
      await tester.tap(find.byKey(const Key('settings_webhook_add_button')));
      await tester.pumpAndSettle();

      final ChannelsAndWebhooksDto saved = await getChannelsAndWebhooksDto();
      final ChannelGatewayEntryDto tg = saved.channels.firstWhere(
        (ChannelGatewayEntryDto c) => c.channelId == 'telegram',
      );
      expect(tg.enabled, isTrue);
      expect(tg.allowedSenderIds, equals(<String>['@alice', '987654321']));
      expect(saved.webhooks.length, equals(1));
      expect(saved.webhooks.first.hookId, equals('github_ci'));

      // Remove webhook endpoint
      await tester.tap(
        find.byKey(const Key('settings_webhook_delete_github_ci')),
      );
      await tester.pumpAndSettle();
      final ChannelsAndWebhooksDto afterRemove =
          await getChannelsAndWebhooksDto();
      expect(afterRemove.webhooks, isEmpty);
    },
  );

  testWidgets(
    'ToolsSettingsPage mounts SkillsConfigCard, WebSandboxConfigCard, and ChannelsAndWebhooksCard and indexes them in search catalog',
    (WidgetTester tester) async {
      await tester.binding.setSurfaceSize(const Size(1280, 5000));
      addTearDown(() => tester.binding.setSurfaceSize(null));

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            theme: AppTheme.dark(),
            home: const Scaffold(body: ToolsSettingsPage()),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('settings_skills_config_card')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_web_sandbox_config_card')),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('settings_channels_and_webhooks_card')),
        findsOneWidget,
      );

      expect(
        SettingsSearchEntry.catalog.any(
          (SettingsSearchEntry e) =>
              e.category == SettingsCategory.toolsAndAgents &&
              e.title.contains('Skills & Repository Installer'),
        ),
        isTrue,
      );
      expect(
        SettingsSearchEntry.catalog.any(
          (SettingsSearchEntry e) =>
              e.category == SettingsCategory.toolsAndAgents &&
              e.title.contains('Web Search & Browser Sandbox'),
        ),
        isTrue,
      );
      expect(
        SettingsSearchEntry.catalog.any(
          (SettingsSearchEntry e) =>
              e.category == SettingsCategory.toolsAndAgents &&
              e.title.contains('Messaging Channels & Webhooks'),
        ),
        isTrue,
      );
    },
  );
}
