import 'dart:convert';

import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _CatalogMockBackendService extends MockBackendService
    implements SlashCapableBackendService {
  List<Map<String, dynamic>> dynamicCommands = <Map<String, dynamic>>[
    <String, dynamic>{
      'name': '/deploy-preview',
      'usage': '/deploy-preview [env]',
      'description': 'Deploy workspace preview via initial skill catalog',
      'category': 'Skills & Memory',
    },
  ];

  _CatalogMockBackendService()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
          initialConversations: <ConversationSummary>[
            ConversationSummary(
              id: const ConversationId(field0: 'conv_catalog'),
              title: 'Catalog Test Conversation',
              createdAt: BigInt.zero,
              updatedAt: BigInt.zero,
              messageCount: BigInt.zero,
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
          ],
        );

  void registerSkillCommand({
    required String name,
    required String usage,
    required String description,
  }) {
    dynamicCommands = <Map<String, dynamic>>[
      ...dynamicCommands,
      <String, dynamic>{
        'name': name,
        'usage': usage,
        'description': description,
        'category': 'Skills & Memory',
      },
    ];
  }

  @override
  Future<SlashCommandOutcome> executeSlashCommand(
    String convId,
    String cmd,
  ) async {
    return SlashOutcomeMessage(text: 'Executed $cmd');
  }

  @override
  Future<String> getSlashCommandDescriptorsJson() async {
    return jsonEncode(dynamicCommands);
  }

  @override
  Future<String> getThinkingModeDescriptorsJson() async {
    return jsonEncode(<Map<String, dynamic>>[
      <String, dynamic>{'id': 'auto', 'label': 'Auto', 'budget_tokens': 4096},
      <String, dynamic>{'id': 'on', 'label': 'Deep', 'budget_tokens': 16384},
    ]);
  }

  @override
  Future<String> getCompactionModeDescriptorsJson() async {
    return jsonEncode(<Map<String, dynamic>>[
      <String, dynamic>{'id': 'auto', 'label': 'Auto Compaction'},
    ]);
  }

  @override
  Future<String> getSessionModeDescriptorsJson() async {
    return jsonEncode(<Map<String, dynamic>>[
      <String, dynamic>{'id': 'code', 'label': 'Code'},
      <String, dynamic>{'id': 'plan', 'label': 'Plan'},
    ]);
  }

  @override
  Future<String> getBuiltinToolDescriptorsJson() async {
    return jsonEncode(<Map<String, dynamic>>[
      <String, dynamic>{'name': 'bash', 'description': 'Run shell command'},
    ]);
  }
}

Future<void> _pumpMicrotasks() async {
  for (int i = 0; i < 6; i++) {
    await Future<void>.delayed(Duration.zero);
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group(
    'Live runtime capability & slash command catalog refresh (L83.H.3)',
    () {
      test(
          'populates runtime catalog on ChatNotifier mount and refreshes immediately after /reload-skills and /mcp reload',
          () async {
        final backend = _CatalogMockBackendService();
        final container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        // Instantiate ChatNotifier, which triggers mount-time refreshRuntimeCatalog.
        final chatNotifier = container.read(chatProvider.notifier);
        await _pumpMicrotasks();

        final composerNotifier = container.read(composerProvider.notifier);
        composerNotifier.updateText('/deploy');
        expect(
          container
              .read(composerProvider)
              .matchedCommands
              .any((cmd) => cmd.command == '/deploy-preview'),
          isTrue,
        );
        expect(
          container.read(composerProvider).thinkingModeDescriptorsJson,
          contains('16384'),
        );
        expect(
          container.read(composerProvider).builtinToolDescriptorsJson,
          contains('bash'),
        );

        // Register a new skill and verify it is not yet in the autocomplete menu before reload.
        backend.registerSkillCommand(
          name: '/audit-security',
          usage: '/audit-security [path]',
          description: 'Run static security audit skill',
        );
        composerNotifier.updateText('/audit');
        expect(
          container
              .read(composerProvider)
              .matchedCommands
              .any((cmd) => cmd.command == '/audit-security'),
          isFalse,
        );

        // Execute /reload-skills and verify the `/`-autocomplete menu immediately includes /audit-security.
        await chatNotifier.executeSlashCommand('/reload-skills');
        expect(
          container
              .read(composerProvider)
              .matchedCommands
              .any((cmd) => cmd.command == '/audit-security'),
          isTrue,
        );

        // Register a new MCP server command and execute /mcp reload.
        backend.registerSkillCommand(
          name: '/mcp-postgres-query',
          usage: '/mcp-postgres-query <sql>',
          description: 'Run SQL query via reloaded MCP server',
        );
        composerNotifier.updateText('/mcp-postgres');
        expect(
          container
              .read(composerProvider)
              .matchedCommands
              .any((cmd) => cmd.command == '/mcp-postgres-query'),
          isFalse,
        );

        await chatNotifier.executeSlashCommand('/mcp reload');
        expect(
          container
              .read(composerProvider)
              .matchedCommands
              .any((cmd) => cmd.command == '/mcp-postgres-query'),
          isTrue,
        );
      });
    },
  );
}
