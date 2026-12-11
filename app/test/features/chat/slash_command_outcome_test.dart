import 'dart:convert';

import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/thinking_mode.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _SlashMockBackendService extends MockBackendService
    implements SlashCapableBackendService {
  final Map<String, SlashCommandOutcome> cannedOutcomes =
      <String, SlashCommandOutcome>{};

  _SlashMockBackendService()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
          initialConversations: <ConversationSummary>[
            ConversationSummary(
              id: const ConversationId(field0: 'conv_main'),
              title: 'Primary Conversation',
              createdAt: BigInt.zero,
              updatedAt: BigInt.zero,
              messageCount: BigInt.from(2),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
            ConversationSummary(
              id: const ConversationId(field0: 'conv_fork_99'),
              title: 'Forked Investigation',
              createdAt: BigInt.zero,
              updatedAt: BigInt.zero,
              messageCount: BigInt.from(1),
              activeBranch: const BranchId(field0: 'main'),
              preset: const PresetId(field0: 'default'),
            ),
          ],
        );

  @override
  Future<SlashCommandOutcome> executeSlashCommand(
    String convId,
    String cmd,
  ) async {
    final trimmed = cmd.trim();
    final matched = cannedOutcomes[trimmed];
    if (matched != null) {
      return matched;
    }
    return SlashOutcomeMessage(text: 'Executed: $trimmed');
  }

  @override
  Future<String> getSlashCommandDescriptorsJson() async => '[]';

  @override
  Future<String> getThinkingModeDescriptorsJson() async => '[]';

  @override
  Future<String> getCompactionModeDescriptorsJson() async => '[]';

  @override
  Future<String> getSessionModeDescriptorsJson() async => '[]';

  @override
  Future<String> getBuiltinToolDescriptorsJson() async => '[]';
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group(
      'SlashCommandOutcome DTO decoding & direct ChatNotifier projection (L83.H.2)',
      () {
    test('decodes all 11 tagged-union variants from Rust FFI JSON', () {
      final side = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{
            'kind': 'side_opened',
            'child_conversation_id': 'side_conv_1',
            'parent_conversation_id': 'conv_main',
            'reused_prefix_tokens': 120,
            'initial_prompt': 'Explain borrow checker',
          }),
        ) as Map<String, dynamic>,
      );
      expect(side, isA<SlashOutcomeSideOpened>());
      expect(
        (side as SlashOutcomeSideOpened).childConversationId,
        'side_conv_1',
      );

      final btw = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{
            'kind': 'btw_answered',
            'question': 'What port is MCP on?',
            'answer': 'Port 8787.',
            'reused_prefix_tokens': 64,
            'reprefilled_history_tokens': 0,
          }),
        ) as Map<String, dynamic>,
      );
      expect(btw, isA<SlashOutcomeBtwAnswered>());
      expect((btw as SlashOutcomeBtwAnswered).answer, 'Port 8787.');

      final forked = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{
            'kind': 'forked',
            'new_conversation_id': 'conv_fork_99',
            'source_conversation_id': 'conv_main',
            'reused_prefix_tokens': 512,
            'initial_prompt': 'Forked Investigation',
          }),
        ) as Map<String, dynamic>,
      );
      expect(forked, isA<SlashOutcomeForked>());
      expect((forked as SlashOutcomeForked).newConversationId, 'conv_fork_99');

      final branched = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{
            'kind': 'branched',
            'branch_id': 'br_alt',
            'branch_name': 'alt-experiment',
            'reused_prefix_tokens': 256,
          }),
        ) as Map<String, dynamic>,
      );
      expect(branched, isA<SlashOutcomeBranched>());
      expect((branched as SlashOutcomeBranched).branchName, 'alt-experiment');

      final plan = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{
            'kind': 'plan_mode_changed',
            'enabled': true,
            'approved': false,
          }),
        ) as Map<String, dynamic>,
      );
      expect(plan, isA<SlashOutcomePlanModeChanged>());
      expect((plan as SlashOutcomePlanModeChanged).enabled, isTrue);

      final think = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{
            'kind': 'thinking_changed',
            'mode': 'on',
          }),
        ) as Map<String, dynamic>,
      );
      expect(think, isA<SlashOutcomeThinkingChanged>());
      expect((think as SlashOutcomeThinkingChanged).mode, 'on');

      final model = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{
            'kind': 'model_switched',
            'model_id': 'gemma3-27b-it',
          }),
        ) as Map<String, dynamic>,
      );
      expect(model, isA<SlashOutcomeModelSwitched>());
      expect((model as SlashOutcomeModelSwitched).modelId, 'gemma3-27b-it');

      final clear = SlashCommandOutcome.fromJson(
        jsonDecode(jsonEncode(<String, dynamic>{'kind': 'clear'}))
            as Map<String, dynamic>,
      );
      expect(clear, isA<SlashOutcomeClear>());

      final undone = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{'kind': 'undone', 'message_count': 2}),
        ) as Map<String, dynamic>,
      );
      expect(undone, isA<SlashOutcomeUndone>());
      expect((undone as SlashOutcomeUndone).messageCount, 2);

      final rewound = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{
            'kind': 'rewound',
            'turns': 3,
            'mode': 'both',
            'target_node_id': 'node_42',
            'restored_files_count': 1,
            'summary': 'Rewound 3 turns and reverted 1 file.',
          }),
        ) as Map<String, dynamic>,
      );
      expect(rewound, isA<SlashOutcomeRewound>());
      expect((rewound as SlashOutcomeRewound).mode, 'both');
      expect(rewound.restoredFilesCount, 1);

      final msg = SlashCommandOutcome.fromJson(
        jsonDecode(
          jsonEncode(<String, dynamic>{
            'kind': 'message',
            'text': '### Status\nAll systems nominal.',
          }),
        ) as Map<String, dynamic>,
      );
      expect(msg, isA<SlashOutcomeMessage>());
      expect(
        (msg as SlashOutcomeMessage).text,
        contains('All systems nominal'),
      );
    });

    test(
        'projects SideOpened, BtwAnswered, Forked, Branched, PlanModeChanged, ThinkingChanged, ModelSwitched, Rewound, and Clear directly into state',
        () async {
      final backend = _SlashMockBackendService();
      backend.cannedOutcomes['/side check lifetime'] =
          const SlashOutcomeSideOpened(
        childConversationId: 'conv_side_42',
        parentConversationId: 'conv_main',
        reusedPrefixTokens: 128,
        initialPrompt: 'check lifetime',
      );
      backend.cannedOutcomes['/btw quick question'] =
          const SlashOutcomeBtwAnswered(
        question: 'quick question',
        answer: 'Ephemeral answer without polluting history.',
        reusedPrefixTokens: 64,
        reprefilledHistoryTokens: 0,
      );
      backend.cannedOutcomes['/branch feature-x'] = const SlashOutcomeBranched(
        branchId: 'branch_fx',
        branchName: 'feature-x',
        reusedPrefixTokens: 128,
      );
      backend.cannedOutcomes['/plan on'] = const SlashOutcomePlanModeChanged(
        enabled: true,
        approved: false,
      );
      backend.cannedOutcomes['/think on'] = const SlashOutcomeThinkingChanged(
        mode: 'on',
      );
      backend.cannedOutcomes['/model qwen3-32b'] =
          const SlashOutcomeModelSwitched(modelId: 'qwen3-32b');
      backend.cannedOutcomes['/rewind 2 --both'] = const SlashOutcomeRewound(
        turns: 2,
        mode: 'both',
        targetNodeId: 'node_12',
        restoredFilesCount: 1,
        summary: 'Rewound 2 turns and restored 1 file.',
      );
      backend.cannedOutcomes['/fork Forked Investigation'] =
          const SlashOutcomeForked(
        newConversationId: 'conv_fork_99',
        sourceConversationId: 'conv_main',
        reusedPrefixTokens: 256,
        initialPrompt: 'Forked Investigation',
      );
      backend.cannedOutcomes['/clear'] = const SlashOutcomeClear();

      final container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(backend),
        ],
      );
      addTearDown(container.dispose);

      final chatNotifier = container.read(chatProvider.notifier);
      await chatNotifier.loadConversation('conv_main');

      final sideOutcome = await chatNotifier.executeSlashCommand(
        '/side check lifetime',
      );
      expect(sideOutcome, isA<SlashOutcomeSideOpened>());
      expect(chatNotifier.activeSideChat?.childConversationId, 'conv_side_42');

      final btwOutcome = await chatNotifier.executeSlashCommand(
        '/btw quick question',
      );
      expect(btwOutcome, isA<SlashOutcomeBtwAnswered>());
      expect(
        chatNotifier.activeBtwAnswer?.answer,
        'Ephemeral answer without polluting history.',
      );

      await chatNotifier.executeSlashCommand('/branch feature-x');
      expect(container.read(chatProvider).activeBranch, 'feature-x');

      await chatNotifier.executeSlashCommand('/plan on');
      expect(container.read(composerProvider).planModeEnabled, isTrue);

      await chatNotifier.executeSlashCommand('/think on');
      expect(container.read(composerProvider).thinkingMode, ThinkingMode.on);

      await chatNotifier.executeSlashCommand('/model qwen3-32b');
      expect(
        container.read(composerProvider).selectedModelOverride,
        'qwen3-32b',
      );

      await chatNotifier.executeSlashCommand('/rewind 2 --both');
      expect(
        container.read(chatProvider).messages.last.content,
        contains('Rewound 2 turns [both]'),
      );

      await chatNotifier.executeSlashCommand('/fork Forked Investigation');
      expect(container.read(chatProvider).conversationId, 'conv_fork_99');
      expect(
        container.read(routerProvider).selectedConversationId,
        'conv_fork_99',
      );

      await chatNotifier.executeSlashCommand('/clear');
      expect(container.read(chatProvider).messages, isEmpty);
    });

    test(
        'sendMessage routes slash commands (/help, /tools, /preset) via executeSlashCommand without invoking LLM turn stream',
        () async {
      final backend = MockBackendService(
        firstTokenDelay: Duration.zero,
        interTokenDelay: Duration.zero,
        toolExecutionDelay: Duration.zero,
        downloadStepDelay: Duration.zero,
      );
      final container = ProviderContainer(
        overrides: <Override>[
          backendServiceProvider.overrideWithValue(backend),
        ],
      );
      addTearDown(container.dispose);

      final chatNotifier = container.read(chatProvider.notifier);
      await chatNotifier.sendMessage('/help', const []);

      final stateAfterHelp = container.read(chatProvider);
      expect(stateAfterHelp.errorMessage, isNull);
      expect(stateAfterHelp.messages.length, 2);
      expect(stateAfterHelp.messages.first.content, '/help');
      expect(
        stateAfterHelp.messages.last.content,
        contains('### ferrisLM Slash Commands'),
      );
      expect(stateAfterHelp.messages.last.content, contains('`/model [name]`'));

      await chatNotifier.sendMessage('/tools', const []);
      final stateAfterTools = container.read(chatProvider);
      expect(
        stateAfterTools.messages.last.content,
        contains('### Built-in Agent Tools'),
      );
    });
  });
}
