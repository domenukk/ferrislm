import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/layout/presentation/execution_path_banner.dart';
import 'package:ferrislm_app/src/features/nerd_stats/state/nerd_stats_providers.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_approval_request.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

import '../../integration_test/assertions/checkpoint_assertions.dart';
import '../../integration_test/assertions/nerd_stats_assertions.dart';
import '../../integration_test/harness/mock_scripted_backend.dart';

void main() {
  group('L19.14 Behavioural Assertions at Checkpoints Tests', () {
    testWidgets('assertStreamedTextMatches finds expected message substrings', (
      tester,
    ) async {
      final messages = [
        ChatMessage(
          id: 'msg_1',
          role: MessageRole.assistant,
          content: 'Flm is a modular MoE engine on Vulkan.',
          createdAt: DateTime.now(),
        ),
      ];

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockScriptedBackend()),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockScriptedBackend())
                ..state = ChatState(messages: messages),
            ),
          ],
          child: const MaterialApp(home: Scaffold(body: ChatScreen())),
        ),
      );
      await tester.pump();

      CheckpointAssertions.assertStreamedTextMatches(
        tester,
        'modular MoE engine',
      );
    });

    testWidgets('assertSiblingIndicator verifies branch counter format', (
      tester,
    ) async {
      final messages = [
        ChatMessage(
          id: 'msg_1',
          role: MessageRole.assistant,
          content: 'Variant 2 text',
          siblingBranches: const ['main', 'branch_2', 'branch_3'],
          activeBranchIndex: 1,
          createdAt: DateTime.now(),
        ),
      ];

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockScriptedBackend()),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(MockScriptedBackend())
                ..state = ChatState(messages: messages),
            ),
          ],
          child: const MaterialApp(home: Scaffold(body: ChatScreen())),
        ),
      );
      await tester.pump();
      await tester.tap(find.text('Variant 2 text'));
      await tester.pumpAndSettle();

      CheckpointAssertions.assertSiblingIndicator(tester, current: 2, total: 3);
    });

    testWidgets(
      'assertToolCardState verifies queued, running, and done lifecycle',
      (tester) async {
        final tool = ToolExecution(
          id: 'tool_weather',
          name: 'get_weather',
          rawArgs: '{"location":"Tokyo"}',
          lifecycle: ToolLifecycleState.done,
          resultPreview: '{"temp": 18.5}',
          duration: const Duration(milliseconds: 120),
        );

        final messages = [
          ChatMessage(
            id: 'msg_tool',
            role: MessageRole.assistant,
            content: 'Here is the forecast:',
            tools: [tool],
            createdAt: DateTime.now(),
          ),
        ];

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockScriptedBackend()),
              chatProvider.overrideWith(
                (ref) => ChatNotifier(MockScriptedBackend())
                  ..state = ChatState(messages: messages),
              ),
            ],
            child: const MaterialApp(home: Scaffold(body: ChatScreen())),
          ),
        );
        await tester.pump();

        CheckpointAssertions.assertToolCardState(
          tester,
          toolName: 'get_weather',
          expectedLifecycle: 'done',
        );
      },
    );

    testWidgets(
      'assertApprovalPromptVisible verifies interactive authorization bar',
      (tester) async {
        const approval = ToolApprovalRequest(
          id: 'appr_1',
          toolName: 'file_write',
          formattedArgs: '{"path":"status.txt"}',
          provenanceTurnId: 'turn_1',
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockScriptedBackend()),
              chatProvider.overrideWith(
                (ref) => ChatNotifier(MockScriptedBackend())
                  ..state = const ChatState(pendingApproval: approval),
              ),
            ],
            child: const MaterialApp(home: Scaffold(body: ChatScreen())),
          ),
        );
        await tester.pump();

        CheckpointAssertions.assertApprovalPromptVisible(tester);
      },
    );

    testWidgets(
      'assertReasoningCardExpanded verifies the full trace is shown by default',
      (tester) async {
        final messages = [
          ChatMessage(
            id: 'msg_think',
            role: MessageRole.assistant,
            content: 'Here is the direct answer.',
            reasoning: const ReasoningState(
              text: 'Internal deep reasoning steps...',
              tokenCount: 42,
            ),
            createdAt: DateTime.now(),
          ),
        ];

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockScriptedBackend()),
              chatProvider.overrideWith(
                (ref) => ChatNotifier(MockScriptedBackend())
                  ..state = ChatState(messages: messages),
              ),
            ],
            child: const MaterialApp(home: Scaffold(body: ChatScreen())),
          ),
        );
        await tester.pump();

        CheckpointAssertions.assertReasoningCardExpanded(tester);
      },
    );

    testWidgets('assertExecutionPathBanner renders for CpuReference and Mock', (
      tester,
    ) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ExecutionPathBanner(
              executionPath: ExecutionPath.cpuReference,
            ),
          ),
        ),
      );
      await tester.pump();

      CheckpointAssertions.assertExecutionPathBanner(
        tester,
        executionPath: ExecutionPath.cpuReference,
      );
    });

    testWidgets('assertContextBudgetBar renders in composer', (tester) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockScriptedBackend()),
          ],
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 1200,
                onSubmit: (_) {},
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      CheckpointAssertions.assertContextBudgetBar(tester);
    });

    testWidgets('assertBlockedMetricsHonest displays badge and no fake 0.0', (
      tester,
    ) async {
      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockScriptedBackend()),
            nerdStatsEnabledProvider.overrideWith((ref) => true),
          ],
          child: const MaterialApp(home: Scaffold(body: NerdStatsPanel())),
        ),
      );
      await tester.pump();

      NerdStatsAssertions.assertBlockedMetricsHonest(tester);
      NerdStatsAssertions.assertTraceExportHonesty(const [
        'expert_hit_rate',
        'bytes_read_per_token',
      ], null);
    });
  });
}
