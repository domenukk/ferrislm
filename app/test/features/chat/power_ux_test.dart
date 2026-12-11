import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/quick_entry_dialog.dart';
import 'package:ferrislm_app/src/features/chat/presentation/search_modal.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/settings/presentation/tune_assistant_sheet.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

void main() {
  group('L27.1 & L27.24-L27.28 Everyday Power UX Tests', () {
    testWidgets(
      'MessageBubble displays Stopped badge when message was stopped',
      (tester) async {
        final msg = ChatMessage(
          id: 'msg_stopped',
          role: MessageRole.assistant,
          content: 'Partial assistant text generated before stop',
          executionStatus: TurnExecutionStatus.stoppedByUser,
          createdAt: DateTime.now(),
        );

        expect(msg.isStopped, isTrue);

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: MessageBubble(message: msg, onRegenerate: () {}),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.stoppedStatusBadge), findsOneWidget);
        expect(find.byIcon(Icons.stop_circle_outlined), findsOneWidget);
        expect(find.textContaining('Partial assistant text'), findsOneWidget);
      },
    );

    testWidgets('SearchModal searches conversations and renders snippets', (
      tester,
    ) async {
      final mockBackend = MockBackendService(
        initialConversations: [
          ConversationSummary(
            id: ConversationId(field0: 'c1'),
            title: 'Rust Ace chat',
            createdAt: BigInt.from(100),
            updatedAt: BigInt.from(100),
            messageCount: BigInt.from(2),
            activeBranch: BranchId(field0: 'main'),
            preset: PresetId(field0: 'default'),
          ),
        ],
      );
      final container = ProviderContainer(
        overrides: [backendServiceProvider.overrideWithValue(mockBackend)],
      );
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(home: Scaffold(body: SearchModal())),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(TextField), findsOneWidget);
      expect(find.text(StringConstants.searchFilterAll), findsOneWidget);
      expect(find.text(StringConstants.searchFilterChats), findsOneWidget);

      await tester.enterText(find.byType(TextField), 'Rust');
      // Wait for debounce timer (150ms)
      await tester.pump(const Duration(milliseconds: 250));
      await tester.pumpAndSettle();

      expect(find.byType(ListTile), findsWidgets);
    });

    testWidgets(
      'TuneAssistantSheet renders preset personas and sampling sliders',
      (tester) async {
        tester.view.physicalSize = const Size(800, 1400);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: Scaffold(body: TuneAssistantSheet()),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.tuneAssistantTitle), findsOneWidget);
        expect(find.text(StringConstants.personaSectionTitle), findsOneWidget);
        expect(find.text(StringConstants.samplingSectionTitle), findsOneWidget);

        // Verify sliders exist
        expect(find.text(StringConstants.temperatureLabel), findsOneWidget);
        expect(find.text(StringConstants.topPLabel), findsOneWidget);
        expect(find.text(StringConstants.maxTokensLabel), findsOneWidget);
        expect(find.text(StringConstants.seedLabel), findsOneWidget);

        // Verify only clean Helpful Assistant built-in is present by default (gimmicky presets pruned).
        expect(find.text('Helpful Assistant'), findsOneWidget);
        expect(find.text('Rust Ace'), findsNothing);
        expect(find.text('Code Architect'), findsNothing);

        // Add a custom [agents.security_reviewer] profile and verify selection updates activePreset.
        final String customToml = TuneAssistantTomlCodec.upsertCustomPersona(
          container.read(settingsProvider).rustConfigToml,
          const CustomPersonaProfile(
            slug: 'security_reviewer',
            name: 'Security Reviewer',
            description: 'Audits diffs for safety issues',
            systemPrompt: 'Focus on memory and logic safety.',
          ),
        );
        await container
            .read(settingsProvider.notifier)
            .applyRawToml(customToml);
        await tester.pumpAndSettle();

        expect(find.text('Security Reviewer'), findsOneWidget);
        await tester.tap(find.text('Security Reviewer'));
        await tester.pumpAndSettle();

        expect(
          container.read(settingsProvider).activePreset,
          equals('security_reviewer'),
        );
      },
    );

    testWidgets('QuickEntryDialog accepts query and dispatches to chat', (
      tester,
    ) async {
      final mockBackend = MockBackendService.instant();
      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(mockBackend),
          chatProvider.overrideWith((ref) => ChatNotifier(mockBackend)),
        ],
      );
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(home: Scaffold(body: QuickEntryDialog())),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.text(StringConstants.quickEntryPlaceholder), findsOneWidget);

      await tester.enterText(
        find.byType(TextField),
        'Quick question for assistant',
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byTooltip(StringConstants.send));
      await tester.pumpAndSettle();

      // Verify message was sent
      expect(container.read(chatProvider).messages.isNotEmpty, isTrue);
      expect(
        container.read(chatProvider).messages.first.content,
        equals('Quick question for assistant'),
      );
    });
  });
}
