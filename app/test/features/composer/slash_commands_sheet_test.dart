import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_commands_sheet.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  Widget buildComposerHarness({
    void Function(String)? onSubmit,
    void Function()? onStop,
  }) {
    return ProviderScope(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(MockBackendService()),
      ],
      child: MaterialApp(
        home: Scaffold(
          body: ChatComposer(
            isStreaming: false,
            totalContextTokens: 100,
            onSubmit: onSubmit ?? (_) {},
            onStop: onStop ?? () {},
          ),
        ),
      ),
    );
  }

  Widget buildMessageBubbleHarness({required ChatMessage message}) {
    return ProviderScope(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(MockBackendService()),
      ],
      child: MaterialApp(
        home: Scaffold(
          body: SingleChildScrollView(child: MessageBubble(message: message)),
        ),
      ),
    );
  }

  group('L83.H.4 Quick-Access Slash Button & SlashCommandsSheet', () {
    testWidgets(
      'renders quick slash button on composer left flank with tooltip and icon',
      (tester) async {
        await tester.pumpWidget(buildComposerHarness());
        await tester.pumpAndSettle();

        final slashButtonFinder = find.byKey(
          const Key('composer_quick_slash_button'),
        );
        expect(slashButtonFinder, findsOneWidget);

        final slashButton = tester.widget<IconButton>(slashButtonFinder);
        expect(
          slashButton.tooltip,
          equals(StringConstants.slashCommandsTooltip),
        );
      },
    );

    testWidgets(
      'tapping quick slash button opens SlashCommandsSheet modal with categories and list',
      (tester) async {
        await tester.pumpWidget(buildComposerHarness());
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('composer_quick_slash_button')));
        await tester.pumpAndSettle();

        expect(find.byType(SlashCommandsSheet), findsOneWidget);
        expect(
          find.byKey(const Key('slash_sheet_search_field')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('slash_sheet_commands_list')),
          findsOneWidget,
        );
        expect(
          find.text(StringConstants.slashCommandsQuickAccessTitle),
          findsOneWidget,
        );

        // Verify initial unfiltered state contains pinned primary commands at top of catalog.
        expect(
          find.byKey(const Key('slash_command_item_model')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('slash_command_item_help')),
          findsOneWidget,
        );
      },
    );

    testWidgets('SlashCommandsSheet search field filters commands live', (
      tester,
    ) async {
      await tester.pumpWidget(buildComposerHarness());
      await tester.pumpAndSettle();

      await tester.tap(find.byKey(const Key('composer_quick_slash_button')));
      await tester.pumpAndSettle();

      // Type 'goal' into the search field.
      await tester.enterText(
        find.byKey(const Key('slash_sheet_search_field')),
        'goal',
      );
      await tester.pumpAndSettle();

      expect(find.byKey(const Key('slash_command_item_goal')), findsOneWidget);
      expect(find.byKey(const Key('slash_command_item_clear')), findsNothing);
    });

    testWidgets(
      'tapping a command in SlashCommandsSheet inserts "/command " into text field and dismisses sheet',
      (tester) async {
        await tester.pumpWidget(buildComposerHarness());
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('composer_quick_slash_button')));
        await tester.pumpAndSettle();

        // Search for 'btw' and tap it.
        await tester.enterText(
          find.byKey(const Key('slash_sheet_search_field')),
          'btw',
        );
        await tester.pumpAndSettle();

        final btwItem = find.byKey(const Key('slash_command_item_btw'));
        expect(btwItem, findsOneWidget);

        await tester.tap(btwItem);
        await tester.pumpAndSettle();

        // Sheet should be dismissed.
        expect(find.byType(SlashCommandsSheet), findsNothing);

        // TextField should have '/btw ' inserted.
        final textField = tester.widget<TextField>(find.byType(TextField));
        expect(textField.controller?.text, equals('/btw '));
        expect(textField.controller?.selection.baseOffset, equals(5));
      },
    );

    testWidgets(
      'SlashCommandsSheet category filter chips narrow list to specific domain',
      (tester) async {
        await tester.pumpWidget(buildComposerHarness());
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('composer_quick_slash_button')));
        await tester.pumpAndSettle();

        // Tap 'Agent & Swarm' category chip.
        final agentCategoryChip = find.byKey(
          const Key('slash_category_agent & swarm'),
        );
        expect(agentCategoryChip, findsOneWidget);
        await tester.tap(agentCategoryChip);
        await tester.pumpAndSettle();

        // Agent & Swarm command should exist, while Session commands should not.
        expect(
          find.byKey(const Key('slash_command_item_agent')),
          findsOneWidget,
        );
        expect(find.byKey(const Key('slash_command_item_clear')), findsNothing);
      },
    );

    testWidgets(
      'SlashCommandsSheet displays empty state placeholder when query matches nothing',
      (tester) async {
        await tester.pumpWidget(buildComposerHarness());
        await tester.pumpAndSettle();

        await tester.tap(find.byKey(const Key('composer_quick_slash_button')));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('slash_sheet_search_field')),
          'xyznonexistentcommand99',
        );
        await tester.pumpAndSettle();

        expect(find.text(StringConstants.noSlashCommandsFound), findsOneWidget);
        expect(
          find.byKey(const Key('slash_sheet_commands_list')),
          findsNothing,
        );
      },
    );
  });

  group('L83.H.4 MessageBubble Slash Command Badge', () {
    testWidgets(
      'renders message_slash_command_badge with command name and category for slash command prompts',
      (tester) async {
        final message = ChatMessage(
          id: 'msg_slash_1',
          role: MessageRole.user,
          content: '/goal implement automated checks across all targets',
          createdAt: DateTime.now(),
        );

        await tester.pumpWidget(buildMessageBubbleHarness(message: message));
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('message_slash_command_badge')),
          findsOneWidget,
        );
        expect(find.text('/goal'), findsOneWidget);
        expect(find.text('Agent & Swarm'), findsOneWidget);
      },
    );

    testWidgets(
      'does not render message_slash_command_badge for regular conversational messages',
      (tester) async {
        final message = ChatMessage(
          id: 'msg_regular_1',
          role: MessageRole.user,
          content: 'Can you help me refactor this function?',
          createdAt: DateTime.now(),
        );

        await tester.pumpWidget(buildMessageBubbleHarness(message: message));
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('message_slash_command_badge')),
          findsNothing,
        );
        expect(
          find.text('Can you help me refactor this function?'),
          findsOneWidget,
        );
      },
    );
  });
}
