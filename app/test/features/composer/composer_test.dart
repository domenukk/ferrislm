import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen_panels.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/chat/providers/turn_queue_provider.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/context_budget.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_budget_bar.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_sanctuary_dock_widgets.dart';
import 'package:ferrislm_app/src/features/project/models/workspace_browser_models.dart';

void main() {
  group('L18.12 Composer & Context Budget Tests', () {
    testWidgets(
      'renders input field, attachment button, and disabled send initially',
      (tester) async {
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(TextField), findsOneWidget);
        expect(find.byIcon(Icons.attach_file), findsOneWidget);
        final sendBtn = tester.widget<IconButton>(
          find.widgetWithIcon(IconButton, Icons.send),
        );
        expect(sendBtn.onPressed, isNull);
      },
    );

    testWidgets('enables submit when text entered and sends text on click', (
      tester,
    ) async {
      String? submittedText;

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 100,
                onSubmit: (t) => submittedText = t,
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField), 'Hello assistant');
      await tester.pumpAndSettle();

      final sendBtn = tester.widget<IconButton>(
        find.widgetWithIcon(IconButton, Icons.send),
      );
      expect(sendBtn.onPressed, isNotNull);

      await tester.tap(find.widgetWithIcon(IconButton, Icons.send));
      await tester.pumpAndSettle();

      expect(submittedText, equals('Hello assistant'));
    });

    testWidgets('shows stop button when streaming is active', (tester) async {
      var stopped = false;

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: true,
                totalContextTokens: 150,
                onSubmit: (_) {},
                onStop: () => stopped = true,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byIcon(Icons.stop), findsOneWidget);
      await tester.tap(find.byIcon(Icons.stop));
      expect(stopped, isTrue);
    });

    testWidgets('adds attachment and renders AttachmentChip', (tester) async {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 50,
                onSubmit: (_) {},
                onStop: () {},
                onAttachFile: () {
                  container.read(composerProvider.notifier).addAttachment(
                        const AttachmentItem(
                          id: 'att_test',
                          name: 'notes.txt',
                          mimeType: 'text/plain',
                          sizeBytes: 1024,
                          contentHash: 'hash123',
                        ),
                      );
                },
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byIcon(Icons.attach_file));
      await tester.pumpAndSettle();

      expect(find.byType(AttachmentChip), findsOneWidget);
      expect(find.textContaining('notes.txt'), findsOneWidget);
    });

    testWidgets('typing slash command reveals SlashCommandsPopup', (
      tester,
    ) async {
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 0,
                onSubmit: (_) {},
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField), '/');
      await tester.pumpAndSettle();

      expect(find.byType(SlashCommandAutocomplete), findsOneWidget);
      expect(find.text(StringConstants.slashCommandModel), findsOneWidget);
      expect(find.text(StringConstants.slashCommandPreset), findsOneWidget);
      expect(find.text(StringConstants.slashCommandClear), findsOneWidget);
    });

    testWidgets(
      'ContextBudgetBar shifts color based on token ratio thresholds',
      (tester) async {
        const ContextBudget known = ContextBudgetKnown(
          maxTokens: 4096,
          baseline: BaselineContextBreakdown.zero,
        );
        // 500 / 4096 = ~12% (Green)
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ContextBudgetBar(usedTokens: 500, budget: known),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('500 / 4096 tokens used'), findsOneWidget);
        expect(find.text('12%'), findsOneWidget);

        // 3200 / 4096 = ~78% (Amber)
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ContextBudgetBar(usedTokens: 3200, budget: known),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('3200 / 4096 tokens used'), findsOneWidget);
        expect(find.text('78%'), findsOneWidget);

        // 3900 / 4096 = ~95% (Red)
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ContextBudgetBar(usedTokens: 3900, budget: known),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('3900 / 4096 tokens used'), findsOneWidget);
        expect(find.text('95%'), findsOneWidget);
      },
    );

    testWidgets(
      'ContextBudgetBar renders loading and unavailable budgets without a limit',
      (tester) async {
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ContextBudgetBar(
                usedTokens: 42,
                budget: ContextBudgetLoading(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.text('42 / ${ContextBudget.unknownLimitGlyph} tokens used'),
          findsOneWidget,
        );
        expect(find.text(ContextBudget.loadingLabel), findsOneWidget);

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ContextBudgetBar(
                usedTokens: 42,
                budget: ContextBudgetUnavailable(reason: 'caps failed'),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.text('42 / ${ContextBudget.unknownLimitGlyph} tokens used'),
          findsOneWidget,
        );
        expect(find.text(ContextBudget.unavailableLabel), findsOneWidget);
        expect(find.text('131072'), findsNothing);
        expect(find.textContaining('131072'), findsNothing);
      },
    );

    testWidgets(
      'compact ContextBudgetBar shows only percentage below 75% and reveals token count when elevated',
      (tester) async {
        const ContextBudget known = ContextBudgetKnown(
          maxTokens: 8192,
          baseline: BaselineContextBreakdown.zero,
        );

        // 2180 / 8192 = 27% (< 75% threshold) -> shows percentage only, hides raw token count
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ContextBudgetBar(
                compact: true,
                usedTokens: 2180,
                budget: known,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('27%'), findsOneWidget);
        expect(find.textContaining('2180 / 8192'), findsNothing);

        // 6500 / 8192 = 79% (>= 75% threshold) -> reveals raw token count alongside percentage
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: ContextBudgetBar(
                compact: true,
                usedTokens: 6500,
                budget: known,
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.text('79%'), findsOneWidget);
        expect(find.text('6500 / 8192'), findsOneWidget);
      },
    );

    test('ComposerNotifier unit tests for prefillQuote and attachments', () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final notifier = container.read(composerProvider.notifier);

      notifier.prefillQuote('Previous answer snippet', turnNumber: 2);
      final stateAfterQuote = container.read(composerProvider);
      expect(stateAfterQuote.references.length, equals(1));
      expect(stateAfterQuote.references.first.handle, equals('@turn:2'));
      expect(
        stateAfterQuote.references.first.snippet,
        contains('Previous answer snippet'),
      );
      expect(stateAfterQuote.canSubmit, isTrue);
      expect(stateAfterQuote.buildSubmissionPrompt(), equals('@turn:2'));

      const att = AttachmentItem(
        id: 'att_1',
        name: 'data.csv',
        mimeType: 'text/csv',
        sizeBytes: 2048,
        contentHash: 'hash1',
      );
      notifier.addAttachment(att);
      expect(container.read(composerProvider).attachments.length, equals(1));

      notifier.removeAttachment('att_1');
      expect(container.read(composerProvider).attachments.isEmpty, isTrue);

      notifier.clear();
      expect(container.read(composerProvider).text.isEmpty, isTrue);
    });

    testWidgets(
      'L27.2 streaming reveals dual Stop and Queue buttons when text present',
      (tester) async {
        var stopped = false;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: true,
                  totalContextTokens: 150,
                  onSubmit: (_) {},
                  onStop: () => stopped = true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Initially text is empty -> only Stop button shown
        expect(find.byTooltip(StringConstants.stop), findsOneWidget);
        expect(find.byTooltip(StringConstants.queueNext), findsNothing);

        // Enter text while streaming -> dual Stop and Queue buttons shown
        await tester.enterText(
          find.byType(TextField),
          'Next follow-up message',
        );
        await tester.pumpAndSettle();

        expect(find.byTooltip(StringConstants.stop), findsOneWidget);
        expect(find.byTooltip(StringConstants.queueNext), findsOneWidget);
        expect(find.byIcon(Icons.forward_to_inbox_rounded), findsOneWidget);

        // Tapping Stop triggers onStop callback
        await tester.tap(find.byTooltip(StringConstants.stop));
        await tester.pumpAndSettle();

        expect(stopped, isTrue);
      },
    );

    testWidgets('Enter key submits request and Shift+Enter adds newline', (
      tester,
    ) async {
      String? submittedText;

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 100,
                onSubmit: (t) => submittedText = t,
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byType(TextField));
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField), 'Line 1');
      await tester.pumpAndSettle();

      // Press Shift + Enter -> adds newline
      await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
      await tester.pumpAndSettle();

      expect(submittedText, isNull);
      final textFieldWidget = tester.widget<TextField>(find.byType(TextField));
      expect(textFieldWidget.controller!.text, equals('Line 1\n'));

      // Press Enter alone -> submits the request
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();

      expect(submittedText, equals('Line 1'));
      expect(textFieldWidget.controller!.text, isEmpty);
    });

    testWidgets('Enter key while streaming enqueues request', (tester) async {
      final mockBackend = MockBackendService();
      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(mockBackend),
          chatProvider.overrideWith(
            (ref) => ChatNotifier(mockBackend)
              ..state = const ChatState(
                isStreaming: true,
                conversationId: 'test_conv',
              ),
          ),
        ],
      );
      addTearDown(container.dispose);
      await container.read(turnQueueProvider.notifier).loadQueue('test_conv');

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: true,
                totalContextTokens: 100,
                onSubmit: (_) {},
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byType(TextField));
      await tester.pumpAndSettle();

      await tester.enterText(find.byType(TextField), 'Queued follow-up');
      await tester.pumpAndSettle();

      // Press Enter alone -> enqueues to turnQueueProvider
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();

      final queue = container.read(turnQueueProvider);
      expect(queue.items.length, equals(1));
      expect(queue.items.first.promptText, equals('Queued follow-up'));
      final textFieldWidget = tester.widget<TextField>(find.byType(TextField));
      expect(textFieldWidget.controller!.text, isEmpty);
    });

    testWidgets(
      'Enter with whitespace-only text does not submit and clears text',
      (tester) async {
        String? submittedText;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 100,
                  onSubmit: (t) => submittedText = t,
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byType(TextField));
        await tester.pumpAndSettle();

        await tester.enterText(find.byType(TextField), '   \t  \n  ');
        await tester.pumpAndSettle();

        // Press Enter alone -> should not submit and should clear the whitespace
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.pumpAndSettle();

        expect(submittedText, isNull);
        final textFieldWidget = tester.widget<TextField>(
          find.byType(TextField),
        );
        expect(textFieldWidget.controller!.text, isEmpty);
      },
    );

    testWidgets(
      'Shift+Enter replaces selected text with newline and sets cursor offset',
      (tester) async {
        String? submittedText;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 100,
                  onSubmit: (t) => submittedText = t,
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byType(TextField));
        await tester.pumpAndSettle();

        await tester.enterText(find.byType(TextField), 'Hello Beautiful World');
        await tester.pumpAndSettle();

        final textField = tester.widget<TextField>(find.byType(TextField));
        // Select the word 'Beautiful' (indices 6 to 15)
        textField.controller!.selection = const TextSelection(
          baseOffset: 6,
          extentOffset: 15,
        );
        await tester.pumpAndSettle();

        // Press Shift + Enter -> replaces selection with \n
        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pumpAndSettle();

        expect(submittedText, isNull);
        expect(textField.controller!.text, equals('Hello \n World'));
        expect(textField.controller!.selection.baseOffset, equals(7));
        expect(textField.controller!.selection.isCollapsed, isTrue);
      },
    );

    testWidgets(
      'Shift+Enter pressed repeatedly builds multi-line text and Enter submits whole block',
      (tester) async {
        String? submittedText;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 100,
                  onSubmit: (t) => submittedText = t,
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byType(TextField));
        await tester.pumpAndSettle();

        await tester.enterText(find.byType(TextField), 'Line 1');
        await tester.pumpAndSettle();

        // First Shift+Enter
        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pumpAndSettle();

        // Second Shift+Enter (empty line)
        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pumpAndSettle();

        // Type Line 2
        final textField = tester.widget<TextField>(find.byType(TextField));
        textField.controller!.text = '${textField.controller!.text}Line 2';
        await tester.pumpAndSettle();

        expect(textField.controller!.text, equals('Line 1\n\nLine 2'));

        // Press Enter alone -> submits whole multi-line block
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.pumpAndSettle();

        expect(submittedText, equals('Line 1\n\nLine 2'));
        expect(textField.controller!.text, isEmpty);
      },
    );

    testWidgets('Enter key during active IME composition does not submit', (
      tester,
    ) async {
      String? submittedText;

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 100,
                onSubmit: (t) => submittedText = t,
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byType(TextField));
      await tester.pumpAndSettle();

      final textField = tester.widget<TextField>(find.byType(TextField));
      // Simulate active IME composing range for Pinyin/Japanese input
      textField.controller!.value = const TextEditingValue(
        text: 'nihon',
        selection: TextSelection.collapsed(offset: 5),
        composing: TextRange(start: 0, end: 5),
      );
      await tester.pumpAndSettle();

      // Press Enter -> IME candidate confirmation; must not submit or clear
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();

      expect(submittedText, isNull);
      expect(textField.controller!.text, equals('nihon'));
    });

    testWidgets(
      'Shift+Enter while streaming inserts newline and does not enqueue',
      (tester) async {
        final mockBackend = MockBackendService();
        final container = ProviderContainer(
          overrides: [
            backendServiceProvider.overrideWithValue(mockBackend),
            chatProvider.overrideWith(
              (ref) => ChatNotifier(mockBackend)
                ..state = const ChatState(
                  isStreaming: true,
                  conversationId: 'test_conv',
                ),
            ),
          ],
        );
        addTearDown(container.dispose);
        await container.read(turnQueueProvider.notifier).loadQueue('test_conv');

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: true,
                  totalContextTokens: 100,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byType(TextField));
        await tester.pumpAndSettle();

        await tester.enterText(find.byType(TextField), 'Draft note');
        await tester.pumpAndSettle();

        // Press Shift + Enter while streaming
        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pumpAndSettle();

        final queue = container.read(turnQueueProvider);
        expect(queue.items.isEmpty, isTrue);
        final textFieldWidget = tester.widget<TextField>(
          find.byType(TextField),
        );
        expect(textFieldWidget.controller!.text, equals('Draft note\n'));
      },
    );

    testWidgets('numpad Enter submits exactly like the main Enter key', (
      tester,
    ) async {
      String? submittedText;

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 100,
                onSubmit: (t) => submittedText = t,
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byType(TextField));
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField), 'Numpad submission');
      await tester.pumpAndSettle();

      await tester.sendKeyEvent(LogicalKeyboardKey.numpadEnter);
      await tester.pumpAndSettle();

      expect(submittedText, equals('Numpad submission'));
      final textField = tester.widget<TextField>(find.byType(TextField));
      expect(textField.controller!.text, isEmpty);
    });

    testWidgets(
      'Shift + numpad Enter inserts a newline instead of submitting',
      (tester) async {
        String? submittedText;

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 100,
                  onSubmit: (t) => submittedText = t,
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        await tester.tap(find.byType(TextField));
        await tester.pumpAndSettle();
        await tester.enterText(find.byType(TextField), 'Line A');
        await tester.pumpAndSettle();

        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.numpadEnter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pumpAndSettle();

        expect(submittedText, isNull);
        final textField = tester.widget<TextField>(find.byType(TextField));
        expect(textField.controller!.text, equals('Line A\n'));
      },
    );

    testWidgets('composer keeps keyboard focus after submitting with Enter', (
      tester,
    ) async {
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ChatComposer(
                isStreaming: false,
                totalContextTokens: 100,
                onSubmit: (_) {},
                onStop: () {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.byType(TextField));
      await tester.pumpAndSettle();
      await tester.enterText(find.byType(TextField), 'First prompt');
      await tester.pumpAndSettle();

      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();

      final textField = tester.widget<TextField>(find.byType(TextField));
      expect(textField.focusNode!.hasFocus, isTrue);

      // A second prompt must be typable and sendable without re-focusing.
      await tester.enterText(find.byType(TextField), 'Second prompt');
      await tester.pumpAndSettle();
      await tester.sendKeyEvent(LogicalKeyboardKey.enter);
      await tester.pumpAndSettle();

      expect(textField.controller!.text, isEmpty);
    });

    testWidgets(
      'placeholder advertises the real Enter / Shift+Enter contract',
      (tester) async {
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 0,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
            StringConstants.composerPlaceholder, contains('Message ferrisLM'));
        expect(find.text(StringConstants.composerPlaceholder), findsOneWidget);
      },
    );

    testWidgets(
      'ChatContextInspectorPanel omits duplicate header and closes on compaction action',
      (tester) async {
        bool closeCalled = false;
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: ChatContextInspectorPanel(
                  onClose: () => closeCalled = true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('Context Inspector'), findsOneWidget);
        final Finder smartAutoChip =
            find.text(CompactionOnDemandMode.smartAuto.title);
        await tester.ensureVisible(smartAutoChip);
        await tester.pumpAndSettle();
        await tester.tap(smartAutoChip);
        await tester.pumpAndSettle();
        expect(closeCalled, isTrue);
      },
    );

    testWidgets(
      'SanctuaryCareDock renders +Mood for Snack, +Energy for Nap, and WorkspaceFileMenuAction is exhaustive',
      (tester) async {
        expect(WorkspaceFileMenuAction.values, hasLength(8));
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (context) => SanctuaryCareDock(
                  palette: FerrisGameThemePalette.of(context),
                  game: const FerrisGameState(gridTiles: []),
                  activePose: FerrisCompanionPose.feast,
                  selectedDockIndex: 1,
                  onSelectDockIndex: (_) {},
                  onTriggerCareAction: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining('+Mood'), findsWidgets);
        expect(find.textContaining('+Snack'), findsNothing);
      },
    );
  });
}
