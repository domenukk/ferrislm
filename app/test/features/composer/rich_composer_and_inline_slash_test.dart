import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/markdown/flm_inline_rich_tokens.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/trajectory_link_chip.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/composer/domain/composer_inline_tokenizer.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_quote_link.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/rich_composer_text_controller.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_commands_sheet.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/ids.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

class _RecordingSlashBackend extends MockBackendService
    implements SlashCapableBackendService {
  final List<String> executedSlashCommands = <String>[];
  final List<String> dispatchedModelPrompts = <String>[];

  _RecordingSlashBackend()
      : super(
          firstTokenDelay: Duration.zero,
          interTokenDelay: Duration.zero,
          toolExecutionDelay: Duration.zero,
          downloadStepDelay: Duration.zero,
          initialConversations: <ConversationSummary>[
            ConversationSummary(
              id: const ConversationId(field0: 'conv_inline_slash'),
              title: 'Inline Slash Test',
              createdAt: BigInt.zero,
              updatedAt: BigInt.zero,
              messageCount: BigInt.zero,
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
    executedSlashCommands.add(cmd);
    if (cmd.trim().toLowerCase() == '/clear') {
      return const SlashOutcomeClear();
    }
    return SlashOutcomeMessage(text: 'Executed $cmd');
  }

  @override
  Stream<TurnEvent> send(String conv, UserInput input) {
    dispatchedModelPrompts.add(input.text);
    return super.send(conv, input);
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

void _expectContiguousPartition(
  String text,
  List<ComposerInlineToken> tokens,
) {
  if (text.isEmpty) {
    expect(tokens, isEmpty);
    return;
  }
  int cursor = 0;
  final StringBuffer rebuilt = StringBuffer();
  for (final ComposerInlineToken token in tokens) {
    expect(token.start, equals(cursor));
    expect(token.end, greaterThan(token.start));
    expect(token.text, equals(text.substring(token.start, token.end)));
    rebuilt.write(token.text);
    cursor = token.end;
  }
  expect(cursor, equals(text.length));
  expect(rebuilt.toString(), equals(text));
}

void _collectLeafSpans(InlineSpan span, List<TextSpan> leaves) {
  expect(span, isA<TextSpan>(), reason: 'Composer must never emit WidgetSpan');
  final TextSpan textSpan = span as TextSpan;
  final List<InlineSpan>? children = textSpan.children;
  if (children == null || children.isEmpty) {
    if ((textSpan.text ?? '').isNotEmpty) {
      leaves.add(textSpan);
    }
    return;
  }
  if ((textSpan.text ?? '').isNotEmpty) {
    leaves.add(TextSpan(text: textSpan.text, style: textSpan.style));
  }
  for (final InlineSpan child in children) {
    _collectLeafSpans(child, leaves);
  }
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  final SlashCommand statusCmd = SlashCommand(
    command: '/status',
    description: 'Show session status',
    usage: '/status',
    icon: Icons.analytics_outlined,
    category: 'Diagnostics',
  );
  final SlashCommand compactCmd = SlashCommand.defaultCommands.firstWhere(
    (SlashCommand c) => c.command == '/compact',
  );

  group('Part 1 & 2: Cursor-aware slash insertion & autocomplete', () {
    test(
      'replaces partial mid-line /st with /status without prepending to index 0',
      () {
        const String input = 'please check /st';
        final ({String text, int cursorOffset}) result =
            insertSlashCommandAtCursor(
          text: input,
          selection: const TextSelection.collapsed(offset: input.length),
          command: statusCmd,
        );
        expect(result.text, equals('please check /status '));
        expect(result.cursorOffset, equals('please check /status '.length));
      },
    );

    test(
      'replaces mid-sentence /co preserving suffix without double spaces',
      () {
        const String input = 'hello /co world';
        final int cursorAfterCo = input.indexOf(' world');
        final ({String text, int cursorOffset}) result =
            insertSlashCommandAtCursor(
          text: input,
          selection: TextSelection.collapsed(offset: cursorAfterCo),
          command: compactCmd,
        );
        expect(result.text, equals('hello /compact world'));
        expect(result.cursorOffset, equals('hello /compact '.length));
      },
    );

    test(
      'inserts slash command cleanly at cursor without active trigger',
      () {
        const String input = 'hello world';
        final ({String text, int cursorOffset}) result =
            insertSlashCommandAtCursor(
          text: input,
          selection: const TextSelection.collapsed(offset: 5),
          command: statusCmd,
        );
        expect(result.text, equals('hello /status world'));
        expect(result.cursorOffset, equals('hello /status '.length));
      },
    );

    test(
      'ComposerDropHandler preserves cursorOffset when inserting dropped text',
      () {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);
        final ComposerNotifier notifier =
            container.read(composerProvider.notifier);
        notifier.updateText('before after');
        int? updatedCursor;
        final bool applied = ComposerDropHandler.applyDropToNotifier(
          notifier: notifier,
          currentText: 'before after',
          data: const SelectedTextDropPayload(selectedText: 'MIDDLE'),
          cursorOffset: 6,
          onCursorUpdated: (int offset) => updatedCursor = offset,
        );
        expect(applied, isTrue);
        expect(container.read(composerProvider).displayText,
            equals('before MIDDLE after'));
        expect(updatedCursor, equals('before MIDDLE'.length));
      },
    );

    testWidgets(
      'ChatComposer mid-line slash autocomplete includes runtime commands and replaces /token in place',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);
        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 128,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        container.read(composerProvider.notifier).applyRuntimeCatalogJson(
              '[{"name":"/status","usage":"/status","description":"Live runtime status","category":"Diagnostics"}]',
            );
        await tester.pump();

        final Finder fieldFinder =
            find.byKey(const Key(ComposerConstants.textFieldKey));
        final TextField tf = tester.widget<TextField>(fieldFinder);
        expect(tf.controller, isA<RichComposerTextController>());

        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, 'please check /statu');
        await tester.pump();

        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsOneWidget);
        expect(find.text('/status'), findsOneWidget);

        await tester.sendKeyDownEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.tab);
        await tester.pump();

        expect(tf.controller!.text, equals('please check /status '));
        expect(
          tf.controller!.selection.baseOffset,
          equals('please check /status '.length),
        );
        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsNothing);
      },
    );

    testWidgets(
      'SlashCommandsSheet restores saved cursor and replaces mid-sentence /co without prepending',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 128,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder fieldFinder =
            find.byKey(const Key(ComposerConstants.textFieldKey));
        final TextField tf = tester.widget<TextField>(fieldFinder);

        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, 'hello /co world');
        await tester.pump();
        tf.controller!.selection = const TextSelection.collapsed(offset: 9);
        await tester.pump();

        // Leading actions collapse while typing; unfold via chevron then open >/ sheet.
        await tester.tap(
          find.byKey(
              const ValueKey<String>(ComposerConstants.unfoldChevronKey)),
        );
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const ValueKey<String>(ComposerConstants.slashButtonKey)),
        );
        await tester.pumpAndSettle();
        expect(find.byType(SlashCommandsSheet), findsOneWidget);

        await tester.enterText(
          find.byKey(const ValueKey<String>('slash_sheet_search_field')),
          'compact',
        );
        await tester.pumpAndSettle();

        await tester.tap(
          find.byKey(const ValueKey<String>('slash_command_item_compact')),
        );
        await tester.pumpAndSettle();

        expect(find.byType(SlashCommandsSheet), findsNothing);
        expect(tf.controller!.text, equals('hello /compact world'));
        expect(
          tf.controller!.selection.baseOffset,
          equals('hello /compact '.length),
        );
      },
    );
  });

  group('Part 1 & 2: Tokenizer invariants & RichComposerTextController', () {
    test(
      'tokenizes code fences, inline code, URLs, paths, mentions, and formatting contiguously',
      () {
        const String sample = '!cargo check\n'
            '> quoted /status line\n'
            'Check /status and https://x.com/help and /usr/bin/env and src/plan.rs.\n'
            'See @file:src/main.rs, @lib/app.dart:12, @Cargo.toml, and @agent:sub1!\n'
            'Inline `/status` and ``@file:ignored.rs`` plus **bold**, *italic*, ~~strike~~.\n'
            '```rust\n/not_a_cmd\n@file:inside_fence.rs\n```';
        final List<ComposerInlineToken> tokens =
            ComposerInlineTokenizer.tokenize(
          sample,
          knownSlashCommandsLower:
              ComposerInlineTokenizer.defaultKnownSlashCommandsLower,
          includeMarkdownFormatting: true,
        );
        _expectContiguousPartition(sample, tokens);

        final List<String> slashTokens = tokens
            .where((t) => t.kind == ComposerInlineTokenKind.slashCommand)
            .map((t) => t.text)
            .toList();
        expect(slashTokens, equals(<String>['/status']));

        final List<String> fileTokens = tokens
            .where((t) => t.kind == ComposerInlineTokenKind.fileMention)
            .map((t) => t.text)
            .toList();
        expect(
          fileTokens,
          equals(<String>[
            '@file:src/main.rs',
            '@lib/app.dart:12',
            '@Cargo.toml',
          ]),
        );

        final List<String> refTokens = tokens
            .where((t) => t.kind == ComposerInlineTokenKind.trajectoryRef)
            .map((t) => t.text)
            .toList();
        expect(refTokens, equals(<String>['@agent:sub1']));

        expect(
          tokens.any(
            (t) =>
                t.kind == ComposerInlineTokenKind.inlineShell && t.text == '!',
          ),
          isTrue,
        );
        expect(
          tokens.any(
            (t) =>
                t.kind == ComposerInlineTokenKind.blockquote &&
                t.text == '> quoted /status line',
          ),
          isTrue,
        );
        expect(
          tokens.any(
            (t) =>
                t.kind == ComposerInlineTokenKind.inlineCode &&
                t.text == '`/status`',
          ),
          isTrue,
        );
        expect(
          tokens.any(
            (t) =>
                t.kind == ComposerInlineTokenKind.fencedCode &&
                t.text.contains('/not_a_cmd'),
          ),
          isTrue,
        );
        expect(
          tokens.any(
            (t) =>
                t.kind == ComposerInlineTokenKind.bold && t.text == '**bold**',
          ),
          isTrue,
        );
        expect(
          tokens.any(
            (t) =>
                t.kind == ComposerInlineTokenKind.italic &&
                t.text == '*italic*',
          ),
          isTrue,
        );
        expect(
          tokens.any(
            (t) =>
                t.kind == ComposerInlineTokenKind.strikethrough &&
                t.text == '~~strike~~',
          ),
          isTrue,
        );
      },
    );

    testWidgets(
      'RichComposerTextController preserves exact 1:1 UTF-16 length and IME composing underline',
      (WidgetTester tester) async {
        const String richSample =
            'Run /status on @file:src/main.rs @lib/app.dart:12 '
            '@agent:sub1 with `inline_code`, **bold**, *italic*, ~~strike~~, '
            'https://x.com/help, and:\n'
            '> quote\n'
            '```rust\n/status\n```';
        final int composingStart = richSample.indexOf('status');
        final int composingEnd = composingStart + 'status'.length;

        final RichComposerTextController controller =
            RichComposerTextController();
        addTearDown(controller.dispose);
        controller.value = TextEditingValue(
          text: richSample,
          selection: TextSelection.collapsed(offset: composingEnd),
          composing: TextRange(start: composingStart, end: composingEnd),
        );

        late TextSpan builtSpan;
        late Color primaryColor;
        await tester.pumpWidget(
          MaterialApp(
            theme: AppTheme.dark(),
            home: Builder(
              builder: (BuildContext context) {
                primaryColor = Theme.of(context).colorScheme.primary;
                builtSpan = controller.buildTextSpan(
                  context: context,
                  style: Theme.of(context).textTheme.bodyMedium,
                  withComposing: true,
                );
                return const SizedBox.shrink();
              },
            ),
          ),
        );

        expect(builtSpan.toPlainText(), equals(richSample));
        expect(builtSpan.toPlainText().length, equals(richSample.length));

        final List<TextSpan> leaves = <TextSpan>[];
        _collectLeafSpans(builtSpan, leaves);

        // Verify composing underline is overlaid right on the 'status' slice while keeping primary slash styling.
        final TextSpan composedSlice = leaves.firstWhere(
          (TextSpan s) => s.text == 'status',
        );
        expect(
          composedSlice.style?.decoration?.contains(TextDecoration.underline),
          isTrue,
        );
        expect(composedSlice.style?.color, equals(primaryColor));
        expect(composedSlice.style?.fontWeight, equals(FontWeight.w700));

        // Verify `/help` inside `https://x.com/help` is NOT colored as a slash command.
        final TextSpan urlLeaf = leaves.firstWhere(
          (TextSpan s) => (s.text ?? '').contains('https://x.com/help'),
        );
        expect(urlLeaf.style?.color, isNot(equals(primaryColor)));

        // Verify `/status` inside fenced code block is monospace code, NOT slash command primary.
        final TextSpan fencedLeaf = leaves.firstWhere(
          (TextSpan s) => (s.text ?? '').contains('\n/status\n'),
        );
        expect(
            fencedLeaf.style?.color, equals(ThemeConstants.darkInlineCodeFg));
      },
    );
  });

  group('Part 1 & 2: Inline slash extraction & ChatNotifier evaluation', () {
    test(
      'extractInlineSlashCommand ignores code/URLs/quotes and preserves leading envelopes',
      () {
        final List<SlashCommand> catalog = SlashCommand.defaultCommands;

        expect(
          extractInlineSlashCommand(
            prompt: 'Inspect `/status` in https://x.com/help and /usr/bin/env',
            catalog: catalog,
          ),
          isNull,
        );
        expect(
          extractInlineSlashCommand(
            prompt: '```bash\n/status\n```',
            catalog: catalog,
          ),
          isNull,
        );

        final InlineSlashInvocation? leadingWithEnvelope =
            extractInlineSlashCommand(
          prompt: '<SYSTEM> voice </SYSTEM>\n'
              '@file:src/main.rs\n'
              '/help',
          catalog: catalog,
        );
        expect(leadingWithEnvelope, isNotNull);
        expect(leadingWithEnvelope!.isLeading, isTrue);
        expect(leadingWithEnvelope.commandLine, equals('/help'));
        expect(leadingWithEnvelope.remainingPrompt, isEmpty);

        final InlineSlashInvocation? midLineZeroArg = extractInlineSlashCommand(
          prompt: '@file:src/main.rs\nCheck main.rs /status please',
          catalog: catalog,
        );
        expect(midLineZeroArg, isNotNull);
        expect(midLineZeroArg!.isLeading, isFalse);
        expect(midLineZeroArg.commandLine, equals('/status'));
        expect(
          midLineZeroArg.remainingPrompt,
          equals('@file:src/main.rs\nCheck main.rs please'),
        );

        final InlineSlashInvocation? midLineWithArg = extractInlineSlashCommand(
          prompt: 'context note /model qwen3-32b',
          catalog: catalog,
        );
        expect(midLineWithArg, isNotNull);
        expect(midLineWithArg!.isLeading, isFalse);
        expect(midLineWithArg.commandLine, equals('/model qwen3-32b'));
        expect(midLineWithArg.remainingPrompt, equals('context note'));

        final InlineSlashInvocation? midLineTrailingEmpty =
            extractInlineSlashCommand(
          prompt: 'explain borrow checker /btw',
          catalog: catalog,
        );
        expect(midLineTrailingEmpty, isNotNull);
        expect(
          midLineTrailingEmpty!.commandLine,
          equals('/btw explain borrow checker'),
        );
        expect(midLineTrailingEmpty.remainingPrompt, isEmpty);
      },
    );

    test(
      'ChatNotifier evaluates mid-line /status once and dispatches remaining prompt without duplicating user message',
      () async {
        final _RecordingSlashBackend backend = _RecordingSlashBackend();
        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(backend),
          ],
        );
        addTearDown(container.dispose);

        final ChatNotifier chatNotifier = container.read(chatProvider.notifier);
        await chatNotifier.loadConversation('conv_inline_slash');

        await chatNotifier.sendMessage('Check main.rs /status', const []);

        expect(backend.executedSlashCommands, equals(<String>['/status']));
        final List<ChatMessage> msgs = container.read(chatProvider).messages;
        final List<ChatMessage> userMsgs =
            msgs.where((ChatMessage m) => m.role.isUser).toList();
        expect(userMsgs, hasLength(1));
        expect(userMsgs.single.content, equals('Check main.rs /status'));
        expect(
          msgs.any((ChatMessage m) => m.content.contains('### Session Status')),
          isTrue,
        );
        expect(
            backend.dispatchedModelPrompts, equals(<String>['Check main.rs']));
        backend.dispatchedModelPrompts.clear();

        // Inline /clear must NOT dispatch any remaining prose after clearing.
        await chatNotifier.sendMessage('Drop this /clear', const []);
        expect(container.read(chatProvider).messages, isEmpty);
        expect(backend.dispatchedModelPrompts, isEmpty);

        // `/status` inside inline backticks must NOT execute as a slash command.
        final int slashCountBefore = backend.executedSlashCommands.length;
        await chatNotifier.sendMessage('Document `/status` behavior', const []);
        expect(backend.executedSlashCommands.length, equals(slashCountBefore));
      },
    );
  });

  group('Part 3: High-contrast chat bubble rendering parity', () {
    testWidgets(
      'MessageBubbleContentContainer renders rich inline pills on primary user bubbles without duplicating pure leading @handle lines',
      (WidgetTester tester) async {
        final TrajectoryQuoteLink quoteLink = TrajectoryQuoteLink.fromSelection(
          messageId: 'msg_prev_9',
          turnNumber: 2,
          roleName: 'Assistant',
          selectedText: 'Lock-free slot pool invariant',
        );
        final String reviewBlock = LineReviewComment.formatPromptBlock(
          const <LineReviewComment>[
            LineReviewComment(
              id: 'lc_1',
              filePath: 'src/main.rs',
              lineNumber: 42,
              lineContent: 'fn main() {}',
              comment: 'Tighten error context',
            ),
          ],
        );
        final String visibleBody = '@file:src/leading.rs @agent:explorer\n'
            'Please run /status on @lib/app.dart:12 with @agent:worker, '
            '`inline_fn()`, ${quoteLink.rawMarkdown}, and '
            '[Docs](https://example.com/docs).';
        final ChatMessage userMessage = ChatMessage(
          id: 'msg_user_rich_1',
          role: MessageRole.user,
          content: '$reviewBlock\n$visibleBody',
          attachments: const <AttachmentItem>[
            AttachmentItem(
              id: 'att_1',
              name: 'trace.json',
              mimeType: 'application/json',
              sizeBytes: 1200,
              contentHash: 'hash_trace_1',
              measuredTokens: 88,
            ),
          ],
          createdAt: DateTime.utc(2026, 12, 1),
        );

        for (final ThemeData theme in <ThemeData>[
          AppTheme.dark(),
          AppTheme.light(),
        ]) {
          await tester.pumpWidget(
            ProviderScope(
              overrides: <Override>[
                backendServiceProvider.overrideWithValue(MockBackendService()),
              ],
              child: MaterialApp(
                theme: theme,
                home: Scaffold(
                  body: SingleChildScrollView(
                    child: MessageBubbleContentContainer(
                      message: userMessage,
                      content: visibleBody,
                      isUser: true,
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          // Leading pure @handle line renders in the top tray, NOT duplicated in body text.
          final Finder topTray =
              find.byKey(const Key('message_context_tray_msg_user_rich_1'));
          expect(topTray, findsOneWidget);
          expect(
            tester.widget<AttachmentTray>(topTray).isOnPrimaryBubble,
            isTrue,
          );
          expect(
            find.descendant(
              of: topTray,
              matching: find.byKey(
                const Key('trajectory_ref_badge_@file:src/leading.rs'),
              ),
            ),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('trajectory_ref_badge_@file:src/leading.rs')),
            findsOneWidget,
          );
          expect(
            find.byKey(const Key('trajectory_ref_badge_@agent:explorer')),
            findsOneWidget,
          );

          // Mid-sentence inline tokens render inside the bubble body with isOnPrimaryBubble: true.
          final Finder slashPill =
              find.byKey(const Key('inline_slash_command_pill_/status'));
          expect(slashPill, findsOneWidget);
          expect(
            tester
                .widget<FlmInlineSlashCommandPill>(
                  find.byType(FlmInlineSlashCommandPill),
                )
                .isOnPrimaryBubble,
            isTrue,
          );

          final Finder inlineFilePill =
              find.byKey(const Key('inline_code_file_pill_@lib/app.dart:12'));
          expect(inlineFilePill, findsOneWidget);
          expect(find.text('app.dart:12'), findsOneWidget);

          final Finder inlineAgentBadge =
              find.byKey(const Key('trajectory_ref_badge_@agent:worker'));
          expect(inlineAgentBadge, findsOneWidget);

          final TrajectoryLinkChip renderedQuote =
              tester.widget<TrajectoryLinkChip>(
            find.byType(TrajectoryLinkChip),
          );
          expect(renderedQuote.isOnPrimaryBubble, isTrue);

          final UnifiedContextPill commentPill =
              tester.widget<UnifiedContextPill>(
            find.byType(UnifiedContextPill),
          );
          expect(commentPill.isOnPrimaryBubble, isTrue);

          final AttachmentChip attachmentChip = tester.widget<AttachmentChip>(
            find.byType(AttachmentChip),
          );
          expect(attachmentChip.isOnPrimaryBubble, isTrue);

          expect(find.text('inline_fn()'), findsOneWidget);

          // External link chip is borderless and primary-bubble aware.
          final FlmMarkdownExternalLinkChip extChip =
              tester.widget<FlmMarkdownExternalLinkChip>(
            find.byType(FlmMarkdownExternalLinkChip),
          );
          expect(extChip.isOnPrimaryBubble, isTrue);
          final Container extContainer = tester.widget<Container>(
            find
                .descendant(
                  of: find.byType(FlmMarkdownExternalLinkChip),
                  matching: find.byType(Container),
                )
                .first,
          );
          final BoxDecoration? extDeco =
              extContainer.decoration as BoxDecoration?;
          expect(extDeco?.border, isNull);
        }
      },
    );

    test(
      'ComposerState.buildSubmissionPrompt preserves quoteLinks when omitted from text without duplicating embedded links',
      () {
        final TrajectoryQuoteLink quote = TrajectoryQuoteLink.fromSelection(
          messageId: 'msg_q_1',
          turnNumber: 3,
          roleName: 'Assistant',
          selectedText: 'Atomic swap preserves ordering',
        );
        final ComposerState detachedQuote = ComposerState(
          text: 'Explain this invariant',
          quoteLinks: <TrajectoryQuoteLink>[quote],
        );
        expect(
          detachedQuote.buildSubmissionPrompt(),
          equals('${quote.rawMarkdown}\nExplain this invariant'),
        );

        final ComposerState quoteOnly = ComposerState(
          text: '',
          quoteLinks: <TrajectoryQuoteLink>[quote],
        );
        expect(quoteOnly.canSubmit, isTrue);
        expect(quoteOnly.buildSubmissionPrompt(), equals(quote.rawMarkdown));

        final ComposerState alreadyEmbedded = ComposerState(
          text: '${quote.rawMarkdown}\nExplain this invariant',
          quoteLinks: <TrajectoryQuoteLink>[quote],
        );
        expect(
          quote.rawMarkdown
              .allMatches(alreadyEmbedded.buildSubmissionPrompt())
              .length,
          equals(1),
        );
      },
    );

    testWidgets(
      'MessageBubbleContentContainer keeps unknown /stCheck and /usr/bin/env as plain text, strips raw <code_review_comments>, and renders blockquotes/fences/mentions cleanly',
      (WidgetTester tester) async {
        for (final String unknownSlashPrompt in <String>[
          '/stCheck status',
          '/usr/bin/env python3',
        ]) {
          final ChatMessage msg = ChatMessage(
            id: 'msg_unknown_${unknownSlashPrompt.hashCode}',
            role: MessageRole.user,
            content: unknownSlashPrompt,
            createdAt: DateTime.utc(2026, 12, 6),
          );
          await tester.pumpWidget(
            ProviderScope(
              overrides: <Override>[
                backendServiceProvider.overrideWithValue(MockBackendService()),
              ],
              child: MaterialApp(
                theme: AppTheme.dark(),
                home: Scaffold(
                  body: MessageBubbleContentContainer(
                    message: msg,
                    content: unknownSlashPrompt,
                    isUser: true,
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();

          expect(
            find.byKey(const Key('message_slash_command_badge')),
            findsNothing,
            reason: '"$unknownSlashPrompt" must not render as a slash badge',
          );
          expect(find.text(unknownSlashPrompt), findsOneWidget);
        }

        // Known alias `/status` still renders MessageSlashCommandBadge.
        final ChatMessage aliasMsg = ChatMessage(
          id: 'msg_alias_status',
          role: MessageRole.user,
          content: '/status',
          createdAt: DateTime.utc(2026, 12, 6),
        );
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: Scaffold(
                body: MessageBubbleContentContainer(
                  message: aliasMsg,
                  content: aliasMsg.content,
                  isUser: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('message_slash_command_badge')),
          findsOneWidget,
        );

        // Raw `<code_review_comments>` passed directly in `content` never leaks XML
        // and still splits pure leading `@file:` handles into the top tray without duplication.
        final String reviewBlock = LineReviewComment.formatPromptBlock(
          const <LineReviewComment>[
            LineReviewComment(
              id: 'lc_raw_1',
              filePath: 'src/lib.rs',
              lineNumber: 14,
              lineContent: 'pub fn run() {}',
              comment: 'Document panic contract',
            ),
          ],
        );
        final String rawPrompt = '$reviewBlock\n'
            '@file:src/main.rs#L10-20\n'
            '> Quoted rationale\n\n'
            'Check @script.py, @src/main.rs:10-20, @tool:read_file, and `cargo test`.\n\n'
            '```rust\nlet x = 1;\n```';
        final ChatMessage rawMsg = ChatMessage(
          id: 'msg_raw_xml_1',
          role: MessageRole.user,
          content: rawPrompt,
          createdAt: DateTime.utc(2026, 12, 6),
        );
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: Scaffold(
                body: SingleChildScrollView(
                  child: MessageBubbleContentContainer(
                    message: rawMsg,
                    content: rawPrompt,
                    isUser: true,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.textContaining('<code_review_comments>'), findsNothing);
        expect(find.textContaining('</code_review_comments>'), findsNothing);
        expect(
          find.byKey(const Key('sent_line_comment_src/lib.rs_14')),
          findsOneWidget,
        );
        expect(
          find.byKey(
            const Key('trajectory_ref_badge_@file:src/main.rs#L10-20'),
          ),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('inline_code_file_pill_@script.py')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('inline_code_file_pill_@src/main.rs:10-20')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('trajectory_ref_badge_@tool:read_file')),
          findsOneWidget,
        );
        expect(find.text('cargo test'), findsOneWidget);
        expect(find.text('Quoted rationale'), findsOneWidget);

        // Comment-only user MessageBubble (empty prose after stripping XML) must remain visible.
        final ChatMessage commentOnlyMsg = ChatMessage(
          id: 'msg_comment_only_1',
          role: MessageRole.user,
          content: reviewBlock,
          createdAt: DateTime.utc(2026, 12, 6),
        );
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              theme: AppTheme.dark(),
              home: Scaffold(
                body: MessageBubble(message: commentOnlyMsg),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('sent_line_comment_src/lib.rs_14')),
          findsOneWidget,
        );
      },
    );
  });
}
