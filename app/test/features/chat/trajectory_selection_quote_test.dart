import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/markdown_renderer.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/trajectory_link_chip.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/trajectory_selection_toolbar.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_quote_link.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('TrajectoryQuoteLink Markdown & Copy-Paste Round-Trip Tests', () {
    test(
        'formats selection as canonical Markdown trajectory:// link and round-trips via tryParse and extractAll',
        () {
      final link = TrajectoryQuoteLink.fromSelection(
        messageId: 'msg-42',
        turnNumber: 3,
        roleName: 'Assistant',
        selectedText:
            'Pre-allocated decode scratch buffers eliminate per-token heap allocations.',
      );

      expect(link.messageId, 'msg-42');
      expect(link.turnNumber, 3);
      expect(link.roleName, 'Assistant');
      expect(link.provenanceLabel, 'Turn #3 · Assistant');
      expect(link.rawMarkdown, startsWith('[“Pre-allocated decode scratch'));
      expect(link.rawMarkdown, contains('](trajectory://msg-42?'));

      // Copy-pasting the Markdown link into a prompt or message extracts the exact link
      final pastedPrompt =
          'Please elaborate on ${link.rawMarkdown} and compare with MoE LRU pinning.';
      final extracted = TrajectoryQuoteLink.extractAll(pastedPrompt);
      expect(extracted, hasLength(1));
      expect(extracted.first.messageId, 'msg-42');
      expect(extracted.first.turnNumber, 3);
      expect(extracted.first.roleName, 'Assistant');
      expect(
        extracted.first.fullText,
        'Pre-allocated decode scratch buffers eliminate per-token heap allocations.',
      );

      // Removing the link from Markdown leaves clean surrounding text
      final cleaned = TrajectoryQuoteLink.removeFromMarkdown(
        pastedPrompt,
        extracted.first,
      );
      expect(cleaned, 'Please elaborate on and compare with MoE LRU pinning.');
    });

    test(
      'extracts multiple copied-and-pasted trajectory:// links in order',
      () {
        final first = TrajectoryQuoteLink.fromSelection(
          messageId: 'm1',
          turnNumber: 1,
          roleName: 'User',
          selectedText: 'First marked quote',
        );
        final second = TrajectoryQuoteLink.fromSelection(
          messageId: 'm2',
          turnNumber: 2,
          roleName: 'Assistant',
          selectedText: 'Second marked quote',
        );

        final combined =
            'Compare ${first.rawMarkdown} with ${second.rawMarkdown}';
        final extracted = TrajectoryQuoteLink.extractAll(combined);
        expect(extracted, hasLength(2));
        expect(extracted[0].fullText, 'First marked quote');
        expect(extracted[1].fullText, 'Second marked quote');
      },
    );
  });

  group('StreamingMarkdownRenderer & TrajectoryLinkChip Widget Tests', () {
    testWidgets(
      'renders trajectory:// Markdown link as special TrajectoryLinkChip and opens copy dialog on tap',
      (tester) async {
        final link = TrajectoryQuoteLink.fromSelection(
          messageId: 'turn-7',
          turnNumber: 7,
          roleName: 'Assistant',
          selectedText: 'Dynamic GPU expert slot budget saturates 92% of VRAM.',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Padding(
                padding: const EdgeInsets.all(16.0),
                child: StreamingMarkdownRenderer(
                  content: 'Here is the quoted insight: ${link.rawMarkdown}',
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(TrajectoryLinkChip), findsOneWidget);
        expect(find.text('Turn #7 · Assistant'), findsOneWidget);

        // Tapping the chip opens the inspection modal with Copy Markdown Link & Copy Text actions
        await tester.tap(find.byKey(const Key('trajectory_link_chip_turn-7')));
        await tester.pumpAndSettle();

        expect(
          find.text('Dynamic GPU expert slot budget saturates 92% of VRAM.'),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('trajectory_link_copy_markdown_btn')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('trajectory_link_copy_text_btn')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'inserting or pasting a trajectory:// link into ChatComposer renders TrajectoryLinkChip in tray and supports removal',
      (tester) async {
        final container = ProviderContainer(
          overrides: [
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

        final link = TrajectoryQuoteLink.fromSelection(
          messageId: 'msg-99',
          turnNumber: 4,
          roleName: 'Assistant',
          selectedText: 'Zero allocations in decode loop',
        );

        container.read(composerProvider.notifier).insertTrajectoryQuote(link);
        await tester.pumpAndSettle();

        // Composer text contains the Markdown link AND renders the special TrajectoryLinkChip
        expect(
          container.read(composerProvider).text,
          contains(link.rawMarkdown),
        );
        expect(find.byType(TrajectoryLinkChip), findsOneWidget);
        expect(find.text('Turn #4 · Assistant'), findsOneWidget);

        // Removing via the chip delete icon removes the Markdown link from composer text
        await tester.tap(
          find.byKey(const Key('remove_trajectory_link_msg-99')),
        );
        await tester.pumpAndSettle();

        expect(find.byType(TrajectoryLinkChip), findsNothing);
        expect(
          container.read(composerProvider).text,
          isNot(contains(link.rawMarkdown)),
        );
      },
    );

    test(
      'TrajectorySelectionToolbar computes accurate word count and configurable search URL',
      () {
        expect(
          TrajectorySelectionToolbar.countWords(
            '  Smart GPU expert residency and LRU pinning  ',
          ),
          7,
        );
        final String defaultUrl = TrajectorySelectionToolbar.buildWebSearchUrl(
          'Rust wgpu MoE kernel',
        );
        expect(
          defaultUrl,
          'https://duckduckgo.com/?q=Rust+wgpu+MoE+kernel',
        );
        expect(Uri.parse(defaultUrl).host, equals('duckduckgo.com'));
        expect(
          TrajectorySelectionToolbar.buildWebSearchUrl(
            'Rust wgpu',
            baseUrl: 'https://search.local/query?text=',
          ),
          'https://search.local/query?text=Rust+wgpu',
        );
        expect(
          TrajectorySelectionToolbar.buildWebSearchUrl(
            'Rust wgpu',
            baseUrl: 'https://search.local/find/{query}/docs',
          ),
          'https://search.local/find/Rust+wgpu/docs',
        );
      },
    );
  });

  group('Responsive Two-Column Compact Left Panel Tests', () {
    testWidgets(
      'ConversationRail in compact two-column mode renders single-row compact header without redundant title',
      (tester) async {
        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: const MaterialApp(
              home: Scaffold(
                body: ConversationRail(
                  width: LayoutConstants.railTabletWidth,
                  isCompact: true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('conversation_rail_compact_header_row')),
          findsOneWidget,
        );
        // Single-row compact header shows the "Chats" section title exactly once
        // (never duplicated above the row) beside the New Chat / Collapse actions.
        expect(
          find.descendant(
            of: find.byKey(const Key('conversation_rail_compact_header_row')),
            matching: find.text('Chats'),
          ),
          findsOneWidget,
        );
        expect(find.text('Chats'), findsOneWidget);
        // Header actions keep a 48 dp hit target across platforms.
        for (final String key in <String>[
          'conversation_rail_new_chat_button',
          'conversation_rail_collapse_button',
        ]) {
          final Size size = tester.getSize(find.byKey(Key(key)));
          expect(size.width, greaterThanOrEqualTo(kMinInteractiveDimension));
        }
      },
    );

    testWidgets(
      'SettingsScreen uses compact 200dp left category pane in two-column tablet layout and 264dp on desktop',
      (tester) async {
        tester.view.physicalSize = const Size(800, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          const ProviderScope(child: MaterialApp(home: SettingsScreen())),
        );
        await tester.pumpAndSettle();

        final compactPaneBox = tester.widget<SizedBox>(
          find.byKey(const Key('settings_category_left_pane')),
        );
        expect(
          compactPaneBox.width,
          LayoutConstants.settingsCategoryPaneCompactWidth,
        );

        // Expand to full desktop width (>= 1024 dp)
        tester.view.physicalSize = const Size(1280, 900);
        await tester.pumpAndSettle();

        final desktopPaneBox = tester.widget<SizedBox>(
          find.byKey(const Key('settings_category_left_pane')),
        );
        expect(desktopPaneBox.width, LayoutConstants.settingsCategoryPaneWidth);
      },
    );
  });
}
