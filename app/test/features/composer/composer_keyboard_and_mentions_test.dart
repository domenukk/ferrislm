import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';

const List<ComposerMentionCandidate> _kWorkspaceMentionCatalog =
    <ComposerMentionCandidate>[
  ComposerMentionCandidate(
    handle: '@src/main.rs',
    title: 'main.rs',
    subtitle: 'src/main.rs',
    category: ComposerMentionCategory.file,
  ),
  ComposerMentionCandidate(
    handle: '@src/raw_terminal_io.rs',
    title: 'raw_terminal_io.rs',
    subtitle: 'src/raw_terminal_io.rs',
    category: ComposerMentionCategory.file,
  ),
  ComposerMentionCandidate(
    handle: '@agent:explorer',
    title: 'explorer',
    subtitle: 'qwen3.5-4b',
    category: ComposerMentionCategory.subagent,
  ),
];

void main() {
  group('L133.C.1 Composer Keyboard Navigation, Popups, Shell Pill & Shift+Tab',
      () {
    test(
        'ComposerAgentProfile enhanced enum cycles deterministically build -> plan -> verify -> build',
        () {
      ComposerAgentProfile current = ComposerAgentProfile.build;
      final List<String> visitedBadges = <String>[];

      for (int step = 0; step < 4; step++) {
        final String label = switch (current) {
          ComposerAgentProfile.build => current.badgeLabel,
          ComposerAgentProfile.plan => current.badgeLabel,
          ComposerAgentProfile.verify => current.badgeLabel,
        };
        visitedBadges.add(label);
        current = current.nextProfile;
      }

      expect(
        visitedBadges,
        equals(<String>['BUILD', 'PLAN', 'VERIFY', 'BUILD']),
      );
    });

    test(
        'ComposerMentionCandidate keeps defaultCatalog empty and ranks dynamic prefix/subsequence matches',
        () {
      expect(ComposerMentionCandidate.defaultCatalog, isEmpty);

      final List<ComposerMentionCandidate> matches =
          ComposerMentionCandidate.filterCandidates(
        _kWorkspaceMentionCatalog,
        'raw_term',
      );
      expect(matches, isNotEmpty);
      expect(
        matches.first.handle,
        equals('@src/raw_terminal_io.rs'),
      );
      expect(matches.first.category, equals(ComposerMentionCategory.file));

      final List<ComposerMentionCandidate> agentMatches =
          ComposerMentionCandidate.filterCandidates(
        _kWorkspaceMentionCatalog,
        'explorer',
      );
      expect(agentMatches, isNotEmpty);
      expect(agentMatches.first.handle, equals('@agent:explorer'));
      expect(
        agentMatches.first.category,
        equals(ComposerMentionCategory.subagent),
      );
    });

    testWidgets(
      'Shift+Tab cycles ComposerAgentProfile (BUILD -> PLAN -> VERIFY) via Focus.onKeyEvent',
      (WidgetTester tester) async {
        final List<ComposerAgentProfile> observedProfiles =
            <ComposerAgentProfile>[];

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 128,
                  onSubmit: (_) {},
                  onStop: () {},
                  onAgentProfileChanged: observedProfiles.add,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(ComposerAgentProfilePill.pillKey), findsNothing);

        final Finder textField =
            find.byKey(const Key('chat_composer_text_field'));
        await tester.tap(textField);
        await tester.pump();

        // Press Shift+Tab -> PLAN
        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pump();

        // Press Shift+Tab -> VERIFY
        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pump();

        // Press Shift+Tab -> BUILD
        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pump();

        expect(
          observedProfiles,
          equals(<ComposerAgentProfile>[
            ComposerAgentProfile.plan,
            ComposerAgentProfile.verify,
            ComposerAgentProfile.build,
          ]),
        );
      },
    );

    testWidgets(
      '/ slash command autocomplete opens on /, navigates with ArrowDown/ArrowUp, and accepts with Enter',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 64,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder textField =
            find.byKey(const Key('chat_composer_text_field'));
        await tester.tap(textField);
        await tester.enterText(textField, '/');
        await tester.pump();

        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsOneWidget);

        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowDown);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();

        await tester.sendKeyDownEvent(LogicalKeyboardKey.enter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.enter);
        await tester.pump();

        final TextField tfWidget = tester.widget<TextField>(textField);
        expect(tfWidget.controller?.text.startsWith('/'), isTrue);
        expect(tfWidget.controller?.text.length, greaterThan(1));
      },
    );

    testWidgets(
      '@ mention popup resolves workspace files + subagents dynamically, navigates with ArrowDown/ArrowUp, accepts with Tab, and dismisses with Escape',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 64,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Settle initial async workspace discovery before clearing state to empty.
        container.read(projectProvider.notifier);
        await tester.pumpAndSettle();

        // With an empty workspace and zero subagents, no leaked hardcoded paths appear.
        container.read(projectProvider.notifier).state = const ProjectState();
        final Finder textField =
            find.byKey(const Key('chat_composer_text_field'));
        await tester.tap(textField);
        await tester.enterText(textField, 'Inspect @');
        await tester.pump();
        expect(
          find.byKey(ComposerOverlayPopups.atMentionPopupKey),
          findsNothing,
        );
        expect(find.textContaining('Cargo.toml'), findsNothing);

        // Populate live workspace files via projectProvider; live ValueGetter resolves them without remounting!
        container.read(projectProvider.notifier).state = const ProjectState(
          currentFiles: <ProjectFileItem>[
            ProjectFileItem(
              name: 'main.rs',
              path: 'src/main.rs',
              isDirectory: false,
              sizeBytes: 512,
            ),
            ProjectFileItem(
              name: 'raw_terminal_io.rs',
              path: 'src/raw_terminal_io.rs',
              isDirectory: false,
              sizeBytes: 1024,
            ),
          ],
        );
        await tester.tap(textField);
        await tester.enterText(textField, 'Inspect @src');
        await tester.pump();

        expect(
          find.byKey(ComposerOverlayPopups.atMentionPopupKey),
          findsOneWidget,
        );

        // Navigate Down to index 1 (`@src/raw_terminal_io.rs`), then accept with Tab
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowDown);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();

        await tester.sendKeyDownEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.tab);
        await tester.pump();

        final TextField tfWidget = tester.widget<TextField>(textField);
        expect(
          tfWidget.controller?.text,
          equals('Inspect @src/raw_terminal_io.rs '),
        );
        expect(
          find.byKey(ComposerOverlayPopups.atMentionPopupKey),
          findsNothing,
        );

        // Re-open with `@main` and dismiss with Escape
        await tester.enterText(
          textField,
          'Inspect @src/raw_terminal_io.rs @main',
        );
        await tester.pump();
        expect(
          find.byKey(ComposerOverlayPopups.atMentionPopupKey),
          findsOneWidget,
        );

        await tester.sendKeyDownEvent(LogicalKeyboardKey.escape);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.escape);
        await tester.pump();

        expect(
          find.byKey(ComposerOverlayPopups.atMentionPopupKey),
          findsNothing,
        );
      },
    );

    testWidgets(
      '! inline shell mode pill activates on leading !, prefixes submission with !, and exits on Backspace when empty',
      (WidgetTester tester) async {
        final List<String> submittedPrompts = <String>[];

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 64,
                  onSubmit: submittedPrompts.add,
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder textField =
            find.byKey(const Key('chat_composer_text_field'));
        await tester.tap(textField);

        // 1. Typing `!` activates the inline shell pill ('Shell') and clears the raw `!`
        await tester.enterText(textField, '!');
        await tester.pump();

        expect(find.byKey(ComposerInlineShellPill.pillKey), findsOneWidget);
        expect(find.text('Shell'), findsOneWidget);
        expect(find.text('! SHELL'), findsNothing);

        // 2. Pressing Backspace when empty exits inline shell mode
        await tester.sendKeyDownEvent(LogicalKeyboardKey.backspace);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.backspace);
        await tester.pump();
        expect(find.byKey(ComposerInlineShellPill.pillKey), findsNothing);

        // 3. Re-enter `!`, type `git status --short`, and press Enter to submit `!git status --short`
        await tester.enterText(textField, '!');
        await tester.pump();
        expect(find.byKey(ComposerInlineShellPill.pillKey), findsOneWidget);

        await tester.enterText(textField, 'git status --short');
        await tester.pump();

        await tester.sendKeyDownEvent(LogicalKeyboardKey.enter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.enter);
        await tester.pump();

        expect(submittedPrompts, equals(<String>['!git status --short']));
        expect(find.byKey(ComposerInlineShellPill.pillKey), findsNothing);
      },
    );
  });
}
