import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/composer/models/slash_command.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/composer_popup_dismiss_button.dart';

const List<ComposerMentionCandidate> _mentions = <ComposerMentionCandidate>[
  ComposerMentionCandidate(
    handle: '@main.rs',
    title: 'main.rs',
    subtitle: 'src/main.rs',
    category: ComposerMentionCategory.file,
  ),
  ComposerMentionCandidate(
    handle: '@manifest.toml',
    title: 'manifest.toml',
    subtitle: 'Cargo manifest',
    category: ComposerMentionCategory.file,
  ),
];

Future<void> _pump(
  WidgetTester tester, {
  required TargetPlatform platform,
  required Widget popup,
  double textScale = 1.0,
}) async {
  tester.view.physicalSize = const Size(390, 844);
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(
    MaterialApp(
      theme: ThemeData(platform: platform),
      home: Builder(
        builder: (BuildContext context) => MediaQuery(
          data: MediaQuery.of(context).copyWith(
            textScaler: TextScaler.linear(textScale),
          ),
          child: Scaffold(
            body: Align(
              alignment: Alignment.topCenter,
              child: SizedBox(width: 374, child: popup),
            ),
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  final List<SlashCommand> commands =
      SlashCommand.defaultCommands.take(4).toList(growable: false);

  group('Touch dismiss affordance on composer popups', () {
    for (final TargetPlatform platform in <TargetPlatform>[
      TargetPlatform.iOS,
      TargetPlatform.android,
    ]) {
      testWidgets('slash popup shows a tappable × on ${platform.name}', (
        WidgetTester tester,
      ) async {
        int dismissed = 0;
        await _pump(
          tester,
          platform: platform,
          popup: SlashCommandAutocomplete(
            commands: commands,
            selectedIndex: 0,
            onSelect: (_) {},
            onDismiss: () => dismissed++,
          ),
        );
        final Finder dismiss =
            find.byKey(SlashCommandAutocomplete.dismissButtonKey);
        expect(dismiss, findsOneWidget);
        expect(
            find.byTooltip(ComposerPopupDismissButton.label), findsOneWidget);
        final Size size = tester.getSize(dismiss);
        expect(size.width, greaterThanOrEqualTo(36.0));
        await tester.tap(dismiss);
        expect(dismissed, 1);
        expect(tester.takeException(), isNull);
      });

      testWidgets('mention popup shows a tappable × on ${platform.name}', (
        WidgetTester tester,
      ) async {
        int dismissed = 0;
        await _pump(
          tester,
          platform: platform,
          popup: ComposerOverlayPopups(
            activePopupKind: ComposerPopupKind.atMention,
            matchedSlashCommands: const <SlashCommand>[],
            matchedMentions: _mentions,
            selectedIndex: 0,
            onSelectSlashCommand: (_) {},
            onSelectMention: (_) {},
            onDismiss: () => dismissed++,
          ),
        );
        final Finder dismiss =
            find.byKey(ComposerOverlayPopups.mentionDismissButtonKey);
        expect(dismiss, findsOneWidget);
        await tester.tap(dismiss);
        expect(dismissed, 1);
        expect(tester.takeException(), isNull);
      });
    }

    testWidgets('desktop keeps Esc-only headers without a × button', (
      WidgetTester tester,
    ) async {
      await _pump(
        tester,
        platform: TargetPlatform.macOS,
        popup: SlashCommandAutocomplete(
          commands: commands,
          selectedIndex: 0,
          onSelect: (_) {},
          onDismiss: () {},
        ),
      );
      expect(
          find.byKey(SlashCommandAutocomplete.dismissButtonKey), findsNothing);
    });

    testWidgets('no × when the slash popup has no dismiss callback', (
      WidgetTester tester,
    ) async {
      await _pump(
        tester,
        platform: TargetPlatform.iOS,
        popup: SlashCommandAutocomplete(
          commands: commands,
          selectedIndex: 0,
          onSelect: (_) {},
        ),
      );
      expect(
          find.byKey(SlashCommandAutocomplete.dismissButtonKey), findsNothing);
    });

    testWidgets('× and header stay overflow-free at 1.3x Dynamic Type on iOS', (
      WidgetTester tester,
    ) async {
      await _pump(
        tester,
        platform: TargetPlatform.iOS,
        textScale: 1.3,
        popup: ComposerOverlayPopups(
          activePopupKind: ComposerPopupKind.atMention,
          matchedSlashCommands: const <SlashCommand>[],
          matchedMentions: _mentions,
          selectedIndex: 1,
          onSelectSlashCommand: (_) {},
          onSelectMention: (_) {},
          onDismiss: () {},
        ),
      );
      expect(tester.takeException(), isNull);
      expect(
        find.byKey(ComposerOverlayPopups.mentionDismissButtonKey),
        findsOneWidget,
      );
    });

    testWidgets('completion rows expose selected button semantics', (
      WidgetTester tester,
    ) async {
      final SemanticsHandle handle = tester.ensureSemantics();
      await _pump(
        tester,
        platform: TargetPlatform.iOS,
        popup: SlashCommandAutocomplete(
          commands: commands,
          selectedIndex: 1,
          onSelect: (_) {},
        ),
      );
      expect(
        tester.getSemantics(
          find.byKey(const Key('slash_command_autocomplete_item_1')),
        ),
        containsSemantics(isSelected: true, isButton: true),
      );
      handle.dispose();
    });
  });
}
