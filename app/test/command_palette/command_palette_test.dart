import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:ferrislm_app/src/features/command_palette/command_palette_models.dart';
import 'package:ferrislm_app/src/features/command_palette/command_palette_dialog.dart';
import 'package:ferrislm_app/src/features/command_palette/desktop_command_palette_dialog.dart';
import 'package:ferrislm_app/src/features/command_palette/goal_setup_sheet.dart';
import 'package:ferrislm_app/src/features/command_palette/skill_consent_dialog.dart';

void main() {
  testWidgets(
    'CommandPaletteModal filters commands and shows exclusions in Anonymous Mode',
    (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: CommandPaletteModal(
              isAnonymousMode: true,
              onCommandSelected: (_) {},
            ),
          ),
        ),
      );

      expect(find.textContaining('Anonymous Mode Exclusions:'), findsOneWidget);

      // Type in search
      await tester.enterText(find.byType(TextField), 'goal');
      await tester.pump();

      expect(find.text('/goal'), findsOneWidget);
      expect(find.text('/cost'), findsNothing);
    },
  );

  testWidgets(
    'CommandPaletteModal pops before opening GoalSetupSheet so GoalSetupSheet stays visible',
    (WidgetTester tester) async {
      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Builder(
              builder: (BuildContext context) {
                return ElevatedButton(
                  onPressed: () {
                    showModalBottomSheet<void>(
                      context: context,
                      builder: (_) => CommandPaletteModal(
                        isAnonymousMode: false,
                        onCommandSelected: (_) {},
                      ),
                    );
                  },
                  child: const Text('Open Palette'),
                );
              },
            ),
          ),
        ),
      );

      await tester.tap(find.text('Open Palette'));
      await tester.pumpAndSettle();
      expect(find.byType(CommandPaletteModal), findsOneWidget);

      await tester.enterText(find.byType(TextField), 'goal');
      await tester.pumpAndSettle();
      await tester.tap(find.text('/goal'));
      await tester.pumpAndSettle();

      expect(find.byType(CommandPaletteModal), findsNothing);
      expect(find.byType(GoalSetupSheet), findsOneWidget);
    },
  );

  testWidgets('GoalSetupSheet validates arguments', (
    WidgetTester tester,
  ) async {
    bool didSubmit = false;

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: GoalSetupSheet(
            onSubmit: (b, m, s) {
              didSubmit = true;
            },
          ),
        ),
      ),
    );

    // Initially has default texts 8000 and 30, clear one and submit
    await tester.enterText(find.byType(TextFormField).first, '');
    await tester.tap(find.text('Start Goal'));
    await tester.pump();

    expect(didSubmit, false);
    expect(find.text('Required'), findsWidgets);

    await tester.enterText(find.byType(TextFormField).first, '10000');
    await tester.enterText(find.byType(TextFormField).last, 'condition');
    await tester.tap(find.text('Start Goal'));
    await tester.pump();

    expect(didSubmit, true);
  });

  testWidgets('SkillConsentDialog shows gate and allows grant', (
    WidgetTester tester,
  ) async {
    const skill = SkillCardModel(
      id: 's1',
      name: 'TestSkill',
      description: 'desc',
      allowedTools: ['shell'],
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: Builder(
            builder: (context) => ElevatedButton(
              onPressed: () {
                showDialog(
                  context: context,
                  builder: (context) => const SkillConsentDialog(
                    skill: skill,
                    bundledScripts: ['script.sh'],
                  ),
                );
              },
              child: const Text('Open'),
            ),
          ),
        ),
      ),
    );

    await tester.tap(find.text('Open'));
    await tester.pumpAndSettle();

    expect(find.textContaining('TestSkill'), findsOneWidget);
    expect(find.text('shell'), findsOneWidget);
    expect(find.text('script.sh'), findsOneWidget);
    expect(find.text('Grant Consent'), findsOneWidget);
  });

  group('DesktopCommandItem query matching', () {
    test('matches title, keywords, and plural/singular variations', () {
      final modelHubItem = DesktopCommandItem(
        id: 'open_model_hub',
        title: 'Open Model Manager Hub',
        subtitle: 'Download, quantize, or inspect local & remote checkpoints',
        category: 'Model & Inference',
        icon: Icons.storage_rounded,
        keywords: const ['models', 'model', 'hub', 'manager', 'download'],
        onExecute: () {},
      );

      // Matches exact, singular, plural, and keywords
      expect(modelHubItem.matches('models'), isTrue);
      expect(modelHubItem.matches('model'), isTrue);
      expect(modelHubItem.matches('hub'), isTrue);
      expect(modelHubItem.matches('download'), isTrue);
      expect(modelHubItem.matches('checkpoints'), isTrue);
      expect(modelHubItem.matches('inference'), isTrue);
      expect(modelHubItem.matches('nonexistent_query'), isFalse);

      final diffItem = DesktopCommandItem(
        id: 'slash_diff',
        title: '/diff — Inspect Agent Code Diffs',
        subtitle: 'Open the Diffs & Review workbench panel',
        category: 'Agent & Slash Commands',
        icon: Icons.difference_outlined,
        keywords: const ['diff', 'diffs', 'inspect', 'code', 'patch'],
        onExecute: () {},
      );

      expect(diffItem.matches('diffs'), isTrue);
      expect(diffItem.matches('diff'), isTrue);
      expect(diffItem.matches('/diff'), isTrue);
      expect(diffItem.matches('patch'), isTrue);
      expect(diffItem.matches('slash'), isTrue);
    });
  });
}
