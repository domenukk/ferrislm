import 'package:ferrislm_app/src/core/constants/command_palette_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/command_palette/command_palette_dialog.dart';
import 'package:ferrislm_app/src/features/command_palette/command_palette_models.dart';
import 'package:ferrislm_app/src/features/command_palette/desktop_command_palette_dialog.dart';
import 'package:ferrislm_app/src/features/command_palette/goal_setup_sheet.dart';
import 'package:ferrislm_app/src/features/command_palette/skill_consent_dialog.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  setUp(ModalGate.resetForTesting);

  group('GoalSetupSheet', () {
    testWidgets(
      'renders 2-column Row when width >= 340 and falls back to Column below 340',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 420,
                child: GoalSetupSheet(
                  onSubmit: (_, __, ___) {},
                ),
              ),
            ),
          ),
        );

        final Offset tokensTopLeftWide = tester.getTopLeft(
          find.byKey(const Key(CommandPaletteConstants.goalTokensFieldKey)),
        );
        final Offset minutesTopLeftWide = tester.getTopLeft(
          find.byKey(const Key(CommandPaletteConstants.goalMinutesFieldKey)),
        );
        expect(tokensTopLeftWide.dy, equals(minutesTopLeftWide.dy));
        expect(tokensTopLeftWide.dx, lessThan(minutesTopLeftWide.dx));

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 300,
                child: GoalSetupSheet(
                  onSubmit: (_, __, ___) {},
                ),
              ),
            ),
          ),
        );

        final Offset tokensTopLeftNarrow = tester.getTopLeft(
          find.byKey(const Key(CommandPaletteConstants.goalTokensFieldKey)),
        );
        final Offset minutesTopLeftNarrow = tester.getTopLeft(
          find.byKey(const Key(CommandPaletteConstants.goalMinutesFieldKey)),
        );
        expect(tokensTopLeftNarrow.dy, lessThan(minutesTopLeftNarrow.dy));
      },
    );

    testWidgets(
      'validates positive integers and non-empty trimmed stop conditions before submitting',
      (WidgetTester tester) async {
        int? submittedTokens;
        int? submittedMinutes;
        String? submittedStop;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: GoalSetupSheet(
                onSubmit: (int tokens, int mins, String stop) {
                  submittedTokens = tokens;
                  submittedMinutes = mins;
                  submittedStop = stop;
                },
              ),
            ),
          ),
        );

        // Submit with whitespace-only stop conditions and non-positive numbers.
        await tester.enterText(
          find.byKey(const Key(CommandPaletteConstants.goalTokensFieldKey)),
          '0',
        );
        await tester.enterText(
          find.byKey(const Key(CommandPaletteConstants.goalMinutesFieldKey)),
          '-10',
        );
        await tester.enterText(
          find.byKey(const Key(CommandPaletteConstants.goalConditionsFieldKey)),
          '   ',
        );
        await tester.tap(
          find.byKey(const Key(CommandPaletteConstants.goalSubmitButtonKey)),
        );
        await tester.pump();

        expect(find.text(StudioAndAttachmentStrings.mustBeNumber),
            findsNWidgets(2));
        expect(find.text(StudioAndAttachmentStrings.fieldRequired),
            findsOneWidget);
        expect(submittedTokens, isNull);

        // Enter valid positive integers and padded stop conditions.
        await tester.enterText(
          find.byKey(const Key(CommandPaletteConstants.goalTokensFieldKey)),
          ' 16000 ',
        );
        await tester.enterText(
          find.byKey(const Key(CommandPaletteConstants.goalMinutesFieldKey)),
          ' 45 ',
        );
        await tester.enterText(
          find.byKey(const Key(CommandPaletteConstants.goalConditionsFieldKey)),
          '  all unit tests pass  ',
        );
        await tester.tap(
          find.byKey(const Key(CommandPaletteConstants.goalSubmitButtonKey)),
        );
        await tester.pump();

        expect(submittedTokens, equals(16000));
        expect(submittedMinutes, equals(45));
        expect(submittedStop, equals('all unit tests pass'));
      },
    );
  });

  group('SkillConsentDialog', () {
    testWidgets(
      'renders description, warning banner, and hides empty tools or scripts sections',
      (WidgetTester tester) async {
        const skillWithToolsOnly = SkillCardModel(
          id: 'skill-1',
          name: 'Repo Auditor',
          description: 'Audits repository hygiene and formatting.',
          allowedTools: <String>['read_file', 'code_search'],
        );

        bool? result;
        await tester.pumpWidget(
          MaterialApp(
            home: Builder(
              builder: (BuildContext context) => Scaffold(
                body: ElevatedButton(
                  onPressed: () async {
                    result = await showDialog<bool>(
                      context: context,
                      builder: (_) => const SkillConsentDialog(
                        skill: skillWithToolsOnly,
                        bundledScripts: <String>[],
                      ),
                    );
                  },
                  child: const Text('Open Consent'),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.text('Open Consent'));
        await tester.pumpAndSettle();

        expect(
          find.text('Audits repository hygiene and formatting.'),
          findsOneWidget,
        );
        expect(find.text(StudioAndAttachmentStrings.skillConsentWarning),
            findsOneWidget);
        expect(find.text(StudioAndAttachmentStrings.requestedTools),
            findsOneWidget);
        expect(find.text('read_file'), findsOneWidget);
        expect(
            find.text(StudioAndAttachmentStrings.bundledScripts), findsNothing);

        await tester.tap(
          find.byKey(
            const Key(CommandPaletteConstants.skillConsentGrantButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(result, isTrue);
      },
    );

    testWidgets(
      'renders bundled scripts section when non-empty and omits empty description and tools',
      (WidgetTester tester) async {
        const skillWithScriptsOnly = SkillCardModel(
          id: 'skill-2',
          name: 'Script Runner',
          description: '   ',
          allowedTools: <String>[],
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: SkillConsentDialog(
                skill: skillWithScriptsOnly,
                bundledScripts: <String>['scripts/verify.py'],
              ),
            ),
          ),
        );

        expect(find.text(StudioAndAttachmentStrings.skillConsentWarning),
            findsOneWidget);
        expect(
            find.text(StudioAndAttachmentStrings.requestedTools), findsNothing);
        expect(find.text(StudioAndAttachmentStrings.bundledScripts),
            findsOneWidget);
        expect(find.textContaining('verify.py'), findsOneWidget);
      },
    );
  });

  group('DesktopCommandPaletteDialog & CommandPaletteModal', () {
    testWidgets(
      'DesktopCommandPaletteDialog.show routes through ModalGate and supports keyboard navigation and filtering',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Builder(
                builder: (BuildContext context) => Scaffold(
                  body: ElevatedButton(
                    onPressed: () => DesktopCommandPaletteDialog.show(context),
                    child: const Text('Launch Palette'),
                  ),
                ),
              ),
            ),
          ),
        );

        await tester.tap(find.text('Launch Palette'));
        await tester.pumpAndSettle();

        expect(ModalGate.activeModalCount, equals(1));
        expect(
          find.byKey(
              const Key(CommandPaletteConstants.desktopPaletteDialogKey)),
          findsOneWidget,
        );

        // Navigate down with KeyDownEvent and KeyRepeatEvent to scroll /compact into view.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();
        for (int i = 0; i < 8; i++) {
          await tester.sendKeyRepeatEvent(LogicalKeyboardKey.arrowDown);
          await tester.pump();
        }
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();

        // Destructive badge is rendered for /compact once scrolled into view.
        expect(find.text(StringConstants.destructivePreview), findsOneWidget);

        // Navigate up with KeyRepeatEvent.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowUp);
        await tester.pump();
        await tester.sendKeyRepeatEvent(LogicalKeyboardKey.arrowUp);
        await tester.pump();
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowUp);
        await tester.pump();

        // Filter to /diff command.
        await tester.enterText(
          find.byKey(
            const Key(CommandPaletteConstants.desktopPaletteSearchFieldKey),
          ),
          '/diff',
        );
        await tester.pump();

        expect(
          find.text('/diff — Inspect Agent Code Diffs'),
          findsOneWidget,
        );

        // Close with Escape.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();

        expect(ModalGate.activeModalCount, equals(0));
      },
    );

    testWidgets(
      'workbench actions navigate back to AppRoute.chat and /goal formats GoalCommand::Set syntax',
      (WidgetTester tester) async {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);

        // Start on a non-chat route (Models).
        container.read(routerProvider.notifier).navigateTo(AppRoute.models);
        expect(
          container.read(routerProvider).currentRoute,
          equals(AppRoute.models),
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Builder(
                builder: (BuildContext context) => Scaffold(
                  body: ElevatedButton(
                    onPressed: () => DesktopCommandPaletteDialog.show(context),
                    child: const Text('Launch Palette'),
                  ),
                ),
              ),
            ),
          ),
        );

        // 1. Execute a workbench command from Models route -> should open chat and select tab.
        await tester.tap(find.text('Launch Palette'));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(
            const Key(CommandPaletteConstants.desktopPaletteSearchFieldKey),
          ),
          '/diff',
        );
        await tester.pump();
        await tester.tap(find.text('/diff — Inspect Agent Code Diffs'));
        await tester.pumpAndSettle();

        expect(
          container.read(routerProvider).currentRoute,
          equals(AppRoute.chat),
        );
        expect(
          container.read(desktopLayoutProvider).activeTab,
          equals(DesktopWorkbenchTab.diffReview),
        );

        // 2. Execute /goal from Models route -> opens GoalSetupSheet and sends `/goal set ...`.
        container.read(routerProvider.notifier).navigateTo(AppRoute.models);
        await tester.tap(find.text('Launch Palette'));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(
            const Key(CommandPaletteConstants.desktopPaletteSearchFieldKey),
          ),
          '/goal',
        );
        await tester.pump();
        await tester.tap(
          find.text('/goal — Configure Autonomous Goal & Budget'),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key(CommandPaletteConstants.goalSetupSheetKey)),
          findsOneWidget,
        );

        await tester.enterText(
          find.byKey(const Key(CommandPaletteConstants.goalTokensFieldKey)),
          '12000',
        );
        await tester.enterText(
          find.byKey(const Key(CommandPaletteConstants.goalMinutesFieldKey)),
          '25',
        );
        await tester.enterText(
          find.byKey(const Key(CommandPaletteConstants.goalConditionsFieldKey)),
          'all benchmarks green',
        );
        await tester.tap(
          find.byKey(const Key(CommandPaletteConstants.goalSubmitButtonKey)),
        );
        await tester.pumpAndSettle();

        expect(
          container.read(routerProvider).currentRoute,
          equals(AppRoute.chat),
        );
        final messages = container.read(chatProvider).messages;
        expect(
          messages.any(
            (m) =>
                m.content ==
                '/goal set --max-tokens 12000 --timeout-mins 25 all benchmarks green',
          ),
          isTrue,
        );
      },
    );

    testWidgets(
      'CommandPaletteModal safely handles immediate unmount before post-frame callback',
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
        // Replace widget tree before post-frame callback runs.
        await tester.pumpWidget(const MaterialApp(home: SizedBox.shrink()));
        await tester.pump();
      },
    );
  });
}
