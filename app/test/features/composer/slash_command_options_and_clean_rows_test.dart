import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/composer/domain/composer_ghost_completion.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command_descriptors_generated.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_command_row.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_commands_sheet.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/composer_input_capsule.dart';

import '../../helpers/mock_backend_service.dart';

const Size _kNarrowPhoneViewport = Size(320.0, 720.0);
const Size _kCompactPhoneViewport = Size(390.0, 844.0);
const Size _kWideDesktopViewport = Size(960.0, 760.0);

const List<String> _kEnumeratedSlashCommands = <String>[
  '/compact',
  '/bookmark',
  '/think',
  '/effort',
  '/permissions',
  '/plan',
  '/agent',
  '/advisor',
  '/export',
  '/mcp',
  '/memory',
  '/plugin',
  '/remote-control',
  '/worktree',
  '/rewind',
];

Future<void> _pumpComposer(
  WidgetTester tester, {
  Size viewport = _kWideDesktopViewport,
  TargetPlatform platform = TargetPlatform.linux,
  ValueChanged<String>? onSubmit,
}) async {
  tester.view.physicalSize = viewport;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.reset);

  await tester.pumpWidget(
    ProviderScope(
      overrides: <Override>[
        backendServiceProvider.overrideWithValue(MockBackendService()),
      ],
      child: MaterialApp(
        theme: ThemeData(platform: platform),
        home: Scaffold(
          body: Align(
            alignment: Alignment.bottomCenter,
            child: ChatComposer(
              isStreaming: false,
              totalContextTokens: 128,
              onSubmit: onSubmit ?? (_) {},
              onStop: () {},
            ),
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

String _ghostOverlaySuffix(WidgetTester tester) {
  final RichText richText = tester.widget<RichText>(
    find.byKey(ComposerInputCapsule.ghostOverlayKey),
  );
  final TextSpan root = richText.text as TextSpan;
  final List<InlineSpan> children = root.children ?? const <InlineSpan>[];
  expect(children.length, equals(2));
  return (children.last as TextSpan).text ?? '';
}

void main() {
  group('SlashCommandOptionCatalog & clean displayArgHint', () {
    test(
      'every enumerated command has structured Stage-2 options and hides raw BNF pipe syntax while preserving argSignature',
      () {
        for (final String cmdName in _kEnumeratedSlashCommands) {
          expect(
            SlashCommandOptionCatalog.hasOptionsFor(cmdName),
            isTrue,
            reason: '$cmdName should expose Stage-2 options',
          );
          final List<SlashCommandOption> options =
              SlashCommandOptionCatalog.optionsFor(cmdName);
          expect(
            options,
            isNotEmpty,
            reason: '$cmdName options list should not be empty',
          );
          final SlashCommand command = SlashCommand.defaultCommands.firstWhere(
            (SlashCommand c) => c.command == cmdName,
          );
          expect(command.hasSubOptions, isTrue);
          expect(command.displayArgHint, isEmpty);
          expect(
            command.argSignature,
            isNotEmpty,
            reason: '$cmdName must retain raw argSignature for tokenizer',
          );
        }
      },
    );

    test(
      'no default slash command exposes raw pipe BNF or generic [args]/[subcommand] noise in displayArgHint',
      () {
        for (final SlashCommand cmd in SlashCommand.defaultCommands) {
          expect(
            cmd.displayArgHint.contains('|'),
            isFalse,
            reason: '${cmd.command} leaked pipe BNF: ${cmd.displayArgHint}',
          );
          expect(
            cmd.displayArgHint.toLowerCase(),
            isNot(anyOf('[args]', '[subcommand]', '<args>', '<subcommand>')),
            reason: '${cmd.command} leaked generic arg placeholder',
          );
        }

        final SlashCommand runtimeSkill = SlashCommand(
          command: '/session_retro',
          description: 'Review session lessons',
          usage: '/session_retro [args]',
          icon: Icons.psychology_outlined,
          category: 'Skills',
          source: 'skill',
        );
        expect(runtimeSkill.hasSubOptions, isFalse);
        expect(runtimeSkill.argSignature, equals('[args]'));
        expect(runtimeSkill.displayArgHint, isEmpty);

        final SlashCommand customPipeCmd = SlashCommand(
          command: '/custom-mode',
          description: 'Toggle custom mode',
          usage: '/custom-mode [alpha|beta]',
          icon: Icons.tune_outlined,
        );
        expect(customPipeCmd.displayArgHint, isEmpty);

        final SlashCommand btw = SlashCommand.defaultCommands.firstWhere(
          (SlashCommand c) => c.command == '/btw',
        );
        expect(btw.displayArgHint, equals('<question>'));
      },
    );

    test(
      '/compact, /think, and /permissions options stay synced with generated SSOT catalogs',
      () {
        final List<SlashCommandOption> compactOpts =
            SlashCommandOptionCatalog.optionsFor('/compact');
        expect(
          compactOpts.map((SlashCommandOption o) => o.value).toList(),
          equals(<String>['auto', 'reasoning', 'tools', 'summarize']),
        );
        expect(compactOpts.length, equals(GeneratedCompactionModes.all.length));
        for (int i = 0; i < compactOpts.length; i++) {
          expect(compactOpts[i].title, GeneratedCompactionModes.all[i].title);
          expect(
            compactOpts[i].description,
            GeneratedCompactionModes.all[i].description,
          );
        }

        final List<SlashCommandOption> thinkOpts =
            SlashCommandOptionCatalog.optionsFor('/think');
        expect(
          thinkOpts.map((SlashCommandOption o) => o.value).toList(),
          equals(
            GeneratedThinkingModes.all
                .map((CanonicalThinkingModeDescriptor d) => d.id)
                .toList(),
          ),
        );

        final List<SlashCommandOption> permOpts =
            SlashCommandOptionCatalog.optionsFor('/permissions');
        expect(
          permOpts.map((SlashCommandOption o) => o.value).toList(),
          equals(<String>['standard', 'read-only', 'auto']),
        );
      },
    );

    test('filterOptions ranks exact, prefix, and description matches cleanly',
        () {
      expect(
        SlashCommandOptionCatalog.filterOptions('/compact', '')
            .map((SlashCommandOption o) => o.value)
            .toList(),
        equals(<String>['auto', 'reasoning', 'tools', 'summarize']),
      );
      expect(
        SlashCommandOptionCatalog.filterOptions('/compact', 'r')
            .map((SlashCommandOption o) => o.value)
            .first,
        equals('reasoning'),
      );
      expect(
        SlashCommandOptionCatalog.filterOptions('/bookmark', 'rm')
            .map((SlashCommandOption o) => o.value)
            .first,
        equals('rm'),
      );
      expect(
        SlashCommandOptionCatalog.filterOptions('/memory', 'cond')
            .map((SlashCommandOption o) => o.value)
            .first,
        equals('condense'),
      );
      expect(
        SlashCommandOptionCatalog.filterOptions('/compact', 'zzz'),
        isEmpty,
      );
    });
  });

  group('Stage-2 trigger extraction & inline ghost suffix', () {
    test(
      'extractActiveTriggerToken detects leading, mid-line, filtered, and /rewind N option slots while closing after completed options',
      () {
        final ComposerActiveTriggerToken? compactEmpty =
            SlashCommandAutocomplete.extractActiveTriggerToken(
          text: '/compact ',
          cursorOffset: '/compact '.length,
        );
        expect(compactEmpty, isNotNull);
        expect(compactEmpty!.kind, equals(ComposerPopupKind.slashOption));
        expect(compactEmpty.parentCommand, equals('/compact'));
        expect(compactEmpty.query, isEmpty);
        expect(compactEmpty.tokenStartOffset, equals(9));
        expect(compactEmpty.tokenEndOffset, equals(9));

        final ComposerActiveTriggerToken? compactFiltered =
            SlashCommandAutocomplete.extractActiveTriggerToken(
          text: '/compact r',
          cursorOffset: '/compact r'.length,
        );
        expect(compactFiltered, isNotNull);
        expect(compactFiltered!.kind, equals(ComposerPopupKind.slashOption));
        expect(compactFiltered.parentCommand, equals('/compact'));
        expect(compactFiltered.query, equals('r'));
        expect(compactFiltered.tokenStartOffset, equals(9));
        expect(compactFiltered.tokenEndOffset, equals(10));

        final ComposerActiveTriggerToken? midLine =
            SlashCommandAutocomplete.extractActiveTriggerToken(
          text: 'Please run /compact ',
          cursorOffset: 'Please run /compact '.length,
        );
        expect(midLine, isNotNull);
        expect(midLine!.kind, equals(ComposerPopupKind.slashOption));
        expect(midLine.parentCommand, equals('/compact'));
        expect(midLine.tokenStartOffset, equals(20));

        final ComposerActiveTriggerToken? rewindCount =
            SlashCommandAutocomplete.extractActiveTriggerToken(
          text: '/rewind 2 b',
          cursorOffset: '/rewind 2 b'.length,
        );
        expect(rewindCount, isNotNull);
        expect(rewindCount!.kind, equals(ComposerPopupKind.slashOption));
        expect(rewindCount.parentCommand, equals('/rewind'));
        expect(rewindCount.query, equals('b'));
        expect(rewindCount.tokenStartOffset, equals(10));

        // Completed option followed by space closes Stage-2 cleanly.
        expect(
          SlashCommandAutocomplete.extractActiveTriggerToken(
            text: '/compact auto ',
            cursorOffset: '/compact auto '.length,
          ),
          isNull,
        );
        expect(
          SlashCommandAutocomplete.extractActiveTriggerToken(
            text: '/rewind 2 both ',
            cursorOffset: '/rewind 2 both '.length,
          ),
          isNull,
        );
        // Double space, newline, URLs, paths, and non-option commands do not trigger.
        for (final String nonTrigger in <String>[
          '/compact  ',
          '/compact\n',
          'https://example.com/compact ',
          '/usr/bin/compact ',
          'foo/compact ',
          '/stats ',
          '/btw ',
        ]) {
          expect(
            SlashCommandAutocomplete.extractActiveTriggerToken(
              text: nonTrigger,
              cursorOffset: nonTrigger.length,
            ),
            isNull,
            reason: '"$nonTrigger" must not trigger Stage-2 options',
          );
        }
      },
    );

    test(
      'computeGhostSuffix renders full default option after "/compact " and remaining suffix after "/compact r"',
      () {
        const String emptySlot = '/compact ';
        expect(
          ComposerGhostCompletion.computeGhostSuffix(
            text: emptySlot,
            selection: const TextSelection.collapsed(offset: emptySlot.length),
            trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
              text: emptySlot,
              cursorOffset: emptySlot.length,
            ),
            selectedCandidate: 'auto',
          ),
          equals('auto'),
        );

        const String filteredSlot = '/compact r';
        expect(
          ComposerGhostCompletion.computeGhostSuffix(
            text: filteredSlot,
            selection:
                const TextSelection.collapsed(offset: filteredSlot.length),
            trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
              text: filteredSlot,
              cursorOffset: filteredSlot.length,
            ),
            selectedCandidate: 'reasoning',
          ),
          equals('easoning'),
        );

        const String exactSlot = '/compact auto';
        expect(
          ComposerGhostCompletion.computeGhostSuffix(
            text: exactSlot,
            selection: const TextSelection.collapsed(offset: exactSlot.length),
            trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
              text: exactSlot,
              cursorOffset: exactSlot.length,
            ),
            selectedCandidate: 'auto',
          ),
          isNull,
        );

        const String multilineSlot = 'Line 1\n/compact ';
        expect(
          ComposerGhostCompletion.computeGhostSuffix(
            text: multilineSlot,
            selection:
                const TextSelection.collapsed(offset: multilineSlot.length),
            trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
              text: multilineSlot,
              cursorOffset: multilineSlot.length,
            ),
            selectedCandidate: 'auto',
          ),
          isNull,
        );
      },
    );
  });

  group('Clean SlashCommandRow & SlashCommandsSheet visuals', () {
    testWidgets(
      'SlashCommandRow hides pipe BNF and [args] while showing monochrome chevron cue cleanly at 320 dp',
      (WidgetTester tester) async {
        tester.view.physicalSize = _kNarrowPhoneViewport;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        final SlashCommand compact = SlashCommand.defaultCommands.firstWhere(
          (SlashCommand c) => c.command == '/compact',
        );
        final SlashCommand bookmark = SlashCommand.defaultCommands.firstWhere(
          (SlashCommand c) => c.command == '/bookmark',
        );
        final SlashCommand skillWithArgs = SlashCommand(
          command: '/session_retro',
          description: 'Distill durable session lessons',
          usage: '/session_retro [args]',
          icon: Icons.psychology_outlined,
          category: 'Skills',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: _kNarrowPhoneViewport.width - 32.0,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    SlashCommandRow(
                      command: compact,
                      isSelected: true,
                      onSelect: (_) {},
                    ),
                    SlashCommandRow(
                      command: bookmark,
                      onSelect: (_) {},
                    ),
                    SlashCommandRow(
                      command: skillWithArgs,
                      onSelect: (_) {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        expect(find.text('/compact'), findsOneWidget);
        expect(find.text('/bookmark'), findsOneWidget);
        expect(find.text('/session_retro'), findsOneWidget);
        expect(find.textContaining('auto|reasoning'), findsNothing);
        expect(find.textContaining('list|add|rm'), findsNothing);
        expect(find.textContaining('[args]'), findsNothing);
        expect(
          find.byKey(SlashCommandRow.subOptionsCueKeyFor('compact')),
          findsOneWidget,
        );
        expect(
          find.byKey(SlashCommandRow.subOptionsCueKeyFor('bookmark')),
          findsOneWidget,
        );
        expect(
          find.byKey(SlashCommandRow.subOptionsCueKeyFor('session_retro')),
          findsNothing,
        );
      },
    );

    testWidgets(
      'SlashCommandsSheet hides BNF syntax on /compact and tapping /compact opens Stage-2 option popover',
      (WidgetTester tester) async {
        await _pumpComposer(tester, viewport: _kCompactPhoneViewport);

        await tester.tap(find.byKey(const Key('composer_quick_slash_button')));
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(const Key('slash_sheet_search_field')),
          'compact',
        );
        await tester.pumpAndSettle();

        expect(find.byType(SlashCommandsSheet), findsOneWidget);
        expect(find.textContaining('auto|reasoning'), findsNothing);
        expect(
          find.byKey(const ValueKey<String>('slash_sheet_sub_options_compact')),
          findsOneWidget,
        );

        await tester.tap(find.byKey(const Key('slash_command_item_compact')));
        await tester.pumpAndSettle();

        expect(find.byType(SlashCommandsSheet), findsNothing);
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsOneWidget);
        expect(find.text('/compact'), findsOneWidget);
        expect(
            find.byKey(SlashOptionAutocomplete.itemKeyFor(0)), findsOneWidget);
        expect(find.text('reasoning'), findsOneWidget);
      },
    );
  });

  group('Interactive Stage-2 option popover inside ChatComposer', () {
    testWidgets(
      'accepting /compact from Stage-1 opens Stage-2 options with ghost text, keyboard nav, Tab/ArrowRight/Enter, and clean dismissal',
      (WidgetTester tester) async {
        final List<String> submitted = <String>[];
        await _pumpComposer(
          tester,
          viewport: _kWideDesktopViewport,
          onSubmit: submitted.add,
        );

        final Finder fieldFinder = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );
        final TextEditingController controller =
            tester.widget<TextField>(fieldFinder).controller!;

        // 1. Type `/comp` -> Stage-1 shows `/compact` without pipe BNF -> Tab accepts -> Stage-2 opens!
        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, '/comp');
        await tester.pump();

        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsOneWidget);
        expect(find.textContaining('auto|reasoning'), findsNothing);

        await tester.sendKeyDownEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.tab);
        await tester.pump();

        expect(controller.text, equals('/compact '));
        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsNothing);
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsOneWidget);
        expect(find.text('4'), findsOneWidget);
        expect(
          find.byKey(ComposerInputCapsule.ghostOverlayKey),
          findsOneWidget,
        );
        expect(_ghostOverlaySuffix(tester), equals('auto'));

        // 2. ArrowDown selects `reasoning` -> ghost text updates to `reasoning` -> Enter accepts `/compact reasoning `.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowDown);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();
        expect(_ghostOverlaySuffix(tester), equals('reasoning'));

        await tester.sendKeyDownEvent(LogicalKeyboardKey.enter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.enter);
        await tester.pump();

        expect(controller.text, equals('/compact reasoning '));
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsNothing);
        expect(submitted, isEmpty);

        // 3. Typing `/compact r` shows ghost `easoning`, ArrowRight at EOL accepts `reasoning`.
        await tester.enterText(fieldFinder, '/compact r');
        await tester.pump();
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsOneWidget);
        expect(_ghostOverlaySuffix(tester), equals('easoning'));

        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowRight);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowRight);
        await tester.pump();
        expect(controller.text, equals('/compact reasoning '));
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsNothing);

        // 4. Typing exact `/compact auto` and pressing Enter submits immediately.
        await tester.enterText(fieldFinder, '/compact auto');
        await tester.pump();
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsOneWidget);

        await tester.sendKeyDownEvent(LogicalKeyboardKey.enter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.enter);
        await tester.pump();
        expect(submitted, equals(<String>['/compact auto']));

        // 5. Escape dismisses `/compact `, without suppressing `/bookmark `.
        await tester.enterText(fieldFinder, '/compact ');
        await tester.pump();
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsOneWidget);

        await tester.sendKeyDownEvent(LogicalKeyboardKey.escape);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.escape);
        await tester.pump();
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsNothing);

        await tester.enterText(fieldFinder, '/bookmark ');
        await tester.pump();
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsOneWidget);
        expect(find.text('list'), findsOneWidget);
        expect(find.text('add'), findsOneWidget);
      },
    );

    testWidgets(
      'supports mid-line option tap, row swipe-right, capsule swipe-right, touch dismiss ×, and 1.3x Dynamic Type without overflow',
      (WidgetTester tester) async {
        await _pumpComposer(
          tester,
          viewport: _kCompactPhoneViewport,
          platform: TargetPlatform.iOS,
        );

        final Finder fieldFinder = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );
        final TextEditingController controller =
            tester.widget<TextField>(fieldFinder).controller!;

        // 1. Mid-line `/bookmark ` -> tap row 1 (`add`) inserts cleanly mid-line.
        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, 'Please run /bookmark ');
        await tester.pump();
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsOneWidget);

        await tester.tap(find.byKey(SlashOptionAutocomplete.itemKeyFor(1)));
        await tester.pump();
        expect(controller.text, equals('Please run /bookmark add '));
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsNothing);

        // 2. Swipe right on option row 2 (`tools`) accepts `/compact tools `.
        await tester.enterText(fieldFinder, '/compact ');
        await tester.pump();
        await tester.drag(
          find.byKey(SlashOptionAutocomplete.itemKeyFor(2)),
          const Offset(80.0, 0.0),
        );
        await tester.pump();
        expect(controller.text, equals('/compact tools '));
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsNothing);

        // 3. Swipe right on composer capsule accepts default ghost option `auto`.
        await tester.enterText(fieldFinder, '/compact ');
        await tester.pump();
        await tester.drag(fieldFinder, const Offset(80.0, 0.0));
        await tester.pump();
        expect(controller.text, equals('/compact auto '));
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsNothing);

        // 4. Touch header × dismisses Stage-2 popover cleanly on iOS.
        await tester.enterText(fieldFinder, '/think ');
        await tester.pump();
        final Finder dismissBtn =
            find.byKey(SlashOptionAutocomplete.dismissButtonKey);
        expect(dismissBtn, findsOneWidget);
        await tester.tap(dismissBtn);
        await tester.pump();
        expect(find.byKey(SlashOptionAutocomplete.popupKey), findsNothing);

        // 5. 1.3x Dynamic Type on narrow 320 dp iOS layout has zero overflow & exposes selected button semantics.
        final SemanticsHandle semantics = tester.ensureSemantics();
        tester.view.physicalSize = _kNarrowPhoneViewport;
        await tester.pumpWidget(
          MaterialApp(
            theme: ThemeData(platform: TargetPlatform.iOS),
            home: MediaQuery(
              data: const MediaQueryData(
                size: _kNarrowPhoneViewport,
                textScaler: TextScaler.linear(1.3),
              ),
              child: Scaffold(
                body: Align(
                  alignment: Alignment.topCenter,
                  child: SizedBox(
                    width: _kNarrowPhoneViewport.width - 16.0,
                    child: SlashOptionAutocomplete(
                      parentCommand: '/compact',
                      options: SlashCommandOptionCatalog.optionsFor('/compact'),
                      selectedIndex: 1,
                      onSelect: (_) {},
                      onDismiss: () {},
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        expect(
          tester.getSemantics(
            find.byKey(SlashOptionAutocomplete.itemKeyFor(1)),
          ),
          containsSemantics(isSelected: true, isButton: true),
        );
        semantics.dispose();
      },
    );
  });
}
