import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/features/composer/domain/composer_ghost_completion.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_command_row.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/composer_input_capsule.dart';
import 'package:ferrislm_app/src/features/composer/presentation/widgets/composer_toolbar.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';

import '../../helpers/mock_backend_service.dart';

const List<ComposerMentionCandidate> _kMentionCatalog =
    <ComposerMentionCandidate>[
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
  ComposerMentionCandidate(
    handle: '@src/raw_terminal_io.rs',
    title: 'raw_terminal_io.rs',
    subtitle: 'src/raw_terminal_io.rs',
    category: ComposerMentionCategory.file,
  ),
];

const Size _kCompactPhoneViewport = Size(360.0, 760.0);
const Size _kNarrowPhoneViewport = Size(320.0, 720.0);
const Size _kWideDesktopViewport = Size(900.0, 760.0);

Future<void> _pumpComposer(
  WidgetTester tester, {
  Size viewport = _kWideDesktopViewport,
  List<ComposerMentionCandidate> mentionCatalog = _kMentionCatalog,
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
        home: Scaffold(
          body: Align(
            alignment: Alignment.bottomCenter,
            child: ChatComposer(
              isStreaming: false,
              totalContextTokens: 128,
              mentionCatalog: mentionCatalog,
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
  group('ComposerGhostCompletion unit tests', () {
    test('computes leading, mid-line, case-insensitive, and @mention suffixes',
        () {
      const String leading = '/st';
      expect(
        ComposerGhostCompletion.computeGhostSuffix(
          text: leading,
          selection: const TextSelection.collapsed(offset: leading.length),
          trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
            text: leading,
            cursorOffset: leading.length,
          ),
          selectedCandidate: '/stats',
        ),
        equals('ats'),
      );

      const String midLine = 'Check /ST';
      expect(
        ComposerGhostCompletion.computeGhostSuffix(
          text: midLine,
          selection: const TextSelection.collapsed(offset: midLine.length),
          trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
            text: midLine,
            cursorOffset: midLine.length,
          ),
          selectedCandidate: '/stats',
        ),
        equals('ats'),
      );

      const String mention = 'Inspect @ma';
      expect(
        ComposerGhostCompletion.computeGhostSuffix(
          text: mention,
          selection: const TextSelection.collapsed(offset: mention.length),
          trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
            text: mention,
            cursorOffset: mention.length,
          ),
          selectedCandidate: '@main.rs',
        ),
        equals('in.rs'),
      );
    });

    test(
        'returns null for multiline, mid-cursor, expanded selection, exact match, and non-prefix fuzzy matches',
        () {
      const String multiline = 'Line 1\n/st';
      expect(
        ComposerGhostCompletion.computeGhostSuffix(
          text: multiline,
          selection: const TextSelection.collapsed(offset: multiline.length),
          trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
            text: multiline,
            cursorOffset: multiline.length,
          ),
          selectedCandidate: '/stats',
        ),
        isNull,
      );

      const String midCursor = 'Check /st later';
      expect(
        ComposerGhostCompletion.computeGhostSuffix(
          text: midCursor,
          selection: const TextSelection.collapsed(offset: 9),
          trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
            text: midCursor,
            cursorOffset: 9,
          ),
          selectedCandidate: '/stats',
        ),
        isNull,
      );

      expect(
        ComposerGhostCompletion.computeGhostSuffix(
          text: '/st',
          selection: const TextSelection(baseOffset: 0, extentOffset: 3),
          trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
            text: '/st',
            cursorOffset: 3,
          ),
          selectedCandidate: '/stats',
        ),
        isNull,
      );

      expect(
        ComposerGhostCompletion.computeGhostSuffix(
          text: '/stats',
          selection: const TextSelection.collapsed(offset: 6),
          trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
            text: '/stats',
            cursorOffset: 6,
          ),
          selectedCandidate: '/stats',
        ),
        isNull,
      );

      expect(
        ComposerGhostCompletion.computeGhostSuffix(
          text: 'Inspect @raw',
          selection: const TextSelection.collapsed(offset: 12),
          trigger: SlashCommandAutocomplete.extractActiveTriggerToken(
            text: 'Inspect @raw',
            cursorOffset: 12,
          ),
          selectedCandidate: '@src/raw_terminal_io.rs',
        ),
        isNull,
      );
    });
  });

  group('Inline ghost-text completion preview in ComposerInputCapsule', () {
    testWidgets(
      'displays muted ghost suffix for leading/mid-line /st and @ma without mutating controller.text, and hides on multiline or mid-cursor drafts',
      (WidgetTester tester) async {
        await _pumpComposer(tester);

        final Finder fieldFinder = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );
        final TextField tf = tester.widget<TextField>(fieldFinder);
        final TextEditingController controller = tf.controller!;

        // 1. Leading `/st`: `/stop` ranks first (`op`), ArrowDown selects `/stats` (`ats`).
        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, '/st');
        await tester.pump();

        expect(controller.text, equals('/st'));
        expect(
            find.byKey(ComposerInputCapsule.ghostOverlayKey), findsOneWidget);
        expect(_ghostOverlaySuffix(tester), equals('op'));

        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowDown);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();

        expect(controller.text, equals('/st'));
        expect(_ghostOverlaySuffix(tester), equals('ats'));
        expect(
          find.byKey(ComposerInputCapsule.ghostAcceptChipKey),
          findsOneWidget,
        );

        // 2. Mid-line `Check /st` with `/stats` selected shows `ats` while keeping controller.text untouched.
        await tester.enterText(fieldFinder, 'Check /st');
        await tester.pump();
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowDown);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();

        expect(controller.text, equals('Check /st'));
        expect(_ghostOverlaySuffix(tester), equals('ats'));

        // 3. `@ma` -> `in.rs` when `@main.rs` is selected, and tapping chip accepts it.
        await tester.enterText(fieldFinder, 'Inspect @ma');
        await tester.pump();

        expect(controller.text, equals('Inspect @ma'));
        expect(
            find.byKey(ComposerInputCapsule.ghostOverlayKey), findsOneWidget);
        expect(_ghostOverlaySuffix(tester), equals('in.rs'));

        await tester.tap(find.byKey(ComposerInputCapsule.ghostAcceptChipKey));
        await tester.pump();

        expect(controller.text, equals('Inspect @main.rs '));
        expect(find.byKey(ComposerInputCapsule.ghostOverlayKey), findsNothing);
        expect(
          find.byKey(ComposerInputCapsule.ghostAcceptChipKey),
          findsNothing,
        );

        // 4. Multiline draft suppresses ghost overlay so text never misaligns.
        await tester.enterText(fieldFinder, 'Line one\n/st');
        await tester.pump();
        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsOneWidget);
        expect(find.byKey(ComposerInputCapsule.ghostOverlayKey), findsNothing);

        // 5. Mid-cursor draft suppresses ghost overlay.
        await tester.enterText(fieldFinder, 'Check /st later');
        await tester.pump();
        controller.selection = const TextSelection.collapsed(offset: 9);
        await tester.pump();
        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsOneWidget);
        expect(find.byKey(ComposerInputCapsule.ghostOverlayKey), findsNothing);
      },
    );
  });

  group('Swipe-right-to-accept on capsule and popup rows', () {
    testWidgets(
      'swiping right across ComposerInputCapsule accepts slash command in-place mid-line and accepts @mentions without hijacking non-collapsed selection',
      (WidgetTester tester) async {
        await _pumpComposer(tester, viewport: _kCompactPhoneViewport);

        final Finder fieldFinder = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );
        final TextEditingController controller =
            tester.widget<TextField>(fieldFinder).controller!;

        // 1. Mid-line slash command at end (`Check /st` -> ArrowDown to `/stats` -> swipe right).
        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, 'Check /st');
        await tester.pump();
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowDown);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();

        await tester.drag(fieldFinder, const Offset(80.0, 0.0));
        await tester.pump();
        expect(controller.text, equals('Check /stats '));

        // 2. Mid-sentence slash command (`hello /comp world`, caret after `/comp` -> swipe right in place!).
        await tester.enterText(fieldFinder, 'hello /comp world');
        await tester.pump();
        controller.selection = const TextSelection.collapsed(offset: 11);
        await tester.pump();
        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsOneWidget);

        await tester.drag(fieldFinder, const Offset(80.0, 0.0));
        await tester.pump();
        expect(controller.text, equals('hello /compact world'));

        // 3. `@` mention swipe-right acceptance.
        await tester.enterText(fieldFinder, 'Inspect @ma');
        await tester.pump();
        expect(
          find.byKey(ComposerOverlayPopups.atMentionPopupKey),
          findsOneWidget,
        );

        await tester.drag(fieldFinder, const Offset(80.0, 0.0));
        await tester.pump();
        expect(controller.text, equals('Inspect @main.rs '));

        // 4. Non-collapsed text selection is NEVER hijacked by horizontal swipe-right.
        await tester.enterText(fieldFinder, '/st');
        await tester.pump();
        controller.selection = const TextSelection(
          baseOffset: 0,
          extentOffset: 3,
        );
        await tester.pump();
        expect(find.byKey(ComposerInputCapsule.ghostOverlayKey), findsNothing);

        await tester.drag(fieldFinder, const Offset(80.0, 0.0));
        await tester.pump();
        expect(controller.text, equals('/st'));

        // 5. Swipe left and diagonal vertical drags do not accept.
        controller.selection = const TextSelection.collapsed(offset: 3);
        await tester.pump();
        await tester.drag(fieldFinder, const Offset(-80.0, 0.0));
        await tester.pump();
        expect(controller.text, equals('/st'));

        await tester.drag(fieldFinder, const Offset(36.0, 60.0));
        await tester.pump();
        expect(controller.text, equals('/st'));
      },
    );

    testWidgets(
      'swiping right on a SlashCommandAutocomplete row or @mention popup row accepts that specific row',
      (WidgetTester tester) async {
        await _pumpComposer(tester, viewport: _kCompactPhoneViewport);

        final Finder fieldFinder = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );
        final TextEditingController controller =
            tester.widget<TextField>(fieldFinder).controller!;

        // Slash popup: swipe right on row 1 (`/stats`, while row 0 is `/stop`).
        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, 'Run /st');
        await tester.pump();

        final Finder secondSlashRow = find.byKey(
          const Key('slash_command_autocomplete_item_1'),
        );
        expect(secondSlashRow, findsOneWidget);
        await tester.drag(secondSlashRow, const Offset(80.0, 0.0));
        await tester.pump();

        expect(controller.text, equals('Run /stats '));
        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsNothing);

        // @mention popup: swipe right on row 1 (`@manifest.toml`, while row 0 is `@main.rs`).
        await tester.enterText(fieldFinder, 'Open @ma');
        await tester.pump();

        final Finder secondMentionRow = find.byKey(
          const Key('composer_mention_item_1'),
        );
        expect(secondMentionRow, findsOneWidget);
        await tester.drag(secondMentionRow, const Offset(80.0, 0.0));
        await tester.pump();

        expect(controller.text, equals('Open @manifest.toml '));
        expect(
          find.byKey(ComposerOverlayPopups.atMentionPopupKey),
          findsNothing,
        );
      },
    );
  });

  group('Keyboard ArrowRight-at-end acceptance', () {
    testWidgets(
      'ArrowRight at end accepts active slash command and @mention, while ArrowRight mid-text moves caret normally',
      (WidgetTester tester) async {
        await _pumpComposer(tester);

        final Finder fieldFinder = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );
        final TextEditingController controller =
            tester.widget<TextField>(fieldFinder).controller!;

        // 1. Mid-text ArrowRight leaves text unchanged and advances caret normally.
        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, 'Check /st later');
        await tester.pump();
        controller.selection = const TextSelection.collapsed(offset: 9);
        await tester.pump();
        expect(find.byKey(SlashCommandAutocomplete.popupKey), findsOneWidget);

        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowRight);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowRight);
        await tester.pump();

        expect(controller.text, equals('Check /st later'));
        expect(controller.selection.isCollapsed, isTrue);
        expect(controller.selection.baseOffset, equals(10));

        // 2. End-of-text ArrowRight accepts selected slash command (`/stats`).
        await tester.enterText(fieldFinder, 'Check /st');
        await tester.pump();
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowDown);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowDown);
        await tester.pump();

        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowRight);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowRight);
        await tester.pump();

        expect(controller.text, equals('Check /stats '));

        // 3. End-of-text ArrowRight accepts selected @mention (`@main.rs`).
        await tester.enterText(fieldFinder, 'Inspect @ma');
        await tester.pump();

        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowRight);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowRight);
        await tester.pump();

        expect(controller.text, equals('Inspect @main.rs '));
      },
    );
  });

  group('Adaptive popup headers, SVG glyph, and highlighted row accept cues',
      () {
    testWidgets(
      'slash and mention popups render slim headers with concise titles, tabular counts, and → cue without tutorial text',
      (WidgetTester tester) async {
        final List<SlashCommand> sampleSlash =
            SlashCommand.defaultCommands.take(4).toList(growable: false);

        // Compact 320 dp viewport: slim header with count only.
        tester.view.physicalSize = _kNarrowPhoneViewport;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  SizedBox(
                    width: _kNarrowPhoneViewport.width - 32.0,
                    child: SlashCommandAutocomplete(
                      commands: sampleSlash,
                      selectedIndex: 0,
                      onSelect: (_) {},
                    ),
                  ),
                  SizedBox(
                    width: _kNarrowPhoneViewport.width - 32.0,
                    child: ComposerOverlayPopups(
                      activePopupKind: ComposerPopupKind.atMention,
                      matchedSlashCommands: const <SlashCommand>[],
                      matchedMentions: _kMentionCatalog,
                      selectedIndex: 0,
                      onSelectSlashCommand: (_) {},
                      onSelectMention: (_) {},
                      onDismiss: () {},
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(OnboardingSvgIcon), findsOneWidget);
        expect(find.byIcon(Icons.terminal_rounded), findsOneWidget);
        expect(find.text('Mention'), findsOneWidget);
        expect(find.text('4'), findsOneWidget);
        expect(find.text('3'), findsOneWidget);
        expect(find.textContaining('Swipe →'), findsNothing);
        expect(find.textContaining('Esc'), findsNothing);
        expect(find.byKey(SlashCommandRow.acceptCueKey), findsOneWidget);
        expect(
          find.byKey(ComposerOverlayPopups.mentionAcceptCueKey),
          findsOneWidget,
        );

        final Rect mentionTitleRect = tester.getRect(
          find.text(ComposerPopupKind.atMention.headerTitle),
        );
        final Rect mentionCountRect = tester.getRect(find.text('3'));
        expect(
          mentionCountRect.left - mentionTitleRect.right,
          greaterThanOrEqualTo(LayoutConstants.spacingSmall),
        );

        // Category labels in both popups are plain muted text (no pill Container box).
        final Finder firstCategoryText =
            find.text(sampleSlash.first.compactCategory).first;
        expect(
          find.ancestor(
            of: firstCategoryText,
            matching: find.byWidgetPredicate(
              (Widget w) =>
                  w is Container &&
                  w.decoration is BoxDecoration &&
                  (w.decoration! as BoxDecoration).borderRadius != null,
            ),
          ),
          findsOneWidget, // Only the outer popup Material/Container card itself.
        );

        // Wide desktop viewport: sleek popover constrained to widePopupMaxWidth with count-only header.
        tester.view.physicalSize = _kWideDesktopViewport;
        await tester.pumpWidget(
          MaterialApp(
            theme: ThemeData(platform: TargetPlatform.linux),
            home: Scaffold(
              body: Column(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  SizedBox(
                    width: 680.0,
                    child: ComposerOverlayPopups(
                      activePopupKind: ComposerPopupKind.slashCommand,
                      matchedSlashCommands: sampleSlash,
                      matchedMentions: const <ComposerMentionCandidate>[],
                      selectedIndex: 1,
                      onSelectSlashCommand: (_) {},
                      onSelectMention: (_) {},
                      onDismiss: () {},
                    ),
                  ),
                  SizedBox(
                    width: 680.0,
                    child: ComposerOverlayPopups(
                      activePopupKind: ComposerPopupKind.atMention,
                      matchedSlashCommands: const <SlashCommand>[],
                      matchedMentions: _kMentionCatalog,
                      selectedIndex: 1,
                      onSelectSlashCommand: (_) {},
                      onSelectMention: (_) {},
                      onDismiss: () {},
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('4'), findsOneWidget);
        expect(find.text('3'), findsOneWidget);
        expect(find.textContaining('↑↓'), findsNothing);
        expect(find.textContaining('Tab/→'), findsNothing);
        expect(find.textContaining('commands'), findsNothing);
        expect(find.byKey(SlashCommandRow.acceptCueKey), findsOneWidget);
        expect(
          tester.getRect(find.byKey(SlashCommandAutocomplete.popupKey)).width,
          equals(ComposerOverlayPopups.widePopupMaxWidth),
        );
        expect(
          tester
              .getRect(find.byKey(ComposerOverlayPopups.atMentionPopupKey))
              .width,
          equals(ComposerOverlayPopups.widePopupMaxWidth),
        );
      },
    );

    testWidgets(
      'docked popup sits below ComposerToolbar directly above input capsule, tracks caret-X on wide desktop, and hugs capsule width on 320/390 dp phones',
      (WidgetTester tester) async {
        await _pumpComposer(tester, viewport: const Size(1000.0, 760.0));

        final Finder fieldFinder = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );
        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, '/st');
        await tester.pump();

        final Rect toolbarRect = tester.getRect(
          find.byType(ComposerToolbar),
        );
        final Rect popupLeadingRect = tester.getRect(
          find.byKey(SlashCommandAutocomplete.popupKey),
        );
        final Rect capsuleSwipeRect = tester.getRect(
          find.byKey(const Key(ComposerConstants.swipeAreaKey)),
        );

        expect(popupLeadingRect.top, greaterThanOrEqualTo(toolbarRect.bottom));
        expect(
          capsuleSwipeRect.top - popupLeadingRect.bottom,
          closeTo(LayoutConstants.spacingTiny, 0.5),
        );
        expect(
          popupLeadingRect.width,
          equals(ComposerOverlayPopups.widePopupMaxWidth),
        );

        // Mid-line trigger shifts the popover right toward the active `/st` token.
        await tester.enterText(
          fieldFinder,
          'Please check the current session status with /st',
        );
        await tester.pump();

        final Rect popupMidLineRect = tester.getRect(
          find.byKey(SlashCommandAutocomplete.popupKey),
        );
        expect(popupMidLineRect.left, greaterThan(popupLeadingRect.left));
        expect(popupMidLineRect.right, lessThanOrEqualTo(1000.0));

        // Multiline draft falls back to the leading text origin X.
        await tester.enterText(fieldFinder, 'First line\n/st');
        await tester.pump();
        final Rect popupMultilineRect = tester.getRect(
          find.byKey(SlashCommandAutocomplete.popupKey),
        );
        expect(popupMultilineRect.left, closeTo(popupLeadingRect.left, 0.5));

        // Compact phone widths (390 dp and 320 dp): hugs capsule width with 8 dp horizontal insets.
        for (final double phoneWidth in <double>[390.0, 320.0]) {
          await _pumpComposer(tester, viewport: Size(phoneWidth, 760.0));
          await tester.tap(fieldFinder);
          await tester.enterText(fieldFinder, '/st');
          await tester.pump();
          final Rect phonePopupRect = tester.getRect(
            find.byKey(SlashCommandAutocomplete.popupKey),
          );
          expect(
            phonePopupRect.left,
            closeTo(ComposerOverlayPopups.compactHorizontalInset, 0.5),
          );
          expect(
            phonePopupRect.width,
            closeTo(
              phoneWidth - ComposerOverlayPopups.compactHorizontalInset * 2.0,
              0.5,
            ),
          );
          expect(tester.takeException(), isNull);
        }
      },
    );

    testWidgets(
      'ghost accept chip shows → on compact/touch and Tab on wide desktop without Swipe → label',
      (WidgetTester tester) async {
        // Wide Android touch device: compact `→` glyph instead of wide `Swipe →`.
        tester.view.physicalSize = _kWideDesktopViewport;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              theme: ThemeData(platform: TargetPlatform.android),
              home: Scaffold(
                body: Align(
                  alignment: Alignment.bottomCenter,
                  child: ChatComposer(
                    isStreaming: false,
                    totalContextTokens: 128,
                    mentionCatalog: _kMentionCatalog,
                    onSubmit: (_) {},
                    onStop: () {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder fieldFinder = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );
        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, '/st');
        await tester.pump();

        expect(
          find.descendant(
            of: find.byKey(ComposerInputCapsule.ghostAcceptChipKey),
            matching: find.text(ComposerGhostCompletion.acceptCueGlyph),
          ),
          findsOneWidget,
        );
        expect(find.textContaining('Swipe →'), findsNothing);

        // Wide Linux desktop: `Tab`.
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: MaterialApp(
              theme: ThemeData(platform: TargetPlatform.linux),
              home: Scaffold(
                body: Align(
                  alignment: Alignment.bottomCenter,
                  child: ChatComposer(
                    isStreaming: false,
                    totalContextTokens: 128,
                    mentionCatalog: _kMentionCatalog,
                    onSubmit: (_) {},
                    onStop: () {},
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        await tester.tap(fieldFinder);
        await tester.enterText(fieldFinder, '/st');
        await tester.pump();

        expect(
          find.descendant(
            of: find.byKey(ComposerInputCapsule.ghostAcceptChipKey),
            matching: find.text(ComposerGhostCompletion.wideAcceptChipLabel),
          ),
          findsOneWidget,
        );
      },
    );
  });
}
