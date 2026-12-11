import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/composer/models/slash_command.dart';
import 'package:ferrislm_app/src/features/composer/presentation/slash_command_autocomplete.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';

/// Narrowest viewport the app is expected to lay out on.
const double _narrowWidth = 320.0;
const double _narrowHeight = 720.0;
const Size _narrowViewport = Size(_narrowWidth, _narrowHeight);

/// Wide desktop viewport verifying expanded keyboard hints in the popup header.
const double _wideWidth = 900.0;
const Size _wideViewport = Size(_wideWidth, _narrowHeight);

/// Horizontal padding the composer overlay applies on each side.
const double _overlayHorizontalPadding = 16.0;

/// Width the popup is actually given on the narrowest viewport.
const double _popupWidth = _narrowWidth - 2 * _overlayHorizontalPadding;

/// Width the popup is given on the wide desktop viewport.
const double _widePopupWidth = 680.0;

/// Number of commands rendered in the header fixture.
const int _commandCount = 6;

void main() {
  group('Slash popup header does not collide on a narrow viewport', () {
    final List<SlashCommand> commands = SlashCommand.defaultCommands
        .take(_commandCount)
        .toList(growable: false);

    Future<void> pumpAtSize(
      WidgetTester tester, {
      required Size viewport,
      required double popupWidth,
      required Widget popup,
      TargetPlatform platform = TargetPlatform.linux,
    }) async {
      tester.view.physicalSize = viewport;
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.reset);
      await tester.pumpWidget(
        MaterialApp(
          theme: ThemeData(platform: platform),
          home: Scaffold(
            body: Align(
              alignment: Alignment.topCenter,
              child: SizedBox(width: popupWidth, child: popup),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
    }

    /// A `Spacer` between two unconstrained labels collapses to zero width
    /// when the row is tight, letting them render as one run-on string.
    /// The gap must be a real box that survives the squeeze.
    void expectGapBetweenTitleAndHint(
      WidgetTester tester,
      String expectedHint,
    ) {
      final Finder title = find.text(
        StringConstants.slashCommandsQuickAccessTitle,
      );
      final Finder hint = find.text(expectedHint);
      expect(title, findsOneWidget);
      expect(hint, findsOneWidget);

      final Rect popupRect = tester.getRect(
        find.byType(SlashCommandAutocomplete),
      );
      final Rect hintRect = tester.getRect(hint);
      final double gap = hintRect.left - tester.getRect(title).right;
      expect(
        gap,
        greaterThanOrEqualTo(LayoutConstants.spacingSmall),
        reason: 'the title and the header hint ran together',
      );
      expect(
        hintRect.right,
        lessThanOrEqualTo(popupRect.right),
        reason: 'the header hint overflowed past the right edge of the popup',
      );
    }

    testWidgets('SlashCommandAutocomplete narrow 320 dp header', (
      WidgetTester tester,
    ) async {
      await pumpAtSize(
        tester,
        viewport: _narrowViewport,
        popupWidth: _popupWidth,
        popup: SlashCommandAutocomplete(
          commands: commands,
          selectedIndex: 0,
          onSelect: (_) {},
        ),
      );
      expectGapBetweenTitleAndHint(tester, '$_commandCount');
      expect(find.textContaining('Swipe'), findsNothing);
      expect(find.textContaining('Esc'), findsNothing);
      expect(find.byType(OnboardingSvgIcon), findsOneWidget);
      expect(find.byIcon(Icons.terminal_rounded), findsOneWidget);
    });

    testWidgets('SlashCommandAutocomplete wide desktop header', (
      WidgetTester tester,
    ) async {
      await pumpAtSize(
        tester,
        viewport: _wideViewport,
        popupWidth: _widePopupWidth,
        popup: SlashCommandAutocomplete(
          commands: commands,
          selectedIndex: 0,
          onSelect: (_) {},
        ),
      );
      expectGapBetweenTitleAndHint(tester, '$_commandCount');
      expect(find.textContaining('Esc'), findsNothing);
      expect(find.textContaining('commands'), findsNothing);
    });

    testWidgets('SlashCommandAutocomplete wide Android foldable header', (
      WidgetTester tester,
    ) async {
      await pumpAtSize(
        tester,
        viewport: _wideViewport,
        popupWidth: _widePopupWidth,
        platform: TargetPlatform.android,
        popup: SlashCommandAutocomplete(
          commands: commands,
          selectedIndex: 0,
          onSelect: (_) {},
        ),
      );
      expectGapBetweenTitleAndHint(tester, '$_commandCount');
      expect(find.textContaining('Swipe'), findsNothing);
      expect(find.textContaining('Esc'), findsNothing);
    });

    testWidgets(
      'SlashCommandAutocomplete scales row and header height cleanly at 1.3x iOS Dynamic Type',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(375, 667);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.reset);
        await tester.pumpWidget(
          MaterialApp(
            theme: ThemeData(platform: TargetPlatform.iOS),
            home: MediaQuery(
              data: const MediaQueryData(
                size: Size(375, 667),
                textScaler: TextScaler.linear(1.3),
              ),
              child: Scaffold(
                body: Align(
                  alignment: Alignment.topCenter,
                  child: SizedBox(
                    width: 343,
                    child: SlashCommandAutocomplete(
                      commands: commands,
                      selectedIndex: 0,
                      onSelect: (_) {},
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();
        expect(tester.takeException(), isNull);
        final Size scaledSize = tester.getSize(
          find.byType(SlashCommandAutocomplete),
        );
        expect(scaledSize.height,
            greaterThan(SlashCommandAutocomplete.maxPopupHeight));
      },
    );
  });
}
