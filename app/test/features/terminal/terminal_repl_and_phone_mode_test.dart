import 'package:ferrislm_app/src/core/constants/terminal_constants.dart';
import 'package:ferrislm_app/src/core/theme/app_theme.dart';
import 'package:ferrislm_app/src/features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_rust_terminal_ffi.dart';

Future<void> _pumpReplPane(
  WidgetTester tester, {
  required String sessionId,
  required TerminalEngineKind engine,
  required Size size,
  FakeViewPadding viewInsets = FakeViewPadding.zero,
  TargetPlatform platform = TargetPlatform.android,
  List<TerminalCommandBlock> blocks = const <TerminalCommandBlock>[],
  String cwd = '/workspace',
}) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  tester.view.viewInsets = viewInsets;
  addTearDown(() {
    tester.view.resetPhysicalSize();
    tester.view.resetDevicePixelRatio();
    tester.view.resetViewInsets();
  });
  await tester.pumpWidget(
    ProviderScope(
      child: MaterialApp(
        theme: AppTheme.dark().copyWith(platform: platform),
        home: Scaffold(
          body: UserTerminalPane(
            key: ValueKey<String>(sessionId),
            sessionId: sessionId,
            cwd: cwd,
            initialEngine: engine,
            blocks: blocks,
            onSubmitCommand: (_) {},
            onNewSession: () {},
            onClear: () {},
          ),
        ),
      ),
    ),
  );
  await tester.pumpAndSettle();
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  tearDown(() async {
    await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    TerminalFrbBindings.active = null;
  });

  group('Authentic REPL empty canvas & single live prompt cursor', () {
    testWidgets(
      'Python REPL shows muted banner, single live In [1]: prompt, idle cursor that yields on focus, and Python-tailored starters',
      (WidgetTester tester) async {
        TerminalFrbBindings.active = null;
        await _pumpReplPane(
          tester,
          sessionId: 'py_empty',
          engine: TerminalEngineKind.montyRepl,
          size: const Size(900, 700),
          platform: TargetPlatform.linux,
        );
        expect(tester.takeException(), isNull);

        expect(
          find.textContaining(
            '${TerminalConstants.pythonReplBannerPrefix}/workspace',
            findRichText: true,
          ),
          findsOneWidget,
        );
        expect(
          find.text(TerminalConstants.pythonReplBannerHint),
          findsOneWidget,
        );
        // Only the real live prompt in TerminalInputBar exists (no duplicate fake prompt).
        expect(
            find.textContaining('In [1]:', findRichText: true), findsOneWidget);
        expect(find.text('sum(range(10))'), findsOneWidget);
        expect(find.text('%whos'), findsOneWidget);
        expect(find.text('jj status'), findsNothing);

        final Finder cursorFinder = find.byKey(
          const Key(TerminalConstants.promptCursorWidgetKey),
        );
        expect(cursorFinder, findsOneWidget);
        expect(
          tester.getSize(cursorFinder),
          equals(
            const Size(
              TerminalConstants.promptCursorWidth,
              TerminalConstants.promptCursorHeight,
            ),
          ),
        );

        // Focusing the live TextField replaces the idle block cursor with the real cursor.
        await tester.tap(find.byKey(const Key('terminal_input_py_empty')));
        await tester.pump();
        expect(cursorFinder, findsNothing);
      },
    );

    testWidgets(
      'Shell mode shows minimal 1-line ferrislm banner, no duplicate prompt, and shell-tailored starters',
      (WidgetTester tester) async {
        TerminalFrbBindings.active = null;
        await _pumpReplPane(
          tester,
          sessionId: 'sh_empty',
          engine: TerminalEngineKind.sandboxedShell,
          size: const Size(900, 700),
          platform: TargetPlatform.linux,
        );
        expect(tester.takeException(), isNull);

        expect(
          find.textContaining(
            '${TerminalConstants.shellBannerPrefix}/workspace',
            findRichText: true,
          ),
          findsOneWidget,
        );
        expect(
          find.text(TerminalConstants.pythonReplBannerHint),
          findsNothing,
        );
        expect(find.text('jj status'), findsOneWidget);
        expect(find.text('rg --files'), findsOneWidget);
        expect(find.text('sum(range(10))'), findsNothing);
        // Only the real `$` prompt in TerminalInputBar exists.
        expect(find.text('\$'), findsOneWidget);
      },
    );
  });

  group('Compact caret-aligned popover & strip de-duplication', () {
    testWidgets(
      'clamps popover width to 400 dp on desktop, shifts horizontally with caret, docks directly above input bar, and re-shows strip chips when dismissed',
      (WidgetTester tester) async {
        const TerminalCompletionCandidate printCandidate =
            TerminalCompletionCandidate(
          insertText: 'print()',
          displayLabel: 'print()',
          kind: TerminalCompletionKind.builtin,
          kindBadge: 'fn',
          detail: 'Print objects to stdout',
        );
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
          scriptedCompletions: <(String, String), TerminalCompletionSnapshot>{
            ('monty_repl', 'pri'): const TerminalCompletionSnapshot(
              replaceStartByte: 0,
              replaceEndByte: 3,
              commonPrefix: 'print()',
              candidates: <TerminalCompletionCandidate>[printCandidate],
            ),
            ('monty_repl', 'result_value = pri'):
                const TerminalCompletionSnapshot(
              replaceStartByte: 15,
              replaceEndByte: 18,
              commonPrefix: 'print()',
              candidates: <TerminalCompletionCandidate>[printCandidate],
            ),
          },
        );
        TerminalFrbBindings.active = fake.toBindings();
        await _pumpReplPane(
          tester,
          sessionId: 'desk_pop',
          engine: TerminalEngineKind.montyRepl,
          size: const Size(1280, 800),
          platform: TargetPlatform.linux,
        );

        final Finder inputFinder =
            find.byKey(const Key('terminal_input_desk_pop'));
        final Finder popupFinder =
            find.byKey(TerminalConstants.completionPopupKey('desk_pop'));
        final Finder stripFinder =
            find.byKey(const Key('terminal_autocomplete_strip_desk_pop'));

        await tester.tap(inputFinder);
        await tester.enterText(inputFinder, 'pri');
        await tester.pumpAndSettle();

        expect(popupFinder, findsOneWidget);
        final Rect popupRectStart = tester.getRect(popupFinder);
        final Rect inputRect = tester.getRect(inputFinder);
        final Rect stripRect = tester.getRect(stripFinder);

        expect(
          popupRectStart.width,
          lessThanOrEqualTo(TerminalConstants.completionPopupMaxWidth),
        );
        // Popover sits directly above input bar, and accessory strip sits below input bar.
        expect(popupRectStart.bottom, lessThanOrEqualTo(inputRect.top));
        expect(stripRect.top, greaterThanOrEqualTo(inputRect.bottom));
        // Duplicate chip is suppressed while popup is visible.
        expect(
          find.descendant(of: stripFinder, matching: find.text('print()')),
          findsNothing,
        );

        // Typing a longer prefix before `pri` shifts the popover right with the token start.
        await tester.enterText(inputFinder, 'result_value = pri');
        await tester.pumpAndSettle();
        final Rect popupRectShifted = tester.getRect(popupFinder);
        expect(popupRectShifted.left, greaterThan(popupRectStart.left));

        // Collapsing popup via Hints button restores candidate chips in the strip.
        await tester.tap(
          find.byKey(TerminalConstants.completionPopupToggleKey('desk_pop')),
        );
        await tester.pumpAndSettle();
        expect(popupFinder, findsNothing);
        expect(
          find.descendant(of: stripFinder, matching: find.text('print()')),
          findsOneWidget,
        );
      },
    );
  });

  group('Phone mode (390x844 and 360x780 with simulated IME inset)', () {
    final List<({String label, Size size, double imeBottom})> phoneProfiles =
        <({String label, Size size, double imeBottom})>[
      (label: '390x844', size: const Size(390, 844), imeBottom: 300),
      (label: '360x780', size: const Size(360, 780), imeBottom: 270),
    ];

    for (final ({String label, Size size, double imeBottom}) profile
        in phoneProfiles) {
      for (final TerminalEngineKind engine in <TerminalEngineKind>[
        TerminalEngineKind.montyRepl,
        TerminalEngineKind.sandboxedShell,
      ]) {
        testWidgets(
          '${engine.id} renders empty, IME-active completion popup, and executed transcript at ${profile.label} with zero RenderFlex overflow',
          (WidgetTester tester) async {
            final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
              scriptedCompletions: <(String, String),
                  TerminalCompletionSnapshot>{
                ('monty_repl', 'pri'): const TerminalCompletionSnapshot(
                  replaceStartByte: 0,
                  replaceEndByte: 3,
                  commonPrefix: 'print()',
                  candidates: <TerminalCompletionCandidate>[
                    TerminalCompletionCandidate(
                      insertText: 'print()',
                      displayLabel: 'print()',
                      kind: TerminalCompletionKind.builtin,
                      kindBadge: 'fn',
                      detail: 'Print objects to stdout',
                    ),
                  ],
                ),
                ('sandboxed_shell', 'pri'): const TerminalCompletionSnapshot(
                  replaceStartByte: 0,
                  replaceEndByte: 3,
                  commonPrefix: 'print',
                  candidates: <TerminalCompletionCandidate>[
                    TerminalCompletionCandidate(
                      insertText: 'printenv',
                      displayLabel: 'printenv',
                      kind: TerminalCompletionKind.applet,
                      kindBadge: 'cmd',
                      detail: 'Print environment variables',
                    ),
                    TerminalCompletionCandidate(
                      insertText: 'printf',
                      displayLabel: 'printf',
                      kind: TerminalCompletionKind.applet,
                      kindBadge: 'cmd',
                      detail: 'Format and print text',
                    ),
                  ],
                ),
              },
            );
            TerminalFrbBindings.active = fake.toBindings();
            final String sid = 'phone_${engine.id}_${profile.label}';
            final bool isPython = engine == TerminalEngineKind.montyRepl;

            // 1. Empty state without keyboard.
            await _pumpReplPane(
              tester,
              sessionId: sid,
              engine: engine,
              size: profile.size,
              cwd: '/workspace/crates/flm-cli',
            );
            expect(tester.takeException(), isNull);
            expect(
              find.byKey(Key('terminal_empty_session_deck_$sid')),
              findsOneWidget,
            );

            // 2. Active soft keyboard + completion popup open.
            tester.view.viewInsets = FakeViewPadding(bottom: profile.imeBottom);
            final Finder inputFinder = find.byKey(Key('terminal_input_$sid'));
            await tester.tap(inputFinder);
            await tester.enterText(inputFinder, 'pri');
            await tester.pumpAndSettle();
            expect(tester.takeException(), isNull);

            final Finder popupFinder =
                find.byKey(TerminalConstants.completionPopupKey(sid));
            expect(popupFinder, findsOneWidget);
            final Size popupSize = tester.getSize(popupFinder);
            expect(
              popupSize.width,
              closeTo(
                profile.size.width -
                    TerminalConstants.completionPopupHorizontalMargin * 2,
                0.5,
              ),
            );
            expect(
              find.descendant(
                of: popupFinder,
                matching: find.byType(OnboardingSvgIcon),
              ),
              findsWidgets,
            );
            // Compact arrow cue fits cleanly on phone without 'Swipe →' text bloat.
            expect(
              find.descendant(
                of: find.byKey(TerminalConstants.ghostTextCueKey(sid)),
                matching: find.text(TerminalConstants.ghostCueSwipeLabel),
              ),
              findsOneWidget,
            );
            // Duplicate suggestion chips are hidden in the strip while the popup is open.
            final Finder stripFinder =
                find.byKey(Key('terminal_autocomplete_strip_$sid'));
            expect(
              find.descendant(
                of: stripFinder,
                matching: find.text(isPython ? 'print()' : 'printenv'),
              ),
              findsNothing,
            );

            // 3. Executed transcript blocks (succeeded + failed) at same phone width + IME.
            await _pumpReplPane(
              tester,
              sessionId: '${sid}_blocks',
              engine: engine,
              size: profile.size,
              viewInsets: FakeViewPadding(bottom: profile.imeBottom),
              cwd: '/workspace/crates/flm-cli',
              blocks: <TerminalCommandBlock>[
                TerminalCommandBlock(
                  id: 1,
                  command: isPython
                      ? 'values = [x * x for x in range(5)]\nsum(values)'
                      : 'rg --files crates/flm-cli',
                  cwd: '/workspace/crates/flm-cli',
                  stdout: isPython
                      ? 'Out[1]: 30'
                      : 'crates/flm-cli/src/main.rs\ncrates/flm-cli/Cargo.toml',
                  exitCode: 0,
                  durationMs: 12,
                  engine: engine,
                ),
                TerminalCommandBlock(
                  id: 2,
                  command: isPython ? 'missing_var + 1' : 'false',
                  cwd: '/workspace/crates/flm-cli',
                  stderr: isPython
                      ? "NameError: name 'missing_var' is not defined"
                      : 'command exited with status 1',
                  exitCode: 1,
                  durationMs: 4,
                  status: TerminalBlockStatus.failed,
                  engine: engine,
                ),
              ],
            );
            expect(tester.takeException(), isNull);
            final Rect overflowRect = tester.getRect(
              find.byKey(Key('terminal_header_overflow_${sid}_blocks')),
            );
            expect(overflowRect.right, lessThanOrEqualTo(profile.size.width));
          },
        );
      }
    }

    testWidgets(
      'short IME-compressed viewport hides starter lines and keeps only 1-line REPL banner',
      (WidgetTester tester) async {
        TerminalFrbBindings.active = null;
        await _pumpReplPane(
          tester,
          sessionId: 'short_ime_py',
          engine: TerminalEngineKind.montyRepl,
          size: const Size(390, 520),
          viewInsets: const FakeViewPadding(bottom: 300),
        );
        expect(tester.takeException(), isNull);
        expect(
          find.textContaining(
            '${TerminalConstants.pythonReplBannerPrefix}/workspace',
            findRichText: true,
          ),
          findsOneWidget,
        );
        expect(
          find.text(TerminalConstants.pythonReplBannerHint),
          findsNothing,
        );
        expect(find.text('sum(range(10))'), findsNothing);
      },
    );
  });
}
