import 'dart:async';
import 'dart:convert';

import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../support/test_fonts.dart';

void main() {
  setUpAll(() async {
    await loadRealTestFonts();
  });

  test('Vt100ColorSpec resolves ANSI-16, 6x6x6 cube, grayscale, and 24-bit RGB',
      () {
    const Color fallback = Color(0xFFF3EAE6);
    expect(
      Vt100ColorSpec.fromJson(const <String, dynamic>{'t': 'default'})
          .resolve(defaultColor: fallback),
      equals(fallback),
    );
    expect(
      Vt100ColorSpec.fromJson(const <String, dynamic>{'t': 'idx', 'i': 2})
          .resolve(defaultColor: fallback),
      equals(Vt100WireProtocol.ansi16Palette[2]),
    );
    expect(
      Vt100ColorSpec.fromJson(const <String, dynamic>{'t': 'idx', 'i': 196})
          .resolve(defaultColor: fallback),
      equals(const Color(0xFFFF0000)),
    );
    expect(
      Vt100ColorSpec.fromJson(const <String, dynamic>{'t': 'idx', 'i': 232})
          .resolve(defaultColor: fallback),
      equals(const Color(0xFF080808)),
    );
    expect(
      Vt100ColorSpec.fromJson(
        const <String, dynamic>{'t': 'rgb', 'r': 18, 'g': 52, 'b': 86},
      ).resolve(defaultColor: fallback),
      equals(const Color(0xFF123456)),
    );
  });

  testWidgets(
    'TerminalVt100View renders styled spans, ALT badge, cursor shapes, '
    'hardware keys, touch extra-keys, mouse SGR events, and primary scrollback',
    (WidgetTester tester) async {
      final List<String> writtenInputs = <String>[];
      int currentSeq = 10;
      Vt100MouseMode activeMouseMode = Vt100MouseMode.none;
      Vt100CursorShape activeCursorShape = Vt100CursorShape.bar;
      bool altScreen = true;

      String encodeMockFrame() {
        return jsonEncode(<String, Object?>{
          'frame_type': 'vt100_frame',
          'seq': currentSeq,
          'cols': 80,
          'rows': 24,
          'cursor_row': 2,
          'cursor_col': 5,
          'cursor_visible': true,
          'cursor_shape': activeCursorShape.wireName,
          'cursor_blink': false,
          'alternate_screen': altScreen,
          'application_cursor': true,
          'application_keypad': false,
          'bracketed_paste': true,
          'mouse_mode': activeMouseMode.wireName,
          'sgr_mouse': true,
          'title': 'htop - live',
          'bell_count': 0,
          'scrollback_len': 40,
          'scrollback_offset': altScreen ? 0 : 4,
          'process_alive': true,
          'rows_data': <Object?>[
            <Object?>[
              <String, Object?>{
                'text': 'CPU[||||  42.0%]',
                'cols': 16,
                'fg': <String, Object?>{
                  't': 'rgb',
                  'r': 120,
                  'g': 220,
                  'b': 90
                },
                'bg': <String, Object?>{'t': 'default'},
                'flags': Vt100WireProtocol.flagBold |
                    Vt100WireProtocol.flagUnderline,
              },
            ],
            <Object?>[
              <String, Object?>{
                'text': 'MEM[||    12.5G]',
                'cols': 16,
                'fg': <String, Object?>{'t': 'idx', 'i': 3},
                'bg': <String, Object?>{'t': 'idx', 'i': 0},
                'flags': Vt100WireProtocol.flagInverse |
                    Vt100WireProtocol.flagItalic,
              },
            ],
          ],
        });
      }

      final TerminalFrbBindings? prev = TerminalFrbBindings.active;
      TerminalFrbBindings.active = TerminalFrbBindings(
        isInitialized: () => true,
        terminalOpen: ({required String kind}) async => 'mock_vt100_1',
        terminalWrite: ({required String id, required String input}) async {
          writtenInputs.add(input);
          currentSeq++;
          return '';
        },
        terminalResize: ({
          required String id,
          required int cols,
          required int rows,
        }) async {
          currentSeq++;
        },
        terminalStream: ({required String id, required BigInt sinceSeq}) async {
          if (BigInt.from(currentSeq) > sinceSeq) {
            return <String>[encodeMockFrame()];
          }
          return const <String>[];
        },
        terminalClose: ({required String id}) async {},
      );
      addTearDown(() => TerminalFrbBindings.active = prev);

      final GlobalKey<TerminalVt100ViewState> viewKey =
          GlobalKey<TerminalVt100ViewState>();
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 840,
                height: 560,
                child: UserTerminalPane(
                  sessionId: 'vt_unit',
                  cwd: '/workspace',
                  initialEngine: TerminalEngineKind.ptyHost,
                  initialLiveVt100: true,
                  vt100PollInterval: Duration.zero,
                  vt100ViewKey: viewKey,
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(tester.takeException(), isNull);

      expect(
        find.byKey(const Key('terminal_vt100_alt_screen_badge_vt_unit')),
        findsOneWidget,
      );
      expect(find.text('htop - live'), findsOneWidget);
      expect(
        find.byKey(const Key('terminal_vt100_cursor_vt_unit')),
        findsOneWidget,
      );
      expect(
        viewKey.currentState?.currentFrame?.plainText(),
        contains('CPU[||||  42.0%]'),
      );

      // Tap touch extra-keys (`^C`, `↑`) and verify `\0`-prefixed structured packets.
      await tester.tap(
        find.byKey(const Key('terminal_vt100_key_ctrl_c_vt_unit')),
      );
      await tester.pump();
      await tester.tap(
        find.byKey(const Key('terminal_vt100_key_up_vt_unit')),
      );
      await tester.pump();

      expect(
        writtenInputs.any((String s) =>
            s.startsWith('\u0000') &&
            s.contains('"ctrl":true') &&
            s.contains('"value":"c"')),
        isTrue,
      );
      expect(
        writtenInputs.any(
            (String s) => s.startsWith('\u0000') && s.contains('"kind":"up"')),
        isTrue,
      );

      // Hardware key mapping (`F5` and `Shift+Tab`).
      await tester.sendKeyEvent(LogicalKeyboardKey.f5);
      await tester.pump();
      expect(
        writtenInputs.any((String s) =>
            s.contains('"kind":"function"') && s.contains('"value":5')),
        isTrue,
      );

      // Pointer press when `mouseMode` is active emits `"op":"mouse"`.
      activeMouseMode = Vt100MouseMode.buttonMotion;
      activeCursorShape = Vt100CursorShape.underline;
      altScreen = false;
      currentSeq++;
      await viewKey.currentState?.pollNow();
      await tester.pump();

      final Offset center = tester.getCenter(
        find.byKey(const Key('terminal_vt100_view_vt_unit')),
      );
      final TestGesture gesture = await tester.startGesture(center);
      await gesture.up();
      await tester.pump();
      expect(
        writtenInputs.any(
            (String s) => s.contains('"op":"mouse"') && s.contains('"press"')),
        isTrue,
      );

      // Mouse wheel when `mouseMode == none` emits `"op":"scroll"` for primary scrollback.
      activeMouseMode = Vt100MouseMode.none;
      currentSeq++;
      await viewKey.currentState?.pollNow();
      await tester.pump();
      tester.binding.handlePointerEvent(
        PointerScrollEvent(
          position: center,
          scrollDelta: const Offset(0, -40),
        ),
      );
      await tester.pump();
      expect(
        writtenInputs.any((String s) => s.contains('"op":"scroll"')),
        isTrue,
      );
    },
  );

  testWidgets(
    'TerminalVt100View opens with post-layout grid dimensions and reconciles '
    'any viewport resize occurring while terminalOpen is in flight',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1200, 900);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.reset);

      final Completer<String> openCompleter = Completer<String>();
      Map<String, Object?>? openPayload;
      final List<(int, int)> resizeCalls = <(int, int)>[];

      final TerminalFrbBindings? prev = TerminalFrbBindings.active;
      TerminalFrbBindings.active = TerminalFrbBindings(
        isInitialized: () => true,
        terminalOpen: ({required String kind}) {
          openPayload = jsonDecode(kind) as Map<String, Object?>;
          return openCompleter.future;
        },
        terminalWrite: ({required String id, required String input}) async =>
            '',
        terminalResize: ({
          required String id,
          required int cols,
          required int rows,
        }) async {
          resizeCalls.add((cols, rows));
        },
        terminalStream: (
                {required String id, required BigInt sinceSeq}) async =>
            const <String>[],
        terminalClose: ({required String id}) async {},
      );
      addTearDown(() => TerminalFrbBindings.active = prev);

      final ValueNotifier<Size> viewport =
          ValueNotifier<Size>(const Size(1000, 700));
      addTearDown(viewport.dispose);

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: ValueListenableBuilder<Size>(
                valueListenable: viewport,
                builder: (BuildContext context, Size sz, Widget? _) {
                  return Align(
                    alignment: Alignment.topLeft,
                    child: SizedBox(
                      width: sz.width,
                      height: sz.height,
                      child: const UserTerminalPane(
                        sessionId: 'vt_race',
                        cwd: '/workspace',
                        initialEngine: TerminalEngineKind.ptyHost,
                        initialLiveVt100: true,
                        vt100PollInterval: Duration.zero,
                      ),
                    ),
                  );
                },
              ),
            ),
          ),
        ),
      );
      await tester.pump();

      // 1. Post-frame `openSession` already received the measured 1000x700 viewport (not hardcoded 80x24)!
      expect(openPayload, isNotNull);
      final (double measuredW, _) =
          Vt100GlyphMetrics.resolve(TerminalVt100View.fontSize);
      final int expectedCols =
          ((1000.0 - TerminalVt100View.gridPaddingH * 2) / measuredW).floor();
      final int initialCols = (openPayload!['cols'] as num).toInt();
      final int initialRows = (openPayload!['rows'] as num).toInt();
      expect(initialCols, equals(expectedCols));
      expect(initialRows, greaterThan(30));

      // 2. Resize viewport to mobile 360x520 WHILE `terminalOpen` is still pending!
      viewport.value = const Size(360, 520);
      await tester.pump();
      expect(resizeCalls, isEmpty);

      // 3. Complete `terminalOpen` -> `fut.then` immediately dispatches `terminalResize` to the 360x520 grid!
      openCompleter.complete('vt_race_sid');
      await tester.pumpAndSettle();

      expect(resizeCalls, hasLength(1));
      expect(resizeCalls.single.$1, lessThan(60));
      expect(resizeCalls.single.$2, lessThan(30));
    },
  );

  testWidgets(
    'TerminalVt100View supports drag/hover mouse reporting, drag text selection + Copy, '
    'mobile TextInputClient IME, duplicate OSC 52 clipboard_seq, wide cursor, Live VT100 search/attach/share/cwd, and auto-TUI handoff',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1100, 760);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(tester.view.reset);

      String? lastClipboard;
      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(SystemChannels.platform,
              (MethodCall call) async {
        if (call.method == 'Clipboard.setData') {
          final Map<dynamic, dynamic> map =
              call.arguments as Map<dynamic, dynamic>;
          lastClipboard = map['text'] as String?;
        } else if (call.method == 'Clipboard.getData') {
          return <String, dynamic>{'text': lastClipboard ?? ''};
        }
        return null;
      });
      addTearDown(() {
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(SystemChannels.platform, null);
      });

      final List<String> writtenInputs = <String>[];
      final List<Map<String, Object?>> openSpecs = <Map<String, Object?>>[];
      int currentSeq = 20;
      int osc52Seq = 0;
      String? pendingOsc52;
      String liveCwd = '/workspace/subdir_a';
      Vt100MouseMode mouseMode = Vt100MouseMode.anyMotion;

      String encodeFrame() {
        final String? oscOut = pendingOsc52;
        pendingOsc52 = null;
        return jsonEncode(<String, Object?>{
          'frame_type': 'vt100_frame',
          'seq': currentSeq,
          'cols': 80,
          'rows': 24,
          'cursor_row': 0,
          'cursor_col': 0,
          'cursor_wide': true,
          'cursor_visible': true,
          'cursor_shape': 'block',
          'cursor_blink': false,
          'alternate_screen': false,
          'application_cursor': false,
          'application_keypad': false,
          'bracketed_paste': true,
          'mouse_mode': mouseMode.wireName,
          'sgr_mouse': true,
          'title': 'bash',
          'cwd': liveCwd,
          'bell_count': 0,
          'clipboard_seq': osc52Seq,
          if (oscOut != null) 'clipboard_osc52': oscOut,
          'scrollback_len': 0,
          'scrollback_offset': 0,
          'process_alive': true,
          'rows_data': <Object?>[
            <Object?>[
              <String, Object?>{'text': 'Hello World Target', 'cols': 18},
            ],
            <Object?>[
              <String, Object?>{'text': 'Second Line Target', 'cols': 18},
            ],
          ],
        });
      }

      final TerminalFrbBindings? prev = TerminalFrbBindings.active;
      TerminalFrbBindings.active = TerminalFrbBindings(
        isInitialized: () => true,
        terminalOpen: ({required String kind}) async {
          if (kind.startsWith('{')) {
            openSpecs.add(jsonDecode(kind) as Map<String, Object?>);
          }
          return 'vt_opt_${openSpecs.length}';
        },
        terminalWrite: ({required String id, required String input}) async {
          writtenInputs.add(input);
          currentSeq++;
          return '';
        },
        terminalResize: ({
          required String id,
          required int cols,
          required int rows,
        }) async {},
        terminalStream: ({required String id, required BigInt sinceSeq}) async {
          if (BigInt.from(currentSeq) > sinceSeq) {
            return <String>[encodeFrame()];
          }
          return const <String>[];
        },
        terminalClose: ({required String id}) async {},
      );
      addTearDown(() => TerminalFrbBindings.active = prev);

      (String, int, int)? attachedRange;
      final GlobalKey<TerminalVt100ViewState> viewKey =
          GlobalKey<TerminalVt100ViewState>();

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 960,
                height: 680,
                child: UserTerminalPane(
                  sessionId: 'vt_opt',
                  cwd: '/workspace',
                  initialEngine: TerminalEngineKind.ptyHost,
                  initialLiveVt100: true,
                  vt100PollInterval: Duration.zero,
                  vt100ViewKey: viewKey,
                  onAttachLines: (String sid, int s, int e) {
                    attachedRange = (sid, s, e);
                  },
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // 1. Live `cwd` from `Vt100FrameSnapshot` updates header breadcrumb, and wide cursor is 2x glyph width!
      expect(find.textContaining('subdir_a'), findsOneWidget);
      final Size cursorSize = tester.getSize(
        find.byKey(const Key('terminal_vt100_cursor_vt_opt')),
      );
      final (double singleCellW, _) =
          Vt100GlyphMetrics.resolve(TerminalVt100View.fontSize);
      expect(cursorSize.width, closeTo(singleCellW * 2.0, 0.05));

      // 2. Duplicate OSC 52 copies with incrementing `clipboard_seq` copy identical payload both times!
      osc52Seq = 1;
      pendingOsc52 = 'same_secret_token';
      currentSeq++;
      await viewKey.currentState?.pollNow();
      await tester.pump();
      expect(lastClipboard, equals('same_secret_token'));

      lastClipboard = 'overwritten_by_user';
      osc52Seq = 2;
      pendingOsc52 = 'same_secret_token';
      currentSeq++;
      await viewKey.currentState?.pollNow();
      await tester.pump();
      expect(lastClipboard, equals('same_secret_token'));

      // 3. Mouse hover (`AnyMotion`) and drag (`ButtonMotion`) forward `"move"` and `"drag"`.
      final Offset origin = tester.getTopLeft(
        find.byKey(const Key('terminal_vt100_view_vt_opt')),
      );
      final TestGesture hoverGesture =
          await tester.createGesture(kind: PointerDeviceKind.mouse);
      await hoverGesture.addPointer(location: origin + const Offset(20, 30));
      await hoverGesture.moveTo(origin + const Offset(80, 50));
      await tester.pump();
      expect(
        writtenInputs.any((String s) => s.contains('"action":"move"')),
        isTrue,
      );

      final TestGesture dragGesture =
          await tester.startGesture(origin + const Offset(20, 30));
      await dragGesture.moveTo(origin + const Offset(110, 30));
      await dragGesture.up();
      await tester.pump();
      expect(
        writtenInputs.any((String s) => s.contains('"action":"drag"')),
        isTrue,
      );

      // 4. Switch `mouseMode = none` -> dragging selects text and `Copy` copies it to clipboard!
      mouseMode = Vt100MouseMode.none;
      currentSeq++;
      await viewKey.currentState?.pollNow();
      await tester.pump();

      final Offset row0TopLeft = tester.getTopLeft(
        find.byKey(const Key('terminal_vt100_row_vt_opt_0')),
      );
      final Offset row0Start = row0TopLeft + const Offset(2, 4);
      final Offset row0End = row0TopLeft + Offset(singleCellW * 4.5, 4);
      final TestGesture selGesture = await tester.startGesture(row0Start);
      await selGesture.moveTo(row0End);
      await selGesture.up();
      await tester.pump();

      expect(viewKey.currentState?.selectedText, equals('Hello'));
      await tester.tap(find.byKey(const Key('terminal_vt100_key_copy_vt_opt')));
      await tester.pump();
      expect(lastClipboard, equals('Hello'));

      // 5. Mobile `TextInputClient` IME: button attaches IME, typing sends raw text, empty delete sends Backspace, newline sends Enter!
      await tester.tap(
        find.byKey(const Key('terminal_vt100_ime_button_vt_opt')),
      );
      await tester.pump();
      viewKey.currentState?.updateEditingValue(
        const TextEditingValue(
          text: '\u200Bls -la',
          selection: TextSelection.collapsed(offset: 7),
        ),
      );
      await tester.pump();
      expect(writtenInputs, contains('ls -la'));

      viewKey.currentState?.updateEditingValue(TextEditingValue.empty);
      await tester.pump();
      expect(
        writtenInputs.any((String s) => s.contains('"kind":"backspace"')),
        isTrue,
      );
      viewKey.currentState?.performAction(TextInputAction.newline);
      await tester.pump();
      expect(
        writtenInputs.any((String s) => s.contains('"kind":"enter"')),
        isTrue,
      );

      // 6. Live VT100 Search (`matchCount == 2` for `'target'`), Attach 20 lines, Clear (`\x0c`), and Share-with-Agent sync!
      await tester.tap(
        find.byKey(const Key('terminal_search_toggle_vt_opt')),
      );
      await tester.pumpAndSettle();
      await tester.enterText(
        find.byKey(const Key('terminal_search_field_vt_opt')),
        'target',
      );
      await tester.pumpAndSettle();
      expect(find.textContaining('2'), findsWidgets);

      await tester.tap(
        find.byKey(const Key('attach_terminal_output_vt_opt')),
      );
      await tester.pump();
      expect(attachedRange, equals(('vt_opt', 1, 2)));

      await tester.tap(
        find.byKey(const Key('terminal_share_with_agent_vt_opt')),
      );
      await tester.pump();
      expect(
        writtenInputs.any(
          (String s) => s.contains('"op":"set_share"') && s.contains('false'),
        ),
        isTrue,
      );

      await tester.tap(
        find.byKey(const Key('terminal_clear_button_vt_opt')),
      );
      await tester.pump();
      expect(writtenInputs, contains('\x0c'));

      // 7. Toggle back to Command Blocks on `Full PTY` and submit `vim Cargo.toml` -> auto-switches to Live VT100!
      await tester.tap(
        find.byKey(const Key('terminal_vt100_toggle_vt_opt')),
      );
      await tester.pumpAndSettle();
      await tester.enterText(
        find.byKey(const Key('terminal_input_vt_opt')),
        'vim Cargo.toml',
      );
      await tester.tap(
        find.byKey(const Key('terminal_submit_button_vt_opt')),
      );
      await tester.pumpAndSettle();

      expect(
        find.byKey(const Key('terminal_vt100_view_vt_opt')),
        findsOneWidget,
      );
      expect(openSpecs.last['program'], equals('vim'));
      expect(openSpecs.last['args'], equals(<Object?>['Cargo.toml']));
    },
  );

  testWidgets(
    'Vt100FrameSnapshot.extractSelection and TerminalVt100RowLine preserve '
    'UTF-16 surrogate pairs (emoji), align 2-column CJK cells, and cache unchanged row subtrees',
    (WidgetTester tester) async {
      const Vt100FrameSnapshot snap = Vt100FrameSnapshot(
        seq: 1,
        cols: 40,
        rows: 4,
        cursorRow: 0,
        cursorCol: 0,
        cursorVisible: true,
        cursorShape: Vt100CursorShape.block,
        cursorBlink: false,
        alternateScreen: false,
        applicationCursor: false,
        applicationKeypad: false,
        bracketedPaste: false,
        mouseMode: Vt100MouseMode.none,
        sgrMouse: false,
        title: '',
        bellCount: 0,
        scrollbackLen: 0,
        scrollbackOffset: 0,
        processAlive: true,
        rowsData: <List<Vt100Span>>[
          <Vt100Span>[
            // 'A' (col 0), '中' (cols 1..2), '🚀' (cols 3..4), 'Z' (col 5)
            Vt100Span(text: 'A中🚀Z', cols: 6),
          ],
          <Vt100Span>[
            Vt100Span(text: 'unchanged_row_1', cols: 15),
          ],
        ],
      );

      // Selecting terminal columns 1..4 extracts `'中🚀'` intact without `\uFFFD` surrogate splitting!
      final String extracted = snap.extractSelection(
        const Vt100CellCoord(row: 0, col: 1),
        const Vt100CellCoord(row: 0, col: 4),
      );
      expect(extracted, equals('中🚀'));
      expect(extracted.contains('\uFFFD'), isFalse);

      // Render row 0 with both selection and search active over emoji + CJK, plus row 1 for subtree caching check.
      final ValueNotifier<List<Vt100Span>> row0Spans =
          ValueNotifier<List<Vt100Span>>(snap.rowsData[0]);
      addTearDown(row0Spans.dispose);
      const List<Vt100Span> staticRow1 = <Vt100Span>[
        Vt100Span(text: 'unchanged_row_1', cols: 15),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: ValueListenableBuilder<List<Vt100Span>>(
              valueListenable: row0Spans,
              builder: (BuildContext context, List<Vt100Span> r0, Widget? _) {
                return Column(
                  children: <Widget>[
                    TerminalVt100RowLine(
                      key: const ValueKey<int>(0),
                      sessionId: 'wide_t',
                      rowIndex: 0,
                      spans: r0,
                      scaledFont: 12.5,
                      cellHeight: 17.0,
                      selectionStartCol: 1,
                      selectionEndCol: 5,
                      normalizedSearchQuery: '🚀z',
                    ),
                    const TerminalVt100RowLine(
                      key: ValueKey<int>(1),
                      sessionId: 'wide_t',
                      rowIndex: 1,
                      spans: staticRow1,
                      scaledFont: 12.5,
                      cellHeight: 17.0,
                    ),
                  ],
                );
              },
            ),
          ),
        ),
      );
      await tester.pump();
      expect(tester.takeException(), isNull);

      final RichText rich0 = tester.widget<RichText>(
        find.byKey(const Key('terminal_vt100_row_wide_t_0')),
      );
      expect(rich0.text.toPlainText(), equals('A中🚀Z'));
      expect(rich0.text.toPlainText().contains('\uFFFD'), isFalse);

      final RichText rich1Before = tester.widget<RichText>(
        find.byKey(const Key('terminal_vt100_row_wide_t_1')),
      );

      // Mutate row 0 -> row 1 keeps the exact identical `RichText` widget instance!
      row0Spans.value = const <Vt100Span>[
        Vt100Span(text: 'A中🚀Z!', cols: 7),
      ];
      await tester.pump();

      final RichText rich1After = tester.widget<RichText>(
        find.byKey(const Key('terminal_vt100_row_wide_t_1')),
      );
      expect(identical(rich1Before, rich1After), isTrue);
    },
  );
}
