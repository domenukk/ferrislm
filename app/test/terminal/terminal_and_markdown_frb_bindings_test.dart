import 'dart:convert';

import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart'
    hide RustMarkdownFrbBindings;
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge_io.dart';
import 'package:ferrislm_app/src/core/services/frb_backend_service.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart' as frb_dto;
import 'package:ferrislm_app/src/rust/api/markdown.dart' as frb_markdown;
import 'package:ferrislm_app/src/rust/api/terminal.dart' as frb_terminal;
import 'package:ferrislm_app/src/rust/api/workspace.dart' as frb_workspace;
import 'package:ferrislm_app/src/rust/frb_generated.dart'
    hide TerminalEngineKind;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

class _TerminalAndMarkdownMockRustLibApi implements RustLibApi {
  final List<String> renderedMarkdownInputs = <String>[];
  final List<String> highlightedLanguages = <String>[];
  final List<String> openedPtyKinds = <String>[];
  final List<String?> openedPtyCwds = <String?>[];
  final List<String> writtenPtyInputs = <String>[];
  final List<String> closedPtyIds = <String>[];

  @override
  frb_markdown.MdDocumentDto crateApiMarkdownRenderMarkdown({
    required String text,
  }) {
    renderedMarkdownInputs.add(text);
    return frb_markdown.MdDocumentDto(
      blocks: <frb_markdown.MdBlockDto>[
        frb_markdown.MdBlockDto.heading(
          level: frb_markdown.MdHeadingLevelDto.h2,
          inlines: <frb_markdown.MdInlineDto>[
            frb_markdown.MdInlineDto.text(text: 'FFI Heading: ${text.trim()}'),
          ],
        ),
      ],
    );
  }

  @override
  List<frb_markdown.HighlightedLineDto> crateApiMarkdownRenderHighlightedCode({
    required String language,
    required String code,
  }) {
    highlightedLanguages.add(language);
    return <frb_markdown.HighlightedLineDto>[
      frb_markdown.HighlightedLineDto(
        spans: <frb_markdown.HighlightSpanDto>[
          const frb_markdown.HighlightSpanDto(
            kind: frb_markdown.TokenKindDto.keyword,
            text: 'fn',
          ),
          frb_markdown.HighlightSpanDto(
            kind: frb_markdown.TokenKindDto.plain,
            text: ' $code',
          ),
        ],
      ),
    ];
  }

  @override
  Future<String> crateApiTerminalTerminalOpen({required String kind}) async {
    openedPtyKinds.add(kind);
    return 'pty-session-ffi-1';
  }

  @override
  Future<void> crateApiTerminalTerminalResize({
    required String id,
    required int cols,
    required int rows,
  }) async {}

  @override
  Future<String> crateApiTerminalTerminalWrite({
    required String id,
    required String input,
  }) async {
    writtenPtyInputs.add('$id:$input');
    return 'pty-ack:$input';
  }

  @override
  Future<List<String>> crateApiTerminalTerminalStream({
    required String id,
    required BigInt sinceSeq,
  }) async {
    return <String>['stream-line-from-$id@${sinceSeq.toInt()}'];
  }

  @override
  Future<String> crateApiTerminalTerminalOpenWithOptions({
    required String kind,
    String? cwd,
    int? cols,
    int? rows,
  }) async {
    openedPtyKinds.add(kind);
    openedPtyCwds.add(cwd);
    return 'pty-session-ffi-1';
  }

  @override
  frb_terminal.TerminalCompletionResultDto
      crateApiTerminalTerminalCompleteSessionInput({
    String? id,
    required String engineId,
    required String line,
    required BigInt cursorBytePos,
  }) =>
          frb_terminal.TerminalCompletionResultDto(
            replaceStart: BigInt.zero,
            replaceEnd: cursorBytePos,
            commonPrefix: 'sha256sum',
            candidates: const <frb_terminal.TerminalCompletionItemDto>[
              frb_terminal.TerminalCompletionItemDto(
                insertText: 'sha256sum',
                displayLabel: 'sha256sum',
                kind: frb_terminal.TerminalCompletionKindDto.applet,
                kindBadge: 'applet',
                detail: 'Compute SHA-256 digests',
              ),
            ],
          );

  @override
  List<frb_terminal.TerminalHighlightSpanDto>
      crateApiTerminalHighlightTerminalInput({
    required String engineId,
    required String line,
  }) =>
          const <frb_terminal.TerminalHighlightSpanDto>[];

  @override
  Future<void> crateApiTerminalTerminalClose({required String id}) async {
    closedPtyIds.add(id);
  }

  void reset() {
    renderedMarkdownInputs.clear();
    highlightedLanguages.clear();
    openedPtyKinds.clear();
    openedPtyCwds.clear();
    writtenPtyInputs.clear();
    closedPtyIds.clear();
  }

  @override
  Future<void> crateApiAppConfigureBackend({
    required frb_dto.FfiBackendConfig config,
  }) =>
      Future<void>.value();

  @override
  Future<List<frb_workspace.WorkspaceRoot>> crateApiWorkspaceWorkspaceRoots() =>
      Future<List<frb_workspace.WorkspaceRoot>>.value(
        const <frb_workspace.WorkspaceRoot>[],
      );

  @override
  dynamic noSuchMethod(Invocation invocation) => null;
}

void main() {
  final _TerminalAndMarkdownMockRustLibApi mockApi =
      _TerminalAndMarkdownMockRustLibApi();

  setUpAll(() {
    RustLib.initMock(api: mockApi);
  });

  setUp(() {
    mockApi.reset();
  });

  tearDown(() {
    RustMarkdownFrbBindings.active = null;
    RustMarkdownBridge.clearCaches();
    TerminalFrbBindings.active = null;
    FrbBackendFfiBindings.active = null;
  });

  group('L139.A.3 — Native Markdown & Terminal FRB Bindings Initialization',
      () {
    test(
      'FrbBackendService.initializeDefaultFrbBindings wires RustMarkdownFrbBindings.active and RustMarkdownBridge on dart.library.io',
      () {
        FrbBackendService.initializeDefaultFrbBindings();
        expect(RustMarkdownFrbBindings.active, isNotNull);
        expect(TerminalFrbBindings.active, isNotNull);

        // 1. RustMarkdownBridge.parse routes through rust_markdown_bridge_io -> RustMarkdownFrbBindings.active
        final FlmMdDocument doc = RustMarkdownBridge.parse('# Hello FFI');
        expect(mockApi.renderedMarkdownInputs, contains('# Hello FFI'));
        expect(doc.blocks, hasLength(1));
        expect(doc.blocks.first, isA<FlmMdHeadingBlock>());
        final FlmMdHeadingBlock heading = doc.blocks.first as FlmMdHeadingBlock;
        expect(heading.level, equals(2));
        expect(
          (heading.inlines.first as FlmMdTextInline).text,
          contains('FFI Heading: # Hello FFI'),
        );

        // 2. RustMarkdownBridge.parseStreaming heals unclosed code fences before invoking FFI
        final FlmMdDocument streamDoc = RustMarkdownBridge.parseStreaming(
          '```rust\nfn main() {',
        );
        expect(streamDoc.blocks, isNotEmpty);
        expect(
          mockApi.renderedMarkdownInputs.last,
          equals('```rust\nfn main() {\n```'),
        );

        // 3. RustMarkdownBridge.highlightFile routes through RustMarkdownFrbBindings.active
        final List<FlmHighlightedLine> lines = RustMarkdownBridge.highlightFile(
          'rust',
          'main()',
        );
        expect(mockApi.highlightedLanguages, contains('rust'));
        expect(lines, hasLength(1));
        expect(lines.first.spans.first.kind, equals(FlmTokenKind.keyword));
        expect(lines.first.spans.first.text, equals('fn'));

        // 4. RustMarkdownBridge.extractReaderMarkdown routes through RustMarkdownFrbBindings.active
        final FlmExtractedWebDocument extracted =
            RustMarkdownBridge.extractReaderMarkdown(
          'https://docs.rs/flm',
          '<html><head><title>FLM Docs</title></head><body><p>Fast inference.</p></body></html>',
        );
        expect(extracted.title, equals('FLM Docs'));
        expect(extracted.markdown, contains('Fast inference.'));
      },
    );

    test(
      'TerminalFrbBindings.active initialized by FrbBackendService routes PTY open, write, resize, stream, close, and completeInput',
      () async {
        FrbBackendService.initializeDefaultFrbBindings();

        expect(TerminalWorkspaceCommandRunner.isRustPtyInitialized, isTrue);

        final String? sid =
            await TerminalWorkspaceCommandRunner.openRustPtySession(
          kind: 'bash',
          cwd: '/workspace/crates',
        );
        expect(sid, equals('pty-session-ffi-1'));
        expect(mockApi.openedPtyKinds, contains('bash'));
        expect(mockApi.openedPtyCwds, contains('/workspace/crates'));
        expect(mockApi.writtenPtyInputs, isEmpty);

        final String ack = await TerminalFrbBindings.active!.terminalWrite(
          id: sid!,
          input: 'cargo test\n',
        );
        expect(ack, equals('pty-ack:cargo test\n'));

        final List<String> chunks =
            await TerminalWorkspaceCommandRunner.streamRustPtyOutput(
          sid,
          sinceSeq: BigInt.from(3),
        );
        expect(
            chunks, equals(<String>['stream-line-from-pty-session-ffi-1@3']));

        await TerminalWorkspaceCommandRunner.closeRustPtySession(sid);
        expect(mockApi.closedPtyIds, contains('pty-session-ffi-1'));

        // Verify completeInput on default bindings
        final List<String>? shCompletions =
            TerminalWorkspaceCommandRunner.completeInput(
          engineId: 'sh',
          line: 'sha256',
          cursorBytePos: utf8.encode('sha256').length,
        );
        expect(shCompletions, isNotNull);
        expect(shCompletions, contains('sha256sum'));
      },
    );

    testWidgets(
      'UserTerminalPane Tab-autocomplete invokes TerminalFrbBindings.active.completeInput when initialized',
      (WidgetTester tester) async {
        final List<String> recordedCompletionCalls = <String>[];
        TerminalFrbBindings.active = createDefaultTerminalFrbBindings(
          completeInput: ({
            required String engineId,
            required String line,
            required int cursorBytePos,
          }) {
            recordedCompletionCalls.add('$engineId|$line|$cursorBytePos');
            return const <String>['jj status --no-pager'];
          },
        );

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: SizedBox(
                  width: 900,
                  height: 700,
                  child: UserTerminalPane(
                    sessionId: 'l139_tab',
                    cwd: '/workspace',
                    initialEngine: TerminalEngineKind.flmBox,
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder inputFinder = find.byKey(
          const Key('terminal_input_l139_tab'),
        );
        await tester.enterText(inputFinder, 'jj st');
        await tester.pump();

        expect(recordedCompletionCalls, isNotEmpty);
        expect(recordedCompletionCalls.last, equals('flm_box|jj st|5'));

        // Press Tab key button to accept the FFI completion suggestion
        await tester.tap(find.byKey(const Key('terminal_tab_key_l139_tab')));
        await tester.pump();

        final TextField tf = tester.widget<TextField>(inputFinder);
        expect(tf.controller?.text, equals('jj status --no-pager'));

        // Also test hardware Tab key press
        await tester.enterText(inputFinder, 'jj s');
        await tester.pump();
        await tester.sendKeyEvent(LogicalKeyboardKey.tab);
        await tester.pump();
        expect(tf.controller?.text, equals('jj status --no-pager'));
      },
    );
  });
}
