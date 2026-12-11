import 'dart:convert';

import 'package:ferrislm_app/src/core/markdown/flm_markdown_ast.dart';
import 'package:ferrislm_app/src/core/markdown/flm_markdown_view.dart';
import 'package:ferrislm_app/src/core/markdown/flm_streaming_markdown_controller.dart';
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge.dart'
    hide RustMarkdownFrbBindings, createDefaultRustMarkdownFrbBindings;
import 'package:ferrislm_app/src/core/markdown/rust_markdown_bridge_io.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

class _TestDeltaSessionState {
  String lastInput = '';
  int emittedCommitted = 0;
  bool hasEmitted = false;
}

class _RecordedDeltaCall {
  const _RecordedDeltaCall({
    required this.streamId,
    required this.reset,
    required this.committedTotal,
    required this.newCommittedCount,
    required this.tailCount,
  });

  final int streamId;
  final bool reset;
  final int committedTotal;
  final int newCommittedCount;
  final int tailCount;
}

class _TestIncrementalDeltaHarness {
  final Map<int, _TestDeltaSessionState> _sessions =
      <int, _TestDeltaSessionState>{};
  final List<_RecordedDeltaCall> calls = <_RecordedDeltaCall>[];
  final List<int> disposedStreamIds = <int>[];

  String advance(int streamId, String markdown) {
    final _TestDeltaSessionState state =
        _sessions.putIfAbsent(streamId, _TestDeltaSessionState.new);
    final String? fullJson = parseMarkdownAstJson(markdown);
    if (fullJson == null || fullJson.isEmpty) {
      throw StateError('Expected native parseMarkdownAstJson in test harness');
    }
    final Map<String, dynamic> decoded =
        jsonDecode(fullJson) as Map<String, dynamic>;
    final List<dynamic> allBlocks =
        decoded['blocks'] as List<dynamic>? ?? const <dynamic>[];

    final int nextCommittedTotal =
        allBlocks.length > 1 ? allBlocks.length - 1 : 0;
    final List<dynamic> committedSlice = allBlocks.sublist(
      0,
      nextCommittedTotal,
    );
    final List<dynamic> tailSlice = allBlocks.sublist(nextCommittedTotal);

    final bool monotonic = state.hasEmitted &&
        markdown.startsWith(state.lastInput) &&
        nextCommittedTotal >= state.emittedCommitted;

    final bool reset = !monotonic;
    final List<dynamic> newCommitted =
        reset ? committedSlice : committedSlice.sublist(state.emittedCommitted);

    state.hasEmitted = true;
    state.lastInput = markdown;
    state.emittedCommitted = nextCommittedTotal;

    calls.add(
      _RecordedDeltaCall(
        streamId: streamId,
        reset: reset,
        committedTotal: nextCommittedTotal,
        newCommittedCount: newCommitted.length,
        tailCount: tailSlice.length,
      ),
    );

    return jsonEncode(<String, Object?>{
      'reset': reset,
      'committed_total': nextCommittedTotal,
      'new_committed_blocks': newCommitted,
      'tail_blocks': tailSlice,
    });
  }

  bool dispose(int streamId) {
    disposedStreamIds.add(streamId);
    return _sessions.remove(streamId) != null;
  }
}

Widget _host(Widget child) => MaterialApp(home: Scaffold(body: child));

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    resetForTesting();
    RustMarkdownBridge.debugSimulateParserUnavailable = false;
    RustMarkdownBridge.clearCaches();
  });

  tearDown(() {
    resetForTesting();
    RustMarkdownBridge.debugSimulateParserUnavailable = false;
    RustMarkdownBridge.clearCaches();
  });

  group('FlmStreamingMarkdownDelta & Accumulator unit tests', () {
    test('fromJson decodes valid delta and rejects malformed payloads loudly',
        () {
      final FlmStreamingMarkdownDelta decoded =
          FlmStreamingMarkdownDelta.fromJson(<String, dynamic>{
        'reset': false,
        'committed_total': 2,
        'new_committed_blocks': <Object?>[
          <String, Object?>{
            'Paragraph': <String, Object?>{
              'inlines': <Object?>[
                <String, Object?>{'Text': 'Committed paragraph'},
              ],
            },
          },
        ],
        'tail_blocks': <Object?>[
          <String, Object?>{
            'Paragraph': <String, Object?>{
              'inlines': <Object?>[
                <String, Object?>{'Text': 'Tail token'},
              ],
            },
          },
        ],
      });

      expect(decoded.reset, isFalse);
      expect(decoded.committedTotal, equals(2));
      expect(decoded.newCommittedBlocks, hasLength(1));
      expect(decoded.tailBlocks, hasLength(1));

      expect(
        () => FlmStreamingMarkdownDelta.fromJson(
          <String, dynamic>{'reset': true},
        ),
        throwsA(isA<FormatException>()),
      );
      expect(
        () => FlmStreamingMarkdownDelta.fromJson(<String, dynamic>{
          'reset': true,
          'committed_total': -1,
          'new_committed_blocks': const <Object?>[],
          'tail_blocks': const <Object?>[],
        }),
        throwsA(isA<FormatException>()),
      );
    });

    test(
        'accumulator preserves committed object identity on incremental ticks and resets cleanly',
        () {
      final FlmStreamingMarkdownAccumulator acc =
          FlmStreamingMarkdownAccumulator();

      const FlmMdBlock b0 = FlmMdParagraphBlock(
        inlines: <FlmMdInline>[FlmMdTextInline('Block 0')],
      );
      const FlmMdBlock b1 = FlmMdParagraphBlock(
        inlines: <FlmMdInline>[FlmMdTextInline('Block 1')],
      );
      const FlmMdBlock tail1 = FlmMdParagraphBlock(
        inlines: <FlmMdInline>[FlmMdTextInline('Tail 1')],
      );
      const FlmMdBlock tail2 = FlmMdParagraphBlock(
        inlines: <FlmMdInline>[FlmMdTextInline('Tail 2')],
      );

      final FlmStreamingDeltaApplyStatus s0 = acc.applyDelta(
        const FlmStreamingMarkdownDelta(
          reset: true,
          committedTotal: 1,
          newCommittedBlocks: <FlmMdBlock>[b0],
          tailBlocks: <FlmMdBlock>[tail1],
        ),
      );
      expect(s0, equals(FlmStreamingDeltaApplyStatus.reset));
      expect(acc.committedLength, equals(1));
      expect(acc.totalBlockCount, equals(2));
      expect(identical(acc.blockAt(0), b0), isTrue);

      final FlmStreamingDeltaApplyStatus s1 = acc.applyDelta(
        const FlmStreamingMarkdownDelta(
          reset: false,
          committedTotal: 2,
          newCommittedBlocks: <FlmMdBlock>[b1],
          tailBlocks: <FlmMdBlock>[tail2],
        ),
      );
      expect(s1, equals(FlmStreamingDeltaApplyStatus.incremental));
      expect(acc.committedLength, equals(2));
      expect(acc.totalBlockCount, equals(3));
      expect(identical(acc.blockAt(0), b0), isTrue);
      expect(identical(acc.blockAt(1), b1), isTrue);
      expect(identical(acc.blockAt(2), tail2), isTrue);

      // Desynchronized committedTotal is detected explicitly.
      final FlmStreamingDeltaApplyStatus bad = acc.applyDelta(
        const FlmStreamingMarkdownDelta(
          reset: false,
          committedTotal: 99,
          newCommittedBlocks: <FlmMdBlock>[],
          tailBlocks: <FlmMdBlock>[tail2],
        ),
      );
      expect(bad, equals(FlmStreamingDeltaApplyStatus.desynchronized));

      // Reset delta replaces prior committed blocks cleanly.
      const FlmMdBlock replacement = FlmMdParagraphBlock(
        inlines: <FlmMdInline>[FlmMdTextInline('Rewound')],
      );
      final FlmStreamingDeltaApplyStatus resetStatus = acc.applyDelta(
        const FlmStreamingMarkdownDelta(
          reset: true,
          committedTotal: 0,
          newCommittedBlocks: <FlmMdBlock>[],
          tailBlocks: <FlmMdBlock>[replacement],
        ),
      );
      expect(resetStatus, equals(FlmStreamingDeltaApplyStatus.reset));
      expect(acc.committedLength, equals(0));
      expect(acc.totalBlockCount, equals(1));
      expect(identical(acc.blockAt(0), replacement), isTrue);
    });

    test('RustMarkdownBridge rejects error envelope from delta bridge', () {
      debugOverrideParseMarkdownStreamingDeltaJson =
          (int streamId, String markdown) => jsonEncode(<String, Object?>{
                'type': 'error',
                'request_id': 0,
                'error': 'simulated delta serialization failure',
              });

      final int handleId = RustMarkdownBridge.allocateStreamingHandle();
      expect(handleId, greaterThan(0));
      expect(
        () => RustMarkdownBridge.parseMarkdownStreamingDelta(
          handleId,
          'Hello world',
        ),
        throwsA(isA<FormatException>()),
      );
    });
  });

  group('FlmMarkdownDocumentView incremental delta widget tests', () {
    testWidgets(
        'streams monotonically without re-sending committed blocks, resets on rewind, and disposes on finish',
        (WidgetTester tester) async {
      final _TestIncrementalDeltaHarness harness =
          _TestIncrementalDeltaHarness();
      debugOverrideParseMarkdownStreamingDeltaJson = harness.advance;
      debugOverrideDisposeMarkdownStream = harness.dispose;

      final List<String> steps = <String>[
        '# Streaming Title\n\nFirst paragraph.',
        '# Streaming Title\n\nFirst paragraph.\n\nSecond paragraph.',
        '# Streaming Title\n\nFirst paragraph.\n\nSecond paragraph.\n\nThird paragraph.',
        '# Streaming Title\n\nFirst paragraph.\n\nSecond paragraph.\n\nThird paragraph.\n\nFourth tail.',
      ];

      await tester.pumpWidget(
        _host(
          FlmMarkdownDocumentView(
            markdown: steps[0],
            isStreaming: true,
            debounceDuration: Duration.zero,
          ),
        ),
      );

      final Finder viewFinder = find.byType(FlmMarkdownDocumentView);
      FlmMarkdownDocumentViewState state =
          tester.state<FlmMarkdownDocumentViewState>(viewFinder);
      final int? initialStreamId = state.activeStreamId;
      expect(initialStreamId, isNotNull);
      expect(state.usedIncrementalDelta, isTrue);
      expect(state.deltaResetCount, equals(1));
      expect(state.committedBlockCount, equals(1));

      for (int i = 1; i < steps.length; i++) {
        await tester.pumpWidget(
          _host(
            FlmMarkdownDocumentView(
              markdown: steps[i],
              isStreaming: true,
              debounceDuration: Duration.zero,
            ),
          ),
        );
        await tester.pump();
        state = tester.state<FlmMarkdownDocumentViewState>(viewFinder);
        expect(state.activeStreamId, equals(initialStreamId));
        expect(state.deltaResetCount, equals(1));
        expect(state.committedBlockCount, equals(i + 1));
      }

      // Every monotonic step after initial tick sent reset=false and only 1 new committed block.
      expect(harness.calls, hasLength(steps.length));
      expect(harness.calls.first.reset, isTrue);
      for (int i = 1; i < harness.calls.length; i++) {
        expect(harness.calls[i].reset, isFalse);
        expect(harness.calls[i].newCommittedCount, equals(1));
        expect(harness.calls[i].committedTotal, equals(i + 1));
      }
      expect(find.textContaining('Fourth tail.'), findsOneWidget);

      // Non-monotonic rewind while still streaming must emit reset=true and update UI cleanly.
      const String rewound = '# Rewound Heading\n\nReplaced body text.';
      await tester.pumpWidget(
        _host(
          const FlmMarkdownDocumentView(
            markdown: rewound,
            isStreaming: true,
            debounceDuration: Duration.zero,
          ),
        ),
      );
      await tester.pump();
      state = tester.state<FlmMarkdownDocumentViewState>(viewFinder);
      expect(state.deltaResetCount, equals(2));
      expect(harness.calls.last.reset, isTrue);
      expect(find.textContaining('Replaced body text.'), findsOneWidget);
      expect(find.textContaining('Fourth tail.'), findsNothing);

      // Finishing the message (isStreaming: false) must dispose the active stream handle.
      await tester.pumpWidget(
        _host(
          const FlmMarkdownDocumentView(
            markdown: rewound,
            isStreaming: false,
            debounceDuration: Duration.zero,
          ),
        ),
      );
      await tester.pumpAndSettle();
      state = tester.state<FlmMarkdownDocumentViewState>(viewFinder);
      expect(state.activeStreamId, isNull);
      expect(harness.disposedStreamIds, contains(initialStreamId));
      expect(find.textContaining('Replaced body text.'), findsOneWidget);
    });

    testWidgets('disposes active stream handle when widget unmounts mid-stream',
        (WidgetTester tester) async {
      final _TestIncrementalDeltaHarness harness =
          _TestIncrementalDeltaHarness();
      debugOverrideParseMarkdownStreamingDeltaJson = harness.advance;
      debugOverrideDisposeMarkdownStream = harness.dispose;

      await tester.pumpWidget(
        _host(
          const FlmMarkdownDocumentView(
            markdown: '# Unmount Test\n\nStreaming body...',
            isStreaming: true,
            debounceDuration: Duration.zero,
          ),
        ),
      );

      final FlmMarkdownDocumentViewState state =
          tester.state<FlmMarkdownDocumentViewState>(
        find.byType(FlmMarkdownDocumentView),
      );
      final int? activeId = state.activeStreamId;
      expect(activeId, isNotNull);

      await tester.pumpWidget(_host(const SizedBox.shrink()));
      await tester.pumpAndSettle();

      expect(harness.disposedStreamIds, contains(activeId));
    });

    testWidgets(
        'falls back cleanly to full-snapshot parseMarkdownStreaming when delta bridge is absent',
        (WidgetTester tester) async {
      int fullStreamingCalls = 0;
      debugOverrideParseMarkdownStreamingAstJson = (String markdown) {
        fullStreamingCalls++;
        final String? json = parseMarkdownAstJson(markdown);
        if (json == null) {
          throw StateError('Expected native parseMarkdownAstJson');
        }
        return json;
      };

      await tester.pumpWidget(
        _host(
          const FlmMarkdownDocumentView(
            markdown: '# Legacy Path\n\nFallback paragraph.',
            isStreaming: true,
            debounceDuration: Duration.zero,
          ),
        ),
      );

      final FlmMarkdownDocumentViewState state =
          tester.state<FlmMarkdownDocumentViewState>(
        find.byType(FlmMarkdownDocumentView),
      );
      expect(state.usedIncrementalDelta, isFalse);
      expect(fullStreamingCalls, greaterThanOrEqualTo(1));
      expect(find.textContaining('Fallback paragraph.'), findsOneWidget);
    });
  });
}
