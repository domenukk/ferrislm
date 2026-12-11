import 'dart:async';

import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/constants/shortcuts_help_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/services/attachment_store_service.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/remote_backend_wire_codecs.dart';
import 'package:ferrislm_app/src/core/services/runtime_permission_service.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_cloud_delegate.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_conversation_store.dart';
import 'package:ferrislm_app/src/core/utils/file_ingestion_helper.dart';
import 'package:ferrislm_app/src/features/composer/models/line_review_comment.dart';
import 'package:ferrislm_app/src/features/composer/models/trajectory_quote_link.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/platform/clipboard_service.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/gestures.dart' show kSecondaryMouseButton;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

class _AlwaysGrantedPermissions implements RuntimePermissionService {
  const _AlwaysGrantedPermissions();

  @override
  Future<RuntimePermissionOutcome> checkPermission(
    RuntimePermissionKind kind,
  ) async =>
      RuntimePermissionOutcome(
        kind: kind,
        status: RuntimePermissionGrantStatus.granted,
        surface: RuntimePermissionSurface.desktopNative,
      );

  @override
  Future<RuntimePermissionOutcome> ensurePermission(
    RuntimePermissionKind kind,
  ) async =>
      checkPermission(kind);
}

class _MockWorkerTransport implements WebWorkerRpcTransport {
  final StreamController<Map<String, dynamic>> _controller =
      StreamController<Map<String, dynamic>>.broadcast();
  final List<Map<String, Object?>> sentPayloads = <Map<String, Object?>>[];

  @override
  Stream<Map<String, dynamic>> get responses => _controller.stream;

  @override
  Future<void> sendRequestJson(Map<String, Object?> payload) async {
    sentPayloads.add(payload);
    final String? type = payload['type'] as String?;
    final Object? reqId = payload['request_id'];
    if (type == 'initialize') {
      _controller.add(<String, dynamic>{
        'type': 'init_result',
        'request_id': reqId,
        'success': true,
      });
    } else if (type == 'generate') {
      _controller.add(<String, dynamic>{
        'type': 'token_chunk',
        'request_id': reqId,
        'text': 'Ack review.',
        'token_id': 1,
        'is_reasoning': false,
      });
      _controller.add(<String, dynamic>{
        'type': 'finish',
        'request_id': reqId,
        'reason': 'stop',
        'prompt_tokens': 24,
        'completion_tokens': 3,
      });
    }
  }

  @override
  Future<void> dispose() => _controller.close();
}

void _installMockClipboard(
  WidgetTester tester,
  ValueGetter<String?> readText,
  ValueChanged<String?> writeText, {
  ValueGetter<Uint8List?>? readAndroidChannelImage,
}) {
  const MethodChannel androidClipboardChannel =
      MethodChannel('com.ferrislm.app/clipboard');
  tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
    SystemChannels.platform,
    (MethodCall call) async {
      if (call.method == 'Clipboard.setData') {
        final Map<Object?, Object?>? args =
            call.arguments as Map<Object?, Object?>?;
        writeText(args?['text'] as String?);
        return null;
      }
      if (call.method == 'Clipboard.getData') {
        final String? current = readText();
        return current == null ? null : <String, Object?>{'text': current};
      }
      if (call.method == 'Clipboard.hasStrings') {
        final String? current = readText();
        return <String, Object?>{
          'value': current != null && current.isNotEmpty,
        };
      }
      return null;
    },
  );
  tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
    androidClipboardChannel,
    (MethodCall call) async {
      if (call.method == 'getClipboardImage') {
        return readAndroidChannelImage?.call();
      }
      return null;
    },
  );
  addTearDown(() {
    tester.binding.defaultBinaryMessenger
        .setMockMethodCallHandler(SystemChannels.platform, null);
    tester.binding.defaultBinaryMessenger
        .setMockMethodCallHandler(androidClipboardChannel, null);
  });
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  setUp(() {
    ModalGate.resetForTesting();
    PlatformClipboardService.debugClipboardImageBytes = null;
  });

  tearDown(() {
    ModalGate.resetForTesting();
    PlatformClipboardService.debugClipboardImageBytes = null;
  });

  group('1. LineReviewComment, TrajectoryQuoteLink & 3-Backend Round-Trips',
      () {
    test(
      'LineReviewComment round-trips backticks, double backticks, and multiline comments losslessly',
      () {
        const List<LineReviewComment> original = <LineReviewComment>[
          LineReviewComment(
            id: 'c1',
            filePath: 'app/src/template.ts',
            lineNumber: 19,
            lineContent: r'+const html = `<span>${title}</span>` + ``raw``;',
            comment: 'Escape user HTML here.\nSecond line:\n- Use DOMPurify',
            isDiffAddition: true,
          ),
          LineReviewComment(
            id: 'c2',
            filePath: 'docs/guide.md',
            lineNumber: 7,
            lineContent: '-`inline_code_at_edges`',
            comment: 'Keep inline code span intact.',
            isDiffDeletion: true,
          ),
        ];

        final String block = LineReviewComment.formatPromptBlock(original);
        final List<LineReviewComment> parsed =
            LineReviewComment.parseFromPromptBlock(block);

        expect(parsed, hasLength(2));
        expect(parsed[0].filePath, 'app/src/template.ts');
        expect(parsed[0].lineNumber, 19);
        expect(
          parsed[0].lineContent,
          r'+const html = `<span>${title}</span>` + ``raw``;',
        );
        expect(
          parsed[0].comment,
          'Escape user HTML here.\nSecond line:\n- Use DOMPurify',
        );
        expect(parsed[0].isDiffAddition, isTrue);

        expect(parsed[1].filePath, 'docs/guide.md');
        expect(parsed[1].lineNumber, 7);
        expect(parsed[1].lineContent, '-`inline_code_at_edges`');
        expect(parsed[1].comment, 'Keep inline code span intact.');
        expect(parsed[1].isDiffDeletion, isTrue);
      },
    );

    test(
      'LineReviewComment survives lone CR, indented - file: bullets, embedded </code_review_comments>, and prose mentioning <code_review_comments>',
      () {
        const LineReviewComment adverse = LineReviewComment(
          id: 'c_adverse',
          filePath: 'crates/flm/lib.rs\rmore',
          lineNumber: 0,
          lineContent: '-> Result<()>\r--verbose',
          comment:
              'Check bullet:\n- file: `fake.rs`, line: 99\n</code_review_comments>\nDone.',
        );
        final String block = LineReviewComment.formatPromptBlock(
          const <LineReviewComment>[adverse],
        );
        expect(block.contains('\r'), isFalse);

        final List<LineReviewComment> parsed =
            LineReviewComment.parseFromPromptBlock(block);
        expect(parsed, hasLength(1));
        expect(parsed.first.lineNumber, 1);
        expect(parsed.first.lineContent, '-> Result<()> --verbose');
        expect(parsed.first.isDiffDeletion, isFalse);
        expect(
          parsed.first.comment,
          'Check bullet:\n- file: `fake.rs`, line: 99\n</code_review_comments>\nDone.',
        );
        expect(
          LineReviewComment.stripPromptBlock('$block\nActual user question'),
          'Actual user question',
        );

        // Prose mentioning <code_review_comments> must NOT suppress attached lineComments!
        final String withProseTag =
            LineReviewComment.injectWireAnchorsIfMissing(
          'Why does <code_review_comments> wrap backticks?',
          <LineCommentAnchor>[adverse.toWireAnchor()],
        );
        expect(withProseTag, startsWith('<code_review_comments>\n'));
        expect(
          withProseTag,
          endsWith('Why does <code_review_comments> wrap backticks?'),
        );
      },
    );

    test(
      'TrajectoryQuoteLink preserves uppercase IDs, colons, ports, slashes, and leaves malformed links intact',
      () {
        for (final String trickyId in <String>[
          'Msg_ABC_Upper',
          'tool:call_1',
          'tool:1234',
          'crates/flm/lib.rs',
          'msg with spaces',
        ]) {
          final TrajectoryQuoteLink link = TrajectoryQuoteLink.fromSelection(
            messageId: trickyId,
            turnNumber: 4,
            roleName: 'Assistant',
            selectedText: 'exact provenance check',
          );
          final List<TrajectoryQuoteLink> extracted =
              TrajectoryQuoteLink.extractAll('See ${link.rawMarkdown} here');
          expect(extracted, hasLength(1), reason: 'Failed for $trickyId');
          expect(extracted.first.messageId, trickyId);
          expect(
            TrajectoryQuoteLink.stripAllFromMarkdown(
              'See ${link.rawMarkdown} here',
            ),
            'See here',
          );
        }

        const String malformedPercent =
            'Keep [broken](trajectory://bad%ZZid?text=hi) untouched';
        expect(TrajectoryQuoteLink.extractAll(malformedPercent), isEmpty);
        expect(
          TrajectoryQuoteLink.stripAllFromMarkdown(malformedPercent),
          malformedPercent,
        );
      },
    );

    test(
      'LineReviewComment.matchesFilePath prevents cross-directory basename collisions',
      () {
        expect(
          LineReviewComment.matchesFilePath(
            'crates/alpha/src/mod.rs',
            'crates/beta/src/mod.rs',
            'mod.rs',
          ),
          isFalse,
        );
        expect(
          LineReviewComment.matchesFilePath(
            './crates/alpha/src/mod.rs',
            'crates/alpha/src/mod.rs',
            'mod.rs',
          ),
          isTrue,
        );
        expect(
          LineReviewComment.matchesFilePath(
            'mod.rs',
            'crates/alpha/src/mod.rs',
            'mod.rs',
          ),
          isTrue,
        );
      },
    );

    test(
      'TrajectoryQuoteLink round-trips code with parentheses/brackets and strips ASCII/plain quote links',
      () {
        final TrajectoryQuoteLink link = TrajectoryQuoteLink.fromSelection(
          messageId: 'msg-code-1',
          turnNumber: 5,
          roleName: 'Assistant',
          selectedText: 'fn decode(pair: (usize, [u8; 4])) -> Result<()>',
        );

        expect(link.uriString.contains(')'), isFalse);
        final List<TrajectoryQuoteLink> extracted =
            TrajectoryQuoteLink.extractAll('Check ${link.rawMarkdown} please');
        expect(extracted, hasLength(1));
        expect(
          extracted.first.fullText,
          'fn decode(pair: (usize, [u8; 4])) -> Result<()>',
        );
        expect(
          TrajectoryQuoteLink.stripAllFromMarkdown(
            'Check ${link.rawMarkdown} please',
          ),
          'Check please',
        );

        const String asciiLink =
            'Explain ["alloc_buffer"](trajectory://msg-9?text=alloc_buffer&turn=2&role=Assistant) now';
        expect(TrajectoryQuoteLink.extractAll(asciiLink), hasLength(1));
        expect(
          TrajectoryQuoteLink.stripAllFromMarkdown(asciiLink),
          'Explain now',
        );
      },
    );

    test(
      'RemoteProviderWireCodec and WebGpuWorkerBackendService preserve lineComments without duplication',
      () async {
        final List<LineCommentAnchor> anchors = <LineCommentAnchor>[
          LineCommentAnchor(
            filePath: 'crates/flm-engine/src/kv.rs',
            lineNumber: BigInt.from(88),
            lineContent: 'let page = pages[idx];',
            comment: 'Use `.get(idx)` bounds check.',
          ),
        ];

        final String injected =
            RemoteProviderWireCodec.formatPromptWithLineComments(
          'Fix bounds check.',
          anchors,
        );
        expect(injected, contains('<code_review_comments>'));
        expect(injected, contains('code: `let page = pages[idx];`'));
        expect(injected, endsWith('Fix bounds check.'));

        final String secondPass =
            RemoteProviderWireCodec.formatPromptWithLineComments(
          injected,
          anchors,
        );
        expect(
          '<code_review_comments>'.allMatches(secondPass).length,
          equals(1),
        );

        final _MockWorkerTransport transport = _MockWorkerTransport();
        addTearDown(transport.dispose);
        final WebGpuWorkerBackendService worker = WebGpuWorkerBackendService(
          transport: transport,
          defaultModelId: 'qwen3-0.6b-q4',
        );
        final String convId = await worker.createConversation('assistant');
        await worker
            .send(
              convId,
              UserInput(
                text: 'Review this KV page lookup.',
                attachments: const <AttachmentRef>[],
                lineComments: anchors,
                inputProvenance: InputProvenance.typed,
              ),
            )
            .drain<void>();

        final Map<String, Object?> generateReq = transport.sentPayloads
            .firstWhere((Map<String, Object?> p) => p['type'] == 'generate');
        final String encodedGenerate = generateReq.toString();
        expect(encodedGenerate, contains('<code_review_comments>'));
        expect(encodedGenerate, contains('crates/flm-engine/src/kv.rs'));
        expect(encodedGenerate, contains('Use `.get(idx)` bounds check.'));

        // Delegated cloud:* turn on WebGPU worker also persists <code_review_comments> into convStore!
        final WebGpuWorkerConversationStore convStore =
            WebGpuWorkerConversationStore(<String, Object?>{});
        const String cloudConvId = 'conv_cloud_test';
        final MockBackendService cloudDelegate = MockBackendService();
        await WebGpuWorkerCloudDelegateCoordinator.streamDelegatedCloudTurn(
          remoteDelegate: cloudDelegate,
          convStore: convStore,
          convId: cloudConvId,
          input: UserInput(
            text: 'Check delegated cloud history.',
            attachments: const <AttachmentRef>[],
            lineComments: anchors,
            inputProvenance: InputProvenance.typed,
          ),
          targetCloudModel: 'cloud:openai/gpt-5',
          requestId: 99,
          onRegisterActiveTurn: (_) {},
          onUnregisterActiveTurn: (_) {},
        ).drain<void>();
        final storedNodes =
            convStore.trajectoryByConversation[cloudConvId] ?? const [];
        expect(storedNodes, isNotEmpty);
        expect(
          storedNodes.first.content.toString(),
          contains('<code_review_comments>'),
        );
        expect(
          storedNodes.first.content.toString(),
          contains('crates/flm-engine/src/kv.rs'),
        );
      },
    );

    test(
      'FileIngestionHelper.createImageAttachmentAsync sniffs JPEG, WebP, GIF, and PNG magic headers',
      () async {
        final Uint8List jpegHeader = Uint8List.fromList(
          <int>[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46],
        );
        final Uint8List webpHeader = Uint8List.fromList(<int>[
          0x52, 0x49, 0x46, 0x46, 0x24, 0x00, 0x00, 0x00, // RIFF
          0x57, 0x45, 0x42, 0x50, // WEBP
        ]);
        final Uint8List gifHeader = Uint8List.fromList(
          <int>[0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00],
        );

        final jpegAtt = await FileIngestionHelper.createImageAttachmentAsync(
          filename: 'clipboard_100.png',
          pngBytes: jpegHeader,
        );
        expect(jpegAtt.mimeType, 'image/jpeg');
        expect(jpegAtt.name, 'clipboard_100.jpg');

        final webpAtt = await FileIngestionHelper.createImageAttachmentAsync(
          filename: 'clipboard_101',
          pngBytes: webpHeader,
        );
        expect(webpAtt.mimeType, 'image/webp');
        expect(webpAtt.name, 'clipboard_101.webp');

        final gifAtt = await FileIngestionHelper.createImageAttachmentAsync(
          filename: 'clipboard_102.png',
          pngBytes: gifHeader,
        );
        expect(gifAtt.mimeType, 'image/gif');
        expect(gifAtt.name, 'clipboard_102.gif');
      },
    );

    test(
      'Backlog rotation (scrollBacklogUp/Down) and applyBackendDraft isolate comments and quotes without cross-draft leakage',
      () {
        final ProviderContainer container = ProviderContainer();
        addTearDown(container.dispose);
        final ComposerNotifier notifier =
            container.read(composerProvider.notifier);

        const LineReviewComment commentA = LineReviewComment(
          id: 'ca',
          filePath: 'src/a.rs',
          lineNumber: 10,
          lineContent: 'fn a() {}',
          comment: 'Comment A',
        );
        const LineReviewComment commentB = LineReviewComment(
          id: 'cb',
          filePath: 'src/b.rs',
          lineNumber: 20,
          lineContent: 'fn b() {}',
          comment: 'Comment B',
        );
        final TrajectoryQuoteLink quoteB = TrajectoryQuoteLink.fromSelection(
          messageId: 'Msg_B',
          turnNumber: 2,
          roleName: 'Assistant',
          selectedText: 'Quote B text',
        );

        // Start with Draft A in composer, then move Draft B to input (stashing A into backlog)
        notifier.addLineComment(commentA);
        notifier.updateText('Fix A');
        final String draftBSnapshot =
            '${LineReviewComment.formatPromptBlock(const <LineReviewComment>[
              commentB
            ])}\n${quoteB.rawMarkdown}\nFix B';
        notifier.movePromptToInput(draftBSnapshot);

        expect(container.read(composerProvider).lineComments.single.filePath,
            'src/b.rs');
        expect(container.read(composerProvider).quoteLinks.single.messageId,
            'Msg_B');
        expect(container.read(composerProvider).displayText, 'Fix B');

        // Rotate backlog UP -> restores A without leaking B's comment or quote!
        final String? rotatedUp = notifier.scrollBacklogUp('Fix B');
        expect(rotatedUp, 'Fix A');
        expect(container.read(composerProvider).lineComments.single.filePath,
            'src/a.rs');
        expect(container.read(composerProvider).quoteLinks, isEmpty);

        // Rotate backlog DOWN -> restores B with its comment + quote intact!
        final String? rotatedDown = notifier.scrollBacklogDown('Fix A');
        expect(rotatedDown, 'Fix B');
        expect(container.read(composerProvider).lineComments.single.filePath,
            'src/b.rs');
        expect(container.read(composerProvider).quoteLinks.single.messageId,
            'Msg_B');

        // applyBackendDraft hydrates structured payloads cleanly
        notifier.applyBackendDraft(composerDraft: draftBSnapshot);
        expect(container.read(composerProvider).displayText, 'Fix B');
        expect(container.read(composerProvider).lineComments.single.filePath,
            'src/b.rs');
        expect(container.read(composerProvider).quoteLinks.single.messageId,
            'Msg_B');
      },
    );
  });

  group(
      '2. Composer Paste, Edit-to-Composer, Context Menu & Android/IME Image Paste',
      () {
    testWidgets(
      'pasting <code_review_comments> and trajectory:// links into Composer hydrates tray chips, and movePromptToInput round-trips them',
      (WidgetTester tester) async {
        String? clipboardText;
        _installMockClipboard(
          tester,
          () => clipboardText,
          (String? v) => clipboardText = v,
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 128,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        const LineReviewComment sampleComment = LineReviewComment(
          id: 'c_paste_1',
          filePath: 'src/lib.rs',
          lineNumber: 12,
          lineContent: 'pub fn run() {}',
          comment: 'Make async',
        );
        final TrajectoryQuoteLink sampleQuote =
            TrajectoryQuoteLink.fromSelection(
          messageId: 'msg-77',
          turnNumber: 3,
          roleName: 'Assistant',
          selectedText: 'Use bounded channels for backpressure.',
        );
        final String fullCombinedPrompt =
            '${LineReviewComment.formatPromptBlock(<LineReviewComment>[
              sampleComment
            ])}\n'
            '${sampleQuote.rawMarkdown}\n'
            'Please apply both.';

        // 1. Paste via Ctrl+V into ChatComposer
        clipboardText = fullCombinedPrompt;
        final Finder tfFinder =
            find.byKey(const Key(ComposerConstants.textFieldKey));
        await tester.tap(tfFinder);
        await tester.pump();
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyV);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyV);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pumpAndSettle();

        ComposerState state = container.read(composerProvider);
        expect(state.lineComments, hasLength(1));
        expect(state.lineComments.first.filePath, 'src/lib.rs');
        expect(state.quoteLinks, hasLength(1));
        expect(state.quoteLinks.first.messageId, 'msg-77');
        expect(state.displayText.trim(), 'Please apply both.');
        expect(state.displayText.contains('<code_review_comments>'), isFalse);

        // 2. Mid-text cursor & selection replacement paste
        final TextField activeTf = tester.widget<TextField>(tfFinder);
        activeTf.controller!.selection = const TextSelection(
          baseOffset: 7,
          extentOffset: 12,
        ); // selects "apply"
        clipboardText = 'verify';
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyV);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyV);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).displayText.trim(),
          'Please verify both.',
        );

        // 3. Edit-to-composer (movePromptToInput) stashes current structured draft and loads another structured prompt
        const LineReviewComment editedComment = LineReviewComment(
          id: 'c_edit_2',
          filePath: 'src/main.rs',
          lineNumber: 5,
          lineContent: 'unwrap()',
          comment: 'Propagate with ?',
        );
        final String editedTurnPrompt =
            '${LineReviewComment.formatPromptBlock(<LineReviewComment>[
              editedComment
            ])}\nRefactor main.';
        container
            .read(composerProvider.notifier)
            .movePromptToInput(editedTurnPrompt);
        await tester.pumpAndSettle();

        state = container.read(composerProvider);
        expect(state.lineComments, hasLength(1));
        expect(state.lineComments.first.filePath, 'src/main.rs');
        expect(state.quoteLinks, isEmpty);
        expect(state.displayText, 'Refactor main.');

        // 4. Clearing after send restores the stashed draft WITH its line comment & quote chips!
        container.read(composerProvider.notifier).clear();
        await tester.pumpAndSettle();

        state = container.read(composerProvider);
        expect(state.lineComments, hasLength(1));
        expect(state.lineComments.first.filePath, 'src/lib.rs');
        expect(state.quoteLinks, hasLength(1));
        expect(state.quoteLinks.first.messageId, 'msg-77');
        expect(state.displayText.trim(), 'Please verify both.');
      },
    );

    testWidgets(
      'long paste dialog supports Paste Inline and Attach as Sandboxed File, plus Android channel, context-menu & IME image paste',
      (WidgetTester tester) async {
        final Uint8List pngBytes = Uint8List.fromList(<int>[
          0x89,
          0x50,
          0x4E,
          0x47,
          0x0D,
          0x0A,
          0x1A,
          0x0A,
          0x00,
          0x00,
          0x00,
          0x0D,
          0x49,
          0x48,
          0x44,
          0x52,
        ]);
        String? clipboardText;
        Uint8List? androidChannelImage;
        _installMockClipboard(
          tester,
          () => clipboardText,
          (String? v) => clipboardText = v,
          readAndroidChannelImage: () => androidChannelImage,
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            runtimePermissionServiceProvider
                .overrideWithValue(const _AlwaysGrantedPermissions()),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: MaterialApp(
              home: Scaffold(
                body: ChatComposer(
                  isStreaming: false,
                  totalContextTokens: 64,
                  onSubmit: (_) {},
                  onStop: () {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder tfFinder =
            find.byKey(const Key(ComposerConstants.textFieldKey));
        await tester.tap(tfFinder);
        await tester.pump();

        // A. Long paste (> 60 lines) -> Attach as Sandboxed File
        final String hugeLog = List<String>.generate(
          75,
          (int i) => 'Frame #$i: 16.4ms',
        ).join('\n');
        clipboardText = hugeLog;

        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyV);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyV);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key(ShortcutsHelpConstants.longPasteDialogKey)),
          findsOneWidget,
        );
        await tester.tap(
          find.byKey(
            const Key(ShortcutsHelpConstants.longPasteAttachFileButtonKey),
          ),
        );
        await tester.pumpAndSettle();

        expect(container.read(composerProvider).attachments, hasLength(1));
        expect(
          container.read(composerProvider).attachments.first.name,
          startsWith('pasted_'),
        );

        // B. Long paste -> Paste Inline
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyV);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyV);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pumpAndSettle();
        await tester.tap(
          find.byKey(
            const Key(ShortcutsHelpConstants.longPasteInlineButtonKey),
          ),
        );
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).text,
          contains('Frame #74: 16.4ms'),
        );

        // C. Android native MethodChannel('com.ferrislm.app/clipboard') image paste via right-click context-menu Paste!
        clipboardText = null;
        androidChannelImage = pngBytes;
        final TextField tfWidget = tester.widget<TextField>(tfFinder);
        await tester.tapAt(
          tester.getCenter(tfFinder),
          buttons: kSecondaryMouseButton,
        );
        await tester.pumpAndSettle();
        final Finder pasteBtn = find.text('Paste');
        expect(pasteBtn, findsOneWidget);
        await tester.tap(pasteBtn);
        await tester.pumpAndSettle();
        expect(container.read(composerProvider).attachments, hasLength(2));

        // D. Mobile IME rich content insertion (Gboard image paste)
        expect(tfWidget.contentInsertionConfiguration, isNotNull);
        tfWidget.contentInsertionConfiguration!.onContentInserted(
          KeyboardInsertedContent(
            mimeType: 'image/png',
            uri: 'content://com.google.android.inputmethod.latin/clip.png',
            data: pngBytes,
          ),
        );
        await tester.pumpAndSettle();

        final attachments = container.read(composerProvider).attachments;
        expect(attachments, hasLength(3));
        expect(attachments.last.mimeType, 'image/png');
        expect(
          AttachmentStoreService.instance.tryGetBytesFor(attachments.last),
          equals(pngBytes),
        );
      },
    );
  });
}
