import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/widgets/message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/widgets/resource_pill.dart';

void main() {
  testWidgets(
    'ResourcePill & FileLinkChip render condensed paths + badges, navigate across '
    'StudioTab.source (with 1.5s pulse), StudioTab.terminal, and ChatTranscriptView, '
    'and expose secondary/long-press menu actions (L94.C.1)',
    (WidgetTester tester) async {
      final ResourceNavigationController nav = ResourceNavigationController();
      addTearDown(nav.dispose);

      const WireResourceLink fileRangeLink = WireResourceLink.file(
        rawPath: 'crates/flm-agent/src/lib.rs',
        resolvedPath: '/workspace/crates/flm-agent/src/lib.rs',
        line: 10,
        endLine: 20,
      );
      const WireResourceLink symbolLink = WireResourceLink.symbol(
        symbol: 'ChatApp::send_message',
        resolvedPath: '/workspace/crates/flm-chat/src/app.rs',
        line: 18,
      );
      const WireResourceLink termLink = WireResourceLink.terminalBlock(
        blockId: TerminalBlockId(42),
      );
      const WireResourceLink pyLink = WireResourceLink.pythonExecution(
        execId: 'exec_001',
        blockId: TerminalBlockId(43),
      );
      const WireResourceLink toolLink = WireResourceLink.toolCall(
        toolName: 'read_file',
        callId: 'call_01',
      );

      final Map<String, List<String>> sourceFiles = <String, List<String>>{
        '/workspace/crates/flm-agent/src/lib.rs': List<String>.generate(
          25,
          (int i) => 'pub fn line_${i + 1}() {}',
        ),
        '/workspace/crates/flm-chat/src/app.rs': List<String>.generate(
          25,
          (int i) => 'pub fn chat_line_${i + 1}() {}',
        ),
      };

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: Row(
              children: <Widget>[
                Expanded(
                  child: ChatTranscriptView(
                    controller: nav,
                    pills: <Widget>[
                      FileLinkChip(
                        link: fileRangeLink,
                        navigationController: nav,
                      ),
                      ResourcePill(
                        link: symbolLink,
                        navigationController: nav,
                      ),
                      ResourcePill(
                        link: termLink,
                        navigationController: nav,
                      ),
                      ResourcePill(
                        link: pyLink,
                        navigationController: nav,
                      ),
                      ResourcePill(
                        link: toolLink,
                        navigationController: nav,
                      ),
                    ],
                    toolCards: const <ToolInvocationGroupCard>[
                      ToolInvocationGroupCard(
                        callId: 'call_01',
                        toolName: 'read_file',
                      ),
                    ],
                  ),
                ),
                Expanded(
                  child: StudioDrawerPane(
                    controller: nav,
                    sourceFiles: sourceFiles,
                    terminalBlocks: const <TerminalBlockId>[
                      TerminalBlockId(42),
                      TerminalBlockId(43),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ),
      );

      // 1. Verify condensed path (.../flm-agent/src/lib.rs) and accent badges (#L10–20, :18, #b_42, #call_01).
      expect(find.text('.../flm-agent/src/lib.rs'), findsOneWidget);
      expect(find.text('#L10–20'), findsOneWidget);
      expect(find.text('ChatApp::send_message'), findsOneWidget);
      expect(find.text(':18'), findsOneWidget);
      expect(find.text('#b_42'), findsOneWidget);
      expect(find.text('#call_01'), findsOneWidget);

      // 2. Tap File link -> StudioTab.source opens at resolvedPath, highlights lines 10..20 with 1.5s pulse.
      await tester.tap(
        find.byKey(const Key('resource_pill_file_.../flm-agent/src/lib.rs')),
      );
      await tester.pump();
      expect(nav.activeTab, equals(StudioTab.source));
      expect(
        nav.activeSourcePath,
        equals('/workspace/crates/flm-agent/src/lib.rs'),
      );
      expect(nav.highlightStartLine, equals(10));
      expect(nav.highlightEndLine, equals(20));
      expect(nav.isPulseActive, isTrue);
      expect(
        find.text('/workspace/crates/flm-agent/src/lib.rs'),
        findsOneWidget,
      );

      // Advance 1.5s to verify pulse completion.
      await tester.pump(const Duration(milliseconds: 1500));
      expect(nav.isPulseActive, isFalse);

      // 3. Tap Symbol link -> opens StudioTab.source at /workspace/crates/flm-chat/src/app.rs line 18.
      await tester.tap(
        find.byKey(const Key('resource_pill_symbol_ChatApp::send_message')),
      );
      await tester.pump();
      expect(nav.activeTab, equals(StudioTab.source));
      expect(
        nav.activeSourcePath,
        equals('/workspace/crates/flm-chat/src/app.rs'),
      );
      expect(nav.scrolledLine, equals(18));
      expect(nav.isPulseActive, isTrue);
      await tester.pump(const Duration(milliseconds: 1500));

      // 4. Tap TerminalBlock link -> switches StudioDrawerPane to StudioTab.terminal and focuses #b_42.
      await tester.tap(
        find.byKey(const Key('resource_pill_terminalBlock_terminal')),
      );
      await tester.pump();
      expect(nav.activeTab, equals(StudioTab.terminal));
      expect(nav.focusedTerminalBlockId, equals(const TerminalBlockId(42)));
      expect(find.text('Active Terminal Block: #b_42'), findsOneWidget);

      // 5. Tap PythonExecution link -> keeps StudioTab.terminal and focuses #b_43.
      await tester.tap(
        find.byKey(const Key('resource_pill_pythonExecution_python')),
      );
      await tester.pump();
      expect(nav.activeTab, equals(StudioTab.terminal));
      expect(nav.focusedTerminalBlockId, equals(const TerminalBlockId(43)));
      expect(find.text('Active Terminal Block: #b_43'), findsOneWidget);

      // 6. Tap ToolCall link -> focuses target ToolInvocationGroupCard in ChatTranscriptView.
      await tester.tap(
        find.byKey(const Key('resource_pill_toolCall_read_file')),
      );
      await tester.pump();
      expect(nav.focusedToolCallId, equals('call_01'));
      expect(find.text('Focused Tool: read_file (call_01)'), findsOneWidget);

      // 7. Long-press FileLinkChip -> Copy Path & Attach @file to Composer shown;
      //    Open in External Editor omitted when onOpenInExternalEditor == null.
      await tester.longPress(
        find.byKey(const Key('resource_pill_file_.../flm-agent/src/lib.rs')),
      );
      await tester.pumpAndSettle();
      expect(find.text('Copy Path'), findsOneWidget);
      expect(find.text('Attach @file to Composer'), findsOneWidget);
      expect(find.text('Open in External Editor'), findsNothing);

      await tester.tap(
        find.byKey(const Key('resource_pill_menu_attachFileToComposer')),
      );
      await tester.pumpAndSettle();
      expect(
        nav.lastAttachedComposerToken,
        equals('@/workspace/crates/flm-agent/src/lib.rs'),
      );
    },
  );

  testWidgets(
    'MessageBubble renders ResourcePill chips from ChatMessage.resourceLinks and '
    'StudioDrawerPane mounts UserTerminalPane on StudioTab.terminal (L102.G.1)',
    (WidgetTester tester) async {
      // Memory footprint: < 15 MB single-message bubble + terminal pane.
      final ResourceNavigationController nav = ResourceNavigationController();
      addTearDown(nav.dispose);

      final ChatMessage msg = ChatMessage(
        id: 'msg_with_links',
        role: MessageRole.assistant,
        content: 'Updated agent entrypoint and ran cargo check.',
        createdAt: DateTime.now(),
        resourceLinks: const <WireResourceLink>[
          WireResourceLink.file(
            rawPath: 'crates/flm-agent/src/lib.rs',
            resolvedPath: '/workspace/crates/flm-agent/src/lib.rs',
            line: 14,
          ),
          WireResourceLink.terminalBlock(
            blockId: TerminalBlockId(7),
          ),
        ],
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: Row(
                children: <Widget>[
                  Expanded(
                    child: SingleChildScrollView(
                      child: MessageBubble(
                        message: msg,
                        resourceNavigationController: nav,
                      ),
                    ),
                  ),
                  Expanded(
                    child: StudioDrawerPane(
                      controller: nav,
                      sourceFiles: const <String, List<String>>{
                        '/workspace/crates/flm-agent/src/lib.rs': <String>[
                          'pub fn init() {}',
                        ],
                      },
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(MessageBubble), findsOneWidget);
      expect(find.byType(ResourcePill), findsNWidgets(2));

      await tester.tap(
        find.byKey(const Key('resource_pill_terminalBlock_terminal')),
      );
      await tester.pumpAndSettle();

      expect(nav.activeTab, equals(StudioTab.terminal));
      expect(find.byType(UserTerminalPane), findsOneWidget);
    },
  );
}
