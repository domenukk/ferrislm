import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/tool_call_card.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';
import 'package:ferrislm_app/src/features/review/recent_changes_view.dart';
import 'package:ferrislm_app/src/features/swarm/child_focus_view.dart';
import 'package:ferrislm_app/src/features/swarm/collapsible_swarm_transcript_card.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';
import 'package:ferrislm_app/src/features/timeline/rewind_confirm_dialog.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';

void main() {
  group('L134.B.1 Workbench Progressive Disclosure & Mounted Views', () {
    testWidgets(
      'ToolCallCard mounts DiffView for edit_file, write_file, and apply_patch',
      (tester) async {
        expect(ToolMutationKind.fromToolName('edit_file'),
            ToolMutationKind.editFile);
        expect(ToolMutationKind.fromToolName('write_file'),
            ToolMutationKind.writeFile);
        expect(ToolMutationKind.fromToolName('apply_patch'),
            ToolMutationKind.applyPatch);
        expect(
            ToolMutationKind.fromToolName('read_file').isFileMutation, isFalse);

        final editTool = ToolExecution(
          id: 'call_edit_1',
          name: 'edit_file',
          rawArgs: '{"path":"crates/flm-cli/src/tui_views.rs"}',
          resultPreview: '-old line\n+new line 1\n+new line 2',
          lifecycle: ToolLifecycleState.done,
          duration: const Duration(milliseconds: 240),
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ToolCallCard(
                tool: editTool,
                initialTier: ToolDisclosureTier.tier1Pill,
              ),
            ),
          ),
        );

        // Tier 1 pill shows concise summary and hides DiffView initially
        expect(
          find.textContaining('Edited crates/flm-cli/src/tui_views.rs (+2 -1)'),
          findsOneWidget,
        );
        expect(find.byType(DiffView), findsNothing);

        // Tap header to expand to Tier 2 inline DiffView
        await tester
            .tap(find.byKey(const Key('tool_call_card_header_call_edit_1')));
        await tester.pumpAndSettle();

        expect(find.byType(DiffView), findsOneWidget);
        expect(
          find.byKey(const Key('tool_call_mounted_diff_view_call_edit_1')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'ChatMessageBubble mounts RecentChangesView with Undo Turn and Redo callbacks',
      (tester) async {
        int undoCount = 0;
        int redoCount = 0;
        final message = ChatMessage(
          id: 'msg_turn_1',
          role: MessageRole.assistant,
          content: 'Completed progressive disclosure wiring.',
          createdAt: DateTime(2026, 9, 25, 12, 0),
          reasoning: const ReasoningState(
            text: '# Progressive Disclosure Topic\nChecking widget tree.',
            isGenerating: false,
          ),
          tools: const <ToolExecution>[
            ToolExecution(
              id: 'read_1',
              name: 'read_file',
              rawArgs: '{"path":"src/lib.rs"}',
              lifecycle: ToolLifecycleState.done,
            ),
            ToolExecution(
              id: 'write_1',
              name: 'write_file',
              rawArgs: '{"path":"src/new_view.rs"}',
              resultPreview: '+pub struct WorkbenchView;',
              lifecycle: ToolLifecycleState.done,
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                child: ChatMessageBubble(
                  message: message,
                  turnId: '1',
                  onUndoTurn: () => undoCount++,
                  onRedoTurn: () => redoCount++,
                ),
              ),
            ),
          ),
        );

        expect(
          find.textContaining('Thought · Progressive Disclosure Topic'),
          findsOneWidget,
        );
        expect(
          find.textContaining('Explored 1 files'),
          findsOneWidget,
        );
        expect(
          find.textContaining('Modified 1 file (+1 -0)'),
          findsOneWidget,
        );

        await tester
            .tap(find.byKey(const Key('bubble_undo_turn_button_msg_turn_1')));
        await tester
            .tap(find.byKey(const Key('bubble_redo_turn_button_msg_turn_1')));
        expect(undoCount, 1);
        expect(redoCount, 1);

        // Expand RecentChangesView
        await tester.tap(
            find.byKey(const Key('turn_changes_toggle_button_msg_turn_1')));
        await tester.pumpAndSettle();
        expect(find.byType(RecentChangesView), findsOneWidget);
      },
    );

    testWidgets(
      'ChatScreen mounts Diff Review Drawer, Subagent ChildFocusView/RunTreeSheet, and RewindConfirmDialog',
      (tester) async {
        await tester.binding.setSurfaceSize(const Size(1280, 900));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final messages = <ChatMessage>[
          ChatMessage(
            id: 'msg_user_1',
            role: MessageRole.user,
            content: 'Apply patch to chat_screen.dart',
            createdAt: DateTime(2026, 9, 25, 12, 29),
          ),
          ChatMessage(
            id: 'msg_assistant_diff_1',
            role: MessageRole.assistant,
            content: 'Applied patch to chat_screen.dart',
            createdAt: DateTime(2026, 9, 25, 12, 30),
            tools: const <ToolExecution>[
              ToolExecution(
                id: 'patch_1',
                name: 'apply_patch',
                rawArgs: '{"path":"app/lib/chat_screen.dart"}',
                resultPreview: '-legacy\n+mounted_workbench',
                lifecycle: ToolLifecycleState.done,
              ),
            ],
          ),
          ChatMessage(
            id: 'msg_user_2',
            role: MessageRole.user,
            content: 'Apply second patch',
            createdAt: DateTime(2026, 9, 25, 12, 31),
          ),
          ChatMessage(
            id: 'msg_assistant_diff_2',
            role: MessageRole.assistant,
            content: 'Applied second patch',
            createdAt: DateTime(2026, 9, 25, 12, 32),
            tools: const <ToolExecution>[
              ToolExecution(
                id: 'patch_2',
                name: 'apply_patch',
                rawArgs: '{"path":"app/lib/chat_screen.dart"}',
                resultPreview: '-v1\n+v2',
                lifecycle: ToolLifecycleState.done,
              ),
            ],
          ),
        ];

        final backend = MockBackendService();
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(backend),
              chatProvider.overrideWith(
                (ref) => ChatNotifier(backend)
                  ..state = ChatState(messages: messages),
              ),
            ],
            child: const MaterialApp(home: ChatScreen()),
          ),
        );
        await tester.pumpAndSettle();

        // 1. The global summary bar is decluttered away from ChatScreen
        //    (per-turn Undo/Redo is covered by the ChatMessageBubble test above).
        expect(find.byKey(const Key('chat_turn_changes_summary_bar')),
            findsNothing);

        // 2. AppBar Diff Review action opens the Session Diff Review drawer
        //    -> mounts RecentChangesView & DiffView.
        await tester
            .tap(find.byKey(const Key('chat_appbar_diff_review_button')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('chat_session_diff_review_drawer')),
            findsOneWidget);
        expect(find.byType(RecentChangesView), findsOneWidget);
        expect(find.byType(DiffView), findsOneWidget);

        // 3. Keyboard chord Ctrl+X ↓ enters the Subagent workbench
        //    -> mounts RunTreeSheet, ChildFocusView, CollapsibleSwarmTranscriptCard.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowDown);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowDown);
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('chat_mounted_subagent_workbench')),
            findsOneWidget);
        expect(find.byType(RunTreeSheet), findsOneWidget);
        expect(find.byType(ChildFocusView), findsOneWidget);
        expect(find.byType(CollapsibleSwarmTranscriptCard), findsOneWidget);

        // 4. Keyboard chord Ctrl+X G opens mounted HistoryAndTimelineScreen
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyG);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyG);
        await tester.pumpAndSettle();
        expect(find.byType(HistoryAndTimelineScreen), findsOneWidget);

        // 5. Top AppBar Timeline/Rewind button opens RewindConfirmDialog
        await tester
            .tap(find.byKey(const Key('chat_appbar_timeline_rewind_button')));
        await tester.pumpAndSettle();
        expect(find.byType(RewindConfirmDialog), findsOneWidget);
      },
    );
  });
}
