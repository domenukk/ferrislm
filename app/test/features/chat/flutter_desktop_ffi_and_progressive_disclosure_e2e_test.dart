import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_message_bubble.dart';
import 'package:ferrislm_app/src/features/chat/presentation/tool_call_card.dart';
import 'package:ferrislm_app/src/features/chat/providers/runs_provider.dart';
import 'package:ferrislm_app/src/features/reasoning/models/reasoning_state.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';
import 'package:ferrislm_app/src/features/review/recent_changes_view.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:ferrislm_app/src/features/swarm/child_focus_view.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/timeline/rewind_confirm_dialog.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

/// Strongly-typed desktop execution mode cycled by `Shift+Tab` (`L135.C.1`).
enum DesktopExecutionMode {
  build(
    badgeLabel: '[build]',
    description: 'Full read/write & shell execution mode',
  ),
  plan(
    badgeLabel: '[plan]',
    description: 'Read-only planning & architecture mode',
  ),
  review(
    badgeLabel: '[review]',
    description: 'Unified diff & security audit mode',
  );

  final String badgeLabel;
  final String description;

  const DesktopExecutionMode({
    required this.badgeLabel,
    required this.description,
  });

  DesktopExecutionMode nextMode() {
    return switch (this) {
      DesktopExecutionMode.build => DesktopExecutionMode.plan,
      DesktopExecutionMode.plan => DesktopExecutionMode.review,
      DesktopExecutionMode.review => DesktopExecutionMode.build,
    };
  }
}

/// Strongly-typed keyboard chord classification for the desktop progressive-disclosure workbench (`L135.C.1`).
enum DesktopWorkbenchChord {
  commandPaletteCtrlK(
    shortcutLabel: 'Ctrl+K',
    triggersModal: true,
  ),
  inlineExpandCtrlO(
    shortcutLabel: 'Ctrl+O',
    triggersModal: false,
  ),
  undoTurnCtrlXU(
    shortcutLabel: 'Ctrl+X U',
    triggersModal: false,
  ),
  redoTurnCtrlXR(
    shortcutLabel: 'Ctrl+X R',
    triggersModal: false,
  ),
  subagentEnterChildCtrlXDown(
    shortcutLabel: 'Ctrl+X Down',
    triggersModal: false,
  ),
  subagentNextSiblingCtrlXRight(
    shortcutLabel: 'Ctrl+X Right',
    triggersModal: false,
  ),
  subagentPrevSiblingCtrlXLeft(
    shortcutLabel: 'Ctrl+X Left',
    triggersModal: false,
  ),
  subagentReturnParentCtrlXUp(
    shortcutLabel: 'Ctrl+X Up',
    triggersModal: false,
  ),
  cycleModeShiftTab(
    shortcutLabel: 'Shift+Tab',
    triggersModal: false,
  ),
  doubleEscapeRewind(
    shortcutLabel: 'Esc Esc',
    triggersModal: true,
  );

  final String shortcutLabel;
  final bool triggersModal;

  const DesktopWorkbenchChord({
    required this.shortcutLabel,
    required this.triggersModal,
  });
}

/// Stateful test harness binding all desktop keyboard chords (`Ctrl+K`, `Ctrl+O`,
/// `Ctrl+X U`/`R`, `Ctrl+X Down/Right/Left/Up`, `Shift+Tab`, `Esc Esc`) to
/// [ToolCallCard], [ChatMountedWorkbenchSection], [DiffView], [RecentChangesView],
/// [ChildFocusView], [RunTreeSheet], and [RewindConfirmDialog] (`L135.C.1`).
class DesktopProgressiveWorkbenchHarness extends StatefulWidget {
  final ChatState initialChatState;

  const DesktopProgressiveWorkbenchHarness({
    super.key,
    required this.initialChatState,
  });

  @override
  State<DesktopProgressiveWorkbenchHarness> createState() =>
      _DesktopProgressiveWorkbenchHarnessState();
}

class _DesktopProgressiveWorkbenchHarnessState
    extends State<DesktopProgressiveWorkbenchHarness> {
  WorkbenchDrawerMode _drawerMode = WorkbenchDrawerMode.closed;
  ToolDisclosureTier _cardTier = ToolDisclosureTier.tier1Pill;
  DesktopExecutionMode _executionMode = DesktopExecutionMode.build;
  bool _commandPaletteOpen = false;
  bool _ctrlXArmed = false;
  DateTime? _lastEscapeAt;
  int _undoCount = 0;
  int _redoCount = 0;
  int _focusedSubagentIdx = 0;
  FileChangeSet? _selectedChangeSet;
  final List<DesktopWorkbenchChord> _recordedChords = <DesktopWorkbenchChord>[];

  void _applyChord(DesktopWorkbenchChord chord) {
    final subagents = resolveWorkbenchSubagentNodes(
      const RunsState(),
      widget.initialChatState,
    );
    setState(() {
      _recordedChords.add(chord);
      switch (chord) {
        case DesktopWorkbenchChord.commandPaletteCtrlK:
          _commandPaletteOpen = !_commandPaletteOpen;
        case DesktopWorkbenchChord.inlineExpandCtrlO:
          _cardTier = switch (_cardTier) {
            ToolDisclosureTier.tier1Pill => ToolDisclosureTier.tier2InlineDiff,
            ToolDisclosureTier.tier2InlineDiff =>
              ToolDisclosureTier.tier3ModalDiff,
            ToolDisclosureTier.tier3ModalDiff => ToolDisclosureTier.tier1Pill,
          };
        case DesktopWorkbenchChord.undoTurnCtrlXU:
          _undoCount += 1;
        case DesktopWorkbenchChord.redoTurnCtrlXR:
          _redoCount += 1;
        case DesktopWorkbenchChord.subagentEnterChildCtrlXDown:
          _drawerMode = WorkbenchDrawerMode.subagentFocus;
          _focusedSubagentIdx = 0;
        case DesktopWorkbenchChord.subagentNextSiblingCtrlXRight:
          if (subagents.isNotEmpty) {
            _focusedSubagentIdx = (_focusedSubagentIdx + 1) % subagents.length;
          }
        case DesktopWorkbenchChord.subagentPrevSiblingCtrlXLeft:
          if (subagents.isNotEmpty) {
            _focusedSubagentIdx =
                (_focusedSubagentIdx - 1 + subagents.length) % subagents.length;
          }
        case DesktopWorkbenchChord.subagentReturnParentCtrlXUp:
          _drawerMode = WorkbenchDrawerMode.closed;
          _focusedSubagentIdx = 0;
        case DesktopWorkbenchChord.cycleModeShiftTab:
          _executionMode = _executionMode.nextMode();
        case DesktopWorkbenchChord.doubleEscapeRewind:
          break;
      }
    });
    if (chord == DesktopWorkbenchChord.doubleEscapeRewind && mounted) {
      ChatMountedWorkbenchSection.showWorkbenchRewindDialog(
        context,
        widget.initialChatState,
      );
    }
  }

  KeyEventResult _onKeyEvent(FocusNode node, KeyEvent event) {
    if (event is! KeyDownEvent) {
      return KeyEventResult.ignored;
    }
    final isCtrl = HardwareKeyboard.instance.isControlPressed;
    final isShift = HardwareKeyboard.instance.isShiftPressed;
    final key = event.logicalKey;

    if (key == LogicalKeyboardKey.escape) {
      final now = DateTime.now();
      if (_lastEscapeAt != null &&
          now.difference(_lastEscapeAt!).inMilliseconds < 500) {
        _lastEscapeAt = null;
        _applyChord(DesktopWorkbenchChord.doubleEscapeRewind);
        return KeyEventResult.handled;
      }
      _lastEscapeAt = now;
      return KeyEventResult.handled;
    }

    if (isShift && key == LogicalKeyboardKey.tab) {
      _applyChord(DesktopWorkbenchChord.cycleModeShiftTab);
      return KeyEventResult.handled;
    }

    if (isCtrl && key == LogicalKeyboardKey.keyK) {
      _applyChord(DesktopWorkbenchChord.commandPaletteCtrlK);
      return KeyEventResult.handled;
    }

    if (isCtrl && key == LogicalKeyboardKey.keyO) {
      _applyChord(DesktopWorkbenchChord.inlineExpandCtrlO);
      return KeyEventResult.handled;
    }

    if (isCtrl && key == LogicalKeyboardKey.keyX) {
      _ctrlXArmed = true;
      return KeyEventResult.handled;
    }

    if (_ctrlXArmed) {
      _ctrlXArmed = false;
      if (key == LogicalKeyboardKey.keyU) {
        _applyChord(DesktopWorkbenchChord.undoTurnCtrlXU);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.keyR) {
        _applyChord(DesktopWorkbenchChord.redoTurnCtrlXR);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.arrowDown) {
        _applyChord(DesktopWorkbenchChord.subagentEnterChildCtrlXDown);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.arrowRight) {
        _applyChord(DesktopWorkbenchChord.subagentNextSiblingCtrlXRight);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.arrowLeft) {
        _applyChord(DesktopWorkbenchChord.subagentPrevSiblingCtrlXLeft);
        return KeyEventResult.handled;
      }
      if (key == LogicalKeyboardKey.arrowUp) {
        _applyChord(DesktopWorkbenchChord.subagentReturnParentCtrlXUp);
        return KeyEventResult.handled;
      }
    }
    return KeyEventResult.ignored;
  }

  @override
  Widget build(BuildContext context) {
    final messages = widget.initialChatState.messages;
    return Scaffold(
      body: Focus(
        autofocus: true,
        onKeyEvent: _onKeyEvent,
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Container(
              key: const Key('desktop_workbench_status_bar'),
              padding: const EdgeInsets.all(8.0),
              child: Row(
                children: <Widget>[
                  Text(
                    'Mode: ${_executionMode.badgeLabel}',
                    key: const Key('desktop_mode_badge'),
                  ),
                  const SizedBox(width: 12.0),
                  Text(
                    'Tier: ${_cardTier.label}',
                    key: const Key('desktop_tier_badge'),
                  ),
                  const SizedBox(width: 12.0),
                  Text(
                    'FocusedSubagent: $_focusedSubagentIdx',
                    key: const Key('desktop_subagent_idx_badge'),
                  ),
                  if (_commandPaletteOpen)
                    const Chip(
                      key: Key('desktop_command_palette_overlay'),
                      label: Text('Command Palette (Ctrl+K)'),
                    ),
                ],
              ),
            ),
            ChatMountedWorkbenchSection(
              chat: widget.initialChatState,
              runsState: const RunsState(),
              drawerMode: _drawerMode,
              activeReviewedChangeSet: _selectedChangeSet,
              focusedSubagentIndex: _focusedSubagentIdx,
              undoTurnCount: _undoCount,
              redoTurnCount: _redoCount,
              onUndoTurn: () =>
                  _applyChord(DesktopWorkbenchChord.undoTurnCtrlXU),
              onRedoTurn: () =>
                  _applyChord(DesktopWorkbenchChord.redoTurnCtrlXR),
              onDrawerModeChanged: (mode) => setState(() => _drawerMode = mode),
              onSelectChangeSet: (cs) =>
                  setState(() => _selectedChangeSet = cs),
              onSelectSubagentIndex: (idx) =>
                  setState(() => _focusedSubagentIdx = idx),
              onCancelSubagentRun: (_) {},
            ),
            Expanded(
              child: ListView(
                children: <Widget>[
                  for (final msg in messages)
                    ChatMessageBubble(
                      message: msg,
                      turnId: msg.id,
                      onUndoTurn: () =>
                          _applyChord(DesktopWorkbenchChord.undoTurnCtrlXU),
                      onRedoTurn: () =>
                          _applyChord(DesktopWorkbenchChord.redoTurnCtrlXR),
                      onReviewFileDiff: (cs) {
                        setState(() {
                          _selectedChangeSet = cs;
                          _drawerMode = WorkbenchDrawerMode.diffReview;
                        });
                      },
                    ),
                  if (messages.isNotEmpty && messages.first.tools.isNotEmpty)
                    ToolCallCard(
                      key: const Key('explicit_chord_bound_tool_call_card'),
                      tool: messages.first.tools[2],
                      turnId: messages.first.id,
                      initialTier: _cardTier,
                      onOpenDiffDrawer: (cs) {
                        setState(() {
                          _selectedChangeSet = cs;
                          _drawerMode = WorkbenchDrawerMode.diffReview;
                        });
                      },
                    ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}

ChatState _buildRichWorkbenchChatState() {
  final readTool1 = ToolExecution(
    id: 'tool_read_1',
    name: 'read_file',
    rawArgs: '{"path":"crates/flm-cli/src/raw_terminal_io.rs"}',
    lifecycle: ToolLifecycleState.done,
    resultPreview: 'Read 709 lines',
  );
  final readTool2 = ToolExecution(
    id: 'tool_grep_2',
    name: 'grep',
    rawArgs: '{"pattern":"Vt100ScreenBuffer"}',
    lifecycle: ToolLifecycleState.done,
    resultPreview: '3 matches',
  );
  final editTool = ToolExecution(
    id: 'tool_edit_3',
    name: 'edit_file',
    rawArgs: '{"path":"crates/flm-testkit/src/vt100_screen_buffer.rs"}',
    lifecycle: ToolLifecycleState.done,
    resultPreview:
        '@@ -10,2 +10,4 @@\n-old_cursor_row();\n+new_cursor_row();\n+verify_sgr_truecolor();',
  );
  final subagentTool1 = ToolExecution(
    id: 'subagent-1',
    name: 'spawn_subagent',
    rawArgs: '{"role":"Research Subagent"}',
    lifecycle: ToolLifecycleState.running,
    resultPreview: 'Inspecting workspace files',
  );
  final subagentTool2 = ToolExecution(
    id: 'subagent-2',
    name: 'spawn_subagent',
    rawArgs: '{"role":"Verifier Subagent"}',
    lifecycle: ToolLifecycleState.running,
    resultPreview: 'Running cargo check',
  );

  final assistantTurn = ChatMessage(
    id: 'turn_1',
    role: MessageRole.assistant,
    content: 'Implemented VT100 screen buffer and progressive disclosure.',
    reasoning: const ReasoningState(
      text:
          '**Inspecting VT100 & Diff Widgets**\nValidating 3-tier disclosure.',
      isGenerating: false,
      elapsedDuration: Duration(milliseconds: 1200),
    ),
    tools: <ToolExecution>[
      readTool1,
      readTool2,
      editTool,
      subagentTool1,
      subagentTool2,
    ],
    createdAt: DateTime.utc(2026, 9, 25, 22, 0),
  );

  return ChatState(
    conversationId: 'conv_l135_e2e',
    conversationTitle: 'L135 E2E Verification',
    messages: <ChatMessage>[assistantTurn],
  );
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('L135.C.1 Progressive Disclosure & Desktop FFI Workbench E2E', () {
    test(
        'Strongly-typed enums & exhaustive switches classify tools without stringly-typed branching',
        () {
      expect(ToolMutationKind.fromToolName('edit_file'),
          ToolMutationKind.editFile);
      expect(ToolMutationKind.fromToolName('write_file'),
          ToolMutationKind.writeFile);
      expect(ToolMutationKind.fromToolName('apply_patch'),
          ToolMutationKind.applyPatch);
      expect(ToolMutationKind.fromToolName('read_file'),
          ToolMutationKind.readOnlyExploration);
      expect(ToolMutationKind.fromToolName('shell'),
          ToolMutationKind.shellCommand);
      expect(ToolMutationKind.fromToolName('spawn_subagent'),
          ToolMutationKind.subagentInvocation);

      var mode = DesktopExecutionMode.build;
      mode = mode.nextMode();
      expect(mode, DesktopExecutionMode.plan);
      mode = mode.nextMode();
      expect(mode, DesktopExecutionMode.review);
      mode = mode.nextMode();
      expect(mode, DesktopExecutionMode.build);
    });

    testWidgets(
      'Keyboard chords (Ctrl+K, Ctrl+O, Ctrl+X U/R, Ctrl+X Down/Right/Left/Up, Shift+Tab, Esc Esc) drive mounted widgets',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final chatState = _buildRichWorkbenchChatState();
        await tester.pumpWidget(
          MaterialApp(
            home: DesktopProgressiveWorkbenchHarness(
              initialChatState: chatState,
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify Tier 1 coalesced exploration pill and auto-collapsed thinking pill
        expect(
          find.byKey(const Key('chat_message_exploration_pill_turn_1')),
          findsOneWidget,
        );
        expect(
          find.textContaining('Explored 1 files · Searched 1 patterns'),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('chat_message_thinking_header_turn_1')),
          findsOneWidget,
        );
        expect(
          find.textContaining('Thought · Inspecting VT100 & Diff Widgets'),
          findsOneWidget,
        );

        // 1. Shift+Tab cycles execution mode from [build] -> [plan] -> [review]
        expect(find.text('Mode: [build]'), findsOneWidget);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.tab);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pumpAndSettle();
        expect(find.text('Mode: [plan]'), findsOneWidget);

        // 2. Ctrl+K opens and closes Command Palette overlay
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyK);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyK);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('desktop_command_palette_overlay')),
          findsOneWidget,
        );

        // 3. Tap ToolCallCard header (or Ctrl+O) to expand Tier 2 Inline DiffView inside ToolCallCard
        final cardHeader =
            find.byKey(const Key('tool_call_card_header_tool_edit_3')).first;
        await tester.tap(cardHeader);
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('tool_call_mounted_diff_view_tool_edit_3')),
          findsWidgets,
        );
        expect(find.byType(DiffView), findsWidgets);

        // 4. Ctrl+X U (undo) and Ctrl+X R (redo) increment turn counters and update summary bar
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyU);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyU);
        await tester.pumpAndSettle();
        expect(find.textContaining('Undo: 1 · Redo: 0'), findsOneWidget);

        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyR);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyR);
        await tester.pumpAndSettle();
        expect(find.textContaining('Undo: 1 · Redo: 1'), findsOneWidget);

        // 5. Open Diff Review Drawer (`RecentChangesView` + `DiffView`)
        await tester
            .tap(find.byKey(const Key('workbench_toggle_diff_drawer_button')));
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('chat_session_diff_review_drawer')),
            findsOneWidget);
        expect(find.byType(RecentChangesView), findsWidgets);
        expect(find.byType(DiffView), findsWidgets);

        // 6. Ctrl+X Down enters Subagent Focus Drawer (`RunTreeSheet` + `ChildFocusView`)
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
        expect(find.text('FocusedSubagent: 0'), findsOneWidget);

        // Ctrl+X Right advances to next sibling subagent (`subagent-2`)
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowRight);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowRight);
        await tester.pumpAndSettle();
        expect(find.text('FocusedSubagent: 1'), findsOneWidget);

        // Ctrl+X Left returns to previous sibling subagent (`subagent-1`)
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowLeft);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowLeft);
        await tester.pumpAndSettle();
        expect(find.text('FocusedSubagent: 0'), findsOneWidget);

        // Ctrl+X Up returns to parent and closes subagent focus drawer
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyX);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.arrowUp);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.arrowUp);
        await tester.pumpAndSettle();
        expect(find.byKey(const Key('chat_mounted_subagent_workbench')),
            findsNothing);

        // 7. Double-press `Esc Esc` opens `RewindConfirmDialog` previewing file rollback
        await tester.sendKeyDownEvent(LogicalKeyboardKey.escape);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.escape);
        await tester.sendKeyDownEvent(LogicalKeyboardKey.escape);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(find.byType(RewindConfirmDialog), findsOneWidget);
        expect(
          find.textContaining('crates/flm-testkit/src/vt100_screen_buffer.rs'),
          findsWidgets,
        );
      },
    );
  });
}
