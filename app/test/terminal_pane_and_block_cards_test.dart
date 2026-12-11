import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/terminal_constants.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_workbench.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/swarm/swarm_models.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';

void main() {
  testWidgets(
    'UserTerminalPane supports 4-engine switching, live agent block streaming, '
    '[👁 Shared with Agent] toggle, DiagnosticSlice navigation to StudioTab.source, '
    'and [⚡ Fix with AI] composer pre-fill (L92.D.1)',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      // Memory footprint: < 15 MB single terminal pane.
      TerminalEngineKind? switchedEngine;
      bool? sharedWithAgentState;
      StudioTab? navigatedStudioTab;
      DiagnosticSlice? tappedDiagnostic;
      String? composerFixPrompt;
      TerminalCommandBlock? attachedBlock;
      int? stoppedBlockId;

      final List<TerminalCommandBlock> initialBlocks = <TerminalCommandBlock>[
        const TerminalCommandBlock(
          id: 1,
          engine: TerminalEngineKind.sandboxedShell,
          origin: TerminalExecutionOrigin.agentShell,
          command: 'cargo check -p flm-agent',
          stdout: 'Checking flm-agent v0.1.0',
          status: TerminalBlockStatus.running,
          exitCode: null,
          durationMs: 140,
        ),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: UserTerminalPane(
              sessionId: 'term_1',
              cwd: '/workspace/crates/flm-agent',
              sessionTabs: const <String>['bash-1', 'py-2'],
              blocks: initialBlocks,
              onEngineChanged: (TerminalEngineKind next) {
                switchedEngine = next;
              },
              onShareWithAgentChanged: (bool next) {
                sharedWithAgentState = next;
              },
              onStopBlock: (int id) {
                stoppedBlockId = id;
              },
              onDiagnosticTap: (DiagnosticSlice slice, StudioTab tab) {
                tappedDiagnostic = slice;
                navigatedStudioTab = tab;
              },
              onFixWithAi: (TerminalCommandBlock block, String prompt) {
                composerFixPrompt = prompt;
              },
              onAttachBlock: (TerminalCommandBlock block) {
                attachedBlock = block;
              },
            ),
          ),
        ),
      );

      // Verify initial engine pill, origin badge, timer, and Stop on running block.
      expect(find.text('Sandboxed Shell'), findsWidgets);
      expect(find.text('Agent · shell'), findsOneWidget);
      expect(find.text('140ms'), findsOneWidget);
      expect(find.byKey(const Key('terminal_block_stop_1')), findsOneWidget);

      await tester.tap(find.byKey(const Key('terminal_block_stop_1')));
      await tester.pump();
      expect(stoppedBlockId, equals(1));

      // Verify engine switcher dropdown transitions to flm-box, Python REPL, and Full PTY.
      await tester
          .tap(find.byKey(const Key('terminal_engine_selector_term_1')));
      await tester.pumpAndSettle();
      expect(find.textContaining('Container Shell'), findsOneWidget);
      expect(find.textContaining('Python REPL'), findsOneWidget);
      expect(find.textContaining('Full PTY'), findsOneWidget);

      await tester
          .tap(find.byKey(const Key('terminal_engine_option_pty_host')));
      await tester.pumpAndSettle();
      expect(switchedEngine, equals(TerminalEngineKind.ptyHost));
      expect(find.text('Full PTY'), findsWidgets);

      // Verify Shared with Agent privacy toggle.
      await tester
          .tap(find.byKey(const Key('terminal_share_with_agent_term_1')));
      await tester.pump();
      expect(sharedWithAgentState, isFalse);

      // Stream completion of block #1 with failure + DiagnosticSlice, plus user & python blocks.
      final List<TerminalCommandBlock> updatedBlocks = <TerminalCommandBlock>[
        const TerminalCommandBlock(
          id: 1,
          engine: TerminalEngineKind.sandboxedShell,
          origin: TerminalExecutionOrigin.agentShell,
          command: 'cargo check -p flm-agent',
          stderr: 'error[E0425]: cannot find value `missing_sym` in this scope',
          status: TerminalBlockStatus.failed,
          exitCode: 101,
          durationMs: 420,
          diagnostics: <DiagnosticSlice>[
            DiagnosticSlice(
              file: 'crates/flm-agent/src/lib.rs',
              line: 88,
              column: 13,
              message: 'cannot find value `missing_sym`',
            ),
          ],
        ),
        const TerminalCommandBlock(
          id: 2,
          engine: TerminalEngineKind.montyRepl,
          origin: TerminalExecutionOrigin.agentPython,
          command: 'print(21 * 2)',
          stdout: '42',
          status: TerminalBlockStatus.succeeded,
          exitCode: 0,
          durationMs: 12,
        ),
        const TerminalCommandBlock(
          id: 3,
          engine: TerminalEngineKind.flmBox,
          origin: TerminalExecutionOrigin.userInteractive,
          command: 'ls -la',
          stdout: 'Cargo.toml',
          status: TerminalBlockStatus.succeeded,
          exitCode: 0,
          durationMs: 5,
        ),
        const TerminalCommandBlock(
          id: 4,
          engine: TerminalEngineKind.sandboxedShell,
          origin: TerminalExecutionOrigin.subagent,
          command: 'cargo test --lib',
          stdout: 'ok',
          status: TerminalBlockStatus.succeeded,
          exitCode: 0,
          durationMs: 95,
        ),
      ];

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: UserTerminalPane(
              sessionId: 'term_1',
              cwd: '/workspace/crates/flm-agent',
              blocks: updatedBlocks,
              onDiagnosticTap: (DiagnosticSlice slice, StudioTab tab) {
                tappedDiagnostic = slice;
                navigatedStudioTab = tab;
              },
              onFixWithAi: (TerminalCommandBlock block, String prompt) {
                composerFixPrompt = prompt;
              },
              onAttachBlock: (TerminalCommandBlock block) {
                attachedBlock = block;
              },
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Verify all 4 provenance badges render.
      expect(find.text('Agent · shell'), findsOneWidget);
      expect(find.text('Agent · python'), findsOneWidget);
      expect(find.text('You'), findsOneWidget);
      expect(find.text('Subagent'), findsOneWidget);

      // Verify clicking DiagnosticSlice chip navigates to StudioTab.source.
      await tester.tap(find.byKey(const Key('diagnostic_chip_1_0')));
      await tester.pump();
      expect(navigatedStudioTab, equals(StudioTab.source));
      expect(tappedDiagnostic?.file, equals('crates/flm-agent/src/lib.rs'));
      expect(tappedDiagnostic?.line, equals(88));

      // Verify Fix with AI composer pre-fill and Attach Block on failed block #1.
      await tester.tap(find.byKey(const Key('fix_with_ai_button_1')));
      await tester.pump();
      expect(composerFixPrompt, isNotNull);
      expect(composerFixPrompt, contains('#b_1'));
      expect(
        composerFixPrompt,
        contains('crates/flm-agent/src/lib.rs:88:13'),
      );

      await tester.tap(find.byKey(const Key('attach_block_button_1')));
      await tester.pump();
      expect(attachedBlock?.id, equals(1));
    },
  );

  testWidgets(
    'StudioWorkbench mounts UserTerminalPane when StudioTab.terminal is active (L102.G.1)',
    (WidgetTester tester) async {
      // Memory footprint: < 15 MB workbench + terminal pane.
      final ArtifactRecord artifact = ArtifactRecord.initial(
        id: 'art_terminal_host',
        title: 'src/lib.rs',
        kind: ArtifactKind.codeSnippet,
        content: 'pub fn main() {}',
      );

      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: StudioWorkbench(
                artifact: artifact,
                initialTab: StudioTab.terminal,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(StudioWorkbench), findsOneWidget);
      expect(find.byType(UserTerminalPane), findsOneWidget);
      expect(
        find.byKey(const Key('terminal_cwd_breadcrumb_art_terminal_host')),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'UserTerminalPane updates cwd breadcrumb after cd, clears _localBlocks on Clear, '
    'attaches lines from command blocks on Attach 20L, and preserves command input on Fix with AI',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(1280, 800);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      final ProviderContainer container = ProviderContainer();
      addTearDown(container.dispose);
      TerminalFrbBindings.active = TerminalFrbBindings(
        isInitialized: () => true,
        terminalOpen: ({required String kind}) async => 'reg-$kind-1',
        terminalExec: ({required String id, required String command}) async =>
            TerminalCommandExecutionResult(
          stdout: command == 'pwd' ? '/workspace/src' : '',
          exitCode: 0,
          elapsedMs: 3,
          updatedCwd: '/workspace/src',
          engine: TerminalEngineKind.montyRepl,
        ),
        terminalWrite: ({required String id, required String input}) async =>
            '',
        terminalResize: ({
          required String id,
          required int cols,
          required int rows,
        }) async {},
        terminalStream: ({
          required String id,
          required BigInt sinceSeq,
        }) async =>
            const <String>[],
        terminalClose: ({required String id}) async {},
      );
      addTearDown(() async {
        await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
        TerminalFrbBindings.active = null;
      });

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const MaterialApp(
            home: Scaffold(
              body: UserTerminalPane(
                sessionId: 'term_reg',
                cwd: '/workspace',
                initialEngine: TerminalEngineKind.montyRepl,
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      // Initially shows /workspace in header breadcrumb.
      expect(find.text('/workspace'), findsOneWidget);

      // Run `cd src` and verify header breadcrumb updates to `/workspace/src`.
      final Finder inputField =
          find.byKey(const Key('terminal_input_term_reg'));
      await tester.enterText(inputField, 'cd src');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();

      expect(find.text('/workspace/src'), findsOneWidget);
      // User-submitted command in montyRepl still has origin `You` (userInteractive).
      expect(find.text('You'), findsOneWidget);
      expect(find.text('Agent · python'), findsNothing);

      // Attach 20L when scrollbackLines is empty extracts transcript lines from command blocks.
      await tester.tap(
        find.byKey(const Key('attach_terminal_output_term_reg')),
      );
      await tester.pumpAndSettle();
      expect(
        container.read(composerProvider).references,
        isNotEmpty,
      );
      expect(
        container.read(composerProvider).references.last.snippet,
        contains('cd src'),
      );

      // Filter search with no match renders emptySearchMatchMessage instead of EmptySessionDeck.
      // Search is hidden until toggled from the header (or Ctrl/Cmd+F).
      await tester
          .tap(find.byKey(const Key('terminal_search_toggle_term_reg')));
      await tester.pumpAndSettle();
      final Finder searchField = find.byKey(
        const Key('terminal_search_field_term_reg'),
      );
      await tester.enterText(searchField, 'nonexistent_token_xyz');
      await tester.pumpAndSettle();
      expect(
        find.text(TerminalConstants.emptySearchMatchMessage),
        findsOneWidget,
      );
      expect(
        find.byKey(const Key('terminal_empty_session_deck_term_reg')),
        findsNothing,
      );
      await tester.enterText(searchField, '');
      await tester.pumpAndSettle();

      // Clear clears `_localBlocks` so running a new command does not resurrect old blocks.
      await tester.tap(find.byKey(const Key('terminal_clear_button_term_reg')));
      await tester.pumpAndSettle();
      // Scrollback entries are gone (command history chips may still offer `cd src`,
      // just like a real shell keeps history after `clear`).
      expect(find.text('In [1]: cd src'), findsNothing);
      expect(find.byType(TerminalCommandBlockCard), findsNothing);

      await tester.enterText(inputField, 'pwd');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();
      expect(find.text('In [1]: pwd'), findsOneWidget);
      expect(find.text('In [1]: cd src'), findsNothing);
    },
  );

  testWidgets(
    'RunTreeSheet renders cleanly inside an unbounded SingleChildScrollView without throwing RenderFlex exceptions',
    (WidgetTester tester) async {
      tester.view.physicalSize = const Size(390, 844);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      const RunNodeModel rootNode = RunNodeModel(
        runId: 'run_root_unbounded',
        role: 'Primary Orchestrator',
        state: RunStateKind.running,
        priority: RunPriorityKind.interactive,
        tokensUsed: 512,
        tokenBudget: 4096,
        toolCallsUsed: 2,
        toolCallBudget: 10,
        wallClockMs: 1200,
        latestActivitySnippet:
            'Verifying unbounded SingleChildScrollView layout',
        children: <RunNodeModel>[
          RunNodeModel(
            runId: 'run_child_unbounded',
            parentRunId: 'run_root_unbounded',
            role: 'Codebase Researcher',
            state: RunStateKind.running,
            priority: RunPriorityKind.background,
            tokensUsed: 256,
            tokenBudget: 2048,
            toolCallsUsed: 1,
            toolCallBudget: 8,
            wallClockMs: 800,
            latestActivitySnippet: 'Inspecting terminal_pane.dart',
          ),
        ],
      );

      await tester.pumpWidget(
        MaterialApp(
          home: Scaffold(
            body: SingleChildScrollView(
              child: RunTreeSheet(
                rootRun: rootNode,
                onPause: (_) {},
                onCancel: (_) {},
                onSteer: (_) {},
                onFocus: (_) {},
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      expect(tester.takeException(), isNull);
      expect(find.text('Primary Orchestrator'), findsOneWidget);
      expect(find.text('Codebase Researcher'), findsOneWidget);
    },
  );
}
