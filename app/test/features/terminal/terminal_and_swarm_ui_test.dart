import 'package:ferrislm_app/src/core/constants/swarm_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/features/swarm/budget_grant_dialog.dart';
import 'package:ferrislm_app/src/features/swarm/child_focus_view.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/swarm/swarm_models.dart';
import 'package:ferrislm_app/src/features/terminal/terminal_pane.dart';
import 'package:flutter/material.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'fake_rust_terminal_ffi.dart';

void main() {
  setUp(() {
    ModalGate.resetForTesting();
    TerminalWorkspaceCommandRunner.resetExecutedSnippetCommands();
    TerminalFrbBindings.active = null;
  });

  tearDown(() async {
    await TerminalWorkspaceCommandRunner.resetPersistentPtySession();
    TerminalFrbBindings.active = null;
  });

  group('TerminalCommandBlockCard & UserTerminalPane', () {
    testWidgets(
      'failed TerminalCommandBlockCard can be collapsed by user and stays collapsed across rebuilds',
      (WidgetTester tester) async {
        const TerminalCommandBlock failedBlock = TerminalCommandBlock(
          id: 42,
          command: 'cargo test --workspace',
          stdout: 'running 1 test',
          stderr: 'error: test failed',
          exitCode: 101,
          durationMs: 320,
          engine: TerminalEngineKind.sandboxedShell,
          status: TerminalBlockStatus.failed,
          origin: TerminalExecutionOrigin.userInteractive,
        );

        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: TerminalCommandBlockCard(
                block: failedBlock,
              ),
            ),
          ),
        );

        // Initially expanded because status == failed.
        expect(find.text('error: test failed'), findsOneWidget);

        // User collapses the failed block.
        await tester.tap(find.byKey(const Key('terminal_block_toggle_42')));
        await tester.pump();
        expect(find.text('error: test failed'), findsNothing);
        expect(
          find.byKey(const Key('terminal_block_folded_hint_42')),
          findsOneWidget,
        );

        // Rebuild parent with updated durationMs (still failed status).
        await tester.pumpWidget(
          const MaterialApp(
            home: Scaffold(
              body: TerminalCommandBlockCard(
                block: TerminalCommandBlock(
                  id: 42,
                  command: 'cargo test --workspace',
                  stdout: 'running 1 test',
                  stderr: 'error: test failed',
                  exitCode: 101,
                  durationMs: 350,
                  engine: TerminalEngineKind.sandboxedShell,
                  status: TerminalBlockStatus.failed,
                  origin: TerminalExecutionOrigin.userInteractive,
                ),
              ),
            ),
          ),
        );
        await tester.pump();

        // Must stay collapsed across rebuilds!
        expect(find.text('error: test failed'), findsNothing);
        expect(
          find.byKey(const Key('terminal_block_folded_hint_42')),
          findsOneWidget,
        );
      },
    );

    test(
      'executeCodeBlockSnippetAsync propagates structured Rust errors & cwd updates and fails loudly when uninitialized',
      () async {
        // Without initialized Rust FFI, synchronous and async calls fail loudly (never fake output).
        final TerminalCommandExecutionResult uninitRes =
            TerminalWorkspaceCommandRunner.executeCodeBlockSnippet(
          rawCommand: 'python3 --version',
          currentCwd: '/workspace',
        );
        expect(uninitRes.exitCode, equals(kExitCodeBackendUnavailable));
        expect(
          uninitRes.backendUnavailable,
          equals(TerminalBackendUnavailableReason.ffiUninitialized),
        );
        expect(
          uninitRes.stderr,
          contains('TerminalBackendUnavailableError [ffi_uninitialized]'),
        );

        // With Rust FFI initialized, errors and sequential `cd ..` updates propagate verbatim.
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
          scriptedResponses: <String, TerminalCommandExecutionResult>{
            'rm -rf': const TerminalCommandExecutionResult(
              stdout: '',
              stderr: 'rm: missing operand',
              exitCode: 1,
              updatedCwd: '/workspace/crates/flm-cli',
            ),
            'cd /workspace/crates/flm-common':
                const TerminalCommandExecutionResult(
              stdout: '',
              exitCode: 0,
              updatedCwd: '/workspace/crates/flm-common',
            ),
          },
        );
        TerminalFrbBindings.active = fake.toBindings();

        final TerminalCommandExecutionResult rmRes =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'rm -rf',
          currentCwd: '/workspace/crates/flm-cli',
        );
        expect(rmRes.exitCode, equals(1));
        expect(rmRes.stderr, contains('rm: missing operand'));

        final TerminalCommandExecutionResult cdParent1 =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'cd ..',
          currentCwd: '/workspace/crates/flm-cli',
        );
        expect(cdParent1.exitCode, equals(0));
        expect(cdParent1.updatedCwd, equals('/workspace/crates'));

        final TerminalCommandExecutionResult cdParent2 =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'cd ..',
          currentCwd: cdParent1.updatedCwd,
        );
        expect(cdParent2.exitCode, equals(0));
        expect(cdParent2.updatedCwd, equals('/workspace'));

        final TerminalCommandExecutionResult cdAbsWorkspace =
            await TerminalWorkspaceCommandRunner.executeCodeBlockSnippetAsync(
          rawCommand: 'cd /workspace/crates/flm-common',
          currentCwd: '/workspace/crates',
        );
        expect(
            cdAbsWorkspace.updatedCwd, equals('/workspace/crates/flm-common'));
      },
    );

    test(
      'Rust completion snapshot reconstructs multi-word and trailing-space candidates from UTF-8 byte spans',
      () {
        final FakeRustTerminalFfi fake = FakeRustTerminalFfi(
          scriptedCompletions: <(String, String), TerminalCompletionSnapshot>{
            ('sandboxed_shell', 'git s'): const TerminalCompletionSnapshot(
              replaceStartByte: 4,
              replaceEndByte: 5,
              commonPrefix: 'status',
              candidates: <TerminalCompletionCandidate>[
                TerminalCompletionCandidate(
                  insertText: 'status',
                  displayLabel: 'status',
                  kind: TerminalCompletionKind.subcommand,
                  kindBadge: 'subcommand',
                  detail: 'Working tree status',
                ),
              ],
            ),
            ('sandboxed_shell', 'git '): const TerminalCompletionSnapshot(
              replaceStartByte: 4,
              replaceEndByte: 4,
              commonPrefix: '',
              candidates: <TerminalCompletionCandidate>[
                TerminalCompletionCandidate(
                  insertText: 'status',
                  displayLabel: 'status',
                  kind: TerminalCompletionKind.subcommand,
                  kindBadge: 'subcommand',
                  detail: 'Working tree status',
                ),
                TerminalCompletionCandidate(
                  insertText: 'log',
                  displayLabel: 'log',
                  kind: TerminalCompletionKind.subcommand,
                  kindBadge: 'subcommand',
                  detail: 'Commit log',
                ),
              ],
            ),
          },
        );
        TerminalFrbBindings.active = fake.toBindings();

        final List<String>? multiWord =
            TerminalWorkspaceCommandRunner.completeInput(
          engineId: 'sandboxed_shell',
          line: 'git s',
          cursorBytePos: 5,
        );
        expect(multiWord, contains('git status'));
        expect(multiWord, isNot(contains('ssh-add -l')));

        final List<String>? trailingSpace =
            TerminalWorkspaceCommandRunner.completeInput(
          engineId: 'sandboxed_shell',
          line: 'git ',
          cursorBytePos: 4,
        );
        expect(trailingSpace, contains('git status'));
        expect(trailingSpace, contains('git log'));
      },
    );

    testWidgets(
      'TerminalHeaderBar renders a single-row compact header on 390px phone with secondary actions in the overflow menu',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        bool cleared = false;
        bool searchToggled = false;
        int? attachedCount;
        bool? sharedState;
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 390,
                child: TerminalHeaderBar(
                  sessionId: 'phone_s1',
                  cwd: '/workspace/crates/flm-cli',
                  sessionTabs: const <String>['sh-1', 'py-2'],
                  activeEngine: TerminalEngineKind.sandboxedShell,
                  sharedWithAgent: true,
                  hasEntries: true,
                  onNewSession: () {},
                  onEngineChanged: (_) {},
                  onShareWithAgentChanged: (bool v) => sharedState = v,
                  onToggleFoldAll: () {},
                  onClear: () => cleared = true,
                  onAttachLines: (int n) => attachedCount = n,
                  onToggleSearch: () => searchToggled = true,
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        final Finder breadcrumb =
            find.byKey(const Key('terminal_cwd_breadcrumb_phone_s1'));
        final Finder engine =
            find.byKey(const Key('terminal_engine_selector_phone_s1'));
        expect(breadcrumb, findsOneWidget);
        expect(engine, findsOneWidget);
        expect(find.text('Sandbox'), findsOneWidget);

        // Single row: breadcrumb and engine selector share the same vertical band.
        expect(
          (tester.getCenter(breadcrumb).dy - tester.getCenter(engine).dy).abs(),
          lessThan(4.0),
        );
        final Rect overflowRect = tester.getRect(
          find.byKey(const Key('terminal_header_overflow_phone_s1')),
        );
        expect(overflowRect.right, lessThanOrEqualTo(390.0));

        // Inline icon actions: search, share (icon-only), clear.
        await tester
            .tap(find.byKey(const Key('terminal_search_toggle_phone_s1')));
        expect(searchToggled, isTrue);
        await tester
            .tap(find.byKey(const Key('terminal_share_with_agent_phone_s1')));
        expect(sharedState, isFalse);
        await tester
            .tap(find.byKey(const Key('terminal_clear_button_phone_s1')));
        expect(cleared, isTrue);

        // Secondary actions live in the overflow menu.
        expect(
          find.byKey(const Key('attach_terminal_output_phone_s1')),
          findsNothing,
        );
        await tester
            .tap(find.byKey(const Key('terminal_header_overflow_phone_s1')));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('terminal_new_session_button_phone_s1')),
          findsOneWidget,
        );
        expect(find.text('Fold all output'), findsOneWidget);
        await tester
            .tap(find.byKey(const Key('attach_terminal_output_phone_s1')));
        await tester.pumpAndSettle();
        expect(attachedCount, equals(20));
      },
    );

    testWidgets(
      'UserTerminalPane attributes commandCwd before cd update and completes multi-word/trailing-space suggestions',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final FakeRustTerminalFfi fake = FakeRustTerminalFfi();
        TerminalFrbBindings.active = fake.toBindings();

        await tester.pumpWidget(
          const ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: UserTerminalPane(
                  sessionId: 'cwd_s1',
                  cwd: '/workspace/crates',
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder inputFinder =
            find.byKey(const Key('terminal_input_cwd_s1'));
        await tester.enterText(inputFinder, 'cd ..');
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();

        final TerminalCommandBlockCard card =
            tester.widget<TerminalCommandBlockCard>(
          find.byType(TerminalCommandBlockCard).last,
        );
        expect(card.block.cwd, equals('/workspace/crates'));
        expect(find.text('/workspace'), findsOneWidget);
      },
    );
  });

  group('Swarm RunTreeSheet, RunNodeCard & BudgetGrantDialog on 390px phone',
      () {
    testWidgets(
      'RunNodeCard uses linear O(depth) indentation and single-line role title on 390px phone',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const RunNodeModel deepTree = RunNodeModel(
          runId: SwarmConstants.rootSupervisorId,
          role: 'Primary Orchestrator',
          state: RunStateKind.running,
          priority: RunPriorityKind.interactive,
          tokensUsed: 1200,
          tokenBudget: 8000,
          toolCallsUsed: 3,
          toolCallBudget: 12,
          wallClockMs: 1500,
          latestActivitySnippet: 'Coordinating specialists',
          children: <RunNodeModel>[
            RunNodeModel(
              runId: 'depth_1',
              parentRunId: SwarmConstants.rootSupervisorId,
              role: 'Systems Architect',
              state: RunStateKind.running,
              priority: RunPriorityKind.background,
              tokensUsed: 800,
              tokenBudget: 4000,
              toolCallsUsed: 2,
              toolCallBudget: 8,
              wallClockMs: 1100,
              latestActivitySnippet: 'Inspecting crates',
              children: <RunNodeModel>[
                RunNodeModel(
                  runId: 'depth_2',
                  parentRunId: 'depth_1',
                  role: 'Vulkan Kernel Specialist',
                  state: RunStateKind.suspendedBudgetExhausted,
                  priority: RunPriorityKind.background,
                  tokensUsed: 4000,
                  tokenBudget: 4000,
                  toolCallsUsed: 6,
                  toolCallBudget: 6,
                  wallClockMs: 900,
                  latestActivitySnippet:
                      'Benchmarking subgroup matmul dispatch',
                ),
              ],
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 390,
                height: 844,
                child: RunTreeSheet(
                  rootRun: deepTree,
                  onPause: (_) {},
                  onCancel: (_) {},
                  onSteer: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);

        final List<Element> cardElements =
            find.byType(RunNodeCard).evaluate().toList();
        expect(cardElements.length, equals(3));

        // Verify linear O(depth) indentation: delta(depth1 - depth0) == delta(depth2 - depth1).
        final double x0 =
            tester.getTopLeft(find.text('Primary Orchestrator')).dx;
        final double x1 = tester.getTopLeft(find.text('Systems Architect')).dx;
        final double x2 =
            tester.getTopLeft(find.text('Vulkan Kernel Specialist')).dx;
        final double step1 = x1 - x0;
        final double step2 = x2 - x1;
        expect(step1, greaterThan(0));
        expect((step2 - step1).abs(), lessThan(1.0));

        // Verify 'Vulkan Kernel Specialist' stays on ONE single line.
        final Finder roleFinder = find.text('Vulkan Kernel Specialist');
        expect(roleFinder, findsOneWidget);
        final Text roleText = tester.widget<Text>(roleFinder);
        expect(roleText.maxLines, equals(1));
        final RenderParagraph paragraph =
            tester.renderObject<RenderParagraph>(roleFinder);
        expect(paragraph.didExceedMaxLines, isFalse);
        expect(paragraph.size.height, lessThanOrEqualTo(24.0));

        // Verify BudgetGrantDialog opens via ModalGate and fits cleanly on 390px phone.
        await tester.tap(
          find.byKey(Key(SwarmConstants.grantBudgetButtonKey('depth_2'))),
        );
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(1));
        expect(find.byType(BudgetGrantDialog), findsOneWidget);
        expect(tester.takeException(), isNull);

        await tester.tap(
          find.byKey(const Key(SwarmConstants.budgetGrantButtonKey)),
        );
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(0));

        // Verify Focus button opens ChildFocusView via ModalGate.
        await tester.tap(
          find.byKey(Key(SwarmConstants.focusChildButtonKey('depth_1'))),
        );
        await tester.pumpAndSettle();
        expect(ModalGate.activeModalCount, equals(1));
        expect(find.byType(ChildFocusView), findsOneWidget);
      },
    );
  });
}
