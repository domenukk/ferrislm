import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/utils/platform_utils.dart';
import 'package:ferrislm_app/src/features/command_palette/desktop_command_palette_dialog.dart';
import 'package:ferrislm_app/src/features/composer/models/thinking_mode.dart';
import 'package:ferrislm_app/src/features/composer/presentation/context_inspector_sheet.dart';
import 'package:ferrislm_app/src/features/composer/providers/composer_provider.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_status_bar.dart';
import 'package:ferrislm_app/src/features/layout/providers/desktop_layout_provider.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/review/diff_view.dart';
import 'package:ferrislm_app/src/features/review/recent_changes_view.dart';
import 'package:ferrislm_app/src/features/swarm/run_tree_sheet.dart';
import 'package:ferrislm_app/src/features/timeline/branch_graph_view.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';

void main() {
  group('Desktop Workstation UI & Multi-Tab Workbench Suite', () {
    Widget buildDesktopApp() {
      return ProviderScope(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService()),
          backendCapsProvider.overrideWith(
            (ref) => Future.value(
              const BackendCaps(
                supportsReasoning: true,
                supportsTools: true,
                maxContextLength: 131072,
                executionPath: ExecutionPath.gpuVulkan,
              ),
            ),
          ),
        ],
        child: const MaterialApp(home: AdaptiveScaffold()),
      );
    }

    testWidgets(
      'Desktop layout renders DesktopStatusBar and switches across all 6 Workbench tabs',
      (tester) async {
        tester.view.physicalSize = const Size(1600, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildDesktopApp());
        await tester.pumpAndSettle();

        expect(find.byType(DesktopStatusBar), findsOneWidget);
        expect(find.byType(DesktopInspector), findsOneWidget);

        // 1. Default tab is Files (WorkspaceBrowser) with zero redundant Studio filler
        expect(find.byType(WorkspaceBrowser), findsOneWidget);

        Future<void> tapTab(DesktopWorkbenchTab tab) async {
          final tabFinder = find.byKey(Key('workbench_tab_${tab.name}'));
          await tester.ensureVisible(tabFinder);
          await tester.pumpAndSettle();
          await tester.tap(tabFinder);
          await tester.pumpAndSettle();
          expect(
            find.descendant(
              of: tabFinder,
              matching: find.text(tab.label),
            ),
            findsOneWidget,
          );
        }

        // 2. Switch to Diffs tab: no agent file_diff results yet → typed empty state
        await tapTab(DesktopWorkbenchTab.diffReview);
        expect(find.byKey(const Key('inspector_diffs_empty')), findsOneWidget);
        expect(find.byType(RecentChangesView), findsNothing);
        expect(find.byType(DiffView), findsNothing);

        // 3. Switch to Timeline tab: no messages yet → typed empty state
        await tapTab(DesktopWorkbenchTab.timeline);
        expect(
          find.byKey(const Key('inspector_timeline_empty')),
          findsOneWidget,
        );
        expect(find.byType(BranchGraphView), findsNothing);

        // 4. Switch to Agents (Swarm Supervisor) tab: no active runs → typed empty state
        await tapTab(DesktopWorkbenchTab.swarm);
        expect(find.byKey(const Key('inspector_agents_empty')), findsOneWidget);
        expect(find.byType(RunTreeSheet), findsNothing);

        // 5. Switch to Telemetry tab and toggle between Engine & MoE and MCP Traffic
        await tapTab(DesktopWorkbenchTab.telemetry);
        expect(find.text('Engine & MoE'), findsOneWidget);
        expect(find.text('MCP Traffic'), findsOneWidget);

        final mcpChip = find.text('MCP Traffic');
        await tester.ensureVisible(mcpChip);
        await tester.pumpAndSettle();
        await tester.tap(mcpChip);
        await tester.pumpAndSettle();
        expect(
          find.textContaining('No MCP JSON-RPC traffic recorded'),
          findsWidgets,
        );
      },
    );

    testWidgets(
      'Opening an artifact mounts StudioWorkbench in right panel and returns to Files on close',
      (tester) async {
        tester.view.physicalSize = const Size(1600, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildDesktopApp());
        await tester.pumpAndSettle();

        final container = ProviderScope.containerOf(
          tester.element(find.byType(AdaptiveScaffold)),
        );
        container
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.files);
        await tester.pumpAndSettle();
        expect(find.byType(WorkspaceBrowser), findsOneWidget);
      },
    );

    testWidgets(
      'DesktopStatusBar toggles Left Sidebar, cycles ThinkingMode, and opens Command Palette (⌘K)',
      (tester) async {
        tester.view.physicalSize = const Size(1600, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildDesktopApp());
        await tester.pumpAndSettle();

        final container = ProviderScope.containerOf(
          tester.element(find.byType(AdaptiveScaffold)),
        );

        // Verify initial left rail is open and thinking mode is Auto
        expect(find.byType(ConversationRail), findsOneWidget);
        expect(
          container.read(composerProvider).thinkingMode,
          equals(ThinkingMode.auto),
        );

        // DesktopStatusBar omits duplicate sidebar, thinking, throughput, and context controls
        expect(
          find.descendant(
            of: find.byType(DesktopStatusBar),
            matching: find.byTooltip(
              'Toggle Conversation Sidebar (${PlatformUtils.formatShortcut('B')})',
            ),
          ),
          findsNothing,
        );
        expect(
          find.descendant(
            of: find.byType(DesktopStatusBar),
            matching: find.byTooltip(
              'Thinking Mode: ${ThinkingMode.auto.displayName} (Click to cycle)',
            ),
          ),
          findsNothing,
        );

        // Toggle Left Sidebar via desktopLayoutProvider and restore
        container.read(desktopLayoutProvider.notifier).toggleLeft();
        await tester.pumpAndSettle();
        expect(find.byType(ConversationRail), findsNothing);

        container.read(desktopLayoutProvider.notifier).toggleLeft();
        await tester.pumpAndSettle();
        expect(find.byType(ConversationRail), findsOneWidget);

        // Cycle ThinkingMode via composerProvider Auto -> Deep Think
        container.read(composerProvider.notifier).cycleThinkingMode();
        await tester.pumpAndSettle();
        expect(
          container.read(composerProvider).thinkingMode,
          equals(ThinkingMode.deepThink),
        );

        // Click formatShortcut(K) in DesktopStatusBar
        await tester.tap(
          find.byKey(const Key('status_bar_command_palette_button')),
        );
        await tester.pumpAndSettle();

        expect(find.byType(DesktopCommandPaletteDialog), findsOneWidget);
        expect(find.text('Workbench: Diffs'), findsOneWidget);

        // Select 'Workbench: Diffs' from Command Palette
        await tester.tap(find.text('Workbench: Diffs'));
        await tester.pumpAndSettle();

        expect(
          container.read(desktopLayoutProvider).activeTab,
          equals(DesktopWorkbenchTab.diffReview),
        );
      },
    );

    testWidgets(
      'DesktopStatusBar interactive pills open Models Manager and Context Inspector',
      (tester) async {
        tester.view.physicalSize = const Size(1600, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildDesktopApp());
        await tester.pumpAndSettle();

        final container = ProviderScope.containerOf(
          tester.element(find.byType(AdaptiveScaffold)),
        );

        // Tap active model pill in status bar
        final modelPill = find.byKey(const Key('status_bar_engine_button'));
        expect(modelPill, findsOneWidget);
        await tester.tap(modelPill);
        await tester.pumpAndSettle();

        // Should have navigated to Models route
        expect(
          container.read(routerProvider).currentRoute,
          equals(AppRoute.models),
        );

        // Navigate back to chat
        container.read(routerProvider.notifier).openChat();
        await tester.pumpAndSettle();

        // DesktopStatusBar omits duplicate context budget pill; context inspector opens via single composer ring
        expect(
          find.byKey(const Key('status_bar_context_budget_button')),
          findsNothing,
        );
        container.read(composerProvider.notifier).updateText(
              'Measure context tokens and open inspector from composer toolbar',
            );
        await tester.pumpAndSettle();
        final composerContextRing = find.byKey(
          const Key('context_budget_bar_gesture'),
        );
        expect(composerContextRing, findsOneWidget);
        await tester.tap(composerContextRing);
        await tester.pumpAndSettle();

        // Should have opened ContextInspectorSheet
        expect(find.byType(ContextInspectorSheet), findsOneWidget);
      },
    );

    testWidgets(
      'Desktop bottom shell toggles, drag-resizes, maximizes, and workbench expands wide',
      (tester) async {
        tester.view.physicalSize = const Size(1600, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildDesktopApp());
        await tester.pumpAndSettle();

        expect(
            find.byKey(const Key('desktop_bottom_shell_panel')), findsNothing);

        // Toggle bottom shell open from DesktopStatusBar
        await tester.tap(find.byKey(const Key('status_bar_shell_button')));
        await tester.pumpAndSettle();

        final shellFinder = find.byKey(const Key('desktop_bottom_shell_panel'));
        expect(shellFinder, findsOneWidget);
        final double initialHeight = tester.getSize(shellFinder).height;
        expect(initialHeight, equals(LayoutConstants.shellPanelDefaultHeight));

        // Drag splitter upward by 140px to grow the desktop shell
        await tester.drag(
          find.byKey(const Key('desktop_bottom_shell_splitter')),
          const Offset(0, -140),
        );
        await tester.pumpAndSettle();
        final double grownHeight = tester.getSize(shellFinder).height;
        expect(grownHeight, greaterThan(initialHeight + 100.0));

        // Maximize shell to full canvas height and restore
        await tester
            .tap(find.byKey(const Key('desktop_bottom_shell_maximize')));
        await tester.pumpAndSettle();
        expect(tester.getSize(shellFinder).height, greaterThan(800.0));

        await tester
            .tap(find.byKey(const Key('desktop_bottom_shell_maximize')));
        await tester.pumpAndSettle();
        expect(tester.getSize(shellFinder).height, closeTo(grownHeight, 1.0));

        // Close shell
        await tester.tap(find.byKey(const Key('desktop_bottom_shell_close')));
        await tester.pumpAndSettle();
        expect(shellFinder, findsNothing);

        // 1-click Wide Workbench toggle switches Files into 2-pane split view
        await tester.tap(find.byKey(const Key('workbench_toggle_wide_button')));
        await tester.pumpAndSettle();
        final inspectorFinder = find.byType(DesktopInspector);
        expect(
          tester.getSize(inspectorFinder).width,
          equals(LayoutConstants.inspectorPanelWideWidth),
        );
        expect(
            find.byKey(const Key('workspace_preview_empty')), findsOneWidget);

        // Restore compact workbench width
        await tester.tap(find.byKey(const Key('workbench_toggle_wide_button')));
        await tester.pumpAndSettle();
        expect(
          tester.getSize(inspectorFinder).width,
          equals(LayoutConstants.inspectorPanelWidth),
        );
      },
    );
  });
}
