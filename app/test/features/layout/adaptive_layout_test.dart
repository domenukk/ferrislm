import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/presentation/resize_handle.dart';
import 'package:ferrislm_app/src/features/layout/presentation/shortcuts_help_dialog.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

void main() {
  group('L18.16 Adaptive Layouts & A11y Tests', () {
    testWidgets(
      'Phone layout (< 600 dp) renders 1-pane with BottomNavigationBar',
      (tester) async {
        tester.view.physicalSize = const Size(400, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              backendCapsProvider.overrideWith(
                (ref) => Future.value(
                  const BackendCaps(
                    supportsReasoning: true,
                    supportsTools: true,
                    maxContextLength: 4096,
                    executionPath: ExecutionPath.gpuVulkan,
                  ),
                ),
              ),
            ],
            child: const MaterialApp(home: AdaptiveScaffold()),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(NavigationBar), findsOneWidget);
        expect(find.byType(NavigationRail), findsNothing);
        expect(find.byType(ConversationRail), findsNothing);
        expect(find.byType(ChatScreen), findsOneWidget);
      },
    );

    testWidgets(
      'Tablet layout (600-1024 dp) renders 2-pane with NavigationRail',
      (tester) async {
        tester.view.physicalSize = const Size(800, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              backendCapsProvider.overrideWith(
                (ref) => Future.value(
                  const BackendCaps(
                    supportsReasoning: true,
                    supportsTools: true,
                    maxContextLength: 4096,
                    executionPath: ExecutionPath.gpuVulkan,
                  ),
                ),
              ),
            ],
            child: const MaterialApp(home: AdaptiveScaffold()),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(NavigationBar), findsNothing);
        expect(find.byType(NavigationRail), findsOneWidget);
        expect(find.byType(ChatScreen), findsOneWidget);
        // On Tablet, ConversationRail is in a slide-over Drawer to avoid the wide double-sidebar wall
        expect(find.byType(ConversationRail), findsNothing);
        await tester.tap(find.byTooltip(StringConstants.openConvHistory));
        await tester.pumpAndSettle();
        expect(find.byType(ConversationRail), findsOneWidget);
      },
    );

    testWidgets('Desktop layout (>= 1024 dp) renders 3-pane with Inspector', (
      tester,
    ) async {
      tester.view.physicalSize = const Size(1400, 1000);
      tester.view.devicePixelRatio = 1.0;
      addTearDown(() {
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      });

      await tester.pumpWidget(
        ProviderScope(
          overrides: [
            backendServiceProvider.overrideWithValue(MockBackendService()),
            backendCapsProvider.overrideWith(
              (ref) => Future.value(
                const BackendCaps(
                  supportsReasoning: true,
                  supportsTools: true,
                  maxContextLength: 4096,
                  executionPath: ExecutionPath.gpuVulkan,
                ),
              ),
            ),
          ],
          child: const MaterialApp(home: AdaptiveScaffold()),
        ),
      );
      await tester.pumpAndSettle();

      expect(find.byType(NavigationRail), findsOneWidget);
      expect(find.byType(ConversationRail), findsOneWidget);
      expect(find.byType(ChatScreen), findsOneWidget);
      expect(find.text(StringConstants.appTitle), findsWidgets);
    });

    testWidgets(
      'Desktop layout left and right panels are resizable via drag handles',
      (tester) async {
        tester.view.physicalSize = const Size(1400, 1000);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
              backendCapsProvider.overrideWith(
                (ref) => Future.value(
                  const BackendCaps(
                    supportsReasoning: true,
                    supportsTools: true,
                    maxContextLength: 4096,
                    executionPath: ExecutionPath.gpuVulkan,
                  ),
                ),
              ),
            ],
            child: const MaterialApp(home: AdaptiveScaffold()),
          ),
        );
        await tester.pumpAndSettle();

        final resizeHandles = find.byType(ResizeHandle);
        expect(resizeHandles, findsNWidgets(2));

        // Initial left rail width is default (280)
        final railFinder = find.byType(ConversationRail);
        expect(
          tester.getSize(railFinder).width,
          equals(LayoutConstants.railExpandedWidth),
        );

        // Initial right inspector width is default (320)
        final inspectorFinder = find.byType(DesktopInspector);
        expect(
          tester.getSize(inspectorFinder).width,
          equals(LayoutConstants.inspectorPanelWidth),
        );

        // Drag left handle to the right (should increase width)
        await tester.drag(resizeHandles.first, const Offset(60, 0));
        await tester.pumpAndSettle();
        expect(
          tester.getSize(railFinder).width,
          greaterThan(LayoutConstants.railExpandedWidth),
        );

        // Drag left handle beyond max limit (should clamp to railMaxWidth)
        await tester.drag(resizeHandles.first, const Offset(500, 0));
        await tester.pumpAndSettle();
        expect(
          tester.getSize(railFinder).width,
          equals(LayoutConstants.railMaxWidth),
        );

        // Double tap left handle to reset
        await tester.tap(resizeHandles.first);
        await tester.pump(const Duration(milliseconds: 50));
        await tester.tap(resizeHandles.first);
        await tester.pumpAndSettle();
        expect(
          tester.getSize(railFinder).width,
          equals(LayoutConstants.railExpandedWidth),
        );

        // Drag left handle to the left by a moderate amount (-115 offset -> ~95px delta after touch slop -> 185px width,
        // which is between railCollapseThreshold 140 and railMinWidth 200).
        // On drag release, it should snap back to railMinWidth (200)
        await tester.drag(resizeHandles.first, const Offset(-115, 0));
        await tester.pumpAndSettle();
        expect(
          tester.getSize(railFinder).width,
          equals(LayoutConstants.railMinWidth),
        );

        // Drag left handle far to the left past railCollapseThreshold (< 140) -> should collapse ConversationRail!
        await tester.drag(resizeHandles.first, const Offset(-120, 0));
        await tester.pumpAndSettle();
        expect(find.byType(ConversationRail), findsNothing);

        // When collapsed on desktop, AppBar shows the phone-parity menu_rounded un-collapse icon
        final leftUncollapseBtn = find.byTooltip(
          StringConstants.openConvHistory,
        );
        expect(leftUncollapseBtn, findsOneWidget);

        // Clicking the un-collapse icon restores ConversationRail to railExpandedWidth (280)
        await tester.tap(leftUncollapseBtn);
        await tester.pumpAndSettle();
        expect(find.byType(ConversationRail), findsOneWidget);
        expect(
          tester.getSize(find.byType(ConversationRail)).width,
          equals(LayoutConstants.railExpandedWidth),
        );

        // Drag right handle to the left (should increase inspector width)
        await tester.drag(resizeHandles.last, const Offset(-60, 0));
        await tester.pumpAndSettle();
        expect(
          tester.getSize(inspectorFinder).width,
          greaterThan(LayoutConstants.inspectorPanelWidth),
        );

        // Drag right handle far left beyond max limit (clamps to preserve minDesktopCenterWidth and inspectorPanelMaxWidth)
        const double expectedMaxRight = 1400.0 -
            LayoutConstants.railCompactNavWidth -
            LayoutConstants.railExpandedWidth -
            LayoutConstants.minDesktopCenterWidth;
        await tester.drag(resizeHandles.last, const Offset(-500, 0));
        await tester.pumpAndSettle();
        expect(
          tester.getSize(inspectorFinder).width,
          equals(
            expectedMaxRight.clamp(
              LayoutConstants.inspectorPanelMinWidth,
              LayoutConstants.inspectorPanelMaxWidth,
            ),
          ),
        );

        // Double tap right handle to reset
        await tester.tap(resizeHandles.last);
        await tester.pump(const Duration(milliseconds: 50));
        await tester.tap(resizeHandles.last);
        await tester.pumpAndSettle();
        expect(
          tester.getSize(inspectorFinder).width,
          equals(LayoutConstants.inspectorPanelWidth),
        );

        // Drag right handle moderately right (Offset(160, 0) -> ~140px delta after touch slop -> 220px width,
        // which is between inspectorCollapseThreshold 160 and inspectorPanelMinWidth 240).
        // On drag release, it should snap back to inspectorPanelMinWidth (240)
        await tester.drag(resizeHandles.last, const Offset(160, 0));
        await tester.pumpAndSettle();
        expect(
          tester.getSize(inspectorFinder).width,
          equals(LayoutConstants.inspectorPanelMinWidth),
        );

        // Drag right handle far right past inspectorCollapseThreshold (< 160) -> should collapse DesktopInspector!
        await tester.drag(resizeHandles.last, const Offset(130, 0));
        await tester.pumpAndSettle();
        expect(find.byType(DesktopInspector), findsNothing);

        // When collapsed on desktop, AppBar actions show the info_outline_rounded un-collapse icon
        final rightUncollapseBtn = find.byTooltip(
          StringConstants.openModelInspector,
        );
        expect(rightUncollapseBtn, findsOneWidget);

        // Clicking the un-collapse icon restores DesktopInspector to inspectorPanelWidth (320)
        await tester.tap(rightUncollapseBtn);
        await tester.pumpAndSettle();
        expect(find.byType(DesktopInspector), findsOneWidget);
        expect(
          tester.getSize(find.byType(DesktopInspector)).width,
          equals(LayoutConstants.inspectorPanelWidth),
        );
      },
    );

    testWidgets('ShortcutsHelpDialog renders keyboard shortcut mappings', (
      tester,
    ) async {
      await tester.pumpWidget(
        ProviderScope(
          child: MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (ctx) => FilledButton(
                  onPressed: () => ShortcutsHelpDialog.show(ctx),
                  child: const Text('Open Shortcuts'),
                ),
              ),
            ),
          ),
        ),
      );
      await tester.pumpAndSettle();

      await tester.tap(find.text('Open Shortcuts'));
      await tester.pumpAndSettle();

      expect(
        find.text(StringConstants.dialogTitleKeyboardShortcuts),
        findsOneWidget,
      );
      expect(find.text('Start new conversation'), findsOneWidget);
      expect(find.text('Open Command Palette'), findsOneWidget);
      expect(
        find.text('Search conversations & transcript'),
        findsOneWidget,
      );
      expect(
        find.text('Show keyboard shortcuts reference'),
        findsOneWidget,
      );
    });
  });
}
