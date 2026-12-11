import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/presentation/resize_handle.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';

const double _kDesktopViewportWidth = 1600.0;
const double _kDesktopViewportHeight = 1000.0;
const double _kDragDelta = 60.0;

void main() {
  group('Workbench Multi-Pane & Navigation E2E Suite', () {
    testWidgets(
      'E2E: 3-column layout -> drag left handle -> drag right handle -> double-tap resets',
      (tester) async {
        tester.view.physicalSize = const Size(
          _kDesktopViewportWidth,
          _kDesktopViewportHeight,
        );
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final backend = MockBackendService.instant(seedConversations: true);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        // Verify all 3 columns are present on desktop chat route
        expect(find.byType(NavigationRail), findsOneWidget);
        expect(find.byType(ConversationRail), findsOneWidget);
        expect(find.byType(ChatScreen), findsOneWidget);
        expect(find.byType(DesktopInspector), findsOneWidget);

        final handles = find.byType(ResizeHandle);
        expect(handles, findsNWidgets(2));
        final leftHandle = handles.first;
        final rightHandle = handles.last;

        // Verify initial resting widths
        final initialRailBox = tester.renderObject<RenderBox>(
          find.byType(ConversationRail),
        );
        expect(
          initialRailBox.size.width,
          closeTo(LayoutConstants.railExpandedWidth, 0.5),
        );

        final initialInspectorBox = tester.renderObject<RenderBox>(
          find.byType(DesktopInspector),
        );
        expect(
          initialInspectorBox.size.width,
          closeTo(LayoutConstants.inspectorPanelWidth, 0.5),
        );

        // Drag left handle to expand conversation rail
        await tester.drag(leftHandle, const Offset(_kDragDelta, 0.0));
        await tester.pumpAndSettle();

        final expandedRailBox = tester.renderObject<RenderBox>(
          find.byType(ConversationRail),
        );
        expect(
          expandedRailBox.size.width,
          greaterThan(LayoutConstants.railExpandedWidth),
        );

        // Double-tap left handle to reset conversation rail
        await tester.tap(leftHandle);
        await tester.pump(const Duration(milliseconds: 50));
        await tester.tap(leftHandle);
        await tester.pumpAndSettle();

        final resetRailBox = tester.renderObject<RenderBox>(
          find.byType(ConversationRail),
        );
        expect(
          resetRailBox.size.width,
          closeTo(LayoutConstants.railExpandedWidth, 0.5),
        );

        // Drag right handle to expand inspector (dragging leftward increases width)
        await tester.drag(rightHandle, const Offset(-_kDragDelta, 0.0));
        await tester.pumpAndSettle();

        final expandedInspectorBox = tester.renderObject<RenderBox>(
          find.byType(DesktopInspector),
        );
        expect(
          expandedInspectorBox.size.width,
          greaterThan(LayoutConstants.inspectorPanelWidth),
        );

        // Double-tap right handle to reset inspector width
        await tester.tap(rightHandle);
        await tester.pump(const Duration(milliseconds: 50));
        await tester.tap(rightHandle);
        await tester.pumpAndSettle();

        final resetInspectorBox = tester.renderObject<RenderBox>(
          find.byType(DesktopInspector),
        );
        expect(
          resetInspectorBox.size.width,
          closeTo(LayoutConstants.inspectorPanelWidth, 0.5),
        );

        // Drag left handle far left past collapse threshold -> collapses ConversationRail & shows menu_rounded icon
        await tester.drag(leftHandle, const Offset(-220.0, 0.0));
        await tester.pumpAndSettle();
        expect(find.byType(ConversationRail), findsNothing);
        final leftRestoreBtn = find.byTooltip(StringConstants.openConvHistory);
        expect(leftRestoreBtn, findsOneWidget);

        // Tap left restore icon in AppBar -> restores ConversationRail
        await tester.tap(leftRestoreBtn);
        await tester.pumpAndSettle();
        expect(find.byType(ConversationRail), findsOneWidget);

        // Drag right handle far right past collapse threshold -> collapses DesktopInspector & shows the AppBar "Show workbench" toggle
        final updatedRightHandle = find.byType(ResizeHandle).last;
        await tester.drag(updatedRightHandle, const Offset(240.0, 0.0));
        await tester.pumpAndSettle();
        expect(find.byType(DesktopInspector), findsNothing);
        final rightRestoreBtn = find.byKey(
          const Key('chat_appbar_toggle_right_sidebar_button'),
        );
        expect(rightRestoreBtn, findsOneWidget);

        // Tap right restore icon in AppBar -> restores DesktopInspector
        await tester.tap(rightRestoreBtn);
        await tester.pumpAndSettle();
        expect(find.byType(DesktopInspector), findsOneWidget);
      },
    );

    testWidgets(
      'E2E: NavigationRail routing -> Models -> Settings -> Demo Mode toggle -> Back to Chats',
      (tester) async {
        tester.view.physicalSize = const Size(
          _kDesktopViewportWidth,
          _kDesktopViewportHeight,
        );
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final backend = MockBackendService.instant(seedConversations: true);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const FlmApp(),
          ),
        );
        await tester.pumpAndSettle();

        // Verify initial chat screen
        expect(find.byType(ChatScreen), findsOneWidget);

        final navRail = find.byType(NavigationRail);
        final filesNavBtn = find.descendant(
          of: navRail,
          matching: find.byIcon(Icons.folder_outlined),
        );
        final settingsNavBtn = find.descendant(
          of: navRail,
          matching: find.byIcon(Icons.settings_outlined),
        );
        final chatsNavBtn = find.descendant(
          of: navRail,
          matching: find.byIcon(Icons.chat_bubble_outline),
        );

        // Navigate to Files screen via NavigationRail icon
        await tester.tap(filesNavBtn);
        await tester.pumpAndSettle();

        expect(find.byType(ChatScreen), findsNothing);

        // Navigate to Settings screen via NavigationRail icon
        await tester.tap(settingsNavBtn);
        await tester.pumpAndSettle();

        expect(find.byType(SettingsScreen), findsOneWidget);

        // Select Developer category in Settings to access Demo Mode toggle
        await tester.tap(find.text('Developer'));
        await tester.pumpAndSettle();
        final demoSwitch = find.widgetWithText(
          SwitchListTile,
          'Offline Demo / Mock Mode',
        );
        expect(demoSwitch, findsOneWidget);

        // Toggle demo mode
        await tester.tap(demoSwitch);
        await tester.pumpAndSettle();

        // Return to Chats screen via NavigationRail icon
        await tester.tap(chatsNavBtn);
        await tester.pumpAndSettle();

        // Workbench 3-pane is restored
        expect(find.byType(ChatScreen), findsOneWidget);
        expect(find.byType(ConversationRail), findsOneWidget);
        expect(find.byType(DesktopInspector), findsOneWidget);
      },
    );
  });
}
