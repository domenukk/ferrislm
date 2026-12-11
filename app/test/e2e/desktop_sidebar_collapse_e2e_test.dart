import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/message_bubble.dart';
import 'package:ferrislm_app/src/features/composer/presentation/chat_composer.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/presentation/resize_handle.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';

const double _kDesktopWidth = 1440.0;
const double _kDesktopHeight = 900.0;

Future<void> _pumpFrames(WidgetTester tester, {int frames = 30}) async {
  for (var i = 0; i < frames; i++) {
    await tester.pump(const Duration(milliseconds: 16));
  }
}

void main() {
  group(
    'Desktop Sidebar Drag-to-Collapse & Phone-Parity Un-Collapse E2E Suite',
    () {
      testWidgets(
        'E2E: Left & Right sidebars snap back when released above threshold and collapse when dragged past threshold',
        (tester) async {
          tester.view.physicalSize = const Size(
            _kDesktopWidth,
            _kDesktopHeight,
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

          // Verify initial 3-pane desktop layout
          expect(find.byType(ConversationRail), findsOneWidget);
          expect(find.byType(DesktopInspector), findsOneWidget);
          expect(find.byTooltip(StringConstants.openConvHistory), findsNothing);
          expect(
            find.byTooltip(StringConstants.openModelInspector),
            findsNothing,
          );

          final handles = find.byType(ResizeHandle);
          expect(handles, findsNWidgets(2));

          // 1. Drag left sidebar slightly below minWidth (280 -> ~185px, above threshold 140px)
          // On drag release, it must snap back to railMinWidth (200px)
          await tester.drag(handles.first, const Offset(-115.0, 0.0));
          await tester.pumpAndSettle();
          expect(find.byType(ConversationRail), findsOneWidget);
          expect(
            tester.getSize(find.byType(ConversationRail)).width,
            equals(LayoutConstants.railMinWidth),
          );

          // 2. Drag left sidebar past railCollapseThreshold (< 140px) -> collapses ConversationRail
          await tester.drag(handles.first, const Offset(-120.0, 0.0));
          await tester.pumpAndSettle();
          expect(find.byType(ConversationRail), findsNothing);

          // Phone-parity hamburger button (Icons.menu_rounded) appears in AppBar.leading
          final leftUncollapseBtn = find.byTooltip(
            StringConstants.openConvHistory,
          );
          expect(leftUncollapseBtn, findsOneWidget);

          // 3. Drag right sidebar slightly below minWidth (360 -> ~220px, above threshold 160px)
          // Note: since left handle is gone, the remaining handle is the right handle
          expect(find.byType(ResizeHandle), findsOneWidget);
          final rightHandle = find.byType(ResizeHandle).first;
          await tester.drag(rightHandle, const Offset(160.0, 0.0));
          await tester.pumpAndSettle();
          expect(find.byType(DesktopInspector), findsOneWidget);
          expect(
            tester.getSize(find.byType(DesktopInspector)).width,
            equals(LayoutConstants.inspectorPanelMinWidth),
          );

          // 4. Drag right sidebar past inspectorCollapseThreshold (< 160px) -> collapses DesktopInspector
          await tester.drag(rightHandle, const Offset(130.0, 0.0));
          await tester.pumpAndSettle();
          expect(find.byType(DesktopInspector), findsNothing);
          expect(find.byType(ResizeHandle), findsNothing);

          // Right un-collapse button ("Show workbench") appears in AppBar.actions
          final rightUncollapseBtn = find.byTooltip(
            StringConstants.openModelInspector,
          );
          expect(rightUncollapseBtn, findsOneWidget);
          expect(
            find.byKey(const Key('chat_appbar_toggle_right_sidebar_button')),
            findsOneWidget,
          );

          // Both un-collapse buttons are simultaneously visible in Focus Mode
          expect(leftUncollapseBtn, findsOneWidget);
          expect(rightUncollapseBtn, findsOneWidget);

          // 5. Click left un-collapse button -> restores ConversationRail to railExpandedWidth (280px)
          await tester.tap(leftUncollapseBtn);
          await tester.pumpAndSettle();
          expect(find.byType(ConversationRail), findsOneWidget);
          expect(
            tester.getSize(find.byType(ConversationRail)).width,
            equals(LayoutConstants.railExpandedWidth),
          );
          expect(find.byTooltip(StringConstants.openConvHistory), findsNothing);

          // 6. Click right un-collapse button -> restores DesktopInspector to inspectorPanelWidth (320px)
          await tester.tap(rightUncollapseBtn);
          await tester.pumpAndSettle();
          expect(find.byType(DesktopInspector), findsOneWidget);
          expect(
            tester.getSize(find.byType(DesktopInspector)).width,
            equals(LayoutConstants.inspectorPanelWidth),
          );
          expect(
            find.byTooltip(StringConstants.openModelInspector),
            findsNothing,
          );
        },
      );

      testWidgets(
        'E2E: Focus Mode (both sidebars collapsed) supports full chat turn lifecycle and preserves state across routes',
        (tester) async {
          tester.view.physicalSize = const Size(
            _kDesktopWidth,
            _kDesktopHeight,
          );
          tester.view.devicePixelRatio = 1.0;
          addTearDown(tester.view.resetPhysicalSize);
          addTearDown(tester.view.resetDevicePixelRatio);

          final backend = MockBackendService.instant();

          await tester.pumpWidget(
            ProviderScope(
              overrides: [backendServiceProvider.overrideWithValue(backend)],
              child: const FlmApp(),
            ),
          );
          await tester.pumpAndSettle();

          // Collapse both left and right sidebars via drag handles
          final handles = find.byType(ResizeHandle);
          await tester.drag(handles.first, const Offset(-220.0, 0.0));
          await tester.pumpAndSettle();

          expect(find.byType(ResizeHandle), findsOneWidget);
          final remainingHandle = find.byType(ResizeHandle).first;
          await tester.drag(remainingHandle, const Offset(240.0, 0.0));
          await tester.pumpAndSettle();

          // Verify Focus Mode active: zero sidebars, both AppBar un-collapse buttons present
          expect(find.byType(ConversationRail), findsNothing);
          expect(find.byType(DesktopInspector), findsNothing);
          expect(
            find.byTooltip(StringConstants.openConvHistory),
            findsOneWidget,
          );
          expect(
            find.byTooltip(StringConstants.openModelInspector),
            findsOneWidget,
          );

          // Send a message while in Focus Mode
          final composerInput = find.descendant(
            of: find.byType(ChatComposer),
            matching: find.byType(TextField),
          );
          await tester.enterText(
            composerInput,
            'Explain sparse MoE routing while in Focus Mode',
          );
          await tester.pump();
          await tester.tap(find.byTooltip(StringConstants.send));

          await _pumpFrames(tester, frames: 45);
          await tester.pumpAndSettle();

          // Verify user and assistant messages rendered cleanly in Focus Mode
          expect(find.byType(MessageBubble), findsNWidgets(2));
          expect(
            find.descendant(
              of: find.byType(MessageBubble),
              matching: find.text(
                'Explain sparse MoE routing while in Focus Mode',
              ),
            ),
            findsOneWidget,
          );

          // Navigate to Files route and Settings route via NavigationRail
          final navRail = find.byType(NavigationRail);
          await tester.tap(
            find.descendant(
              of: navRail,
              matching: find.byIcon(Icons.folder_outlined),
            ),
          );
          await tester.pumpAndSettle();
          expect(find.byType(ChatScreen), findsNothing);

          await tester.tap(
            find.descendant(
              of: navRail,
              matching: find.byIcon(Icons.settings_outlined),
            ),
          );
          await tester.pumpAndSettle();
          expect(find.byType(SettingsScreen), findsOneWidget);

          // Navigate back to Chat route -> collapsed state and messages are preserved
          await tester.tap(
            find.descendant(
              of: navRail,
              matching: find.byIcon(Icons.chat_bubble_outline),
            ),
          );
          await tester.pumpAndSettle();
          expect(find.byType(ChatScreen), findsOneWidget);
          expect(find.byType(ConversationRail), findsNothing);
          expect(find.byType(DesktopInspector), findsNothing);
          expect(find.byType(MessageBubble), findsNWidgets(2));

          // Un-collapse both sidebars via AppBar icons and verify conversation rail updated
          await tester.tap(find.byTooltip(StringConstants.openConvHistory));
          await tester.pumpAndSettle();
          await tester.tap(find.byTooltip(StringConstants.openModelInspector));
          await tester.pumpAndSettle();

          expect(find.byType(ConversationRail), findsOneWidget);
          expect(find.byType(DesktopInspector), findsOneWidget);
          expect(find.byType(MessageBubble), findsNWidgets(2));
        },
      );
    },
  );
}
