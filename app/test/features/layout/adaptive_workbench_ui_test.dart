import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/layout/presentation/resize_handle.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/studio/presentation/tablet_studio_drawer.dart';

void main() {
  group('Adaptive Workbench UI & Responsive Breakpoint Tests', () {
    Widget buildScaffold({AppRoute initialRoute = AppRoute.chat}) {
      return ProviderScope(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService()),
        ],
        child: const MaterialApp(home: AdaptiveScaffold()),
      );
    }

    testWidgets(
      'Phone breakpoint (< 600 dp) renders bottom navigation bar and single active pane',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildScaffold());
        await tester.pumpAndSettle();

        // BottomNavigationBar is visible on phone
        expect(find.byType(NavigationBar), findsOneWidget);
        expect(find.byType(NavigationRail), findsNothing);
        expect(find.byType(ConversationRail), findsNothing);
        expect(find.byType(DesktopInspector), findsNothing);
        expect(find.byType(ChatScreen), findsOneWidget);

        // Open drawer on phone
        final menuButtonFinder = find.byIcon(Icons.menu_rounded);
        expect(menuButtonFinder, findsOneWidget);
        await tester.tap(menuButtonFinder);
        await tester.pumpAndSettle();

        expect(find.byType(Drawer), findsOneWidget);
        expect(
          find.descendant(
            of: find.byType(Drawer),
            matching: find.byType(ConversationRail),
          ),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'Tablet breakpoint (600 - 1024 dp) renders dual-pane layout with nav rail and drawer',
      (tester) async {
        tester.view.physicalSize = const Size(820, 1180);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildScaffold());
        await tester.pumpAndSettle();

        expect(find.byType(NavigationBar), findsNothing);
        expect(find.byType(NavigationRail), findsOneWidget);
        expect(find.byType(TabletStudioDrawer), findsOneWidget);
        expect(find.byType(ChatScreen), findsOneWidget);
        expect(find.byType(DesktopInspector), findsNothing);
        expect(find.byType(ConversationRail), findsNothing);
        await tester.tap(find.byTooltip(StringConstants.openConvHistory));
        await tester.pumpAndSettle();
        expect(find.byType(ConversationRail), findsOneWidget);
      },
    );

    testWidgets(
      'Desktop breakpoint (>= 1024 dp) renders 3-column workbench with resizable dividers',
      (tester) async {
        tester.view.physicalSize = const Size(1440, 900);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildScaffold());
        await tester.pumpAndSettle();

        expect(find.byType(NavigationBar), findsNothing);
        expect(find.byType(NavigationRail), findsOneWidget);
        expect(find.byType(ConversationRail), findsOneWidget);
        expect(find.byType(ChatScreen), findsOneWidget);
        expect(find.byType(DesktopInspector), findsOneWidget);

        final resizeHandles = find.byType(ResizeHandle);
        expect(resizeHandles, findsNWidgets(2));

        // Drag left divider to expand conversation rail
        final railFinder = find.byType(ConversationRail);
        final initialRailWidth = tester.getSize(railFinder).width;
        expect(initialRailWidth, equals(LayoutConstants.railExpandedWidth));

        await tester.drag(resizeHandles.first, const Offset(70.0, 0.0));
        await tester.pumpAndSettle();
        expect(tester.getSize(railFinder).width, greaterThan(initialRailWidth));

        // Double-tap left handle to restore default
        await tester.tap(resizeHandles.first);
        await tester.pump(const Duration(milliseconds: 50));
        await tester.tap(resizeHandles.first);
        await tester.pumpAndSettle();
        expect(
          tester.getSize(railFinder).width,
          equals(LayoutConstants.railExpandedWidth),
        );

        // Drag right divider to expand inspector
        final inspectorFinder = find.byType(DesktopInspector);
        final initialInspectorWidth = tester.getSize(inspectorFinder).width;
        expect(
          initialInspectorWidth,
          equals(LayoutConstants.inspectorPanelWidth),
        );

        await tester.drag(resizeHandles.last, const Offset(-50.0, 0.0));
        await tester.pumpAndSettle();
        expect(
          tester.getSize(inspectorFinder).width,
          greaterThan(initialInspectorWidth),
        );

        // Double-tap right handle to restore default
        await tester.tap(resizeHandles.last);
        await tester.pump(const Duration(milliseconds: 50));
        await tester.tap(resizeHandles.last);
        await tester.pumpAndSettle();
        expect(
          tester.getSize(inspectorFinder).width,
          equals(LayoutConstants.inspectorPanelWidth),
        );
      },
    );

    testWidgets(
      'Desktop layout navigates between Chats, Models, and Settings cleanly',
      (tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(buildScaffold());
        await tester.pumpAndSettle();

        expect(find.byType(ChatScreen), findsOneWidget);

        // Navigate to Files via NavigationRail
        await tester.tap(
          find.descendant(
            of: find.byType(NavigationRail),
            matching: find.byIcon(Icons.folder_outlined),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(ChatScreen), findsNothing);

        // Navigate to Settings via NavigationRail
        await tester.tap(
          find.descendant(
            of: find.byType(NavigationRail),
            matching: find.byIcon(Icons.settings_outlined),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(SettingsScreen), findsOneWidget);
        expect(find.byType(ModelManagerScreen), findsNothing);

        // Return to Chats via NavigationRail
        await tester.tap(
          find.descendant(
            of: find.byType(NavigationRail),
            matching: find.byIcon(Icons.chat_bubble_outline),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(ChatScreen), findsOneWidget);
      },
    );

    testWidgets(
      'Resizing across multiple viewport dimensions exhibits zero flex or layout overflows',
      (tester) async {
        final viewports = <Size>[
          const Size(1024, 768),
          const Size(1280, 800),
          const Size(1440, 900),
          const Size(1920, 1080),
          const Size(2560, 1440),
        ];

        for (final size in viewports) {
          tester.view.physicalSize = size;
          tester.view.devicePixelRatio = 1.0;

          await tester.pumpWidget(buildScaffold());
          await tester.pumpAndSettle();

          expect(
            tester.takeException(),
            isNull,
            reason: 'Layout at $size must produce no exceptions',
          );
          expect(find.byType(AdaptiveScaffold), findsOneWidget);
          expect(find.byType(ChatScreen), findsOneWidget);
          expect(find.byType(DesktopInspector), findsOneWidget);
        }
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      },
    );
  });
}
