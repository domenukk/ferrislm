import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/layout/presentation/desktop_inspector.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/presentation/adaptive_studio_sheet.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

void main() {
  group('Mobile Responsive E2E UX Tests (< 600 dp)', () {
    testWidgets(
      'Mobile NavigationBar switches between Chats, Models (Remote banner), and Settings',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final backend = MockBackendService.instant(
          activeExecutionPath: ExecutionPath.remote,
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(backend),
              backendCapsProvider.overrideWith(
                (ref) => Future.value(
                  const BackendCaps(
                    supportsReasoning: true,
                    supportsTools: true,
                    maxContextLength: 4096,
                    executionPath: ExecutionPath.remote,
                  ),
                ),
              ),
            ],
            child: const MaterialApp(home: AdaptiveScaffold()),
          ),
        );
        await tester.pumpAndSettle();

        // 1-pane layout assertions
        expect(find.byType(NavigationBar), findsOneWidget);
        expect(find.byType(NavigationRail), findsNothing);
        expect(find.byType(DesktopInspector), findsNothing);
        expect(find.byType(ChatScreen), findsOneWidget);

        // Switch to Agents & Tasks tab
        await tester.tap(find.byKey(BottomNavDestination.tasks.key));
        await tester.pumpAndSettle();
        expect(
          find.byKey(const Key('agents_and_tasks_overview_card')),
          findsOneWidget,
        );

        // Switch to Settings tab and open Models from Settings
        await tester.tap(find.byKey(BottomNavDestination.settings.key));
        await tester.pumpAndSettle();
        expect(find.byType(SettingsScreen), findsOneWidget);
        await tester.tap(find.byKey(const Key('settings_open_models_button')));
        await tester.pumpAndSettle();
        expect(find.byType(ModelManagerScreen), findsOneWidget);
        expect(
          find.byKey(const Key('model_manager_tab_installed')),
          findsOneWidget,
        );
        expect(
          find.text(StringConstants.diskBudgetLabel),
          findsOneWidget,
        );

        // Switch back to the Chats tab (compact label, full-name tooltip)
        expect(
          find.descendant(
            of: find.byKey(BottomNavDestination.chats.key),
            matching: find.text(StringConstants.navChatsCompact),
          ),
          findsOneWidget,
        );
        await tester.tap(find.byKey(BottomNavDestination.chats.key));
        await tester.pumpAndSettle();
        expect(find.byType(ChatScreen), findsOneWidget);
      },
    );

    testWidgets(
      'Mobile hamburger button opens Drawer containing ConversationRail',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(
                MockBackendService.instant(seedConversations: true),
              ),
            ],
            child: const MaterialApp(home: AdaptiveScaffold()),
          ),
        );
        await tester.pumpAndSettle();

        // ConversationRail is hidden until Drawer is opened
        expect(find.byType(ConversationRail), findsNothing);

        // Tap hamburger menu icon in mobile header
        final menuButton = find.byIcon(Icons.menu_rounded);
        expect(menuButton, findsOneWidget);
        await tester.tap(menuButton);
        await tester.pumpAndSettle();

        // Drawer opens and displays ConversationRail
        expect(find.byType(Drawer), findsOneWidget);
        expect(find.byType(ConversationRail), findsOneWidget);
      },
    );

    testWidgets(
      'Mobile composer displays compact placeholder and handles Enter vs Shift+Enter',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final backend = MockBackendService.instant();

        await tester.pumpWidget(
          ProviderScope(
            overrides: [backendServiceProvider.overrideWithValue(backend)],
            child: const MaterialApp(home: AdaptiveScaffold()),
          ),
        );
        await tester.pumpAndSettle();

        // Mobile placeholder text should be visible
        expect(
          find.text(StringConstants.composerPlaceholderMobile),
          findsOneWidget,
        );

        final textFieldFinder = find.byType(TextField);
        await tester.tap(textFieldFinder);
        await tester.pumpAndSettle();

        // Enter text and press Shift+Enter -> inserts newline without sending
        await tester.enterText(textFieldFinder, 'Line 1');
        await tester.sendKeyDownEvent(LogicalKeyboardKey.shiftLeft);
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.shiftLeft);
        await tester.pumpAndSettle();

        final textField = tester.widget<TextField>(textFieldFinder);
        expect(textField.controller?.text, contains('Line 1\n'));

        // Press Enter without Shift -> submits message and clears composer
        await tester.sendKeyEvent(LogicalKeyboardKey.enter);
        await tester.pumpAndSettle();

        expect(textField.controller?.text, isEmpty);
        expect(find.textContaining('Line 1'), findsWidgets);
      },
    );

    testWidgets(
      'AdaptiveStudioSheet transitions between 0.45 peek, 0.92 expanded, and 1.0 full-screen',
      (tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final testArtifact = ArtifactRecord(
          id: 'art-mobile-1',
          title: 'Interactive Web GPU Demo',
          kind: ArtifactKind.document,
          versions: <ArtifactVersion>[
            ArtifactVersion.v1(
              '# Hello Mobile Studio\nThis is a markdown artifact.',
            ),
          ],
        );

        await tester.pumpWidget(
          ProviderScope(
            child: MaterialApp(
              home: Scaffold(
                body: Consumer(
                  builder: (context, ref, _) {
                    return Stack(
                      children: [
                        ElevatedButton(
                          onPressed: () {
                            ref
                                .read(studioProvider.notifier)
                                .openArtifact(testArtifact);
                          },
                          child: const Text('Open Artifact'),
                        ),
                        const AdaptiveStudioSheet(),
                      ],
                    );
                  },
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Initially hidden when no active artifact
        expect(find.byType(DraggableScrollableSheet), findsNothing);

        // Open artifact -> renders sheet at 0.45 peek snap point
        await tester.tap(find.text('Open Artifact'));
        await tester.pumpAndSettle();

        expect(find.byType(DraggableScrollableSheet), findsOneWidget);
        expect(find.text('Interactive Web GPU Demo'), findsOneWidget);
        expect(find.text(StringConstants.exitFullScreen), findsNothing);

        final container = ProviderScope.containerOf(
          tester.element(find.byType(Scaffold)),
        );
        expect(
          container.read(studioProvider).sheetSnapPoint,
          closeTo(0.45, 0.05),
        );

        // Tap drag handle -> animates to 0.92 expanded
        final dragHandle = find.byWidgetPredicate(
          (w) =>
              w is Container &&
              w.constraints?.maxWidth == 36.0 &&
              w.constraints?.maxHeight == 4.0,
        );
        expect(dragHandle, findsOneWidget);
        await tester.tap(dragHandle);
        await tester.pumpAndSettle();
        expect(
          container.read(studioProvider).sheetSnapPoint,
          closeTo(0.92, 0.05),
        );

        // Tap drag handle again -> animates to 1.0 full screen and shows Exit Full Screen pill
        await tester.tap(dragHandle);
        await tester.pumpAndSettle();
        expect(
          container.read(studioProvider).sheetSnapPoint,
          closeTo(1.0, 0.05),
        );
        expect(find.text(StringConstants.exitFullScreen), findsOneWidget);

        // Tap Exit Full Screen pill -> returns to 0.92
        await tester.tap(find.text(StringConstants.exitFullScreen));
        await tester.pumpAndSettle();
        expect(
          container.read(studioProvider).sheetSnapPoint,
          closeTo(0.92, 0.05),
        );
        expect(find.text(StringConstants.exitFullScreen), findsNothing);
      },
    );
  });
}
