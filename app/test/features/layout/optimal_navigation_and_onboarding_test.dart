import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/chat/presentation/empty_chat_view.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/model/presentation/onboarding_wizard_modal.dart';
import 'package:ferrislm_app/src/features/project/presentation/files_and_scripts_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';

import '../project/in_memory_workspace_service.dart';

/// File name served by the in-memory workspace fixture for the Files tab.
const String _fixtureScriptName = 'nav_fixture_script.py';

InMemoryWorkspaceService _buildWorkspaceFixture() => InMemoryWorkspaceService(
      roots: const [
        WorkspaceRoot(
          id: 'sandbox',
          kind: WorkspaceRootKind.sandboxWorkspace,
          access: WorkspaceRootAccess.nativeFs,
          displayName: 'Workspace',
          pathOrUri: '/tmp/flm_workspace',
          writable: true,
        ),
      ],
      files: const {
        'sandbox': {_fixtureScriptName: 'print("navigation fixture")\n'},
      },
    );

Widget _buildTestApp() {
  return ProviderScope(
    overrides: [
      backendServiceProvider.overrideWithValue(MockBackendService()),
      workspaceServiceProvider.overrideWithValue(_buildWorkspaceFixture()),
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
  );
}

void main() {
  group('Optimal Navigation, Tablet Slide-Over Drawer & First-Run Setup', () {
    testWidgets(
      'Tablet (768x1024) uses compact 56dp NavigationRail and slide-over Drawer instead of wide double-sidebar',
      (tester) async {
        tester.view.physicalSize = const Size(768, 1024);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(_buildTestApp());
        await tester.pumpAndSettle();

        // Primary NavigationRail is compact (56 dp) with labelType: none
        final navRailFinder = find.byType(NavigationRail);
        expect(navRailFinder, findsOneWidget);
        final navRailWidget = tester.widget<NavigationRail>(navRailFinder);
        expect(
          navRailWidget.minWidth,
          equals(LayoutConstants.railCompactNavWidth),
        );
        expect(navRailWidget.labelType, equals(NavigationRailLabelType.none));

        // ConversationRail is NOT pinned side-by-side by default on tablet
        expect(find.byType(ConversationRail), findsNothing);
        final chatRect = tester.getRect(find.byType(ChatScreen));
        expect(chatRect.width, greaterThan(700.0));

        // Tapping the AppBar menu button opens the slide-over ConversationRail Drawer
        final menuBtn = find.byTooltip(StringConstants.openConvHistory);
        expect(menuBtn, findsOneWidget);
        await tester.tap(menuBtn);
        await tester.pumpAndSettle();
        expect(find.byType(ConversationRail), findsOneWidget);
      },
    );

    testWidgets(
      'NavigationRail routes cleanly across Files (Python scripts), History (jj checkpoints), Settings, and EmptyChatView setup',
      (tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(_buildTestApp());
        await tester.pumpAndSettle();

        // 1. Navigate to Files & Scripts
        await tester.tap(
          find.descendant(
            of: find.byType(NavigationRail),
            matching: find.byIcon(Icons.folder_outlined),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(FilesAndScriptsScreen), findsOneWidget);
        expect(find.text(_fixtureScriptName), findsWidgets);

        // 2. Navigate to History & jj Checkpoints from Files header action
        await tester.tap(
          find.byKey(const Key('files_open_checkpoints_button')),
        );
        await tester.pumpAndSettle();
        expect(find.byType(HistoryAndTimelineScreen), findsOneWidget);

        // 3. Navigate to Agents / Scheduled Tasks via NavigationRail
        await tester.tap(
          find.descendant(
            of: find.byType(NavigationRail),
            matching: find.byIcon(Icons.smart_toy_outlined),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(HistoryAndTimelineScreen), findsNothing);

        // 4. Navigate to Settings and return to EmptyChatView setup
        await tester.tap(
          find.descendant(
            of: find.byType(NavigationRail),
            matching: find.byIcon(Icons.settings_outlined),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(SettingsScreen), findsOneWidget);

        final onboardingBtn = find.byKey(
          const Key('settings_launch_onboarding_button'),
        );
        expect(onboardingBtn, findsOneWidget);
        await tester.tap(onboardingBtn);
        await tester.pumpAndSettle();

        // Re-running setup opens OnboardingWizardModal in place over Settings
        // (it no longer resets navigation back to the chat route).
        expect(find.byType(OnboardingWizardModal), findsOneWidget);
        expect(find.byType(SettingsScreen), findsOneWidget);

        // Open Permissions & Sandbox onboarding sheet from OnboardingWizardModal
        final permsBtn = find.byKey(
          const Key('onboarding_modal_configure_permissions_button'),
        );
        expect(permsBtn, findsOneWidget);
        await tester.ensureVisible(permsBtn);
        await tester.pumpAndSettle();
        await tester.tap(permsBtn);
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('permissions_onboarding_sheet')),
          findsOneWidget,
        );
        expect(
          find.byKey(const Key('onboarding_permissions_card')),
          findsOneWidget,
        );

        await tester.tap(
          find.byKey(
            const Key('onboarding_grant_recommended_permissions_button'),
          ),
        );
        await tester.pumpAndSettle();

        final addDirBtn = find.byKey(
          const Key('onboarding_add_workspace_dir_button'),
        );
        await tester.ensureVisible(addDirBtn);
        await tester.pumpAndSettle();
        await tester.enterText(
          find.byKey(const Key('onboarding_add_workspace_dir_field')),
          '/home/user/projects/flm',
        );
        await tester.tap(addDirBtn);
        await tester.pumpAndSettle();
        expect(find.text('/home/user/projects/flm'), findsOneWidget);

        await tester.tap(
          find.byKey(const Key('permissions_onboarding_complete_button')),
        );
        await tester.pumpAndSettle();

        expect(find.byType(OnboardingWizardModal), findsNothing);
        expect(find.byType(SettingsScreen), findsOneWidget);

        // Return to the chat route via the NavigationRail.
        await tester.tap(
          find.descendant(
            of: find.byType(NavigationRail),
            matching: find.byIcon(Icons.chat_bubble_outline),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(ChatScreen), findsOneWidget);
        expect(find.byType(EmptyChatView), findsOneWidget);
        expect(
          find.byKey(const Key('chat_appbar_open_settings_button')),
          findsNothing,
        );
        expect(
          find.byKey(const Key('empty_chat_permissions_onboarding_button')),
          findsNothing,
        );

        final element = tester.element(find.byType(EmptyChatView));
        final container = ProviderScope.containerOf(element);
        expect(
          container
              .read(agentConfigProvider)
              .config
              .allowlistDirectories
              .contains('/home/user/projects/flm'),
          isTrue,
        );
        expect(
          container.read(settingsProvider).hasCompletedOnboarding,
          isTrue,
        );
      },
    );

    testWidgets(
      'Standalone ChatScreen renders chat_appbar_open_settings_button when not suppressed by AdaptiveScaffold',
      (tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        await tester.pumpWidget(
          ProviderScope(
            overrides: [
              backendServiceProvider.overrideWithValue(MockBackendService()),
            ],
            child: const MaterialApp(home: ChatScreen()),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(const Key('chat_appbar_open_settings_button')),
          findsOneWidget,
        );
      },
    );
  });
}
