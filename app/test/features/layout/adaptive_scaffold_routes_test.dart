import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/services/script_runner_service.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/nerd_stats/widgets/nerd_stats_panel.dart';
import 'package:ferrislm_app/src/features/project/presentation/files_and_scripts_screen.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_screen.dart';
import 'package:ferrislm_app/src/features/tasks/presentation/scheduled_tasks_screen.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';

import '../project/in_memory_workspace_service.dart';
import '../tasks/fake_script_runner_service.dart';

/// Rail destinations: Chats, Agents, Files, Settings.
const int _expectedRailDestinations = 4;

/// Bottom-nav destinations: Chats, Agents, Files, Settings.
const int _expectedBottomNavDestinations = 4;

const Size _desktopSize = Size(1400, 900);

/// Phone portrait sizes every route must lay out in without RenderFlex errors.
const List<Size> _phoneSizes = <Size>[Size(390, 844), Size(360, 780)];

/// Phone landscape (still below the 600 dp phone breakpoint in height only).
const Size _phoneLandscapeSize = Size(844, 390);

const Key _tasksScreenKey = Key('scheduled_tasks_screen');
const Key _filesOpenTasksKey = Key('files_open_tasks_button');
const Key _filesOpenCheckpointsKey = Key('files_open_checkpoints_button');
const Key _checkpointsBackToFilesKey = Key('checkpoints_back_to_files_button');

/// Widget that must be on screen for each route.
Finder _routeBodyFinder(AppRoute route) => switch (route) {
      AppRoute.chat => find.byType(ChatScreen),
      AppRoute.files => find.byType(FilesAndScriptsScreen),
      AppRoute.studio => find.byType(StudioScreen),
      AppRoute.history => find.byType(HistoryAndTimelineScreen),
      AppRoute.models => find.byType(ModelManagerScreen),
      AppRoute.tasks => find.byKey(_tasksScreenKey),
      AppRoute.settings => find.byType(SettingsScreen),
      AppRoute.developer => find.byType(NerdStatsPanel),
    };

/// Rail index each route highlights on tablet/desktop: Chats(0), Agents(1), Files(2), Settings(3).
int _expectedRailIndex(AppRoute route) => switch (route) {
      AppRoute.chat || AppRoute.studio => 0,
      AppRoute.tasks => 1,
      AppRoute.files || AppRoute.history => 2,
      AppRoute.settings || AppRoute.models || AppRoute.developer => 3,
    };

/// Bottom-nav index each route highlights on phones: Chats(0), Agents(1), Files(2), Settings(3).
int _expectedBottomNavIndex(AppRoute route) => switch (route) {
      AppRoute.chat || AppRoute.studio => 0,
      AppRoute.tasks => 1,
      AppRoute.files || AppRoute.history => 2,
      AppRoute.settings || AppRoute.models || AppRoute.developer => 3,
    };

InMemoryWorkspaceService _workspaceFixture() => InMemoryWorkspaceService(
      roots: const <WorkspaceRoot>[
        WorkspaceRoot(
          id: 'sandbox',
          kind: WorkspaceRootKind.sandboxWorkspace,
          access: WorkspaceRootAccess.nativeFs,
          displayName: 'Workspace',
          pathOrUri: '/tmp/flm_workspace',
          writable: true,
        ),
      ],
      files: const <String, Map<String, String>>{
        'sandbox': <String, String>{'routes_fixture.py': 'print(1)\n'},
      },
    );

Widget _buildApp(AppRoute initialRoute) {
  return ProviderScope(
    overrides: <Override>[
      backendServiceProvider.overrideWithValue(MockBackendService()),
      workspaceServiceProvider.overrideWithValue(_workspaceFixture()),
      scriptRunnerServiceProvider.overrideWithValue(
        FakeScriptRunnerService(
          caps: embeddedOnlyCaps,
          eventsFor: (request) => const <ScriptRunEvent>[],
        ),
      ),
      routerProvider.overrideWith(
        (ref) => AppRouterNotifier()..navigateTo(initialRoute),
      ),
    ],
    child: const MaterialApp(home: AdaptiveScaffold()),
  );
}

Future<void> _pumpAt(WidgetTester tester, Size size, AppRoute route) async {
  tester.view.physicalSize = size;
  tester.view.devicePixelRatio = 1.0;
  addTearDown(tester.view.resetPhysicalSize);
  addTearDown(tester.view.resetDevicePixelRatio);
  await tester.pumpWidget(_buildApp(route));
  await tester.pumpAndSettle();
}

/// Expands a captured [FlutterError] so the error-causing widget is reported.
String _describeError(Object? error) {
  if (error is FlutterError) {
    return error.toStringDeep();
  }
  return '$error';
}

void main() {
  group('AdaptiveScaffold route coverage', () {
    for (final route in AppRoute.values) {
      testWidgets('desktop renders $route with rail index selected', (
        tester,
      ) async {
        await _pumpAt(tester, _desktopSize, route);

        final renderError = tester.takeException();
        expect(renderError, isNull, reason: _describeError(renderError));
        expect(_routeBodyFinder(route), findsOneWidget);

        final rail = tester.widget<NavigationRail>(find.byType(NavigationRail));
        expect(rail.destinations.length, equals(_expectedRailDestinations));
        expect(rail.selectedIndex, equals(_expectedRailIndex(route)));
        expect(find.byKey(_filesOpenTasksKey), findsNothing);
      });

      for (final size in _phoneSizes) {
        testWidgets(
          'phone ${size.width.toInt()}x${size.height.toInt()} renders $route '
          'without overflow and with bottom-nav index selected',
          (tester) async {
            await _pumpAt(tester, size, route);

            final renderError = tester.takeException();
            expect(renderError, isNull, reason: _describeError(renderError));
            expect(_routeBodyFinder(route), findsOneWidget);

            final bar = tester.widget<NavigationBar>(
              find.byType(NavigationBar),
            );
            expect(
              bar.destinations.length,
              equals(_expectedBottomNavDestinations),
            );
            expect(bar.selectedIndex, equals(_expectedBottomNavIndex(route)));
          },
        );
      }
    }

    for (final route in <AppRoute>[AppRoute.chat, AppRoute.files]) {
      testWidgets('phone landscape 844x390 renders $route without overflow', (
        tester,
      ) async {
        await _pumpAt(tester, _phoneLandscapeSize, route);

        final renderError = tester.takeException();
        expect(renderError, isNull, reason: _describeError(renderError));
        expect(_routeBodyFinder(route), findsOneWidget);
      });
    }
  });

  group('Agents & Tasks and Checkpoints entry points', () {
    testWidgets(
      'desktop rail Agents destination opens the Agents & Tasks overview',
      (tester) async {
        await _pumpAt(tester, _desktopSize, AppRoute.chat);

        await tester.tap(
          find.descendant(
            of: find.byType(NavigationRail),
            matching: find.byIcon(Icons.smart_toy_outlined),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byKey(_tasksScreenKey), findsOneWidget);
        expect(
          find.byKey(const Key('agents_and_tasks_overview_card')),
          findsOneWidget,
        );
        expect(find.byKey(const Key('scheduled_tasks_empty')), findsOneWidget);
        expect(find.text(ScheduledTasksScreen.navLabel), findsWidgets);
      },
    );

    testWidgets(
      'phone opens Turn Checkpoints (jj) from Files and returns to Files',
      (tester) async {
        await _pumpAt(tester, _phoneSizes.first, AppRoute.files);

        expect(find.byKey(_filesOpenCheckpointsKey), findsOneWidget);
        await tester.tap(find.byKey(_filesOpenCheckpointsKey));
        await tester.pumpAndSettle();

        expect(find.byType(HistoryAndTimelineScreen), findsOneWidget);
        final bar = tester.widget<NavigationBar>(find.byType(NavigationBar));
        expect(
          bar.selectedIndex,
          equals(_expectedBottomNavIndex(AppRoute.files)),
        );

        await tester.tap(find.byKey(_checkpointsBackToFilesKey));
        await tester.pumpAndSettle();
        expect(find.byType(FilesAndScriptsScreen), findsOneWidget);
        expect(find.byType(HistoryAndTimelineScreen), findsNothing);
      },
    );
  });
}
