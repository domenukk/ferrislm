import 'dart:async';

import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/core/startup/app_startup_controller.dart';
import 'package:ferrislm_app/src/core/widgets/app_startup_screen.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/project/providers/project_provider.dart';

void main() {
  group('AppStartupController & AppStartupScreen', () {
    testWidgets(
      'renders AppStartupScreen on Frame 1, advances stages, and transitions to AdaptiveScaffold',
      (WidgetTester tester) async {
        final Completer<void> runtimeGate = Completer<void>();
        final Completer<void> workspaceGate = Completer<void>();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              appStartupProvider.overrideWith(
                (Ref ref) => AppStartupController.bootstrapping(
                  bootstrapTask: (AppStartupStageCallback onStage) async {
                    onStage(AppStartupPhase.initializingRuntime);
                    await runtimeGate.future;
                    onStage(AppStartupPhase.openingWorkspace);
                    await workspaceGate.future;
                  },
                ),
              ),
            ],
            child: const FlmApp(),
          ),
        );

        expect(find.byType(AppStartupScreen), findsOneWidget);
        expect(find.byType(AdaptiveScaffold), findsNothing);
        expect(
          find.text(StudioAndAttachmentStrings.startupInitializingRuntime),
          findsOneWidget,
        );

        runtimeGate.complete();
        await tester.pump();

        expect(find.byType(AppStartupScreen), findsOneWidget);
        expect(
          find.text(StudioAndAttachmentStrings.startupOpeningWorkspace),
          findsOneWidget,
        );

        workspaceGate.complete();
        await tester.pumpAndSettle();

        expect(find.byType(AppStartupScreen), findsNothing);
        expect(find.byType(AdaptiveScaffold), findsOneWidget);
      },
    );

    testWidgets(
      'releases loading screen when maxSplashDuration elapses so startup never hangs',
      (WidgetTester tester) async {
        final Completer<void> slowBootstrap = Completer<void>();
        late AppStartupController controller;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              appStartupProvider.overrideWith((Ref ref) {
                controller = AppStartupController.bootstrapping(
                  maxSplashDuration: const Duration(milliseconds: 150),
                  bootstrapTask: (AppStartupStageCallback onStage) async {
                    onStage(AppStartupPhase.initializingRuntime);
                    await slowBootstrap.future;
                  },
                );
                return controller;
              }),
            ],
            child: const FlmApp(),
          ),
        );

        expect(find.byType(AppStartupScreen), findsOneWidget);
        expect(controller.state.releasedByDeadline, isFalse);

        await tester.pump(const Duration(milliseconds: 180));
        await tester.pumpAndSettle();

        expect(controller.state.phase, equals(AppStartupPhase.ready));
        expect(controller.state.releasedByDeadline, isTrue);
        expect(find.byType(AppStartupScreen), findsNothing);
        expect(find.byType(AdaptiveScaffold), findsOneWidget);

        slowBootstrap.complete();
        await tester.pump();
      },
    );

    testWidgets(
      'surfaces failure state with Retry and Continue to Workspace actions',
      (WidgetTester tester) async {
        int attempts = 0;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(MockBackendService()),
              appStartupProvider.overrideWith(
                (Ref ref) => AppStartupController.bootstrapping(
                  bootstrapTask: (AppStartupStageCallback onStage) async {
                    attempts += 1;
                    if (attempts == 1) {
                      throw StateError('Store lock busy');
                    }
                  },
                ),
              ),
            ],
            child: const FlmApp(),
          ),
        );
        await tester.pump();

        expect(find.byType(AppStartupScreen), findsOneWidget);
        expect(find.text(StudioAndAttachmentStrings.startupFailedTitle),
            findsOneWidget);
        expect(find.textContaining('Store lock busy'), findsOneWidget);
        expect(find.text(StudioAndAttachmentStrings.startupRetryAction),
            findsOneWidget);
        expect(
          find.text(StudioAndAttachmentStrings.startupContinueAction),
          findsOneWidget,
        );

        await tester
            .tap(find.text(StudioAndAttachmentStrings.startupRetryAction));
        await tester.pumpAndSettle();

        expect(attempts, equals(2));
        expect(find.byType(AppStartupScreen), findsNothing);
        expect(find.byType(AdaptiveScaffold), findsOneWidget);
      },
    );

    testWidgets(
      'refreshes workspace roots automatically once late bootstrap finishes after deadline release',
      (WidgetTester tester) async {
        final Completer<void> slowBootstrap = Completer<void>();
        bool bootstrapped = false;
        int rootsCalls = 0;

        final _GatedWorkspaceService gatedWorkspace = _GatedWorkspaceService(
          isReady: () => bootstrapped,
          onRootsCall: () => rootsCalls += 1,
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(MockBackendService()),
            workspaceServiceProvider.overrideWithValue(gatedWorkspace),
            appStartupProvider.overrideWith(
              (Ref ref) => AppStartupController.bootstrapping(
                maxSplashDuration: const Duration(milliseconds: 80),
                bootstrapTask: (AppStartupStageCallback onStage) async {
                  onStage(AppStartupPhase.initializingRuntime);
                  await slowBootstrap.future;
                  bootstrapped = true;
                },
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const FlmApp(),
          ),
        );

        await tester.pump(const Duration(milliseconds: 120));
        await tester.pumpAndSettle();

        // Read projectProvider before bootstrap completes -> fails initially.
        container.read(projectProvider);
        await tester.pumpAndSettle();
        expect(container.read(projectProvider).phase, isA<WorkspaceFailed>());
        expect(rootsCalls, greaterThanOrEqualTo(1));

        // Once bootstrap finishes, FlmApp automatically refreshes workspace roots.
        slowBootstrap.complete();
        await tester.pumpAndSettle();
        expect(container.read(projectProvider).phase, isA<WorkspaceReady>());
        expect(rootsCalls, greaterThanOrEqualTo(2));
      },
    );
  });
}

final class _GatedWorkspaceService implements WorkspaceService {
  _GatedWorkspaceService({
    required this.isReady,
    required this.onRootsCall,
  });

  final bool Function() isReady;
  final void Function() onRootsCall;
  final SandboxMemoryWorkspaceService _delegate =
      SandboxMemoryWorkspaceService();

  @override
  WorkspaceAvailability get availability => _delegate.availability;

  @override
  FolderPickerAvailability get folderPickerAvailability =>
      _delegate.folderPickerAvailability;

  @override
  Future<List<WorkspaceRoot>> roots() async {
    onRootsCall();
    if (!isReady()) {
      throw const WorkspaceError.internal(
        details: 'ChatApp has not been initialized with init_app',
      );
    }
    return _delegate.roots();
  }

  @override
  Future<List<WorkspaceEntry>> listDir(String rootId, String relPath) =>
      _delegate.listDir(rootId, relPath);

  @override
  Future<WorkspaceFileContent> readFile(
    String rootId,
    String relPath, {
    required int maxBytes,
  }) =>
      _delegate.readFile(rootId, relPath, maxBytes: maxBytes);

  @override
  Future<WorkspaceEntry> writeFile(
          String rootId, String relPath, String text) =>
      _delegate.writeFile(rootId, relPath, text);

  @override
  Future<void> delete(String rootId, String relPath) =>
      _delegate.delete(rootId, relPath);

  @override
  Future<WorkspaceEntry> mkdir(String rootId, String relPath) =>
      _delegate.mkdir(rootId, relPath);

  @override
  Future<WorkspaceRoot> registerRoot({
    required WorkspaceRootKind kind,
    required String pathOrUri,
    required String displayName,
    required bool writable,
  }) =>
      _delegate.registerRoot(
        kind: kind,
        pathOrUri: pathOrUri,
        displayName: displayName,
        writable: writable,
      );

  @override
  Future<void> unregisterRoot(String rootId) =>
      _delegate.unregisterRoot(rootId);

  @override
  Future<WorkspaceRoot?> pickAndRegisterFolder() =>
      _delegate.pickAndRegisterFolder();
}
