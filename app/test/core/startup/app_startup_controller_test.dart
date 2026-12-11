import 'dart:async';

import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/startup/app_startup_controller.dart';
import 'package:ferrislm_app/src/core/widgets/app_startup_screen.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('AppStartupController', () {
    test('ready constructor starts in ready phase with bootstrap complete',
        () async {
      final AppStartupController controller = AppStartupController.ready();
      addTearDown(controller.dispose);

      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.phase.isReady, isTrue);
      expect(controller.state.isBootstrapComplete, isTrue);
      expect(controller.state.releasedByDeadline, isFalse);
      expect(controller.state.errorMessage, isNull);

      await controller.runBootstrap();
      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.isBootstrapComplete, isTrue);
    });

    test('bootstrapping advances through stages and completes in ready phase',
        () async {
      final Completer<void> completer = Completer<void>();
      late AppStartupStageCallback stageCallback;

      final AppStartupController controller =
          AppStartupController.bootstrapping(
        bootstrapTask: (AppStartupStageCallback onStage) {
          stageCallback = onStage;
          return completer.future;
        },
        maxSplashDuration: const Duration(seconds: 5),
      );
      addTearDown(controller.dispose);

      expect(controller.state.phase, AppStartupPhase.initializingRuntime);
      expect(controller.state.isBootstrapComplete, isFalse);
      expect(controller.state.releasedByDeadline, isFalse);

      stageCallback(AppStartupPhase.openingWorkspace);
      expect(controller.state.phase, AppStartupPhase.openingWorkspace);
      expect(controller.state.isBootstrapComplete, isFalse);

      completer.complete();
      await Future<void>.delayed(Duration.zero);

      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.isBootstrapComplete, isTrue);
      expect(controller.state.releasedByDeadline, isFalse);
      expect(controller.state.errorMessage, isNull);
    });

    test(
        'releases early on deadline and marks isBootstrapComplete when task finishes',
        () async {
      final Completer<void> completer = Completer<void>();
      late AppStartupStageCallback stageCallback;

      final AppStartupController controller =
          AppStartupController.bootstrapping(
        bootstrapTask: (AppStartupStageCallback onStage) {
          stageCallback = onStage;
          return completer.future;
        },
        maxSplashDuration: const Duration(milliseconds: 20),
      );
      addTearDown(controller.dispose);

      expect(controller.state.phase, AppStartupPhase.initializingRuntime);

      await Future<void>.delayed(const Duration(milliseconds: 50));

      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.releasedByDeadline, isTrue);
      expect(controller.state.isBootstrapComplete, isFalse);

      // Stage callbacks after deadline release do not regress phase from ready.
      stageCallback(AppStartupPhase.openingWorkspace);
      expect(controller.state.phase, AppStartupPhase.ready);

      completer.complete();
      await Future<void>.delayed(Duration.zero);

      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.releasedByDeadline, isTrue);
      expect(controller.state.isBootstrapComplete, isTrue);
    });

    test(
        'marks isBootstrapComplete even if background task throws after deadline release',
        () async {
      final Completer<void> completer = Completer<void>();

      final AppStartupController controller =
          AppStartupController.bootstrapping(
        bootstrapTask: (_) => completer.future,
        maxSplashDuration: const Duration(milliseconds: 20),
      );
      addTearDown(controller.dispose);

      await Future<void>.delayed(const Duration(milliseconds: 50));
      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.releasedByDeadline, isTrue);
      expect(controller.state.isBootstrapComplete, isFalse);

      completer.completeError(StateError('background store error'));
      await Future<void>.delayed(Duration.zero);

      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.releasedByDeadline, isTrue);
      expect(controller.state.isBootstrapComplete, isTrue);
      expect(controller.state.errorMessage, isNull);
    });

    test(
        'transitions to failed on error, supports retry and continueToWorkspace',
        () async {
      int attempts = 0;
      bool shouldFail = true;

      final AppStartupController controller =
          AppStartupController.bootstrapping(
        bootstrapTask: (AppStartupStageCallback onStage) async {
          attempts += 1;
          onStage(AppStartupPhase.openingWorkspace);
          if (shouldFail) {
            throw StateError('redb lock contention');
          }
        },
        maxSplashDuration: const Duration(seconds: 5),
      );
      addTearDown(controller.dispose);

      await Future<void>.delayed(Duration.zero);

      expect(attempts, 1);
      expect(controller.state.phase, AppStartupPhase.failed);
      expect(controller.state.errorMessage, contains('redb lock contention'));
      expect(controller.state.isBootstrapComplete, isFalse);

      // Verify continueToWorkspace() clears error and marks bootstrap complete.
      controller.continueToWorkspace();
      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.errorMessage, isNull);
      expect(controller.state.isBootstrapComplete, isTrue);

      // Verify retry via runBootstrap().
      shouldFail = false;
      await controller.runBootstrap();
      expect(attempts, 2);
      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.errorMessage, isNull);
      expect(controller.state.isBootstrapComplete, isTrue);
    });
  });

  group('AppStartupScreen & AppStartupGate', () {
    const Key workspaceKey = Key('workspace_shell_root');

    testWidgets(
        'renders progress phases and transitions to workspace on retry or continue',
        (
      WidgetTester tester,
    ) async {
      final Completer<void> firstAttempt = Completer<void>();
      late AppStartupStageCallback activeStageCallback;
      int runCount = 0;

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            appStartupProvider.overrideWith(
              (Ref ref) => AppStartupController.bootstrapping(
                bootstrapTask: (AppStartupStageCallback onStage) {
                  runCount += 1;
                  activeStageCallback = onStage;
                  if (runCount == 1) {
                    return firstAttempt.future;
                  }
                  return Future<void>.value();
                },
                maxSplashDuration: const Duration(seconds: 10),
              ),
            ),
          ],
          child: const MaterialApp(
            home: AppStartupGate(
              child: Scaffold(
                key: workspaceKey,
                body: Text('Workspace Active'),
              ),
            ),
          ),
        ),
      );

      expect(find.byType(AppStartupScreen), findsOneWidget);
      expect(find.text(StringConstants.appTitle), findsOneWidget);
      expect(find.text(StudioAndAttachmentStrings.startupInitializingRuntime),
          findsOneWidget);
      expect(find.byKey(workspaceKey), findsNothing);

      activeStageCallback(AppStartupPhase.openingWorkspace);
      await tester.pump();
      expect(find.text(StudioAndAttachmentStrings.startupOpeningWorkspace),
          findsOneWidget);

      firstAttempt.completeError(Exception('FFI bridge unavailable'));
      await tester.pump();
      await tester.pump();

      expect(find.text(StudioAndAttachmentStrings.startupFailedTitle),
          findsOneWidget);
      expect(find.textContaining('FFI bridge unavailable'), findsOneWidget);
      expect(find.text(StudioAndAttachmentStrings.startupRetryAction),
          findsOneWidget);
      expect(find.text(StudioAndAttachmentStrings.startupContinueAction),
          findsOneWidget);

      await tester
          .tap(find.text(StudioAndAttachmentStrings.startupRetryAction));
      await tester.pumpAndSettle();

      expect(runCount, 2);
      expect(find.byKey(workspaceKey), findsOneWidget);
      expect(find.byType(AppStartupScreen), findsNothing);
    });

    testWidgets(
        'continue button on failed startup screen opens workspace and marks complete',
        (
      WidgetTester tester,
    ) async {
      late AppStartupController controller;

      await tester.pumpWidget(
        ProviderScope(
          overrides: <Override>[
            appStartupProvider.overrideWith((Ref ref) {
              controller = AppStartupController.bootstrapping(
                bootstrapTask: (_) async {
                  throw Exception('Store corrupted');
                },
                maxSplashDuration: const Duration(seconds: 10),
              );
              return controller;
            }),
          ],
          child: const MaterialApp(
            home: AppStartupGate(
              child: Scaffold(
                key: workspaceKey,
                body: Text('Workspace Active'),
              ),
            ),
          ),
        ),
      );
      await tester.pump();
      await tester.pump();

      expect(find.text(StudioAndAttachmentStrings.startupContinueAction),
          findsOneWidget);
      await tester
          .tap(find.text(StudioAndAttachmentStrings.startupContinueAction));
      await tester.pumpAndSettle();

      expect(controller.state.phase, AppStartupPhase.ready);
      expect(controller.state.isBootstrapComplete, isTrue);
      expect(find.byKey(workspaceKey), findsOneWidget);
    });
  });
}
