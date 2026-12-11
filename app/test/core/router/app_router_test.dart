import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/app.dart';
import 'package:ferrislm_app/src/core/router/app_router.dart';
import 'package:ferrislm_app/src/core/router/route_paths.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';

void main() {
  group('AppRouterNotifier.routeFromQueryParam', () {
    test('every AppRoute round-trips through its enum name', () {
      for (final route in AppRoute.values) {
        expect(
          AppRouterNotifier.routeFromQueryParam(route.name),
          equals(route),
          reason: '?route=${route.name} must open $route',
        );
      }
    });

    test('tasks is parsed case- and whitespace-insensitively', () {
      expect(
        AppRouterNotifier.routeFromQueryParam(' Tasks '),
        equals(AppRoute.tasks),
      );
      expect(
        AppRouterNotifier.routeFromQueryParam('TASKS'),
        equals(AppRoute.tasks),
      );
    });

    test('workspace alias opens files', () {
      expect(
        AppRouterNotifier.routeFromQueryParam('workspace'),
        equals(AppRoute.files),
      );
    });

    test('missing or unknown values open chat', () {
      expect(
        AppRouterNotifier.routeFromQueryParam(null),
        equals(AppRoute.chat),
      );
      expect(AppRouterNotifier.routeFromQueryParam(''), equals(AppRoute.chat));
      expect(
        AppRouterNotifier.routeFromQueryParam('no-such-route'),
        equals(AppRoute.chat),
      );
    });
  });

  group('AppRouterNotifier navigation', () {
    test('openTasks switches the current route to tasks', () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.chat),
      );
      container.read(routerProvider.notifier).openTasks();
      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.tasks),
      );
      container.read(routerProvider.notifier).openFiles();
      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.files),
      );
    });

    test('AppRoute.tasks has a distinct path', () {
      final paths = AppRoute.values.map((route) => route.path).toSet();
      expect(paths.length, equals(AppRoute.values.length));
      expect(AppRoute.tasks.path, equals('/tasks'));
    });

    test(
        'navigateTo pushes route history in LIFO order and pop restores previous routes',
        () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final router = container.read(routerProvider.notifier);

      expect(container.read(routerProvider).canPop, isFalse);
      expect(container.read(routerProvider).history, isEmpty);

      router.openSettings();
      expect(container.read(routerProvider).currentRoute,
          equals(AppRoute.settings));
      expect(container.read(routerProvider).canPop, isTrue);
      expect(container.read(routerProvider).history.length, equals(1));
      expect(container.read(routerProvider).history.last.route,
          equals(AppRoute.chat));

      router.openDeveloper();
      expect(container.read(routerProvider).currentRoute,
          equals(AppRoute.developer));
      expect(container.read(routerProvider).canPop, isTrue);
      expect(container.read(routerProvider).history.length, equals(2));
      expect(container.read(routerProvider).history.last.route,
          equals(AppRoute.settings));

      // Pop Developer -> Settings
      final poppedFirst = router.pop();
      expect(poppedFirst, isTrue);
      expect(container.read(routerProvider).currentRoute,
          equals(AppRoute.settings));
      expect(container.read(routerProvider).canPop, isTrue);
      expect(container.read(routerProvider).history.length, equals(1));

      // Pop Settings -> Chat
      final poppedSecond = router.pop();
      expect(poppedSecond, isTrue);
      expect(
          container.read(routerProvider).currentRoute, equals(AppRoute.chat));
      expect(container.read(routerProvider).canPop, isFalse);
      expect(container.read(routerProvider).history, isEmpty);

      // Pop on root Chat with empty history returns false
      final poppedThird = router.pop();
      expect(poppedThird, isFalse);
      expect(
          container.read(routerProvider).currentRoute, equals(AppRoute.chat));
    });

    test('pop from non-chat route with empty history navigates back to chat',
        () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final router = container.read(routerProvider.notifier);
      router.navigateTo(AppRoute.models, addToHistory: false);

      expect(
          container.read(routerProvider).currentRoute, equals(AppRoute.models));
      expect(container.read(routerProvider).history, isEmpty);
      expect(container.read(routerProvider).canPop, isTrue);

      final popped = router.pop();
      expect(popped, isTrue);
      expect(
          container.read(routerProvider).currentRoute, equals(AppRoute.chat));
      expect(container.read(routerProvider).canPop, isFalse);
    });

    test(
        'openConversation from non-chat route records previous route into history',
        () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final router = container.read(routerProvider.notifier);
      router.openHistory();
      expect(container.read(routerProvider).currentRoute,
          equals(AppRoute.history));

      router.openConversation('conv_test_123');
      expect(
          container.read(routerProvider).currentRoute, equals(AppRoute.chat));
      expect(container.read(routerProvider).selectedConversationId,
          equals('conv_test_123'));
      expect(container.read(routerProvider).history.last.route,
          equals(AppRoute.history));

      // Pop from chat returns back to History screen
      final popped = router.pop();
      expect(popped, isTrue);
      expect(container.read(routerProvider).currentRoute,
          equals(AppRoute.history));
    });

    test(
        'openConversation while on chat records previous conversation in history and pop restores it',
        () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final router = container.read(routerProvider.notifier);
      expect(container.read(routerProvider).canPop, isFalse);

      router.openConversation('conv_alpha');
      expect(container.read(routerProvider).selectedConversationId,
          equals('conv_alpha'));
      expect(container.read(routerProvider).canPop, isTrue);
      expect(container.read(routerProvider).history.length, equals(1));
      expect(container.read(routerProvider).history.last.selectedConversationId,
          isNull);

      // Switching conversations on chat pushes conv_alpha into history
      router.openConversation('conv_beta');
      expect(container.read(routerProvider).selectedConversationId,
          equals('conv_beta'));
      expect(container.read(routerProvider).canPop, isTrue);
      expect(container.read(routerProvider).history.length, equals(2));
      expect(container.read(routerProvider).history.last.selectedConversationId,
          equals('conv_alpha'));

      // Re-opening the same conversation is a no-op and does not duplicate history
      router.openConversation('conv_beta');
      expect(container.read(routerProvider).history.length, equals(2));

      // Pop beta -> returns to alpha
      final poppedBeta = router.pop();
      expect(poppedBeta, isTrue);
      expect(container.read(routerProvider).selectedConversationId,
          equals('conv_alpha'));
      expect(container.read(routerProvider).canPop, isTrue);
      expect(container.read(routerProvider).history.length, equals(1));

      // Pop alpha -> clears selectedConversationId and restores chat root
      final poppedAlpha = router.pop();
      expect(poppedAlpha, isTrue);
      expect(container.read(routerProvider).selectedConversationId, isNull);
      expect(
          container.read(routerProvider).currentRoute, equals(AppRoute.chat));
      expect(container.read(routerProvider).canPop, isFalse);
      expect(container.read(routerProvider).history, isEmpty);

      // Pop at root chat with no conversation selected returns false (exit app)
      final poppedRoot = router.pop();
      expect(poppedRoot, isFalse);
    });

    test('openChat with clearHistory: true resets back stack to empty', () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final router = container.read(routerProvider.notifier);
      router.openFiles();
      router.openTasks();
      router.openSettings();
      expect(container.read(routerProvider).history.length, equals(3));

      router.openChat(clearHistory: true);
      expect(
          container.read(routerProvider).currentRoute, equals(AppRoute.chat));
      expect(container.read(routerProvider).history, isEmpty);
      expect(container.read(routerProvider).canPop, isFalse);
    });

    test('RouterState.maxHistoryDepth caps stack size safely', () {
      final container = ProviderContainer();
      addTearDown(container.dispose);

      final router = container.read(routerProvider.notifier);
      for (int i = 0; i < 50; i++) {
        router.navigateTo(i.isEven ? AppRoute.files : AppRoute.settings);
      }
      expect(
        container.read(routerProvider).history.length,
        lessThanOrEqualTo(RouterState.maxHistoryDepth),
      );
    });
  });

  group('BackNavigationCoordinator', () {
    test('registers and invokes handlers in LIFO order', () {
      final coordinator = BackNavigationCoordinator();
      final invocationLog = <String>[];

      expect(coordinator.hasActiveHandler, isFalse);

      final unregisterFirst = coordinator.registerHandler(() {
        invocationLog.add('first');
        return true;
      });
      expect(coordinator.hasActiveHandler, isTrue);

      final unregisterSecond = coordinator.registerHandler(() {
        invocationLog.add('second');
        return true;
      });

      // Topmost handler (second) handles the back event
      final handled = coordinator.handleBack();
      expect(handled, isTrue);
      expect(invocationLog, equals(<String>['second']));

      unregisterSecond();
      invocationLog.clear();

      // Next handleBack invokes first
      final handledAgain = coordinator.handleBack();
      expect(handledAgain, isTrue);
      expect(invocationLog, equals(<String>['first']));

      unregisterFirst();
      expect(coordinator.hasActiveHandler, isFalse);

      final handledEmpty = coordinator.handleBack();
      expect(handledEmpty, isFalse);
    });

    test('handler returning false falls through to earlier handler in stack',
        () {
      final coordinator = BackNavigationCoordinator();
      final invocationLog = <String>[];

      coordinator.registerHandler(() {
        invocationLog.add('lower_handler');
        return true;
      });

      coordinator.registerHandler(() {
        invocationLog.add('top_handler_declined');
        return false;
      });

      final handled = coordinator.handleBack();
      expect(handled, isTrue);
      expect(invocationLog,
          equals(<String>['top_handler_declined', 'lower_handler']));
    });
  });

  group('Back navigation integration with handlePopRoute & PopScope', () {
    testWidgets('system back pops history from settings back to chat',
        (tester) async {
      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService()),
        ],
      );
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const FlmApp(),
        ),
      );
      await tester.pumpAndSettle();

      final router = container.read(routerProvider.notifier);
      router.openSettings();
      await tester.pumpAndSettle();

      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.settings),
      );
      expect(container.read(routerProvider).canPop, isTrue);

      // Simulate Android back button / swipe gesture via Flutter test binding
      final didPop = await tester.binding.handlePopRoute();
      expect(didPop, isTrue);
      await tester.pumpAndSettle();

      // Successfully navigated back to chat screen instead of closing app
      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.chat),
      );
      expect(container.read(routerProvider).canPop, isFalse);

      // At chat root with empty history, back is passed to OS to finish/background activity
      final didPopAtRoot = await tester.binding.handlePopRoute();
      expect(didPopAtRoot, isFalse);
    });

    testWidgets(
        'system back prioritizes inner active back handler over route pop',
        (tester) async {
      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(MockBackendService()),
        ],
      );
      addTearDown(container.dispose);

      await tester.pumpWidget(
        UncontrolledProviderScope(
          container: container,
          child: const FlmApp(),
        ),
      );
      await tester.pumpAndSettle();

      final router = container.read(routerProvider.notifier);
      router.openSettings();
      await tester.pumpAndSettle();

      bool innerHandled = false;
      final unregister =
          container.read(backNavigationCoordinatorProvider).registerHandler(() {
        innerHandled = true;
        return true;
      });
      await tester.pumpAndSettle();

      // First back triggers the inner handler, does NOT pop route
      final didPopFirst = await tester.binding.handlePopRoute();
      expect(didPopFirst, isTrue);
      expect(innerHandled, isTrue);
      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.settings),
      );

      unregister();
      await tester.pumpAndSettle();

      // Next back pops the route back to chat
      final didPopSecond = await tester.binding.handlePopRoute();
      expect(didPopSecond, isTrue);
      expect(
        container.read(routerProvider).currentRoute,
        equals(AppRoute.chat),
      );
    });

    testWidgets(
        'system back on active conversation deselects conversation before exiting app',
        (tester) async {
      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(
            MockBackendService(seedConversations: true),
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
      await tester.pumpAndSettle();

      final router = container.read(routerProvider.notifier);
      router.openConversation('conv_seed_0');
      await tester.pumpAndSettle();

      expect(container.read(routerProvider).selectedConversationId,
          equals('conv_seed_0'));
      expect(container.read(routerProvider).canPop, isTrue);

      // First system back deselects conversation instead of exiting app
      final didPopConv = await tester.binding.handlePopRoute();
      expect(didPopConv, isTrue);
      await tester.pumpAndSettle();

      expect(container.read(routerProvider).selectedConversationId, isNull);
      expect(
          container.read(routerProvider).currentRoute, equals(AppRoute.chat));

      // Subsequent back press at root chat either dismisses open drawer or exits app
      final didPopSecond = await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();

      if (didPopSecond) {
        // If drawer was dismissed, third back exits app
        final didPopThird = await tester.binding.handlePopRoute();
        expect(didPopThird, isFalse);
      } else {
        expect(didPopSecond, isFalse);
      }

      // Drain any background celebration/mascot timers
      await tester.pump(const Duration(seconds: 4));
    });

    testWidgets(
        'system back pops modal dialog first before touching router state',
        (tester) async {
      final container = ProviderContainer(
        overrides: [
          backendServiceProvider.overrideWithValue(
            MockBackendService(seedConversations: true),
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
      await tester.pumpAndSettle();

      final router = container.read(routerProvider.notifier);
      router.openConversation('conv_seed_0');
      await tester.pumpAndSettle();

      // Show a standard Flutter dialog
      final context = tester.element(find.byType(AdaptiveScaffold));
      // ignore: unawaited_futures
      showDialog<void>(
        context: context,
        builder: (ctx) => const AlertDialog(
          title: Text('Test Dialog'),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Test Dialog'), findsOneWidget);

      // System back must pop the dialog first
      final didPopDialog = await tester.binding.handlePopRoute();
      expect(didPopDialog, isTrue);
      await tester.pumpAndSettle();

      // Dialog is gone, but conversation is still active
      expect(find.text('Test Dialog'), findsNothing);
      expect(container.read(routerProvider).selectedConversationId,
          equals('conv_seed_0'));

      // Next system back deselects conversation
      final didPopConv = await tester.binding.handlePopRoute();
      expect(didPopConv, isTrue);
      await tester.pumpAndSettle();
      expect(container.read(routerProvider).selectedConversationId, isNull);

      // Drain any background celebration/mascot timers
      await tester.pump(const Duration(seconds: 4));
    });
  });
}
