import 'package:flutter/foundation.dart' show immutable, kIsWeb;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'route_paths.dart';

export 'back_navigation_coordinator.dart';

/// Snapshot of a previously visited route in the navigation history stack.
@immutable
class RouteHistoryEntry {
  final AppRoute route;
  final String? selectedConversationId;

  const RouteHistoryEntry({
    required this.route,
    this.selectedConversationId,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is RouteHistoryEntry &&
          runtimeType == other.runtimeType &&
          route == other.route &&
          selectedConversationId == other.selectedConversationId;

  @override
  int get hashCode => Object.hash(route, selectedConversationId);
}

/// Navigation state holding the active destination route, optional route arguments,
/// and the declarative back-stack history.
class RouterState {
  final AppRoute currentRoute;
  final String? selectedConversationId;
  final List<RouteHistoryEntry> history;
  final bool initialModelsHubTab;

  const RouterState({
    this.currentRoute = AppRoute.chat,
    this.selectedConversationId,
    this.history = const <RouteHistoryEntry>[],
    this.initialModelsHubTab = false,
  });

  /// Maximum depth for the route history stack to avoid unbounded memory growth.
  static const int maxHistoryDepth = 32;

  /// Whether there is a previous route or screen in the navigation stack to pop back to.
  bool get canPop =>
      history.isNotEmpty ||
      currentRoute != AppRoute.chat ||
      selectedConversationId != null;

  /// Whether the router is currently on a non-Chat secondary route (`Settings`, `Models`, `Files`, `Studio`, `History`, `Tasks`, `Developer`).
  bool get isSecondaryRoute => currentRoute != AppRoute.chat;

  /// Whether the router is already at the root Chat screen with no active conversation sub-route and an empty back-stack.
  bool get isAtRootChat => !canPop;

  RouterState copyWith({
    AppRoute? currentRoute,
    String? selectedConversationId,
    List<RouteHistoryEntry>? history,
    bool? initialModelsHubTab,
    bool clearConversation = false,
  }) {
    return RouterState(
      currentRoute: currentRoute ?? this.currentRoute,
      selectedConversationId: clearConversation
          ? null
          : (selectedConversationId ?? this.selectedConversationId),
      history: history ?? this.history,
      initialModelsHubTab: initialModelsHubTab ?? this.initialModelsHubTab,
    );
  }
}

/// Router state notifier managing declarative navigation across the application.
class AppRouterNotifier extends StateNotifier<RouterState> {
  AppRouterNotifier() : super(_initialRouterState());

  static RouterState _initialRouterState() {
    if (kIsWeb) {
      return RouterState(
        currentRoute: routeFromQueryParam(Uri.base.queryParameters['route']),
      );
    }
    return const RouterState();
  }

  /// Maps the web `?route=` query value onto a destination; unknown values open chat.
  static AppRoute routeFromQueryParam(String? routeParam) {
    return switch (routeParam?.toLowerCase().trim()) {
      'files' || 'workspace' => AppRoute.files,
      'studio' => AppRoute.studio,
      'models' => AppRoute.models,
      'tasks' => AppRoute.tasks,
      'settings' => AppRoute.settings,
      'developer' => AppRoute.developer,
      'history' => AppRoute.history,
      _ => AppRoute.chat,
    };
  }

  /// Navigates to a top-level route.
  void navigateTo(AppRoute route, {bool addToHistory = true}) {
    if (state.currentRoute == route) return;
    final List<RouteHistoryEntry> updatedHistory;
    if (addToHistory) {
      final currentEntry = RouteHistoryEntry(
        route: state.currentRoute,
        selectedConversationId: state.selectedConversationId,
      );
      final list = <RouteHistoryEntry>[...state.history, currentEntry];
      if (list.length > RouterState.maxHistoryDepth) {
        list.removeAt(0);
      }
      updatedHistory = List<RouteHistoryEntry>.unmodifiable(list);
    } else {
      updatedHistory = state.history;
    }
    state = state.copyWith(
      currentRoute: route,
      history: updatedHistory,
    );
  }

  /// Opens chat view focused on a specific conversation ID.
  void openConversation(String convId, {bool addToHistory = true}) {
    if (state.currentRoute == AppRoute.chat &&
        state.selectedConversationId == convId) {
      return;
    }
    final List<RouteHistoryEntry> updatedHistory;
    if (addToHistory &&
        (state.currentRoute != AppRoute.chat ||
            state.selectedConversationId != convId)) {
      final currentEntry = RouteHistoryEntry(
        route: state.currentRoute,
        selectedConversationId: state.selectedConversationId,
      );
      if (state.history.isEmpty || state.history.last != currentEntry) {
        final list = <RouteHistoryEntry>[...state.history, currentEntry];
        if (list.length > RouterState.maxHistoryDepth) {
          list.removeAt(0);
        }
        updatedHistory = List<RouteHistoryEntry>.unmodifiable(list);
      } else {
        updatedHistory = state.history;
      }
    } else {
      updatedHistory = state.history;
    }
    state = state.copyWith(
      currentRoute: AppRoute.chat,
      selectedConversationId: convId,
      history: updatedHistory,
    );
  }

  /// Pops the topmost route from history, returning true if handled or false if at root.
  bool pop() {
    if (state.history.isNotEmpty) {
      final updatedHistory = List<RouteHistoryEntry>.from(state.history);
      final previous = updatedHistory.removeLast();
      state = RouterState(
        currentRoute: previous.route,
        selectedConversationId: previous.selectedConversationId,
        history: List<RouteHistoryEntry>.unmodifiable(updatedHistory),
      );
      return true;
    }
    if (state.currentRoute != AppRoute.chat) {
      state = state.copyWith(
        currentRoute: AppRoute.chat,
        history: const <RouteHistoryEntry>[],
      );
      return true;
    }
    if (state.selectedConversationId != null) {
      state = state.copyWith(clearConversation: true);
      return true;
    }
    return false;
  }

  /// Pops secondary routes back to the primary Chat view (`L165.C.1`).
  bool popToChat() {
    if (state.isAtRootChat) {
      return false;
    }
    if (state.currentRoute != AppRoute.chat) {
      return pop();
    }
    return pop();
  }

  /// Clears navigation history stack.
  void clearHistory() {
    if (state.history.isNotEmpty) {
      state = state.copyWith(history: const <RouteHistoryEntry>[]);
    }
  }

  /// Navigates to workspace files & scripts view.
  void openFiles() {
    navigateTo(AppRoute.files);
  }

  /// Navigates to studio artifacts view.
  void openStudio() {
    navigateTo(AppRoute.studio);
  }

  /// Navigates to conversation history & jj checkpoints timeline view.
  void openHistory() {
    navigateTo(AppRoute.history);
  }

  /// Navigates to settings view.
  void openSettings() {
    navigateTo(AppRoute.settings);
  }

  /// Navigates to developer nerd stats view.
  void openDeveloper() {
    navigateTo(AppRoute.developer);
  }

  /// Navigates to models manager view, optionally opening directly on the Hugging Face Hub tab.
  void openModels({bool browseHuggingFace = false}) {
    navigateTo(AppRoute.models);
    if (state.initialModelsHubTab != browseHuggingFace) {
      state = state.copyWith(initialModelsHubTab: browseHuggingFace);
    }
  }

  /// Navigates to the scheduled script tasks view.
  void openTasks() {
    navigateTo(AppRoute.tasks);
  }

  /// Returns to main chat view.
  void openChat({bool clearHistory = false}) {
    if (clearHistory) {
      state = state.copyWith(
        currentRoute: AppRoute.chat,
        history: const <RouteHistoryEntry>[],
      );
    } else {
      navigateTo(AppRoute.chat);
    }
  }
}

/// Global provider for declarative app navigation.
final routerProvider = StateNotifierProvider<AppRouterNotifier, RouterState>((
  ref,
) {
  return AppRouterNotifier();
});
