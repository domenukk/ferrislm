import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/nerd_stats_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../chat/presentation/chat_screen.dart';
import '../../model/presentation/model_manager_screen.dart';
import '../../nerd_stats/widgets/nerd_stats_panel.dart';
import '../../project/presentation/files_and_scripts_screen.dart';
import '../../settings/presentation/settings_screen.dart';
import '../../studio/presentation/studio_screen.dart';
import '../../tasks/presentation/scheduled_tasks_screen.dart';
import '../../timeline/presentation/history_and_timeline_screen.dart';

/// Renders the primary screen widget corresponding to the active [AppRoute].
///
/// When [embedNestedNavigator] is true (Tablet/Desktop `>= 600dp`), wraps the
/// route canvas in a nested [Navigator] so sub-pages pushed via
/// `Navigator.of(context).push(...)` (e.g. MCP Registry, Security & Permissions,
/// LoRA Adapters) keep [AdaptiveNavRail] visible on the left.
class AdaptiveActiveRouteView extends StatefulWidget {
  final AppRoute route;
  final bool embedNestedNavigator;
  final GlobalKey<NavigatorState>? nestedNavigatorKey;
  final bool suppressDuplicateSettingsAction;

  const AdaptiveActiveRouteView({
    super.key,
    required this.route,
    this.embedNestedNavigator = false,
    this.nestedNavigatorKey,
    this.suppressDuplicateSettingsAction = false,
  });

  @override
  State<AdaptiveActiveRouteView> createState() =>
      _AdaptiveActiveRouteViewState();
}

class _AdaptiveActiveRouteViewState extends State<AdaptiveActiveRouteView> {
  final HeroController _heroController = HeroController();

  @override
  void didUpdateWidget(covariant AdaptiveActiveRouteView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.route != widget.route) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        final NavigatorState? nav = widget.nestedNavigatorKey?.currentState;
        if (nav != null && nav.mounted && nav.canPop()) {
          nav.popUntil((Route<dynamic> r) => r.isFirst);
        }
      });
    }
  }

  static Widget _screenForRoute(
    AppRoute route, {
    required bool suppressDuplicateSettingsAction,
  }) {
    switch (route) {
      case AppRoute.chat:
        return ChatScreen(
          suppressDuplicateSettingsAction: suppressDuplicateSettingsAction,
        );
      case AppRoute.files:
        return const FilesAndScriptsScreen();
      case AppRoute.studio:
        return const StudioScreen();
      case AppRoute.history:
        return const HistoryAndTimelineScreen();
      case AppRoute.models:
        return const ModelManagerScreen();
      case AppRoute.tasks:
        return const ScheduledTasksScreen();
      case AppRoute.settings:
        return const SettingsScreen();
      case AppRoute.developer:
        return Scaffold(
          appBar: AppBar(
            leading: Consumer(
              builder: (context, ref, _) => IconButton(
                key: const Key('developer_back_to_settings_button'),
                tooltip: 'Back',
                icon: const Icon(Icons.arrow_back_rounded),
                onPressed: () {
                  if (!ref.read(routerProvider.notifier).pop()) {
                    ref.read(routerProvider.notifier).openSettings();
                  }
                },
              ),
            ),
            title: const Text(kNerdStatsToggleTitle),
          ),
          body: const NerdStatsPanel(),
        );
    }
  }

  @override
  Widget build(BuildContext context) {
    if (!widget.embedNestedNavigator) {
      return _screenForRoute(
        widget.route,
        suppressDuplicateSettingsAction: widget.suppressDuplicateSettingsAction,
      );
    }
    return HeroControllerScope(
      controller: _heroController,
      child: Navigator(
        key: widget.nestedNavigatorKey,
        onGenerateRoute: (RouteSettings settings) => MaterialPageRoute<void>(
          settings: settings,
          builder: (_) => Consumer(
            builder: (BuildContext context, WidgetRef ref, _) {
              final AppRoute activeRoute = ref.watch(
                routerProvider.select((RouterState s) => s.currentRoute),
              );
              return _screenForRoute(
                activeRoute,
                suppressDuplicateSettingsAction:
                    widget.suppressDuplicateSettingsAction,
              );
            },
          ),
        ),
      ),
    );
  }
}
