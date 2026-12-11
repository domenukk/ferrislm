import 'package:flutter/material.dart';

import '../../../core/constants/string_constants.dart';
import '../../../core/router/route_paths.dart';
import '../../../core/widgets/flm_nav_icon.dart';
import '../../tasks/presentation/scheduled_tasks_screen.dart';

/// NavigationRail destinations (tablet/desktop) in display order: Chats | Agents | Files | Settings.
enum RailDestination {
  chats(
    route: AppRoute.chat,
    glyph: FlmNavGlyph.chats,
    icon: Icons.chat_bubble_outline,
    selectedIcon: Icons.chat_bubble,
    label: StringConstants.navChats,
  ),
  tasks(
    route: AppRoute.tasks,
    glyph: FlmNavGlyph.agents,
    icon: Icons.smart_toy_outlined,
    selectedIcon: Icons.smart_toy_rounded,
    label: ScheduledTasksScreen.navLabel,
  ),
  files(
    route: AppRoute.files,
    glyph: FlmNavGlyph.files,
    icon: Icons.folder_outlined,
    selectedIcon: Icons.folder_rounded,
    label: StringConstants.navFiles,
  ),
  settings(
    route: AppRoute.settings,
    glyph: FlmNavGlyph.settings,
    icon: Icons.settings_outlined,
    selectedIcon: Icons.settings,
    label: StringConstants.navSettings,
  );

  /// Route opened when the destination is tapped.
  final AppRoute route;
  final FlmNavGlyph glyph;
  final IconData icon;
  final IconData selectedIcon;
  final String label;

  const RailDestination({
    required this.route,
    required this.glyph,
    required this.icon,
    required this.selectedIcon,
    required this.label,
  });

  /// Destination highlighted while [route] is active.
  static RailDestination forRoute(AppRoute route) => switch (route) {
        AppRoute.chat || AppRoute.studio => RailDestination.chats,
        AppRoute.tasks => RailDestination.tasks,
        AppRoute.files || AppRoute.history => RailDestination.files,
        AppRoute.settings ||
        AppRoute.models ||
        AppRoute.developer =>
          RailDestination.settings,
      };
}

/// Bottom NavigationBar destinations (phone) in display order: Chats | Agents | Files | Settings.
enum BottomNavDestination {
  chats(
    route: AppRoute.chat,
    glyph: FlmNavGlyph.chats,
    icon: Icons.chat_bubble_outline,
    selectedIcon: Icons.chat_bubble,
    label: StringConstants.navChatsCompact,
    tooltip: StringConstants.navChats,
  ),
  tasks(
    route: AppRoute.tasks,
    glyph: FlmNavGlyph.agents,
    icon: Icons.smart_toy_outlined,
    selectedIcon: Icons.smart_toy_rounded,
    label: ScheduledTasksScreen.navLabel,
    tooltip: ScheduledTasksScreen.title,
  ),
  files(
    route: AppRoute.files,
    glyph: FlmNavGlyph.files,
    icon: Icons.folder_outlined,
    selectedIcon: Icons.folder_rounded,
    label: StringConstants.navFiles,
    tooltip: StringConstants.navFiles,
  ),
  settings(
    route: AppRoute.settings,
    glyph: FlmNavGlyph.settings,
    icon: Icons.settings_outlined,
    selectedIcon: Icons.settings,
    label: StringConstants.navSettings,
    tooltip: StringConstants.navSettings,
  );

  /// Route opened when the destination is tapped.
  final AppRoute route;
  final FlmNavGlyph glyph;
  final IconData icon;
  final IconData selectedIcon;
  final String label;
  final String tooltip;

  const BottomNavDestination({
    required this.route,
    required this.glyph,
    required this.icon,
    required this.selectedIcon,
    required this.label,
    required this.tooltip,
  });

  /// Widget key of the destination, e.g. `bottom_nav_chats`.
  Key get key => Key('bottom_nav_$name');

  /// Destination highlighted while [route] is active.
  static BottomNavDestination forRoute(AppRoute route) => switch (route) {
        AppRoute.chat || AppRoute.studio => BottomNavDestination.chats,
        AppRoute.tasks => BottomNavDestination.tasks,
        AppRoute.files || AppRoute.history => BottomNavDestination.files,
        AppRoute.settings ||
        AppRoute.models ||
        AppRoute.developer =>
          BottomNavDestination.settings,
      };
}
