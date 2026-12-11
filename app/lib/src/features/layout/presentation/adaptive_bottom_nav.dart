import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../../core/widgets/flm_nav_icon.dart';
import '../../ferris_game/providers/ferris_game_provider.dart';
import 'adaptive_navigation_destinations.dart';

/// Bottom NavigationBar for phone viewports (< 600 dp) with custom pill indicator,
/// typography, and icons.
class AdaptiveBottomNav extends ConsumerWidget {
  static const double _barHeight = 62.0;
  static const double _indicatorDarkAlpha = 0.16;
  static const double _indicatorLightAlpha = 0.12;

  final RouterState routerState;

  const AdaptiveBottomNav({
    super.key,
    required this.routerState,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;

    return ColoredBox(
      color: theme.colorScheme.surfaceContainerLowest,
      child: NavigationBarTheme(
        data: NavigationBarThemeData(
          height: _barHeight,
          backgroundColor: theme.colorScheme.surfaceContainerLowest,
          surfaceTintColor: Colors.transparent,
          elevation: 0.0,
          indicatorColor: theme.colorScheme.primary.withValues(
            alpha: isDark ? _indicatorDarkAlpha : _indicatorLightAlpha,
          ),
          indicatorShape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(14.0),
          ),
          labelTextStyle: WidgetStateProperty.resolveWith((states) {
            final bool selected = states.contains(WidgetState.selected);
            return theme.textTheme.labelSmall?.copyWith(
              fontSize: 11.5,
              fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
              letterSpacing: -0.1,
              color: selected
                  ? theme.colorScheme.primary
                  : theme.colorScheme.onSurfaceVariant,
            );
          }),
        ),
        child: NavigationBar(
          height: _barHeight,
          backgroundColor: theme.colorScheme.surfaceContainerLowest,
          surfaceTintColor: Colors.transparent,
          elevation: 0.0,
          selectedIndex:
              BottomNavDestination.forRoute(routerState.currentRoute).index,
          onDestinationSelected: (idx) {
            if (ref.read(ferrisGameProvider).isOverlayOpen) {
              ref.read(ferrisGameProvider.notifier).pauseAndMinimizeToChat();
            }
            final target = BottomNavDestination.values[idx].route;
            if (target == routerState.currentRoute && target == AppRoute.chat) {
              ref.read(routerProvider.notifier).openChat(clearHistory: true);
            } else {
              ref.read(routerProvider.notifier)
                ..clearHistory()
                ..navigateTo(target, addToHistory: false);
            }
          },
          destinations: <Widget>[
            for (final destination in BottomNavDestination.values)
              NavigationDestination(
                key: destination.key,
                icon: FlmNavIcon(
                  glyph: destination.glyph,
                  fallbackIcon: destination.icon,
                  isSelected: false,
                  size: 22.0,
                ),
                selectedIcon: FlmNavIcon(
                  glyph: destination.glyph,
                  fallbackIcon: destination.selectedIcon,
                  isSelected: true,
                  size: 22.0,
                ),
                label: destination.label,
                tooltip: destination.tooltip,
              ),
          ],
        ),
      ),
    );
  }
}
