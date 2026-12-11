import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../../core/widgets/brand_icon.dart';
import '../../../core/widgets/flm_nav_icon.dart';
import '../../ferris_game/providers/ferris_game_provider.dart';
import 'adaptive_navigation_destinations.dart';

/// NavigationRail component for tablet and desktop viewports with responsive scrolling
/// and brand header icon.
class AdaptiveNavRail extends ConsumerWidget {
  final RouterState routerState;
  final VoidCallback? onBeforeNavigate;

  const AdaptiveNavRail({
    super.key,
    required this.routerState,
    this.onBeforeNavigate,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final bool isChat = routerState.currentRoute == AppRoute.chat;

    return LayoutBuilder(
      builder: (context, constraints) {
        return SingleChildScrollView(
          child: ConstrainedBox(
            constraints: BoxConstraints(minHeight: constraints.maxHeight),
            child: IntrinsicHeight(
              child: NavigationRail(
                backgroundColor: theme.colorScheme.surface,
                indicatorColor: ThemeConstants.primarySeedColor.withValues(
                  alpha: isDark ? 0.18 : 0.12,
                ),
                indicatorShape: RoundedRectangleBorder(
                  borderRadius: BorderRadius.circular(12.0),
                ),
                selectedIndex: RailDestination.forRoute(
                  routerState.currentRoute,
                ).index,
                minWidth: LayoutConstants.railCompactNavWidth,
                labelType: NavigationRailLabelType.none,
                groupAlignment: -1.0,
                leading: Padding(
                  padding: const EdgeInsets.only(
                    top: LayoutConstants.spacingSmall,
                    bottom: LayoutConstants.spacingMedium,
                  ),
                  child: RepaintBoundary(
                    child: IgnorePointer(
                      ignoring: !isChat,
                      child: const BrandIcon(
                        size: LayoutConstants.iconSizeLarge,
                        animateWhenIdle: false,
                      ),
                    ),
                  ),
                ),
                onDestinationSelected: (idx) {
                  onBeforeNavigate?.call();
                  if (ref.read(ferrisGameProvider).isOverlayOpen) {
                    ref
                        .read(ferrisGameProvider.notifier)
                        .pauseAndMinimizeToChat();
                  }
                  final target = RailDestination.values[idx].route;
                  if (target == routerState.currentRoute &&
                      target == AppRoute.chat) {
                    ref
                        .read(routerProvider.notifier)
                        .openChat(clearHistory: true);
                  } else {
                    ref.read(routerProvider.notifier).navigateTo(target);
                  }
                },
                destinations: <NavigationRailDestination>[
                  for (final destination in RailDestination.values)
                    NavigationRailDestination(
                      icon: Tooltip(
                        message: destination.label,
                        excludeFromSemantics: true,
                        child: FlmNavIcon(
                          glyph: destination.glyph,
                          fallbackIcon: destination.icon,
                          isSelected: false,
                          size: 22.0,
                        ),
                      ),
                      selectedIcon: Tooltip(
                        message: destination.label,
                        excludeFromSemantics: true,
                        child: FlmNavIcon(
                          glyph: destination.glyph,
                          fallbackIcon: destination.selectedIcon,
                          isSelected: true,
                          size: 22.0,
                        ),
                      ),
                      label: Text(destination.label),
                    ),
                ],
              ),
            ),
          ),
        );
      },
    );
  }
}
