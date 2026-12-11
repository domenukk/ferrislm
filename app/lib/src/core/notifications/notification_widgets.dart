import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../features/model/presentation/widgets/onboarding_svg_icons.dart';
import 'notification_coordinator.dart';

/// Consumer wrapper rendering at most **1** floating [`ToastPill`] when [`NotificationCoordinatorState.activeToast`] is non-null (`L107.D.1`).
class FloatingToastPill extends ConsumerStatefulWidget {
  const FloatingToastPill({super.key});

  @override
  ConsumerState<FloatingToastPill> createState() => _FloatingToastPillState();
}

class _FloatingToastPillState extends ConsumerState<FloatingToastPill> {
  NotificationCoordinator? _coordinator;

  @override
  void dispose() {
    _coordinator?.cancelPendingTimers();
    NotificationCoordinator.shared.cancelPendingTimers();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    _coordinator = ref.read(notificationCoordinatorProvider.notifier);
    final active = ref.watch(notificationCoordinatorProvider).activeToast;
    if (active == null) {
      return const SizedBox.shrink();
    }
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
      child: Align(
        alignment: Alignment.bottomCenter,
        child: ToastPill(
          notice: active,
          onDismiss: () => ref
              .read(notificationCoordinatorProvider.notifier)
              .dismissActiveToast(),
        ),
      ),
    );
  }
}

/// Single floating `ToastPill` widget (`max 1 visible at a time`, `Slot 3`) (`L107.D.1`).
class ToastPill extends StatelessWidget {
  final UserNoticeItem notice;
  final VoidCallback? onDismiss;

  const ToastPill({
    super.key,
    required this.notice,
    this.onDismiss,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Material(
      key: const Key('active_toast_pill'),
      elevation: 3,
      borderRadius: BorderRadius.circular(999),
      color: theme.colorScheme.inverseSurface,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 8),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: switch (notice.severity) {
                NoticeSeverity.error => OnboardingSvgGlyph.alertCircle,
                NoticeSeverity.warning => OnboardingSvgGlyph.compass,
                NoticeSeverity.success => OnboardingSvgGlyph.readyCheck,
                NoticeSeverity.info => OnboardingSvgGlyph.reasoningSpark,
              },
              fallbackIcon: switch (notice.severity) {
                NoticeSeverity.error => Icons.error_outline_rounded,
                NoticeSeverity.warning => Icons.warning_amber_rounded,
                NoticeSeverity.success => Icons.check_circle_outline_rounded,
                NoticeSeverity.info => Icons.info_outline_rounded,
              },
              size: 16,
              color: theme.colorScheme.onInverseSurface,
              isHighlighted: true,
            ),
            const SizedBox(width: 8),
            Flexible(
              child: Text(
                notice.formattedBadgeTitle,
                key: const Key('active_toast_pill_title'),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelMedium?.copyWith(
                  color: theme.colorScheme.onInverseSurface,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            if (onDismiss != null) ...<Widget>[
              const SizedBox(width: 6),
              InkWell(
                key: const Key('active_toast_pill_dismiss'),
                onTap: onDismiss,
                child: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.closeX,
                  fallbackIcon: Icons.close_rounded,
                  size: 15,
                  color: theme.colorScheme.onInverseSurface,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

/// Drawer displaying historical notices archived by [`NotificationCoordinator`] (`L107.D.1`).
class NotificationHistoryDrawer extends ConsumerWidget {
  const NotificationHistoryDrawer({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final history = ref.watch(notificationCoordinatorProvider).history;
    return Material(
      key: const Key('notification_history_drawer'),
      color: theme.colorScheme.surface,
      borderRadius: const BorderRadius.vertical(top: Radius.circular(16.0)),
      clipBehavior: Clip.antiAlias,
      child: SafeArea(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Padding(
              padding: const EdgeInsets.fromLTRB(16, 10, 8, 10),
              child: Row(
                children: <Widget>[
                  Icon(
                    Icons.notifications_none_rounded,
                    size: 20,
                    color: theme.colorScheme.primary,
                  ),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      'Notification History (${history.length})',
                      style: theme.textTheme.titleMedium?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                  if (Navigator.of(context).canPop())
                    IconButton(
                      key: const Key('notification_history_close_button'),
                      tooltip: 'Close',
                      icon: const Icon(Icons.close_rounded, size: 20),
                      onPressed: () => Navigator.of(context).maybePop(),
                    ),
                ],
              ),
            ),
            const Divider(height: 1),
            Expanded(
              child: history.isEmpty
                  ? Center(
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        children: <Widget>[
                          Icon(
                            Icons.notifications_paused_outlined,
                            size: 36,
                            color: theme.colorScheme.onSurfaceVariant
                                .withValues(alpha: 0.6),
                          ),
                          const SizedBox(height: 8),
                          Text(
                            'No notifications recorded',
                            style: theme.textTheme.bodyMedium?.copyWith(
                              color: theme.colorScheme.onSurfaceVariant,
                            ),
                          ),
                        ],
                      ),
                    )
                  : ListView.builder(
                      itemCount: history.length,
                      itemBuilder: (ctx, idx) {
                        final item = history[history.length - 1 - idx];
                        return ListTile(
                          dense: true,
                          title: Text(item.formattedBadgeTitle),
                          subtitle:
                              item.detail != null ? Text(item.detail!) : null,
                        );
                      },
                    ),
            ),
          ],
        ),
      ),
    );
  }
}
