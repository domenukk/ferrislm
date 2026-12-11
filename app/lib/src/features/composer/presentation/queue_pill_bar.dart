import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/composer_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../chat/providers/turn_queue_provider.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'queue_bottom_sheet.dart';

/// Compact interactive Queue Pill Bar rendered directly above the composer when items are queued.
class QueuePillBar extends ConsumerWidget {
  const QueuePillBar({super.key});

  static const Color _lightPausedAmberFg = Color(0xFF92400E);
  static const Size _trailingButtonMinSize = Size(32, 32);
  static const BoxConstraints _trailingButtonConstraints = BoxConstraints(
    minWidth: 32,
    minHeight: 32,
  );

  List<Widget> _buildTrailingButtons(
    BuildContext context,
    WidgetRef ref,
    ThemeData theme,
    TurnQueueState queue,
    bool isPaused,
  ) {
    final ButtonStyle compactStyle = IconButton.styleFrom(
      minimumSize: _trailingButtonMinSize,
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      padding: EdgeInsets.zero,
    );
    final Color restingIconColor = theme.colorScheme.onSurfaceVariant;
    return <Widget>[
      if (queue.nextItem != null)
        IconButton(
          key: const Key(
              ComposerAndCardActionConstants.queuePillFastTrackButtonKey),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.bolt,
            fallbackIcon: Icons.flash_on_rounded,
            size: LayoutConstants.iconSizeSmall,
            color: restingIconColor,
          ),
          tooltip: StringConstants.sendNowInterrupt,
          style: compactStyle,
          visualDensity: VisualDensity.compact,
          constraints: _trailingButtonConstraints,
          onPressed: () {
            final nextId = queue.nextItem?.queueId;
            if (nextId != null) {
              ref.read(turnQueueProvider.notifier).interruptAndSendNow(nextId);
            }
          },
        ),
      IconButton(
        key: const Key(
            ComposerAndCardActionConstants.queuePillPauseResumeButtonKey),
        icon: OnboardingSvgIcon(
          glyph: isPaused
              ? OnboardingSvgGlyph.playTriangle
              : OnboardingSvgGlyph.pause,
          fallbackIcon: isPaused ? Icons.play_arrow : Icons.pause,
          size: LayoutConstants.iconSizeSmall,
          color: isPaused
              ? (theme.brightness == Brightness.dark
                  ? ThemeConstants.yoloAmberLight
                  : _lightPausedAmberFg)
              : restingIconColor,
        ),
        tooltip:
            isPaused ? StringConstants.resumeQueue : StringConstants.pauseQueue,
        style: compactStyle,
        visualDensity: VisualDensity.compact,
        constraints: _trailingButtonConstraints,
        onPressed: () {
          if (isPaused) {
            ref.read(turnQueueProvider.notifier).resumeQueue();
          } else {
            ref.read(turnQueueProvider.notifier).pauseQueue();
          }
        },
      ),
      IconButton(
        key: const Key(
            ComposerAndCardActionConstants.queuePillExpandSheetButtonKey),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.chevronUp,
          fallbackIcon: Icons.expand_less,
          size: LayoutConstants.iconSizeMedium,
          color: restingIconColor,
        ),
        tooltip: StringConstants.queueSheetTitle,
        style: compactStyle,
        visualDensity: VisualDensity.compact,
        constraints: _trailingButtonConstraints,
        onPressed: () => QueueBottomSheet.show(context),
      ),
    ];
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final queue = ref.watch(turnQueueProvider);
    if (queue.isEmpty) return const SizedBox.shrink();

    final theme = Theme.of(context);
    final count = queue.count;
    final nextText = queue.nextItem?.promptText ?? '';
    final isPaused = queue.isPaused;
    final bool isNarrow =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingTiny,
      ),
      child: Material(
        key: const Key(ComposerConstants.queuePillBarKey),
        type: MaterialType.transparency,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        child: InkWell(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          onTap: () => QueueBottomSheet.show(context),
          child: Container(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
              vertical: LayoutConstants.spacingMicro,
            ),
            decoration: BoxDecoration(
              color: isPaused
                  ? ThemeConstants.yoloAmberDeep.withValues(
                      alpha: ThemeConstants.queuePillPausedBgAlpha,
                    )
                  : theme.colorScheme.surfaceContainerHigh,
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
            child: Row(
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: isPaused
                      ? OnboardingSvgGlyph.pause
                      : OnboardingSvgGlyph.queueNext,
                  fallbackIcon: isPaused
                      ? Icons.pause_circle_outline
                      : Icons.forward_to_inbox_rounded,
                  size: LayoutConstants.iconSizeMedium,
                  color: isPaused
                      ? (theme.brightness == Brightness.dark
                          ? ThemeConstants.yoloAmberLight
                          : _lightPausedAmberFg)
                      : theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    isPaused
                        ? (isNarrow
                            ? '$count ${StringConstants.queueMessagesQueued} ${StringConstants.queuePausedSuffix} · "$nextText"'
                            : '$count ${StringConstants.queueMessagesQueued} ${StringConstants.queuePausedSuffix} · ${StringConstants.queuePillNext} "$nextText"')
                        : (isNarrow
                            ? '$count ${StringConstants.queueMessagesQueued} · "$nextText"'
                            : '$count ${StringConstants.queueMessagesQueued} · ${StringConstants.queuePillNext} "$nextText"'),
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontWeight: FontWeight.w600,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                      color: isPaused
                          ? (theme.brightness == Brightness.dark
                              ? ThemeConstants.yoloAmberLight
                              : _lightPausedAmberFg)
                          : theme.colorScheme.onSurface,
                    ),
                  ),
                ),
                ..._buildTrailingButtons(context, ref, theme, queue, isPaused),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
