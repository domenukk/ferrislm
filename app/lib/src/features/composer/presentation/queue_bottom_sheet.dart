import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/widgets/dismissible_bottom_sheet_shell.dart';
import '../../../rust/api/mirror/models.dart';
import '../../chat/providers/turn_queue_provider.dart';
import '../providers/composer_provider.dart';
import 'widgets/attachment_dialog_helpers.dart';

/// Reorderable and editable bottom sheet managing the queued messages and multi-step tasks.
class QueueBottomSheet extends ConsumerStatefulWidget {
  const QueueBottomSheet({
    super.key,
    this.showDragHandle = true,
  });

  static const Key dragHandleKey = Key('queue_bottom_sheet_drag_handle');
  static const double _desktopSheetMaxWidth = 600.0;

  /// Whether to render the top drag handle bar (hidden when hosted inside [DismissibleBottomSheetShell]).
  final bool showDragHandle;

  /// Displays the modal bottom sheet.
  static Future<void> show(BuildContext context) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      builder: (ctx) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: const DismissibleBottomSheetShell(
          maxWidth: _desktopSheetMaxWidth,
          dragHandleKey: dragHandleKey,
          child: QueueBottomSheet(showDragHandle: false),
        ),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  @override
  ConsumerState<QueueBottomSheet> createState() => _QueueBottomSheetState();
}

enum _QueueItemMenuAction {
  edit,
  delete,
}

class _QueueBottomSheetState extends ConsumerState<QueueBottomSheet> {
  void _editItemInNormalPrompt(BuildContext context, QueuedMessageItem item) {
    ref.read(composerProvider.notifier).startEditingQueueItem(
          queueId: item.queueId,
          promptText: item.promptText,
          attachmentIds: item.attachmentIds,
        );
    Navigator.of(context).maybePop();
  }

  void _openNormalPromptForNewStep(BuildContext context) {
    ref.read(composerProvider.notifier).startAddingQueueStep();
    Navigator.of(context).maybePop();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final queue = ref.watch(turnQueueProvider);

    return Container(
      constraints: BoxConstraints(
        maxHeight: MediaQuery.sizeOf(context).height *
            LayoutConstants.modalSheetMaxHeightFraction,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        borderRadius: const BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusLarge),
        ),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          if (widget.showDragHandle) _buildDragHandle(theme),
          _buildHeader(context, theme, queue),
          if (queue.isPaused) _buildPausedBanner(theme, queue),
          if (queue.isEmpty)
            _buildEmptyState(theme)
          else
            Flexible(child: _buildItemList(context, theme, queue)),
          _buildFooterActions(context, theme, queue),
        ],
      ),
    );
  }

  Widget _buildDragHandle(ThemeData theme) {
    return Center(
      child: Container(
        margin: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
        width: LayoutConstants.bottomSheetHandleWidth,
        height: LayoutConstants.bottomSheetHandleHeight,
        decoration: BoxDecoration(
          color: theme.colorScheme.onSurfaceVariant.withValues(
            alpha: ThemeConstants.bottomSheetHandleAlpha,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
      ),
    );
  }

  Widget _buildHeader(
    BuildContext context,
    ThemeData theme,
    TurnQueueState queue,
  ) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingTiny,
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.forward_to_inbox_rounded,
            size: LayoutConstants.iconSizeMedium,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              '${StringConstants.queueSheetTitle} (${queue.count})',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
          if (queue.isNotEmpty)
            TextButton(
              key: const Key(
                  ComposerAndCardActionConstants.queueSheetClearButtonKey),
              style: TextButton.styleFrom(
                visualDensity: VisualDensity.compact,
                minimumSize: Size.zero,
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.iconButtonSmallPadding,
                ),
              ),
              onPressed: () =>
                  ref.read(turnQueueProvider.notifier).clearQueue(),
              child: const Text(StringConstants.clearQueue),
            ),
          IconButton(
            key: const Key(
                ComposerAndCardActionConstants.queueSheetCloseButtonKey),
            icon: const Icon(
              Icons.close,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            tooltip: 'Close',
            visualDensity: VisualDensity.compact,
            padding: EdgeInsets.zero,
            constraints: const BoxConstraints.tightFor(
              width: LayoutConstants.iconButtonSmallDimension,
              height: LayoutConstants.iconButtonSmallDimension,
            ),
            onPressed: () => Navigator.of(context).maybePop(),
          ),
        ],
      ),
    );
  }

  Widget _buildPausedBanner(ThemeData theme, TurnQueueState queue) {
    final isError = queue.state == QueueState.pausedOnError;
    final text = isError
        ? StringConstants.queuePausedOnError
        : StringConstants.queuePausedForApproval;
    final color =
        isError ? theme.colorScheme.error : ThemeConstants.yoloAmberStrong;

    return Container(
      margin: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingLarge,
        vertical: LayoutConstants.spacingTiny,
      ),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: color.withValues(alpha: ThemeConstants.queuePausedBannerBgAlpha),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            isError ? Icons.error_outline : Icons.pause_circle_outline,
            color: color,
            size: LayoutConstants.iconSizeMedium,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              text,
              style: theme.textTheme.bodySmall?.copyWith(
                color: color,
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          FilledButton.tonal(
            key: const Key(
                ComposerAndCardActionConstants.queueSheetPauseResumeButtonKey),
            style: FilledButton.styleFrom(
              minimumSize: const Size(LayoutConstants.minTouchTargetSize, 36),
            ),
            onPressed: () => ref.read(turnQueueProvider.notifier).resumeQueue(),
            child: const Text(StringConstants.resumeQueue),
          ),
        ],
      ),
    );
  }

  Widget _buildEmptyState(ThemeData theme) {
    return Padding(
      padding: const EdgeInsets.all(LayoutConstants.spacingXLarge),
      child: Column(
        children: <Widget>[
          Icon(
            Icons.mark_email_unread_outlined,
            size: LayoutConstants.iconSizeXLarge,
            color: theme.colorScheme.onSurfaceVariant.withValues(
              alpha: ThemeConstants.emptyStateIconAlpha,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            StringConstants.queueEmpty,
            style: theme.textTheme.bodyMedium?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }

  PopupMenuButton<_QueueItemMenuAction> _buildCompactItemPopupMenu(
    BuildContext context,
    QueuedMessageItem item,
  ) {
    return PopupMenuButton<_QueueItemMenuAction>(
      icon: const Icon(
        Icons.more_vert_rounded,
        size: LayoutConstants.iconSizeSmall,
      ),
      tooltip: StringConstants.moreActionsTooltip,
      onSelected: (_QueueItemMenuAction action) {
        switch (action) {
          case _QueueItemMenuAction.edit:
            _editItemInNormalPrompt(context, item);
          case _QueueItemMenuAction.delete:
            ref.read(turnQueueProvider.notifier).removeItem(item.queueId);
        }
      },
      itemBuilder: (ctx) => const <PopupMenuEntry<_QueueItemMenuAction>>[
        PopupMenuItem<_QueueItemMenuAction>(
          value: _QueueItemMenuAction.edit,
          child: Row(
            children: <Widget>[
              Icon(
                Icons.edit_outlined,
                size: LayoutConstants.iconSizeSmall,
              ),
              SizedBox(width: LayoutConstants.spacingSmall),
              Text(StringConstants.editPromptAction),
            ],
          ),
        ),
        PopupMenuItem<_QueueItemMenuAction>(
          value: _QueueItemMenuAction.delete,
          child: Row(
            children: <Widget>[
              Icon(
                Icons.delete_outline,
                size: LayoutConstants.iconSizeSmall,
              ),
              SizedBox(width: LayoutConstants.spacingSmall),
              Text(StringConstants.deleteStepAction),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildItemTrailing(
    BuildContext context,
    QueuedMessageItem item,
    int index,
    bool isCompact,
  ) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        IconButton(
          key: Key(
            '${ComposerAndCardActionConstants.queueItemFastTrackButtonKeyPrefix}${item.queueId}',
          ),
          icon: Icon(
            Icons.flash_on_outlined,
            size: LayoutConstants.iconSizeSmall,
            color: Theme.of(context).colorScheme.onSurfaceVariant,
          ),
          tooltip: StringConstants.sendNowInterrupt,
          constraints: const BoxConstraints(
            minWidth: LayoutConstants.minTouchTargetSize,
            minHeight: LayoutConstants.minTouchTargetSize,
          ),
          onPressed: () {
            final TurnQueueNotifier queueNotifier =
                ref.read(turnQueueProvider.notifier);
            Navigator.of(context).maybePop();
            queueNotifier.interruptAndSendNow(item.queueId);
          },
        ),
        if (isCompact)
          _buildCompactItemPopupMenu(context, item)
        else ...<Widget>[
          IconButton(
            key: Key(
              '${ComposerAndCardActionConstants.queueItemEditButtonKeyPrefix}${item.queueId}',
            ),
            icon: const Icon(
              Icons.edit_outlined,
              size: LayoutConstants.iconSizeSmall,
            ),
            tooltip: StringConstants.editQueuedPrompt,
            constraints: const BoxConstraints(
              minWidth: LayoutConstants.minTouchTargetSize,
              minHeight: LayoutConstants.minTouchTargetSize,
            ),
            onPressed: () => _editItemInNormalPrompt(context, item),
          ),
          IconButton(
            key: Key(
              '${ComposerAndCardActionConstants.queueItemDeleteButtonKeyPrefix}${item.queueId}',
            ),
            icon: const Icon(
              Icons.delete_outline,
              size: LayoutConstants.iconSizeSmall,
            ),
            tooltip: StudioAndAttachmentStrings.removeFromQueueTooltip,
            constraints: const BoxConstraints(
              minWidth: LayoutConstants.minTouchTargetSize,
              minHeight: LayoutConstants.minTouchTargetSize,
            ),
            onPressed: () =>
                ref.read(turnQueueProvider.notifier).removeItem(item.queueId),
          ),
        ],
        ReorderableDragStartListener(
          index: index,
          child: MouseRegion(
            cursor: SystemMouseCursors.grab,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 4.0),
              child: Icon(
                Icons.drag_handle_rounded,
                size: LayoutConstants.iconSizeMedium,
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildQueueItemCard(
    BuildContext context,
    ThemeData theme,
    QueuedMessageItem item,
    int index,
    bool isCompact,
  ) {
    final bool isNextTurn = item.kind is QueueItemKind_NextTurn;
    final String stepInfo = item.kind is QueueItemKind_TaskStep
        ? '${StringConstants.queueStepPrefix}${(item.kind as QueueItemKind_TaskStep).stepIndex}${StringConstants.queueStepOf}${(item.kind as QueueItemKind_TaskStep).totalSteps}'
        : StringConstants.queueNextTurnBadge;

    final Widget badgeWidget = Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: isNextTurn
            ? ThemeConstants.primarySeedColor.withValues(
                alpha: ThemeConstants.queueBadgeNextTurnBgAlpha,
              )
            : theme.colorScheme.secondaryContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Text(
        stepInfo,
        style: theme.textTheme.labelSmall?.copyWith(
          fontWeight: FontWeight.bold,
          color: isNextTurn
              ? ThemeConstants.primarySeedColor
              : theme.colorScheme.onSecondaryContainer,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
    );

    return Padding(
      key: ValueKey(item.queueId),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: 3.0,
      ),
      child: Material(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.65),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        clipBehavior: Clip.antiAlias,
        child: ListTile(
          contentPadding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingTiny,
          ),
          leading: isCompact
              ? null
              : Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: <Widget>[badgeWidget],
                ),
          title: isCompact
              ? Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    badgeWidget,
                    const SizedBox(height: LayoutConstants.spacingTiny),
                    Text(
                      item.promptText,
                      maxLines: 2,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodyMedium,
                    ),
                  ],
                )
              : Text(
                  item.promptText,
                  maxLines: 2,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodyMedium,
                ),
          trailing: _buildItemTrailing(context, item, index, isCompact),
        ),
      ),
    );
  }

  Widget _buildItemList(
    BuildContext context,
    ThemeData theme,
    TurnQueueState queue,
  ) {
    final bool isCompact = MediaQuery.sizeOf(context).width <
        LayoutConstants.queueCompactBreakpoint;

    return ReorderableListView.builder(
      shrinkWrap: true,
      buildDefaultDragHandles: false,
      itemCount: queue.items.length,
      onReorder: (oldIndex, newIndex) =>
          ref.read(turnQueueProvider.notifier).reorder(oldIndex, newIndex),
      itemBuilder: (ctx, index) => _buildQueueItemCard(
        context,
        theme,
        queue.items[index],
        index,
        isCompact,
      ),
    );
  }

  Widget _buildFooterActions(
    BuildContext context,
    ThemeData theme,
    TurnQueueState queue,
  ) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMedium,
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            child: OutlinedButton.icon(
              key: const Key(
                  ComposerAndCardActionConstants.queueSheetAddStepButtonKey),
              style: OutlinedButton.styleFrom(
                visualDensity: VisualDensity.compact,
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingTiny,
                ),
                textStyle: theme.textTheme.labelMedium,
                minimumSize: const Size(0, LayoutConstants.minTouchTargetSize),
              ),
              icon: const Icon(Icons.add, size: LayoutConstants.iconSizeSmall),
              label: const Text(StringConstants.addStepToQueue),
              onPressed: () => _openNormalPromptForNewStep(context),
            ),
          ),
          if (!queue.isPaused) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingSmall),
            // Both footer actions are peers. Left un-flexed, this button took
            // its natural width and starved the "Add Step" label down to
            // ~23 dp at 320 dp, overflowing the Row.
            Expanded(
              child: FilledButton.tonalIcon(
                key: const Key(
                  ComposerAndCardActionConstants.queueSheetPauseResumeButtonKey,
                ),
                style: FilledButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingTiny,
                  ),
                  textStyle: theme.textTheme.labelMedium,
                  minimumSize:
                      const Size(0, LayoutConstants.minTouchTargetSize),
                ),
                icon: const Icon(
                  Icons.pause,
                  size: LayoutConstants.iconSizeSmall,
                ),
                label: const Text(StringConstants.pauseQueue),
                onPressed: () =>
                    ref.read(turnQueueProvider.notifier).pauseQueue(),
              ),
            ),
          ],
        ],
      ),
    );
  }
}
