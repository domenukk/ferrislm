import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/services/tts_service.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../composer/presentation/widgets/attachment_dialog_helpers.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/chat_message.dart';
import 'edit_branch_dialog.dart';
import 'markdown_fullscreen_modal.dart';
import 'stats_popover.dart';
import 'widgets/message_branch_switcher.dart';
import 'widgets/message_turn_metadata_dialog.dart';

export 'widgets/message_branch_switcher.dart';
export 'widgets/message_turn_metadata_dialog.dart';

/// Action toolbar for copy, TTS read-aloud, branch switching, editing, quote-reply, and stats.
class MessageActionsBar extends ConsumerWidget {
  final ChatMessage message;
  final VoidCallback? onRegenerate;
  final VoidCallback? onMovePromptToComposer;
  final ValueChanged<int>? onSwitchBranch;
  final ValueChanged<String>? onEditAndBranch;
  final ValueChanged<String>? onQuoteReply;
  final VoidCallback? onDeleteBranch;
  final VoidCallback? onCompareBranches;
  final VoidCallback? onSynthesizeBranches;
  final VoidCallback? onForkBranch;
  final bool compact;

  const MessageActionsBar({
    super.key,
    required this.message,
    this.onRegenerate,
    this.onMovePromptToComposer,
    this.onSwitchBranch,
    this.onEditAndBranch,
    this.onQuoteReply,
    this.onDeleteBranch,
    this.onCompareBranches,
    this.onSynthesizeBranches,
    this.onForkBranch,
    this.compact = false,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final theme = Theme.of(context);
    final isAssistant = message.role.isAssistant;
    final isThisSpeaking = ref.watch(
      ttsProvider.select(
        (t) => t.isSpeaking && t.activeMessageId == message.id,
      ),
    );
    final mutedIconColor = theme.colorScheme.onSurfaceVariant;
    final btnSize = compact ? 24.0 : 28.0;
    final iconSize = compact ? 12.5 : 14.0;

    return IconTheme(
      data: IconThemeData(
        color: mutedIconColor,
        size: iconSize,
      ),
      child: Wrap(
        spacing: 0.0,
        runSpacing: 2.0,
        crossAxisAlignment: WrapCrossAlignment.center,
        children: <Widget>[
          if (message.hasSiblings)
            MessageBranchSwitcher(
              currentBranchIndex: message.activeBranchIndex,
              totalBranches: message.siblingBranches.isEmpty
                  ? 1
                  : message.siblingBranches.length,
              onSwitchBranch: onSwitchBranch,
              onCompareBranches: onCompareBranches,
              onSynthesizeBranches: onSynthesizeBranches,
            ),
          ..._buildPrimaryActions(
            context,
            ref,
            theme: theme,
            mutedIconColor: mutedIconColor,
            btnSize: btnSize,
            iconSize: iconSize,
            isAssistant: isAssistant,
            isThisSpeaking: isThisSpeaking,
          ),
          ..._buildMetadataActions(
            context,
            theme,
            mutedIconColor: mutedIconColor,
            btnSize: btnSize,
            iconSize: iconSize,
          ),
        ],
      ),
    );
  }

  List<Widget> _buildPrimaryActions(
    BuildContext context,
    WidgetRef ref, {
    required ThemeData theme,
    required Color mutedIconColor,
    required double btnSize,
    required double iconSize,
    required bool isAssistant,
    required bool isThisSpeaking,
  }) {
    final constraints = BoxConstraints(minWidth: btnSize, minHeight: btnSize);
    return <Widget>[
      IconButton(
        visualDensity: VisualDensity.compact,
        padding: EdgeInsets.zero,
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.copySheets,
          fallbackIcon: Icons.copy_outlined,
          size: iconSize,
          color: mutedIconColor,
        ),
        tooltip: StringConstants.copyMessage,
        constraints: constraints,
        onPressed: () => _copyToClipboard(context),
      ),
      if (!compact)
        IconButton(
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          key: Key('share_message_${message.id}'),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.shareNodes,
            fallbackIcon: Icons.share_outlined,
            size: iconSize,
            color: mutedIconColor,
          ),
          tooltip: StudioAndAttachmentStrings.shareMessage,
          constraints: constraints,
          onPressed: () => _shareMessage(context),
        ),
      if (!isAssistant && message.content.trim().isNotEmpty)
        IconButton(
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          key: Key('fullscreen_markdown_${message.id}'),
          icon: Icon(
            Icons.fullscreen_rounded,
            size: iconSize,
            color: mutedIconColor,
          ),
          tooltip: 'Open Fullscreen Markdown View',
          constraints: constraints,
          onPressed: () => MarkdownFullscreenModal.show(
            context,
            markdown: message.content,
            title: 'User Prompt',
          ),
        ),
      if (isAssistant && (!compact || isThisSpeaking))
        IconButton(
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          icon: isThisSpeaking
              ? OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.stopSquare,
                  fallbackIcon: Icons.stop_circle_outlined,
                  size: iconSize,
                  color: theme.colorScheme.primary,
                )
              : Icon(
                  Icons.volume_up_outlined,
                  size: iconSize,
                  color: mutedIconColor,
                ),
          tooltip: isThisSpeaking
              ? 'Stop Reading Aloud'
              : 'Read Response Aloud (TTS)',
          constraints: constraints,
          onPressed: () => ref
              .read(ttsProvider.notifier)
              .toggleSpeakMessage(message.id, message.content),
        ),
      if (isAssistant && onRegenerate != null)
        IconButton(
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.refreshCw,
            fallbackIcon: Icons.refresh_outlined,
            size: iconSize,
            color: mutedIconColor,
          ),
          tooltip: StringConstants.regenerate,
          constraints: constraints,
          onPressed: onRegenerate,
        ),
      IconButton(
        visualDensity: VisualDensity.compact,
        padding: EdgeInsets.zero,
        key: Key('edit_message_to_composer_${message.id}'),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.editPen,
          fallbackIcon: Icons.edit_outlined,
          size: iconSize,
          color: mutedIconColor,
        ),
        tooltip: StringConstants.editAndBranch,
        constraints: constraints,
        onPressed: () {
          if (onMovePromptToComposer != null) {
            onMovePromptToComposer!();
          } else {
            _showEditDialog(context);
          }
        },
      ),
      if (!compact && onQuoteReply != null)
        IconButton(
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          icon: Icon(
            Icons.format_quote_outlined,
            size: iconSize,
            color: mutedIconColor,
          ),
          tooltip: StringConstants.quoteReply,
          constraints: constraints,
          onPressed: () => onQuoteReply!(message.content),
        ),
      if (onForkBranch != null)
        IconButton(
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          icon: Icon(
            Icons.call_split_rounded,
            size: iconSize,
            color: mutedIconColor,
          ),
          tooltip: StringConstants.forkBranch,
          constraints: constraints,
          onPressed: onForkBranch,
        ),
    ];
  }

  bool get _isRemoteMessageBinding {
    final String? backend = message.effectiveModelBinding?.backend;
    return backend == 'cloud' ||
        backend == 'remote' ||
        (message.effectiveModelBinding?.modelId.startsWith('cloud:') ?? false);
  }

  List<Widget> _buildMetadataActions(
    BuildContext context,
    ThemeData theme, {
    required Color mutedIconColor,
    required double btnSize,
    required double iconSize,
  }) {
    final bool isRemote = _isRemoteMessageBinding;
    return <Widget>[
      if (!compact && message.stats != null)
        Semantics(
          button: true,
          label: StringConstants.statsPopoverTitle,
          excludeSemantics: true,
          onTap: () => StatsPopover.show(
            context,
            message.stats!,
            isRemote: isRemote,
          ),
          child: Tooltip(
            message: StringConstants.statsPopoverTitle,
            child: InkWell(
              key: Key('message_stats_pill_${message.id}'),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
              onTap: () => StatsPopover.show(
                context,
                message.stats!,
                isRemote: isRemote,
              ),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 5.0,
                  vertical: 3.0,
                ),
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  children: <Widget>[
                    Icon(
                      Icons.speed_outlined,
                      size: iconSize - 1.5,
                      color: mutedIconColor,
                    ),
                    const SizedBox(width: 3.5),
                    Text(
                      '${message.stats!.tokensPerSecond.toStringAsFixed(1)} tok/s · '
                      '${FormattingUtils.formatDuration(message.stats!.totalDuration)}',
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontSize: 10.0,
                        fontFamily: ThemeConstants.monospaceFontFamily,
                        fontFamilyFallback:
                            ThemeConstants.monospaceFontFallback,
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                        color: mutedIconColor,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      if (!compact)
        IconButton(
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          key: Key('message_timestamp_button_${message.id}'),
          icon: Icon(
            Icons.schedule_outlined,
            size: iconSize,
            color: mutedIconColor,
          ),
          tooltip: StudioAndAttachmentStrings.turnTimestampsTitle,
          constraints: BoxConstraints(minWidth: btnSize, minHeight: btnSize),
          onPressed: () => MessageTurnMetadataDialog.show(
            context,
            message: message,
          ),
        ),
      if (!compact && message.hasSiblings && onDeleteBranch != null)
        IconButton(
          visualDensity: VisualDensity.compact,
          icon: Icon(
            Icons.delete_outline,
            size: LayoutConstants.iconSizeSmall,
            color: mutedIconColor,
          ),
          tooltip: StringConstants.deleteBranch,
          constraints: const BoxConstraints(minWidth: 34.0, minHeight: 34.0),
          onPressed: () => _confirmDeleteBranch(context),
        ),
    ];
  }

  void _copyToClipboard(BuildContext context) {
    Clipboard.setData(ClipboardData(text: message.content));
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(
        content: const Text(StringConstants.copiedToClipboard),
        duration: ThemeConstants.animationFast * 8,
      ),
    );
  }

  Future<void> _shareMessage(BuildContext context) async {
    final buffer = StringBuffer();
    if (!message.reasoning.isEmpty) {
      buffer.writeln(
          '${StudioAndAttachmentStrings.trajectoryShareThinkingHeading}${message.reasoning.text.trim()}');
      buffer.writeln();
    }
    for (final tool in message.tools) {
      buffer.writeln(
          '${StudioAndAttachmentStrings.trajectoryShareToolHeading} (${tool.name}):** `${tool.rawArgs}`');
      if (tool.resultPreview != null && tool.resultPreview!.isNotEmpty) {
        buffer.writeln('  Result: `${tool.resultPreview}`');
      }
    }
    if (message.content.trim().isNotEmpty) {
      buffer.writeln(message.content.trim());
    }
    final payload = buffer.toString().trim().isEmpty
        ? message.content
        : buffer.toString().trim();
    await Clipboard.setData(ClipboardData(text: payload));
    if (context.mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content:
              const Text(StudioAndAttachmentStrings.sharedMessageConfirmation),
          duration: ThemeConstants.animationFast * 8,
        ),
      );
    }
    try {
      const channel =
          MethodChannel(StudioAndAttachmentStrings.serviceChannelName);
      await channel.invokeMethod<bool>(
        StudioAndAttachmentStrings.serviceShareTextMethod,
        <String, dynamic>{
          StudioAndAttachmentStrings.serviceShareTextArgText: payload,
          StudioAndAttachmentStrings.serviceShareTextArgTitle:
              StudioAndAttachmentStrings.shareMessage,
        },
      );
    } on Object catch (err, st) {
      debugPrint('Native share sheet fallback to clipboard: $err\n$st');
    }
  }

  void _showEditDialog(BuildContext context) {
    EditBranchDialog.show(
      context,
      initialText: message.content,
      onConfirm: (text) => onEditAndBranch?.call(text),
    );
  }

  void _confirmDeleteBranch(BuildContext context) {
    bool completed = false;
    ModalGate.show<void>(
      context: context,
      builder: (ctx) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: AlertDialog(
          title: const Text(StringConstants.confirmTitle),
          content: const Text(StringConstants.deleteBranchWarning),
          actions: <Widget>[
            TextButton(
              onPressed: () => Navigator.of(ctx).pop(),
              child: const Text(StringConstants.cancel),
            ),
            FilledButton(
              onPressed: () {
                Navigator.of(ctx).pop();
                onDeleteBranch?.call();
              },
              child: const Text(StringConstants.confirm),
            ),
          ],
        ),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }
}
