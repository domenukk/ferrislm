import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/utils/formatting_utils.dart';
import '../../../composer/presentation/widgets/attachment_dialog_helpers.dart';
import '../../models/chat_message.dart';

/// Modal dialog for inspecting turn timestamps, execution metadata, token estimates, and tool invocations.
class MessageTurnMetadataDialog extends StatelessWidget {
  static const String _defaultStatusName = 'completed';
  static const String _emptyCompletedBadgeLabel = 'No response';

  final ChatMessage message;

  const MessageTurnMetadataDialog({
    super.key,
    required this.message,
  });

  static String formatExecutionStatusLabel(ChatMessage message) {
    if (message.isEmptyCompleted) {
      return _emptyCompletedBadgeLabel;
    }
    final String rawName = message.executionStatus?.name ?? _defaultStatusName;
    final String spaced = rawName.replaceAllMapped(
      RegExp(r'([a-z])([A-Z])'),
      (Match m) => '${m.group(1)} ${m.group(2)}',
    );
    if (spaced.isEmpty) return spaced;
    return '${spaced[0].toUpperCase()}${spaced.substring(1).toLowerCase()}';
  }

  /// Displays the metadata dialog as a modal route.
  static Future<void> show(BuildContext context,
      {required ChatMessage message}) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: MessageTurnMetadataDialog(message: message),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String localIso =
        FormattingUtils.formatLocalTimestamp(message.createdAt);
    final String utcIso =
        FormattingUtils.formatTimestamp(message.createdAt.toUtc());
    final int charCount = message.content.length;
    final int lineCount = message.content.isEmpty
        ? 0
        : '\n'.allMatches(message.content).length + 1;
    final int estTokens = (charCount / 4).ceil();
    final modelBinding = message.effectiveModelBinding;
    final String metadataJson =
        const JsonEncoder.withIndent('  ').convert(<String, dynamic>{
      'message_id': message.id,
      'role': message.role.displayName,
      'status': message.executionStatus?.name ?? 'completed',
      if (modelBinding != null) 'model_id': modelBinding.modelId,
      if (modelBinding != null) 'backend': modelBinding.backend,
      if (modelBinding != null) 'routing_reason': modelBinding.reason,
      'local_time': localIso,
      'utc_time': utcIso,
      'characters': charCount,
      'lines': lineCount,
      'estimated_tokens': estTokens,
      'branch_index': message.activeBranchIndex + 1,
      'branch_count':
          message.siblingBranches.isEmpty ? 1 : message.siblingBranches.length,
    });

    final bool isCompact = MediaQuery.sizeOf(context).width <
        LayoutConstants.dialogDefaultMaxWidth;

    return AlertDialog(
      key: Key('message_timestamp_dialog_${message.id}'),
      insetPadding: isCompact
          ? const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingLarge,
              vertical: LayoutConstants.spacingXLarge,
            )
          : const EdgeInsets.symmetric(
              horizontal: LayoutConstants.dialogInsetPaddingWide,
              vertical: LayoutConstants.spacingXLarge,
            ),
      titlePadding: const EdgeInsets.fromLTRB(20.0, 18.0, 20.0, 8.0),
      contentPadding: const EdgeInsets.fromLTRB(20.0, 8.0, 20.0, 12.0),
      actionsPadding: const EdgeInsets.fromLTRB(16.0, 4.0, 16.0, 14.0),
      title: Row(
        children: <Widget>[
          Icon(
            Icons.schedule_rounded,
            size: 20.0,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          const Expanded(
              child: Text(StudioAndAttachmentStrings.turnTimestampsTitle)),
          IconButton(
            icon: const Icon(Icons.close, size: 18.0),
            tooltip: StringConstants.close,
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
      content: _buildDialogContent(
        theme,
        localIso: localIso,
        utcIso: utcIso,
        charCount: charCount,
        lineCount: lineCount,
        estTokens: estTokens,
      ),
      actions: <Widget>[
        FilledButton.tonalIcon(
          onPressed: () {
            Clipboard.setData(ClipboardData(text: metadataJson));
            NotificationCoordinator.notifyFromSnackBar(
              context,
              const SnackBar(
                content: Text('Copied turn metadata JSON to clipboard'),
                duration: Duration(seconds: 2),
              ),
            );
          },
          icon: const Icon(Icons.copy_rounded, size: 15.0),
          label: const Text('Copy JSON'),
        ),
        FilledButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.close),
        ),
      ],
    );
  }

  Widget _buildDialogContent(
    ThemeData theme, {
    required String localIso,
    required String utcIso,
    required int charCount,
    required int lineCount,
    required int estTokens,
  }) {
    return ConstrainedBox(
      constraints: const BoxConstraints(maxWidth: 460.0),
      child: SingleChildScrollView(
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            _buildMetaBadgesWrap(
              theme,
              charCount: charCount,
              lineCount: lineCount,
              estTokens: estTokens,
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildTimeAndIdCard(theme, localIso: localIso, utcIso: utcIso),
            if (!message.reasoning.isEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              SelectableText(
                '${StudioAndAttachmentStrings.reasoningTimestampLabelPrefix}'
                '${FormattingUtils.formatTimestamp(message.reasoning.timestamp ?? message.createdAt)} '
                '(elapsed: ${message.reasoning.elapsedDuration.inMilliseconds} ms)',
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ],
            if (message.tools.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              const Text(
                StudioAndAttachmentStrings.toolInvocationsHeader,
                style: TextStyle(fontWeight: FontWeight.bold),
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              for (final tool in message.tools)
                Padding(
                  padding: const EdgeInsets.only(
                    bottom: LayoutConstants.spacingTiny,
                  ),
                  child: SelectableText(
                    '• ${tool.name} (${tool.id}): '
                    '${FormattingUtils.formatTimestamp(tool.timestamp ?? message.createdAt)}'
                    '${tool.duration != null ? " (${tool.duration!.inMilliseconds} ms)" : ""}',
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildMetaBadgesWrap(
    ThemeData theme, {
    required int charCount,
    required int lineCount,
    required int estTokens,
  }) {
    final stats = message.stats;

    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingTiny,
      children: <Widget>[
        _buildMetaBadge(
          theme,
          icon: Icons.person_outline_rounded,
          label: message.role.displayName,
          highlight: true,
        ),
        _buildMetaBadge(
          theme,
          icon: Icons.check_circle_outline_rounded,
          label: formatExecutionStatusLabel(message),
        ),
        if (stats != null)
          _buildMetaBadge(
            theme,
            icon: Icons.speed_rounded,
            label: '${stats.tokensPerSecond.toStringAsFixed(1)} tok/s',
            tabularFigures: true,
          ),
        _buildMetaBadge(
          theme,
          icon: Icons.account_tree_outlined,
          label:
              'Branch ${message.activeBranchIndex + 1}/${message.siblingBranches.isEmpty ? 1 : message.siblingBranches.length}',
          tabularFigures: true,
        ),
        _buildMetaBadge(
          theme,
          icon: Icons.notes_rounded,
          label: '$charCount chars · $lineCount lines · ~$estTokens tok',
          tabularFigures: true,
        ),
      ],
    );
  }

  Widget _buildTimeAndIdCard(
    ThemeData theme, {
    required String localIso,
    required String utcIso,
  }) {
    final monoStyle = theme.textTheme.bodySmall?.copyWith(
      fontFamily: ThemeConstants.monospaceFontFamily,
      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
    );
    final modelBinding = message.effectiveModelBinding;
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          _buildMetaRow(
            theme,
            label: 'Message ID',
            valueWidget: SelectableText(message.id, style: monoStyle),
          ),
          if (modelBinding != null) ...<Widget>[
            const Divider(height: 12.0),
            _buildMetaRow(
              theme,
              label: 'Model',
              valueWidget: SelectableText(
                modelBinding.modelId,
                style: monoStyle,
              ),
            ),
            if (modelBinding.reason.trim().isNotEmpty) ...<Widget>[
              const Divider(height: 12.0),
              _buildMetaRow(
                theme,
                label: 'Routing',
                valueWidget: SelectableText(
                  modelBinding.reason,
                  style: monoStyle,
                ),
              ),
            ],
          ],
          const Divider(height: 12.0),
          _buildMetaRow(
            theme,
            label: 'Local Time',
            valueWidget: SelectableText(
              localIso,
              style: monoStyle,
            ),
          ),
          const Divider(height: 12.0),
          _buildMetaRow(
            theme,
            label: 'UTC Time',
            valueWidget: SelectableText(
              utcIso,
              style: monoStyle,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildMetaBadge(
    ThemeData theme, {
    required IconData icon,
    required String label,
    bool highlight = false,
    bool tabularFigures = false,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
      decoration: BoxDecoration(
        color: highlight
            ? theme.colorScheme.primaryContainer.withValues(alpha: 0.5)
            : theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            icon,
            size: 13.0,
            color: highlight
                ? theme.colorScheme.primary
                : theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: 4.0),
          // Flexible so long model/routing labels wrap within the dialog's
          // Wrap run on phones instead of overflowing the pill.
          Flexible(
            child: Text(
              label,
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.w600,
                fontFeatures: tabularFigures
                    ? const <FontFeature>[FontFeature.tabularFigures()]
                    : null,
                color: highlight
                    ? theme.colorScheme.primary
                    : theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildMetaRow(
    ThemeData theme, {
    required String label,
    required Widget valueWidget,
  }) {
    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        SizedBox(
          width: 92.0,
          child: Text(
            label,
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.w600,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
        Expanded(child: valueWidget),
      ],
    );
  }
}
