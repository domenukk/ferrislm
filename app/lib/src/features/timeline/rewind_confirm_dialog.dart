import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/constants/timeline_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'timeline_models.dart';

class RewindConfirmDialog extends StatefulWidget {
  final RewindPlan plan;
  final String conversationId;
  final String branchId;
  final String turnId;

  const RewindConfirmDialog({
    super.key,
    required this.plan,
    required this.conversationId,
    required this.branchId,
    required this.turnId,
  });

  /// Displays [RewindConfirmDialog] via [ModalGate.show] (`max_concurrent_modals == 1`).
  static Future<RewindMode?> show(
    BuildContext context, {
    required RewindPlan plan,
    required String conversationId,
    required String branchId,
    required String turnId,
  }) {
    return ModalGate.show<RewindMode>(
      context: context,
      builder: (_) => RewindConfirmDialog(
        plan: plan,
        conversationId: conversationId,
        branchId: branchId,
        turnId: turnId,
      ),
    );
  }

  @override
  State<RewindConfirmDialog> createState() => _RewindConfirmDialogState();
}

class _RewindConfirmDialogState extends State<RewindConfirmDialog> {
  late RewindMode _selectedMode;

  @override
  void initState() {
    super.initState();
    _selectedMode = widget.plan.mode;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    return AlertDialog(
      key: const Key(TimelineConstants.rewindDialogKey),
      scrollable: true,
      insetPadding: isCompact
          ? const EdgeInsets.symmetric(horizontal: 16.0, vertical: 24.0)
          : const EdgeInsets.symmetric(horizontal: 40.0, vertical: 24.0),
      title: Text(
        StringConstants.confirmRewind,
        style: theme.textTheme.titleMedium?.copyWith(
          fontWeight: FontWeight.w600,
        ),
      ),
      content: ConstrainedBox(
        constraints:
            const BoxConstraints(maxWidth: TimelineConstants.dialogMaxWidth),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            _buildModeSelector(theme),
            if (widget.plan.filesRestored.isNotEmpty)
              _buildFilesRestoredSection(theme),
            if (widget.plan.irreversible.isNotEmpty)
              _buildIrreversibleSection(theme),
          ],
        ),
      ),
      actionsOverflowButtonSpacing: 8.0,
      actions: [
        _buildCopyDeepLinkButton(context),
        TextButton(
          key: const Key(TimelineConstants.rewindCancelButtonKey),
          onPressed: () => Navigator.of(context).pop(null),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: const Key(TimelineConstants.rewindConfirmButtonKey),
          onPressed: () => Navigator.of(context).pop(_selectedMode),
          child: const Text(StringConstants.confirm),
        ),
      ],
    );
  }

  Widget _buildModeSelector(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Text(
          StringConstants.selectRewindMode,
          style: theme.textTheme.labelMedium?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        for (final RewindMode mode in RewindMode.values)
          RadioListTile<RewindMode>(
            key: Key(TimelineConstants.rewindModeRadioKey(mode.name)),
            dense: true,
            visualDensity: VisualDensity.compact,
            contentPadding: EdgeInsets.zero,
            title: Text(mode.label),
            value: mode,
            groupValue: _selectedMode,
            onChanged: (RewindMode? val) {
              if (val != null) setState(() => _selectedMode = val);
            },
          ),
      ],
    );
  }

  Widget _buildFilesRestoredSection(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        const Divider(height: 16),
        Text(
          StringConstants.filesToBeRestored,
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        const SizedBox(height: 6),
        for (int i = 0; i < widget.plan.filesRestored.length; i++)
          _buildFileChangeRow(i, widget.plan.filesRestored[i]),
      ],
    );
  }

  Widget _buildFileChangeRow(int index, FileChange fileChange) {
    return Padding(
      key: Key(TimelineConstants.rewindFileChangeRowKey(index)),
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingMicro,
      ),
      child: Row(
        children: <Widget>[
          Container(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingExtraSmall,
              vertical: LayoutConstants.spacingMicro,
            ),
            decoration: BoxDecoration(
              color: switch (fileChange.changeType) {
                FileChangeType.added =>
                  ThemeConstants.rustSuccess.withValues(alpha: 0.2),
                FileChangeType.modified =>
                  ThemeConstants.yoloAmber.withValues(alpha: 0.2),
                FileChangeType.deleted =>
                  ThemeConstants.budgetRedColor.withValues(alpha: 0.2),
              },
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
            ),
            child: Text(
              fileChange.changeType.label,
              style: TextStyle(
                fontSize: LayoutConstants.fontSizeCaption,
                fontWeight: FontWeight.w600,
                color: switch (fileChange.changeType) {
                  FileChangeType.added => ThemeConstants.rustSuccess,
                  FileChangeType.modified => ThemeConstants.yoloAmberLight,
                  FileChangeType.deleted => const Color(0xFFFF8A80),
                },
              ),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              fileChange.path,
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: LayoutConstants.fontSizeCaption,
              ),
              overflow: TextOverflow.ellipsis,
            ),
          ),
          SizedBox(
            width: 0,
            height: 0,
            child: Text(
              '${fileChange.changeType.label} ${fileChange.path}',
              overflow: TextOverflow.clip,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildIrreversibleSection(ThemeData theme) {
    return Padding(
      padding: const EdgeInsets.only(top: LayoutConstants.spacingSmall),
      child: Container(
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        decoration: BoxDecoration(
          color: theme.colorScheme.errorContainer.withValues(alpha: 0.2),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          border: Border.all(
            color: theme.colorScheme.error.withValues(alpha: 0.4),
          ),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: <Widget>[
                Icon(
                  Icons.warning_amber_rounded,
                  size: LayoutConstants.iconSizeSmall,
                  color: theme.colorScheme.error,
                ),
                const SizedBox(width: LayoutConstants.spacingTiny),
                Expanded(
                  child: Text(
                    StringConstants.irreversibleSideEffects,
                    style: theme.textTheme.labelMedium?.copyWith(
                      color: theme.colorScheme.error,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            for (int i = 0; i < widget.plan.irreversible.length; i++)
              Padding(
                key: Key(TimelineConstants.rewindSideEffectRowKey(i)),
                padding: const EdgeInsets.only(left: 4.0, top: 2.0),
                child: Text(
                  '- ${widget.plan.irreversible[i].description}',
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurface,
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildCopyDeepLinkButton(BuildContext context) {
    return OutlinedButton.icon(
      key: const Key(TimelineConstants.rewindCopyLinkButtonKey),
      style: OutlinedButton.styleFrom(visualDensity: VisualDensity.compact),
      icon: const Icon(Icons.copy, size: LayoutConstants.iconSizeSmall),
      label: const Text(StudioAndAttachmentStrings.copyDeepLink),
      onPressed: () {
        Clipboard.setData(
          ClipboardData(
            text:
                '${ToolActionConstants.branchDeepLinkPrefix}${widget.conversationId}/${widget.branchId}/${widget.turnId}',
          ),
        );
        NotificationCoordinator.notifyFromSnackBar(
          context,
          const SnackBar(content: Text(StudioAndAttachmentStrings.copiedLink)),
        );
      },
    );
  }
}
