import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../project/presentation/workspace_browser.dart';
import '../models/tool_lifecycle.dart';
import 'parsed_tool_activity.dart';

/// Shows a full draggable bottom sheet listing all executed scripts and inspectable workspace files.
Future<void> showAllRunArtifactsModal(
  BuildContext context, {
  required List<ParsedToolActivity> editedList,
  required List<ParsedToolActivity> scriptsList,
  required List<ParsedToolActivity> exploredList,
}) {
  return ModalGate.show<void>(
    context: context,
    builder: (modalCtx) => Align(
      alignment: Alignment.bottomCenter,
      child: Material(
        type: MaterialType.transparency,
        child: DraggableScrollableSheet(
          initialChildSize: 0.65,
          minChildSize: 0.35,
          maxChildSize: 0.92,
          expand: false,
          builder: (sheetCtx, scrollController) => AllRunArtifactsView(
            editedList: editedList,
            scriptsList: scriptsList,
            exploredList: exploredList,
            scrollController: scrollController,
            onClose: () => Navigator.of(modalCtx).pop(),
            onOpenFile: (ctx, file) {
              Navigator.of(modalCtx).pop();
              if (context.mounted) {
                openWorkspaceFileInWorkbench(context, file);
              }
            },
          ),
        ),
      ),
    ),
  );
}

/// Content view of executed scripts and inspectable workspace files.
class AllRunArtifactsView extends StatelessWidget {
  const AllRunArtifactsView({
    super.key,
    required this.editedList,
    required this.scriptsList,
    required this.exploredList,
    this.scrollController,
    this.onClose,
    this.onOpenFile,
  });

  final List<ParsedToolActivity> editedList;
  final List<ParsedToolActivity> scriptsList;
  final List<ParsedToolActivity> exploredList;
  final ScrollController? scrollController;
  final VoidCallback? onClose;
  final void Function(BuildContext context, String file)? onOpenFile;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final List<String> uniqueEdited =
        editedList.map((e) => e.targetSummary).toSet().toList(growable: false);
    final List<String> uniqueExplored = exploredList
        .map((e) => e.targetSummary)
        .toSet()
        .toList(growable: false);

    return Container(
      key: const Key('all_run_artifacts_sheet'),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: const BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusLarge),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildSheetHeader(theme),
          const Divider(height: 1.0),
          Expanded(
            child: ListView(
              controller: scrollController,
              padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
              children: <Widget>[
                if (scriptsList.isNotEmpty) ...<Widget>[
                  _buildSectionHeader(
                    theme,
                    icon: Icons.terminal_rounded,
                    title:
                        '${ToolActionConstants.executedScriptsHeader} (${scriptsList.length})',
                  ),
                  const SizedBox(height: 6.0),
                  for (final activity in scriptsList)
                    _buildScriptCard(context, theme, activity),
                  const SizedBox(height: 12.0),
                ],
                if (uniqueEdited.isNotEmpty) ...<Widget>[
                  _buildSectionHeader(
                    theme,
                    icon: Icons.edit_note_rounded,
                    title:
                        '${ToolActionConstants.editedFilesHeader} (${uniqueEdited.length})',
                  ),
                  const SizedBox(height: 6.0),
                  for (final file in uniqueEdited)
                    _buildFileTile(
                      context,
                      theme,
                      file: file,
                      icon: Icons.edit_note_rounded,
                      actionLabel: ToolActionConstants.openAction,
                      boldTitle: true,
                    ),
                  const SizedBox(height: 12.0),
                ],
                if (uniqueExplored.isNotEmpty) ...<Widget>[
                  _buildSectionHeader(
                    theme,
                    icon: Icons.description_outlined,
                    title:
                        '${ToolActionConstants.readExploredFilesHeader} (${uniqueExplored.length})',
                  ),
                  const SizedBox(height: 6.0),
                  for (final file in uniqueExplored)
                    _buildFileTile(
                      context,
                      theme,
                      file: file,
                      icon: Icons.description_outlined,
                      actionLabel: ToolActionConstants.viewAction,
                      boldTitle: false,
                    ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildSheetHeader(ThemeData theme) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Padding(
          padding: const EdgeInsets.symmetric(vertical: 8.0),
          child: Center(
            child: Container(
              width: 36.0,
              height: 4.0,
              decoration: BoxDecoration(
                color: theme.colorScheme.outlineVariant,
                borderRadius: BorderRadius.circular(2.0),
              ),
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          child: Row(
            children: <Widget>[
              Icon(
                Icons.inventory_2_outlined,
                size: 18.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: 8.0),
              Expanded(
                child: Text(
                  ToolActionConstants.allRunArtifactsTitle,
                  style: theme.textTheme.titleSmall?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
              if (onClose != null)
                IconButton(
                  icon: const Icon(Icons.close, size: 18.0),
                  onPressed: onClose,
                  visualDensity: VisualDensity.compact,
                ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildSectionHeader(
    ThemeData theme, {
    required IconData icon,
    required String title,
  }) {
    return Row(
      children: <Widget>[
        Icon(icon, size: 16.0, color: theme.colorScheme.onSurfaceVariant),
        const SizedBox(width: 6.0),
        Text(
          title,
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.bold,
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        ),
      ],
    );
  }

  Widget _buildScriptCard(
    BuildContext context,
    ThemeData theme,
    ParsedToolActivity activity,
  ) {
    final tool = activity.tool;
    final bool isDone = tool.lifecycle == ToolLifecycleState.done;
    final bool isFailed =
        tool.isError || tool.lifecycle == ToolLifecycleState.failed;
    return Container(
      margin: const EdgeInsets.only(bottom: 6.0),
      padding: const EdgeInsets.all(8.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainer,
        borderRadius: BorderRadius.circular(6.0),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          _buildScriptHeaderRow(
            context,
            theme,
            activity: activity,
            isDone: isDone,
            isFailed: isFailed,
          ),
          if (tool.resultPreview != null &&
              tool.resultPreview!.trim().isNotEmpty) ...<Widget>[
            const SizedBox(height: 4.0),
            Container(
              width: double.infinity,
              padding: const EdgeInsets.all(6.0),
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerHighest
                    .withValues(alpha: 0.4),
                borderRadius: BorderRadius.circular(4.0),
              ),
              child: SelectableText(
                tool.resultPreview!.trim(),
                maxLines: 4,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 10.0,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildScriptHeaderRow(
    BuildContext context,
    ThemeData theme, {
    required ParsedToolActivity activity,
    required bool isDone,
    required bool isFailed,
  }) {
    final tool = activity.tool;
    return Row(
      children: <Widget>[
        Icon(
          isFailed
              ? Icons.error_outline_rounded
              : (isDone
                  ? Icons.check_circle_outline_rounded
                  : Icons.pending_outlined),
          size: 14.0,
          color: isFailed
              ? theme.colorScheme.error
              : (isDone ? Colors.green : theme.colorScheme.primary),
        ),
        const SizedBox(width: 4.0),
        Expanded(
          child: SelectableText(
            activity.targetSummary,
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontWeight: FontWeight.w600,
            ),
          ),
        ),
        if (tool.duration != null)
          Text(
            '${(tool.duration!.inMilliseconds / 1000.0).toStringAsFixed(2)}s',
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: 10.0,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        IconButton(
          icon: const Icon(Icons.copy_rounded, size: 13.0),
          tooltip: ToolActionConstants.copyCommandTooltip,
          visualDensity: VisualDensity.compact,
          padding: EdgeInsets.zero,
          constraints: const BoxConstraints(minWidth: 24.0, minHeight: 24.0),
          onPressed: () {
            Clipboard.setData(ClipboardData(text: activity.targetSummary));
            ProviderScope.containerOf(context, listen: false)
                .read(notificationCoordinatorProvider.notifier)
                .notify(
                  title: ToolActionConstants.commandCopiedToast,
                  severity: NoticeSeverity.info,
                  placement: NoticePlacement.toastPill,
                  dedupKey: 'clipboard.copy.command',
                );
          },
        ),
      ],
    );
  }

  Widget _buildFileTile(
    BuildContext context,
    ThemeData theme, {
    required String file,
    required IconData icon,
    required String actionLabel,
    required bool boldTitle,
  }) {
    return ListTile(
      dense: true,
      contentPadding: const EdgeInsets.symmetric(horizontal: 4.0),
      leading: Icon(icon, size: 16.0),
      title: Text(
        file,
        style: theme.textTheme.bodySmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontWeight: boldTitle ? FontWeight.w600 : null,
        ),
      ),
      trailing: TextButton.icon(
        icon: const Icon(Icons.open_in_new, size: 12.0),
        label: Text(actionLabel),
        onPressed: () {
          if (onOpenFile != null) {
            onOpenFile!(context, file);
          } else {
            openWorkspaceFileInWorkbench(context, file);
          }
        },
      ),
    );
  }
}
