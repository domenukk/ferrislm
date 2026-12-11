import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/constants/workspace_dialogs_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/services/workspace_service.dart' show WorkspaceRootKind;
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/project_workspace.dart';

/// Displays a confirmation dialog before deleting a directory and its children.
Future<void> showConfirmDeleteDirectoryDialog(
  BuildContext context, {
  required ProjectFileItem directory,
  required VoidCallback onConfirm,
}) {
  return ModalGate.show<void>(
    context: context,
    builder: (dialogCtx) => AlertDialog(
      key: const Key(WorkspaceDialogsConstants.deleteDirectoryDialogKey),
      title: const Text(ComposerAndCardActionConstants.deleteDirectoryTitle),
      content: Text(
        '${ComposerAndCardActionConstants.deleteDirectoryConfirmPrefix}${directory.name}${ComposerAndCardActionConstants.deleteDirectoryConfirmSuffix}',
      ),
      actions: <Widget>[
        TextButton(
          key: const Key(
              WorkspaceDialogsConstants.deleteDirectoryCancelButtonKey),
          onPressed: () => Navigator.of(dialogCtx).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: const Key(
              WorkspaceDialogsConstants.deleteDirectoryConfirmButtonKey),
          onPressed: () {
            onConfirm();
            Navigator.of(dialogCtx).pop();
          },
          child: const Text(StringConstants.delete),
        ),
      ],
    ),
  );
}

class _DialogTextEditingController extends TextEditingController {
  bool _disposeRequested = false;
  int _listenerCount = 0;
  bool _isDisposed = false;

  @override
  void addListener(VoidCallback listener) {
    if (_isDisposed) return;
    _listenerCount += 1;
    super.addListener(listener);
  }

  @override
  void removeListener(VoidCallback listener) {
    if (_isDisposed) return;
    super.removeListener(listener);
    _listenerCount = (_listenerCount - 1).clamp(0, 1 << 20);
    if (_disposeRequested && _listenerCount == 0 && !_isDisposed) {
      _isDisposed = true;
      super.dispose();
    }
  }

  @override
  void dispose() {
    if (_isDisposed) return;
    _disposeRequested = true;
    if (_listenerCount == 0) {
      _isDisposed = true;
      super.dispose();
    }
  }
}

/// Displays the dialog for creating a new file inside the active workspace.
Future<void> showAddWorkspaceFileDialog(
  BuildContext context, {
  required ValueChanged<String> onCreateFile,
}) {
  final TextEditingController controller = _DialogTextEditingController();
  return ModalGate.show<void>(
    context: context,
    builder: (dialogCtx) => AlertDialog(
      key: const Key(WorkspaceDialogsConstants.addFileDialogKey),
      title: Row(
        children: <Widget>[
          const Expanded(child: Text(StringConstants.newSandboxedFile)),
          IconButton(
            icon: const Icon(
              Icons.close,
              size: WorkspaceDialogsConstants.closeIconSize,
            ),
            tooltip: StringConstants.close,
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(dialogCtx).pop(),
          ),
        ],
      ),
      content: SizedBox(
        width: WorkspaceDialogsConstants.inputDialogWidth,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              ComposerAndCardActionConstants.fileNameLabel,
              style: Theme.of(dialogCtx).textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            TextField(
              key: const Key(WorkspaceDialogsConstants.addFileNameFieldKey),
              controller: controller,
              autofocus: true,
              decoration: const InputDecoration(
                hintText: StringConstants.notesOrScriptPlaceholder,
                isDense: true,
              ),
              onSubmitted: (_) {
                final text = controller.text;
                Navigator.of(dialogCtx).pop();
                onCreateFile(text);
              },
            ),
          ],
        ),
      ),
      actions: <Widget>[
        TextButton(
          key: const Key(WorkspaceDialogsConstants.addFileCancelButtonKey),
          onPressed: () => Navigator.of(dialogCtx).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: const Key(WorkspaceDialogsConstants.addFileCreateButtonKey),
          onPressed: () {
            final text = controller.text;
            Navigator.of(dialogCtx).pop();
            onCreateFile(text);
          },
          child: const Text(StringConstants.create),
        ),
      ],
    ),
  ).whenComplete(controller.dispose);
}

/// Displays the dialog for fetching a webpage URL into reader-mode Markdown.
Future<void> showFetchWebpageWgetDialog(
  BuildContext context, {
  required ValueChanged<String> onFetchUrl,
}) {
  final TextEditingController controller = _DialogTextEditingController();
  return ModalGate.show<void>(
    context: context,
    builder: (dialogCtx) => AlertDialog(
      key: const Key(WorkspaceDialogsConstants.fetchWgetDialogKey),
      title: Row(
        children: <Widget>[
          const Expanded(child: Text(StringConstants.fetchWebpageWget)),
          IconButton(
            icon: const Icon(
              Icons.close,
              size: WorkspaceDialogsConstants.closeIconSize,
            ),
            tooltip: StringConstants.close,
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(dialogCtx).pop(),
          ),
        ],
      ),
      content: SizedBox(
        width: WorkspaceDialogsConstants.wgetDialogWidth,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const Text(
              ComposerAndCardActionConstants.fetchWebpageDesc,
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            Text(
              ComposerAndCardActionConstants.urlLabel,
              style: Theme.of(dialogCtx).textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            TextField(
              key: const Key(WorkspaceDialogsConstants.fetchWgetUrlFieldKey),
              controller: controller,
              autofocus: true,
              decoration: const InputDecoration(
                hintText: StringConstants.fetchUrlPlaceholder,
                isDense: true,
              ),
              onSubmitted: (_) {
                final text = controller.text;
                onFetchUrl(text);
                Navigator.of(dialogCtx).pop();
              },
            ),
          ],
        ),
      ),
      actions: <Widget>[
        TextButton(
          key: const Key(WorkspaceDialogsConstants.fetchWgetCancelButtonKey),
          onPressed: () => Navigator.of(dialogCtx).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: const Key(WorkspaceDialogsConstants.fetchWgetConfirmButtonKey),
          onPressed: () {
            final text = controller.text;
            onFetchUrl(text);
            Navigator.of(dialogCtx).pop();
          },
          child: const Text(StringConstants.fetchAndSave),
        ),
      ],
    ),
  ).whenComplete(controller.dispose);
}

/// Displays the dialog for creating a new folder inside the active directory.
Future<void> showCreateWorkspaceDirectoryDialog(
  BuildContext context, {
  required ValueChanged<String> onCreateDirectory,
}) {
  final TextEditingController controller = _DialogTextEditingController();
  return ModalGate.show<void>(
    context: context,
    builder: (dialogCtx) => AlertDialog(
      key: const Key(WorkspaceDialogsConstants.createDirectoryDialogKey),
      title: Row(
        children: <Widget>[
          const Expanded(child: Text(StringConstants.newFolder)),
          IconButton(
            icon: const Icon(
              Icons.close,
              size: WorkspaceDialogsConstants.closeIconSize,
            ),
            tooltip: StringConstants.close,
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(dialogCtx).pop(),
          ),
        ],
      ),
      content: SizedBox(
        width: WorkspaceDialogsConstants.inputDialogWidth,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              StringConstants.folderNameLabel,
              style: Theme.of(dialogCtx).textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            TextField(
              key: const Key(
                WorkspaceDialogsConstants.createDirectoryNameFieldKey,
              ),
              controller: controller,
              autofocus: true,
              decoration: const InputDecoration(
                hintText: StringConstants.folderNamePlaceholder,
                isDense: true,
              ),
              onSubmitted: (_) {
                final text = controller.text.trim();
                if (text.isNotEmpty) {
                  Navigator.of(dialogCtx).pop();
                  onCreateDirectory(text);
                }
              },
            ),
          ],
        ),
      ),
      actions: <Widget>[
        TextButton(
          key: const Key(
              WorkspaceDialogsConstants.createDirectoryCancelButtonKey),
          onPressed: () => Navigator.of(dialogCtx).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: const Key(
              WorkspaceDialogsConstants.createDirectoryConfirmButtonKey),
          onPressed: () {
            final text = controller.text.trim();
            if (text.isNotEmpty) {
              Navigator.of(dialogCtx).pop();
              onCreateDirectory(text);
            }
          },
          child: const Text(StringConstants.create),
        ),
      ],
    ),
  ).whenComplete(controller.dispose);
}

/// Displays a confirmation dialog before unmounting/removing an external workspace root.
Future<void> showConfirmUnmountRootDialog(
  BuildContext context, {
  required ProjectWorkspace project,
  required VoidCallback onConfirm,
}) {
  return ModalGate.show<void>(
    context: context,
    builder: (dialogCtx) => AlertDialog(
      key: const Key(WorkspaceDialogsConstants.unmountRootDialogKey),
      title: const Text(StringConstants.confirmUnmountTitle),
      content: Text(
        WorkspaceDialogsConstants.confirmUnmountMessage(project.name),
      ),
      actions: <Widget>[
        TextButton(
          key: const Key(WorkspaceDialogsConstants.unmountRootCancelButtonKey),
          onPressed: () => Navigator.of(dialogCtx).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: const Key(WorkspaceDialogsConstants.unmountRootConfirmButtonKey),
          onPressed: () {
            Navigator.of(dialogCtx).pop();
            onConfirm();
          },
          child: const Text(StringConstants.unmount),
        ),
      ],
    ),
  );
}

/// Displays the dialog for creating a named subfolder workspace inside the sandbox root.
Future<void> showCreateWorkspaceDialog(
  BuildContext context, {
  required ValueChanged<String> onCreateWorkspace,
}) {
  final TextEditingController controller = _DialogTextEditingController();
  return ModalGate.show<void>(
    context: context,
    builder: (dialogCtx) {
      final ThemeData theme = Theme.of(dialogCtx);
      return AlertDialog(
        key: const Key(WorkspaceDialogsConstants.createWorkspaceDialogKey),
        title: Row(
          children: <Widget>[
            const Expanded(
              child: Text(WorkspaceDialogsConstants.newWorkspaceLabel),
            ),
            IconButton(
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.cancel,
                fallbackIcon: Icons.close_rounded,
                size: WorkspaceDialogsConstants.closeIconSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              tooltip: StringConstants.close,
              visualDensity: VisualDensity.compact,
              onPressed: () => Navigator.of(dialogCtx).pop(),
            ),
          ],
        ),
        content: SizedBox(
          width: WorkspaceDialogsConstants.inputDialogWidth,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Text(
                WorkspaceDialogsConstants.newWorkspaceNameLabel,
                style: theme.textTheme.labelMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              TextField(
                key: const Key(
                  WorkspaceDialogsConstants.createWorkspaceNameFieldKey,
                ),
                controller: controller,
                autofocus: true,
                decoration: const InputDecoration(
                  hintText:
                      WorkspaceDialogsConstants.newWorkspaceNamePlaceholder,
                  isDense: true,
                ),
                onSubmitted: (_) {
                  final String text = controller.text.trim();
                  if (text.isNotEmpty) {
                    Navigator.of(dialogCtx).pop();
                    onCreateWorkspace(text);
                  }
                },
              ),
            ],
          ),
        ),
        actions: <Widget>[
          TextButton(
            key: const Key(
              WorkspaceDialogsConstants.createWorkspaceCancelButtonKey,
            ),
            onPressed: () => Navigator.of(dialogCtx).pop(),
            child: const Text(StringConstants.cancel),
          ),
          FilledButton(
            key: const Key(
              WorkspaceDialogsConstants.createWorkspaceConfirmButtonKey,
            ),
            onPressed: () {
              final String text = controller.text.trim();
              if (text.isNotEmpty) {
                Navigator.of(dialogCtx).pop();
                onCreateWorkspace(text);
              }
            },
            child: const Text(StringConstants.create),
          ),
        ],
      );
    },
  ).whenComplete(controller.dispose);
}

/// Content body for the workspaces and storage selector, usable in modal sheets,
/// dialogs, or standalone test/embed surfaces.
class WorkspacesSelectorContent extends StatelessWidget {
  final List<ProjectWorkspace> projects;
  final String? activeProjectId;
  final ValueChanged<String> onSelectProject;
  final ValueChanged<ProjectWorkspace> onUnmountProject;
  final VoidCallback onOpenFolder;
  final VoidCallback? onNewWorkspace;
  final VoidCallback? onCloneRepo;
  final VoidCallback? onExportImport;
  final VoidCallback? onClose;

  const WorkspacesSelectorContent({
    super.key,
    required this.projects,
    required this.activeProjectId,
    required this.onSelectProject,
    required this.onUnmountProject,
    required this.onOpenFolder,
    this.onNewWorkspace,
    this.onCloneRepo,
    this.onExportImport,
    this.onClose,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return SafeArea(
      key: const Key(WorkspaceDialogsConstants.workspacesSelectorKey),
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildHeaderRow(context, theme),
            const Divider(height: LayoutConstants.spacingMedium),
            Flexible(
              child: ListView.separated(
                shrinkWrap: true,
                itemCount: projects.length,
                separatorBuilder: (context, index) =>
                    const Divider(height: 1.0),
                itemBuilder: (context, index) =>
                    _buildProjectTile(context, theme, projects[index]),
              ),
            ),
            const Divider(height: LayoutConstants.spacingMedium),
            _buildFooterActions(context, theme),
          ],
        ),
      ),
    );
  }

  Widget _buildFooterActions(BuildContext context, ThemeData theme) {
    final ButtonStyle primaryActionStyle = FilledButton.styleFrom(
      elevation: 0,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: WorkspaceDialogsConstants.openFolderButtonVerticalPadding,
      ),
    );
    final ButtonStyle secondaryActionStyle = FilledButton.styleFrom(
      elevation: 0,
      backgroundColor: theme.colorScheme.surfaceContainerHigh,
      foregroundColor: theme.colorScheme.onSurface,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingCompact,
      ),
    );
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        FilledButton.tonalIcon(
          key: const Key(
            WorkspaceDialogsConstants.workspacesSelectorOpenFolderButtonKey,
          ),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.localFolder,
            fallbackIcon: Icons.folder_open_outlined,
            size: WorkspaceDialogsConstants.openFolderIconSize,
            color: theme.colorScheme.onSecondaryContainer,
          ),
          label: const Text(
            StringConstants.openFolderFromDevice,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          style: primaryActionStyle,
          onPressed: () {
            _closeModal(context);
            onOpenFolder();
          },
        ),
        if (onNewWorkspace != null || onCloneRepo != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          Row(
            children: <Widget>[
              if (onNewWorkspace != null)
                Expanded(
                  child: FilledButton.tonalIcon(
                    key: const Key(
                      WorkspaceDialogsConstants
                          .workspacesSelectorNewWorkspaceButtonKey,
                    ),
                    style: secondaryActionStyle,
                    icon: OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.plus,
                      fallbackIcon: Icons.create_new_folder_outlined,
                      size: LayoutConstants.iconSizeSmall,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    label: const Text(
                      WorkspaceDialogsConstants.newWorkspaceLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                    onPressed: () {
                      _closeModal(context);
                      onNewWorkspace!();
                    },
                  ),
                ),
              if (onNewWorkspace != null && onCloneRepo != null)
                const SizedBox(width: LayoutConstants.spacingSmall),
              if (onCloneRepo != null)
                Expanded(
                  child: FilledButton.tonalIcon(
                    key: const Key(
                      WorkspaceDialogsConstants
                          .workspacesSelectorCloneRepoButtonKey,
                    ),
                    style: secondaryActionStyle,
                    icon: OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.sshKey,
                      fallbackIcon: Icons.vpn_key_outlined,
                      size: LayoutConstants.iconSizeSmall,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    label: const Text(
                      WorkspaceDialogsConstants.cloneRepoShortLabel,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                    onPressed: () {
                      _closeModal(context);
                      onCloneRepo!();
                    },
                  ),
                ),
            ],
          ),
        ],
        if (onExportImport != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingSmall),
          FilledButton.tonalIcon(
            key: const Key(
              WorkspaceDialogsConstants.workspacesSelectorExportImportButtonKey,
            ),
            style: secondaryActionStyle,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.transferArrows,
              fallbackIcon: Icons.import_export,
              size: LayoutConstants.iconSizeSmall,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            label: const Text(
              WorkspaceDialogsConstants.exportImportShortLabel,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
            onPressed: () {
              _closeModal(context);
              onExportImport!();
            },
          ),
        ],
      ],
    );
  }

  void _closeModal(BuildContext context) {
    if (onClose != null) {
      onClose!();
    } else {
      Navigator.of(context).pop();
    }
  }

  Widget _buildHeaderRow(BuildContext context, ThemeData theme) {
    return Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.localFolder,
          fallbackIcon: Icons.folder_special_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Text(
                StringConstants.workspacesAndStorageTitle,
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              Text(
                StringConstants.workspacesAndStorageSubtitle,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                  fontSize: WorkspaceDialogsConstants.subtitleFontSize,
                ),
              ),
            ],
          ),
        ),
        IconButton(
          key: const Key(
            WorkspaceDialogsConstants.workspacesSelectorCloseButtonKey,
          ),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.cancel,
            fallbackIcon: Icons.close_rounded,
            size: WorkspaceDialogsConstants.closeIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          onPressed: () => _closeModal(context),
        ),
      ],
    );
  }

  Widget _buildProjectTile(
    BuildContext context,
    ThemeData theme,
    ProjectWorkspace project,
  ) {
    final isActive = project.id == activeProjectId;
    final isSandbox = project.kind == WorkspaceRootKind.sandboxWorkspace;
    final (OnboardingSvgGlyph glyph, IconData fallbackIcon) =
        switch (project.kind) {
      WorkspaceRootKind.sandboxWorkspace => (
          OnboardingSvgGlyph.shield,
          Icons.shield_outlined,
        ),
      WorkspaceRootKind.userGrantedFolder => (
          OnboardingSvgGlyph.localFolder,
          Icons.folder_open_outlined,
        ),
      WorkspaceRootKind.externalStorage => (
          OnboardingSvgGlyph.archiveBox,
          Icons.sd_storage_outlined,
        ),
    };

    final String subtitle = switch (project.kind) {
      WorkspaceRootKind.sandboxWorkspace => StringConstants.appSandboxSubtitle,
      WorkspaceRootKind.userGrantedFolder =>
        '${StringConstants.deviceFolderSubtitle} • ${project.rootPath}',
      WorkspaceRootKind.externalStorage =>
        '${StringConstants.externalStorageSubtitle} • ${project.rootPath}',
    };

    return ListTile(
      key: Key(WorkspaceDialogsConstants.workspaceTileKey(project.id)),
      contentPadding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: WorkspaceDialogsConstants.tileVerticalPadding,
      ),
      leading: OnboardingSvgIcon(
        glyph: glyph,
        fallbackIcon: fallbackIcon,
        color: isActive
            ? theme.colorScheme.primary
            : theme.colorScheme.onSurfaceVariant,
        size: LayoutConstants.iconSizeMedium,
        isHighlighted: isActive,
      ),
      title: _buildTileTitle(theme, project, isActive: isActive),
      subtitle: Text(
        subtitle,
        style: theme.textTheme.bodySmall?.copyWith(
          fontSize: WorkspaceDialogsConstants.pathSubtitleFontSize,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
      ),
      trailing: isSandbox
          ? null
          : IconButton(
              key: Key(
                WorkspaceDialogsConstants.workspaceUnmountButtonKey(project.id),
              ),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.cancel,
                fallbackIcon: Icons.close_rounded,
                size: WorkspaceDialogsConstants.unmountIconSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              tooltip: StringConstants.unmountFolderTooltip,
              visualDensity: VisualDensity.compact,
              onPressed: () {
                _closeModal(context);
                onUnmountProject(project);
              },
            ),
      onTap: () {
        _closeModal(context);
        if (!isActive) {
          onSelectProject(project.id);
        }
      },
    );
  }

  Widget _buildTileTitle(
    ThemeData theme,
    ProjectWorkspace project, {
    required bool isActive,
  }) {
    return Row(
      children: <Widget>[
        Expanded(
          child: Text(
            project.name,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontWeight: isActive ? FontWeight.bold : FontWeight.w500,
            ),
            overflow: TextOverflow.ellipsis,
          ),
        ),
        if (isActive)
          Container(
            key: Key(
              WorkspaceDialogsConstants.workspaceActiveBadgeKey(project.id),
            ),
            margin: const EdgeInsets.only(
              left: WorkspaceDialogsConstants.activeBadgeMarginLeft,
            ),
            padding: const EdgeInsets.symmetric(
              horizontal:
                  WorkspaceDialogsConstants.activeBadgePaddingHorizontal,
              vertical: WorkspaceDialogsConstants.activeBadgePaddingVertical,
            ),
            decoration: BoxDecoration(
              color: theme.colorScheme.primary.withValues(
                alpha: WorkspaceDialogsConstants.activeBadgeBackgroundAlpha,
              ),
              borderRadius: BorderRadius.circular(
                WorkspaceDialogsConstants.activeBadgeBorderRadius,
              ),
            ),
            child: Text(
              ComposerAndCardActionConstants.activeBadge,
              style: TextStyle(
                fontSize: WorkspaceDialogsConstants.activeBadgeFontSize,
                fontWeight: FontWeight.bold,
                color: theme.colorScheme.primary,
              ),
            ),
          ),
      ],
    );
  }
}

/// Displays the modal sheet / dialog presenting all available workspaces and folder options.
Future<void> showWorkspacesSelectorModal(
  BuildContext context, {
  required List<ProjectWorkspace> projects,
  required String? activeProjectId,
  required ValueChanged<String> onSelectProject,
  required ValueChanged<ProjectWorkspace> onUnmountProject,
  required VoidCallback onOpenFolder,
  VoidCallback? onNewWorkspace,
  VoidCallback? onCloneRepo,
  VoidCallback? onExportImport,
}) {
  return ModalGate.show<void>(
    context: context,
    builder: (dialogCtx) => Dialog(
      child: ConstrainedBox(
        constraints: const BoxConstraints(
          maxWidth: WorkspaceDialogsConstants.dialogMaxWidth,
          maxHeight: WorkspaceDialogsConstants.dialogMaxHeight,
        ),
        child: WorkspacesSelectorContent(
          projects: projects,
          activeProjectId: activeProjectId,
          onSelectProject: onSelectProject,
          onUnmountProject: onUnmountProject,
          onOpenFolder: onOpenFolder,
          onNewWorkspace: onNewWorkspace,
          onCloneRepo: onCloneRepo,
          onExportImport: onExportImport,
          onClose: () => Navigator.of(dialogCtx).pop(),
        ),
      ),
    ),
  );
}
