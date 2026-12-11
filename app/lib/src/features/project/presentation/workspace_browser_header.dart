import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/workspace_browser_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/workspace_service.dart';
import '../../../core/widgets/flm_nav_icon.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/project_workspace.dart';
import '../providers/project_provider.dart';
import 'workspace_add_menu.dart';

/// Top header bar for the Workspace Browser featuring active root indicator and workspace action shortcuts.
class WorkspaceBrowserHeader extends ConsumerWidget {
  final ProjectState projectState;
  final bool isMobile;
  final bool showTerminalDrawer;
  final bool embeddedInInspector;
  final int diffCount;
  final VoidCallback? onOpenDiffs;
  final VoidCallback? onOpenCheckpoints;
  final VoidCallback? onOpenTasks;
  final VoidCallback? onOpenArtifactsGallery;
  final VoidCallback onToggleTerminal;
  final VoidCallback onShowWorkspacesModal;
  final ValueChanged<WorkspaceAddAction> onAddAction;

  const WorkspaceBrowserHeader({
    super.key,
    required this.projectState,
    required this.isMobile,
    required this.showTerminalDrawer,
    this.embeddedInInspector = false,
    this.diffCount = 0,
    this.onOpenDiffs,
    this.onOpenCheckpoints,
    this.onOpenTasks,
    this.onOpenArtifactsGallery,
    required this.onToggleTerminal,
    required this.onShowWorkspacesModal,
    required this.onAddAction,
  });

  static const double _headerActionsGap = 4.0;
  static const Offset _diffBadgeOffset = Offset(6.0, -6.0);
  static const EdgeInsets _diffBadgePadding =
      EdgeInsets.symmetric(horizontal: 3.5);

  static final ButtonStyle _compactHeaderBtnStyle = IconButton.styleFrom(
    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
    minimumSize: const Size(28.0, 28.0),
    padding: EdgeInsets.zero,
  );

  static IconData rootKindIcon(WorkspaceRootKind kind) => switch (kind) {
        WorkspaceRootKind.externalStorage => Icons.sd_storage_outlined,
        WorkspaceRootKind.userGrantedFolder => Icons.folder_open_outlined,
        WorkspaceRootKind.sandboxWorkspace => Icons.folder_special_outlined,
      };

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final theme = Theme.of(context);
    final active = projectState.activeProject;
    final canWrite = active?.writable ?? false;
    final totalPinned = active?.pinnedDocs.length ?? 0;
    final canPickFolder = ref
        .watch(workspaceServiceProvider)
        .folderPickerAvailability is FolderPickerAvailable;

    return Padding(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingSmall,
        6.0,
        LayoutConstants.spacingSmall,
        4.0,
      ),
      child: Row(
        children: <Widget>[
          Expanded(
            child: _buildRootSelector(theme, active, totalPinned),
          ),
          const SizedBox(width: _headerActionsGap),
          _buildActionsRow(
            ref,
            theme,
            canWrite: canWrite,
            canPickFolder: canPickFolder,
          ),
        ],
      ),
    );
  }

  Widget _buildRootSelector(
    ThemeData theme,
    ProjectWorkspace? active,
    int totalPinned,
  ) {
    return InkWell(
      key: WorkspaceBrowserConstants.rootSelectorKey,
      borderRadius: BorderRadius.circular(
        WorkspaceBrowserConstants.headerBorderRadius,
      ),
      onTap: onShowWorkspacesModal,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 2.0, vertical: 2.0),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.localFolder,
              fallbackIcon: active != null
                  ? rootKindIcon(active.kind)
                  : Icons.folder_special_outlined,
              size: WorkspaceBrowserConstants.rootIconSize,
              color: theme.colorScheme.onSurfaceVariant,
              isHighlighted: false,
            ),
            const SizedBox(width: 4.0),
            Flexible(
              child: Text(
                totalPinned > 0
                    ? '${active?.name ?? WorkspaceBrowserConstants.defaultProjectTitle} ($totalPinned)'
                    : (active?.name ??
                        WorkspaceBrowserConstants.defaultProjectTitle),
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                  fontSize: 12.0,
                ),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
            const SizedBox(width: 2.0),
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.chevronDown,
              fallbackIcon: Icons.arrow_drop_down_rounded,
              size: LayoutConstants.iconSizeTiny,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildActionsRow(
    WidgetRef ref,
    ThemeData theme, {
    required bool canWrite,
    required bool canPickFolder,
  }) {
    final Color iconColor = theme.colorScheme.onSurfaceVariant;
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        WorkspaceAddMenuButton(
          style: _compactHeaderBtnStyle,
          isEnabled: (WorkspaceAddAction action) => switch (action) {
            WorkspaceAddAction.newFile ||
            WorkspaceAddAction.newFolder ||
            WorkspaceAddAction.importFiles ||
            WorkspaceAddAction.importUrl =>
              canWrite,
            WorkspaceAddAction.mountFolder => canPickFolder,
            WorkspaceAddAction.cloneRepository ||
            WorkspaceAddAction.exportImportWorkspace =>
              true,
          },
          onSelected: onAddAction,
        ),
        IconButton(
          key: WorkspaceBrowserConstants.toggleTerminalKey,
          tooltip: WorkspaceBrowserConstants.terminalTooltip,
          style: _compactHeaderBtnStyle,
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.terminal,
            fallbackIcon: Icons.terminal_rounded,
            size: WorkspaceBrowserConstants.headerActionIconSize,
            color: showTerminalDrawer ? theme.colorScheme.primary : iconColor,
            isHighlighted: showTerminalDrawer,
          ),
          onPressed: onToggleTerminal,
        ),
        if (onOpenDiffs != null && diffCount > 0)
          IconButton(
            key: WorkspaceBrowserConstants.diffsSelectorKey,
            tooltip: WorkspaceBrowserConstants.diffsTooltip(diffCount),
            style: _compactHeaderBtnStyle,
            icon: Badge(
              offset: _diffBadgeOffset,
              padding: _diffBadgePadding,
              label: Text('$diffCount'),
              child: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.diffCompare,
                fallbackIcon: Icons.difference_outlined,
                size: WorkspaceBrowserConstants.headerActionIconSize,
                color: iconColor,
              ),
            ),
            onPressed: onOpenDiffs,
          ),
        if (onOpenCheckpoints != null)
          IconButton(
            key: WorkspaceBrowserConstants.checkpointsKey,
            tooltip: StringConstants.historyTabCheckpointsLabel,
            style: _compactHeaderBtnStyle,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.timelineRewind,
              fallbackIcon: Icons.account_tree_outlined,
              size: WorkspaceBrowserConstants.headerActionIconSize,
              color: iconColor,
            ),
            onPressed: onOpenCheckpoints,
          ),
        if (onOpenTasks != null)
          IconButton(
            key: WorkspaceBrowserConstants.tasksKey,
            tooltip: 'Scheduled Tasks',
            style: _compactHeaderBtnStyle,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.taskList,
              fallbackIcon: Icons.event_note_outlined,
              size: WorkspaceBrowserConstants.headerActionIconSize,
              color: iconColor,
            ),
            onPressed: onOpenTasks,
          ),
        if (onOpenArtifactsGallery != null)
          IconButton(
            key: WorkspaceBrowserConstants.galleryKey,
            tooltip: WorkspaceBrowserConstants.galleryTooltip,
            style: _compactHeaderBtnStyle,
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.gridGallery,
              fallbackIcon: Icons.auto_awesome_mosaic_outlined,
              size: WorkspaceBrowserConstants.headerActionIconSize,
              color: iconColor,
            ),
            onPressed: onOpenArtifactsGallery,
          ),
        if (!embeddedInInspector)
          IconButton(
            key: WorkspaceBrowserConstants.studioKey,
            tooltip: WorkspaceBrowserConstants.studioTooltip,
            style: _compactHeaderBtnStyle,
            icon: const FlmNavIcon(
              glyph: FlmNavGlyph.studio,
              fallbackIcon: Icons.dashboard_customize_outlined,
              isSelected: false,
              size: WorkspaceBrowserConstants.headerActionIconSize,
            ),
            onPressed: () => ref.read(routerProvider.notifier).openStudio(),
          ),
      ],
    );
  }
}
