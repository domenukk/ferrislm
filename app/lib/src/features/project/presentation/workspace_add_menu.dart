import 'package:flutter/material.dart';

import '../../../core/constants/string_constants.dart';
import '../../../core/constants/workspace_dialogs_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Every way to bring new content into the workspace, grouped behind one `+`.
enum WorkspaceAddAction {
  newFile(
    key: Key(WorkspaceDialogsConstants.addFileMenuActionKey),
    label: StringConstants.addFile,
    icon: Icons.note_add_outlined,
    glyph: OnboardingSvgGlyph.fileNote,
  ),
  newFolder(
    key: Key(WorkspaceDialogsConstants.newFolderMenuActionKey),
    label: StringConstants.newFolderTooltip,
    icon: Icons.create_new_folder_outlined,
    glyph: OnboardingSvgGlyph.localFolder,
  ),
  importFiles(
    key: Key(WorkspaceDialogsConstants.importFilesMenuActionKey),
    label: WorkspaceDialogsConstants.importFilesLabel,
    icon: Icons.upload_file_outlined,
    glyph: OnboardingSvgGlyph.download,
  ),
  importUrl(
    key: Key(WorkspaceDialogsConstants.importUrlMenuActionKey),
    label: StringConstants.fetchWebpageWget,
    icon: Icons.language,
    glyph: OnboardingSvgGlyph.globe,
  ),
  mountFolder(
    key: Key(WorkspaceDialogsConstants.mountFolderMenuActionKey),
    label: WorkspaceDialogsConstants.openDeviceFolderLabel,
    icon: Icons.folder_open_outlined,
    glyph: OnboardingSvgGlyph.localFolder,
  ),
  cloneRepository(
    key: Key(WorkspaceDialogsConstants.cloneRepoMenuActionKey),
    label: WorkspaceDialogsConstants.cloneRepoSshLabel,
    icon: Icons.vpn_key_outlined,
    glyph: OnboardingSvgGlyph.sshKey,
  ),
  exportImportWorkspace(
    key: Key(WorkspaceDialogsConstants.exportImportMenuActionKey),
    label: WorkspaceDialogsConstants.exportImportWorkspaceLabel,
    icon: Icons.import_export,
    glyph: OnboardingSvgGlyph.transferArrows,
  );

  final Key key;
  final String label;
  final IconData icon;
  final OnboardingSvgGlyph glyph;

  const WorkspaceAddAction({
    required this.key,
    required this.label,
    required this.icon,
    required this.glyph,
  });
}

/// Single `+` header button that opens the [WorkspaceAddAction] menu.
///
/// [isEnabled] decides per action whether it is currently available (e.g.
/// read-only workspaces disable file creation); disabled actions stay visible
/// so the menu layout is stable and discoverable.
class WorkspaceAddMenuButton extends StatelessWidget {
  static const Key menuKey = Key(WorkspaceDialogsConstants.addMenuButtonKey);
  static const String _tooltip = WorkspaceDialogsConstants.addMenuTooltip;
  static const double _iconSize = WorkspaceDialogsConstants.addMenuIconSize;
  static const double _itemIconSize =
      WorkspaceDialogsConstants.addMenuItemIconSize;
  static const double _itemGap = WorkspaceDialogsConstants.addMenuItemGap;

  final ButtonStyle style;
  final bool Function(WorkspaceAddAction action) isEnabled;
  final ValueChanged<WorkspaceAddAction> onSelected;

  const WorkspaceAddMenuButton({
    super.key,
    required this.style,
    required this.isEnabled,
    required this.onSelected,
  });

  @override
  Widget build(BuildContext context) {
    final Color iconColor = Theme.of(context).colorScheme.onSurfaceVariant;
    return PopupMenuButton<WorkspaceAddAction>(
      key: menuKey,
      tooltip: _tooltip,
      style: style,
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.plus,
        fallbackIcon: Icons.add_rounded,
        size: _iconSize,
        color: iconColor,
      ),
      onSelected: onSelected,
      itemBuilder: (BuildContext context) =>
          <PopupMenuEntry<WorkspaceAddAction>>[
        for (final WorkspaceAddAction action in WorkspaceAddAction.values)
          PopupMenuItem<WorkspaceAddAction>(
            key: action.key,
            value: action,
            enabled: isEnabled(action),
            child: Row(
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: action.glyph,
                  fallbackIcon: action.icon,
                  size: _itemIconSize,
                  color: iconColor,
                ),
                const SizedBox(width: _itemGap),
                Flexible(
                  child: Text(
                    action.label,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              ],
            ),
          ),
      ],
    );
  }
}
