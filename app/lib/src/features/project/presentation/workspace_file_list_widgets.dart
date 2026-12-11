import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/workspace_browser_constants.dart';
import '../../../core/constants/workspace_file_list_constants.dart';
import '../../composer/models/composer_drop_payload.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/project_workspace.dart';
import '../models/workspace_browser_models.dart';
import 'file_preview_workbench.dart';

/// Compact single-row filter & sort bar for the Sandboxed Workspace File Manager.
///
/// Renders borderless category tabs on the left and a compact SVG sort dropdown
/// plus sort-direction toggle on the right.
class WorkspaceSortAndFilterBar extends StatelessWidget {
  final WorkspaceFileCategory selectedCategory;
  final ValueChanged<WorkspaceFileCategory> onCategoryChanged;
  final WorkspaceFileSortField sortField;
  final bool sortAscending;
  final ValueChanged<WorkspaceFileSortField> onSortFieldSelected;
  final VoidCallback onToggleSortDirection;

  const WorkspaceSortAndFilterBar({
    super.key,
    required this.selectedCategory,
    required this.onCategoryChanged,
    required this.sortField,
    required this.sortAscending,
    required this.onSortFieldSelected,
    required this.onToggleSortDirection,
  });

  static OnboardingSvgGlyph _sortFieldGlyph(WorkspaceFileSortField field) =>
      switch (field) {
        WorkspaceFileSortField.lastModified => OnboardingSvgGlyph.editPen,
        WorkspaceFileSortField.name => OnboardingSvgGlyph.fileNote,
        WorkspaceFileSortField.size => OnboardingSvgGlyph.slidersTune,
        WorkspaceFileSortField.createdTime => OnboardingSvgGlyph.clockHistory,
        WorkspaceFileSortField.history => OnboardingSvgGlyph.timelineRewind,
      };

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return SizedBox(
      height: WorkspaceBrowserConstants.filterBarRowHeight,
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final bool showSortLabel = constraints.maxWidth >=
              WorkspaceBrowserConstants.sortLabelMinWidth;
          return Row(
            children: <Widget>[
              Expanded(child: _buildCategoryRow(theme)),
              const SizedBox(width: LayoutConstants.spacingTiny),
              _buildSortFieldMenu(theme, showLabel: showSortLabel),
              _buildSortDirectionButton(theme),
            ],
          );
        },
      ),
    );
  }

  Widget _buildCategoryRow(ThemeData theme) {
    final List<WorkspaceFileCategory> categories = WorkspaceFileCategory.values;
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          for (int i = 0; i < categories.length; i++) ...<Widget>[
            if (i > 0)
              const SizedBox(width: WorkspaceBrowserConstants.filterTabGap),
            _buildCategoryTab(theme, categories[i]),
          ],
        ],
      ),
    );
  }

  Widget _buildCategoryTab(ThemeData theme, WorkspaceFileCategory category) {
    final bool selected = selectedCategory == category;
    return InkWell(
      key: Key(
        WorkspaceFileListConstants.categoryFilterChipKey(category.name),
      ),
      borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      onTap: () => onCategoryChanged(category),
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: WorkspaceBrowserConstants.filterTabHorizontalPadding,
          vertical: WorkspaceBrowserConstants.filterTabVerticalPadding,
        ),
        decoration: selected
            ? BoxDecoration(
                color: theme.colorScheme.primary.withValues(
                  alpha: WorkspaceBrowserConstants.filterTabSelectedAlpha,
                ),
                borderRadius:
                    BorderRadius.circular(LayoutConstants.radiusSmall),
              )
            : null,
        child: Text(
          category.label,
          maxLines: 1,
          style: theme.textTheme.labelSmall?.copyWith(
            fontSize: WorkspaceFileListConstants.categoryChipFontSize,
            fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
            color: selected
                ? theme.colorScheme.primary
                : theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ),
    );
  }

  Widget _buildSortFieldMenu(ThemeData theme, {required bool showLabel}) {
    final Color mutedColor = theme.colorScheme.onSurfaceVariant;
    return PopupMenuButton<WorkspaceFileSortField>(
      key: const Key(WorkspaceFileListConstants.sortFieldSelectorKey),
      tooltip: WorkspaceBrowserConstants.sortMenuTooltip(sortField.label),
      padding: EdgeInsets.zero,
      onSelected: onSortFieldSelected,
      itemBuilder: (BuildContext context) =>
          <PopupMenuEntry<WorkspaceFileSortField>>[
        for (final WorkspaceFileSortField field
            in WorkspaceFileSortField.values)
          PopupMenuItem<WorkspaceFileSortField>(
            key: Key(WorkspaceFileListConstants.sortFieldChipKey(field.name)),
            value: field,
            height: WorkspaceBrowserConstants.sortMenuItemHeight,
            child: Row(
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: _sortFieldGlyph(field),
                  fallbackIcon: field.icon,
                  size: WorkspaceBrowserConstants.sortMenuItemIconSize,
                  color: field == sortField
                      ? theme.colorScheme.primary
                      : mutedColor,
                  isHighlighted: field == sortField,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    field.label,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: TextStyle(
                      fontSize: WorkspaceBrowserConstants.sortMenuItemFontSize,
                      fontWeight: field == sortField
                          ? FontWeight.w700
                          : FontWeight.w500,
                      color: field == sortField
                          ? theme.colorScheme.primary
                          : theme.colorScheme.onSurface,
                    ),
                  ),
                ),
                if (field == sortField) ...<Widget>[
                  const SizedBox(width: LayoutConstants.spacingTiny),
                  OnboardingSvgIcon(
                    glyph: OnboardingSvgGlyph.readyCheck,
                    fallbackIcon: Icons.check_rounded,
                    size: WorkspaceBrowserConstants.sortMenuIconSize,
                    color: theme.colorScheme.primary,
                    isHighlighted: true,
                  ),
                ],
              ],
            ),
          ),
      ],
      child: SizedBox(
        height: WorkspaceBrowserConstants.sortMenuButtonHeight,
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingTiny,
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: _sortFieldGlyph(sortField),
                fallbackIcon: sortField.icon,
                size: WorkspaceBrowserConstants.sortMenuIconSize,
                color: mutedColor,
              ),
              if (showLabel) ...<Widget>[
                const SizedBox(width: LayoutConstants.spacingMicro),
                Text(
                  sortField.shortLabel,
                  maxLines: 1,
                  style: TextStyle(
                    fontSize: WorkspaceFileListConstants.sortChipFontSize,
                    fontWeight: FontWeight.w600,
                    color: mutedColor,
                  ),
                ),
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.chevronDown,
                  fallbackIcon: Icons.arrow_drop_down_rounded,
                  size: WorkspaceBrowserConstants.sortMenuChevronSize,
                  color: mutedColor,
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildSortDirectionButton(ThemeData theme) {
    return Tooltip(
      message: sortAscending
          ? WorkspaceFileListConstants.sortAscendingTooltip
          : WorkspaceFileListConstants.sortDescendingTooltip,
      child: InkWell(
        key: const Key(
          WorkspaceFileListConstants.sortDirectionButtonKey,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        onTap: onToggleSortDirection,
        child: SizedBox(
          width: WorkspaceBrowserConstants.sortDirectionButtonExtent,
          height: WorkspaceBrowserConstants.sortDirectionButtonExtent,
          child: Center(
            child: OnboardingSvgIcon(
              glyph: sortAscending
                  ? OnboardingSvgGlyph.sortAsc
                  : OnboardingSvgGlyph.sortDesc,
              fallbackIcon: sortAscending
                  ? Icons.arrow_upward_rounded
                  : Icons.arrow_downward_rounded,
              size: WorkspaceBrowserConstants.sortMenuIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
      ),
    );
  }
}

/// Rich file list row showing untruncated filename, size, token estimate, creation time, last edit time, and revision badge.
class WorkspaceFileItemTile extends StatelessWidget {
  final ProjectFileItem item;
  final bool isSelected;
  final bool isMobile;
  final VoidCallback onTap;
  final VoidCallback onOpenHistory;
  final VoidCallback onRunScript;
  final ValueChanged<WorkspaceFileMenuAction> onMenuAction;

  const WorkspaceFileItemTile({
    super.key,
    required this.item,
    required this.isSelected,
    required this.isMobile,
    required this.onTap,
    required this.onOpenHistory,
    required this.onRunScript,
    required this.onMenuAction,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isRunnable =
        !item.isDirectory && FilePreviewWorkbench.isRunnableScript(item.name);
    final Color fileIconColor = _resolveIconColor(theme);

    final IconData iconData =
        item.isDirectory ? Icons.folder_rounded : _getFileIcon(item.name);

    final Widget tileContent = Material(
      type: MaterialType.transparency,
      child: ListTile(
        key: Key(WorkspaceFileListConstants.fileEntryKey(item.path)),
        dense: true,
        visualDensity: VisualDensity.compact,
        horizontalTitleGap: WorkspaceFileListConstants.horizontalTitleGap,
        minLeadingWidth: WorkspaceFileListConstants.minLeadingWidth,
        selected: isSelected,
        selectedTileColor: theme.colorScheme.surfaceContainerHigh,
        contentPadding: EdgeInsets.symmetric(
          horizontal: WorkspaceFileListConstants.contentPaddingHorizontal,
          vertical: isMobile
              ? WorkspaceFileListConstants.mobileVerticalPadding
              : WorkspaceFileListConstants.desktopVerticalPadding,
        ),
        leading: Icon(
          iconData,
          size: WorkspaceFileListConstants.leadingIconSize,
          color: fileIconColor,
        ),
        title: _buildTitleRow(theme),
        subtitle: _buildSubtitle(theme),
        trailing: _buildTrailing(theme, isRunnable: isRunnable),
        onTap: onTap,
      ),
    );

    if (item.isDirectory) {
      return tileContent;
    }

    final WorkspaceFileDropPayload dropData = WorkspaceFileDropPayload(
      filePath: item.path,
      displayName: item.name,
      snippet: item.content,
      mimeType: item.mimeType,
    );
    final Widget feedback = Material(
      elevation: 6.0,
      color: Colors.transparent,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10.0, vertical: 6.0),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(999.0),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(iconData, size: 14.0, color: fileIconColor),
            const SizedBox(width: 6.0),
            Text(
              item.name,
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.w700,
                color: theme.colorScheme.onSurface,
              ),
            ),
          ],
        ),
      ),
    );
    final Widget childWhenDragging = Opacity(
      opacity: 0.45,
      child: tileContent,
    );
    final bool isTouchPlatform = theme.platform == TargetPlatform.iOS ||
        theme.platform == TargetPlatform.android;
    if (isTouchPlatform) {
      return LongPressDraggable<WorkspaceFileDropPayload>(
        data: dropData,
        feedback: feedback,
        childWhenDragging: childWhenDragging,
        child: tileContent,
      );
    }
    return Draggable<WorkspaceFileDropPayload>(
      data: dropData,
      feedback: feedback,
      childWhenDragging: childWhenDragging,
      child: tileContent,
    );
  }

  Color _resolveIconColor(ThemeData theme) {
    if (!isSelected) {
      return theme.colorScheme.onSurfaceVariant;
    }
    return theme.colorScheme.primary;
  }

  Widget _buildTitleRow(ThemeData theme) {
    return Row(
      children: <Widget>[
        Expanded(
          child: Text(
            item.name,
            maxLines: 1,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontSize: WorkspaceFileListConstants.fileTitleFontSize,
              fontWeight: item.isDirectory || isSelected
                  ? FontWeight.bold
                  : FontWeight.w600,
              color: theme.colorScheme.onSurface,
            ),
            overflow: TextOverflow.ellipsis,
          ),
        ),
        if (!item.isDirectory) ...<Widget>[
          const SizedBox(width: 4.0),
          InkWell(
            key: Key(
              WorkspaceFileListConstants.fileHistoryBadgeKey(item.path),
            ),
            borderRadius: BorderRadius.circular(
              WorkspaceFileListConstants.badgeBorderRadius,
            ),
            onTap: onOpenHistory,
            child: Container(
              padding: const EdgeInsets.symmetric(
                horizontal: WorkspaceFileListConstants.badgePaddingHorizontal,
                vertical: WorkspaceFileListConstants.badgePaddingVertical,
              ),
              decoration: BoxDecoration(
                color: item.isModifiedByAi
                    ? ThemeConstants.rustAccentGlow.withValues(alpha: 0.14)
                    : theme.colorScheme.surfaceContainerHighest
                        .withValues(alpha: 0.55),
                borderRadius: BorderRadius.circular(
                  WorkspaceFileListConstants.badgeBorderRadius,
                ),
              ),
              child: Text(
                WorkspaceFileListConstants.fileRevisionBadgeText(
                  item.latestVersion,
                ),
                style: TextStyle(
                  fontSize: WorkspaceFileListConstants.revisionBadgeFontSize,
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontWeight: FontWeight.w700,
                  color: item.isModifiedByAi
                      ? ThemeConstants.rustAccentGlow
                      : theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildSubtitle(ThemeData theme) {
    final Color metaColor = theme.colorScheme.onSurfaceVariant.withValues(
      alpha: WorkspaceFileListConstants.detailAlpha,
    );
    if (item.isDirectory) {
      return Tooltip(
        message: item.formattedModifiedTime,
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.clockHistory,
              size: 11.0,
              color: metaColor,
            ),
            const SizedBox(width: 4.0),
            Flexible(
              child: Text(
                item.compactModifiedAge,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodySmall?.copyWith(
                  fontSize: WorkspaceFileListConstants.fileSubtitleFontSize,
                  color: metaColor,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ),
          ],
        ),
      );
    }

    final String? content = item.content;
    final int? lineCount =
        (content != null && content.isNotEmpty) ? item.lineCount : null;
    final Color statsColor = item.isModifiedByAi
        ? ThemeConstants.rustAccentGlow
        : item.isPinned
            ? const Color(WorkspaceFileListConstants.pinnedBadgeColorValue)
            : theme.colorScheme.onSurfaceVariant;
    return Tooltip(
      message: item.formattedFileTimeSubtitle,
      child: Row(
        children: <Widget>[
          if (item.isPinned) ...<Widget>[
            Tooltip(
              message: StringConstants.pinnedBadgeLabel,
              child: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.pushPin,
                size: 11.0,
                color: const Color(
                  WorkspaceFileListConstants.pinnedBadgeColorValue,
                ),
                isHighlighted: true,
              ),
            ),
            const SizedBox(width: 4.0),
          ],
          if (item.isModifiedByAi) ...<Widget>[
            Tooltip(
              message: WorkspaceFileListConstants.aiBadgeLabel,
              child: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.reasoningSpark,
                size: 11.0,
                color: ThemeConstants.rustAccentGlow,
                isHighlighted: true,
              ),
            ),
            const SizedBox(width: 4.0),
          ],
          Flexible(
            child: Text(
              <String>[
                item.formattedSize,
                if (lineCount != null)
                  WorkspaceFileListConstants.linesCountText(lineCount),
              ].join(' · '),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                fontSize: WorkspaceFileListConstants.fileSubtitleFontSize,
                color: statsColor,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
          const SizedBox(width: 6.0),
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.editPen,
            size: 11.0,
            color: metaColor,
          ),
          const SizedBox(width: 3.0),
          Text(
            item.compactModifiedAge,
            maxLines: 1,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: WorkspaceFileListConstants.fileDetailFontSize,
              color: metaColor,
              fontFeatures: const <FontFeature>[
                FontFeature.tabularFigures(),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildTrailing(ThemeData theme, {required bool isRunnable}) {
    if (item.isDirectory) {
      return OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.chevronRight,
        fallbackIcon: Icons.chevron_right_rounded,
        size: 16.0,
        color: theme.colorScheme.onSurfaceVariant,
      );
    }
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (isRunnable)
          IconButton(
            key: Key(
              WorkspaceFileListConstants.runScriptButtonKey(item.path),
            ),
            icon: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.playTriangle,
              fallbackIcon: Icons.play_circle_outline_rounded,
              size: WorkspaceFileListConstants.actionIconSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            tooltip: WorkspaceFileListConstants.runScriptTooltip(item.name),
            style: IconButton.styleFrom(
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              minimumSize: const Size(
                WorkspaceFileListConstants.buttonTouchMinSize,
                WorkspaceFileListConstants.buttonTouchMinSize,
              ),
              padding: EdgeInsets.zero,
            ),
            onPressed: onRunScript,
          ),
        _buildPopupMenu(theme, isRunnable: isRunnable),
      ],
    );
  }

  Widget _buildPopupMenu(ThemeData theme, {required bool isRunnable}) {
    final Color iconColor = theme.colorScheme.onSurfaceVariant;
    return PopupMenuButton<WorkspaceFileMenuAction>(
      key: Key(
        WorkspaceFileListConstants.fileMenuButtonKey(item.path),
      ),
      icon: OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.moreVertical,
        fallbackIcon: Icons.more_vert,
        size: WorkspaceFileListConstants.actionIconSize,
        color: iconColor,
      ),
      style: IconButton.styleFrom(
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        minimumSize: const Size(
          WorkspaceFileListConstants.buttonTouchMinSize,
          WorkspaceFileListConstants.buttonTouchMinSize,
        ),
        padding: EdgeInsets.zero,
      ),
      padding: EdgeInsets.zero,
      onSelected: onMenuAction,
      itemBuilder: (context) => <PopupMenuEntry<WorkspaceFileMenuAction>>[
        PopupMenuItem<WorkspaceFileMenuAction>(
          key: const Key(WorkspaceFileListConstants.menuItemAddToChatKey),
          value: WorkspaceFileMenuAction.addToChat,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.newChat,
                size: WorkspaceFileListConstants.menuHistoryIconSize,
                color: iconColor,
              ),
              const SizedBox(width: 8.0),
              const Text(WorkspaceFileListConstants.addToChatLabel),
            ],
          ),
        ),
        PopupMenuItem<WorkspaceFileMenuAction>(
          key: const Key(WorkspaceFileListConstants.menuItemHistoryInfoKey),
          value: WorkspaceFileMenuAction.historyInfo,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.clockHistory,
                fallbackIcon: Icons.history_rounded,
                size: WorkspaceFileListConstants.menuHistoryIconSize,
                color: iconColor,
              ),
              const SizedBox(width: 8.0),
              const Text(WorkspaceFileListConstants.historyInfoLabel),
            ],
          ),
        ),
        if (isRunnable) ...<PopupMenuEntry<WorkspaceFileMenuAction>>[
          PopupMenuItem<WorkspaceFileMenuAction>(
            key: const Key(WorkspaceFileListConstants.menuItemRunScriptKey),
            value: WorkspaceFileMenuAction.runScript,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.playTriangle,
                  size: WorkspaceFileListConstants.menuHistoryIconSize,
                  color: iconColor,
                ),
                const SizedBox(width: 8.0),
                const Text(WorkspaceFileListConstants.runScriptInSandboxLabel),
              ],
            ),
          ),
          PopupMenuItem<WorkspaceFileMenuAction>(
            key: const Key(
              WorkspaceFileListConstants.menuItemAutomateWithAgentKey,
            ),
            value: WorkspaceFileMenuAction.automateWithAgent,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.reasoningSpark,
                  size: WorkspaceFileListConstants.menuHistoryIconSize,
                  color: theme.colorScheme.primary,
                  isHighlighted: true,
                ),
                const SizedBox(width: 8.0),
                const Text(WorkspaceFileListConstants.automateWithAgentLabel),
              ],
            ),
          ),
        ],
        PopupMenuItem<WorkspaceFileMenuAction>(
          key: const Key(WorkspaceFileListConstants.menuItemForwardEditorKey),
          value: WorkspaceFileMenuAction.forwardEditor,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.externalOpen,
                size: WorkspaceFileListConstants.menuHistoryIconSize,
                color: iconColor,
              ),
              const SizedBox(width: 8.0),
              const Text(WorkspaceFileListConstants.forwardToEditorLabel),
            ],
          ),
        ),
        PopupMenuItem<WorkspaceFileMenuAction>(
          key: const Key(WorkspaceFileListConstants.menuItemOpenStudioKey),
          value: WorkspaceFileMenuAction.openStudio,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.gridGallery,
                size: WorkspaceFileListConstants.menuHistoryIconSize,
                color: iconColor,
              ),
              const SizedBox(width: 8.0),
              const Text(StringConstants.openInStudio),
            ],
          ),
        ),
        PopupMenuItem<WorkspaceFileMenuAction>(
          key: const Key(WorkspaceFileListConstants.menuItemTogglePinKey),
          value: WorkspaceFileMenuAction.togglePin,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.pushPin,
                size: WorkspaceFileListConstants.menuHistoryIconSize,
                color: iconColor,
              ),
              const SizedBox(width: 8.0),
              Text(
                item.isPinned
                    ? WorkspaceFileListConstants.unpinLabel
                    : WorkspaceFileListConstants.pinToContextLabel,
              ),
            ],
          ),
        ),
        const PopupMenuDivider(),
        const PopupMenuItem<WorkspaceFileMenuAction>(
          key: Key(WorkspaceFileListConstants.menuItemDeleteKey),
          value: WorkspaceFileMenuAction.delete,
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.trashBin,
                size: WorkspaceFileListConstants.menuHistoryIconSize,
                color: Color(WorkspaceFileListConstants.deleteActionColorValue),
              ),
              SizedBox(width: 8.0),
              Text(
                StringConstants.delete,
                style: TextStyle(
                  color: Color(
                    WorkspaceFileListConstants.deleteActionColorValue,
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  static IconData _getFileIcon(String name) {
    final String lower = name.toLowerCase();
    if (lower.endsWith('.md')) return Icons.article_outlined;
    if (lower.contains('flashcard') || lower.contains('deck')) {
      return Icons.school_outlined;
    }
    if (lower.endsWith('.html') || lower.endsWith('.js')) {
      return Icons.html_outlined;
    }
    if (lower.endsWith('.csv') || lower.endsWith('.json')) {
      return Icons.table_chart_outlined;
    }
    if (lower.endsWith('.png') || lower.endsWith('.svg')) {
      return Icons.image_outlined;
    }
    if (const <String>['.rs', '.py', '.wgsl', '.dart'].any(lower.endsWith)) {
      return Icons.code_outlined;
    }
    return Icons.insert_drive_file_outlined;
  }
}
