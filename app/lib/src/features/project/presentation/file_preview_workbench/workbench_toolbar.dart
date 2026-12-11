import 'package:flutter/material.dart';

import '../../../../core/constants/file_preview_workbench_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/workspace_browser_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/project_workspace.dart';

/// Low-frequency file actions that live in the workbench `⋮` overflow menu.
enum WorkbenchMoreAction {
  commentOnLine(
    key: FilePreviewWorkbenchConstants.addLineCommentActionKey,
    label: FilePreviewWorkbenchConstants.commentOnLineLabel,
    glyph: OnboardingSvgGlyph.newChat,
    icon: Icons.add_comment_outlined,
  ),
  schedule(
    key: FilePreviewWorkbenchConstants.scheduleScriptActionKey,
    label: FilePreviewWorkbenchConstants.scheduleScriptLabel,
    glyph: OnboardingSvgGlyph.reasoningSpark,
    icon: Icons.auto_awesome_outlined,
  ),
  openInStudio(
    key: FilePreviewWorkbenchConstants.openStudioActionKey,
    label: FilePreviewWorkbenchConstants.openStudioLabel,
    glyph: OnboardingSvgGlyph.gridGallery,
    icon: Icons.dashboard_customize_outlined,
  ),
  forward(
    key: FilePreviewWorkbenchConstants.forwardEditorActionKey,
    label: FilePreviewWorkbenchConstants.forwardEditorLabel,
    glyph: OnboardingSvgGlyph.externalOpen,
    icon: Icons.open_in_new_rounded,
  );

  final Key key;
  final String label;
  final OnboardingSvgGlyph glyph;
  final IconData icon;

  const WorkbenchMoreAction({
    required this.key,
    required this.label,
    required this.glyph,
    required this.icon,
  });
}

/// Strongly-typed segment descriptor for [_buildTabStrip].
@immutable
class _WorkbenchTabSegment<T> {
  final T value;
  final Key? key;
  final String label;

  const _WorkbenchTabSegment({
    required this.value,
    required this.key,
    required this.label,
  });
}

/// One selectable tab in the workbench mode strip.
class WorkbenchModeTab<M> {
  final M mode;
  final Key key;
  final String label;

  const WorkbenchModeTab({
    required this.mode,
    required this.key,
    required this.label,
  });
}

/// Rendered/Source toggle state for Markdown and web-previewable files.
class WorkbenchRenderToggle {
  final bool rendered;
  final String renderedLabel;
  final ValueChanged<bool> onChanged;

  const WorkbenchRenderToggle({
    required this.rendered,
    required this.renderedLabel,
    required this.onChanged,
  });
}

/// Slim file workbench header: file identity, borderless tonal mode tabs,
/// SVG-led action buttons (`Run`, `Add to chat`, `Terminal`), and a compact
/// `⋮` overflow menu.
class WorkbenchToolbar<M> extends StatelessWidget {
  final ProjectFileItem item;
  final bool isRunnable;

  /// True on tight phone widths (`< 420 dp`) where identity and mode tabs stack
  /// into two compact rows.
  final bool isMobile;

  /// True below `560 dp` (including unfolded foldable split panes) where `Run`
  /// collapses to a crisp tonal SVG icon button.
  final bool compactActions;
  final M selectedMode;
  final List<WorkbenchModeTab<M>> modeTabs;
  final ValueChanged<M> onModeChanged;
  final WorkbenchRenderToggle? renderToggle;

  /// `null` hides the Run button (e.g. while editing, where Save & Run exists).
  final VoidCallback? onRun;

  /// `null` hides the 1-click Studio Web Sandbox Live Preview icon button.
  final VoidCallback? onOpenLivePreview;
  final VoidCallback onAttachToChat;
  final VoidCallback? onBackToFiles;
  final VoidCallback? onToggleTerminal;

  /// Ordered overflow actions: absent keys are hidden, `null` values disabled.
  final Map<WorkbenchMoreAction, VoidCallback?> moreActions;

  const WorkbenchToolbar({
    super.key,
    required this.item,
    required this.isRunnable,
    required this.isMobile,
    this.compactActions = false,
    required this.selectedMode,
    required this.modeTabs,
    required this.onModeChanged,
    required this.onAttachToChat,
    required this.moreActions,
    this.renderToggle,
    this.onRun,
    this.onOpenLivePreview,
    this.onBackToFiles,
    this.onToggleTerminal,
  });

  static const double _touchButtonExtent = 36.0;
  static const double _desktopButtonExtent = 32.0;
  static const double _touchTabMinHeight = 34.0;
  static const double _desktopTabMinHeight = 28.0;
  static const double _touchActionIconSize = 17.0;
  static const double _touchRunIconSize = 16.0;
  static const double _touchMoreMenuItemHeight = 44.0;
  static const double _moreMenuElevation = 4.0;

  static ButtonStyle _compactIconStyle({
    required double extent,
    Color? backgroundColor,
  }) =>
      IconButton.styleFrom(
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        visualDensity: VisualDensity.standard,
        fixedSize: Size(extent, extent),
        minimumSize: Size(extent, extent),
        maximumSize: Size(extent, extent),
        padding: EdgeInsets.zero,
        backgroundColor: backgroundColor,
      );

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isTouchSurface = isMobile ||
        theme.platform == TargetPlatform.android ||
        theme.platform == TargetPlatform.iOS;
    final double buttonExtent =
        isTouchSurface ? _touchButtonExtent : _desktopButtonExtent;
    final double tabMinHeight =
        isTouchSurface ? _touchTabMinHeight : _desktopTabMinHeight;
    final double actionIconSize = isTouchSurface
        ? _touchActionIconSize
        : FilePreviewWorkbenchConstants.actionIconSize;
    final double runIconSize = isTouchSurface
        ? _touchRunIconSize
        : FilePreviewWorkbenchConstants.runIconSize;

    final Widget identity = _buildIdentity(theme);
    final Widget modeTabsRow = _buildModeTabs(
      theme,
      tabMinHeight: tabMinHeight,
    );
    final Widget? toggle = renderToggle == null
        ? null
        : _buildRenderToggle(theme, tabMinHeight: tabMinHeight);
    final List<Widget> secondaryActions = <Widget>[
      if (onOpenLivePreview != null)
        _buildLivePreviewButton(
          theme,
          extent: buttonExtent,
          iconSize: actionIconSize,
        ),
      if (onRun != null)
        _buildRunButton(
          theme,
          extent: buttonExtent,
          iconSize: runIconSize,
        ),
      _buildAttachButton(
        theme,
        extent: buttonExtent,
        iconSize: actionIconSize,
      ),
    ];
    final Widget? terminalButton = onToggleTerminal == null
        ? null
        : _buildTerminalButton(
            theme,
            extent: buttonExtent,
            iconSize: isTouchSurface
                ? _touchActionIconSize
                : WorkspaceBrowserConstants.headerActionIconSize,
          );
    final Widget more = _buildMoreMenu(
      theme,
      extent: buttonExtent,
      isTouchSurface: isTouchSurface,
    );

    if (isMobile) {
      return Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Row(
            children: <Widget>[
              if (onBackToFiles != null) ...<Widget>[
                _buildBackButton(
                  theme,
                  extent: buttonExtent,
                  iconSize: actionIconSize,
                ),
                const SizedBox(
                  width: FilePreviewWorkbenchConstants.toolbarActionGap,
                ),
              ],
              Expanded(child: identity),
              if (terminalButton != null) ...<Widget>[
                terminalButton,
                const SizedBox(
                  width: FilePreviewWorkbenchConstants.toolbarActionGap,
                ),
              ],
              more,
            ],
          ),
          const SizedBox(height: FilePreviewWorkbenchConstants.toolbarRowGap),
          Row(
            children: <Widget>[
              Expanded(
                child: Align(
                  alignment: Alignment.centerLeft,
                  child: SingleChildScrollView(
                    scrollDirection: Axis.horizontal,
                    child: modeTabsRow,
                  ),
                ),
              ),
              const SizedBox(
                width: FilePreviewWorkbenchConstants.toolbarActionGap,
              ),
              if (toggle != null) ...<Widget>[
                toggle,
                const SizedBox(
                  width: FilePreviewWorkbenchConstants.toolbarActionGap,
                ),
              ],
              for (int i = 0; i < secondaryActions.length; i++) ...<Widget>[
                if (i > 0)
                  const SizedBox(
                    width: FilePreviewWorkbenchConstants.toolbarActionGap,
                  ),
                secondaryActions[i],
              ],
            ],
          ),
        ],
      );
    }

    return Row(
      children: <Widget>[
        if (onBackToFiles != null) ...<Widget>[
          _buildBackButton(
            theme,
            extent: buttonExtent,
            iconSize: actionIconSize,
          ),
          const SizedBox(width: FilePreviewWorkbenchConstants.toolbarActionGap),
        ],
        ConstrainedBox(
          constraints: BoxConstraints(
            maxWidth: compactActions
                ? FilePreviewWorkbenchConstants.compactNameMaxWidth
                : FilePreviewWorkbenchConstants.nameMaxWidth,
          ),
          child: identity,
        ),
        const SizedBox(width: FilePreviewWorkbenchConstants.toolbarSectionGap),
        Expanded(
          child: Align(
            alignment: Alignment.centerLeft,
            child: SingleChildScrollView(
              scrollDirection: Axis.horizontal,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  modeTabsRow,
                  if (toggle != null) ...<Widget>[
                    const SizedBox(
                      width: FilePreviewWorkbenchConstants.toolbarSectionGap,
                    ),
                    toggle,
                  ],
                ],
              ),
            ),
          ),
        ),
        for (final Widget action in secondaryActions) ...<Widget>[
          const SizedBox(width: FilePreviewWorkbenchConstants.toolbarActionGap),
          action,
        ],
        if (terminalButton != null) ...<Widget>[
          const SizedBox(width: FilePreviewWorkbenchConstants.toolbarActionGap),
          terminalButton,
        ],
        const SizedBox(width: FilePreviewWorkbenchConstants.toolbarActionGap),
        more,
      ],
    );
  }

  Widget _buildIdentity(ThemeData theme) => Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: isRunnable
                ? OnboardingSvgGlyph.terminal
                : OnboardingSvgGlyph.fileNote,
            fallbackIcon: isRunnable
                ? Icons.terminal_rounded
                : Icons.description_outlined,
            size: FilePreviewWorkbenchConstants.identityIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            child: Tooltip(
              message: item.path,
              child: Text(
                item.name,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                  fontSize: FilePreviewWorkbenchConstants.identityFontSize,
                ),
              ),
            ),
          ),
        ],
      );

  Widget _buildBackButton(
    ThemeData theme, {
    required double extent,
    required double iconSize,
  }) =>
      IconButton(
        key: FilePreviewWorkbenchConstants.backButtonKey,
        tooltip: FilePreviewWorkbenchConstants.backToFilesLabel,
        style: _compactIconStyle(extent: extent),
        constraints: BoxConstraints.tightFor(width: extent, height: extent),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.arrowBack,
          fallbackIcon: Icons.arrow_back_rounded,
          size: iconSize,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        onPressed: onBackToFiles,
      );

  Widget _buildTerminalButton(
    ThemeData theme, {
    required double extent,
    required double iconSize,
  }) =>
      IconButton(
        key: onBackToFiles != null
            ? WorkspaceBrowserConstants.toggleTerminalKey
            : FilePreviewWorkbenchConstants.toggleTerminalButtonKey,
        tooltip: WorkspaceBrowserConstants.terminalTooltip,
        style: _compactIconStyle(extent: extent),
        constraints: BoxConstraints.tightFor(width: extent, height: extent),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.terminal,
          fallbackIcon: Icons.terminal_rounded,
          size: iconSize,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        onPressed: onToggleTerminal,
      );

  Widget _buildTabStrip<T>(
    ThemeData theme, {
    required Key key,
    required List<_WorkbenchTabSegment<T>> segments,
    required T selected,
    required double tabMinHeight,
    required ValueChanged<T> onSelected,
  }) {
    final double hPad = isMobile || compactActions
        ? FilePreviewWorkbenchConstants.modeTabCompactHorizontalPadding
        : FilePreviewWorkbenchConstants.modeTabHorizontalPadding;

    return Row(
      key: key,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        for (int i = 0; i < segments.length; i++) ...<Widget>[
          if (i > 0)
            const SizedBox(width: FilePreviewWorkbenchConstants.modeTabGap),
          _buildSingleTab<T>(
            theme,
            value: segments[i].value,
            segmentKey: segments[i].key,
            label: segments[i].label,
            isSelected: segments[i].value == selected,
            horizontalPadding: hPad,
            minHeight: tabMinHeight,
            onSelected: onSelected,
          ),
        ],
      ],
    );
  }

  Widget _buildSingleTab<T>(
    ThemeData theme, {
    required T value,
    required Key? segmentKey,
    required String label,
    required bool isSelected,
    required double horizontalPadding,
    required double minHeight,
    required ValueChanged<T> onSelected,
  }) {
    return InkWell(
      key: segmentKey,
      borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      onTap: () => onSelected(value),
      child: Container(
        constraints: BoxConstraints(minHeight: minHeight),
        alignment: Alignment.center,
        padding: EdgeInsets.symmetric(
          horizontal: horizontalPadding,
          vertical: FilePreviewWorkbenchConstants.modeTabVerticalPadding,
        ),
        decoration: isSelected
            ? BoxDecoration(
                color: theme.colorScheme.primary.withValues(
                  alpha: FilePreviewWorkbenchConstants.modeTabSelectedAlpha,
                ),
                borderRadius:
                    BorderRadius.circular(LayoutConstants.radiusSmall),
              )
            : null,
        child: Text(
          label,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: TextStyle(
            fontSize: FilePreviewWorkbenchConstants.labelFontSize,
            fontWeight: isSelected ? FontWeight.w700 : FontWeight.w500,
            color: isSelected
                ? theme.colorScheme.primary
                : theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ),
    );
  }

  Widget _buildModeTabs(
    ThemeData theme, {
    required double tabMinHeight,
  }) =>
      _buildTabStrip<M>(
        theme,
        key: FilePreviewWorkbenchConstants.modeSelectorKey,
        segments: <_WorkbenchTabSegment<M>>[
          for (final WorkbenchModeTab<M> tab in modeTabs)
            _WorkbenchTabSegment<M>(
              value: tab.mode,
              key: tab.key,
              label: tab.label,
            ),
        ],
        selected: selectedMode,
        tabMinHeight: tabMinHeight,
        onSelected: onModeChanged,
      );

  Widget _buildRenderToggle(
    ThemeData theme, {
    required double tabMinHeight,
  }) {
    final WorkbenchRenderToggle toggle = renderToggle!;
    return _buildTabStrip<bool>(
      theme,
      key: FilePreviewWorkbenchConstants.markdownToggleKey,
      segments: <_WorkbenchTabSegment<bool>>[
        _WorkbenchTabSegment<bool>(
          value: true,
          key: FilePreviewWorkbenchConstants.toggleRenderedKey,
          label: toggle.renderedLabel,
        ),
        _WorkbenchTabSegment<bool>(
          value: false,
          key: FilePreviewWorkbenchConstants.toggleSourceKey,
          label: FilePreviewWorkbenchConstants.sourceToggleLabel,
        ),
      ],
      selected: toggle.rendered,
      tabMinHeight: tabMinHeight,
      onSelected: toggle.onChanged,
    );
  }

  Widget _buildLivePreviewButton(
    ThemeData theme, {
    required double extent,
    required double iconSize,
  }) =>
      IconButton(
        key: FilePreviewWorkbenchConstants.livePreviewButtonKey,
        tooltip: FilePreviewWorkbenchConstants.livePreviewTooltip,
        style: _compactIconStyle(extent: extent),
        constraints: BoxConstraints.tightFor(width: extent, height: extent),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.globe,
          fallbackIcon: Icons.web_asset_rounded,
          size: iconSize,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        onPressed: onOpenLivePreview,
      );

  Widget _buildRunButton(
    ThemeData theme, {
    required double extent,
    required double iconSize,
  }) {
    if (isMobile || compactActions) {
      return IconButton(
        key: FilePreviewWorkbenchConstants.runScriptButtonKey,
        tooltip: FilePreviewWorkbenchConstants.runButtonLabel,
        style: _compactIconStyle(
          extent: extent,
          backgroundColor: theme.colorScheme.primary.withValues(
            alpha: FilePreviewWorkbenchConstants.runTonalAlpha,
          ),
        ),
        constraints: BoxConstraints.tightFor(width: extent, height: extent),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.playTriangle,
          fallbackIcon: Icons.play_arrow_rounded,
          size: iconSize,
          color: theme.colorScheme.primary,
          isHighlighted: true,
        ),
        onPressed: onRun,
      );
    }

    return FilledButton.tonalIcon(
      key: FilePreviewWorkbenchConstants.runScriptButtonKey,
      icon: Builder(
        builder: (BuildContext iconCtx) => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.playTriangle,
          fallbackIcon: Icons.play_arrow_rounded,
          size: iconSize,
          color: IconTheme.of(iconCtx).color ??
              theme.colorScheme.onSecondaryContainer,
        ),
      ),
      label: const Text(
        FilePreviewWorkbenchConstants.runButtonLabel,
        style: TextStyle(
          fontSize: FilePreviewWorkbenchConstants.runFontSize,
          fontWeight: FontWeight.w600,
        ),
      ),
      style: FilledButton.styleFrom(
        visualDensity: VisualDensity.standard,
        minimumSize: Size(0, extent),
        maximumSize: Size(double.infinity, extent),
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        side: BorderSide.none,
        padding: const EdgeInsets.symmetric(
          horizontal: FilePreviewWorkbenchConstants.runHorizontalPadding,
        ),
      ),
      onPressed: onRun,
    );
  }

  Widget _buildAttachButton(
    ThemeData theme, {
    required double extent,
    required double iconSize,
  }) =>
      IconButton(
        key: FilePreviewWorkbenchConstants.addToChatButtonKey,
        tooltip: FilePreviewWorkbenchConstants.addToChatLabel,
        style: _compactIconStyle(extent: extent),
        constraints: BoxConstraints.tightFor(width: extent, height: extent),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.newChat,
          fallbackIcon: Icons.chat_bubble_outline_rounded,
          size: iconSize,
          color: theme.colorScheme.onSurfaceVariant,
        ),
        onPressed: onAttachToChat,
      );

  Widget _buildMoreMenu(
    ThemeData theme, {
    required double extent,
    required bool isTouchSurface,
  }) {
    final Color mutedColor = theme.colorScheme.onSurfaceVariant;
    final double menuItemHeight = isTouchSurface
        ? _touchMoreMenuItemHeight
        : FilePreviewWorkbenchConstants.moreMenuItemHeight;
    return SizedBox(
      width: extent,
      height: extent,
      child: PopupMenuButton<WorkbenchMoreAction>(
        key: FilePreviewWorkbenchConstants.moreActionsButtonKey,
        tooltip: FilePreviewWorkbenchConstants.moreActionsTooltip,
        style: _compactIconStyle(extent: extent),
        iconSize: FilePreviewWorkbenchConstants.moreIconSize,
        color: theme.colorScheme.surfaceContainerHigh,
        elevation: _moreMenuElevation,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        icon: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.moreVertical,
          fallbackIcon: Icons.more_horiz_rounded,
          size: FilePreviewWorkbenchConstants.moreIconSize,
          color: mutedColor,
        ),
        padding: EdgeInsets.zero,
        onSelected: (WorkbenchMoreAction action) => moreActions[action]?.call(),
        itemBuilder: (BuildContext context) =>
            <PopupMenuEntry<WorkbenchMoreAction>>[
          for (final WorkbenchMoreAction action in WorkbenchMoreAction.values)
            if (moreActions.containsKey(action))
              PopupMenuItem<WorkbenchMoreAction>(
                key: action.key,
                value: action,
                enabled: moreActions[action] != null,
                height: menuItemHeight,
                child: Row(
                  children: <Widget>[
                    OnboardingSvgIcon(
                      glyph: action.glyph,
                      fallbackIcon: action.icon,
                      size: FilePreviewWorkbenchConstants.moreMenuIconSize,
                      color: mutedColor,
                    ),
                    const SizedBox(width: LayoutConstants.spacingCompact),
                    Flexible(
                      child: Text(
                        action.label,
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                        style: const TextStyle(
                          fontSize:
                              FilePreviewWorkbenchConstants.moreMenuFontSize,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
        ],
      ),
    );
  }
}
