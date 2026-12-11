part of 'desktop_inspector.dart';

/// Tab bar rendering and workbench collapse action for [DesktopInspector].
extension _DesktopInspectorTabBarExt on _DesktopInspectorState {
  Widget _buildWorkbenchTabBar(
    ThemeData theme,
    DesktopLayoutState layout,
    StudioState studio,
    ProjectState project,
  ) {
    final pinnedCount = project.activeProject?.pinnedDocs.length ?? 0;
    final int diffFilesCount = ref.watch(
      chatProvider.select(
        (s) => s.totalToolsCount == 0
            ? 0
            : FileChangeSet.fromConversation(s.messages).length,
      ),
    );

    return Container(
      height: 42.0,
      padding: const EdgeInsets.symmetric(horizontal: 2.0),
      color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.28),
      child: Row(
        children: <Widget>[
          Expanded(
            child: SingleChildScrollView(
              controller: _tabScrollController,
              scrollDirection: Axis.horizontal,
              child: Row(
                children: DesktopWorkbenchTab.values.map((tab) {
                  String? badge;
                  if (tab == DesktopWorkbenchTab.studio &&
                      studio.artifactCount > 0) {
                    badge = '${studio.artifactCount}';
                  } else if (tab == DesktopWorkbenchTab.files &&
                      pinnedCount > 0) {
                    badge = '$pinnedCount';
                  } else if (tab == DesktopWorkbenchTab.diffReview &&
                      diffFilesCount > 0) {
                    badge = '$diffFilesCount';
                  }
                  return _buildWorkbenchTabButton(
                    theme,
                    tab,
                    isSelected: layout.activeTab == tab,
                    showLabel: layout.isRightWide || layout.activeTab == tab,
                    badge: badge,
                  );
                }).toList(),
              ),
            ),
          ),
          if (widget.maxAllowedWidth >= LayoutConstants.phoneBreakpoint)
            IconButton(
              key: const Key('workbench_toggle_wide_button'),
              icon: Icon(
                layout.isRightWide
                    ? Icons.close_fullscreen_rounded
                    : Icons.open_in_full_rounded,
                size: 12.5,
                color: layout.isRightWide
                    ? ThemeConstants.primarySeedColor
                    : theme.colorScheme.onSurfaceVariant,
              ),
              tooltip: layout.isRightWide
                  ? 'Compact Workbench Width'
                  : 'Expand Workbench Split View',
              padding: EdgeInsets.zero,
              constraints: const BoxConstraints.tightFor(
                width: 20.0,
                height: 22.0,
              ),
              style: IconButton.styleFrom(
                minimumSize: const Size(20.0, 22.0),
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                padding: EdgeInsets.zero,
              ),
              onPressed: () => ref
                  .read(desktopLayoutProvider.notifier)
                  .toggleRightWide(widget.maxAllowedWidth),
            ),
          IconButton(
            icon: const Icon(Icons.chevron_right_rounded, size: 15.0),
            tooltip:
                'Collapse Workbench (${PlatformUtils.formatShortcut('J')})',
            padding: EdgeInsets.zero,
            constraints: const BoxConstraints.tightFor(
              width: 18.0,
              height: 22.0,
            ),
            style: IconButton.styleFrom(
              minimumSize: const Size(18.0, 22.0),
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              padding: EdgeInsets.zero,
            ),
            onPressed: () {
              ref
                  .read(chatScreenPanelsProvider.notifier)
                  .setRightInspectorExplicitlyOpened(false);
              ref.read(desktopLayoutProvider.notifier).collapseRight();
            },
          ),
        ],
      ),
    );
  }

  Widget _buildWorkbenchTabGlyph(
    ThemeData theme,
    DesktopWorkbenchTab tab, {
    required bool isSelected,
  }) {
    final Color iconColor = isSelected
        ? ThemeConstants.primarySeedColor
        : theme.colorScheme.onSurfaceVariant;
    final IconData fallback = isSelected ? tab.activeIcon : tab.icon;
    return switch (tab) {
      DesktopWorkbenchTab.studio => FlmNavIcon(
          glyph: FlmNavGlyph.studio,
          fallbackIcon: fallback,
          isSelected: isSelected,
          size: 13.5,
        ),
      DesktopWorkbenchTab.files => FlmNavIcon(
          glyph: FlmNavGlyph.files,
          fallbackIcon: fallback,
          isSelected: isSelected,
          size: 13.5,
        ),
      DesktopWorkbenchTab.swarm => FlmNavIcon(
          glyph: FlmNavGlyph.agents,
          fallbackIcon: fallback,
          isSelected: isSelected,
          size: 13.5,
        ),
      DesktopWorkbenchTab.diffReview => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.editPen,
          fallbackIcon: fallback,
          size: 13.0,
          color: iconColor,
          isHighlighted: isSelected,
        ),
      DesktopWorkbenchTab.timeline => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.clockHistory,
          fallbackIcon: fallback,
          size: 13.0,
          color: iconColor,
          isHighlighted: isSelected,
        ),
      DesktopWorkbenchTab.telemetry => OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.gpuSilicon,
          fallbackIcon: fallback,
          size: 13.0,
          color: iconColor,
          isHighlighted: isSelected,
        ),
    };
  }

  Widget _buildWorkbenchTabButton(
    ThemeData theme,
    DesktopWorkbenchTab tab, {
    required bool isSelected,
    required bool showLabel,
    required String? badge,
  }) {
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 1.5),
      child: Semantics(
        button: true,
        selected: isSelected,
        label: tab.label,
        child: Tooltip(
          message: tab.tooltip,
          child: InkWell(
            key: Key('workbench_tab_${tab.name}'),
            onTap: () =>
                ref.read(desktopLayoutProvider.notifier).selectTab(tab),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            child: Container(
              padding: EdgeInsets.symmetric(
                horizontal: showLabel ? 7.5 : 6.0,
                vertical: 4.5,
              ),
              decoration: BoxDecoration(
                color: isSelected
                    ? ThemeConstants.primarySeedColor.withValues(alpha: 0.16)
                    : Colors.transparent,
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  _buildWorkbenchTabGlyph(theme, tab, isSelected: isSelected),
                  if (showLabel) ...<Widget>[
                    const SizedBox(width: 4.0),
                    Text(
                      tab.label,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontSize: 11.0,
                        fontWeight:
                            isSelected ? FontWeight.w700 : FontWeight.w500,
                        color: isSelected
                            ? ThemeConstants.primarySeedColor
                            : theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ],
                  if (badge != null) ...<Widget>[
                    const SizedBox(width: 3.0),
                    Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 4.0,
                        vertical: 0.5,
                      ),
                      decoration: BoxDecoration(
                        color: isSelected
                            ? ThemeConstants.primarySeedColor
                            : theme.colorScheme.surfaceContainerHighest,
                        borderRadius: BorderRadius.circular(
                          LayoutConstants.radiusPill,
                        ),
                      ),
                      child: Text(
                        badge,
                        style: TextStyle(
                          fontSize: 10.0,
                          fontWeight: FontWeight.bold,
                          color: isSelected
                              ? Colors.white
                              : theme.colorScheme.onSurfaceVariant,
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
          ),
        ),
      ),
    );
  }
}
