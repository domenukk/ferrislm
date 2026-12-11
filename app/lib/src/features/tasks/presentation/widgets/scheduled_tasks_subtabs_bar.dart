import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/scheduled_tasks_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../scheduled_task_types.dart';

/// Navigation subtabs bar for switching between Overview (Tasks), Terminal (REPL), and Live Activity.
class ScheduledTasksSubTabsBar extends StatelessWidget {
  final AgentsWorkbenchSubTab selectedSubTab;
  final ValueChanged<AgentsWorkbenchSubTab> onTabSelected;
  final bool compact;
  final bool useShortLabels;

  const ScheduledTasksSubTabsBar({
    super.key,
    required this.selectedSubTab,
    required this.onTabSelected,
    this.compact = false,
    this.useShortLabels = false,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    if (compact) {
      return Row(
        children: <Widget>[
          for (int i = 0;
              i < AgentsWorkbenchSubTab.values.length;
              i++) ...<Widget>[
            if (i > 0) const SizedBox(width: 6.0),
            Expanded(
              child: _buildSubTabItem(
                theme,
                tab: AgentsWorkbenchSubTab.values[i],
                isSelected: selectedSubTab == AgentsWorkbenchSubTab.values[i],
                useShortLabel: true,
                compactPadding: true,
              ),
            ),
          ],
        ],
      );
    }
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          for (final tab in AgentsWorkbenchSubTab.values)
            Padding(
              padding: const EdgeInsets.only(right: 6.0),
              child: _buildSubTabItem(
                theme,
                tab: tab,
                isSelected: selectedSubTab == tab,
                useShortLabel: useShortLabels,
                compactPadding: false,
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildSubTabItem(
    ThemeData theme, {
    required AgentsWorkbenchSubTab tab,
    required bool isSelected,
    required bool useShortLabel,
    required bool compactPadding,
  }) {
    final Color activeAccent = ThemeConstants.primarySeedColor;
    final Color inactiveColor = theme.colorScheme.onSurfaceVariant;
    return InkWell(
      key: Key(ScheduledTasksConstants.subtabKey(tab.name)),
      borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      onTap: () => onTabSelected(tab),
      child: Container(
        padding: EdgeInsets.symmetric(
          horizontal: compactPadding ? 6.0 : 9.0,
          vertical: compactPadding ? 6.0 : 5.0,
        ),
        decoration: BoxDecoration(
          color: isSelected
              ? activeAccent.withValues(
                  alpha: ScheduledTasksConstants.subtabSelectedFillAlpha,
                )
              : Colors.transparent,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
        child: Row(
          mainAxisSize: compactPadding ? MainAxisSize.max : MainAxisSize.min,
          mainAxisAlignment: MainAxisAlignment.center,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: switch (tab) {
                AgentsWorkbenchSubTab.overview => OnboardingSvgGlyph.taskList,
                AgentsWorkbenchSubTab.terminal => OnboardingSvgGlyph.terminal,
                AgentsWorkbenchSubTab.activity => OnboardingSvgGlyph.compass,
              },
              fallbackIcon: tab.icon,
              size: ScheduledTasksConstants.subtabIconSize,
              color: isSelected ? activeAccent : inactiveColor,
              isHighlighted: isSelected,
            ),
            SizedBox(width: compactPadding ? 4.0 : 5.0),
            Flexible(
              child: Text(
                useShortLabel ? tab.shortLabel : tab.label,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: ScheduledTasksConstants.subtabFontSize,
                  fontWeight: isSelected ? FontWeight.w700 : FontWeight.w500,
                  color: isSelected ? activeAccent : inactiveColor,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
