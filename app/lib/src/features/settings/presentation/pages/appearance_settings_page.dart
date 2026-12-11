import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/appearance_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/utils/platform_utils.dart';
import '../../../layout/providers/desktop_layout_provider.dart';
import '../theme_selector.dart';
import '../widgets/keybindings_settings_card.dart';
import '../widgets/notification_preferences_card.dart';
import '../widgets/settings_page_list.dart';

/// Settings › Appearance — theme choice, notification preferences, keybindings, and desktop workspace layout controls.
class AppearanceSettingsPage extends ConsumerWidget {
  const AppearanceSettingsPage({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final bool isDesktop =
        MediaQuery.sizeOf(context).width >= LayoutConstants.desktopBreakpoint;

    return SettingsPageList(
      children: <Widget>[
        const ThemeSelector(),
        const NotificationPreferencesCard(),
        const KeybindingsSettingsCard(),
        if (isDesktop) _buildWorkspaceLayoutCard(context, ref),
      ],
    );
  }

  Widget _buildWorkspaceLayoutCard(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final DesktopLayoutState layout = ref.watch(desktopLayoutProvider);
    final DesktopLayoutNotifier layoutNotifier =
        ref.read(desktopLayoutProvider.notifier);

    return Card(
      key: const Key(AppearanceSettingsConstants.workspaceLayoutCardKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              children: <Widget>[
                Icon(
                  Icons.space_dashboard_outlined,
                  size: AppearanceSettingsConstants.workspaceHeaderIconSize,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    AppearanceSettingsConstants.workspaceLayoutTitle,
                    style: theme.textTheme.titleMedium?.copyWith(
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              AppearanceSettingsConstants.workspaceLayoutSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildWorkspaceLayoutToggles(layout, layoutNotifier),
            const Divider(height: LayoutConstants.spacingLarge),
            Text(
              AppearanceSettingsConstants.activeWorkbenchPanelHeading,
              style: theme.textTheme.labelMedium?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildWorkbenchTabChips(
              theme,
              layout.activeTab,
              layoutNotifier.selectTab,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildWorkspaceLayoutToggles(
    DesktopLayoutState layout,
    DesktopLayoutNotifier layoutNotifier,
  ) {
    return Column(
      children: <Widget>[
        SwitchListTile(
          key: const Key(AppearanceSettingsConstants.leftSidebarSwitchKey),
          contentPadding: EdgeInsets.zero,
          title: const Text(AppearanceSettingsConstants.leftSidebarTitle),
          subtitle: Text(
            AppearanceSettingsConstants.leftSidebarSubtitle(
              PlatformUtils.formatShortcut('B'),
            ),
          ),
          value: !layout.isLeftCollapsed,
          onChanged: (_) => layoutNotifier.toggleLeft(),
        ),
        SwitchListTile(
          key: const Key(AppearanceSettingsConstants.rightWorkbenchSwitchKey),
          contentPadding: EdgeInsets.zero,
          title: const Text(AppearanceSettingsConstants.rightWorkbenchTitle),
          subtitle: Text(
            AppearanceSettingsConstants.rightWorkbenchSubtitle(
              PlatformUtils.formatShortcut('J'),
            ),
          ),
          value: !layout.isRightCollapsed,
          onChanged: (_) => layoutNotifier.toggleRight(),
        ),
        SwitchListTile(
          key: const Key(AppearanceSettingsConstants.focusModeSwitchKey),
          contentPadding: EdgeInsets.zero,
          title: const Text(AppearanceSettingsConstants.focusModeTitle),
          subtitle: const Text(AppearanceSettingsConstants.focusModeSubtitle),
          value: layout.isFocusMode,
          onChanged: (_) => layoutNotifier.toggleFocusMode(),
        ),
      ],
    );
  }

  Widget _buildWorkbenchTabChips(
    ThemeData theme,
    DesktopWorkbenchTab activeTab,
    ValueChanged<DesktopWorkbenchTab> onSelectTab,
  ) {
    return Wrap(
      spacing: AppearanceSettingsConstants.tabChipSpacing,
      runSpacing: AppearanceSettingsConstants.tabChipSpacing,
      children: DesktopWorkbenchTab.values.map((DesktopWorkbenchTab tab) {
        final bool isSelected = activeTab == tab;
        return ChoiceChip(
          key: Key(
            AppearanceSettingsConstants.workbenchTabChipKey(tab.name),
          ),
          tooltip: AppearanceSettingsConstants.tabTooltip(
            tab.label,
            tab.shortcutLabel,
          ),
          avatar: Icon(
            isSelected ? tab.activeIcon : tab.icon,
            size: AppearanceSettingsConstants.tabChipIconSize,
            color: isSelected
                ? theme.colorScheme.primary
                : theme.colorScheme.onSurfaceVariant,
          ),
          label: Text(tab.label),
          selected: isSelected,
          onSelected: (_) => onSelectTab(tab),
        );
      }).toList(),
    );
  }
}
