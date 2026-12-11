import 'package:flutter/foundation.dart';

import 'layout_constants.dart';

/// Centralized semantic constants, static keys, and display strings for [AppearanceSettingsPage].
@immutable
abstract final class AppearanceSettingsConstants {
  // Static Keys
  static const String workspaceLayoutCardKey =
      'appearance_workspace_layout_card';
  static const String leftSidebarSwitchKey = 'appearance_left_sidebar_switch';
  static const String rightWorkbenchSwitchKey =
      'appearance_right_workbench_switch';
  static const String focusModeSwitchKey = 'appearance_focus_mode_switch';
  static const String workbenchTabChipPrefix = 'appearance_workbench_tab_';

  static String workbenchTabChipKey(String tabName) =>
      '$workbenchTabChipPrefix$tabName';

  // Headings, Titles and Subtitles
  static const String workspaceLayoutTitle = 'Desktop Workspace & Panel Layout';
  static const String workspaceLayoutSubtitle =
      'Configure sidebars, Zen Focus Mode, and default active inspector panel.';
  static const String leftSidebarTitle = 'Left Conversation Rail';
  static String leftSidebarSubtitle(String shortcut) =>
      'Show conversation history & search sidebar ($shortcut)';
  static const String rightWorkbenchTitle = 'Right Desktop Workbench';
  static String rightWorkbenchSubtitle(String shortcut) =>
      'Show Studio, Files, Diffs, Timeline, Agents & Telemetry panel ($shortcut)';
  static const String focusModeTitle = 'Zen Focus Mode';
  static const String focusModeSubtitle =
      'Collapse both left and right sidebars for distraction-free chat';
  static const String activeWorkbenchPanelHeading =
      'Active Right Workbench Panel';
  static String tabTooltip(String label, String shortcut) =>
      '$label ($shortcut)';

  // Dimensions & Spacing
  static const double workspaceHeaderIconSize = LayoutConstants.iconSizeMedium;
  static const double tabChipIconSize = 15.0;
  static const double tabChipSpacing = LayoutConstants.spacingSmall;
}
