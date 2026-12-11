/// UI geometry, breakpoint, and layout dimension constants.
abstract final class LayoutConstants {
  /// Responsive breakpoint width for compact phone displays.
  static const double phoneBreakpoint = 600.0;

  /// Responsive breakpoint width for tablet/foldable dual-pane displays.
  static const double tabletBreakpoint = 1024.0;

  /// Responsive breakpoint width for desktop multi-pane workbench.
  static const double desktopBreakpoint = 1024.0;

  /// Minimum inner container width to enable dual-pane Settings on unfolded foldables
  /// (e.g. iPhone Duo portrait `626 pt` minus `57 pt` navigation rail = `569 pt`).
  static const double foldableTwoPaneMinWidth = 520.0;

  /// Minimum usable width for each pane when snapping a split to a vertical hinge/crease.
  static const double foldableMinPaneWidth = 220.0;

  /// Minimum centered clearance band (`16 dp`) around an active bent crease (e.g. a 0-px
  /// Android `DisplayFeatureType.fold` in `postureHalfOpened` book or tabletop mode).
  static const double foldableActiveCreaseMinGap = 16.0;

  /// Minimum usable height for the upper screen in foldable tabletop/flex posture.
  static const double foldableTabletopMinTopHeight = 140.0;

  /// Minimum usable height for the lower control deck in foldable tabletop/flex posture.
  static const double foldableTabletopMinBottomHeight = 120.0;

  /// Responsive threshold for stacking composer context budget bar and status pills.
  static const double composerToolbarBreakpoint = 720.0;

  /// Minimum accessible touch target dimension (WCAG 2.1 AAA / Material 3 standard).
  static const double minTouchTargetSize = 48.0;

  /// Minimum accessible button touch target height (48.0 dp).
  static const double buttonHeightTouch = 48.0;

  /// Compact icon size.
  static const double iconSizeSmall = 16.0;

  /// Intermediate icon size between small and medium (18.0 dp).
  static const double iconSizeSmallMedium = 18.0;

  /// Standard icon size.
  static const double iconSizeMedium = 20.0;

  /// Large icon size.
  static const double iconSizeLarge = 24.0;

  /// Extra large icon size for empty states and banners.
  static const double iconSizeXLarge = 48.0;

  /// Micro spacing unit (2.0 dp).
  static const double spacingMicro = 2.0;

  /// Tiny spacing unit (4.0 dp).
  static const double spacingTiny = 4.0;

  /// Fine spacing unit (6.0 dp).
  static const double spacingFine = 6.0;

  /// Extra small spacing unit (6.0 dp).
  static const double spacingExtraSmall = 6.0;

  /// Small spacing unit (8.0 dp).
  static const double spacingSmall = 8.0;

  /// Compact spacing unit (10.0 dp).
  static const double spacingCompact = 10.0;

  /// Standard medium spacing unit (12.0 dp).
  static const double spacingMedium = 12.0;

  /// Large spacing unit (16.0 dp).
  static const double spacingLarge = 16.0;

  /// Extra large spacing unit (24.0 dp).
  static const double spacingXLarge = 24.0;

  /// Double extra large spacing unit (32.0 dp).
  static const double spacingXXLarge = 32.0;

  /// Extra small corner radius for badges and inner chips (4.0 dp).
  static const double radiusTiny = 4.0;

  /// Card and bubble small corner radius (6.0 dp).
  static const double radiusSmall = 6.0;

  /// Standard corner radius (12.0 dp).
  static const double radiusMedium = 12.0;

  /// Card and modal large corner radius (16.0 dp).
  static const double radiusLarge = 16.0;

  /// Capsule corner radius (28.0 dp).
  static const double radiusCapsule = 28.0;

  /// Fully rounded pill corner radius.
  static const double radiusPill = 999.0;

  /// Alias for fully rounded corner radius.
  static const double radiusRound = 999.0;

  /// Standard width for navigation rail drawer in expanded mode.
  static const double railExpandedWidth = 280.0;

  /// Width of the category pane in the two-pane Settings shell (>= desktop breakpoint).
  static const double settingsCategoryPaneWidth = 284.0;

  /// Compact width of the category pane in two-column tablet/compact layouts (600-1024 dp).
  static const double settingsCategoryPaneCompactWidth = 200.0;

  /// Compact action button height for two-column left button panels.
  static const double compactButtonRowHeight = 36.0;

  /// Standard width for conversation rail drawer in tablet two-column layout.
  static const double railTabletWidth = 200.0;

  /// Compact width for primary navigation rail icon bar.
  static const double railCompactNavWidth = 56.0;

  /// Minimum width for resizable navigation rail drawer.
  static const double railMinWidth = 200.0;

  /// Maximum width for resizable navigation rail drawer.
  static const double railMaxWidth = 440.0;

  /// Collapsed navigation rail width.
  static const double railCollapsedWidth = 56.0;

  /// Standard width for tablet slide-over studio drawer.
  static const double tabletStudioDrawerWidth = 360.0;

  /// Drag threshold below which the left navigation rail snaps closed (collapsed).
  static const double railCollapseThreshold = 140.0;

  /// Third-pane inspector panel default width on desktop.
  static const double inspectorPanelWidth = 360.0;

  /// Minimum width for resizable inspector panel.
  static const double inspectorPanelMinWidth = 240.0;

  /// Drag threshold below which the right inspector panel snaps closed (collapsed).
  static const double inspectorCollapseThreshold = 160.0;

  /// Maximum width for resizable inspector panel (allows full file-tree + editor split alongside chat).
  static const double inspectorPanelMaxWidth = 840.0;

  /// Preferred expanded width when clicking the 1-click Wide Workbench toggle.
  static const double inspectorPanelWideWidth = 720.0;

  /// Default height of the dockable desktop bottom shell panel.
  static const double shellPanelDefaultHeight = 320.0;

  /// Minimum height of the dockable desktop bottom shell panel before snapping.
  static const double shellPanelMinHeight = 150.0;

  /// Maximum height of the dockable desktop bottom shell panel.
  static const double shellPanelMaxHeight = 960.0;

  /// Maximum fraction of workspace height a split (non-maximized) shell panel occupies.
  static const double shellPanelMaxViewportRatio = 0.82;

  /// Height of the desktop bottom shell drag-splitter header bar.
  static const double shellPanelSplitterHeight = 26.0;

  /// Drag handle hit target width for resizable dividers.
  static const double resizeHandleHitWidth = 8.0;

  /// Default visual divider width.
  static const double resizeDividerWidth = 1.0;

  /// Active visual divider width when hovered or dragged.
  static const double resizeDividerActiveWidth = 2.0;

  /// Minimum desktop center pane width to prevent content squeezing.
  static const double minDesktopCenterWidth = 400.0;

  /// Maximum visible text lines for composer before scrolling.
  static const int composerMaxLines = 8;

  /// Minimum composer text lines.
  static const int composerMinLines = 1;

  /// Maximum message bubble width constraint ratio against viewport.
  static const double messageBubbleMaxWidthRatio = 0.85;

  /// Maximum message bubble width constraint ratio against viewport on mobile.
  static const double messageBubbleMobileMaxWidthRatio = 0.94;

  /// Horizontal padding for message bubble on compact mobile screens.
  static const double messageBubbleMobilePaddingHorizontal = 11.0;

  /// Mini icon size for inline badge actions.
  static const double iconSizeMini = 14.0;

  /// Gap between icon and label in inline badge actions.
  static const double badgeActionGap = 3.0;

  /// Font size for inline badge actions and expand pill.
  static const double fontSizeBadgeAction = 10.5;

  /// Compact caption font size for fullscreen header subtitle.
  static const double fontSizeCaption = 11.0;

  /// Body small / secondary label font size (12.0 dp).
  static const double fontSizeBodySmall = 12.0;

  /// Micro font size for compact badges, pills, and timing metrics (10.0 dp).
  static const double fontSizeMicro = 10.0;

  /// Monospace code font size for raw markdown viewer.
  static const double fontSizeMonospaceBody = 13.0;

  /// Monospace line height for raw markdown viewer.
  static const double monospaceLineHeight = 1.45;

  /// Context budget bar height.
  static const double contextBudgetBarHeight = 4.0;

  /// Studio mobile bottom sheet Peek snap ratio (45%).
  static const double studioPeekSnapRatio = 0.45;

  /// Studio mobile bottom sheet Expanded snap ratio (92%).
  static const double studioExpandedSnapRatio = 0.92;

  /// Studio mobile bottom sheet Full-Screen snap ratio (100%).
  static const double studioFullScreenSnapRatio = 1.0;

  /// Minimum height for floating Studio Pill bar above composer.
  static const double studioPillBarHeight = 44.0;

  /// Threshold above which consecutive tool executions collapse into a group card.
  static const int collapseToolStepsThreshold = 3;

  /// Maximum line count before a tool output block collapses by default.
  static const int toolResultMaxLinesThreshold = 10;

  /// Maximum character count before a tool output block collapses by default.
  static const int toolResultMaxCharsThreshold = 500;

  /// Maximum vertical height (in dp) for a collapsed tool output block.
  static const double toolResultCollapsedMaxHeight = 160.0;

  /// Cache extent (in dp) for the virtualized conversation message list.
  static const double messageListCacheExtent = 2000.0;

  /// Minimum message count (2+ turns) before auto-scrolling past the first prompt.
  static const int multiTurnAutoScrollMinMessages = 3;

  /// Gutter width for line numbers in CodeFilePreviewCard and DiffViewerCard.
  static const double codeLineNumberGutterWidth = 44.0;

  /// Maximum preview height for inline code and diff cards.
  static const double codeCardMaxHeight = 320.0;

  /// Percentage multiplier (100.0) for telemetry formatting.
  static const double percentageScale = 100.0;

  /// Height factor for the modal Background Activity bottom sheet.
  static const double activitySheetHeightFactor = 0.72;

  /// Compact vertical padding for the active Swarm / Background Activity header bar.
  static const double swarmCompactBarVerticalPadding = 4.0;

  /// Compact horizontal padding for the active Swarm / Background Activity header bar.
  static const double swarmCompactBarHorizontalPadding = 10.0;

  /// Tight pre-accept touch slop (in dp) for the trajectory [SelectionArea] so
  /// any finger movement (> 2dp) immediately rejects long-press text selection
  /// in the GestureArena instead of competing with vertical scrolling.
  static const double selectionAreaStationaryTouchSlop = 2.0;

  /// Responsive touch slop (in dp) for the trajectory [ListView] inside
  /// [SelectionArea] so vertical scroll drags win the GestureArena cleanly.
  static const double messageListScrollTouchSlop = 8.0;

  /// Vertical pointer travel (in dp) that immediately clears any active or
  /// in-progress text selection when the user scrolls the trajectory.
  static const double selectionCancelVerticalDragPx = 10.0;

  /// Brand icon size (in dp) on the initial startup loading screen.
  static const double startupBrandIconSize = 72.0;

  /// Maximum width (in dp) for the centered startup status card.
  static const double startupCardMaxWidth = 360.0;

  /// Height (in dp) of the linear startup progress bar.
  static const double startupProgressBarHeight = 4.0;

  /// Breakpoint threshold below which banners and action strips stack vertically.
  static const double bannerStackBreakpoint = 360.0;

  /// Drag handle pill width (36.0 dp) for bottom sheets.
  static const double bottomSheetHandleWidth = 36.0;

  /// Drag handle pill height (4.0 dp) for bottom sheets.
  static const double bottomSheetHandleHeight = 4.0;

  /// Subtle hairline border width (0.8 dp).
  static const double borderWidthSubtle = 0.8;

  /// Line number column width in diff viewer (34.0 dp).
  static const double diffLineNumberWidth = 34.0;

  /// Minimum height per diff line (24.0 dp).
  static const double diffMinLineHeight = 24.0;

  /// Compact monospace font size for code and diff lines (11.5 dp).
  static const double fontSizeMonospaceSmall = 11.5;

  /// Default maximum width for modal dialog content (480.0 dp).
  static const double dialogDefaultMaxWidth = 480.0;

  /// Wide horizontal inset padding for alert dialogs on tablet/desktop (40.0 dp).
  static const double dialogInsetPaddingWide = 40.0;

  /// Intermediate spacing unit (5.0 dp).
  static const double spacingIntermediate = 5.0;

  /// Icon size for reasoning header thought icon (14.5 dp).
  static const double reasoningIconSize = 14.5;

  /// Spinner indicator size for active reasoning generation (11.0 dp).
  static const double reasoningSpinnerSize = 11.0;

  /// Stroke width for active reasoning progress spinner (1.5 dp).
  static const double reasoningSpinnerStrokeWidth = 1.5;

  /// Compact icon button minimum touch target dimension (22.0 dp).
  static const double minIconTouchTargetCompact = 22.0;

  /// Bottom clearance padding for EmptyChatView to avoid composer occlusion (132.0 dp).
  static const double emptyChatBottomSpacing = 132.0;

  /// Maximum width constraint for model fitness badge chips (296.0 dp).
  static const double fitnessChipMaxWidth = 296.0;

  /// Default stroke width for compact circular progress indicators (2.0 dp).
  static const double progressIndicatorStrokeWidth = 2.0;

  /// Height of the horizontal toolbar pills container (30.0 dp).
  static const double toolbarPillHeight = 30.0;

  /// Height of the compact prompt history toolbar pill (28.0 dp).
  static const double toolbarPillCompactHeight = 28.0;

  /// Extra small icon dimension for compact toolbar indicators (13.0 dp).
  static const double iconSizeMiniExtra = 13.0;

  /// Intermediate mini icon dimension for prompt history icons (13.5 dp).
  static const double iconSizeMiniIntermediate = 13.5;

  /// Standard mini icon dimension for toolbar navigation arrows (15.0 dp).
  static const double iconSizeMiniStandard = 15.0;

  /// Maximum viewport height fraction for modal bottom sheets (0.85).
  static const double modalSheetMaxHeightFraction = 0.85;

  /// Width breakpoint below which QueueBottomSheet compacts item layout (500.0 dp).
  static const double queueCompactBreakpoint = 500.0;

  /// Dimension for compact icon buttons inside sheets and dialogs (32.0 dp).
  static const double iconButtonSmallDimension = 32.0;

  /// Horizontal padding for compact text buttons inside sheet headers (6.0 dp).
  static const double iconButtonSmallPadding = 6.0;

  /// Maximum vertical height of the docked ComposerActionDeck on desktop (330.0 dp).
  static const double actionDeckMaxHeight = 330.0;

  /// Maximum vertical height of the docked ComposerActionDeck on compact mobile (370.0 dp).
  static const double actionDeckCompactMaxHeight = 370.0;

  /// Width breakpoint below which ComposerActionDeck compacts pager controls (420.0 dp).
  static const double actionDeckPagerBreakpoint = 420.0;

  /// Dimension for compact icon buttons inside ActionDeck pager (28.0 dp).
  static const double iconButtonCompactDimension = 28.0;

  /// Maximum vertical height for @ mention autocomplete popups (280.0 dp).
  static const double atMentionPopupMaxHeight = 280.0;

  /// Width breakpoint below which ConfigApprovalCard stacks key and provenance (460.0 dp).
  static const double configHeaderBreakpoint = 460.0;

  /// Width breakpoint below which ConfigApprovalCard stacks before/after diff values (380.0 dp).
  static const double configDiffBreakpoint = 380.0;

  /// Width breakpoint below which ApprovalBar stacks title and provenance (460.0 dp).
  static const double approvalNarrowBreakpoint = 460.0;

  /// Extra small icon size for compact status badges (12.0 dp).
  static const double iconSizeTiny = 12.0;

  /// Horizontal padding for compact metadata badges (7.0 dp).
  static const double metaBadgeHorizontalPadding = 7.0;

  /// Vertical padding for compact metadata badges (2.0 dp).
  static const double metaBadgeVerticalPadding = 2.0;

  /// Horizontal padding for compact button styles (10.0 dp).
  static const double buttonPaddingCompactHorizontal = 10.0;

  /// Vertical padding for compact button styles (4.0 dp).
  static const double buttonPaddingCompactVertical = 4.0;

  /// Stroke width for small circular progress indicators (2.5 dp).
  static const double progressIndicatorSmallStrokeWidth = 2.5;

  /// Minimum height for linear progress indicator bars (6.0 dp).
  static const double linearProgressBarHeight = 6.0;

  /// Width breakpoint below which ModelCard compacts header chips and action buttons (460.0 dp).
  static const double modelCardCompactBreakpoint = 460.0;

  /// Compact app bar height for secondary modal sheets (44.0 dp).
  static const double appBarCompactHeight = 44.0;

  /// Maximum dialog width for Hugging Face mirror configuration modal (520.0 dp).
  static const double hfMirrorDialogMaxWidth = 520.0;

  /// Default dialog width for Trace Export JSON preview modal (600.0 dp).
  static const double traceExportDialogWidth = 600.0;

  /// Default dialog height for Trace Export JSON preview modal (400.0 dp).
  static const double traceExportDialogHeight = 400.0;

  /// Compact dialog height for Trace Export JSON preview modal on phone viewports (340.0 dp).
  static const double traceExportDialogCompactHeight = 340.0;

  /// Width breakpoint below which BlockedMetricCard switches to vertical layout (420.0 dp).
  static const double blockedMetricCardBreakpoint = 420.0;

  /// Width breakpoint below which StorageRetentionCard switches to compact layout (480.0 dp).
  static const double storageRetentionBreakpoint = 480.0;

  /// Width breakpoint below which SkillsConfigCard stacks url and slug form controls (500.0 dp).
  static const double skillsFormBreakpoint = 500.0;

  /// Width breakpoint below which SkillsConfigCard stacks install button vertically (340.0 dp).
  static const double skillsFormNarrowBreakpoint = 340.0;

  /// Width breakpoint below which WebSandboxConfigCard compacts dropdown and inputs (500.0 dp).
  static const double webSandboxBreakpoint = 500.0;

  /// Fraction of the WebSandboxConfigCard row width granted to the trailing
  /// backend-mode dropdown in wide layouts, leaving room for title/subtitle.
  static const double webSandboxTrailingDropdownWidthFraction = 0.45;

  /// Upper bound (in dp) for the trailing backend-mode dropdown on wide layouts.
  static const double webSandboxTrailingDropdownMaxWidth = 320.0;

  /// Width breakpoint below which HeartbeatConfigCard compacts checklist/quiet-hours and run-now button (440.0 dp).
  static const double heartbeatBreakpoint = 440.0;

  /// Width breakpoint below which SchedulingConfigCard compacts concurrency segments (520.0 dp).
  static const double schedulingBreakpoint = 520.0;

  /// Width breakpoint below which ChannelsAndWebhooksCard switches to compact channel rows (520.0 dp).
  static const double channelsCompactBreakpoint = 520.0;

  /// Width breakpoint below which ChannelsAndWebhooksCard switches to compact webhook inputs (560.0 dp).
  static const double webhooksCompactBreakpoint = 560.0;

  /// Width breakpoint below which ChannelsAndWebhooksCard stacks webhook inputs vertically (360.0 dp).
  static const double webhooksNarrowBreakpoint = 360.0;

  /// Fixed width for webhook conversation ID input in desktop layout (130.0 dp).
  static const double webhookConvFieldWidth = 130.0;

  /// Width breakpoint below which MemoryVaultCard switches to vertical layout (480.0 dp).
  static const double memoryVaultBreakpoint = 480.0;

  /// Width breakpoint below which MemoryVaultCard stacks new-topic form inputs vertically (340.0 dp).
  static const double memoryVaultNarrowBreakpoint = 340.0;

  /// Fixed width for topic slug key field in MemoryVaultCard desktop layout (140.0 dp).
  static const double memoryVaultKeyFieldWidth = 140.0;

  /// Width breakpoint below which NotificationPreferencesCard wraps header and reset button (440.0 dp).
  static const double notificationPreferencesBreakpoint = 440.0;

  /// Width breakpoint below which KeybindingsSettingsCard wraps header and reset button (440.0 dp).
  static const double keybindingsCardBreakpoint = 440.0;

  /// Fixed width for leader key text field in KeybindingsSettingsCard (140.0 dp).
  static const double keybindingsLeaderFieldWidth = 140.0;

  /// Fixed width for shortcut key chord column in KeybindingsSettingsCard reference table (120.0 dp).
  static const double keybindingsShortcutChordWidth = 120.0;

  /// Font size for monospace leader key and shortcut chords (12.5 dp).
  static const double fontSizeMonospaceKeybinding = 12.5;

  /// Vertical padding for HubConfigCard token status badge (3.0 dp).
  static const double hubTokenBadgeVerticalPadding = 3.0;

  /// Vertical padding for editor shortcut reference table rows (3.0 dp).
  static const double shortcutRowVerticalPadding = 3.0;

  /// Width breakpoint below which EngineMoeConfigCard uses compact segmented button labels (520.0 dp).
  static const double engineMoeCompactWidthBreakpoint = 520.0;

  /// Width breakpoint below which SpeculativeDecodingCard uses compact mode segmented buttons (460.0 dp).
  static const double speculativeCompactWidthBreakpoint = 460.0;

  /// Width breakpoint below which AdaptersAndPlacementCard uses compact labels (380.0 dp).
  static const double adaptersCompactWidthBreakpoint = 380.0;

  /// Width breakpoint below which AdaptersAndPlacementCard hides segmented button icons (420.0 dp).
  static const double adaptersSplitModeCompactBreakpoint = 420.0;

  /// Width breakpoint below which GenerationSamplingCard uses compact header reset and segmented button styling (520.0 dp).
  static const double samplingCompactWidthBreakpoint = 520.0;

  /// Icon size for reset defaults button in GenerationSamplingCard (18.0 dp).
  static const double samplingResetIconSize = 18.0;

  /// Snap grid multiplier for temperature and top-p sampling sliders (20.0).
  static const double samplingSnapGridMultiplier = 20.0;

  /// Width breakpoint below which AgentLoopTunablesCard uses compact headers and titles (460.0 dp).
  static const double agentTunablesCompactWidthBreakpoint = 460.0;

  /// Width breakpoint below which WorkspaceInstructionsAndHooksCard stacks file path and scope chip vertically (360.0 dp).
  static const double workspaceInstructionsNarrowBreakpoint = 360.0;

  /// Width breakpoint below which WorkspaceInstructionsAndHooksCard stacks the section header and Add Hook button (380.0 dp).
  static const double workspaceHooksCompactBreakpoint = 380.0;

  /// Width breakpoint below which lifecycle hook list tiles stack event chips and command text vertically (440.0 dp).
  static const double workspaceHookItemCompactBreakpoint = 440.0;

  /// Dialog content width for Add Lifecycle Hook dialog (480.0 dp).
  static const double workspaceAddHookDialogWidth = 480.0;

  /// Width breakpoint below which Add Workspace Directory button shows compact label in PermissionsOnboardingPanel (360.0 dp).
  static const double permissionsAddDirCompactBreakpoint = 360.0;

  /// Width breakpoint below which Permission Class Defaults and Per-Tool Overrides stack text and segmented buttons vertically (420.0 dp).
  static const double policyClassCompactBreakpoint = 420.0;

  /// Width of the TCP port input field in EmbeddedServerCard (118.0 dp).
  static const double portFieldWidth = 118.0;

  /// Width breakpoint below which the quota specification input and Mint Token button stack vertically (460.0 dp).
  static const double quotaStackBreakpoint = 460.0;

  /// Width of the battery floor slider in mobile serving policy (150.0 dp).
  static const double batterySliderWidth = 150.0;

  /// Toolbar height for PermissionsOnboardingSheet (48.0 dp).
  static const double permissionsSheetToolbarHeight = 48.0;

  /// Viewport height fraction for PermissionsOnboardingSheet (0.88).
  static const double permissionsSheetHeightFactor = 0.88;

  /// Width breakpoint below which SystemDiagnosticsCard stacks its header and Run System Check button (460.0 dp).
  static const double systemDiagnosticsCompactBreakpoint = 460.0;

  /// Compact width for shortcut key chord column in KeybindingsSettingsCard on narrow viewports (104.0 dp).
  static const double keybindingsShortcutChordCompactWidth = 104.0;

  /// Default subtle container border/chip background alpha multiplier (0.5).
  static const double subtleBorderAlpha = 0.5;

  /// Selected ChoiceChip / SegmentedButton fill alpha multiplier (0.35).
  static const double selectedChipFillAlpha = 0.35;

  /// Selected ChoiceChip border alpha multiplier (0.6).
  static const double selectedChipBorderAlpha = 0.6;

  /// Width breakpoint below which AdaptersAndPlacementCard uses a compact card title (440.0 dp).
  static const double adaptersCardTitleCompactBreakpoint = 440.0;

  /// Number of discrete slider divisions for control vector scale (-2.0..+2.0 -> 40).
  static const int adaptersControlVectorScaleDivisions = 40;

  /// Number of discrete slider divisions for speculative draft_p_min (0.10..0.95 -> 17).
  static const int speculativeDraftPMinDivisions = 17;

  /// Rounding multiplier for speculative draft_p_min slider steps (100.0).
  static const double speculativeDraftPMinSnapScale = 100.0;

  /// Width breakpoint below which TrajectoryMaintenanceCard stacks dropdown labels and pickers vertically (440.0 dp).
  static const double trajectoryMaintenanceCompactBreakpoint = 440.0;

  /// Width breakpoint below which RustConfigOverviewCard stacks extension keys and undeclared badges vertically (420.0 dp).
  static const double rustConfigExtCompactBreakpoint = 420.0;

  /// Width breakpoint below which PermissionsOnboardingPanel stacks the capabilities badge,
  /// omits redundant SwitchListTile secondary icons, and stacks the Pre-Grant button (420.0 dp).
  static const double permissionsCompactTileBreakpoint = 420.0;

  /// Width breakpoint below which SSH Vault cards use compact vertical layouts (420.0 dp).
  static const double sshCompactCardBreakpoint = 420.0;

  /// Drag handle pill width in SshSheetHeader (36.0 dp).
  static const double sshSheetDragHandleWidth = 36.0;

  /// Drag handle pill height in SshSheetHeader (4.0 dp).
  static const double sshSheetDragHandleHeight = 4.0;

  /// Drag handle alpha in SshSheetHeader (0.40).
  static const double sshSheetDragHandleAlpha = 0.40;

  /// Error status banner background alpha in SshSheetHeader (0.25).
  static const double sshSheetErrorBannerAlpha = 0.25;

  /// Info status banner background alpha in SshSheetHeader (0.20).
  static const double sshSheetInfoBannerAlpha = 0.20;

  /// Status banner left accent border width in SshSheetHeader (3.0 dp).
  static const double sshSheetBannerLeftBorderWidth = 3.0;

  /// Monospace font size for SSH PEM and URL text fields (12.0 dp).
  static const double sshMonospaceFieldFontSize = 12.0;

  /// Monospace font size for SSH key SHA-256 fingerprint and host list (11.0 dp).
  static const double sshFingerprintFontSize = 11.0;

  /// Width breakpoint below which BlockedMetricCard stacks its status badge on a separate row (260.0 dp).
  static const double blockedMetricUltraNarrowBreakpoint = 260.0;

  /// Default content width for the Attach Text Document dialog (420.0 dp).
  static const double attachTextDialogWidth = 420.0;
}
