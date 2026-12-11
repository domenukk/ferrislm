import 'dart:async';
import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/services/backend_service_provider.dart';
import '../../../core/utils/platform_utils.dart';
import '../../../core/utils/safe_json.dart';
import '../../../rust/api/mirror/models.dart';
import '../../chat/providers/chat_session_restore.dart';

/// Strongly-typed enhanced enum representing the active tab in the Desktop Right Workbench.
enum DesktopWorkbenchTab {
  studio(
    label: 'Studio',
    indexNumber: 1,
    icon: Icons.auto_awesome_motion_outlined,
    activeIcon: Icons.auto_awesome_motion,
  ),
  files(
    label: 'Files',
    indexNumber: 2,
    icon: Icons.folder_outlined,
    activeIcon: Icons.folder_rounded,
  ),
  diffReview(
    label: 'Diffs',
    indexNumber: 3,
    icon: Icons.difference_outlined,
    activeIcon: Icons.difference_rounded,
  ),
  timeline(
    label: 'Timeline',
    indexNumber: 4,
    icon: Icons.account_tree_outlined,
    activeIcon: Icons.account_tree_rounded,
  ),
  swarm(
    label: 'Agents',
    indexNumber: 5,
    icon: Icons.hub_outlined,
    activeIcon: Icons.hub_rounded,
  ),
  telemetry(
    label: 'Telemetry',
    indexNumber: 6,
    icon: Icons.analytics_outlined,
    activeIcon: Icons.analytics_rounded,
  );

  final String label;
  final int indexNumber;
  final IconData icon;
  final IconData activeIcon;

  const DesktopWorkbenchTab({
    required this.label,
    required this.indexNumber,
    required this.icon,
    required this.activeIcon,
  });

  String get shortcutLabel => PlatformUtils.formatShortcut('$indexNumber');

  String get tooltip => switch (this) {
        studio => 'Studio Artifacts & Overview ($shortcutLabel)',
        files => 'Workspace Files & Context Pins ($shortcutLabel)',
        diffReview => 'Agent Code Diffs & Turn Review ($shortcutLabel)',
        timeline => 'Conversation Branch Tree & Checkpoints ($shortcutLabel)',
        swarm => 'Multi-Agent Swarm & Run Supervisor ($shortcutLabel)',
        telemetry =>
          'MoE Routing Heatmap, GPU Stats & MCP Traffic ($shortcutLabel)',
      };
}

/// Immutable layout state for desktop sidebars (ConversationRail & DesktopInspector).
class DesktopLayoutState {
  /// Active width of the left conversation rail panel when expanded.
  final double leftPanelWidth;

  /// Active width of the right model inspector panel when expanded.
  final double rightPanelWidth;

  /// Whether the left conversation rail is collapsed.
  final bool isLeftCollapsed;

  /// Whether the right model inspector is collapsed.
  final bool isRightCollapsed;

  /// Active tab selected in the right desktop workbench.
  final DesktopWorkbenchTab activeTab;

  /// Whether the dockable bottom workspace shell is open on desktop.
  final bool isShellOpen;

  /// Active height of the dockable bottom workspace shell in split mode.
  final double shellHeight;

  /// Whether the dockable bottom workspace shell is maximized to full canvas height.
  final bool isShellMaximized;

  const DesktopLayoutState({
    this.leftPanelWidth = LayoutConstants.railExpandedWidth,
    this.rightPanelWidth = LayoutConstants.inspectorPanelWidth,
    this.isLeftCollapsed = false,
    this.isRightCollapsed = false,
    this.activeTab = DesktopWorkbenchTab.files,
    this.isShellOpen = false,
    this.shellHeight = LayoutConstants.shellPanelDefaultHeight,
    this.isShellMaximized = false,
  });

  /// True when both left and right sidebars are collapsed (Focus Mode).
  bool get isFocusMode => isLeftCollapsed && isRightCollapsed;

  /// True when the right workbench is widened enough for 2-pane split file editing.
  bool get isRightWide => rightPanelWidth >= LayoutConstants.phoneBreakpoint;

  DesktopLayoutState copyWith({
    double? leftPanelWidth,
    double? rightPanelWidth,
    bool? isLeftCollapsed,
    bool? isRightCollapsed,
    DesktopWorkbenchTab? activeTab,
    bool? isShellOpen,
    double? shellHeight,
    bool? isShellMaximized,
  }) {
    return DesktopLayoutState(
      leftPanelWidth: leftPanelWidth ?? this.leftPanelWidth,
      rightPanelWidth: rightPanelWidth ?? this.rightPanelWidth,
      isLeftCollapsed: isLeftCollapsed ?? this.isLeftCollapsed,
      isRightCollapsed: isRightCollapsed ?? this.isRightCollapsed,
      activeTab: activeTab ?? this.activeTab,
      isShellOpen: isShellOpen ?? this.isShellOpen,
      shellHeight: shellHeight ?? this.shellHeight,
      isShellMaximized: isShellMaximized ?? this.isShellMaximized,
    );
  }

  /// Merges serialized [layoutJson] with any additional metadata keys (such as `thinkingMode`) from [existingJson].
  static String mergeLayoutJsonWithExisting(
    String layoutJson,
    String? existingJson,
  ) {
    final Map<String, Object?> merged = <String, Object?>{};
    if (existingJson != null && existingJson.trim().isNotEmpty) {
      try {
        final Object? decoded = jsonDecode(existingJson);
        if (decoded is Map<String, dynamic>) {
          merged.addAll(decoded);
        }
      } on Object catch (err) {
        debugPrint('[DesktopLayoutState] existingJson merge skipped: $err');
      }
    }
    try {
      final Object? newDecoded = jsonDecode(layoutJson);
      if (newDecoded is Map<String, dynamic>) {
        merged.addAll(newDecoded);
      }
    } on Object catch (err) {
      debugPrint('[DesktopLayoutState] layoutJson decode skipped: $err');
    }
    return jsonEncode(merged);
  }

  /// Merges [thinkingMode] into a [SessionState.workbenchLayout] JSON string while preserving layout fields.
  static String mergeThinkingModeIntoLayoutJson(
    String? existingJson,
    String thinkingMode,
  ) {
    final Map<String, Object?> merged = <String, Object?>{};
    if (existingJson != null && existingJson.trim().isNotEmpty) {
      try {
        final Object? decoded = jsonDecode(existingJson);
        if (decoded is Map<String, dynamic>) {
          merged.addAll(decoded);
        }
      } on Object catch (err) {
        debugPrint('[DesktopLayoutState] thinkingMode merge skipped: $err');
      }
    }
    merged['thinkingMode'] = thinkingMode;
    return jsonEncode(merged);
  }

  /// Extracts a persisted `thinkingMode` string from [SessionState.workbenchLayout] JSON, if present.
  static String? extractThinkingModeFromJson(String? raw) {
    if (raw == null || raw.trim().isEmpty) return null;
    try {
      final Object? decoded = jsonDecode(raw.trim());
      if (decoded is Map<String, dynamic>) {
        final Object? mode = decoded['thinkingMode'];
        if (mode is String && mode.trim().isNotEmpty) {
          return mode.trim();
        }
      }
    } on Object catch (err) {
      debugPrint(
        '[DesktopLayoutState] extractThinkingModeFromJson skipped: $err',
      );
    }
    return null;
  }

  /// Deserializes a [DesktopLayoutState] from [SessionState.workbenchLayout] JSON.
  static DesktopLayoutState? tryFromJsonString(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) return null;
    try {
      final Object? decoded = jsonDecode(trimmed);
      if (decoded is! Map<String, dynamic>) return null;
      if (!decoded.containsKey('activeTab') &&
          !decoded.containsKey('isLeftCollapsed') &&
          !decoded.containsKey('isRightCollapsed') &&
          !decoded.containsKey('leftPanelWidth') &&
          !decoded.containsKey('rightPanelWidth')) {
        return null;
      }
      final double? leftW = safeJsonOptDouble(decoded['leftPanelWidth']);
      final double? rightW = safeJsonOptDouble(decoded['rightPanelWidth']);
      final bool? leftCol = safeJsonOptBool(decoded['isLeftCollapsed']);
      final bool? rightCol = safeJsonOptBool(decoded['isRightCollapsed']);
      final bool? shellOpen = safeJsonOptBool(decoded['isShellOpen']);
      final double? shellH = safeJsonOptDouble(decoded['shellHeight']);
      final bool? shellMax = safeJsonOptBool(decoded['isShellMaximized']);
      final String? tabName = safeJsonString(decoded['activeTab']);
      final DesktopWorkbenchTab? tab = tabName == null
          ? null
          : DesktopWorkbenchTab.values
              .where((DesktopWorkbenchTab t) => t.name == tabName)
              .firstOrNull;
      return DesktopLayoutState(
        leftPanelWidth: leftW != null
            ? leftW.clamp(
                LayoutConstants.railMinWidth,
                LayoutConstants.railMaxWidth,
              )
            : LayoutConstants.railExpandedWidth,
        rightPanelWidth: rightW != null
            ? rightW.clamp(
                LayoutConstants.inspectorPanelMinWidth,
                LayoutConstants.inspectorPanelMaxWidth,
              )
            : LayoutConstants.inspectorPanelWidth,
        isLeftCollapsed: leftCol ?? false,
        isRightCollapsed: rightCol ?? false,
        activeTab: tab ?? DesktopWorkbenchTab.files,
        isShellOpen: shellOpen ?? false,
        shellHeight: shellH != null
            ? shellH.clamp(
                LayoutConstants.shellPanelMinHeight,
                LayoutConstants.shellPanelMaxHeight,
              )
            : LayoutConstants.shellPanelDefaultHeight,
        isShellMaximized: shellMax ?? false,
      );
    } on Object catch (err) {
      debugPrint('[DesktopLayoutState] tryFromJsonString skipped: $err');
      return null;
    }
  }
}

/// Notifier controlling desktop sidebar resizing and drag-to-collapse behavior.
class DesktopLayoutNotifier extends StateNotifier<DesktopLayoutState> {
  final ValueChanged<String>? _onPersistLayout;

  DesktopLayoutNotifier({ValueChanged<String>? onPersistLayout})
      : _onPersistLayout = onPersistLayout,
        super(const DesktopLayoutState());

  void _persistLayout() {
    _onPersistLayout?.call(
      jsonEncode(<String, Object>{
        'leftPanelWidth': state.leftPanelWidth,
        'rightPanelWidth': state.rightPanelWidth,
        'isLeftCollapsed': state.isLeftCollapsed,
        'isRightCollapsed': state.isRightCollapsed,
        'activeTab': state.activeTab.name,
        'isShellOpen': state.isShellOpen,
        'shellHeight': state.shellHeight,
        'isShellMaximized': state.isShellMaximized,
      }),
    );
  }

  /// Restores [DesktopLayoutState] from a persisted JSON string without re-emitting a write.
  void restoreFromJsonString(String raw) {
    final DesktopLayoutState? parsed = DesktopLayoutState.tryFromJsonString(
      raw,
    );
    if (parsed != null) {
      state = parsed;
    }
  }

  /// Select a tab in the right desktop workbench and automatically expand the right panel if collapsed.
  void selectTab(DesktopWorkbenchTab tab) {
    state = state.copyWith(
      activeTab: tab,
      isRightCollapsed: false,
      rightPanelWidth:
          state.rightPanelWidth < LayoutConstants.inspectorPanelMinWidth
              ? LayoutConstants.inspectorPanelWidth
              : state.rightPanelWidth,
    );
    _persistLayout();
  }

  /// Toggle the left conversation rail between collapsed and expanded.
  void toggleLeft() {
    if (state.isLeftCollapsed) {
      expandLeft();
    } else {
      collapseLeft();
    }
  }

  /// Toggle the right desktop workbench between collapsed and expanded.
  void toggleRight() {
    if (state.isRightCollapsed) {
      expandRight();
    } else {
      collapseRight();
    }
  }

  /// Toggle Focus Mode (collapses both sidebars if either is open, or restores both).
  void toggleFocusMode() {
    if (state.isFocusMode) {
      expandLeft();
      expandRight();
    } else {
      collapseLeft();
      collapseRight();
    }
  }

  /// Resize the left panel by horizontal drag delta.
  /// Collapses the panel if dragged below [LayoutConstants.railCollapseThreshold].
  void resizeLeft(double delta, double maxAllowed) {
    if (!delta.isFinite || !maxAllowed.isFinite) return;
    if (state.isLeftCollapsed) {
      if (delta > 0) {
        state = state.copyWith(
          isLeftCollapsed: false,
          leftPanelWidth: LayoutConstants.railMinWidth,
        );
      }
      return;
    }

    final nextWidth = state.leftPanelWidth + delta;
    if (nextWidth < LayoutConstants.railCollapseThreshold) {
      state = state.copyWith(
        isLeftCollapsed: true,
        leftPanelWidth: LayoutConstants.railExpandedWidth,
      );
      return;
    }

    final double safeMax = maxAllowed >= LayoutConstants.railCollapseThreshold
        ? maxAllowed
        : LayoutConstants.railCollapseThreshold;
    state = state.copyWith(
      leftPanelWidth: nextWidth.clamp(
        LayoutConstants.railCollapseThreshold,
        safeMax,
      ),
    );
  }

  /// Called when left panel drag ends; snaps width back to minimum if between threshold and min.
  void endLeftResize() {
    if (!state.isLeftCollapsed &&
        state.leftPanelWidth < LayoutConstants.railMinWidth) {
      state = state.copyWith(leftPanelWidth: LayoutConstants.railMinWidth);
    }
    _persistLayout();
  }

  /// Explicitly collapse the left conversation rail.
  void collapseLeft() {
    state = state.copyWith(
      isLeftCollapsed: true,
      leftPanelWidth: LayoutConstants.railExpandedWidth,
    );
    _persistLayout();
  }

  /// Explicitly expand/restore the left conversation rail.
  void expandLeft() {
    state = state.copyWith(
      isLeftCollapsed: false,
      leftPanelWidth: state.leftPanelWidth < LayoutConstants.railMinWidth
          ? LayoutConstants.railExpandedWidth
          : state.leftPanelWidth,
    );
    _persistLayout();
  }

  /// Reset left panel to its default expanded width.
  void resetLeft() {
    state = state.copyWith(
      isLeftCollapsed: false,
      leftPanelWidth: LayoutConstants.railExpandedWidth,
    );
    _persistLayout();
  }

  /// Resize the right panel by horizontal drag delta (positive delta shrinks right panel).
  /// Collapses the panel if dragged below [LayoutConstants.inspectorCollapseThreshold].
  void resizeRight(double delta, double maxAllowed) {
    if (!delta.isFinite || !maxAllowed.isFinite) return;
    if (state.isRightCollapsed) {
      if (delta < 0) {
        state = state.copyWith(
          isRightCollapsed: false,
          rightPanelWidth: LayoutConstants.inspectorPanelMinWidth,
        );
      }
      return;
    }

    final nextWidth = state.rightPanelWidth - delta;
    if (nextWidth < LayoutConstants.inspectorCollapseThreshold) {
      state = state.copyWith(
        isRightCollapsed: true,
        rightPanelWidth: LayoutConstants.inspectorPanelWidth,
      );
      return;
    }

    final double safeMax =
        maxAllowed >= LayoutConstants.inspectorCollapseThreshold
            ? maxAllowed
            : LayoutConstants.inspectorCollapseThreshold;
    state = state.copyWith(
      rightPanelWidth: nextWidth.clamp(
        LayoutConstants.inspectorCollapseThreshold,
        safeMax,
      ),
    );
  }

  /// Called when right panel drag ends; snaps width back to minimum if between threshold and min.
  void endRightResize() {
    if (!state.isRightCollapsed &&
        state.rightPanelWidth < LayoutConstants.inspectorPanelMinWidth) {
      state = state.copyWith(
        rightPanelWidth: LayoutConstants.inspectorPanelMinWidth,
      );
    }
    _persistLayout();
  }

  /// Explicitly collapse the right inspector panel.
  void collapseRight() {
    state = state.copyWith(
      isRightCollapsed: true,
      rightPanelWidth: LayoutConstants.inspectorPanelWidth,
    );
    _persistLayout();
  }

  /// Explicitly expand/restore the right inspector panel.
  void expandRight() {
    state = state.copyWith(
      isRightCollapsed: false,
      rightPanelWidth:
          state.rightPanelWidth < LayoutConstants.inspectorPanelMinWidth
              ? LayoutConstants.inspectorPanelWidth
              : state.rightPanelWidth,
    );
    _persistLayout();
  }

  /// Reset right panel to its default expanded width.
  void resetRight() {
    state = state.copyWith(
      isRightCollapsed: false,
      rightPanelWidth: LayoutConstants.inspectorPanelWidth,
    );
    _persistLayout();
  }

  /// Toggle the right workbench between standard width and wide 2-pane split width.
  void toggleRightWide(double maxAllowed) {
    if (state.isRightWide) {
      resetRight();
      return;
    }
    final double target = LayoutConstants.inspectorPanelWideWidth.clamp(
      LayoutConstants.inspectorPanelMinWidth,
      maxAllowed.clamp(
        LayoutConstants.inspectorPanelMinWidth,
        LayoutConstants.inspectorPanelMaxWidth,
      ),
    );
    state = state.copyWith(
      isRightCollapsed: false,
      rightPanelWidth: target,
    );
    _persistLayout();
  }

  /// Toggle the dockable bottom workspace shell open or closed.
  void toggleShell() {
    state = state.copyWith(
      isShellOpen: !state.isShellOpen,
      isShellMaximized: state.isShellOpen ? false : state.isShellMaximized,
    );
    _persistLayout();
  }

  /// Close the dockable bottom workspace shell.
  void closeShell() {
    if (!state.isShellOpen) return;
    state = state.copyWith(isShellOpen: false, isShellMaximized: false);
    _persistLayout();
  }

  /// Toggle the bottom workspace shell between split height and full-canvas maximized mode.
  void toggleShellMaximized() {
    state = state.copyWith(
      isShellOpen: true,
      isShellMaximized: !state.isShellMaximized,
    );
    _persistLayout();
  }

  /// Resize the bottom workspace shell by vertical drag delta (negative delta grows height).
  void resizeShell(double deltaDy, double maxAllowed) {
    if (!deltaDy.isFinite || !maxAllowed.isFinite) return;
    final double safeMax = maxAllowed >= LayoutConstants.shellPanelMinHeight
        ? maxAllowed.clamp(
            LayoutConstants.shellPanelMinHeight,
            LayoutConstants.shellPanelMaxHeight,
          )
        : LayoutConstants.shellPanelMinHeight;
    final double nextHeight = (state.shellHeight - deltaDy).clamp(
      LayoutConstants.shellPanelMinHeight,
      safeMax,
    );
    state = state.copyWith(
      isShellOpen: true,
      isShellMaximized: false,
      shellHeight: nextHeight,
    );
  }

  /// Persist bottom workspace shell height when a drag finishes.
  void endShellResize() {
    _persistLayout();
  }

  /// Reset bottom workspace shell height to default split height.
  void resetShellHeight() {
    state = state.copyWith(
      isShellMaximized: false,
      shellHeight: LayoutConstants.shellPanelDefaultHeight,
    );
    _persistLayout();
  }
}

/// Global provider for desktop sidebar widths, collapsed states, and active workbench tab.
final StateNotifierProvider<DesktopLayoutNotifier, DesktopLayoutState>
    desktopLayoutProvider =
    StateNotifierProvider<DesktopLayoutNotifier, DesktopLayoutState>(
  (Ref ref) {
    return DesktopLayoutNotifier(
      onPersistLayout: (String layoutJson) {
        unawaited(() async {
          try {
            final backend = ref.read(backendServiceProvider);
            await ChatSessionLifecycleHelpers.patchSessionState(
              backend,
              (SessionState? existing) => SessionState(
                activeConversationId: existing?.activeConversationId,
                scrollAnchor: existing?.scrollAnchor,
                composerDraft: existing?.composerDraft ?? '',
                backlog: existing?.backlog ?? const <String>[],
                modelOverride: existing?.modelOverride,
                sessionModeOverride: existing?.sessionModeOverride,
                workbenchLayout: DesktopLayoutState.mergeLayoutJsonWithExisting(
                  layoutJson,
                  existing?.workbenchLayout,
                ),
                inFlight: existing?.inFlight,
              ),
            );
          } on Object catch (err) {
            debugPrint(
              '[DesktopLayoutProvider] layout persistence skipped: $err',
            );
          }
        }());
      },
    );
  },
);
