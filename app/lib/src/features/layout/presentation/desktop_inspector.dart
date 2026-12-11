import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/counted_noun.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/swarm_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/timeline_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/services/turn_control_and_handoff_ffi_bridge.dart';
import '../../../core/utils/platform_utils.dart';
import '../../../core/widgets/flm_nav_icon.dart';
import '../../../rust/api/chat.dart' as rust_chat;
import '../../../rust/api/mirror/models.dart'
    hide McpRpcDirection, McpRpcLogEntry;
import '../../../rust/frb_generated.dart';
import '../../chat/models/chat_message.dart';
import '../../chat/models/message_role.dart';
import '../../chat/presentation/chat_mounted_workbench_section.dart'
    show SessionTodoItem, WorkbenchTodoChecklistDock, extractSessionTodos;
import '../../chat/presentation/chat_screen_panels.dart';
import '../../chat/presentation/widgets/chat_workbench_shortcuts.dart';
import '../../chat/providers/chat_provider.dart';
import '../../chat/providers/runs_provider.dart';
import '../../composer/models/line_review_comment.dart';
import '../../composer/models/trajectory_ref.dart';
import '../../composer/providers/composer_provider.dart';
import '../../mcp/mcp_models.dart';
import '../../mcp/mcp_traffic_inspector.dart';
import '../../mcp/providers/mcp_traffic_provider.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../nerd_stats/widgets/nerd_stats_panel.dart';
import '../../project/presentation/workspace_browser.dart';
import '../../project/providers/project_provider.dart';
import '../../review/diff_view.dart';
import '../../review/recent_changes_view.dart';
import '../../review/review_comment_sheet.dart';
import '../../review/review_models.dart';
import '../../studio/presentation/studio_screen.dart';
import '../../studio/presentation/studio_workbench.dart';
import '../../studio/providers/studio_provider.dart';
import '../../swarm/run_tree_sheet.dart';
import '../../swarm/swarm_models.dart';
import '../../timeline/branch_graph_view.dart';
import '../../timeline/presentation/history_and_timeline_screen.dart';
import '../../timeline/rewind_confirm_dialog.dart';
import '../../timeline/timeline_models.dart';
import '../providers/desktop_layout_provider.dart';

part 'desktop_inspector_tab_bar.dart';
part 'desktop_inspector_swarm_tab.dart';
part 'desktop_inspector_diff_and_timeline_tabs.dart';
part 'desktop_inspector_tabs.dart';

/// Multi-tab Desktop Right Workbench & Agent Supervisor (`>= 1024 dp`).
/// Unites Studio artifacts, Workspace files, Agent diffs, Turn timeline,
/// Multi-agent swarm supervision, and Engine/MCP telemetry.
class DesktopInspector extends ConsumerStatefulWidget {
  final double? width;
  final double maxAllowedWidth;

  const DesktopInspector({
    super.key,
    this.width = LayoutConstants.inspectorPanelWidth,
    this.maxAllowedWidth = LayoutConstants.inspectorPanelMaxWidth,
  });

  @override
  ConsumerState<DesktopInspector> createState() => _DesktopInspectorState();
}

class _DesktopInspectorState extends ConsumerState<DesktopInspector> {
  FileChangeSet? _selectedDiffChange;
  String? _lastConversationId;
  bool _showMcpTrafficInTelemetry = false;
  late final ScrollController _tabScrollController;

  void _setSelectedDiffChange(FileChangeSet? change) {
    setState(() {
      _selectedDiffChange = change;
    });
  }

  void _setShowMcpTrafficInTelemetry(bool show) {
    setState(() {
      _showMcpTrafficInTelemetry = show;
    });
  }

  @override
  void initState() {
    super.initState();
    _tabScrollController = ScrollController();
  }

  @override
  void dispose() {
    _tabScrollController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final layout = ref.watch(desktopLayoutProvider);
    final studio = ref.watch(studioProvider);
    final String? conversationId = ref.watch(
      chatProvider.select((s) => s.conversationId),
    );
    final List<ChatMessage> messages = switch (layout.activeTab) {
      DesktopWorkbenchTab.diffReview => () {
          final ({String? convId, int toolsRev, int toolsCount}) diffSlice =
              ref.watch(
            chatProvider.select(
              (s) => (
                convId: s.conversationId,
                toolsRev: s.toolsRevision,
                toolsCount: s.totalToolsCount,
              ),
            ),
          );
          if (diffSlice.toolsCount == 0) {
            return const <ChatMessage>[];
          }
          return ref.read(chatProvider).messages;
        }(),
      DesktopWorkbenchTab.timeline => () {
          ref.watch(
            chatProvider.select(
              (s) => (
                convId: s.conversationId,
                messageCount: s.messages.length,
                toolsRev: s.toolsRevision,
                failureRev: s.failureRevision,
                settledTokens: s.settledTokens,
                isStreaming: s.isStreaming,
                settledTailLen: !s.isStreaming && s.messages.isNotEmpty
                    ? s.messages.last.content.length
                    : 0,
              ),
            ),
          );
          return ref.read(chatProvider).messages;
        }(),
      _ => const <ChatMessage>[],
    };
    final project = ref.watch(projectProvider);

    if (_lastConversationId != conversationId) {
      _lastConversationId = conversationId;
      _selectedDiffChange = null;
    }

    ref.listen<String?>(
      chatProvider.select((s) => s.conversationId),
      (previous, next) {
        if (previous != next && _selectedDiffChange != null) {
          _setSelectedDiffChange(null);
        }
      },
    );

    // Auto-switch to Studio tab whenever a new artifact is opened in Studio
    ref.listen(studioProvider, (previous, next) {
      if (next.isOpen &&
          next.activeArtifact != null &&
          previous?.activeArtifact?.id != next.activeArtifact?.id) {
        ref
            .read(desktopLayoutProvider.notifier)
            .selectTab(DesktopWorkbenchTab.studio);
      }
    });

    // Auto-scroll tab bar to keep active tab visible and clear stale tab SnackBars
    ref.listen(desktopLayoutProvider, (previous, next) {
      if (next.activeTab != previous?.activeTab) {
        ScaffoldMessenger.maybeOf(context)?.clearSnackBars();
        if (_tabScrollController.hasClients) {
          final targetIndex = next.activeTab.index;
          final targetOffset = (targetIndex * 56.0).clamp(
            0.0,
            _tabScrollController.position.maxScrollExtent,
          );
          _tabScrollController.animateTo(
            targetOffset,
            duration: const Duration(milliseconds: 250),
            curve: Curves.easeOutCubic,
          );
        }
      }
    });

    return ColoredBox(
      color: theme.colorScheme.surface,
      child: SizedBox(
        width: widget.width,
        child: Material(
          color: Colors.transparent,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildWorkbenchTabBar(theme, layout, studio, project),
              const SizedBox(height: LayoutConstants.spacingMicro),
              Expanded(
                child: _buildActiveTabContent(
                  context,
                  theme,
                  layout.activeTab,
                  studio,
                  messages,
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
