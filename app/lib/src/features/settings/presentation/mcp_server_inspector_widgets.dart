import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/mcp_server_ui_model.dart';
import 'mcp_server_tool_row.dart';

export 'mcp_built_in_server_exposure_panel.dart';
export 'mcp_server_tool_row.dart';
export 'mcp_tool_inspector_dialog.dart';

/// Centralized constants for [McpServerConnectionAndToolsTile].
abstract final class McpServerInspectorWidgetsConstants {
  static const double compactServerBreakpoint = 460.0;
  static const double expandedBorderAlpha = 0.45;
  static const double collapsedBorderAlpha = 0.30;
  static const double statusBadgeAlpha = 0.14;
  static const double tokenBadgeAlpha = 0.35;
  static const double toolsPanelAlpha = 0.20;
  static const double tileHorizontalPadding = 10.0;
  static const double tileRadius = 8.0;
  static const double innerRadius = 6.0;
  static const double statusFontSize = 11.0;
  static const double tokenFontSize = 10.0;
  static const double checkIconSize = 15.0;
  static const double expandIconSize = 16.0;
  static const double deleteIconSize = 18.0;
  static const double troubleshootIconSize = 14.0;

  static const String defaultProtocolVersion = '2024-11-05';
  static const String statusKeyPrefix = 'mcp_server_status_';
  static const String authBadgeKeyPrefix = 'mcp_server_auth_badge_';
  static const String checkKeyPrefix = 'mcp_server_check_';
  static const String expandToolsKeyPrefix = 'mcp_server_expand_tools_';
  static const String toggleKeyPrefix = 'mcp_server_toggle_';
  static const String removeKeyPrefix = 'mcp_server_remove_';
  static const String toolsPanelKeyPrefix = 'mcp_server_tools_panel_';

  static const String probingLabel = 'Probing…';
  static const String needsAuthLabel = 'Needs Auth';
  static const String disconnectedLabel = 'Disconnected';
  static const String connectionErrorFallback = 'Connection Error';
  static const String tokenAuthLabel = 'Token Auth';
  static const String checkButtonLabel = 'Check';
}

/// Expandable row for a single configured MCP server with live connection probing
/// and a deep tool catalog + JSON schema + test-call inspector.
class McpServerConnectionAndToolsTile extends StatelessWidget {
  final McpServerUiModel server;
  final bool isExpanded;
  final VoidCallback onToggleExpand;
  final VoidCallback onProbeConnection;
  final ValueChanged<bool> onToggleServer;
  final VoidCallback onRemoveServer;
  final void Function(String toolName, bool enabled) onToggleTool;
  final void Function(McpServerToolUiModel tool) onInspectTool;
  final bool canTestCall;

  const McpServerConnectionAndToolsTile({
    super.key,
    required this.server,
    required this.isExpanded,
    required this.onToggleExpand,
    required this.onProbeConnection,
    required this.onToggleServer,
    required this.onRemoveServer,
    required this.onToggleTool,
    required this.onInspectTool,
    this.canTestCall = false,
  });

  (Color, String) _resolveBadge(ThemeData theme, int toolsCount) {
    final bool isDark = theme.brightness == Brightness.dark;
    return switch (
        server.enabled ? server.connectionState : McpConnectionState.disabled) {
      McpConnectionState.connected => (
          isDark ? const Color(0xFF34D399) : const Color(0xFF059669),
          server.latencyMs != null
              ? 'Connected · ${server.latencyMs} ms · $toolsCount tools'
              : 'Connected · $toolsCount tools',
        ),
      McpConnectionState.probing => (
          isDark ? const Color(0xFFFBBF24) : const Color(0xFFD97706),
          McpServerInspectorWidgetsConstants.probingLabel,
        ),
      McpConnectionState.disconnected => (
          (server.requiresAuth && !server.hasAuthToken)
              ? (isDark ? const Color(0xFFFBBF24) : const Color(0xFFD97706))
              : theme.colorScheme.onSurfaceVariant,
          (server.requiresAuth && !server.hasAuthToken)
              ? McpServerInspectorWidgetsConstants.needsAuthLabel
              : (server.errorMessage ??
                  McpServerInspectorWidgetsConstants.disconnectedLabel),
        ),
      McpConnectionState.failed => (
          theme.colorScheme.error,
          server.errorMessage ??
              McpServerInspectorWidgetsConstants.connectionErrorFallback,
        ),
      McpConnectionState.disabled => (
          theme.colorScheme.onSurfaceVariant,
          'Disabled ($toolsCount tools)',
        ),
      McpConnectionState.unprobed => (
          theme.colorScheme.onSurfaceVariant,
          (server.requiresAuth && !server.hasAuthToken)
              ? McpServerInspectorWidgetsConstants.needsAuthLabel
              : '$toolsCount tools · Unchecked',
        ),
    };
  }

  Widget _buildServerInfo(
    ThemeData theme,
    Color badgeColor,
    String badgeText,
  ) {
    return InkWell(
      onTap: onToggleExpand,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Wrap(
            spacing: LayoutConstants.spacingSmall,
            runSpacing: LayoutConstants.spacingExtraSmall,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: <Widget>[
              Text(
                server.id,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
              ),
              Container(
                key: Key(
                  '${McpServerInspectorWidgetsConstants.statusKeyPrefix}${server.id}',
                ),
                padding: const EdgeInsets.symmetric(
                  horizontal: LayoutConstants.spacingFine,
                  vertical: LayoutConstants.spacingMicro,
                ),
                decoration: BoxDecoration(
                  color: badgeColor.withValues(
                    alpha: McpServerInspectorWidgetsConstants.statusBadgeAlpha,
                  ),
                  borderRadius: BorderRadius.circular(
                    McpServerInspectorWidgetsConstants.innerRadius,
                  ),
                ),
                child: Text(
                  badgeText,
                  style: TextStyle(
                    fontSize: McpServerInspectorWidgetsConstants.statusFontSize,
                    fontWeight: FontWeight.w600,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                    color: badgeColor,
                  ),
                ),
              ),
              if (server.hasAuthToken)
                Container(
                  key: Key(
                    '${McpServerInspectorWidgetsConstants.authBadgeKeyPrefix}${server.id}',
                  ),
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingFine,
                    vertical: LayoutConstants.spacingMicro,
                  ),
                  decoration: BoxDecoration(
                    color: theme.colorScheme.tertiaryContainer.withValues(
                      alpha: McpServerInspectorWidgetsConstants.tokenBadgeAlpha,
                    ),
                    borderRadius: BorderRadius.circular(
                      McpServerInspectorWidgetsConstants.innerRadius,
                    ),
                  ),
                  child: Text(
                    McpServerInspectorWidgetsConstants.tokenAuthLabel,
                    style: TextStyle(
                      fontSize:
                          McpServerInspectorWidgetsConstants.tokenFontSize,
                      fontWeight: FontWeight.w600,
                      color: theme.colorScheme.onTertiaryContainer,
                    ),
                  ),
                ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingMicro),
          Text(
            server.transportSummary,
            style: const TextStyle(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: McpServerInspectorWidgetsConstants.statusFontSize,
            ),
          ),
        ],
      ),
    );
  }

  List<Widget> _buildActionControls(int enabledToolsCount, int toolsCount) {
    return <Widget>[
      TextButton.icon(
        key: Key(
          '${McpServerInspectorWidgetsConstants.checkKeyPrefix}${server.id}',
        ),
        style: TextButton.styleFrom(
          visualDensity: VisualDensity.compact,
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
          ),
        ),
        icon: const Icon(
          Icons.bolt_rounded,
          size: McpServerInspectorWidgetsConstants.checkIconSize,
        ),
        label: const Text(McpServerInspectorWidgetsConstants.checkButtonLabel),
        onPressed: onProbeConnection,
      ),
      TextButton.icon(
        key: Key(
          '${McpServerInspectorWidgetsConstants.expandToolsKeyPrefix}${server.id}',
        ),
        style: TextButton.styleFrom(
          visualDensity: VisualDensity.compact,
          tapTargetSize: MaterialTapTargetSize.shrinkWrap,
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
          ),
        ),
        icon: Icon(
          isExpanded ? Icons.expand_less_rounded : Icons.expand_more_rounded,
          size: McpServerInspectorWidgetsConstants.expandIconSize,
        ),
        label: Text('Tools ($enabledToolsCount/$toolsCount)'),
        onPressed: onToggleExpand,
      ),
      Switch(
        key: Key(
          '${McpServerInspectorWidgetsConstants.toggleKeyPrefix}${server.id}',
        ),
        materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
        value: server.enabled,
        onChanged: onToggleServer,
      ),
      IconButton(
        key: Key(
          '${McpServerInspectorWidgetsConstants.removeKeyPrefix}${server.id}',
        ),
        visualDensity: VisualDensity.compact,
        tooltip: 'Remove ${server.id}',
        constraints: const BoxConstraints(
          minWidth: LayoutConstants.compactButtonRowHeight,
          minHeight: LayoutConstants.compactButtonRowHeight,
        ),
        icon: const Icon(
          Icons.delete_outline,
          size: McpServerInspectorWidgetsConstants.deleteIconSize,
        ),
        onPressed: onRemoveServer,
      ),
    ];
  }

  Widget _buildExpandedToolsPanel(
    ThemeData theme,
    List<McpServerToolUiModel> tools,
    int enabledToolsCount,
  ) {
    final String rttSegment =
        server.latencyMs != null ? ' · RTT ${server.latencyMs} ms' : '';
    return Padding(
      key: Key(
        '${McpServerInspectorWidgetsConstants.toolsPanelKeyPrefix}${server.id}',
      ),
      padding:
          const EdgeInsets.symmetric(vertical: LayoutConstants.spacingTiny),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              Icon(
                Icons.troubleshoot_rounded,
                size: McpServerInspectorWidgetsConstants.troubleshootIconSize,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: LayoutConstants.spacingFine),
              Expanded(
                child: Text(
                  'MCP Handshake: protocol ${server.protocolVersion ?? McpServerInspectorWidgetsConstants.defaultProtocolVersion}$rttSegment · $enabledToolsCount of ${tools.length} tools enabled',
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingFine),
          ...tools.map(
            (McpServerToolUiModel tool) => McpServerToolRow(
              serverId: server.id,
              tool: tool,
              onToggleTool: onToggleTool,
              onInspectTool: onInspectTool,
              canTestCall: canTestCall,
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final List<McpServerToolUiModel> tools = server.effectiveTools;
    final int enabledToolsCount =
        tools.where((McpServerToolUiModel t) => t.enabled).length;
    final (Color badgeColor, String badgeText) =
        _resolveBadge(theme, tools.length);

    return Container(
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingExtraSmall,
      ),
      padding: const EdgeInsets.symmetric(
        horizontal: McpServerInspectorWidgetsConstants.tileHorizontalPadding,
        vertical: LayoutConstants.spacingFine,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
        borderRadius: BorderRadius.circular(
          McpServerInspectorWidgetsConstants.tileRadius,
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final Widget serverInfo =
                  _buildServerInfo(theme, badgeColor, badgeText);
              final List<Widget> actions =
                  _buildActionControls(enabledToolsCount, tools.length);
              if (constraints.maxWidth <
                  McpServerInspectorWidgetsConstants.compactServerBreakpoint) {
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    serverInfo,
                    const SizedBox(height: LayoutConstants.spacingExtraSmall),
                    Wrap(
                      spacing: LayoutConstants.spacingExtraSmall,
                      runSpacing: LayoutConstants.spacingExtraSmall,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: actions,
                    ),
                  ],
                );
              }
              return Row(
                children: <Widget>[
                  Expanded(child: serverInfo),
                  ...actions,
                ],
              );
            },
          ),
          if (isExpanded) ...<Widget>[
            const Divider(height: LayoutConstants.spacingMedium),
            _buildExpandedToolsPanel(theme, tools, enabledToolsCount),
          ],
        ],
      ),
    );
  }
}
