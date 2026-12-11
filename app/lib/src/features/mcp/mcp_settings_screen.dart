import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/mcp_and_reasoning_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:flutter/material.dart';

import 'mcp_models.dart';

export 'mcp_models.dart' show McpToolPermissionChangedCallback;

class McpSettingsScreen extends StatelessWidget {
  final bool hostMcpServerEnabled;
  final ValueChanged<bool> onHostMcpServerToggle;
  final int connectedClientsCount;
  final List<McpServerConfigModel> servers;
  final McpToolPermissionChangedCallback onToolPermissionChanged;
  final VoidCallback onAddServer;

  const McpSettingsScreen({
    super.key,
    required this.hostMcpServerEnabled,
    required this.onHostMcpServerToggle,
    required this.connectedClientsCount,
    required this.servers,
    required this.onToolPermissionChanged,
    required this.onAddServer,
  });

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text(StringConstants.mcpSettingsTitle)),
      body: ListView(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        children: [
          _buildHostMcpCard(context),
          const SizedBox(height: LayoutConstants.spacingLarge),
          _buildExternalServersHeader(context),
          const SizedBox(height: LayoutConstants.spacingSmall),
          if (servers.isEmpty)
            _buildEmptyServersCard(context)
          else
            ...servers.map((s) => _buildServerCard(context, s)),
        ],
      ),
    );
  }

  Widget _buildExternalServersHeader(BuildContext context) {
    return Row(
      mainAxisAlignment: MainAxisAlignment.spaceBetween,
      children: [
        Expanded(
          child: Text(
            StringConstants.externalMcpServers,
            style: Theme.of(context).textTheme.titleLarge,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
          ),
        ),
        IconButton(
          onPressed: onAddServer,
          icon: const Icon(Icons.add),
          tooltip: StringConstants.addServer,
        ),
      ],
    );
  }

  Widget _buildEmptyServersCard(BuildContext context) {
    return Card(
      key: const Key(McpAndReasoningConstants.mcpExternalServersEmptyCardKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              StringConstants.noExternalMcpServersConfigured,
              style: Theme.of(context).textTheme.bodyMedium?.copyWith(
                    color: Theme.of(context).colorScheme.onSurfaceVariant,
                  ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            OutlinedButton.icon(
              key: const Key(
                McpAndReasoningConstants.mcpEmptyStateAddServerButtonKey,
              ),
              onPressed: onAddServer,
              icon: const Icon(
                Icons.add_rounded,
                size: McpAndReasoningConstants.emptyStateButtonIconSize,
              ),
              label: const Text(StringConstants.addServer),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildHostMcpCard(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: Text(
                    StringConstants.hostMcpServer,
                    style: Theme.of(context).textTheme.titleMedium,
                  ),
                ),
                Switch(
                  value: hostMcpServerEnabled,
                  onChanged: onHostMcpServerToggle,
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            const Text(StringConstants.mcpEndpoints),
            Text(
              '${StringConstants.connectedClientsPrefix}$connectedClientsCount',
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildServerCard(BuildContext context, McpServerConfigModel server) {
    final ThemeData theme = Theme.of(context);
    return Card(
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingSmall,
      ),
      child: ExpansionTile(
        title: Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingTiny,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: [
            Text(
              server.serverId,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
            _buildHealthPill(server),
            if (server.taintBadge == McpTaintLevel.externalMcp)
              _buildExternalTaintBadge(),
          ],
        ),
        subtitle: Padding(
          padding: const EdgeInsets.only(top: LayoutConstants.spacingMicro),
          child: Text(
            server.commandOrUrl,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ),
        children: server.tools
            .map((t) => _buildToolListTile(context, server, t))
            .toList(),
      ),
    );
  }

  Widget _buildExternalTaintBadge() {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingExtraSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: ThemeConstants.yoloAmber.withValues(
          alpha: McpAndReasoningConstants.taintBadgeFillAlpha,
        ),
        borderRadius: BorderRadius.circular(
          LayoutConstants.radiusSmall,
        ),
        border: Border.all(
          color: ThemeConstants.yoloAmber.withValues(
            alpha: McpAndReasoningConstants.taintBadgeBorderAlpha,
          ),
        ),
      ),
      child: const Text(
        StringConstants.taintExternalMcp,
        style: TextStyle(
          fontSize: LayoutConstants.fontSizeMicro,
          fontWeight: FontWeight.w600,
          color: ThemeConstants.yoloAmber,
        ),
      ),
    );
  }

  Widget _buildHealthPill(McpServerConfigModel server) {
    final McpServerHealth health = server.healthStatus;
    final Color color = health.badgeColor;
    final String toolUnit = server.discoveredToolsCount == 1
        ? ToolActionConstants.toolSingular
        : ToolActionConstants.toolPlural;
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingExtraSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: color.withValues(
          alpha: McpAndReasoningConstants.healthPillFillAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Icon(
            health.icon,
            size: McpAndReasoningConstants.healthPillIconSize,
            color: color,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            child: Text(
              '${health.statusText} (${server.discoveredToolsCount} $toolUnit)',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(
                fontSize: LayoutConstants.fontSizeMicro,
                color: color,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildToolListTile(
    BuildContext context,
    McpServerConfigModel server,
    McpToolDescriptor tool,
  ) {
    final String displayTitle = tool.displayNameForServer(server.serverId);
    final Widget permissionDropdown = DropdownButton<McpToolPermissionStatus>(
      isDense: true,
      underline: const SizedBox.shrink(),
      value: tool.permissionOverride,
      items: McpToolPermissionStatus.values
          .map((v) => DropdownMenuItem(value: v, child: Text(v.label)))
          .toList(),
      onChanged: (val) {
        if (val != null) onToolPermissionChanged(server, tool, val);
      },
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            McpAndReasoningConstants.toolRowCompactBreakpoint;
        return ListTile(
          dense: true,
          contentPadding: EdgeInsets.symmetric(
            horizontal: isCompact
                ? LayoutConstants.spacingSmall
                : LayoutConstants.spacingMedium,
          ),
          title: Row(
            children: <Widget>[
              Expanded(
                child: Text(
                  displayTitle,
                  maxLines: isCompact ? 2 : 1,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
              SizedBox(
                width: isCompact
                    ? LayoutConstants.spacingTiny
                    : LayoutConstants.spacingSmall,
              ),
              permissionDropdown,
            ],
          ),
          subtitle: tool.description.isNotEmpty
              ? Padding(
                  padding: const EdgeInsets.only(
                    top: LayoutConstants.spacingMicro,
                  ),
                  child: Text(
                    tool.description,
                    maxLines: 2,
                    overflow: TextOverflow.ellipsis,
                  ),
                )
              : null,
        );
      },
    );
  }
}
