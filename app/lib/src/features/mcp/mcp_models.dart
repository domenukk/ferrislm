import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import '../../core/constants/theme_constants.dart';
import '../../core/constants/tool_action_constants.dart';
import '../../rust/api/mirror/models.dart' as frb;

typedef McpToolPermissionChangedCallback = void Function(
  McpServerConfigModel server,
  McpToolDescriptor tool,
  McpToolPermissionStatus status,
);

enum McpTransportKind {
  stdio('stdio'),
  sse('Server-Sent Events (SSE)');

  final String label;
  const McpTransportKind(this.label);
}

enum McpServerHealth {
  connected(
    label: 'Connected',
    statusText: ToolActionConstants.mcpHealthConnected,
    icon: Icons.circle,
    badgeColor: ThemeConstants.rustSuccess,
  ),
  reconnecting(
    label: 'Reconnecting',
    statusText: ToolActionConstants.mcpHealthReconnecting,
    icon: Icons.sync,
    badgeColor: ThemeConstants.yoloAmber,
  ),
  error(
    label: 'Error',
    statusText: ToolActionConstants.mcpHealthConnectionRefused,
    icon: Icons.error,
    badgeColor: ThemeConstants.budgetRedColor,
  ),
  disabled(
    label: 'Disabled',
    statusText: ToolActionConstants.mcpHealthDisabled,
    icon: Icons.block,
    badgeColor: ThemeConstants.githubGrayMutedDark,
  );

  final String label;
  final String statusText;
  final IconData icon;
  final Color badgeColor;

  const McpServerHealth({
    required this.label,
    required this.statusText,
    required this.icon,
    required this.badgeColor,
  });
}

enum McpTaintLevel {
  externalMcp('External MCP'),
  trustedLocal('Trusted Local');

  final String label;
  const McpTaintLevel(this.label);
}

enum McpToolPermissionStatus {
  askUser('Ask User'),
  allowSession('Allow Session'),
  deny('Deny');

  final String label;
  const McpToolPermissionStatus(this.label);
}

@immutable
class McpToolDescriptor {
  static const String serverToolSeparator = '__';

  final String fullyQualifiedName; // <server_id>__<tool_name>
  final String description;
  final String jsonSchemaPreview;
  final McpToolPermissionStatus permissionOverride;

  const McpToolDescriptor({
    required this.fullyQualifiedName,
    required this.description,
    required this.jsonSchemaPreview,
    this.permissionOverride = McpToolPermissionStatus.askUser,
  });

  /// Returns the tool name with a leading `'${serverId}__'` prefix stripped
  /// when non-empty, avoiding redundant server prefixes inside a server card.
  String displayNameForServer(String serverId) {
    final String trimmedServerId = serverId.trim();
    if (trimmedServerId.isNotEmpty) {
      final String prefix = '$trimmedServerId$serverToolSeparator';
      if (fullyQualifiedName.startsWith(prefix) &&
          fullyQualifiedName.length > prefix.length) {
        return fullyQualifiedName.substring(prefix.length);
      }
    }
    return fullyQualifiedName;
  }

  McpToolDescriptor copyWith({
    String? fullyQualifiedName,
    String? description,
    String? jsonSchemaPreview,
    McpToolPermissionStatus? permissionOverride,
  }) {
    return McpToolDescriptor(
      fullyQualifiedName: fullyQualifiedName ?? this.fullyQualifiedName,
      description: description ?? this.description,
      jsonSchemaPreview: jsonSchemaPreview ?? this.jsonSchemaPreview,
      permissionOverride: permissionOverride ?? this.permissionOverride,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is McpToolDescriptor &&
          runtimeType == other.runtimeType &&
          fullyQualifiedName == other.fullyQualifiedName &&
          description == other.description &&
          jsonSchemaPreview == other.jsonSchemaPreview &&
          permissionOverride == other.permissionOverride;

  @override
  int get hashCode => Object.hash(
        fullyQualifiedName,
        description,
        jsonSchemaPreview,
        permissionOverride,
      );
}

@immutable
class McpServerConfigModel {
  final String serverId;
  final String commandOrUrl;
  final Map<String, String> envVars;
  final bool isEnabled;
  final McpServerHealth healthStatus;
  final int discoveredToolsCount;
  final McpTaintLevel taintBadge;
  final List<McpToolDescriptor> tools;

  const McpServerConfigModel({
    required this.serverId,
    required this.commandOrUrl,
    required this.envVars,
    required this.isEnabled,
    required this.healthStatus,
    required this.discoveredToolsCount,
    required this.taintBadge,
    this.tools = const [],
  });

  McpServerConfigModel copyWith({
    String? serverId,
    String? commandOrUrl,
    Map<String, String>? envVars,
    bool? isEnabled,
    McpServerHealth? healthStatus,
    int? discoveredToolsCount,
    McpTaintLevel? taintBadge,
    List<McpToolDescriptor>? tools,
  }) {
    return McpServerConfigModel(
      serverId: serverId ?? this.serverId,
      commandOrUrl: commandOrUrl ?? this.commandOrUrl,
      envVars: envVars ?? this.envVars,
      isEnabled: isEnabled ?? this.isEnabled,
      healthStatus: healthStatus ?? this.healthStatus,
      discoveredToolsCount: discoveredToolsCount ??
          (tools != null ? tools.length : this.discoveredToolsCount),
      taintBadge: taintBadge ?? this.taintBadge,
      tools: tools ?? this.tools,
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is McpServerConfigModel &&
          runtimeType == other.runtimeType &&
          serverId == other.serverId &&
          commandOrUrl == other.commandOrUrl &&
          mapEquals(envVars, other.envVars) &&
          isEnabled == other.isEnabled &&
          healthStatus == other.healthStatus &&
          discoveredToolsCount == other.discoveredToolsCount &&
          taintBadge == other.taintBadge &&
          listEquals(tools, other.tools);

  @override
  int get hashCode => Object.hash(
        serverId,
        commandOrUrl,
        Object.hashAllUnordered(
          envVars.entries.map(
            (MapEntry<String, String> e) => Object.hash(e.key, e.value),
          ),
        ),
        isEnabled,
        healthStatus,
        discoveredToolsCount,
        taintBadge,
        Object.hashAll(tools),
      );
}

enum McpRpcDirection {
  inbound('Inbound'),
  outbound('Outbound');

  final String label;
  const McpRpcDirection(this.label);
}

@immutable
class McpRpcLogEntry {
  final DateTime timestamp;
  final McpRpcDirection direction;
  final String serverId;
  final String method;
  final String jsonPayload;
  final int latencyMs;

  const McpRpcLogEntry({
    required this.timestamp,
    required this.direction,
    required this.serverId,
    required this.method,
    required this.jsonPayload,
    required this.latencyMs,
  });

  factory McpRpcLogEntry.fromFrb(frb.McpRpcLogEntry entry) {
    return McpRpcLogEntry(
      timestamp: DateTime.fromMillisecondsSinceEpoch(entry.timestampMs.toInt()),
      direction: entry.direction == frb.McpRpcDirection.inbound
          ? McpRpcDirection.inbound
          : McpRpcDirection.outbound,
      serverId: entry.serverId,
      method: entry.method,
      jsonPayload: entry.jsonPayload,
      latencyMs: entry.latencyMs.toInt(),
    );
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is McpRpcLogEntry &&
          runtimeType == other.runtimeType &&
          timestamp == other.timestamp &&
          direction == other.direction &&
          serverId == other.serverId &&
          method == other.method &&
          jsonPayload == other.jsonPayload &&
          latencyMs == other.latencyMs;

  @override
  int get hashCode => Object.hash(
        timestamp,
        direction,
        serverId,
        method,
        jsonPayload,
        latencyMs,
      );
}
