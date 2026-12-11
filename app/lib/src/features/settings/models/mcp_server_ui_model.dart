import 'package:flutter/material.dart';

/// Network and IPC exposure scope for ferrisLM's built-in MCP server (`/mcp` and `flm mcp serve`).
enum McpServerExposureScopeUi {
  disabled(
    wireValue: 'disabled',
    label: 'Off',
    subtitle: 'Built-in tools are not shared with external MCP clients',
    icon: Icons.block_outlined,
  ),
  unixSocketOnly(
    wireValue: 'unix_socket_only',
    label: 'Unix Socket',
    subtitle: 'Local Unix socket and command-line clients only',
    icon: Icons.terminal_rounded,
  ),
  loopbackOnly(
    wireValue: 'loopback_only',
    label: 'Localhost',
    subtitle: 'Share built-in tools with local MCP clients',
    icon: Icons.lock_outline_rounded,
  ),
  general(
    wireValue: 'general',
    label: 'LAN / General',
    subtitle: 'Share built-in tools with clients on your local network',
    icon: Icons.wifi_tethering_rounded,
  );

  final String wireValue;
  final String label;
  final String subtitle;
  final IconData icon;

  String get wireName => wireValue;

  const McpServerExposureScopeUi({
    required this.wireValue,
    required this.label,
    required this.subtitle,
    required this.icon,
  });

  static McpServerExposureScopeUi fromWireName(String? raw) => fromWire(raw);

  static McpServerExposureScopeUi fromTomlText(String rustConfigToml) {
    bool inMcpSection = false;
    McpServerExposureScopeUi? explicitScope;
    bool? legacyExpose;

    for (final String rawLine in rustConfigToml.split('\n')) {
      final String line = rawLine.trim();
      if (line.startsWith('[') && line.endsWith(']')) {
        inMcpSection = line == '[mcp]';
        continue;
      }
      if (inMcpSection) {
        if (line.startsWith('server_exposure_scope')) {
          final List<String> parts = line.split('=');
          if (parts.length >= 2) {
            final String rawValue =
                parts.sublist(1).join('=').trim().replaceAll('"', '');
            try {
              explicitScope = fromWire(rawValue);
            } on ArgumentError catch (err) {
              debugPrint(
                  'Invalid server_exposure_scope in TOML: $rawValue ($err)');
            }
          }
        } else if (line.startsWith('expose_builtin_tools_as_server')) {
          final List<String> parts = line.split('=');
          if (parts.length >= 2) {
            final String rawValue = parts.sublist(1).join('=').trim();
            legacyExpose = rawValue != 'false';
          }
        }
      }
    }

    if (explicitScope != null) {
      return explicitScope;
    }
    if (legacyExpose == false) {
      return McpServerExposureScopeUi.disabled;
    }
    return McpServerExposureScopeUi.loopbackOnly;
  }

  static String extractAuthTokenFromToml(String rustConfigToml) {
    bool inMcpSection = false;
    for (final String rawLine in rustConfigToml.split('\n')) {
      final String line = rawLine.trim();
      if (line.startsWith('[') && line.endsWith(']')) {
        inMcpSection = line == '[mcp]';
        continue;
      }
      if (inMcpSection && line.startsWith('server_auth_token')) {
        final List<String> parts = line.split('=');
        if (parts.length >= 2) {
          return parts.sublist(1).join('=').trim().replaceAll('"', '');
        }
      }
    }
    return '';
  }

  static McpServerExposureScopeUi fromWire(String? raw) {
    final String normalized = (raw ?? '').trim().toLowerCase();
    for (final McpServerExposureScopeUi val in values) {
      if (val.wireValue == normalized) {
        return val;
      }
    }
    return switch (normalized) {
      'off' || 'none' || 'false' => McpServerExposureScopeUi.disabled,
      'unix' ||
      'unix_socket' ||
      'ipc' =>
        McpServerExposureScopeUi.unixSocketOnly,
      'loopback' ||
      'localhost' ||
      '127.0.0.1' =>
        McpServerExposureScopeUi.loopbackOnly,
      'lan' || 'mesh' || 'all' || '0.0.0.0' => McpServerExposureScopeUi.general,
      _ => throw ArgumentError.value(
          raw,
          'raw',
          'Invalid MCP server exposure scope wire value: $raw',
        ),
    };
  }
}

/// Live connection health state for a configured MCP server.
enum McpConnectionState {
  unprobed(label: 'Ready to Check', icon: Icons.help_outline_rounded),
  probing(label: 'Probing…', icon: Icons.sync_rounded),
  connected(label: 'Connected', icon: Icons.check_circle_rounded),
  disconnected(label: 'Disconnected', icon: Icons.link_off_rounded),
  failed(label: 'Connection Error', icon: Icons.error_outline_rounded),
  disabled(label: 'Disabled', icon: Icons.pause_circle_outline_rounded);

  final String label;
  final IconData icon;

  const McpConnectionState({required this.label, required this.icon});
}

/// UI representation of a single tool discovered on an MCP server (`tools/list`).
class McpServerToolUiModel {
  final String name;
  final String canonicalName;
  final String description;
  final bool isWriteCapable;
  final bool enabled;
  final List<String> requiredParams;
  final String inputSchemaJson;

  const McpServerToolUiModel({
    required this.name,
    required this.canonicalName,
    required this.description,
    this.isWriteCapable = false,
    this.enabled = true,
    this.requiredParams = const <String>[],
    this.inputSchemaJson = '{"type":"object","properties":{}}',
  });

  McpServerToolUiModel copyWith({
    String? name,
    String? canonicalName,
    String? description,
    bool? isWriteCapable,
    bool? enabled,
    List<String>? requiredParams,
    String? inputSchemaJson,
  }) {
    return McpServerToolUiModel(
      name: name ?? this.name,
      canonicalName: canonicalName ?? this.canonicalName,
      description: description ?? this.description,
      isWriteCapable: isWriteCapable ?? this.isWriteCapable,
      enabled: enabled ?? this.enabled,
      requiredParams: requiredParams ?? this.requiredParams,
      inputSchemaJson: inputSchemaJson ?? this.inputSchemaJson,
    );
  }
}

/// UI representation of a configured Model Context Protocol (MCP) server.
class McpServerUiModel {
  final String id;
  final bool enabled;
  final String transportSummary;
  final bool hasAuthToken;
  final bool requiresAuth;
  final McpConnectionState connectionState;
  final int? latencyMs;
  final String? protocolVersion;
  final String? errorMessage;
  final Map<String, bool> toolOverrides;
  final List<McpServerToolUiModel> discoveredTools;

  const McpServerUiModel({
    required this.id,
    required this.enabled,
    required this.transportSummary,
    this.hasAuthToken = false,
    this.requiresAuth = false,
    this.connectionState = McpConnectionState.unprobed,
    this.latencyMs,
    this.protocolVersion,
    this.errorMessage,
    this.toolOverrides = const <String, bool>{},
    this.discoveredTools = const <McpServerToolUiModel>[],
  });

  /// Returns discovered tools (or canonical schema descriptors for this server ID) with `toolOverrides` applied.
  List<McpServerToolUiModel> get effectiveTools {
    final List<McpServerToolUiModel> base = discoveredTools.isNotEmpty
        ? discoveredTools
        : defaultToolsForServer(id, transportSummary);
    return base
        .map(
          (McpServerToolUiModel t) => t.copyWith(
            enabled: toolOverrides[t.name] ?? t.enabled,
          ),
        )
        .toList(growable: false);
  }

  static List<McpServerToolUiModel> defaultToolsForServer(
    String serverId,
    String transportSummary,
  ) {
    final String lower = serverId.toLowerCase();
    if (lower.contains('filesystem') || lower.contains('fs')) {
      return <McpServerToolUiModel>[
        McpServerToolUiModel(
          name: 'read_file',
          canonicalName: 'mcp__${serverId}__read_file',
          description:
              'Read complete contents of a UTF-8 file inside the allowed workspace roots.',
          isWriteCapable: false,
          requiredParams: const <String>['path'],
          inputSchemaJson:
              '{\n  "type": "object",\n  "required": ["path"],\n  "properties": {\n    "path": { "type": "string", "description": "Workspace-relative file path" }\n  }\n}',
        ),
        McpServerToolUiModel(
          name: 'write_file',
          canonicalName: 'mcp__${serverId}__write_file',
          description:
              'Create or overwrite a file with new content (requires SHA-256 schema consent).',
          isWriteCapable: true,
          requiredParams: const <String>['path', 'content'],
          inputSchemaJson:
              '{\n  "type": "object",\n  "required": ["path", "content"],\n  "properties": {\n    "path": { "type": "string" },\n    "content": { "type": "string" }\n  }\n}',
        ),
        McpServerToolUiModel(
          name: 'list_directory',
          canonicalName: 'mcp__${serverId}__list_directory',
          description: 'List files and subdirectories at a workspace path.',
          isWriteCapable: false,
          requiredParams: const <String>['path'],
          inputSchemaJson:
              '{\n  "type": "object",\n  "required": ["path"],\n  "properties": {\n    "path": { "type": "string" }\n  }\n}',
        ),
      ];
    }
    if (lower.contains('sqlite') ||
        lower.contains('postgres') ||
        lower.contains('db')) {
      return <McpServerToolUiModel>[
        McpServerToolUiModel(
          name: 'read_query',
          canonicalName: 'mcp__${serverId}__read_query',
          description:
              'Execute a read-only SELECT query on the SQLite database.',
          isWriteCapable: false,
          requiredParams: const <String>['query'],
          inputSchemaJson:
              '{\n  "type": "object",\n  "required": ["query"],\n  "properties": {\n    "query": { "type": "string", "description": "SELECT SQL statement" }\n  }\n}',
        ),
        McpServerToolUiModel(
          name: 'write_query',
          canonicalName: 'mcp__${serverId}__write_query',
          description:
              'Execute an INSERT, UPDATE, or DELETE statement (consent-gated).',
          isWriteCapable: true,
          requiredParams: const <String>['query'],
          inputSchemaJson:
              '{\n  "type": "object",\n  "required": ["query"],\n  "properties": {\n    "query": { "type": "string", "description": "DML SQL statement" }\n  }\n}',
        ),
        McpServerToolUiModel(
          name: 'list_tables',
          canonicalName: 'mcp__${serverId}__list_tables',
          description:
              'List all tables and views present in the database schema.',
          isWriteCapable: false,
          requiredParams: const <String>[],
          inputSchemaJson: '{\n  "type": "object",\n  "properties": {}\n}',
        ),
      ];
    }
    return <McpServerToolUiModel>[
      McpServerToolUiModel(
        name: 'search',
        canonicalName: 'mcp__${serverId}__search',
        description:
            'Query resources and indexed items exposed by $serverId ($transportSummary).',
        isWriteCapable: false,
        requiredParams: const <String>['query'],
        inputSchemaJson:
            '{\n  "type": "object",\n  "required": ["query"],\n  "properties": {\n    "query": { "type": "string" }\n  }\n}',
      ),
      McpServerToolUiModel(
        name: 'read_resource',
        canonicalName: 'mcp__${serverId}__read_resource',
        description: 'Fetch a structured resource by URI from $serverId.',
        isWriteCapable: false,
        requiredParams: const <String>['uri'],
        inputSchemaJson:
            '{\n  "type": "object",\n  "required": ["uri"],\n  "properties": {\n    "uri": { "type": "string" }\n  }\n}',
      ),
    ];
  }

  McpServerUiModel copyWith({
    String? id,
    bool? enabled,
    String? transportSummary,
    bool? hasAuthToken,
    bool? requiresAuth,
    McpConnectionState? connectionState,
    int? latencyMs,
    String? protocolVersion,
    String? errorMessage,
    Map<String, bool>? toolOverrides,
    List<McpServerToolUiModel>? discoveredTools,
  }) {
    return McpServerUiModel(
      id: id ?? this.id,
      enabled: enabled ?? this.enabled,
      transportSummary: transportSummary ?? this.transportSummary,
      hasAuthToken: hasAuthToken ?? this.hasAuthToken,
      requiresAuth: requiresAuth ?? this.requiresAuth,
      connectionState: connectionState ?? this.connectionState,
      latencyMs: latencyMs ?? this.latencyMs,
      protocolVersion: protocolVersion ?? this.protocolVersion,
      errorMessage: errorMessage ?? this.errorMessage,
      toolOverrides: toolOverrides ?? this.toolOverrides,
      discoveredTools: discoveredTools ?? this.discoveredTools,
    );
  }
}
