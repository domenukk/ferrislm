import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;

import '../models/settings_state.dart';

/// Strongly-typed MCP server transport protocol kind.
enum McpTransportKind {
  stdio('stdio'),
  http('http'),
  sse('sse');

  const McpTransportKind(this.wireName);

  final String wireName;

  bool get isNetworkEndpoint =>
      this == McpTransportKind.http || this == McpTransportKind.sse;

  static McpTransportKind fromWire(String raw) {
    final String normalized = raw.trim().toLowerCase();
    return switch (normalized) {
      'http' || 'streamable-http' || 'streamable_http' => McpTransportKind.http,
      'sse' => McpTransportKind.sse,
      _ => McpTransportKind.stdio,
    };
  }
}

/// Result of preparing an MCP server addition or update.
class McpServerAddResult {
  const McpServerAddResult({
    required this.updatedServers,
    required this.updatedJson,
  });

  final Map<String, McpServerUiModel> updatedServers;
  final String updatedJson;
}

/// Result of preparing an MCP server removal.
class McpServerRemoveResult {
  const McpServerRemoveResult({
    required this.updatedServers,
    required this.updatedJson,
  });

  final Map<String, McpServerUiModel> updatedServers;
  final String updatedJson;
}

/// Pure coordinator handling `mcp.json` parsing, server formatting, and patch preparation.
class McpServerConfigCoordinator {
  const McpServerConfigCoordinator();

  /// Default indentation used when serializing `mcp.json`.
  static const String jsonIndent = '  ';

  /// Standard root key inside `mcp.json`.
  static const String mcpServersKey = 'mcpServers';
  static const String _urlKey = 'url';
  static const String _serverUrlKey = 'serverUrl';
  static const String _commandKey = 'command';
  static const String _argsKey = 'args';
  static const String _authTokenKey = 'auth_token';
  static const String _disabledKey = 'disabled';
  static const String _enabledKey = 'enabled';
  static const String _typeKey = 'type';
  static const String _transportKey = 'transport';

  /// Parses an `mcp.json` document (`{"mcpServers": {...}}` or flat `{...}`) into [McpServerUiModel] entries.
  Map<String, McpServerUiModel> parseServersFromJson(
    String rawJson, {
    Map<String, bool> existingEnabled = const <String, bool>{},
  }) {
    final String trimmed = rawJson.trim();
    if (trimmed.isEmpty) {
      return const <String, McpServerUiModel>{};
    }
    final Map<String, dynamic> root = decodeMcpJsonRoot(trimmed);
    final Object? nested = root[mcpServersKey];
    final Map<String, dynamic> serversMap = nested is Map<String, dynamic>
        ? nested
        : (nested == null ? root : const <String, dynamic>{});
    final Map<String, McpServerUiModel> out = <String, McpServerUiModel>{};
    for (final MapEntry<String, dynamic> entry in serversMap.entries) {
      final String serverId = entry.key.trim();
      final Object? rawSpec = entry.value;
      if (serverId.isEmpty || rawSpec is! Map<String, dynamic>) {
        continue;
      }
      final String? url = (rawSpec[_urlKey] as String?)?.trim() ??
          (rawSpec[_serverUrlKey] as String?)?.trim();
      final String? command = (rawSpec[_commandKey] as String?)?.trim();
      final List<String> args = (rawSpec[_argsKey] is List)
          ? (rawSpec[_argsKey] as List<dynamic>)
              .whereType<String>()
              .toList(growable: false)
          : const <String>[];
      final String explicitType = (rawSpec[_transportKey] as String?) ??
          (rawSpec[_typeKey] as String?) ??
          '';
      final McpTransportKind kind = (url != null && url.isNotEmpty)
          ? (explicitType.trim().isNotEmpty
              ? McpTransportKind.fromWire(explicitType)
              : McpTransportKind.http)
          : McpTransportKind.stdio;
      final String summary = (url != null && url.isNotEmpty)
          ? '${kind.wireName} · $url'
          : (command != null && command.isNotEmpty
              ? '${McpTransportKind.stdio.wireName} · $command${args.isEmpty ? "" : " ${args.join(" ")}"}'
              : kind.wireName);
      final bool enabled =
          switch ((rawSpec[_enabledKey], rawSpec[_disabledKey])) {
        (final bool explicitEnabled, _) => explicitEnabled,
        (_, final bool explicitDisabled) => !explicitDisabled,
        _ => existingEnabled[serverId] ?? true,
      };
      final String? authToken = rawSpec[_authTokenKey] as String?;
      out[serverId] = McpServerUiModel(
        id: serverId,
        enabled: enabled,
        transportSummary: summary,
        hasAuthToken: (authToken ?? '').trim().isNotEmpty,
      );
    }
    return out;
  }

  /// Decodes root `mcp.json` structure safely with error logging.
  Map<String, dynamic> decodeMcpJsonRoot(String rawJson) {
    try {
      final Object? parsed = jsonDecode(rawJson);
      if (parsed is Map<String, dynamic>) {
        return Map<String, dynamic>.from(parsed);
      }
    } on FormatException catch (err) {
      debugPrint(
          '[McpServerConfigCoordinator] Failed to decode mcpJsonText: $err');
    }
    return <String, dynamic>{mcpServersKey: <String, dynamic>{}};
  }

  /// Prepares state and formatted JSON for adding or editing a configured MCP server.
  ///
  /// Returns `null` if [id] is empty after trimming.
  McpServerAddResult? prepareAddServer({
    required Map<String, McpServerUiModel> currentServers,
    required String currentMcpJsonText,
    required String id,
    required String transport,
    required String endpoint,
    List<String> args = const <String>[],
    String? authToken,
  }) {
    final String trimmedId = id.trim();
    if (trimmedId.isEmpty) {
      return null;
    }

    final McpTransportKind transportKind = McpTransportKind.fromWire(transport);
    final String summary = transportKind.isNetworkEndpoint
        ? '${transportKind.wireName} · $endpoint'
        : '${McpTransportKind.stdio.wireName} · $endpoint${args.isEmpty ? "" : " ${args.join(" ")}"}';

    final Map<String, McpServerUiModel> updatedServers =
        Map<String, McpServerUiModel>.from(currentServers)
          ..[trimmedId] = McpServerUiModel(
            id: trimmedId,
            enabled: true,
            transportSummary: summary,
            hasAuthToken: (authToken ?? '').trim().isNotEmpty,
          );

    final Map<String, dynamic> root = decodeMcpJsonRoot(currentMcpJsonText);
    final Map<String, dynamic> servers = (root[mcpServersKey]
            is Map<String, dynamic>)
        ? Map<String, dynamic>.from(root[mcpServersKey] as Map<String, dynamic>)
        : <String, dynamic>{};

    if (transportKind.isNetworkEndpoint) {
      servers[trimmedId] = <String, dynamic>{
        _urlKey: endpoint.trim(),
        if (transportKind == McpTransportKind.sse)
          _transportKey: McpTransportKind.sse.wireName,
        if ((authToken ?? '').trim().isNotEmpty)
          _authTokenKey: authToken!.trim(),
      };
    } else {
      servers[trimmedId] = <String, dynamic>{
        _commandKey: endpoint.trim(),
        _argsKey: args,
      };
    }

    root[mcpServersKey] = servers;
    final String updatedJson =
        const JsonEncoder.withIndent(jsonIndent).convert(root);

    return McpServerAddResult(
      updatedServers: updatedServers,
      updatedJson: updatedJson,
    );
  }

  /// Prepares state and formatted JSON for removing a configured MCP server by [serverId].
  McpServerRemoveResult prepareRemoveServer({
    required Map<String, McpServerUiModel> currentServers,
    required String currentMcpJsonText,
    required String serverId,
  }) {
    final Map<String, McpServerUiModel> updatedServers =
        Map<String, McpServerUiModel>.from(currentServers)..remove(serverId);

    final Map<String, dynamic> root = decodeMcpJsonRoot(currentMcpJsonText);
    final Map<String, dynamic> servers = (root[mcpServersKey]
            is Map<String, dynamic>)
        ? Map<String, dynamic>.from(root[mcpServersKey] as Map<String, dynamic>)
        : <String, dynamic>{};

    servers.remove(serverId);
    root[mcpServersKey] = servers;

    final String updatedJson =
        const JsonEncoder.withIndent(jsonIndent).convert(root);

    return McpServerRemoveResult(
      updatedServers: updatedServers,
      updatedJson: updatedJson,
    );
  }

  /// Toggles enablement of [serverId] within [currentServers].
  ///
  /// Returns `null` if the server is not present.
  Map<String, McpServerUiModel>? toggleServer({
    required Map<String, McpServerUiModel> currentServers,
    required String serverId,
    required bool enabled,
  }) {
    final McpServerUiModel? existing = currentServers[serverId];
    if (existing == null) {
      return null;
    }
    return Map<String, McpServerUiModel>.from(currentServers)
      ..[serverId] = existing.copyWith(enabled: enabled);
  }
}
