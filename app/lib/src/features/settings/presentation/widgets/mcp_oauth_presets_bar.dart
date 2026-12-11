import 'dart:convert';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../providers/mcp_server_config_coordinator.dart';

/// Strongly-typed 1-click brand-free MCP server protocol & capability templates.
enum McpOAuthPreset {
  streamableHttp(
    id: 'remote_http_mcp',
    displayName: 'Streamable HTTP Endpoint',
    transport: McpTransportKind.http,
    defaultEndpointUrl: 'http://127.0.0.1:8787/mcp',
    defaultArgs: <String>[],
    defaultScopes: <String>[],
    icon: Icons.http_rounded,
    svgGlyph: OnboardingSvgGlyph.globe,
  ),
  sseStream(
    id: 'sse_event_stream',
    displayName: 'SSE Event Stream',
    transport: McpTransportKind.sse,
    defaultEndpointUrl: 'http://127.0.0.1:8788/sse',
    defaultArgs: <String>[],
    defaultScopes: <String>[],
    icon: Icons.sensors_rounded,
    svgGlyph: OnboardingSvgGlyph.moeRouter,
  ),
  localStdio(
    id: 'local_stdio_server',
    displayName: 'Local Stdio Tool Server',
    transport: McpTransportKind.stdio,
    defaultEndpointUrl: 'mcp-server-filesystem',
    defaultArgs: <String>['--workspace', '.'],
    defaultScopes: <String>[],
    icon: Icons.terminal_rounded,
    svgGlyph: OnboardingSvgGlyph.terminal,
  ),
  authenticatedBearerApi(
    id: 'authenticated_bearer_api',
    displayName: 'Authenticated Bearer API',
    transport: McpTransportKind.http,
    defaultEndpointUrl: 'http://127.0.0.1:8789/v1/mcp',
    defaultArgs: <String>[],
    defaultScopes: <String>['tools:read', 'tools:execute'],
    icon: Icons.verified_user_outlined,
    svgGlyph: OnboardingSvgGlyph.shield,
  );

  static const String _jsonCommandKey = 'command';
  static const String _jsonArgsKey = 'args';
  static const String _jsonUrlKey = 'url';
  static const String _jsonTransportKey = 'transport';
  static const String _jsonOAuthPkceKey = 'oauth_pkce';
  static const String _jsonEnabledKey = 'enabled';
  static const String _jsonScopesKey = 'scopes';

  final String id;
  final String displayName;
  final McpTransportKind transport;
  final String defaultEndpointUrl;
  final List<String> defaultArgs;
  final List<String> defaultScopes;
  final IconData icon;
  final OnboardingSvgGlyph svgGlyph;

  const McpOAuthPreset({
    required this.id,
    required this.displayName,
    required this.transport,
    required this.defaultEndpointUrl,
    required this.defaultArgs,
    required this.defaultScopes,
    required this.icon,
    required this.svgGlyph,
  });

  /// Canonical endpoint URL or binary path.
  String get url => defaultEndpointUrl;

  /// Canonical authorization scopes (empty for unauthenticated local templates).
  List<String> get oauthScopes => defaultScopes;

  /// Builds the `mcpServers.<id>` JSON configuration map for this template.
  Map<String, dynamic> toMcpServerJsonEntry() {
    if (!transport.isNetworkEndpoint) {
      return <String, dynamic>{
        _jsonCommandKey: defaultEndpointUrl,
        _jsonArgsKey: defaultArgs,
      };
    }
    return <String, dynamic>{
      _jsonUrlKey: defaultEndpointUrl,
      if (transport == McpTransportKind.sse)
        _jsonTransportKey: transport.wireName,
      if (defaultScopes.isNotEmpty)
        _jsonOAuthPkceKey: <String, dynamic>{
          _jsonEnabledKey: true,
          _jsonScopesKey: defaultScopes,
        },
    };
  }

  /// Inserts or updates this template inside `currentMcpJson` and returns formatted JSON.
  static String applyPresetToMcpJson(
    String currentMcpJson,
    McpOAuthPreset preset,
  ) {
    Map<String, dynamic> decoded = <String, dynamic>{
      McpServerConfigCoordinator.mcpServersKey: <String, dynamic>{},
    };
    try {
      final Object? raw = jsonDecode(currentMcpJson);
      if (raw is Map<String, dynamic>) {
        decoded = Map<String, dynamic>.from(raw);
      }
    } on FormatException catch (err) {
      debugPrint('Failed to parse MCP JSON while applying template: $err');
    }
    final Map<String, dynamic> servers =
        (decoded[McpServerConfigCoordinator.mcpServersKey]
                is Map<String, dynamic>)
            ? Map<String, dynamic>.from(
                decoded[McpServerConfigCoordinator.mcpServersKey]
                    as Map<String, dynamic>,
              )
            : <String, dynamic>{};
    servers[preset.id] = preset.toMcpServerJsonEntry();
    decoded[McpServerConfigCoordinator.mcpServersKey] = servers;
    return const JsonEncoder.withIndent(
      McpServerConfigCoordinator.jsonIndent,
    ).convert(decoded);
  }
}

/// 1-click bar of brand-free MCP protocol templates.
class McpOAuthPresetsBar extends StatelessWidget {
  static const Key barKey = Key(barKeyString);
  static const String barKeyString = 'mcp_oauth_presets_bar';
  static const String barTitle = 'Protocol Templates';
  static const String defaultMcpJsonText = '{"mcpServers": {}}';

  static Key presetChipKey(McpOAuthPreset preset) =>
      Key(presetChipKeyString(preset.id));
  static String presetChipKeyString(String presetId) =>
      'mcp_oauth_preset_chip_$presetId';

  final String mcpJsonText;
  final ValueChanged<String>? onImportMcpJson;
  final ValueChanged<McpOAuthPreset>? onSelectPreset;
  final Future<void> Function({
    required String id,
    required String transport,
    required String endpoint,
    List<String> args,
  })? onAddServer;

  const McpOAuthPresetsBar({
    super.key,
    this.mcpJsonText = defaultMcpJsonText,
    this.onImportMcpJson,
    this.onSelectPreset,
    this.onAddServer,
  });

  Future<void> _handleSelectPreset(McpOAuthPreset preset) async {
    onSelectPreset?.call(preset);
    final String updatedJson = McpOAuthPreset.applyPresetToMcpJson(
      mcpJsonText,
      preset,
    );
    onImportMcpJson?.call(updatedJson);
    await onAddServer?.call(
      id: preset.id,
      transport: preset.transport.wireName,
      endpoint: preset.defaultEndpointUrl,
      args: preset.defaultArgs,
    );
  }

  static bool _supportsStdioTemplates(TargetPlatform platform) {
    if (kIsWeb) {
      return false;
    }
    return platform != TargetPlatform.android && platform != TargetPlatform.iOS;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool allowStdio = _supportsStdioTemplates(theme.platform);
    final List<McpOAuthPreset> visiblePresets = McpOAuthPreset.values
        .where(
          (McpOAuthPreset preset) =>
              allowStdio || preset.transport != McpTransportKind.stdio,
        )
        .toList(growable: false);
    return Theme(
      key: barKey,
      data: theme.copyWith(dividerColor: Colors.transparent),
      child: ExpansionTile(
        tilePadding: EdgeInsets.zero,
        childrenPadding: const EdgeInsets.only(
          bottom: LayoutConstants.spacingExtraSmall,
        ),
        dense: true,
        visualDensity: VisualDensity.compact,
        title: Text(
          barTitle,
          style: theme.textTheme.labelMedium?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
            fontWeight: FontWeight.w600,
          ),
        ),
        children: <Widget>[
          Align(
            alignment: Alignment.centerLeft,
            child: Wrap(
              spacing: LayoutConstants.spacingFine,
              runSpacing: LayoutConstants.spacingFine,
              children: visiblePresets
                  .map(
                    (McpOAuthPreset preset) => ActionChip(
                      key: presetChipKey(preset),
                      visualDensity: VisualDensity.compact,
                      avatar: OnboardingSvgIcon(
                        glyph: preset.svgGlyph,
                        fallbackIcon: preset.icon,
                        size: LayoutConstants.iconSizeSmall,
                        color: theme.colorScheme.onSurfaceVariant,
                      ),
                      label: Text(preset.displayName),
                      onPressed: () => _handleSelectPreset(preset),
                    ),
                  )
                  .toList(growable: false),
            ),
          ),
        ],
      ),
    );
  }
}
