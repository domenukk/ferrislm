import 'dart:convert';
import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/mcp_server_ui_model.dart';

/// Section header displaying the MCP Servers icon, title, and subtitle (`L151.D.3`).
class McpServersSectionHeader extends StatelessWidget {
  const McpServersSectionHeader({super.key});

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Row(
      crossAxisAlignment: CrossAxisAlignment.center,
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.modelsCube,
          fallbackIcon: Icons.extension_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: theme.colorScheme.onSurfaceVariant,
          isHighlighted: false,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            StringConstants.mcpServersSectionTitle,
            style: theme.textTheme.titleMedium,
          ),
        ),
      ],
    );
  }
}

/// Action button row containing "+ Add MCP Server", "Check All", and JSON paste/copy buttons (`L151.D.3`).
class McpServerActionButtonsRow extends StatelessWidget {
  const McpServerActionButtonsRow({
    super.key,
    required this.onAddServer,
    this.onCheckAllConnections,
    required this.onPasteJson,
    required this.onCopyJson,
  });

  final VoidCallback onAddServer;
  final VoidCallback? onCheckAllConnections;
  final VoidCallback onPasteJson;
  final VoidCallback onCopyJson;

  @override
  Widget build(BuildContext context) {
    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingSmall,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        FilledButton.tonalIcon(
          key: const Key('add_mcp_server_btn'),
          icon: const Icon(Icons.add_circle_outline, size: 18),
          label: const Text('Add MCP Server'),
          onPressed: onAddServer,
        ),
        OutlinedButton.icon(
          key: const Key('mcp_check_all_servers_btn'),
          icon: const OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.bolt,
            fallbackIcon: Icons.bolt_rounded,
            size: 16,
          ),
          label: const Text('Check All Connections'),
          onPressed: onCheckAllConnections,
        ),
        OutlinedButton.icon(
          key: const Key('paste_mcp_json_btn'),
          icon: const Icon(Icons.paste_outlined, size: 18),
          label: const Text(StringConstants.pasteMcpJsonButton),
          onPressed: onPasteJson,
        ),
        IconButton(
          key: const Key('copy_mcp_json_btn'),
          tooltip: StringConstants.copyMcpJsonButton,
          constraints: const BoxConstraints(
            minWidth: LayoutConstants.compactButtonRowHeight,
            minHeight: LayoutConstants.compactButtonRowHeight,
          ),
          icon: const Icon(Icons.copy_outlined, size: 18),
          onPressed: onCopyJson,
        ),
      ],
    );
  }
}

/// Dialog allowing manual entry of a new MCP Server ID, transport (stdio vs http),
/// endpoint/command, and optional bearer token (`L151.D.3`).
class AddMcpServerDialog extends StatefulWidget {
  const AddMcpServerDialog({super.key});

  /// Opens the dialog and returns the user-entered server parameters or null if canceled.
  static Future<Map<String, String>?> show(BuildContext context) {
    return ModalGate.show<Map<String, String>>(
      context: context,
      builder: (BuildContext ctx) => const AddMcpServerDialog(),
    );
  }

  @override
  State<AddMcpServerDialog> createState() => _AddMcpServerDialogState();
}

class _AddMcpServerDialogState extends State<AddMcpServerDialog> {
  final TextEditingController _idController =
      TextEditingController(text: 'filesystem');
  final TextEditingController _endpointController = TextEditingController(
    text: 'mcp-server-filesystem --workspace .',
  );
  final TextEditingController _authTokenController = TextEditingController();
  bool _isHttp = false;

  @override
  void dispose() {
    _idController.dispose();
    _endpointController.dispose();
    _authTokenController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final bool isNarrow =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    return AlertDialog(
      key: const Key('add_mcp_server_dialog'),
      title: const Text('Add MCP Server'),
      content: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 460),
        child: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              TextField(
                key: const Key('add_mcp_server_id_field'),
                controller: _idController,
                decoration: const InputDecoration(
                  labelText: 'Server ID',
                  hintText: 'e.g. filesystem, sqlite, workspace',
                  isDense: true,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              SegmentedButton<bool>(
                key: const Key('add_mcp_server_transport_selector'),
                showSelectedIcon: !isNarrow,
                segments: const <ButtonSegment<bool>>[
                  ButtonSegment<bool>(
                    value: false,
                    icon: OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.terminal,
                      fallbackIcon: Icons.terminal,
                      size: 16,
                    ),
                    label: Text('Stdio Command'),
                  ),
                  ButtonSegment<bool>(
                    value: true,
                    icon: OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.globe,
                      fallbackIcon: Icons.http,
                      size: 16,
                    ),
                    label: Text('HTTP / SSE URL'),
                  ),
                ],
                selected: <bool>{_isHttp},
                onSelectionChanged: (Set<bool> next) {
                  setState(() {
                    _isHttp = next.first;
                    if (_isHttp &&
                        !_endpointController.text.startsWith('http')) {
                      _endpointController.text = 'http://127.0.0.1:8080/mcp';
                    } else if (!_isHttp &&
                        _endpointController.text.startsWith('http')) {
                      _endpointController.text =
                          'mcp-server-filesystem --workspace .';
                    }
                  });
                },
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              TextField(
                key: const Key('add_mcp_server_endpoint_field'),
                controller: _endpointController,
                decoration: InputDecoration(
                  labelText:
                      _isHttp ? 'HTTP / SSE MCP URL' : 'Command & Arguments',
                  hintText: _isHttp
                      ? 'e.g. http://127.0.0.1:8080/mcp'
                      : 'e.g. mcp-server-filesystem --workspace .',
                  isDense: true,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingMedium),
              TextField(
                key: const Key('add_mcp_server_auth_token_field'),
                controller: _authTokenController,
                decoration: const InputDecoration(
                  labelText: 'Bearer / Auth Token (optional)',
                  hintText: 'Leave empty if not required',
                  prefixIcon: Icon(Icons.key_rounded, size: 16),
                  isDense: true,
                ),
              ),
            ],
          ),
        ),
      ),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancelButtonText),
        ),
        FilledButton.icon(
          key: const Key('add_mcp_server_confirm_btn'),
          icon: const Icon(Icons.add),
          label: const Text('Add Server'),
          onPressed: () => Navigator.of(context).pop(<String, String>{
            'id': _idController.text.trim(),
            'mode': _isHttp ? 'http' : 'stdio',
            'endpoint': _endpointController.text.trim(),
            'auth_token': _authTokenController.text.trim(),
          }),
        ),
      ],
    );
  }
}

/// Dialog allowing pasting raw JSON configuration for MCP servers (`L151.D.3`).
class McpJsonPasteDialog extends StatefulWidget {
  const McpJsonPasteDialog({
    super.key,
    required this.initialJsonText,
  });

  final String initialJsonText;

  /// Opens the dialog and returns the updated JSON string or null if canceled.
  static Future<String?> show(
    BuildContext context, {
    required String initialJsonText,
  }) {
    return ModalGate.show<String>(
      context: context,
      builder: (BuildContext ctx) =>
          McpJsonPasteDialog(initialJsonText: initialJsonText),
    );
  }

  @override
  State<McpJsonPasteDialog> createState() => _McpJsonPasteDialogState();
}

class _McpJsonPasteDialogState extends State<McpJsonPasteDialog> {
  late final TextEditingController _controller;

  @override
  void initState() {
    super.initState();
    _controller = TextEditingController(text: widget.initialJsonText);
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text(StringConstants.mcpJsonDialogTitle),
      content: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 520.0),
        child: TextField(
          key: const Key('mcp_json_paste_textfield'),
          controller: _controller,
          maxLines: 12,
          style: const TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: 12,
          ),
          decoration: const InputDecoration(
            hintText: StringConstants.mcpJsonDialogHint,
          ),
        ),
      ),
      actions: <Widget>[
        TextButton(
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancelButtonText),
        ),
        FilledButton.icon(
          key: const Key('mcp_json_import_confirm_btn'),
          icon: const Icon(Icons.check),
          label: const Text(StringConstants.mcpJsonImportButton),
          onPressed: () => Navigator.of(context).pop(_controller.text),
        ),
      ],
    );
  }
}

/// Helper methods for MCP configuration JSON manipulation and server form serialization (`L151.D.3`).
abstract final class McpServerFormHelpers {
  /// Generates a randomized, secure hex token for authenticating local MCP server requests.
  static String generateMcpAuthToken() {
    final math.Random rng;
    try {
      rng = math.Random.secure();
    } on UnsupportedError catch (err) {
      debugPrint('Secure RNG unavailable, falling back to standard RNG: $err');
      return _formatRandomHexToken(math.Random());
    }
    return _formatRandomHexToken(rng);
  }

  static String _formatRandomHexToken(math.Random rng) {
    final StringBuffer buf = StringBuffer('flm_mcp_tok_');
    for (int i = 0; i < 12; i++) {
      buf.write(rng.nextInt(16).toRadixString(16));
    }
    return buf.toString();
  }

  /// Parses JSON text into a typed map, returning an empty `mcpServers` object on syntax errors.
  static Map<String, dynamic> decodeMcpJsonMap(String jsonText) {
    try {
      final Object? raw = jsonDecode(jsonText);
      if (raw is Map<String, dynamic>) {
        return Map<String, dynamic>.from(raw);
      }
    } on FormatException catch (err) {
      debugPrint('Failed to parse MCP configuration JSON: $err');
    }
    return <String, dynamic>{'mcpServers': <String, dynamic>{}};
  }

  /// Decorates a UI model with live probed status, discovery, and tool overrides.
  static McpServerUiModel enrichServer({
    required McpServerUiModel srv,
    required String mcpJsonText,
    required Map<String, McpServerUiModel> probedServers,
    required Map<String, McpConnectionState> probedStates,
    required Map<String, int> probedLatenciesMs,
  }) {
    final Map<String, dynamic> root = decodeMcpJsonMap(mcpJsonText);
    final Map<String, dynamic> servers =
        (root['mcpServers'] is Map<String, dynamic>)
            ? Map<String, dynamic>.from(
                root['mcpServers'] as Map<String, dynamic>,
              )
            : <String, dynamic>{};
    final Map<String, dynamic> rawSrv =
        (servers[srv.id] is Map<String, dynamic>)
            ? Map<String, dynamic>.from(servers[srv.id] as Map<String, dynamic>)
            : <String, dynamic>{};
    final bool hasToken = srv.hasAuthToken ||
        ((rawSrv['auth_token'] as String?)?.trim().isNotEmpty ?? false);
    final bool needsOAuth = srv.requiresAuth || (rawSrv['oauth_pkce'] is Map);
    final Map<String, bool> overrides = <String, bool>{...srv.toolOverrides};
    if (rawSrv['tool_overrides'] is Map<String, dynamic>) {
      final Map<String, dynamic> rawOverrides =
          rawSrv['tool_overrides'] as Map<String, dynamic>;
      for (final MapEntry<String, dynamic> e in rawOverrides.entries) {
        if (e.value is bool) {
          overrides[e.key] = e.value as bool;
        }
      }
    }
    final McpServerUiModel? probed = probedServers[srv.id];
    final McpConnectionState effectiveState = probed?.connectionState ??
        probedStates[srv.id] ??
        (needsOAuth &&
                !hasToken &&
                srv.connectionState == McpConnectionState.unprobed
            ? McpConnectionState.disconnected
            : srv.connectionState);
    return srv.copyWith(
      hasAuthToken: hasToken,
      requiresAuth: needsOAuth,
      connectionState: effectiveState,
      latencyMs:
          probed?.latencyMs ?? probedLatenciesMs[srv.id] ?? srv.latencyMs,
      errorMessage: probed?.errorMessage ?? srv.errorMessage,
      protocolVersion:
          probed?.protocolVersion ?? srv.protocolVersion ?? '2024-11-05',
      discoveredTools: (probed != null && probed.discoveredTools.isNotEmpty)
          ? probed.discoveredTools
          : srv.discoveredTools,
      toolOverrides: overrides,
    );
  }

  /// Applies the parsed result of [AddMcpServerDialog] into the existing configuration JSON
  /// and fires the backend add-server callback.
  static Future<void> applyServerAddition({
    required Map<String, String> result,
    required String mcpJsonText,
    required Future<void> Function({
      required String id,
      required String transport,
      required String endpoint,
      List<String> args,
    })? onAddServer,
    required ValueChanged<String> onImportMcpJson,
  }) async {
    final String id = result['id'] ?? '';
    final String endpoint = result['endpoint'] ?? '';
    if (id.isEmpty || endpoint.isEmpty) return;

    final Map<String, dynamic> decoded = decodeMcpJsonMap(mcpJsonText);
    final Map<String, dynamic> servers =
        (decoded['mcpServers'] is Map<String, dynamic>)
            ? Map<String, dynamic>.from(
                decoded['mcpServers'] as Map<String, dynamic>,
              )
            : <String, dynamic>{};
    final String authToken = result['auth_token'] ?? '';
    if (result['mode'] == 'http') {
      servers[id] = <String, dynamic>{
        'url': endpoint,
        if (authToken.isNotEmpty) 'auth_token': authToken,
      };
      await onAddServer?.call(
        id: id,
        transport: 'http',
        endpoint: endpoint,
      );
    } else {
      final List<String> parts = endpoint
          .split(RegExp(r'\s+'))
          .where((String s) => s.isNotEmpty)
          .toList();
      final String cmd = parts.isEmpty ? endpoint : parts.first;
      final List<String> args =
          parts.length > 1 ? parts.sublist(1) : <String>[];
      servers[id] = <String, dynamic>{
        'command': cmd,
        'args': args,
      };
      await onAddServer?.call(
        id: id,
        transport: 'stdio',
        endpoint: cmd,
        args: args,
      );
    }
    decoded['mcpServers'] = servers;
    onImportMcpJson(
      const JsonEncoder.withIndent('  ').convert(decoded),
    );
  }

  /// Removes [serverId] from the configuration JSON string and formats it.
  static String removeServerFromJson({
    required String serverId,
    required String mcpJsonText,
  }) {
    final Map<String, dynamic> decoded = decodeMcpJsonMap(mcpJsonText);
    final Map<String, dynamic> servers =
        (decoded['mcpServers'] is Map<String, dynamic>)
            ? Map<String, dynamic>.from(
                decoded['mcpServers'] as Map<String, dynamic>,
              )
            : <String, dynamic>{};
    servers.remove(serverId);
    decoded['mcpServers'] = servers;
    return const JsonEncoder.withIndent('  ').convert(decoded);
  }

  /// Toggles a specific tool override for [serverId] in the configuration JSON string.
  static String toggleServerToolInJson({
    required String serverId,
    required String toolName,
    required bool enabled,
    required String mcpJsonText,
  }) {
    final Map<String, dynamic> decoded = decodeMcpJsonMap(mcpJsonText);
    final Map<String, dynamic> servers =
        (decoded['mcpServers'] is Map<String, dynamic>)
            ? Map<String, dynamic>.from(
                decoded['mcpServers'] as Map<String, dynamic>,
              )
            : <String, dynamic>{};
    final Map<String, dynamic> srvEntry =
        (servers[serverId] is Map<String, dynamic>)
            ? Map<String, dynamic>.from(
                servers[serverId] as Map<String, dynamic>,
              )
            : <String, dynamic>{};
    final Map<String, dynamic> overrides =
        (srvEntry['tool_overrides'] is Map<String, dynamic>)
            ? Map<String, dynamic>.from(
                srvEntry['tool_overrides'] as Map<String, dynamic>,
              )
            : <String, dynamic>{};
    overrides[toolName] = enabled;
    srvEntry['tool_overrides'] = overrides;
    servers[serverId] = srvEntry;
    decoded['mcpServers'] = servers;
    return const JsonEncoder.withIndent('  ').convert(decoded);
  }
}
