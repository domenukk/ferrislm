import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/services/remote_endpoint_probe.dart';
import '../models/mcp_server_ui_model.dart';
import 'mcp_server_inspector_widgets.dart';
import 'widgets/mcp_oauth_presets_bar.dart';
import 'widgets/mcp_server_form_widgets.dart';

export 'agent_tools_config_card.dart';
export 'widgets/mcp_oauth_presets_bar.dart';
export 'widgets/mcp_server_form_widgets.dart';

/// Card widget allowing users to configure built-in MCP server exposure (`Off`, `Unix Socket`,
/// `Localhost`, `LAN / General`) + optional MCP Server Auth Token, add/remove/paste `mcp.json`
/// servers, probe live server connections, and dive into each server's discovered tools.
class McpServersConfigCard extends StatefulWidget {
  final String mcpJsonText;
  final Map<String, McpServerUiModel> mcpServers;
  final ValueChanged<String> onImportMcpJson;
  final void Function(String serverId, bool enabled) onToggleMcpServer;
  final bool exposeBuiltinToolsAsServer;
  final ValueChanged<bool>? onToggleExposeBuiltinToolsAsServer;
  final McpServerExposureScopeUi? exposureScope;
  final ValueChanged<McpServerExposureScopeUi>? onExposureScopeChanged;
  final String? serverAuthToken;
  final ValueChanged<String?>? onServerAuthTokenChanged;
  final Future<void> Function({
    required String id,
    required String transport,
    required String endpoint,
    List<String> args,
  })? onAddServer;
  final ValueChanged<String>? onRemoveServer;
  final Future<McpServerUiModel?> Function(String serverId)? onProbeServer;
  final Future<String> Function(
    String serverId,
    String toolName,
    String argumentsJson,
  )? onCallTool;

  const McpServersConfigCard({
    super.key,
    required this.mcpJsonText,
    required this.mcpServers,
    required this.onImportMcpJson,
    required this.onToggleMcpServer,
    this.exposeBuiltinToolsAsServer = true,
    this.onToggleExposeBuiltinToolsAsServer,
    this.exposureScope,
    this.onExposureScopeChanged,
    this.serverAuthToken,
    this.onServerAuthTokenChanged,
    this.onAddServer,
    this.onRemoveServer,
    this.onProbeServer,
    this.onCallTool,
  });

  @override
  State<McpServersConfigCard> createState() => _McpServersConfigCardState();
}

class _McpServersConfigCardState extends State<McpServersConfigCard> {
  late McpServerExposureScopeUi _localExposureScope;
  late bool _requireAuthToken;
  late final TextEditingController _authTokenController;
  final Set<String> _expandedServerIds = <String>{};
  final Map<String, McpConnectionState> _probedStates =
      <String, McpConnectionState>{};
  final Map<String, int> _probedLatenciesMs = <String, int>{};
  final Map<String, McpServerUiModel> _probedServers =
      <String, McpServerUiModel>{};
  final Map<String, McpServerUiModel> _servers = <String, McpServerUiModel>{};

  static String _generateMcpAuthToken() =>
      McpServerFormHelpers.generateMcpAuthToken();

  @override
  void initState() {
    super.initState();
    _servers.addAll(widget.mcpServers);
    _localExposureScope = widget.exposureScope ??
        (widget.exposeBuiltinToolsAsServer
            ? McpServerExposureScopeUi.loopbackOnly
            : McpServerExposureScopeUi.disabled);
    final String initialToken = (widget.serverAuthToken ?? '').trim();
    _requireAuthToken = initialToken.isNotEmpty;
    _authTokenController = TextEditingController(text: initialToken);
  }

  @override
  void didUpdateWidget(covariant McpServersConfigCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    _servers.removeWhere(
      (String key, _) =>
          oldWidget.mcpServers.containsKey(key) &&
          !widget.mcpServers.containsKey(key),
    );
    for (final MapEntry<String, McpServerUiModel> e
        in widget.mcpServers.entries) {
      _servers[e.key] = e.value;
    }
    if (widget.exposureScope != null &&
        widget.exposureScope != oldWidget.exposureScope) {
      _localExposureScope = widget.exposureScope!;
    } else if (widget.exposeBuiltinToolsAsServer !=
        oldWidget.exposeBuiltinToolsAsServer) {
      _localExposureScope = widget.exposeBuiltinToolsAsServer
          ? (_localExposureScope == McpServerExposureScopeUi.disabled
              ? McpServerExposureScopeUi.loopbackOnly
              : _localExposureScope)
          : McpServerExposureScopeUi.disabled;
    }
    if (widget.serverAuthToken != oldWidget.serverAuthToken &&
        widget.serverAuthToken != null) {
      final String nextTok = widget.serverAuthToken!.trim();
      _requireAuthToken = nextTok.isNotEmpty;
      if (nextTok.isNotEmpty && _authTokenController.text != nextTok) {
        _authTokenController.text = nextTok;
      }
    }
  }

  void _handleSelectOAuthPreset(McpOAuthPreset preset) {
    final String summary = preset.transport.isNetworkEndpoint
        ? '${preset.transport.wireName} · ${preset.url}'
        : '${preset.transport.wireName} · ${preset.url}${preset.defaultArgs.isEmpty ? "" : " ${preset.defaultArgs.join(" ")}"}';
    setState(() {
      _servers[preset.id] = McpServerUiModel(
        id: preset.id,
        enabled: true,
        transportSummary: summary,
        connectionState: McpConnectionState.disconnected,
        hasAuthToken: false,
        requiresAuth: preset.oauthScopes.isNotEmpty,
      );
      _probedStates[preset.id] = McpConnectionState.disconnected;
    });
  }

  @override
  void dispose() {
    _authTokenController.dispose();
    super.dispose();
  }

  McpServerUiModel _enrichServer(McpServerUiModel srv) =>
      McpServerFormHelpers.enrichServer(
        srv: srv,
        mcpJsonText: widget.mcpJsonText,
        probedServers: _probedServers,
        probedStates: _probedStates,
        probedLatenciesMs: _probedLatenciesMs,
      );

  Future<McpServerUiModel> _runDefaultTransportProbe(
    McpServerUiModel srv,
  ) async {
    if (!srv.enabled) {
      return srv.copyWith(connectionState: McpConnectionState.disabled);
    }
    if (srv.requiresAuth && !srv.hasAuthToken) {
      return srv.copyWith(
        connectionState: McpConnectionState.disconnected,
        errorMessage: 'Needs Auth',
      );
    }
    final EndpointProbeOutcome outcome =
        await RemoteEndpointProbe.probeMcpTransport(
      transportSummary: srv.transportSummary,
    );
    if (outcome.reachable) {
      return srv.copyWith(
        connectionState: McpConnectionState.connected,
        latencyMs: outcome.latencyMs,
      );
    }
    return srv.copyWith(
      connectionState: McpConnectionState.disconnected,
      latencyMs: outcome.latencyMs,
      errorMessage: outcome.errorMessage ?? 'Disconnected',
    );
  }

  Future<void> _probeServerConnection(String serverId) async {
    final McpServerUiModel? baseSrv =
        widget.mcpServers[serverId] ?? _servers[serverId];
    setState(() {
      _probedStates[serverId] = McpConnectionState.probing;
    });
    final Future<McpServerUiModel?> Function(String)? probeFn =
        widget.onProbeServer;
    if (probeFn != null) {
      final Stopwatch stopwatch = Stopwatch()..start();
      final McpServerUiModel? result = await probeFn(serverId);
      stopwatch.stop();
      if (!mounted) return;
      setState(() {
        if (result != null) {
          _probedServers[serverId] = result;
          _probedStates[serverId] = result.connectionState;
          if (result.latencyMs != null) {
            _probedLatenciesMs[serverId] = result.latencyMs!;
          }
        } else {
          _probedStates[serverId] = McpConnectionState.disconnected;
        }
        _expandedServerIds.add(serverId);
      });
      return;
    }
    if (baseSrv == null) {
      if (!mounted) return;
      setState(() {
        _probedStates[serverId] = McpConnectionState.disconnected;
      });
      return;
    }
    final McpServerUiModel enriched = _enrichServer(baseSrv);
    final McpServerUiModel probed = await _runDefaultTransportProbe(enriched);
    if (!mounted) return;
    setState(() {
      _probedServers[serverId] = probed;
      _probedStates[serverId] = probed.connectionState;
      if (probed.latencyMs != null) {
        _probedLatenciesMs[serverId] = probed.latencyMs!;
      }
      _expandedServerIds.add(serverId);
    });
  }

  Future<void> _probeAllServers() async {
    final Map<String, McpServerUiModel> combined = <String, McpServerUiModel>{
      ..._servers,
      ...widget.mcpServers,
    };
    final Future<McpServerUiModel?> Function(String)? probeFn =
        widget.onProbeServer;
    for (final McpServerUiModel srv in combined.values) {
      if (!srv.enabled) {
        _probedStates[srv.id] = McpConnectionState.disabled;
        continue;
      }
      if (probeFn != null) {
        final McpServerUiModel? res = await probeFn(srv.id);
        if (!mounted) return;
        if (res != null) {
          _probedServers[srv.id] = res;
          _probedStates[srv.id] = res.connectionState;
          if (res.latencyMs != null) {
            _probedLatenciesMs[srv.id] = res.latencyMs!;
          }
        } else {
          _probedStates[srv.id] = McpConnectionState.disconnected;
        }
      } else {
        final McpServerUiModel probed =
            await _runDefaultTransportProbe(_enrichServer(srv));
        if (!mounted) return;
        _probedServers[srv.id] = probed;
        _probedStates[srv.id] = probed.connectionState;
        if (probed.latencyMs != null) {
          _probedLatenciesMs[srv.id] = probed.latencyMs!;
        }
      }
    }
    if (mounted) setState(() {});
  }

  void _toggleServerTool(String serverId, String toolName, bool enabled) {
    widget.onImportMcpJson(
      McpServerFormHelpers.toggleServerToolInJson(
        serverId: serverId,
        toolName: toolName,
        enabled: enabled,
        mcpJsonText: widget.mcpJsonText,
      ),
    );
    setState(() {});
  }

  Future<void> _showPasteDialog(BuildContext context) async {
    final String? result = await McpJsonPasteDialog.show(
      context,
      initialJsonText: widget.mcpJsonText,
    );
    if (result != null && result.trim().isNotEmpty) {
      widget.onImportMcpJson(result);
    }
  }

  Future<void> _showAddServerDialog(BuildContext context) async {
    final Map<String, String>? result = await AddMcpServerDialog.show(context);
    if (result != null &&
        (result['id'] ?? '').isNotEmpty &&
        (result['endpoint'] ?? '').isNotEmpty) {
      await McpServerFormHelpers.applyServerAddition(
        result: result,
        mcpJsonText: widget.mcpJsonText,
        onAddServer: widget.onAddServer,
        onImportMcpJson: widget.onImportMcpJson,
      );
    }
  }

  void _removeServer(String serverId) {
    setState(() {
      _servers.remove(serverId);
    });
    widget.onRemoveServer?.call(serverId);
    widget.onImportMcpJson(
      McpServerFormHelpers.removeServerFromJson(
        serverId: serverId,
        mcpJsonText: widget.mcpJsonText,
      ),
    );
  }

  Widget _buildExposurePanel() {
    return McpBuiltInServerExposurePanel(
      exposureScope: _localExposureScope,
      onExposureScopeChanged: (McpServerExposureScopeUi next) {
        setState(() => _localExposureScope = next);
        widget.onExposureScopeChanged?.call(next);
      },
      onToggleExposeBuiltinToolsAsServer:
          widget.onToggleExposeBuiltinToolsAsServer,
      requireAuthToken: _requireAuthToken,
      onToggleRequireAuthToken: (bool required) {
        setState(() => _requireAuthToken = required);
        widget.onServerAuthTokenChanged?.call(
          required ? _authTokenController.text.trim() : null,
        );
      },
      authTokenController: _authTokenController,
      onAuthTokenChanged: (String val) {
        if (_requireAuthToken) {
          widget.onServerAuthTokenChanged?.call(val.trim());
        }
      },
      onGenerateAuthToken: () {
        final String rotated = _generateMcpAuthToken();
        setState(() {
          _authTokenController.text = rotated;
        });
        widget.onServerAuthTokenChanged?.call(rotated);
      },
    );
  }

  Widget _buildServerTile(BuildContext context, McpServerUiModel srv) {
    return McpServerConnectionAndToolsTile(
      server: srv,
      isExpanded: _expandedServerIds.contains(srv.id),
      onToggleExpand: () {
        setState(() {
          if (_expandedServerIds.contains(srv.id)) {
            _expandedServerIds.remove(srv.id);
          } else {
            _expandedServerIds.add(srv.id);
          }
        });
      },
      onProbeConnection: () => _probeServerConnection(srv.id),
      onToggleServer: (bool val) => widget.onToggleMcpServer(srv.id, val),
      onRemoveServer: () => _removeServer(srv.id),
      onToggleTool: (String toolName, bool enabled) =>
          _toggleServerTool(srv.id, toolName, enabled),
      onInspectTool: (McpServerToolUiModel tool) => showMcpToolInspectorDialog(
        context,
        server: srv,
        tool: tool,
        onCallTool: widget.onCallTool,
      ),
      canTestCall: widget.onCallTool != null,
    );
  }

  @override
  Widget build(BuildContext context) {
    final Map<String, McpServerUiModel> combinedServers =
        <String, McpServerUiModel>{
      ..._servers,
      ...widget.mcpServers,
    };
    final List<McpServerUiModel> serverList =
        combinedServers.values.map(_enrichServer).toList(growable: false);

    return Card(
      key: const Key(ToolActionConstants.mcpServersConfigCardKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const McpServersSectionHeader(),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildExposurePanel(),
            const Divider(height: LayoutConstants.spacingLarge),
            McpServerActionButtonsRow(
              onAddServer: () => _showAddServerDialog(context),
              onCheckAllConnections:
                  serverList.isEmpty ? null : _probeAllServers,
              onPasteJson: () => _showPasteDialog(context),
              onCopyJson: () async {
                await Clipboard.setData(
                  ClipboardData(text: widget.mcpJsonText),
                );
                if (context.mounted) {
                  NotificationCoordinator.notifyFromSnackBar(
                    context,
                    const SnackBar(
                      content: Text(StringConstants.mcpJsonCopiedSnackBar),
                    ),
                  );
                }
              },
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            McpOAuthPresetsBar(
              mcpJsonText: widget.mcpJsonText,
              onImportMcpJson: widget.onImportMcpJson,
              onSelectPreset: _handleSelectOAuthPreset,
              onAddServer: widget.onAddServer,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            if (serverList.isEmpty)
              Padding(
                padding: const EdgeInsets.symmetric(
                  vertical: LayoutConstants.spacingSmall,
                ),
                child: Text(
                  StringConstants.noMcpServersConfigured,
                  style: Theme.of(context).textTheme.bodySmall,
                ),
              )
            else
              ...serverList.map(
                (McpServerUiModel srv) => _buildServerTile(context, srv),
              ),
          ],
        ),
      ),
    );
  }
}
