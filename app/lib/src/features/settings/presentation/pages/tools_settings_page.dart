import 'dart:convert';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/tools_settings_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../../core/services/remote_endpoint_probe.dart';
import '../../../mcp/mcp_models.dart';
import '../../../mcp/mcp_settings_screen.dart';
import '../../../mcp/mcp_traffic_inspector.dart';
import '../../../mcp/providers/mcp_traffic_provider.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/agent_config.dart';
import '../../models/settings_state.dart';
import '../../providers/agent_config_provider.dart';
import '../../providers/settings_load_state.dart';
import '../../providers/settings_provider.dart';
import '../mcp_and_tools_config_card.dart';
import '../policy_settings_screen.dart';
import '../widgets/agent_loop_tunables_card.dart';
import '../widgets/channels_and_webhooks_card.dart';
import '../widgets/embedded_server_card.dart';
import '../widgets/settings_card_header.dart';
import '../widgets/settings_page_list.dart';
import '../widgets/skills_config_card.dart';
import '../widgets/web_sandbox_config_card.dart';
import '../widgets/workspace_instructions_and_hooks_card.dart';

/// Settings › Tools & Agents — MCP servers, MCP traffic log, skills, shell &
/// execution engine, web search & browser sandbox, built-in & Python sandbox
/// tools, permission policy, embedded ferrisLM Server, and messaging channels.
class ToolsSettingsPage extends ConsumerStatefulWidget {
  const ToolsSettingsPage({super.key});

  @override
  ConsumerState<ToolsSettingsPage> createState() => _ToolsSettingsPageState();
}

class _ToolsSettingsPageState extends ConsumerState<ToolsSettingsPage> {
  static List<McpServerConfigModel> _buildDynamicMcpModels(
    SettingsState settings,
    AgentConfig agentConfig,
  ) {
    return settings.mcpServers.values.map((McpServerUiModel entry) {
      final bool isHttp = entry.transportSummary.startsWith('http://') ||
          entry.transportSummary.startsWith('https://') ||
          entry.transportSummary.startsWith('http ·') ||
          entry.transportSummary.startsWith('sse ·');
      final List<McpToolDescriptor> tools =
          entry.effectiveTools.map((McpServerToolUiModel t) {
        final PolicyDecisionOption? policyOverride = agentConfig
            .toolOverrides[AgentConfig.canonicalToolKey(t.canonicalName)];
        final bool globallyEnabled =
            settings.enabledTools[t.canonicalName] ?? true;
        final McpToolPermissionStatus resolvedPermission =
            (!entry.enabled || !t.enabled || !globallyEnabled)
                ? McpToolPermissionStatus.deny
                : switch (policyOverride) {
                    PolicyDecisionOption.approve =>
                      McpToolPermissionStatus.allowSession,
                    PolicyDecisionOption.askUser =>
                      McpToolPermissionStatus.askUser,
                    PolicyDecisionOption.deny => McpToolPermissionStatus.deny,
                    null => t.isWriteCapable
                        ? McpToolPermissionStatus.askUser
                        : McpToolPermissionStatus.allowSession,
                  };
        return McpToolDescriptor(
          fullyQualifiedName: t.canonicalName,
          description: t.description,
          jsonSchemaPreview: t.inputSchemaJson,
          permissionOverride: resolvedPermission,
        );
      }).toList(growable: false);
      final McpServerHealth resolvedHealth = !entry.enabled
          ? McpServerHealth.disabled
          : switch (entry.connectionState) {
              McpConnectionState.connected => McpServerHealth.connected,
              McpConnectionState.probing => McpServerHealth.reconnecting,
              McpConnectionState.disabled => McpServerHealth.disabled,
              McpConnectionState.unprobed ||
              McpConnectionState.disconnected ||
              McpConnectionState.failed =>
                McpServerHealth.error,
            };
      return McpServerConfigModel(
        serverId: entry.id,
        commandOrUrl: entry.transportSummary,
        envVars: const <String, String>{},
        isEnabled: entry.enabled,
        healthStatus: resolvedHealth,
        discoveredToolsCount: tools.length,
        taintBadge:
            isHttp ? McpTaintLevel.externalMcp : McpTaintLevel.trustedLocal,
        tools: tools,
      );
    }).toList(growable: false);
  }

  Future<McpServerUiModel?> _probeMcpServer(
    String serverId,
    SettingsState settings,
  ) async {
    final McpServerUiModel? base = settings.mcpServers[serverId];
    if (base == null) return null;
    if (!base.enabled) {
      return base.copyWith(connectionState: McpConnectionState.disabled);
    }
    String? authToken;
    bool requiresAuth = base.requiresAuth;
    try {
      final Object? root = jsonDecode(settings.mcpJsonText);
      if (root is Map<String, dynamic> &&
          root['mcpServers'] is Map<String, dynamic>) {
        final Object? rawSpec =
            (root['mcpServers'] as Map<String, dynamic>)[serverId];
        if (rawSpec is Map<String, dynamic>) {
          authToken = (rawSpec['auth_token'] as String?)?.trim();
          requiresAuth = requiresAuth || (rawSpec['oauth_pkce'] is Map);
        }
      }
    } on FormatException catch (err) {
      debugPrint('[ToolsSettingsPage] mcp.json parse skipped: $err');
    }
    final bool hasToken =
        base.hasAuthToken || (authToken != null && authToken.isNotEmpty);
    if (requiresAuth && !hasToken) {
      return base.copyWith(
        hasAuthToken: false,
        requiresAuth: true,
        connectionState: McpConnectionState.disconnected,
        errorMessage: 'Needs Auth',
      );
    }
    final EndpointProbeOutcome outcome =
        await RemoteEndpointProbe.probeMcpTransport(
      transportSummary: base.transportSummary,
      authToken: authToken,
    );
    return base.copyWith(
      hasAuthToken: hasToken,
      requiresAuth: requiresAuth,
      connectionState: outcome.reachable
          ? McpConnectionState.connected
          : McpConnectionState.disconnected,
      latencyMs: outcome.latencyMs,
      errorMessage:
          outcome.reachable ? null : (outcome.errorMessage ?? 'Disconnected'),
    );
  }

  void _openMcpRegistryScreen(
    BuildContext context,
    WidgetRef ref,
    SettingsState settings,
  ) {
    Navigator.of(context).push(
      MaterialPageRoute<void>(
        builder: (BuildContext routeCtx) => Consumer(
          builder: (BuildContext ctx, WidgetRef innerRef, _) {
            final SettingsState liveSettings = innerRef.watch(settingsProvider);
            final ConfigProjectionNotifier liveNotifier =
                innerRef.read(settingsProvider.notifier);
            final AgentConfig liveAgentConfig =
                innerRef.watch(agentConfigProvider).config;
            final AgentConfigNotifier liveAgentNotifier =
                innerRef.read(agentConfigProvider.notifier);
            final List<McpServerConfigModel> models = _buildDynamicMcpModels(
              liveSettings,
              liveAgentConfig,
            );
            return McpSettingsScreen(
              hostMcpServerEnabled: liveSettings.exposeBuiltinToolsAsServer,
              onHostMcpServerToggle: liveNotifier.setExposeBuiltinToolsAsServer,
              connectedClientsCount: 0,
              servers: models,
              onToolPermissionChanged: (server, tool, status) {
                final String rawToolName = tool.displayNameForServer(
                  'mcp__${server.serverId}',
                );
                final bool enabled = status != McpToolPermissionStatus.deny;
                final PolicyDecisionOption decision = switch (status) {
                  McpToolPermissionStatus.allowSession =>
                    PolicyDecisionOption.approve,
                  McpToolPermissionStatus.askUser =>
                    PolicyDecisionOption.askUser,
                  McpToolPermissionStatus.deny => PolicyDecisionOption.deny,
                };
                liveAgentNotifier.setToolOverride(
                  tool.fullyQualifiedName,
                  decision,
                );
                liveNotifier.toggleTool(tool.fullyQualifiedName, enabled);
                liveNotifier.importMcpJson(
                  McpServerFormHelpers.toggleServerToolInJson(
                    serverId: server.serverId,
                    toolName: rawToolName,
                    enabled: enabled,
                    mcpJsonText: liveSettings.mcpJsonText,
                  ),
                );
              },
              onAddServer: () async {
                final Map<String, String>? result =
                    await AddMcpServerDialog.show(ctx);
                if (result != null &&
                    (result['id'] ?? '').isNotEmpty &&
                    (result['endpoint'] ?? '').isNotEmpty) {
                  await McpServerFormHelpers.applyServerAddition(
                    result: result,
                    mcpJsonText: liveSettings.mcpJsonText,
                    onAddServer: liveNotifier.addMcpServer,
                    onImportMcpJson: liveNotifier.importMcpJson,
                  );
                }
              },
            );
          },
        ),
      ),
    );
  }

  void _openMcpTrafficInspectorSheet(BuildContext context) {
    ModalGate.show<void>(
      context: context,
      builder: (BuildContext sheetCtx) => Align(
        alignment: Alignment.bottomCenter,
        child: Material(
          borderRadius: const BorderRadius.vertical(
            top: Radius.circular(LayoutConstants.radiusLarge),
          ),
          clipBehavior: Clip.antiAlias,
          child: Consumer(
            builder: (BuildContext ctx, WidgetRef sheetRef, _) {
              final List<McpRpcLogEntry> liveLogs =
                  sheetRef.watch(mcpTrafficLogsProvider).valueOrNull ??
                      const <McpRpcLogEntry>[];
              return SizedBox(
                height: MediaQuery.sizeOf(sheetCtx).height *
                    ToolsSettingsConstants.mcpTrafficSheetHeightFraction,
                child: McpTrafficInspectorSheet(
                  logs: liveLogs,
                  onRefresh: () => ref.invalidate(mcpTrafficLogsProvider),
                ),
              );
            },
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final SettingsState settings = ref.watch(settingsProvider);
    final SettingsLoadState loadState = ref.watch(settingsLoadStateProvider);
    final notifier = ref.read(settingsProvider.notifier);
    final ThemeData theme = Theme.of(context);

    return SettingsPageList(
      children: <Widget>[
        McpServersConfigCard(
          mcpJsonText: settings.mcpJsonText,
          mcpServers: settings.mcpServers,
          exposureScope: settings.mcpServerExposureScope,
          serverAuthToken: settings.mcpServerAuthToken,
          onToggleExposeBuiltinToolsAsServer:
              notifier.setExposeBuiltinToolsAsServer,
          onExposureScopeChanged: notifier.setMcpServerExposureScope,
          onServerAuthTokenChanged: (String? tok) =>
              notifier.setMcpServerAuthToken(tok ?? ''),
          onImportMcpJson: notifier.importMcpJson,
          onToggleMcpServer: notifier.toggleMcpServer,
          onAddServer: notifier.addMcpServer,
          onRemoveServer: notifier.removeMcpServer,
          onProbeServer: (String serverId) =>
              _probeMcpServer(serverId, ref.read(settingsProvider)),
        ),
        _buildMcpDiagnosticsCard(context, settings),
        if (!kIsWeb) ...<Widget>[
          const SkillsConfigCard(),
          _buildShellExecutionCard(theme, settings),
          const WebSandboxConfigCard(),
        ],
        // Tool toggles come from `[tools].enabled_tools` in the Rust snapshot; until the
        // first snapshot is in, the ConfigLoadStateBanner reports loading / failure.
        switch (loadState) {
          SettingsReady() => AgentToolsConfigCard(
              allowAgentConfigEdit: settings.allowAgentConfigEdit,
              enabledTools: settings.enabledTools,
              pythonToolsSandbox: settings.pythonToolsSandbox,
              onToggleAllowAgentConfigEdit: notifier.setAllowAgentConfigEdit,
              onToggleTool: notifier.toggleTool,
              onTogglePythonTool: notifier.togglePythonTool,
              onTogglePythonEnableRequests: notifier.togglePythonEnableRequests,
              onTogglePythonEnableVfs: notifier.togglePythonEnableVfs,
            ),
          SettingsLoading() || SettingsLoadFailed() => const SizedBox.shrink(
              key: Key(ToolsSettingsConstants.agentToolsPendingKey),
            ),
        },
        const AgentLoopTunablesCard(),
        const WorkspaceInstructionsAndHooksCard(),
        Card(
          key: const Key(ToolsSettingsConstants.policyDecisionsEntryKey),
          child: ListTile(
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.slidersTune,
              fallbackIcon: Icons.policy_outlined,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            title: const Text(StringConstants.permissionsSectionTitle),
            subtitle: const Text(StringConstants.policyDecisionsSubtitle),
            trailing: const Icon(Icons.chevron_right),
            onTap: () => Navigator.of(context).push(
              MaterialPageRoute<void>(
                builder: (_) => const PolicySettingsScreen(),
              ),
            ),
          ),
        ),
        if (!kIsWeb) ...<Widget>[
          const EmbeddedServerCard(),
          const ChannelsAndWebhooksCard(),
        ],
      ],
    );
  }

  Widget _buildMcpDiagnosticsCard(
    BuildContext context,
    SettingsState settings,
  ) {
    return Card(
      key: const Key(ToolsSettingsConstants.mcpDiagnosticsCardKey),
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
        child: Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          children: <Widget>[
            OutlinedButton.icon(
              key: const Key(ToolsSettingsConstants.openMcpRegistryButtonKey),
              icon: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.readyCheck,
                fallbackIcon: Icons.fact_check_outlined,
                size: LayoutConstants.iconSizeSmall,
                color: Theme.of(context).colorScheme.onSurfaceVariant,
              ),
              label: Text(
                ToolsSettingsConstants.mcpRegistryButtonLabel(
                  settings.mcpServers.length,
                ),
              ),
              onPressed: () => _openMcpRegistryScreen(context, ref, settings),
            ),
            OutlinedButton.icon(
              key: const Key(
                ToolsSettingsConstants.openMcpTrafficInspectorButtonKey,
              ),
              icon: const OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.moeRouter,
                fallbackIcon: Icons.sync_alt_rounded,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: const Text(
                ToolsSettingsConstants.mcpTrafficInspectorButtonLabel,
              ),
              onPressed: () => _openMcpTrafficInspectorSheet(context),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildShellExecutionCard(ThemeData theme, SettingsState settings) {
    final notifier = ref.read(settingsProvider.notifier);
    final agentConfig = ref.watch(agentConfigProvider).config;
    final agentNotifier = ref.read(agentConfigProvider.notifier);
    final bool isAndroid = !kIsWeb && theme.platform == TargetPlatform.android;

    return Card(
      key: const Key(ToolsSettingsConstants.shellExecutionCardKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.terminal_rounded,
              svgGlyph: OnboardingSvgGlyph.terminal,
              title: ToolsSettingsConstants.shellExecutionCardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            SwitchListTile(
              key: const Key(ToolsSettingsConstants.shellEnabledOnMobileKey),
              contentPadding: EdgeInsets.zero,
              title: const Text(
                ToolsSettingsConstants.shellEnabledOnMobileTitle,
              ),
              subtitle: const Text(
                ToolsSettingsConstants.shellEnabledOnMobileSubtitle,
              ),
              value: settings.shellEnabledOnMobile,
              onChanged: (bool val) => notifier.setShellEnabledOnMobile(val),
            ),
            if (isAndroid) ...<Widget>[
              SwitchListTile(
                key: const Key(ToolsSettingsConstants.shellTermuxBridgeKey),
                contentPadding: EdgeInsets.zero,
                title: const Text(
                  ToolsSettingsConstants.shellTermuxBridgeTitle,
                ),
                subtitle: const Text(
                  ToolsSettingsConstants.shellTermuxBridgeSubtitle,
                ),
                value: settings.shellTermuxBridgeEnabled,
                onChanged: (bool val) =>
                    notifier.setShellTermuxBridgeEnabled(val),
              ),
              if (settings.shellTermuxBridgeEnabled ||
                  settings.shellDefaultEngine ==
                      ToolsSettingsConstants.termuxShellEngine)
                Padding(
                  padding: const EdgeInsets.only(
                    bottom: LayoutConstants.spacingSmall,
                  ),
                  child: Chip(
                    key: const Key(
                      ToolsSettingsConstants.shellTermuxBridgeStatusChipKey,
                    ),
                    avatar: const Icon(
                      Icons.phonelink_setup_rounded,
                      size: LayoutConstants.iconSizeSmall,
                    ),
                    label: const Text(
                      ToolsSettingsConstants.shellTermuxBridgeActiveBadge,
                    ),
                    visualDensity: VisualDensity.compact,
                  ),
                ),
            ],
            SwitchListTile(
              key: const Key(ToolsSettingsConstants.shellFullShellKey),
              contentPadding: EdgeInsets.zero,
              title: const Text(ToolsSettingsConstants.shellFullShellTitle),
              subtitle: Text(
                ToolsSettingsConstants.shellFullShellSubtitle(
                  agentConfig.shellCommandPatterns.length,
                ),
              ),
              value: agentConfig.shellEnabledOnDesktop,
              onChanged: (bool val) => agentNotifier.toggleShellEnabled(val),
            ),
            _buildShellEngineTile(
              settings,
              notifier.setShellDefaultEngine,
              isAndroid: isAndroid,
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildShellEngineTile(
    SettingsState settings,
    ValueChanged<String> onEngineChanged, {
    required bool isAndroid,
  }) {
    final ShellEngineOption activeShellEngine =
        ShellEngineOption.fromWire(settings.shellDefaultEngine);
    final List<ShellEngineOption> visibleOptions = ShellEngineOption.values
        .where(
          (ShellEngineOption opt) =>
              isAndroid ||
              opt != ShellEngineOption.termux ||
              opt == activeShellEngine,
        )
        .toList(growable: false);

    return ListTile(
      contentPadding: EdgeInsets.zero,
      title: const Text(ToolsSettingsConstants.shellDefaultEngineTitle),
      subtitle: const Text(ToolsSettingsConstants.shellDefaultEngineSubtitle),
      trailing: DropdownButton<ShellEngineOption>(
        key: const Key(ToolsSettingsConstants.shellDefaultEngineKey),
        value: activeShellEngine,
        underline: const SizedBox.shrink(),
        items: visibleOptions
            .map(
              (ShellEngineOption option) => DropdownMenuItem<ShellEngineOption>(
                value: option,
                child: Text(option.displayLabel),
              ),
            )
            .toList(growable: false),
        onChanged: (ShellEngineOption? val) {
          if (val != null) {
            onEngineChanged(val.wireValue);
          }
        },
      ),
    );
  }
}
