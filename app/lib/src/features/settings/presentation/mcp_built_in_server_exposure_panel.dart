import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/mcp_server_ui_model.dart';

/// Centralized constants for [McpBuiltInServerExposurePanel].
abstract final class McpBuiltInServerExposurePanelConstants {
  static const double panelAlpha = 0.22;
  static const double borderAlpha = 0.4;
  static const double panelRadius = 8.0;
  static const double innerRadius = 6.0;
  static const double chipIconSize = 14.0;
  static const double actionIconSize = 16.0;
  static const double tokenFontSize = 12.0;
  static const double compactTokenRowBreakpoint = 460.0;

  static const String panelKey = 'mcp_builtin_server_exposure_panel';
  static const String exposeSwitchKey = 'mcp_expose_builtin_tools_switch';
  static const String scopeSelectorKey = 'mcp_exposure_scope_selector';
  static const String authTokenPanelKey = 'mcp_server_auth_token_panel';
  static const String requireTokenSwitchKey = 'mcp_server_require_token_switch';
  static const String authTokenFieldKey = 'mcp_server_auth_token_field';
  static const String generateTokenBtnKey = 'mcp_server_generate_token_btn';
  static const String copyTokenBtnKey = 'mcp_server_copy_token_btn';

  static const String exposeBuiltinTitle = 'Expose Agent Tools via MCP';
  static const String requireTokenTitle = 'Require Dedicated Auth Token';
  static const String requireTokenSubtitle =
      'Validate Bearer or X-Mcp-Token header on requests';
  static const String authTokenLabel = 'MCP Server Auth Token';
  static const String rotateButtonLabel = 'Rotate';
  static const String copyHeaderTooltip = 'Copy MCP Auth Header';
  static const String authHeaderPrefix = 'X-Mcp-Token: ';
  static const String desktopAndMobileOnlySubtitle = 'Desktop & mobile only';
}

/// Panel configuring ferrisLM's built-in MCP Server exposure scope (`Off`, `Unix Socket`,
/// `Localhost`, `LAN / General`) and optional MCP Server Bearer/Auth Token.
class McpBuiltInServerExposurePanel extends StatelessWidget {
  final McpServerExposureScopeUi exposureScope;
  final ValueChanged<McpServerExposureScopeUi> onExposureScopeChanged;
  final ValueChanged<bool>? onToggleExposeBuiltinToolsAsServer;
  final bool requireAuthToken;
  final ValueChanged<bool> onToggleRequireAuthToken;
  final TextEditingController authTokenController;
  final ValueChanged<String> onAuthTokenChanged;
  final VoidCallback onGenerateAuthToken;
  final bool isWeb;

  const McpBuiltInServerExposurePanel({
    super.key,
    required this.exposureScope,
    required this.onExposureScopeChanged,
    this.onToggleExposeBuiltinToolsAsServer,
    required this.requireAuthToken,
    required this.onToggleRequireAuthToken,
    required this.authTokenController,
    required this.onAuthTokenChanged,
    required this.onGenerateAuthToken,
    this.isWeb = kIsWeb,
  });

  Widget _buildTokenField() {
    return TextField(
      key: const Key(McpBuiltInServerExposurePanelConstants.authTokenFieldKey),
      controller: authTokenController,
      onChanged: onAuthTokenChanged,
      style: const TextStyle(
        fontFamily: ThemeConstants.monospaceFontFamily,
        fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        fontSize: McpBuiltInServerExposurePanelConstants.tokenFontSize,
      ),
      decoration: const InputDecoration(
        isDense: true,
        labelText: McpBuiltInServerExposurePanelConstants.authTokenLabel,
        prefixIcon: Icon(
          Icons.key_rounded,
          size: McpBuiltInServerExposurePanelConstants.actionIconSize,
        ),
      ),
    );
  }

  List<Widget> _buildTokenActionButtons() {
    return <Widget>[
      FilledButton.tonalIcon(
        key: const Key(
          McpBuiltInServerExposurePanelConstants.generateTokenBtnKey,
        ),
        icon: const Icon(
          Icons.autorenew_rounded,
          size: McpBuiltInServerExposurePanelConstants.actionIconSize,
        ),
        label: const Text(
          McpBuiltInServerExposurePanelConstants.rotateButtonLabel,
        ),
        onPressed: onGenerateAuthToken,
      ),
      IconButton(
        key: const Key(McpBuiltInServerExposurePanelConstants.copyTokenBtnKey),
        tooltip: McpBuiltInServerExposurePanelConstants.copyHeaderTooltip,
        constraints: const BoxConstraints(
          minWidth: LayoutConstants.compactButtonRowHeight,
          minHeight: LayoutConstants.compactButtonRowHeight,
        ),
        icon: const Icon(
          Icons.copy_rounded,
          size: McpBuiltInServerExposurePanelConstants.actionIconSize,
        ),
        onPressed: () {
          Clipboard.setData(
            ClipboardData(
              text:
                  '${McpBuiltInServerExposurePanelConstants.authHeaderPrefix}${authTokenController.text.trim()}',
            ),
          );
        },
      ),
    ];
  }

  static bool _supportsUnixSocket(TargetPlatform platform) {
    if (kIsWeb) {
      return false;
    }
    return platform != TargetPlatform.android && platform != TargetPlatform.iOS;
  }

  Widget _buildScopeChips(TargetPlatform platform) {
    final bool allowUnixSocket = _supportsUnixSocket(platform);
    return Wrap(
      key: const Key(McpBuiltInServerExposurePanelConstants.scopeSelectorKey),
      spacing: LayoutConstants.spacingFine,
      runSpacing: LayoutConstants.spacingFine,
      children: McpServerExposureScopeUi.values
          .where(
            (McpServerExposureScopeUi s) =>
                s != McpServerExposureScopeUi.disabled &&
                (allowUnixSocket ||
                    s != McpServerExposureScopeUi.unixSocketOnly),
          )
          .map(
            (McpServerExposureScopeUi s) => ChoiceChip(
              avatar: Icon(
                s.icon,
                size: McpBuiltInServerExposurePanelConstants.chipIconSize,
              ),
              visualDensity: VisualDensity.compact,
              label: Text(s.label),
              selected: exposureScope == s,
              onSelected: (bool selected) {
                if (!selected) return;
                onExposureScopeChanged(s);
                onToggleExposeBuiltinToolsAsServer?.call(true);
              },
            ),
          )
          .toList(growable: false),
    );
  }

  Widget _buildAuthTokenPanel(ThemeData theme) {
    return Column(
      key: const Key(McpBuiltInServerExposurePanelConstants.authTokenPanelKey),
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        const Divider(height: LayoutConstants.spacingSmall),
        SwitchListTile(
          key: const Key(
            McpBuiltInServerExposurePanelConstants.requireTokenSwitchKey,
          ),
          contentPadding: EdgeInsets.zero,
          dense: true,
          title: const Text(
            McpBuiltInServerExposurePanelConstants.requireTokenTitle,
          ),
          subtitle: const Text(
            McpBuiltInServerExposurePanelConstants.requireTokenSubtitle,
          ),
          value: requireAuthToken,
          onChanged: onToggleRequireAuthToken,
        ),
        if (requireAuthToken) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingExtraSmall),
          LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final bool isCompact = constraints.maxWidth <
                  McpBuiltInServerExposurePanelConstants
                      .compactTokenRowBreakpoint;
              if (isCompact) {
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: <Widget>[
                    _buildTokenField(),
                    const SizedBox(
                      height: LayoutConstants.spacingExtraSmall,
                    ),
                    Wrap(
                      spacing: LayoutConstants.spacingExtraSmall,
                      runSpacing: LayoutConstants.spacingMicro,
                      alignment: WrapAlignment.end,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: _buildTokenActionButtons(),
                    ),
                  ],
                );
              }
              return Row(
                children: <Widget>[
                  Expanded(child: _buildTokenField()),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  ..._buildTokenActionButtons(),
                ],
              );
            },
          ),
        ],
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isExposed =
        !isWeb && exposureScope != McpServerExposureScopeUi.disabled;

    return Column(
      key: const Key(McpBuiltInServerExposurePanelConstants.panelKey),
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        SwitchListTile(
          key: const Key(
            McpBuiltInServerExposurePanelConstants.exposeSwitchKey,
          ),
          contentPadding: EdgeInsets.zero,
          dense: true,
          title: const Text(
            McpBuiltInServerExposurePanelConstants.exposeBuiltinTitle,
          ),
          subtitle: Text(
            isWeb
                ? McpBuiltInServerExposurePanelConstants
                    .desktopAndMobileOnlySubtitle
                : exposureScope.subtitle,
            style: theme.textTheme.bodySmall,
          ),
          value: isExposed,
          onChanged: isWeb
              ? null
              : (bool val) {
                  final McpServerExposureScopeUi next = val
                      ? (exposureScope == McpServerExposureScopeUi.disabled
                          ? McpServerExposureScopeUi.loopbackOnly
                          : exposureScope)
                      : McpServerExposureScopeUi.disabled;
                  onExposureScopeChanged(next);
                  onToggleExposeBuiltinToolsAsServer?.call(val);
                },
        ),
        if (isExposed) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingFine),
          _buildScopeChips(theme.platform),
          const SizedBox(height: LayoutConstants.spacingFine),
          _buildAuthTokenPanel(theme),
        ],
      ],
    );
  }
}
