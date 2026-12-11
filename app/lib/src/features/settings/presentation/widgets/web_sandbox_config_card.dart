import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../rust/api/personal_assistant.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'settings_card_header.dart';

/// Calm, flat-divider card for configuring `[web_sandbox]` backend mode,
/// persistent CDP endpoint, browser profile directory, JS eval, and external navigation (`L138.H.3`).
class WebSandboxConfigCard extends StatefulWidget {
  const WebSandboxConfigCard({
    super.key,
    this.initialConfig,
    this.onSave,
  });

  final WebSandboxConfigDto? initialConfig;
  final Future<void> Function(WebSandboxConfigDto)? onSave;

  static const Key cardKey = Key(ToolActionConstants.webSandboxConfigCardKey);
  static const Key backendDropdownKey =
      Key(ToolActionConstants.webSandboxBackendDropdownKey);
  static const Key cdpUrlFieldKey =
      Key(ToolActionConstants.webSandboxCdpUrlFieldKey);
  static const Key userDataDirFieldKey =
      Key(ToolActionConstants.webSandboxUserDataDirFieldKey);
  static const Key allowJsEvalSwitchKey =
      Key(ToolActionConstants.webSandboxAllowJsEvalSwitchKey);
  static const Key allowExternalNavSwitchKey =
      Key(ToolActionConstants.webSandboxAllowExternalNavSwitchKey);
  static const Key saveButtonKey =
      Key(ToolActionConstants.webSandboxSaveButtonKey);
  static const Key statusTextKey =
      Key(ToolActionConstants.webSandboxStatusTextKey);

  @override
  State<WebSandboxConfigCard> createState() => _WebSandboxConfigCardState();
}

/// Centralized layout strings, titles, subtitles, and labels for [WebSandboxConfigCard].
abstract final class WebSandboxConfigCardConstants {
  static const String cardTitle = 'Web Search & Browser Sandbox';
  static const String cardSubtitle =
      'Search providers, page extraction, and browser isolation.';
  static const String backendModeTitle = 'Browser Sandbox Backend Mode';
  static const String backendModeSubtitle =
      'Selects how web_fetch and browser tools render and isolate pages';
  static const String cdpFieldLabel = 'CDP WebSocket Endpoint (optional)';
  static const String cdpFieldLabelCompact = 'CDP WebSocket Endpoint';
  static const String cdpFieldHint = 'ws://127.0.0.1:9222/devtools/browser/...';
  static const String userDataDirLabel = 'Browser Profile Directory (optional)';
  static const String userDataDirLabelCompact = 'Browser Profile Directory';
  static const String userDataDirHint = '.flm/browser-profile';
  static const String allowJsEvalTitle =
      'Allow JavaScript Evaluation in Sandbox';
  static const String allowJsEvalSubtitle =
      'Permit browser_eval_js inside CDP or WebView sessions (requires tool policy approval)';
  static const String allowExternalNavTitle =
      'Allow External Origin Navigation';
  static const String allowExternalNavSubtitle =
      'Local network addresses and local files stay blocked';
  static const String saveButtonLabel = 'Save Settings';
  static const String savedStatusLabel = 'Browser sandbox settings saved';
}

class _WebSandboxConfigCardState extends State<WebSandboxConfigCard> {
  WebSandboxConfigDto _config = const WebSandboxConfigDto();
  String? _statusMessage;
  bool _statusIsError = false;

  late final TextEditingController _cdpEndpointController;
  late final TextEditingController _userDataDirController;

  @override
  void initState() {
    super.initState();
    _cdpEndpointController = TextEditingController();
    _userDataDirController = TextEditingController();
    if (widget.initialConfig != null) {
      _config = widget.initialConfig!;
      _cdpEndpointController.text = _config.cdpEndpoint ?? '';
      _userDataDirController.text = _config.userDataDir ?? '';
    } else {
      _loadConfig();
    }
  }

  @override
  void didUpdateWidget(covariant WebSandboxConfigCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
        _cdpEndpointController.text = _config.cdpEndpoint ?? '';
        _userDataDirController.text = _config.userDataDir ?? '';
      });
    }
  }

  @override
  void dispose() {
    _cdpEndpointController.dispose();
    _userDataDirController.dispose();
    super.dispose();
  }

  Future<void> _loadConfig() async {
    if (!PersonalAssistantFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    try {
      final WebSandboxConfigDto loaded = await getWebSandboxConfigDto();
      if (!mounted) {
        return;
      }
      setState(() {
        _config = loaded;
        _cdpEndpointController.text = loaded.cdpEndpoint ?? '';
        _userDataDirController.text = loaded.userDataDir ?? '';
      });
    } on Object catch (err) {
      debugPrint('[WebSandboxConfigCard] getWebSandboxConfigDto failed: $err');
    }
  }

  Future<void> _saveConfig({WebSandboxConfigDto? overrideDto}) async {
    final String cdpText = _cdpEndpointController.text.trim();
    final String dirText = _userDataDirController.text.trim();
    final WebSandboxConfigDto candidate = (overrideDto ?? _config).copyWith(
      cdpEndpoint: cdpText.isEmpty ? null : cdpText,
      clearCdpEndpoint: cdpText.isEmpty,
      userDataDir: dirText.isEmpty ? null : dirText,
      clearUserDataDir: dirText.isEmpty,
    );
    if (widget.onSave != null) {
      try {
        await widget.onSave!(candidate);
        if (!mounted) {
          return;
        }
        setState(() {
          _config = candidate;
          _statusMessage = WebSandboxConfigCardConstants.savedStatusLabel;
          _statusIsError = false;
        });
      } on Object catch (err) {
        if (!mounted) {
          return;
        }
        setState(() {
          _statusMessage = '$err';
          _statusIsError = true;
        });
      }
      return;
    }
    try {
      final WebSandboxConfigDto saved = await setWebSandboxConfigDto(
        dto: candidate,
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _config = saved;
        _cdpEndpointController.text = saved.cdpEndpoint ?? '';
        _userDataDirController.text = saved.userDataDir ?? '';
        _statusMessage = WebSandboxConfigCardConstants.savedStatusLabel;
        _statusIsError = false;
      });
    } on Object catch (err) {
      if (!mounted) {
        return;
      }
      setState(() {
        _statusMessage = '$err';
        _statusIsError = true;
      });
    }
  }

  Widget _buildBackendModeSection(
    ThemeData theme,
    WebSandboxBackendModeUi currentMode,
  ) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.webSandboxBreakpoint;
        // Always expanded so long mode labels ellipsize inside the width the
        // layout grants (full width when compact, a bounded trailing slot
        // otherwise) instead of pushing the tile beyond its constraints.
        final Widget dropdown = DropdownButton<WebSandboxBackendModeUi>(
          key: WebSandboxConfigCard.backendDropdownKey,
          value: currentMode,
          isExpanded: true,
          underline: const SizedBox.shrink(),
          items: WebSandboxBackendModeUi.values
              .map(
                (WebSandboxBackendModeUi mode) =>
                    DropdownMenuItem<WebSandboxBackendModeUi>(
                  value: mode,
                  child: Text(
                    mode.label,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              )
              .toList(growable: false),
          onChanged: (WebSandboxBackendModeUi? next) {
            if (next != null) {
              _saveConfig(
                overrideDto: _config.copyWith(
                  backendMode: next.configValue,
                ),
              );
            }
          },
        );

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Text(
                WebSandboxConfigCardConstants.backendModeTitle,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
              dropdown,
            ],
          );
        }

        return ListTile(
          contentPadding: EdgeInsets.zero,
          title: const Text(
            WebSandboxConfigCardConstants.backendModeTitle,
          ),
          subtitle: const Text(
            WebSandboxConfigCardConstants.backendModeSubtitle,
          ),
          trailing: SizedBox(
            width: math.min(
              constraints.maxWidth *
                  LayoutConstants.webSandboxTrailingDropdownWidthFraction,
              LayoutConstants.webSandboxTrailingDropdownMaxWidth,
            ),
            child: dropdown,
          ),
        );
      },
    );
  }

  Widget _buildEndpointAndProfileFields() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.webSandboxBreakpoint;
        final Widget cdpField = TextField(
          key: WebSandboxConfigCard.cdpUrlFieldKey,
          controller: _cdpEndpointController,
          decoration: InputDecoration(
            isDense: true,
            labelText: isCompact
                ? WebSandboxConfigCardConstants.cdpFieldLabelCompact
                : WebSandboxConfigCardConstants.cdpFieldLabel,
            hintText: WebSandboxConfigCardConstants.cdpFieldHint,
          ),
        );
        final Widget dirField = TextField(
          key: WebSandboxConfigCard.userDataDirFieldKey,
          controller: _userDataDirController,
          decoration: InputDecoration(
            isDense: true,
            labelText: isCompact
                ? WebSandboxConfigCardConstants.userDataDirLabelCompact
                : WebSandboxConfigCardConstants.userDataDirLabel,
            hintText: WebSandboxConfigCardConstants.userDataDirHint,
          ),
        );

        if (isCompact) {
          return Column(
            children: <Widget>[
              cdpField,
              const SizedBox(height: LayoutConstants.spacingSmall),
              dirField,
            ],
          );
        }

        return Row(
          children: <Widget>[
            Expanded(child: cdpField),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(child: dirField),
          ],
        );
      },
    );
  }

  Widget _buildSaveAndStatusFooter(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.webSandboxBreakpoint;
        final Widget saveButton = OutlinedButton.icon(
          key: WebSandboxConfigCard.saveButtonKey,
          icon: const Icon(
            Icons.save_outlined,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text(
            WebSandboxConfigCardConstants.saveButtonLabel,
          ),
          onPressed: _saveConfig,
        );

        if (_statusMessage == null) {
          return Align(
            alignment: Alignment.centerLeft,
            child: saveButton,
          );
        }

        final Widget statusText = Text(
          _statusMessage!,
          key: WebSandboxConfigCard.statusTextKey,
          style: theme.textTheme.bodySmall?.copyWith(
            color: _statusIsError
                ? theme.colorScheme.error
                : theme.colorScheme.onSurfaceVariant,
          ),
        );

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              saveButton,
              const SizedBox(height: LayoutConstants.spacingSmall),
              statusText,
            ],
          );
        }

        return Row(
          children: <Widget>[
            saveButton,
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(child: statusText),
          ],
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final WebSandboxBackendModeUi currentMode =
        WebSandboxBackendModeUi.fromConfigValue(_config.backendMode);

    return Card(
      key: WebSandboxConfigCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.travel_explore_outlined,
              svgGlyph: OnboardingSvgGlyph.globe,
              title: WebSandboxConfigCardConstants.cardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              WebSandboxConfigCardConstants.cardSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildBackendModeSection(theme, currentMode),
            const Divider(height: LayoutConstants.resizeDividerWidth),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildEndpointAndProfileFields(),
            const SizedBox(height: LayoutConstants.spacingSmall),
            const Divider(height: LayoutConstants.resizeDividerWidth),
            SwitchListTile(
              key: WebSandboxConfigCard.allowJsEvalSwitchKey,
              contentPadding: EdgeInsets.zero,
              title: const Text(WebSandboxConfigCardConstants.allowJsEvalTitle),
              subtitle: const Text(
                WebSandboxConfigCardConstants.allowJsEvalSubtitle,
              ),
              value: _config.allowJsEval,
              onChanged: (bool val) {
                _saveConfig(overrideDto: _config.copyWith(allowJsEval: val));
              },
            ),
            const Divider(height: LayoutConstants.resizeDividerWidth),
            SwitchListTile(
              key: WebSandboxConfigCard.allowExternalNavSwitchKey,
              contentPadding: EdgeInsets.zero,
              title: const Text(
                WebSandboxConfigCardConstants.allowExternalNavTitle,
              ),
              subtitle: const Text(
                WebSandboxConfigCardConstants.allowExternalNavSubtitle,
              ),
              value: _config.allowExternalNavigation,
              onChanged: (bool val) {
                _saveConfig(
                  overrideDto: _config.copyWith(allowExternalNavigation: val),
                );
              },
            ),
            const Divider(height: LayoutConstants.resizeDividerWidth),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildSaveAndStatusFooter(theme),
          ],
        ),
      ),
    );
  }
}
