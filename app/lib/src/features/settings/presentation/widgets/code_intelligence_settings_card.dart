import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/settings_config_gateway.dart';
import 'settings_card_header.dart';

/// Settings › Tools & Agents card exposing `[lsp]` language servers and
/// `[formatters]` post-edit code formatter status (`L150.C.3`).
class CodeIntelligenceSettingsCard extends ConsumerStatefulWidget {
  const CodeIntelligenceSettingsCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.initialProvenance,
    this.onChanged,
  });

  final SettingsConfigGateway? gateway;
  final ConfigCodeIntelligenceDto? initialConfig;
  final List<frb_config.ConfigProvenanceItemDto>? initialProvenance;
  final ValueChanged<ConfigCodeIntelligenceDto>? onChanged;

  static const Key cardKey = Key(ToolActionConstants.codeIntelligenceCardKey);
  static const Key lspEnabledSwitchKey = Key(
    ToolActionConstants.codeIntelligenceLspEnabledSwitchKey,
  );
  static const Key formatOnSaveSwitchKey = Key(
    ToolActionConstants.codeIntelligenceFormatOnSaveSwitchKey,
  );
  static const Key emptyLspBannerKey = Key(
    ToolActionConstants.codeIntelligenceEmptyLspBannerKey,
  );
  static const Key errorBannerKey = Key(
    ToolActionConstants.codeIntelligenceErrorBannerKey,
  );

  static Key lspRowKey(String id) =>
      Key('${ToolActionConstants.codeIntelligenceLspRowPrefix}$id');
  static Key lspStatusChipKey(String id) =>
      Key('${ToolActionConstants.codeIntelligenceLspStatusPrefix}$id');
  static Key formatterRowKey(String id) =>
      Key('${ToolActionConstants.codeIntelligenceFormatterRowPrefix}$id');
  static Key formatterStatusChipKey(String id) =>
      Key('${ToolActionConstants.codeIntelligenceFormatterStatusPrefix}$id');

  @override
  ConsumerState<CodeIntelligenceSettingsCard> createState() =>
      _CodeIntelligenceSettingsCardState();
}

class _CodeIntelligenceSettingsCardState
    extends ConsumerState<CodeIntelligenceSettingsCard> {
  static const String _lspEnabledProvenanceKey = 'lsp.enabled';
  static const String _formatOnEditProvenanceKey = 'formatters.format_on_edit';

  late ConfigCodeIntelligenceDto _config;
  List<frb_config.ConfigProvenanceItemDto> _provenance =
      const <frb_config.ConfigProvenanceItemDto>[];
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;
  bool _saving = false;
  String? _errorText;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigCodeIntelligenceDto();
    if (widget.initialProvenance != null) {
      _provenance = widget.initialProvenance!;
    }
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant CodeIntelligenceSettingsCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(
          _updatesSub,
          tag: 'CodeIntelligenceSettingsCard',
        ),
      );
      _updatesSub = null;
      _hydrateFromGateway();
    } else if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
      });
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(
        _updatesSub,
        tag: 'CodeIntelligenceSettingsCard',
      ),
    );
    super.dispose();
  }

  static ConfigCodeIntelligenceDto _resolveCodeIntelligence(
    frb_config.ConfigOverviewDto dto,
  ) {
    final ConfigCodeIntelligenceDto base = dto.codeIntelligence;
    if (!base.lspEnabled && base.lspServers.isEmpty) {
      final List<ConfigLspServerDto> configuredServers =
          ConfigCodeIntelligenceDto.fromToml(
        const CodeIntelligencePatch(lspEnabled: true)
            .applyToTomlText(dto.tomlText),
      ).lspServers;
      if (configuredServers.isNotEmpty) {
        return base.copyWith(lspServers: configuredServers);
      }
    }
    return base;
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'CodeIntelligenceSettingsCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _config = _resolveCodeIntelligence(dto);
          _provenance = dto.provenance;
        });
      },
    );

    try {
      _updatesSub = gateway.updates().listen(
        (frb_config.ConfigOverviewDto dto) {
          if (!mounted) {
            return;
          }
          setState(() {
            _config = _resolveCodeIntelligence(dto);
            _provenance = dto.provenance;
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[CodeIntelligenceSettingsCard] stream update error: $err',
          );
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[CodeIntelligenceSettingsCard] updates subscription skipped: $err',
      );
    }
  }

  frb_config.ConfigProvenanceItemDto? _provenanceFor(String key) {
    for (final frb_config.ConfigProvenanceItemDto item in _provenance) {
      if (item.key == key) {
        return item;
      }
    }
    return null;
  }

  Future<void> _applyPatch(CodeIntelligencePatch patch) async {
    final ConfigCodeIntelligenceDto optimistic = _config.copyWith(
      lspEnabled: patch.lspEnabled ?? _config.lspEnabled,
      formatOnEdit: patch.formatOnSave ?? _config.formatOnEdit,
    );
    setState(() {
      _config = optimistic;
      _saving = true;
      _errorText = null;
    });
    widget.onChanged?.call(optimistic);
    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(patch);
      if (!mounted) {
        return;
      }
      setState(() {
        _config = _resolveCodeIntelligence(saved);
        _provenance = saved.provenance;
        _saving = false;
      });
    } on Object catch (err, st) {
      debugPrint('[CodeIntelligenceSettingsCard] applyPatch failed: $err\n$st');
      if (mounted) {
        setState(() {
          _saving = false;
          _errorText = err.toString();
        });
      }
    }
  }

  Future<void> _toggleLspEnabled(bool enabled) {
    return _applyPatch(CodeIntelligencePatch(lspEnabled: enabled));
  }

  Future<void> _toggleFormatOnSave(bool formatOnEdit) {
    return _applyPatch(CodeIntelligencePatch(formatOnSave: formatOnEdit));
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final ConfigCodeIntelligenceDto codeIntelligence = _config;

    return Card(
      key: CodeIntelligenceSettingsCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              children: <Widget>[
                const Expanded(
                  child: SettingsCardHeader(
                    icon: Icons.code_rounded,
                    iconColor: ThemeConstants.primarySeedColor,
                    title: CodeIntelligenceSettingsCardConstants.cardTitle,
                  ),
                ),
                if (_saving)
                  const Padding(
                    padding: EdgeInsets.only(
                      left: LayoutConstants.spacingSmall,
                    ),
                    child: SizedBox(
                      width: LayoutConstants.iconSizeSmall,
                      height: LayoutConstants.iconSizeSmall,
                      child: CircularProgressIndicator(
                        strokeWidth:
                            LayoutConstants.progressIndicatorStrokeWidth,
                      ),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              CodeIntelligenceSettingsCardConstants.cardSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: scheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildTogglesSection(codeIntelligence),
            const Divider(height: LayoutConstants.spacingLarge),
            _buildLspServersSection(theme, scheme, codeIntelligence),
            const Divider(height: LayoutConstants.spacingLarge),
            _buildFormattersSection(theme, scheme, codeIntelligence),
            if (_errorText != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                _errorText!,
                key: CodeIntelligenceSettingsCard.errorBannerKey,
                style: theme.textTheme.bodySmall?.copyWith(color: scheme.error),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildTogglesSection(ConfigCodeIntelligenceDto codeIntelligence) {
    final frb_config.ConfigProvenanceItemDto? lspProv = _provenanceFor(
      _lspEnabledProvenanceKey,
    );
    final frb_config.ConfigProvenanceItemDto? fmtProv = _provenanceFor(
      _formatOnEditProvenanceKey,
    );
    return Column(
      children: <Widget>[
        SwitchListTile(
          key: CodeIntelligenceSettingsCard.lspEnabledSwitchKey,
          contentPadding: EdgeInsets.zero,
          title: Wrap(
            spacing: LayoutConstants.spacingSmall,
            runSpacing: LayoutConstants.spacingMicro,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: <Widget>[
              const Text(
                CodeIntelligenceSettingsCardConstants.lspDiagnosticsTitle,
              ),
              if (lspProv != null) _ProvenanceBadge(item: lspProv),
            ],
          ),
          subtitle: const Text(
            CodeIntelligenceSettingsCardConstants.lspDiagnosticsSubtitle,
          ),
          value: codeIntelligence.lspEnabled,
          onChanged: _saving ? null : _toggleLspEnabled,
        ),
        SwitchListTile(
          key: CodeIntelligenceSettingsCard.formatOnSaveSwitchKey,
          contentPadding: EdgeInsets.zero,
          title: Wrap(
            spacing: LayoutConstants.spacingSmall,
            runSpacing: LayoutConstants.spacingMicro,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: <Widget>[
              const Text(
                CodeIntelligenceSettingsCardConstants.formatOnSaveTitle,
              ),
              if (fmtProv != null) _ProvenanceBadge(item: fmtProv),
            ],
          ),
          subtitle: const Text(
            CodeIntelligenceSettingsCardConstants.formatOnSaveSubtitle,
          ),
          value: codeIntelligence.formatOnEdit,
          onChanged: _saving ? null : _toggleFormatOnSave,
        ),
      ],
    );
  }

  Widget _buildLspServersSection(
    ThemeData theme,
    ColorScheme scheme,
    ConfigCodeIntelligenceDto codeIntelligence,
  ) {
    final bool hasNoLspServers = codeIntelligence.lspServers.isEmpty;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          CodeIntelligenceSettingsCardConstants.lspServersHeading,
          style: theme.textTheme.titleSmall,
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        if (hasNoLspServers)
          Container(
            key: CodeIntelligenceSettingsCard.emptyLspBannerKey,
            width: double.infinity,
            padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
            decoration: BoxDecoration(
              color: scheme.surfaceContainerHighest,
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
            ),
            child: Text(
              CodeIntelligenceSettingsCardConstants.emptyLspBanner,
              style: theme.textTheme.bodySmall?.copyWith(
                color: scheme.onSurfaceVariant,
              ),
            ),
          )
        else
          Column(
            children: <Widget>[
              for (int i = 0;
                  i < codeIntelligence.lspServers.length;
                  i++) ...<Widget>[
                if (i > 0)
                  const Divider(height: LayoutConstants.resizeDividerWidth),
                _LspServerRow(
                  server: codeIntelligence.lspServers[i],
                  lspEnabled: codeIntelligence.lspEnabled,
                ),
              ],
            ],
          ),
      ],
    );
  }

  Widget _buildFormattersSection(
    ThemeData theme,
    ColorScheme scheme,
    ConfigCodeIntelligenceDto codeIntelligence,
  ) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          CodeIntelligenceSettingsCardConstants.formattersHeading,
          style: theme.textTheme.titleSmall,
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Column(
          children: <Widget>[
            for (int i = 0;
                i < codeIntelligence.formatters.length;
                i++) ...<Widget>[
              if (i > 0)
                const Divider(height: LayoutConstants.resizeDividerWidth),
              _FormatterRow(
                formatter: codeIntelligence.formatters[i],
                formatOnEdit: codeIntelligence.formatOnEdit,
              ),
            ],
          ],
        ),
      ],
    );
  }
}

class _LspServerRow extends StatelessWidget {
  const _LspServerRow({
    required this.server,
    required this.lspEnabled,
  });

  final ConfigLspServerDto server;
  final bool lspEnabled;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final bool isEffectiveActive = server.enabled && lspEnabled;
    final String commandLine = server.commandLine.trim();
    final bool showCommandLine =
        commandLine.isNotEmpty && commandLine != server.id.trim();
    return Padding(
      key: CodeIntelligenceSettingsCard.lspRowKey(server.id),
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingExtraSmall,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              Expanded(
                child: Text(
                  server.id,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              _StatusChip(
                key: CodeIntelligenceSettingsCard.lspStatusChipKey(server.id),
                active: isEffectiveActive,
              ),
            ],
          ),
          if (showCommandLine) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingMicro),
            Text(
              server.commandLine,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                color: scheme.onSurfaceVariant,
              ),
            ),
          ],
          if (server.formattedExtensions.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            Wrap(
              spacing: LayoutConstants.spacingTiny,
              runSpacing: LayoutConstants.spacingTiny,
              children: <Widget>[
                for (final String ext in server.formattedExtensions)
                  _ExtensionBadge(extensionLabel: ext),
              ],
            ),
          ],
        ],
      ),
    );
  }
}

class _FormatterRow extends StatelessWidget {
  const _FormatterRow({
    required this.formatter,
    required this.formatOnEdit,
  });

  final ConfigFormatterDto formatter;
  final bool formatOnEdit;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final bool isEffectiveActive = formatter.enabled && formatOnEdit;
    return Padding(
      key: CodeIntelligenceSettingsCard.formatterRowKey(formatter.id),
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingExtraSmall,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              Expanded(
                child: Text(
                  formatter.id,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              _StatusChip(
                key: CodeIntelligenceSettingsCard.formatterStatusChipKey(
                  formatter.id,
                ),
                active: isEffectiveActive,
              ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingMicro),
          Text(
            formatter.commandLine,
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              color: scheme.onSurfaceVariant,
            ),
          ),
          if (formatter.formattedExtensions.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            Wrap(
              spacing: LayoutConstants.spacingTiny,
              runSpacing: LayoutConstants.spacingTiny,
              children: <Widget>[
                for (final String ext in formatter.formattedExtensions)
                  _ExtensionBadge(extensionLabel: ext),
              ],
            ),
          ],
        ],
      ),
    );
  }
}

class _ExtensionBadge extends StatelessWidget {
  const _ExtensionBadge({required this.extensionLabel});

  final String extensionLabel;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingExtraSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: scheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        extensionLabel,
        style: theme.textTheme.labelSmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          color: scheme.onSurfaceVariant,
        ),
      ),
    );
  }
}

class _StatusChip extends StatelessWidget {
  const _StatusChip({super.key, required this.active});

  final bool active;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final Color bgColor =
        active ? scheme.primaryContainer : scheme.surfaceContainerHighest;
    final Color fgColor =
        active ? scheme.onPrimaryContainer : scheme.onSurfaceVariant;
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: bgColor,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        active
            ? CodeIntelligenceSettingsCardConstants.statusActive
            : CodeIntelligenceSettingsCardConstants.statusDisabled,
        style: theme.textTheme.labelSmall?.copyWith(
          color: fgColor,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}

class _ProvenanceBadge extends StatelessWidget {
  const _ProvenanceBadge({required this.item});

  final frb_config.ConfigProvenanceItemDto item;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final String tooltip = item.sourceDetail != null
        ? '${item.key} (${item.layer}: ${item.sourceDetail})'
        : '${item.key} (${item.layer})';
    return Tooltip(
      message: tooltip,
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingMicro,
        ),
        decoration: BoxDecoration(
          color: scheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: Text(
          item.layer,
          style: theme.textTheme.labelSmall?.copyWith(
            color: scheme.onSurfaceVariant,
          ),
        ),
      ),
    );
  }
}

/// Centralized strings and layout constants for [CodeIntelligenceSettingsCard].
abstract final class CodeIntelligenceSettingsCardConstants {
  static const String cardTitle = 'Code Intelligence & Formatters';
  static const String cardSubtitle =
      'Language Server Protocol (LSP) diagnostics and automatic post-edit code formatting rules for workspace files.';
  static const String lspDiagnosticsTitle = 'LSP Diagnostics';
  static const String lspDiagnosticsSubtitle =
      'Query configured language servers for compiler and type diagnostics after file edits';
  static const String formatOnSaveTitle = 'Format on Save & Edit';
  static const String formatOnSaveSubtitle =
      'Automatically run language formatters after edit_file, write_file, and apply_patch';
  static const String lspServersHeading = 'Language Servers';
  static const String emptyLspBanner = 'No language servers configured';
  static const String formattersHeading = 'Code Formatters';
  static const String statusActive = 'Active';
  static const String statusDisabled = 'Disabled';
}
