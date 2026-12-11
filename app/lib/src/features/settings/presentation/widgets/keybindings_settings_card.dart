import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/platform_utils.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../../project/presentation/file_preview_workbench/rich_editor_widget.dart';
import '../../data/settings_config_gateway.dart';
import 'settings_card_header.dart';

/// Settings › Appearance card exposing `[keybindings]` modal Vim editing,
/// leader key configuration, and editor shortcut reference (`L150.C.2`).
class KeybindingsSettingsCard extends ConsumerStatefulWidget {
  const KeybindingsSettingsCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.initialProvenance,
    this.onChanged,
  });

  final SettingsConfigGateway? gateway;
  final ConfigKeybindingsDto? initialConfig;
  final List<frb_config.ConfigProvenanceItemDto>? initialProvenance;
  final ValueChanged<ConfigKeybindingsDto>? onChanged;

  static const Key cardKey =
      Key(ToolActionConstants.keybindingsSettingsCardKey);
  static const Key resetDefaultsKey =
      Key(ToolActionConstants.keybindingsResetDefaultsKey);
  static const Key vimModeSwitchKey =
      Key(ToolActionConstants.keybindingsVimModeSwitchKey);
  static const Key leaderKeyFieldKey =
      Key(ToolActionConstants.keybindingsLeaderKeyFieldKey);
  static const Key shortcutReferenceTableKey = Key(
    ToolActionConstants.keybindingsShortcutReferenceTableKey,
  );
  static const Key errorBannerKey = Key(
    ToolActionConstants.keybindingsErrorBannerKey,
  );

  static Key leaderPresetChipKey(String preset) =>
      Key('${ToolActionConstants.keybindingsLeaderPresetPrefix}$preset');

  static const String cardTitle = KeybindingsSettingsCardConstants.cardTitle;
  static const String cardTitleCompact =
      KeybindingsSettingsCardConstants.cardTitleCompact;
  static const String cardSubtitle =
      KeybindingsSettingsCardConstants.cardSubtitle;
  static const String resetDefaultsLabel =
      KeybindingsSettingsCardConstants.resetDefaultsLabel;
  static const String resetCompactLabel =
      KeybindingsSettingsCardConstants.resetCompactLabel;
  static const String vimModeTitle =
      KeybindingsSettingsCardConstants.vimModeTitle;
  static const String vimModeSubtitle =
      KeybindingsSettingsCardConstants.vimModeSubtitle;
  static const String leaderKeyHeading =
      KeybindingsSettingsCardConstants.leaderKeyHeading;
  static const String leaderKeyFieldLabel =
      KeybindingsSettingsCardConstants.leaderKeyFieldLabel;
  static const String emptyLeaderKeyError =
      KeybindingsSettingsCardConstants.emptyLeaderKeyError;
  static const String shortcutReferenceHeading =
      KeybindingsSettingsCardConstants.shortcutReferenceHeading;

  @override
  ConsumerState<KeybindingsSettingsCard> createState() =>
      _KeybindingsSettingsCardState();
}

@immutable
final class _EditorShortcutReference {
  const _EditorShortcutReference({
    required this.keyLabel,
    required this.description,
    this.usesPrimaryModifier = false,
  });

  final String keyLabel;
  final String description;
  final bool usesPrimaryModifier;

  String get formattedChord =>
      usesPrimaryModifier ? PlatformUtils.formatShortcut(keyLabel) : keyLabel;
}

class _KeybindingsSettingsCardState
    extends ConsumerState<KeybindingsSettingsCard> {
  static const String _vimModeProvenanceKey = 'keybindings.vim_mode';
  static const String _leaderKeyProvenanceKey = 'keybindings.leader_key';

  static const List<_EditorShortcutReference> _vimShortcutRows =
      <_EditorShortcutReference>[
    _EditorShortcutReference(
      keyLabel: 'Esc',
      description: 'Enter Normal mode (Vim)',
    ),
    _EditorShortcutReference(
      keyLabel: 'i / a',
      description: 'Enter Insert mode (Vim)',
    ),
    _EditorShortcutReference(
      keyLabel: 'v',
      description: 'Toggle Visual selection (Vim)',
    ),
    _EditorShortcutReference(
      keyLabel: 'h / j / k / l',
      description: 'Move left / down / up / right (Vim)',
    ),
    _EditorShortcutReference(
      keyLabel: '0 / \$',
      description: 'Jump to start / end of line (Vim)',
    ),
  ];

  static const List<_EditorShortcutReference> _standardShortcutRows =
      <_EditorShortcutReference>[
    _EditorShortcutReference(
      keyLabel: '/',
      description: 'Toggle line comment',
      usesPrimaryModifier: true,
    ),
    _EditorShortcutReference(
      keyLabel: 'F',
      description: 'Toggle Find & Replace bar',
      usesPrimaryModifier: true,
    ),
    _EditorShortcutReference(
      keyLabel: 'S',
      description: 'Save active file',
      usesPrimaryModifier: true,
    ),
  ];

  late ConfigKeybindingsDto _config;
  late final TextEditingController _leaderController;
  bool _showCustomLeaderField = false;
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
    _config = widget.initialConfig ?? const ConfigKeybindingsDto();
    _leaderController = TextEditingController(text: _config.leaderKey);
    _showCustomLeaderField =
        !ConfigKeybindingsDto.presetLeaderKeys.contains(_config.leaderKey);
    if (widget.initialProvenance != null) {
      _provenance = widget.initialProvenance!;
    }
    _syncEditorNotifier(_config);
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant KeybindingsSettingsCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(_updatesSub, tag: 'KeybindingsSettingsCard'),
      );
      _updatesSub = null;
      _hydrateFromGateway();
    } else if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
        _leaderController.text = _config.leaderKey;
      });
      _syncEditorNotifier(widget.initialConfig!);
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(_updatesSub, tag: 'KeybindingsSettingsCard'),
    );
    _leaderController.dispose();
    super.dispose();
  }

  void _syncEditorNotifier(ConfigKeybindingsDto dto) {
    activeEditorKeybindingsNotifier.value = dto;
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'KeybindingsSettingsCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        final ConfigKeybindingsDto resolved = dto.keybindings;
        setState(() {
          _config = resolved;
          if (_leaderController.text != resolved.leaderKey) {
            _leaderController.text = resolved.leaderKey;
          }
          _provenance = dto.provenance;
        });
        _syncEditorNotifier(resolved);
      },
    );

    try {
      _updatesSub = gateway.updates().listen(
        (frb_config.ConfigOverviewDto dto) {
          if (!mounted) {
            return;
          }
          final ConfigKeybindingsDto resolved = dto.keybindings;
          setState(() {
            _config = resolved;
            if (_leaderController.text != resolved.leaderKey) {
              _leaderController.text = resolved.leaderKey;
            }
            _provenance = dto.provenance;
          });
          _syncEditorNotifier(resolved);
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[KeybindingsSettingsCard] stream update error: $err',
          );
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[KeybindingsSettingsCard] updates subscription skipped: $err',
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

  Future<void> _applyKeybindings(ConfigKeybindingsDto next) async {
    final String trimmedLeader = next.leaderKey.trim();
    if (trimmedLeader.isEmpty) {
      setState(() {
        _errorText = KeybindingsSettingsCardConstants.emptyLeaderKeyError;
      });
      return;
    }
    final ConfigKeybindingsDto sanitized = next.copyWith(
      leaderKey: trimmedLeader,
    );
    _syncEditorNotifier(sanitized);
    setState(() {
      _config = sanitized;
      if (_leaderController.text != sanitized.leaderKey) {
        _leaderController.text = sanitized.leaderKey;
      }
      _saving = true;
      _errorText = null;
    });
    widget.onChanged?.call(sanitized);
    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(
        SettingsKeybindingsPatch.fromDto(sanitized),
      );
      if (!mounted) {
        return;
      }
      final ConfigKeybindingsDto resolved = saved.keybindings;
      _syncEditorNotifier(resolved);
      setState(() {
        _config = resolved;
        if (_leaderController.text != resolved.leaderKey) {
          _leaderController.text = resolved.leaderKey;
        }
        _provenance = saved.provenance;
        _saving = false;
      });
    } on Object catch (err, st) {
      debugPrint('[KeybindingsSettingsCard] applyPatch failed: $err\n$st');
      if (mounted) {
        setState(() {
          _saving = false;
          _errorText = err.toString();
        });
      }
    }
  }

  Widget _buildResetButton(
    BuildContext context,
    bool isCompact,
    bool isDefault,
  ) {
    final ColorScheme scheme = Theme.of(context).colorScheme;
    final Color fg = scheme.onSurface;
    final Color disabledFg = scheme.onSurfaceVariant.withValues(alpha: 0.65);
    return TextButton.icon(
      key: KeybindingsSettingsCard.resetDefaultsKey,
      style: isCompact
          ? TextButton.styleFrom(
              foregroundColor: fg,
              disabledForegroundColor: disabledFg,
              visualDensity: VisualDensity.compact,
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
                vertical: LayoutConstants.spacingMicro,
              ),
            )
          : TextButton.styleFrom(
              foregroundColor: fg,
              disabledForegroundColor: disabledFg,
            ),
      onPressed: _saving || isDefault
          ? null
          : () {
              _showCustomLeaderField = false;
              _applyKeybindings(const ConfigKeybindingsDto());
            },
      icon: const Icon(
        Icons.restart_alt,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: Text(
        isCompact
            ? KeybindingsSettingsCardConstants.resetCompactLabel
            : KeybindingsSettingsCardConstants.resetDefaultsLabel,
      ),
    );
  }

  Widget _buildSavingSpinner() {
    return const Padding(
      padding: EdgeInsets.only(right: LayoutConstants.spacingSmall),
      child: SizedBox(
        width: LayoutConstants.iconSizeSmall,
        height: LayoutConstants.iconSizeSmall,
        child: CircularProgressIndicator(
          strokeWidth: LayoutConstants.progressIndicatorStrokeWidth,
        ),
      ),
    );
  }

  Widget _buildHeaderSection(bool isDefault) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.keybindingsCardBreakpoint;
        final String title = isCompact
            ? KeybindingsSettingsCardConstants.cardTitleCompact
            : KeybindingsSettingsCardConstants.cardTitle;
        final Widget resetBtn =
            _buildResetButton(context, isCompact, isDefault);

        return Row(
          children: <Widget>[
            Expanded(
              child: SettingsCardHeader(
                icon: Icons.keyboard_alt_outlined,
                svgGlyph: OnboardingSvgGlyph.keyboard,
                title: title,
              ),
            ),
            if (_saving) _buildSavingSpinner(),
            resetBtn,
          ],
        );
      },
    );
  }

  Widget _buildLeaderKeySection(
    ThemeData theme,
    ConfigKeybindingsDto kb,
    frb_config.ConfigProvenanceItemDto? leaderProv,
  ) {
    final bool isCustomSelected = _showCustomLeaderField ||
        !ConfigKeybindingsDto.presetLeaderKeys.contains(kb.leaderKey);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          children: <Widget>[
            Expanded(
              child: Text(
                KeybindingsSettingsCardConstants.leaderKeyHeading,
                style: theme.textTheme.labelMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            if (leaderProv != null && leaderProv.layer != 'default')
              _KeybindingProvenancePill(item: leaderProv),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingSmall,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: <Widget>[
            for (final String preset in ConfigKeybindingsDto.presetLeaderKeys)
              ChoiceChip(
                key: KeybindingsSettingsCard.leaderPresetChipKey(preset),
                label: Text(preset),
                selected: !_showCustomLeaderField && kb.leaderKey == preset,
                onSelected: _saving
                    ? null
                    : (_) {
                        setState(() => _showCustomLeaderField = false);
                        _applyKeybindings(kb.copyWith(leaderKey: preset));
                      },
              ),
            ChoiceChip(
              key: KeybindingsSettingsCard.leaderPresetChipKey('custom'),
              label: const Text('Custom'),
              selected: isCustomSelected,
              onSelected: _saving
                  ? null
                  : (_) {
                      setState(() => _showCustomLeaderField = true);
                    },
            ),
            if (isCustomSelected)
              SizedBox(
                width: LayoutConstants.keybindingsLeaderFieldWidth,
                child: TextField(
                  key: KeybindingsSettingsCard.leaderKeyFieldKey,
                  controller: _leaderController,
                  enabled: !_saving,
                  style: const TextStyle(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: LayoutConstants.fontSizeMonospaceKeybinding,
                  ),
                  decoration: const InputDecoration(
                    hintText:
                        KeybindingsSettingsCardConstants.leaderKeyFieldLabel,
                    isDense: true,
                    contentPadding: EdgeInsets.symmetric(
                      horizontal: LayoutConstants.spacingCompact,
                      vertical: LayoutConstants.spacingSmall,
                    ),
                  ),
                  onSubmitted: (String value) => _applyKeybindings(
                    kb.copyWith(leaderKey: value),
                  ),
                ),
              ),
          ],
        ),
      ],
    );
  }

  Widget _buildShortcutReferenceTable(
    ThemeData theme,
    ColorScheme scheme, {
    required bool vimMode,
  }) {
    final List<_EditorShortcutReference> visibleRows =
        <_EditorShortcutReference>[
      if (vimMode) ..._vimShortcutRows,
      ..._standardShortcutRows,
    ];
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrowTable = constraints.maxWidth <
            LayoutConstants.workspaceInstructionsNarrowBreakpoint;
        final double chordColWidth = isNarrowTable
            ? LayoutConstants.keybindingsShortcutChordCompactWidth
            : LayoutConstants.keybindingsShortcutChordWidth;
        return Padding(
          key: KeybindingsSettingsCard.shortcutReferenceTableKey,
          padding: const EdgeInsets.symmetric(
              vertical: LayoutConstants.spacingMicro),
          child: Column(
            children: <Widget>[
              for (final _EditorShortcutReference shortcut in visibleRows)
                Padding(
                  padding: const EdgeInsets.symmetric(
                    vertical: LayoutConstants.shortcutRowVerticalPadding,
                  ),
                  child: Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      SizedBox(
                        width: chordColWidth,
                        child: Text(
                          shortcut.formattedChord,
                          style: theme.textTheme.bodySmall?.copyWith(
                            fontFamily: ThemeConstants.monospaceFontFamily,
                            fontFamilyFallback:
                                ThemeConstants.monospaceFontFallback,
                            fontSize: isNarrowTable
                                ? LayoutConstants.fontSizeCaption
                                : null,
                            fontWeight: FontWeight.w600,
                            color: scheme.onSurface,
                          ),
                        ),
                      ),
                      Expanded(
                        child: Text(
                          shortcut.description,
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: scheme.onSurfaceVariant,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
            ],
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final ConfigKeybindingsDto kb = _config;

    final bool isDefault = kb.vimMode == ConfigKeybindingsDto.defaultVimMode &&
        kb.leaderKey == ConfigKeybindingsDto.defaultLeaderKey;

    final frb_config.ConfigProvenanceItemDto? vimProv = _provenanceFor(
      _vimModeProvenanceKey,
    );
    final frb_config.ConfigProvenanceItemDto? leaderProv = _provenanceFor(
      _leaderKeyProvenanceKey,
    );

    return Card(
      key: KeybindingsSettingsCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderSection(isDefault),
            const SizedBox(height: LayoutConstants.spacingTiny),
            SwitchListTile(
              key: KeybindingsSettingsCard.vimModeSwitchKey,
              contentPadding: EdgeInsets.zero,
              title: Wrap(
                spacing: LayoutConstants.spacingSmall,
                crossAxisAlignment: WrapCrossAlignment.center,
                children: <Widget>[
                  const Text(KeybindingsSettingsCardConstants.vimModeTitle),
                  if (vimProv != null && vimProv.layer != 'default')
                    _KeybindingProvenancePill(item: vimProv),
                ],
              ),
              subtitle: const Text(
                KeybindingsSettingsCardConstants.vimModeSubtitle,
              ),
              value: kb.vimMode,
              onChanged: _saving
                  ? null
                  : (bool enabled) {
                      final String effectiveLeader =
                          _leaderController.text.trim().isNotEmpty
                              ? _leaderController.text.trim()
                              : kb.leaderKey;
                      _applyKeybindings(
                        kb.copyWith(
                          vimMode: enabled,
                          leaderKey: effectiveLeader,
                        ),
                      );
                    },
            ),
            if (kb.vimMode) ...<Widget>[
              const Divider(height: LayoutConstants.spacingLarge),
              _buildLeaderKeySection(theme, kb, leaderProv),
            ],
            const Divider(height: LayoutConstants.spacingLarge),
            Text(
              KeybindingsSettingsCardConstants.shortcutReferenceHeading,
              style: theme.textTheme.labelMedium?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildShortcutReferenceTable(
              theme,
              scheme,
              vimMode: kb.vimMode,
            ),
            if (_errorText != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                _errorText!,
                key: KeybindingsSettingsCard.errorBannerKey,
                style: theme.textTheme.bodySmall?.copyWith(color: scheme.error),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _KeybindingProvenancePill extends StatelessWidget {
  const _KeybindingProvenancePill({required this.item});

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

/// Centralized layout strings and constants for [KeybindingsSettingsCard].
abstract final class KeybindingsSettingsCardConstants {
  static const String cardTitle = 'Keyboard & Editor Keybindings';
  static const String cardTitleCompact = 'Editor Keybindings';
  static const String cardSubtitle = 'Vim editing and editor shortcuts.';
  static const String resetDefaultsLabel = 'Reset Defaults';
  static const String resetCompactLabel = 'Reset';
  static const String vimModeTitle = 'Modal Vim Editing';
  static const String vimModeSubtitle =
      'Enable Normal, Insert, and Visual modes in the code editor';
  static const String leaderKeyHeading = 'Vim Leader Key';
  static const String leaderKeyFieldLabel = 'Leader key';
  static const String emptyLeaderKeyError = 'Leader key cannot be empty.';
  static const String shortcutReferenceHeading = 'Editor Shortcuts';
}
