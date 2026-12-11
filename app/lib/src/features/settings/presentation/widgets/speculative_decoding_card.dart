import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/settings_config_gateway.dart';
import 'collapsible_settings_card.dart';

/// Settings › Models & Hardware card exposing `[speculative]` draft model and
/// n-gram corpus acceleration, proposed draft count bounds, and greedy threshold (`L151.B.2`).
class SpeculativeDecodingCard extends ConsumerStatefulWidget {
  const SpeculativeDecodingCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.onChanged,
    this.collapsible = false,
    this.initiallyExpanded = true,
  });

  final SettingsConfigGateway? gateway;
  final ConfigSpeculativeSectionDto? initialConfig;
  final ValueChanged<ConfigSpeculativeSectionDto>? onChanged;
  final bool collapsible;
  final bool initiallyExpanded;

  static const Key cardKey = Key(EngineSettingsConstants.speculativeCardKey);
  static const Key modeSegmentedButtonKey =
      Key(EngineSettingsConstants.speculativeModeSelectorKey);
  static const Key ngramPathFieldKey =
      Key(EngineSettingsConstants.speculativeNgramPathFieldKey);
  static const Key draftModelFieldKey =
      Key(EngineSettingsConstants.speculativeDraftModelFieldKey);
  static const Key draftMaxSliderKey =
      Key(EngineSettingsConstants.speculativeDraftMaxSliderKey);
  static const Key draftMaxValueKey =
      Key(EngineSettingsConstants.speculativeDraftMaxValueKey);
  static const Key draftMinSliderKey =
      Key(EngineSettingsConstants.speculativeDraftMinSliderKey);
  static const Key draftMinValueKey =
      Key(EngineSettingsConstants.speculativeDraftMinValueKey);
  static const Key draftPMinSliderKey =
      Key(EngineSettingsConstants.speculativeDraftPMinSliderKey);
  static const Key draftPMinValueKey =
      Key(EngineSettingsConstants.speculativeDraftPMinValueKey);
  static const Key errorBannerKey =
      Key(EngineSettingsConstants.speculativeErrorBannerKey);

  static const String cardTitle = EngineSettingsConstants.speculativeCardTitle;
  static const String cardSubtitle =
      EngineSettingsConstants.speculativeCardSubtitle;

  static const int minDraftMax = ConfigSpeculativeSectionDto.minDraftMax;
  static const int maxDraftMax = ConfigSpeculativeSectionDto.maxDraftMax;
  static const int minDraftMin = ConfigSpeculativeSectionDto.minDraftMin;
  static const double minDraftPMin = ConfigSpeculativeSectionDto.minDraftPMin;
  static const double maxDraftPMin = ConfigSpeculativeSectionDto.maxDraftPMin;

  @override
  ConsumerState<SpeculativeDecodingCard> createState() =>
      _SpeculativeDecodingCardState();
}

class _SpeculativeDecodingCardState
    extends ConsumerState<SpeculativeDecodingCard> {
  late ConfigSpeculativeSectionDto _config;
  late final TextEditingController _ngramController;
  late final TextEditingController _draftModelController;
  late final FocusNode _ngramFocusNode;
  late final FocusNode _draftModelFocusNode;
  String? _errorMessage;
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigSpeculativeSectionDto();
    _ngramController = TextEditingController(text: _config.ngramStatic ?? '');
    _draftModelController =
        TextEditingController(text: _config.draftModel ?? '');
    _ngramFocusNode = FocusNode();
    _draftModelFocusNode = FocusNode();
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant SpeculativeDecodingCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(_updatesSub, tag: 'SpeculativeDecodingCard'),
      );
      _updatesSub = null;
      _hydrateFromGateway();
    } else if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
        _syncControllers();
      });
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(_updatesSub, tag: 'SpeculativeDecodingCard'),
    );
    _ngramFocusNode.dispose();
    _draftModelFocusNode.dispose();
    _ngramController.dispose();
    _draftModelController.dispose();
    super.dispose();
  }

  void _syncControllers() {
    if (_config.ngramStatic != null) {
      if (_ngramController.text != _config.ngramStatic) {
        _ngramController.text = _config.ngramStatic!;
      }
    } else if ((!_ngramFocusNode.hasFocus ||
            _config.mode == SpeculativeModeUi.disabled) &&
        _ngramController.text.isNotEmpty) {
      _ngramController.text = '';
    }

    if (_config.draftModel != null) {
      if (_draftModelController.text != _config.draftModel) {
        _draftModelController.text = _config.draftModel!;
      }
    } else if ((!_draftModelFocusNode.hasFocus ||
            _config.mode == SpeculativeModeUi.disabled) &&
        _draftModelController.text.isNotEmpty) {
      _draftModelController.text = '';
    }
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'SpeculativeDecodingCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _config = dto.speculativeConfig;
          _syncControllers();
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
            _config = dto.speculativeConfig;
            _syncControllers();
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[SpeculativeDecodingCard] stream update error: $err\n$st',
          );
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[SpeculativeDecodingCard] updates subscription skipped: $err',
      );
    }
  }

  Future<void> _applyPatch(SpeculativeDecodingPatch patch) async {
    final ConfigSpeculativeSectionDto next = patch.toDto(base: _config);
    setState(() {
      _errorMessage = null;
      _config = next;
      _syncControllers();
    });
    widget.onChanged?.call(next);

    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(patch);
      if (!mounted) {
        return;
      }
      setState(() {
        _config = saved.speculativeConfig;
        _syncControllers();
      });
    } on Object catch (err, st) {
      debugPrint(
        '[SpeculativeDecodingCard] applyPatch error: $err\n$st',
      );
      if (!mounted) {
        return;
      }
      setState(() {
        _errorMessage = err.toString();
      });
    }
  }

  Widget _buildErrorBanner(ThemeData theme) {
    return Container(
      key: SpeculativeDecodingCard.errorBannerKey,
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.errorContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.error_outline,
            size: LayoutConstants.iconSizeSmallMedium,
            color: theme.colorScheme.onErrorContainer,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              _errorMessage!,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onErrorContainer,
              ),
            ),
          ),
        ],
      ),
    );
  }

  void _onModeSelectionChanged(Set<SpeculativeModeUi> selected) {
    if (selected.isEmpty) {
      return;
    }
    final SpeculativeModeUi nextMode = selected.first;
    switch (nextMode) {
      case SpeculativeModeUi.disabled:
        _applyPatch(
          SpeculativeDecodingPatch(
            mode: SpeculativeModeUi.disabled,
            clearNgramStatic: true,
            clearDraftModel: true,
          ),
        );
      case SpeculativeModeUi.ngramStatic:
        final String currentPath = _ngramController.text.trim();
        _applyPatch(
          SpeculativeDecodingPatch(
            mode: SpeculativeModeUi.ngramStatic,
            ngramStatic: currentPath.isNotEmpty ? currentPath : null,
            clearDraftModel: true,
          ),
        );
      case SpeculativeModeUi.draftModel:
        final String currentModel = _draftModelController.text.trim();
        _applyPatch(
          SpeculativeDecodingPatch(
            mode: SpeculativeModeUi.draftModel,
            draftModel: currentModel.isNotEmpty ? currentModel : null,
            clearNgramStatic: true,
          ),
        );
    }
  }

  List<ButtonSegment<SpeculativeModeUi>> _buildModeSegments(bool isCompact) {
    return <ButtonSegment<SpeculativeModeUi>>[
      ButtonSegment<SpeculativeModeUi>(
        value: SpeculativeModeUi.disabled,
        icon: isCompact
            ? null
            : const Icon(
                Icons.block_outlined,
                size: LayoutConstants.iconSizeSmallMedium,
              ),
        label: Text(
          isCompact
              ? EngineSettingsConstants.speculativeModeOffCompactLabel
              : EngineSettingsConstants.speculativeModeDisabledLabel,
          maxLines: 1,
          softWrap: false,
          overflow: TextOverflow.ellipsis,
        ),
      ),
      ButtonSegment<SpeculativeModeUi>(
        value: SpeculativeModeUi.ngramStatic,
        icon: isCompact
            ? null
            : const Icon(
                Icons.cached_outlined,
                size: LayoutConstants.iconSizeSmallMedium,
              ),
        label: Text(
          isCompact
              ? EngineSettingsConstants.speculativeModeNgramCompactLabel
              : EngineSettingsConstants.speculativeModeNgramLabel,
          maxLines: 1,
          softWrap: false,
          overflow: TextOverflow.ellipsis,
        ),
      ),
      ButtonSegment<SpeculativeModeUi>(
        value: SpeculativeModeUi.draftModel,
        icon: isCompact
            ? null
            : const Icon(
                Icons.bolt_outlined,
                size: LayoutConstants.iconSizeSmallMedium,
              ),
        label: Text(
          isCompact
              ? EngineSettingsConstants.speculativeModeDraftCompactLabel
              : EngineSettingsConstants.speculativeModeDraftLabel,
          maxLines: 1,
          softWrap: false,
          overflow: TextOverflow.ellipsis,
        ),
      ),
    ];
  }

  Widget _buildModeSelector() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.speculativeCompactWidthBreakpoint;
        return SizedBox(
          width: double.infinity,
          child: SegmentedButton<SpeculativeModeUi>(
            key: SpeculativeDecodingCard.modeSegmentedButtonKey,
            showSelectedIcon: !isCompact,
            style: ButtonStyle(
              visualDensity:
                  isCompact ? VisualDensity.compact : VisualDensity.standard,
              tapTargetSize: MaterialTapTargetSize.shrinkWrap,
              padding: WidgetStateProperty.all(
                EdgeInsets.symmetric(
                  horizontal: isCompact
                      ? LayoutConstants.spacingTiny
                      : LayoutConstants.spacingMedium,
                ),
              ),
            ),
            selected: <SpeculativeModeUi>{_config.mode},
            onSelectionChanged: _onModeSelectionChanged,
            segments: _buildModeSegments(isCompact),
          ),
        );
      },
    );
  }

  List<Widget> _buildMonospacePathFieldSection(
    ThemeData theme, {
    required String label,
    required String caption,
    required Key fieldKey,
    required TextEditingController controller,
    required FocusNode focusNode,
    required String hintText,
    required ValueChanged<String> onChangedTrimmed,
    required ValueChanged<String> onSubmittedTrimmed,
  }) {
    return <Widget>[
      Text(
        label,
        style: theme.textTheme.bodyMedium?.copyWith(
          fontWeight: FontWeight.w600,
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingTiny),
      Text(
        caption,
        style: theme.textTheme.bodySmall?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      TextField(
        key: fieldKey,
        controller: controller,
        focusNode: focusNode,
        style: theme.textTheme.bodyMedium?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
        ),
        decoration: InputDecoration(
          hintText: hintText,
          isDense: true,
          contentPadding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
        ),
        onChanged: (String val) => onChangedTrimmed(val.trim()),
        onSubmitted: (String val) => onSubmittedTrimmed(val.trim()),
      ),
      const SizedBox(height: LayoutConstants.spacingMedium),
    ];
  }

  List<Widget> _buildModeSpecificFields(ThemeData theme) {
    if (_config.mode == SpeculativeModeUi.ngramStatic) {
      return _buildMonospacePathFieldSection(
        theme,
        label: EngineSettingsConstants.speculativeNgramPathLabel,
        caption: EngineSettingsConstants.speculativeNgramPathCaption,
        fieldKey: SpeculativeDecodingCard.ngramPathFieldKey,
        controller: _ngramController,
        focusNode: _ngramFocusNode,
        hintText: EngineSettingsConstants.speculativeNgramPathHint,
        onChangedTrimmed: (String trimmed) {
          setState(() {
            _config = _config.copyWith(
              ngramStatic: trimmed.isNotEmpty ? trimmed : null,
              clearNgramStatic: trimmed.isEmpty,
            );
          });
        },
        onSubmittedTrimmed: (String trimmed) {
          _applyPatch(
            SpeculativeDecodingPatch(
              ngramStatic: trimmed.isNotEmpty ? trimmed : null,
              clearNgramStatic: trimmed.isEmpty,
            ),
          );
        },
      );
    }
    if (_config.mode == SpeculativeModeUi.draftModel) {
      return _buildMonospacePathFieldSection(
        theme,
        label: EngineSettingsConstants.speculativeDraftModelLabel,
        caption: EngineSettingsConstants.speculativeDraftModelCaption,
        fieldKey: SpeculativeDecodingCard.draftModelFieldKey,
        controller: _draftModelController,
        focusNode: _draftModelFocusNode,
        hintText: EngineSettingsConstants.speculativeDraftModelHint,
        onChangedTrimmed: (String trimmed) {
          setState(() {
            _config = _config.copyWith(
              draftModel: trimmed.isNotEmpty ? trimmed : null,
              clearDraftModel: trimmed.isEmpty,
            );
          });
        },
        onSubmittedTrimmed: (String trimmed) {
          _applyPatch(
            SpeculativeDecodingPatch(
              draftModel: trimmed.isNotEmpty ? trimmed : null,
              clearDraftModel: trimmed.isEmpty,
            ),
          );
        },
      );
    }
    return const <Widget>[];
  }

  SpeculativeDecodingPatch _buildSliderPatch({
    int? draftMax,
    int? draftMin,
    double? draftPMin,
  }) {
    final String ngramText = _ngramController.text.trim();
    final String draftModelText = _draftModelController.text.trim();
    return SpeculativeDecodingPatch(
      mode: _config.mode,
      ngramStatic: _config.mode == SpeculativeModeUi.ngramStatic
          ? (ngramText.isNotEmpty ? ngramText : _config.ngramStatic)
          : null,
      draftModel: _config.mode == SpeculativeModeUi.draftModel
          ? (draftModelText.isNotEmpty ? draftModelText : _config.draftModel)
          : null,
      draftMax: draftMax,
      draftMin: draftMin,
      draftPMin: draftPMin,
    );
  }

  List<Widget> _buildDraftingSliders(
    int effectiveDraftMax,
    int effectiveDraftMin,
    double effectiveDraftPMin,
  ) {
    return <Widget>[
      FlmSettingSlider(
        label: EngineSettingsConstants.speculativeDraftMaxLabel,
        valueLabel:
            '$effectiveDraftMax${EngineSettingsConstants.speculativeTokensSuffix}',
        valueKey: SpeculativeDecodingCard.draftMaxValueKey,
        sliderKey: SpeculativeDecodingCard.draftMaxSliderKey,
        tooltipLabel: '$effectiveDraftMax',
        value: effectiveDraftMax.toDouble(),
        min: SpeculativeDecodingCard.minDraftMax.toDouble(),
        max: SpeculativeDecodingCard.maxDraftMax.toDouble(),
        divisions: SpeculativeDecodingCard.maxDraftMax -
            SpeculativeDecodingCard.minDraftMax,
        readoutMinWidth: 76.0,
        onChanged: (double val) {
          final int nextMax = val.round();
          final int? clampedMin = effectiveDraftMin > nextMax ? nextMax : null;
          _applyPatch(
            _buildSliderPatch(
              draftMax: nextMax,
              draftMin: clampedMin,
            ),
          );
        },
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      FlmSettingSlider(
        label: EngineSettingsConstants.speculativeDraftMinLabel,
        valueLabel:
            '$effectiveDraftMin${EngineSettingsConstants.speculativeTokensSuffix}',
        valueKey: SpeculativeDecodingCard.draftMinValueKey,
        sliderKey: SpeculativeDecodingCard.draftMinSliderKey,
        tooltipLabel: '$effectiveDraftMin',
        value: effectiveDraftMin.toDouble(),
        min: SpeculativeDecodingCard.minDraftMin.toDouble(),
        max: effectiveDraftMax.toDouble(),
        divisions: effectiveDraftMax > SpeculativeDecodingCard.minDraftMin
            ? (effectiveDraftMax - SpeculativeDecodingCard.minDraftMin)
            : 1,
        readoutMinWidth: 76.0,
        onChanged: effectiveDraftMax > SpeculativeDecodingCard.minDraftMin
            ? (double val) {
                _applyPatch(
                  _buildSliderPatch(draftMin: val.round()),
                );
              }
            : null,
      ),
      const SizedBox(height: LayoutConstants.spacingSmall),
      FlmSettingSlider(
        label: EngineSettingsConstants.speculativeDraftPMinLabel,
        valueLabel: effectiveDraftPMin.toStringAsFixed(2),
        valueKey: SpeculativeDecodingCard.draftPMinValueKey,
        sliderKey: SpeculativeDecodingCard.draftPMinSliderKey,
        value: effectiveDraftPMin,
        min: SpeculativeDecodingCard.minDraftPMin,
        max: SpeculativeDecodingCard.maxDraftPMin,
        divisions: LayoutConstants.speculativeDraftPMinDivisions,
        onChanged: (double val) {
          final double rounded =
              (val * LayoutConstants.speculativeDraftPMinSnapScale).round() /
                  LayoutConstants.speculativeDraftPMinSnapScale;
          _applyPatch(
            _buildSliderPatch(draftPMin: rounded),
          );
        },
      ),
    ];
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int effectiveDraftMax =
        (_config.draftMax ?? ConfigSpeculativeSectionDto.defaultDraftMax).clamp(
      SpeculativeDecodingCard.minDraftMax,
      SpeculativeDecodingCard.maxDraftMax,
    );
    final int effectiveDraftMin =
        (_config.draftMin ?? ConfigSpeculativeSectionDto.defaultDraftMin)
            .clamp(SpeculativeDecodingCard.minDraftMin, effectiveDraftMax);
    final double effectiveDraftPMin =
        (_config.draftPMin ?? ConfigSpeculativeSectionDto.defaultDraftPMin)
            .clamp(
      SpeculativeDecodingCard.minDraftPMin,
      SpeculativeDecodingCard.maxDraftPMin,
    );
    final String summary = switch (_config.mode) {
      SpeculativeModeUi.disabled =>
        EngineSettingsConstants.speculativeModeDisabledLabel,
      SpeculativeModeUi.ngramStatic =>
        '${EngineSettingsConstants.speculativeModeNgramLabel} · $effectiveDraftMin–$effectiveDraftMax tok',
      SpeculativeModeUi.draftModel =>
        '${EngineSettingsConstants.speculativeModeDraftLabel} · $effectiveDraftMin–$effectiveDraftMax tok',
    };

    return CollapsibleSettingsCard(
      cardKey: SpeculativeDecodingCard.cardKey,
      icon: Icons.speed_outlined,
      title: SpeculativeDecodingCard.cardTitle,
      summary: summary,
      collapsible: widget.collapsible,
      initiallyExpanded: widget.initiallyExpanded,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            SpeculativeDecodingCard.cardSubtitle,
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          if (_errorMessage != null) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildErrorBanner(theme),
          ],
          const SizedBox(height: LayoutConstants.spacingMedium),
          Text(
            EngineSettingsConstants.speculativeStrategyLabel,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontWeight: FontWeight.w600,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          _buildModeSelector(),
          const SizedBox(height: LayoutConstants.spacingMedium),
          ..._buildModeSpecificFields(theme),
          if (_config.mode != SpeculativeModeUi.disabled)
            ..._buildDraftingSliders(
              effectiveDraftMax,
              effectiveDraftMin,
              effectiveDraftPMin,
            ),
        ],
      ),
    );
  }
}
