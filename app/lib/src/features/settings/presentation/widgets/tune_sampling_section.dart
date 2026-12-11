import 'package:flutter/material.dart';

import '../../../../core/constants/assistant_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/settings_state.dart';

/// Strongly-typed scope for editing sampling parameters in [TuneSamplingSection].
enum TuneSamplingScope {
  allModels,
  activeModel,
}

/// Section providing interactive sliders for temperature, top-p, max tokens, seed,
/// and optional per-model sampling override scope.
class TuneSamplingSection extends StatelessWidget {
  final SettingsState settings;
  final TextEditingController seedController;
  final ValueChanged<double> onTemperatureChanged;
  final ValueChanged<double> onTopPChanged;
  final ValueChanged<int> onMaxTokensChanged;
  final ValueChanged<String> onSeedChanged;
  final VoidCallback onClearSeed;
  final VoidCallback onRandomizeSeed;
  final VoidCallback onResetDefaults;
  final TuneSamplingScope scope;
  final String? activeModelShortName;
  final String? activePersonaTitle;
  final ValueChanged<TuneSamplingScope>? onScopeChanged;
  final double? effectiveTemperature;
  final double? effectiveTopP;
  final int? effectiveMaxOutputTokens;
  final int? effectiveSeed;
  final bool hasCustomOverride;

  const TuneSamplingSection({
    super.key,
    required this.settings,
    required this.seedController,
    required this.onTemperatureChanged,
    required this.onTopPChanged,
    required this.onMaxTokensChanged,
    required this.onSeedChanged,
    required this.onClearSeed,
    required this.onRandomizeSeed,
    required this.onResetDefaults,
    this.scope = TuneSamplingScope.allModels,
    this.activeModelShortName,
    this.activePersonaTitle,
    this.onScopeChanged,
    this.effectiveTemperature,
    this.effectiveTopP,
    this.effectiveMaxOutputTokens,
    this.effectiveSeed,
    this.hasCustomOverride = false,
  });

  double get _temperature => effectiveTemperature ?? settings.temperature;
  double get _topP => effectiveTopP ?? settings.topP;
  int get _maxOutputTokens =>
      effectiveMaxOutputTokens ?? settings.maxOutputTokens;
  int? get _seed =>
      scope == TuneSamplingScope.activeModel ? effectiveSeed : settings.seed;

  Widget _buildTemperatureSlider() {
    final double clampedTemp = _temperature.clamp(
      AssistantSettingsConstants.minTemperature,
      AssistantSettingsConstants.maxTemperature,
    );
    return FlmSettingSlider(
      label: StringConstants.temperatureLabel,
      valueLabel: clampedTemp.toStringAsFixed(2),
      sliderKey: const Key(
        ToolActionConstants.tuneAssistantTemperatureSliderKey,
      ),
      value: clampedTemp,
      min: AssistantSettingsConstants.minTemperature,
      max: AssistantSettingsConstants.maxTemperature,
      divisions: AssistantSettingsConstants.temperatureDivisions,
      useAccentReadout: false,
      compact: true,
      onChanged: onTemperatureChanged,
    );
  }

  Widget _buildTopPSlider() {
    final double clampedTopP = _topP.clamp(
      AssistantSettingsConstants.minTopP,
      AssistantSettingsConstants.maxTopP,
    );
    return FlmSettingSlider(
      label: StringConstants.topPLabel,
      valueLabel: clampedTopP.toStringAsFixed(2),
      sliderKey: const Key(
        ToolActionConstants.tuneAssistantTopPSliderKey,
      ),
      value: clampedTopP,
      min: AssistantSettingsConstants.minTopP,
      max: AssistantSettingsConstants.maxTopP,
      divisions: AssistantSettingsConstants.topPDivisions,
      useAccentReadout: false,
      compact: true,
      onChanged: onTopPChanged,
    );
  }

  Widget _buildMaxTokensSlider() {
    final double clampedTokens = _maxOutputTokens.toDouble().clamp(
          AssistantSettingsConstants.minOutputTokensSlider,
          AssistantSettingsConstants.maxOutputTokensSlider,
        );
    return FlmSettingSlider(
      label: StringConstants.maxTokensLabel,
      valueLabel: '$_maxOutputTokens',
      sliderKey: const Key(
        ToolActionConstants.tuneAssistantMaxTokensSliderKey,
      ),
      value: clampedTokens,
      min: AssistantSettingsConstants.minOutputTokensSlider,
      max: AssistantSettingsConstants.maxOutputTokensSlider,
      divisions: AssistantSettingsConstants.maxTokensSliderDivisions,
      useAccentReadout: false,
      compact: true,
      onChanged: (double val) => onMaxTokensChanged(val.round()),
    );
  }

  Widget _buildSeedField(ThemeData theme) {
    final bool hasSeedText =
        seedController.text.trim().isNotEmpty || _seed != null;
    return Row(
      children: <Widget>[
        Expanded(
          child: TextField(
            key: const Key(ToolActionConstants.tuneAssistantSeedFieldKey),
            controller: seedController,
            keyboardType: TextInputType.number,
            style: const TextStyle(
              fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
            ),
            decoration: InputDecoration(
              isDense: true,
              labelText: StringConstants.seedLabel,
              hintText: StringConstants.randomSeedNone,
              suffixIcon: hasSeedText
                  ? IconButton(
                      key: const Key(
                        AssistantSettingsConstants.tuneClearSeedButtonKey,
                      ),
                      icon: const Icon(
                        Icons.clear_rounded,
                        size: LayoutConstants.iconSizeSmall,
                      ),
                      tooltip: AssistantSettingsConstants.clearSeedLabel,
                      onPressed: onClearSeed,
                    )
                  : null,
              contentPadding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingMedium,
                vertical: LayoutConstants.spacingCompact,
              ),
            ),
            onChanged: onSeedChanged,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        IconButton.filledTonal(
          key: const Key(
            ToolActionConstants.tuneAssistantRandomizeSeedButtonKey,
          ),
          style: IconButton.styleFrom(
            minimumSize: const Size(
              AssistantSettingsConstants.randomizeButtonSize,
              AssistantSettingsConstants.randomizeButtonSize,
            ),
            backgroundColor: theme.colorScheme.surfaceContainer,
            foregroundColor: theme.colorScheme.onSurfaceVariant,
          ),
          icon: const Icon(
            Icons.casino_outlined,
            size: LayoutConstants.iconSizeSmallMedium,
          ),
          tooltip: StringConstants.randomizeSeedTooltip,
          onPressed: onRandomizeSeed,
        ),
      ],
    );
  }

  Widget _buildHeaderRow(ThemeData theme) {
    final String cueLabel = hasCustomOverride
        ? AssistantSettingsConstants.customOverrideCueFor(
            isPerModel: scope == TuneSamplingScope.activeModel,
            modelShortName: activeModelShortName,
          )
        : AssistantSettingsConstants.presetDefaultCueFor(activePersonaTitle);
    return Row(
      children: <Widget>[
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              Text(
                StringConstants.samplingSectionTitle,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
              Text(
                cueLabel,
                key: const Key(
                  AssistantSettingsConstants.tuneSamplingStatusCueKey,
                ),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: hasCustomOverride
                      ? theme.colorScheme.primary
                      : theme.colorScheme.onSurfaceVariant,
                  fontWeight:
                      hasCustomOverride ? FontWeight.w600 : FontWeight.normal,
                ),
              ),
            ],
          ),
        ),
        TextButton.icon(
          key: const Key(
            AssistantSettingsConstants.tuneResetSamplingButtonKey,
          ),
          style: TextButton.styleFrom(
            foregroundColor: theme.colorScheme.onSurfaceVariant,
            visualDensity: VisualDensity.compact,
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingSmall,
            ),
          ),
          icon: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.refreshCw,
            fallbackIcon: Icons.restart_alt_rounded,
            size: LayoutConstants.iconSizeMiniStandard,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          label: const Text(
            AssistantSettingsConstants.resetSamplingLabel,
          ),
          onPressed: onResetDefaults,
        ),
      ],
    );
  }

  Widget _buildScopeToggle(ThemeData theme, String modelShortName) {
    return Container(
      padding: const EdgeInsets.all(
        AssistantSettingsConstants.scopeContainerPadding,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Flexible(
            child: _buildScopeSegment(
              theme: theme,
              buttonKey: const Key(
                AssistantSettingsConstants.tuneScopeAllModelsKey,
              ),
              label: AssistantSettingsConstants.allModelsScopeLabel,
              selected: scope == TuneSamplingScope.allModels,
              onTap: () => onScopeChanged?.call(TuneSamplingScope.allModels),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingMicro),
          Flexible(
            child: _buildScopeSegment(
              theme: theme,
              buttonKey: const Key(
                AssistantSettingsConstants.tuneScopeActiveModelKey,
              ),
              label: modelShortName,
              selected: scope == TuneSamplingScope.activeModel,
              onTap: () => onScopeChanged?.call(TuneSamplingScope.activeModel),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildScopeSegment({
    required ThemeData theme,
    required Key buttonKey,
    required String label,
    required bool selected,
    required VoidCallback onTap,
  }) {
    return Material(
      color: selected
          ? theme.colorScheme.primary.withValues(
              alpha: AssistantSettingsConstants.scopeActiveAlpha,
            )
          : Colors.transparent,
      borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      child: InkWell(
        key: buttonKey,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: AssistantSettingsConstants.scopePillHorizontalPadding,
            vertical: AssistantSettingsConstants.scopePillVerticalPadding,
          ),
          child: Text(
            label,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              color: selected
                  ? theme.colorScheme.primary
                  : theme.colorScheme.onSurfaceVariant,
              fontWeight: selected ? FontWeight.w600 : FontWeight.w500,
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String? modelShortName = activeModelShortName?.trim();
    final bool showScopeToggle = modelShortName != null &&
        modelShortName.isNotEmpty &&
        onScopeChanged != null;

    final Widget temperatureSlider = _buildTemperatureSlider();
    final Widget topPSlider = _buildTopPSlider();
    final Widget maxTokensSlider = _buildMaxTokensSlider();
    final Widget seedField = _buildSeedField(theme);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool twoColumns = constraints.maxWidth >=
            AssistantSettingsConstants.twoColumnBreakpoint;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            _buildHeaderRow(theme),
            if (showScopeToggle) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildScopeToggle(theme, modelShortName),
            ],
            const SizedBox(height: LayoutConstants.spacingSmall),
            if (twoColumns) ...<Widget>[
              Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Expanded(child: temperatureSlider),
                  const SizedBox(width: LayoutConstants.spacingLarge),
                  Expanded(child: topPSlider),
                ],
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: <Widget>[
                  Expanded(child: maxTokensSlider),
                  const SizedBox(width: LayoutConstants.spacingLarge),
                  Expanded(child: seedField),
                ],
              ),
            ] else ...<Widget>[
              temperatureSlider,
              const SizedBox(height: LayoutConstants.spacingSmall),
              topPSlider,
              const SizedBox(height: LayoutConstants.spacingSmall),
              maxTokensSlider,
              const SizedBox(height: LayoutConstants.spacingSmall),
              seedField,
            ],
          ],
        );
      },
    );
  }
}
