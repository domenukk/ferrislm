import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/services/known_hub_aliases_generated.dart';
import '../cloud_tier_controls.dart';
import 'onboarding_official_model_tile.dart';
import 'onboarding_svg_icons.dart';

/// Resolves the friendly label for a configured cloud endpoint (`cloud:<provider>/<model>`).
String resolveOnboardingCloudModelLabel(String cloudId) {
  final String trimmed = cloudId.trim();
  return trimmed.startsWith('cloud:')
      ? trimmed.substring('cloud:'.length)
      : trimmed;
}

/// Hydrates per-slot cloud onboarding state from [UnifiedTierCatalogueState] without clobbering user edits.
void hydrateOnboardingCloudSlotMaps({
  required UnifiedTierCatalogueState tierState,
  required Map<ModelTierSlotOption, String> configuredCloudSlotModels,
  required Map<ModelTierSlotOption, CloudProviderPresetOption> cloudSlotPresets,
  required Map<ModelTierSlotOption, TextEditingController>
      cloudModelIdControllers,
  required Map<ModelTierSlotOption, TextEditingController>
      cloudEndpointControllers,
}) {
  for (final ModelTierSlotOption slot in const <ModelTierSlotOption>[
    ModelTierSlotOption.smallCloud,
    ModelTierSlotOption.largeCloud,
  ]) {
    final String? assigned = tierState.activeTierRoster[slot]?.trim();
    if (assigned == null || assigned.isEmpty) continue;
    final String uiId =
        assigned.startsWith('cloud:') ? assigned : 'cloud:$assigned';
    configuredCloudSlotModels.putIfAbsent(slot, () => uiId);
    final String cleanId = uiId.substring('cloud:'.length);
    final int slash = cleanId.indexOf('/');
    final String? presetSlug = tierState.cloudModelPresets[uiId] ??
        (slash > 0 ? cleanId.substring(0, slash) : null);
    final CloudProviderPresetOption? parsedPreset = presetSlug != null
        ? CloudProviderPresetOption.tryFromRemoteProviderWire(presetSlug)
        : null;
    if (parsedPreset != null) {
      cloudSlotPresets[slot] = parsedPreset;
    }
    final String extractedModelId =
        slash > 0 ? cleanId.substring(slash + 1) : cleanId;
    final TextEditingController? modelCtrl = cloudModelIdControllers[slot];
    if (modelCtrl != null &&
        modelCtrl.text.isEmpty &&
        extractedModelId.isNotEmpty) {
      modelCtrl.text = extractedModelId;
    }
    final String? endpoint = tierState.cloudModelEndpoints[uiId]?.trim();
    final TextEditingController? epCtrl = cloudEndpointControllers[slot];
    if (epCtrl != null &&
        epCtrl.text.isEmpty &&
        endpoint != null &&
        endpoint.isNotEmpty) {
      epCtrl.text = endpoint;
    }
  }
}

/// Flat, borderless row for a single [ModelTierSlotOption] inside `OnboardingWizardModal`.
class OnboardingTierSlotRow extends StatelessWidget {
  const OnboardingTierSlotRow({
    required this.slot,
    required this.aliases,
    required this.selectedOfficialModel,
    required this.recommendedAlias,
    required this.selectedCloudPreset,
    required this.configuredCloudModelId,
    required this.cloudModelIdController,
    required this.expandedCloudSlot,
    required this.apiKeyController,
    required this.isModelReady,
    required this.isModelDownloading,
    required this.isModelPaused,
    required this.downloadProgress,
    required this.downloadStatusDetail,
    required this.onBrowseHub,
    required this.onDownloadAlias,
    required this.onSelectAlias,
    required this.onToggleCloudExpand,
    required this.onSelectCloudPreset,
    required this.onCloudModelIdChanged,
    required this.onSaveCloudConfig,
    required this.onApiKeyChanged,
    this.cloudEndpointController,
    this.onCloudEndpointChanged,
    this.cloudValidationError,
    this.onPauseAlias,
    this.onCancelAlias,
    super.key,
  });

  final ModelTierSlotOption slot;
  final List<KnownHubAlias> aliases;
  final KnownHubAlias selectedOfficialModel;
  final String recommendedAlias;
  final CloudProviderPresetOption selectedCloudPreset;
  final String? configuredCloudModelId;
  final TextEditingController cloudModelIdController;
  final TextEditingController? cloudEndpointController;
  final ModelTierSlotOption? expandedCloudSlot;
  final TextEditingController apiKeyController;
  final String? cloudValidationError;
  final bool Function(String modelId) isModelReady;
  final bool Function(String modelId) isModelDownloading;
  final bool Function(String modelId) isModelPaused;
  final double Function(String modelId) downloadProgress;
  final String? Function(String modelId) downloadStatusDetail;
  final VoidCallback onBrowseHub;
  final ValueChanged<KnownHubAlias> onDownloadAlias;
  final ValueChanged<KnownHubAlias?> onSelectAlias;
  final VoidCallback onToggleCloudExpand;
  final ValueChanged<CloudProviderPresetOption> onSelectCloudPreset;
  final VoidCallback onCloudModelIdChanged;
  final VoidCallback? onCloudEndpointChanged;
  final VoidCallback onSaveCloudConfig;
  final VoidCallback onApiKeyChanged;
  final ValueChanged<KnownHubAlias>? onPauseAlias;
  final ValueChanged<KnownHubAlias>? onCancelAlias;

  Widget _buildLeadingTierLabel(
    ThemeData theme, {
    required bool isHighlighted,
  }) {
    final String shortName = switch (slot) {
      ModelTierSlotOption.smallCloud => 'Cloud S',
      ModelTierSlotOption.largeCloud => 'Cloud L',
      _ => slot.shortTag,
    };
    return SizedBox(
      width: 68.0,
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: slot.svgGlyph,
            fallbackIcon: slot.fallbackIcon,
            size: 14.0,
            isHighlighted: isHighlighted,
          ),
          const SizedBox(width: 5.0),
          Flexible(
            child: Text(
              shortName,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.w700,
                fontSize: 11.5,
              ),
            ),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isWide = MediaQuery.sizeOf(context).width >= 440.0;

    if (!slot.isCloud && aliases.isNotEmpty) {
      return _buildLocalAliasesSection();
    }
    if (!slot.isCloud) {
      return _buildBrowseHubCard(theme, isWide: isWide);
    }
    return _buildCloudTierCard(theme);
  }

  Widget _buildLocalAliasesSection() {
    return Padding(
      key: Key('onboarding_tier_slot_${slot.slug}'),
      padding: const EdgeInsets.only(bottom: 4.0),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          for (int i = 0; i < aliases.length; i++)
            Padding(
              padding: EdgeInsets.only(top: i == 0 ? 0.0 : 3.0),
              child: OnboardingOfficialModelTile(
                alias: aliases[i],
                groupValue: selectedOfficialModel,
                tierLabel: i == 0 ? slot.shortTag : null,
                tierGlyph: slot.svgGlyph,
                isRecommended: aliases[i].alias == recommendedAlias,
                isDownloaded: isModelReady(aliases[i].alias),
                isDownloading: isModelDownloading(aliases[i].alias),
                isPaused: isModelPaused(aliases[i].alias),
                downloadProgress: downloadProgress(aliases[i].alias),
                downloadStatusDetail: downloadStatusDetail(aliases[i].alias),
                onDownloadModel: () => onDownloadAlias(aliases[i]),
                onPauseDownload: onPauseAlias != null
                    ? () => onPauseAlias!(aliases[i])
                    : null,
                onCancelDownload: onCancelAlias != null
                    ? () => onCancelAlias!(aliases[i])
                    : null,
                onChanged: onSelectAlias,
              ),
            ),
        ],
      ),
    );
  }

  Widget _buildBrowseHubCard(ThemeData theme, {required bool isWide}) {
    final String browseText = isWide
        ? '${slot.rangeLabel} · ${slot.bestFor}'
        : '${slot.rangeLabel} · ${slot.roleTitle}';
    return Padding(
      key: Key('onboarding_tier_slot_${slot.slug}'),
      padding: const EdgeInsets.only(bottom: 4.0),
      child: InkWell(
        key: Key('onboarding_browse_hf_${slot.slug}'),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        onTap: onBrowseHub,
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: 10.0,
            vertical: 7.0,
          ),
          decoration: BoxDecoration(
            color:
                theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Row(
            children: <Widget>[
              _buildLeadingTierLabel(theme, isHighlighted: false),
              const SizedBox(width: 6.0),
              Expanded(
                child: Text(
                  browseText,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.bodySmall?.copyWith(
                    fontSize: 12.0,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
              const SizedBox(width: 6.0),
              Icon(
                Icons.chevron_right_rounded,
                size: 16.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildCloudTierCard(ThemeData theme) {
    final String activeCloudSummary = configuredCloudModelId != null &&
            configuredCloudModelId!.trim().isNotEmpty
        ? resolveOnboardingCloudModelLabel(configuredCloudModelId!)
        : '';
    final bool isReady = activeCloudSummary.isNotEmpty;
    final bool isExpanded = expandedCloudSlot == slot;
    final String defaultCloudSummary = slot.bestFor;

    return Padding(
      key: Key('onboarding_tier_slot_${slot.slug}'),
      padding: const EdgeInsets.only(bottom: 5.0),
      child: Container(
        key: Key('onboarding_cloud_tier_${slot.slug}'),
        padding: const EdgeInsets.symmetric(
          horizontal: 10.0,
          vertical: 7.0,
        ),
        decoration: BoxDecoration(
          color: isReady
              ? theme.colorScheme.primaryContainer.withValues(alpha: 0.22)
              : theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.55),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          border: (isReady || isExpanded)
              ? Border.all(
                  color: theme.colorScheme.primary.withValues(alpha: 0.45),
                )
              : null,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            InkWell(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
              onTap: onToggleCloudExpand,
              child: Row(
                children: <Widget>[
                  _buildLeadingTierLabel(theme, isHighlighted: isReady),
                  const SizedBox(width: 6.0),
                  Expanded(
                    child: Text(
                      activeCloudSummary.isNotEmpty
                          ? activeCloudSummary
                          : defaultCloudSummary,
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                      style: theme.textTheme.bodySmall?.copyWith(
                        fontSize: 12.0,
                        fontWeight: activeCloudSummary.isNotEmpty
                            ? FontWeight.w600
                            : FontWeight.w400,
                        color: activeCloudSummary.isNotEmpty
                            ? theme.colorScheme.onSurface
                            : theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                  ),
                  const SizedBox(width: 6.0),
                  if (isReady && !isExpanded)
                    OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.readyCheck,
                      size: 16.0,
                      color: theme.colorScheme.primary,
                      isHighlighted: true,
                    )
                  else
                    Icon(
                      isExpanded
                          ? Icons.expand_less_rounded
                          : Icons.add_rounded,
                      size: 18.0,
                      color: isExpanded
                          ? theme.colorScheme.primary
                          : theme.colorScheme.onSurfaceVariant,
                    ),
                ],
              ),
            ),
            if (isExpanded) _buildExpandedCloudControls(theme),
          ],
        ),
      ),
    );
  }

  Widget _buildCompactInputField({
    required ThemeData theme,
    required Key fieldKey,
    required TextEditingController controller,
    required String hintText,
    required VoidCallback onChanged,
    bool obscureText = false,
  }) {
    return SizedBox(
      height: 30.0,
      child: TextField(
        key: fieldKey,
        controller: controller,
        obscureText: obscureText,
        style: theme.textTheme.bodySmall?.copyWith(fontSize: 11.5),
        decoration: InputDecoration(
          isDense: true,
          filled: true,
          fillColor:
              theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.45),
          contentPadding: const EdgeInsets.symmetric(
            horizontal: 8.0,
            vertical: 6.0,
          ),
          hintText: hintText,
          hintStyle: theme.textTheme.labelSmall?.copyWith(
            fontSize: 10.5,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          border: OutlineInputBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
            borderSide: BorderSide.none,
          ),
        ),
        onChanged: (_) => onChanged(),
      ),
    );
  }

  Widget _buildExpandedCloudControls(ThemeData theme) {
    final String apiKeyHint = selectedCloudPreset.defaultApiKeyRef.isNotEmpty
        ? 'API key or ${selectedCloudPreset.defaultApiKeyRef}'
        : selectedCloudPreset.keyHint;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        const SizedBox(height: 6.0),
        Wrap(
          spacing: 4.0,
          runSpacing: 4.0,
          children: CloudProviderPresetOption.values.map((preset) {
            final bool selected = selectedCloudPreset == preset;
            return ChoiceChip(
              key: Key(
                'onboarding_cloud_preset_${slot.slug}_${preset.slug}',
              ),
              visualDensity: VisualDensity.compact,
              materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
              side: BorderSide.none,
              selectedColor:
                  ThemeConstants.primarySeedColor.withValues(alpha: 0.22),
              label: Text(
                preset.label,
                style: const TextStyle(fontSize: 10.5),
              ),
              selected: selected,
              onSelected: (_) => onSelectCloudPreset(preset),
            );
          }).toList(growable: false),
        ),
        if (selectedCloudPreset == CloudProviderPresetOption.custom &&
            cloudEndpointController != null) ...<Widget>[
          const SizedBox(height: 6.0),
          _buildCompactInputField(
            theme: theme,
            fieldKey: Key('onboarding_cloud_endpoint_${slot.slug}'),
            controller: cloudEndpointController!,
            hintText: 'https://your-endpoint.example.com/v1',
            onChanged: () => onCloudEndpointChanged?.call(),
          ),
        ],
        const SizedBox(height: 6.0),
        Row(
          children: <Widget>[
            Expanded(
              flex: 2,
              child: _buildCompactInputField(
                theme: theme,
                fieldKey: Key('onboarding_cloud_model_id_${slot.slug}'),
                controller: cloudModelIdController,
                hintText: 'Model ID',
                onChanged: onCloudModelIdChanged,
              ),
            ),
            const SizedBox(width: 6.0),
            Expanded(
              flex: 3,
              child: _buildCompactInputField(
                theme: theme,
                fieldKey: Key('onboarding_cloud_api_key_${slot.slug}'),
                controller: apiKeyController,
                hintText: apiKeyHint,
                obscureText: !AddCloudModelDialog.isEnvVarKeyReference(
                  apiKeyController.text,
                ),
                onChanged: onApiKeyChanged,
              ),
            ),
            const SizedBox(width: 6.0),
            FilledButton.tonal(
              key: Key('onboarding_cloud_save_${slot.slug}'),
              style: FilledButton.styleFrom(
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                minimumSize: const Size(52.0, 28.0),
                padding: const EdgeInsets.symmetric(horizontal: 10.0),
              ),
              onPressed: onSaveCloudConfig,
              child: const Text(
                'Save',
                style: TextStyle(fontSize: 11.0),
              ),
            ),
          ],
        ),
        if (cloudValidationError != null &&
            cloudValidationError!.trim().isNotEmpty) ...<Widget>[
          const SizedBox(height: 4.0),
          Text(
            cloudValidationError!,
            key: Key('onboarding_cloud_error_${slot.slug}'),
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.error,
              fontSize: 11.0,
            ),
          ),
        ],
      ],
    );
  }
}
