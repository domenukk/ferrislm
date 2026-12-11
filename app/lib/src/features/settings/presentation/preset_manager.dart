import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'tune_assistant_sheet.dart';
import 'widgets/settings_card_header.dart';

/// Centralized constants and keys for [PresetManager].
abstract final class PresetManagerConstants {
  static const String cardKey = ToolActionConstants.presetManagerCardKey;
  static const String chipPrefix = ToolActionConstants.presetChipPrefix;
}

/// Card widget allowing selection and review of system prompt presets.
class PresetManager extends StatelessWidget {
  static const Key cardKey = Key(PresetManagerConstants.cardKey);

  static Key chipKey(String preset) =>
      Key('${PresetManagerConstants.chipPrefix}$preset');

  final String activePreset;
  final List<String> availablePresets;
  final ValueChanged<String> onSelectPreset;

  const PresetManager({
    super.key,
    required this.activePreset,
    required this.availablePresets,
    required this.onSelectPreset,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final PresetPersonaInfo? activePersona = PresetPersonaInfo.tryFind(
      activePreset,
    );

    return Card(
      key: PresetManager.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.psychology_outlined,
              svgGlyph: OnboardingSvgGlyph.reasoningSpark,
              title: StringConstants.presetSectionTitle,
            ),
            if (activePersona != null) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                activePersona.subtitle,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
            const SizedBox(height: LayoutConstants.spacingMedium),
            Wrap(
              spacing: LayoutConstants.spacingSmall,
              runSpacing: LayoutConstants.spacingSmall,
              children: availablePresets.map((preset) {
                final isSelected = preset == activePreset;
                final PresetPersonaInfo info = PresetPersonaInfo.resolveForId(
                  preset,
                );
                return ChoiceChip(
                  key: PresetManager.chipKey(preset),
                  avatar: OnboardingSvgIcon(
                    glyph: info.id == PresetPersonaInfo.defaultAssistantId
                        ? OnboardingSvgGlyph.recommendedStar
                        : OnboardingSvgGlyph.compass,
                    fallbackIcon: info.icon,
                    size: LayoutConstants.iconSizeMini,
                    color: isSelected
                        ? ThemeConstants.primarySeedColor
                        : theme.colorScheme.onSurfaceVariant,
                    isHighlighted: isSelected,
                  ),
                  label: Text(info.title),
                  selected: isSelected,
                  onSelected: (selected) {
                    if (selected) onSelectPreset(preset);
                  },
                );
              }).toList(),
            ),
          ],
        ),
      ),
    );
  }
}
