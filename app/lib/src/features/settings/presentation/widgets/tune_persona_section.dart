import 'package:flutter/material.dart';

import '../../../../core/constants/assistant_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../models/preset_persona_info.dart';

/// Section allowing users to select, create, edit, delete, import, and export assistant personas.
class TunePersonaSection extends StatelessWidget {
  final String activePreset;
  final List<PresetPersonaInfo> personas;
  final ValueChanged<String> onPresetSelected;
  final VoidCallback? onCreatePersona;
  final ValueChanged<PresetPersonaInfo>? onEditPersona;
  final ValueChanged<PresetPersonaInfo>? onDeletePersona;
  final VoidCallback? onImportPersonas;
  final VoidCallback? onExportPersonas;

  const TunePersonaSection({
    super.key,
    required this.activePreset,
    required this.personas,
    required this.onPresetSelected,
    this.onCreatePersona,
    this.onEditPersona,
    this.onDeletePersona,
    this.onImportPersonas,
    this.onExportPersonas,
  });

  static final ButtonStyle _compactIconBtnStyle = IconButton.styleFrom(
    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
    visualDensity: VisualDensity.compact,
    padding: EdgeInsets.zero,
    minimumSize: const Size(30.0, 30.0),
  );

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final Color mutedIconColor = theme.colorScheme.onSurfaceVariant;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          children: <Widget>[
            Expanded(
              child: Text(
                StringConstants.personaSectionTitle,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            if (onCreatePersona != null)
              TextButton.icon(
                key: const Key(
                  AssistantSettingsConstants.tunePersonaNewButtonKey,
                ),
                style: TextButton.styleFrom(
                  foregroundColor: mutedIconColor,
                  visualDensity: VisualDensity.compact,
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingSmall,
                  ),
                ),
                icon: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.plus,
                  fallbackIcon: Icons.add_rounded,
                  size: AssistantSettingsConstants.headerActionIconSize,
                  color: mutedIconColor,
                ),
                label: const Text(
                  AssistantSettingsConstants.newPersonaButtonLabel,
                ),
                onPressed: onCreatePersona,
              ),
            if (onImportPersonas != null)
              IconButton(
                key: const Key(
                  AssistantSettingsConstants.tunePersonaImportButtonKey,
                ),
                style: _compactIconBtnStyle,
                tooltip: AssistantSettingsConstants.importPersonasTooltip,
                icon: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.download,
                  fallbackIcon: Icons.file_download_outlined,
                  size: AssistantSettingsConstants.headerActionIconSize,
                  color: mutedIconColor,
                ),
                onPressed: onImportPersonas,
              ),
            if (onExportPersonas != null)
              IconButton(
                key: const Key(
                  AssistantSettingsConstants.tunePersonaExportButtonKey,
                ),
                style: _compactIconBtnStyle,
                tooltip: AssistantSettingsConstants.exportPersonasTooltip,
                icon: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.copySheets,
                  fallbackIcon: Icons.copy_all_outlined,
                  size: AssistantSettingsConstants.headerActionIconSize,
                  color: mutedIconColor,
                ),
                onPressed: onExportPersonas,
              ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        DecoratedBox(
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerLow,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          ),
          child: Column(
            children: <Widget>[
              for (int i = 0; i < personas.length; i++) ...<Widget>[
                if (i > 0) const Divider(height: 1),
                _buildPersonaTile(theme, personas[i]),
              ],
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildPersonaTile(ThemeData theme, PresetPersonaInfo persona) {
    final bool isSelected = persona.id == activePreset;
    final Color mutedIconColor = theme.colorScheme.onSurfaceVariant;
    final bool showCustomActions =
        persona.isCustom && (onEditPersona != null || onDeletePersona != null);

    return Material(
      type: MaterialType.transparency,
      child: ListTile(
        key: Key(
          '${ToolActionConstants.tuneAssistantPresetOptionPrefix}${persona.id}',
        ),
        dense: true,
        visualDensity: VisualDensity.compact,
        leading: OnboardingSvgIcon(
          glyph: persona.id == PresetPersonaInfo.defaultAssistantId
              ? OnboardingSvgGlyph.recommendedStar
              : OnboardingSvgGlyph.compass,
          fallbackIcon: persona.icon,
          size: LayoutConstants.iconSizeSmallMedium,
          color: isSelected ? theme.colorScheme.primary : mutedIconColor,
          isHighlighted: isSelected,
        ),
        title: Text(
          persona.title,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.bodyMedium?.copyWith(
            fontWeight: isSelected ? FontWeight.w600 : FontWeight.normal,
          ),
        ),
        subtitle: Text(
          persona.subtitle,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.bodySmall?.copyWith(
            color: mutedIconColor,
          ),
        ),
        trailing: (isSelected || showCustomActions)
            ? Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  if (persona.isCustom && onEditPersona != null)
                    IconButton(
                      key: Key(
                        '${AssistantSettingsConstants.tunePersonaEditKeyPrefix}${persona.id}',
                      ),
                      style: _compactIconBtnStyle,
                      tooltip: AssistantSettingsConstants.editPersonaTooltip,
                      icon: OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.editPen,
                        fallbackIcon: Icons.edit_outlined,
                        size: AssistantSettingsConstants.headerActionIconSize,
                        color: mutedIconColor,
                      ),
                      onPressed: () => onEditPersona!(persona),
                    ),
                  if (persona.isCustom && onDeletePersona != null)
                    IconButton(
                      key: Key(
                        '${AssistantSettingsConstants.tunePersonaDeleteKeyPrefix}${persona.id}',
                      ),
                      style: _compactIconBtnStyle,
                      tooltip: AssistantSettingsConstants.deletePersonaTooltip,
                      icon: OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.trashBin,
                        fallbackIcon: Icons.delete_outline_rounded,
                        size: AssistantSettingsConstants.headerActionIconSize,
                        color: mutedIconColor,
                      ),
                      onPressed: () => onDeletePersona!(persona),
                    ),
                  if (isSelected)
                    Padding(
                      padding: const EdgeInsets.only(
                        left: LayoutConstants.spacingMicro,
                      ),
                      child: OnboardingSvgIcon(
                        glyph: OnboardingSvgGlyph.readyCheck,
                        fallbackIcon: Icons.check_rounded,
                        size: LayoutConstants.iconSizeSmallMedium,
                        color: theme.colorScheme.primary,
                        isHighlighted: true,
                      ),
                    ),
                ],
              )
            : null,
        onTap: () => onPresetSelected(persona.id),
      ),
    );
  }
}
