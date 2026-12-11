import 'package:flutter/material.dart';

import '../../core/constants/command_palette_constants.dart';
import '../../core/constants/layout_constants.dart';
import '../../core/constants/string_constants.dart';
import '../../core/constants/theme_constants.dart';
import 'command_palette_models.dart';

/// Modal dialog requiring explicit user approval before executing skills
/// requesting tool capabilities or bundling standalone automation scripts.
class SkillConsentDialog extends StatelessWidget {
  final SkillCardModel skill;
  final List<String> bundledScripts;

  const SkillConsentDialog({
    super.key,
    required this.skill,
    required this.bundledScripts,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double screenWidth = MediaQuery.sizeOf(context).width;
    final bool isNarrow = screenWidth < LayoutConstants.phoneBreakpoint;
    final bool isCompactScript =
        screenWidth < LayoutConstants.bannerStackBreakpoint;

    return AlertDialog(
      key: const Key(CommandPaletteConstants.skillConsentDialogKey),
      insetPadding: EdgeInsets.symmetric(
        horizontal: isNarrow
            ? LayoutConstants.spacingLarge
            : LayoutConstants.spacingXXLarge,
        vertical: LayoutConstants.spacingXLarge,
      ),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
      ),
      title: Row(
        children: <Widget>[
          Icon(
            Icons.security_rounded,
            color: theme.colorScheme.onSurfaceVariant,
            size: LayoutConstants.iconSizeMedium,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          const Expanded(
            child: Text(
              StudioAndAttachmentStrings.skillConsentGate,
              overflow: TextOverflow.ellipsis,
            ),
          ),
        ],
      ),
      content: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              '${StudioAndAttachmentStrings.skillConsentPreamblePrefix}${skill.name}${StudioAndAttachmentStrings.skillConsentPreambleSuffix}',
              style: theme.textTheme.bodyMedium,
            ),
            if (skill.description.trim().isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingSmall),
              Text(
                skill.description.trim(),
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
            const SizedBox(height: LayoutConstants.spacingMedium),
            _buildWarningBanner(theme),
            if (skill.allowedTools.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingLarge),
              _buildToolsSection(theme),
            ],
            if (bundledScripts.isNotEmpty) ...<Widget>[
              const SizedBox(height: LayoutConstants.spacingLarge),
              _buildScriptsSection(theme, isCompactScript: isCompactScript),
            ],
          ],
        ),
      ),
      actionsOverflowDirection: VerticalDirection.up,
      actions: <Widget>[
        TextButton(
          key: const Key(CommandPaletteConstants.skillConsentDenyButtonKey),
          onPressed: () => Navigator.of(context).pop(false),
          child: const Text(StringConstants.deny),
        ),
        ElevatedButton(
          key: const Key(CommandPaletteConstants.skillConsentGrantButtonKey),
          style: ElevatedButton.styleFrom(
            backgroundColor: ThemeConstants.primarySeedColor,
            foregroundColor: Colors.white,
          ),
          onPressed: () => Navigator.of(context).pop(true),
          child: const Text(StudioAndAttachmentStrings.grantConsent),
        ),
      ],
    );
  }

  Widget _buildWarningBanner(ThemeData theme) {
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.error.withValues(
          alpha: CommandPaletteConstants.skillConsentWarningFillAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Icon(
            Icons.warning_amber_rounded,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.error,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              StudioAndAttachmentStrings.skillConsentWarning,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurface,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildToolsSection(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          StudioAndAttachmentStrings.requestedTools,
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingTiny,
          children: <Widget>[
            for (final String tool in skill.allowedTools)
              _buildCapabilityBadge(
                theme: theme,
                icon: Icons.handyman_outlined,
                iconColor: theme.colorScheme.primary,
                label: tool,
              ),
          ],
        ),
      ],
    );
  }

  Widget _buildScriptsSection(
    ThemeData theme, {
    required bool isCompactScript,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          StudioAndAttachmentStrings.bundledScripts,
          style: theme.textTheme.labelMedium?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingSmall),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingTiny,
          children: <Widget>[
            for (final String script in bundledScripts)
              _buildCapabilityBadge(
                theme: theme,
                icon: Icons.code_rounded,
                iconColor: ThemeConstants.primarySeedColor,
                label: isCompactScript ? script.split('/').last : script,
              ),
          ],
        ),
      ],
    );
  }

  Widget _buildCapabilityBadge({
    required ThemeData theme,
    required IconData icon,
    required Color iconColor,
    required String label,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            icon,
            size: LayoutConstants.iconSizeSmall,
            color: iconColor,
          ),
          const SizedBox(width: LayoutConstants.spacingTiny),
          Flexible(
            child: Text(
              label,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
