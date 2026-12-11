import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Icon + title row shared by the Settings cards.
class SettingsCardHeader extends StatelessWidget {
  const SettingsCardHeader({
    super.key,
    required this.icon,
    required this.title,
    this.iconColor,
    this.svgGlyph,
  });

  final IconData icon;
  final String title;
  final Color? iconColor;
  final OnboardingSvgGlyph? svgGlyph;

  static OnboardingSvgGlyph _resolveGlyph(IconData iconData) {
    if (iconData == Icons.keyboard_alt_outlined) {
      return OnboardingSvgGlyph.keyboard;
    }
    if (iconData == Icons.code_rounded) {
      return OnboardingSvgGlyph.codeBrackets;
    }
    if (iconData == Icons.notifications_active_outlined) {
      return OnboardingSvgGlyph.bell;
    }
    if (iconData == Icons.record_voice_over_outlined) {
      return OnboardingSvgGlyph.audioWave;
    }
    if (iconData == Icons.menu_book_outlined) {
      return OnboardingSvgGlyph.bookMemory;
    }
    if (iconData == Icons.integration_instructions_outlined) {
      return OnboardingSvgGlyph.fileNote;
    }
    if (iconData == Icons.developer_board_outlined) {
      return OnboardingSvgGlyph.gpuSilicon;
    }
    if (iconData == Icons.hub_outlined || iconData == Icons.loop_rounded) {
      return OnboardingSvgGlyph.moeRouter;
    }
    if (iconData == Icons.cloud_download_outlined) {
      return OnboardingSvgGlyph.huggingFaceHub;
    }
    if (iconData == Icons.speed_outlined) {
      return OnboardingSvgGlyph.tierTiny;
    }
    if (iconData == Icons.layers_outlined) {
      return OnboardingSvgGlyph.loraLayers;
    }
    if (iconData == Icons.extension_outlined ||
        iconData == Icons.inventory_2_outlined ||
        iconData == Icons.compress_outlined) {
      return OnboardingSvgGlyph.modelsCube;
    }
    if (iconData == Icons.shield_outlined ||
        iconData == Icons.health_and_safety_outlined) {
      return OnboardingSvgGlyph.shield;
    }
    if (iconData == Icons.settings_suggest_outlined ||
        iconData == Icons.memory_rounded ||
        iconData == Icons.pie_chart_outline_rounded) {
      return OnboardingSvgGlyph.memoryChip;
    }
    if (iconData == Icons.monitor_heart_outlined ||
        iconData == Icons.model_training_outlined ||
        iconData == Icons.auto_awesome_outlined ||
        iconData == Icons.psychology_outlined) {
      return OnboardingSvgGlyph.reasoningSpark;
    }
    return OnboardingSvgGlyph.compass;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Row(
      children: <Widget>[
        OnboardingSvgIcon(
          glyph: svgGlyph ?? _resolveGlyph(icon),
          fallbackIcon: icon,
          size: LayoutConstants.iconSizeMedium,
          color: theme.colorScheme.onSurfaceVariant,
          isHighlighted: false,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            title,
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
      ],
    );
  }
}
