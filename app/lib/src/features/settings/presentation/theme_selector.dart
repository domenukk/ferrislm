import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../../../core/theme/theme_provider.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import 'widgets/settings_card_header.dart';

/// Centralized constants and keys for [ThemeSelector].
abstract final class ThemeSelectorConstants {
  static const String cardKey = ToolActionConstants.themeSelectorCardKey;
  static const String modeChipPrefix = ToolActionConstants.themeModeChipPrefix;
  static String modeChipKeyString(String modeName) =>
      '$modeChipPrefix$modeName';
}

/// Card widget allowing users to select the active theme mode including Lights Out.
class ThemeSelector extends ConsumerWidget {
  static const Key cardKey = Key(ThemeSelectorConstants.cardKey);
  static Key modeChipKey(AppThemeMode mode) =>
      Key(ThemeSelectorConstants.modeChipKeyString(mode.name));

  final bool showTitle;

  const ThemeSelector({super.key, this.showTitle = true});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final activeThemeMode = ref.watch(themeModeProvider);
    final themeNotifier = ref.read(themeModeProvider.notifier);
    final theme = Theme.of(context);

    return Card(
      key: ThemeSelector.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            if (showTitle) ...<Widget>[
              const SettingsCardHeader(
                icon: Icons.palette_outlined,
                svgGlyph: OnboardingSvgGlyph.palette,
                title: StringConstants.appearanceSectionTitle,
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
            ],
            Text(
              activeThemeMode.description,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            FittedBox(
              fit: BoxFit.scaleDown,
              alignment: Alignment.centerLeft,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  for (final (int i, AppThemeMode mode)
                      in AppThemeMode.values.indexed) ...<Widget>[
                    if (i > 0)
                      const SizedBox(width: LayoutConstants.spacingExtraSmall),
                    ChoiceChip(
                      key: ThemeSelector.modeChipKey(mode),
                      visualDensity: VisualDensity.compact,
                      materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      labelPadding: const EdgeInsets.symmetric(horizontal: 4.0),
                      showCheckmark: false,
                      side: BorderSide.none,
                      backgroundColor: Colors.transparent,
                      selectedColor: ThemeConstants.primarySeedColor
                          .withValues(alpha: 0.20),
                      avatar: OnboardingSvgIcon(
                        glyph: switch (mode) {
                          AppThemeMode.system =>
                            OnboardingSvgGlyph.splitDisplay,
                          AppThemeMode.light => OnboardingSvgGlyph.sun,
                          AppThemeMode.dark => OnboardingSvgGlyph.crescentMoon,
                          AppThemeMode.lightsOut =>
                            OnboardingSvgGlyph.oledEclipse,
                        },
                        fallbackIcon: mode.icon,
                        size: LayoutConstants.iconSizeSmall,
                        color: mode == activeThemeMode
                            ? theme.colorScheme.primary
                            : theme.colorScheme.onSurfaceVariant,
                        isHighlighted: mode == activeThemeMode,
                      ),
                      label: Text(mode.displayName),
                      selected: mode == activeThemeMode,
                      onSelected: (bool selected) {
                        if (selected) {
                          themeNotifier.setThemeMode(mode);
                        }
                      },
                    ),
                  ],
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
