import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Unified compact context pill used for line comments, file snippets, and inline context items
/// so every context attachment in Composer and MessageBubble renders with identical geometry.
class UnifiedContextPill extends StatelessWidget {
  static const double _iconSize = 13.0;
  static const double _defaultBadgeBgAlpha = 0.15;
  static const double _darkPrimaryBgAlpha = 0.28;
  static const double _darkPrimaryBadgeBgAlpha = 0.16;
  static const double _lightPrimaryBgAlpha = 0.11;
  static const double _lightPrimaryBadgeBgAlpha = 0.14;

  final IconData icon;
  final OnboardingSvgGlyph? svgGlyph;
  final String? badgeText;
  final String label;
  final Color? accentColor;
  final bool isOnPrimaryBubble;
  final VoidCallback? onTap;
  final VoidCallback? onRemove;
  final Key? removeKey;

  const UnifiedContextPill({
    super.key,
    required this.icon,
    this.svgGlyph,
    this.badgeText,
    required this.label,
    this.accentColor,
    this.isOnPrimaryBubble = false,
    this.onTap,
    this.onRemove,
    this.removeKey,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isDark = theme.brightness == Brightness.dark;
    final (Color pillBg, Color badgeBg, Color effectiveAccent, Color labelFg) =
        isOnPrimaryBubble
            ? (isDark
                ? (
                    Colors.black.withValues(alpha: _darkPrimaryBgAlpha),
                    Colors.white.withValues(alpha: _darkPrimaryBadgeBgAlpha),
                    ThemeConstants.darkOnPrimaryBubble,
                    ThemeConstants.darkOnPrimaryBubble,
                  )
                : (
                    theme.colorScheme.onPrimaryContainer.withValues(
                      alpha: _lightPrimaryBgAlpha,
                    ),
                    theme.colorScheme.onPrimaryContainer.withValues(
                      alpha: _lightPrimaryBadgeBgAlpha,
                    ),
                    theme.colorScheme.onPrimaryContainer,
                    theme.colorScheme.onPrimaryContainer,
                  ))
            : (
                theme.colorScheme.surfaceContainerHighest,
                (accentColor ?? theme.colorScheme.onSurfaceVariant)
                    .withValues(alpha: _defaultBadgeBgAlpha),
                accentColor ?? theme.colorScheme.onSurfaceVariant,
                theme.colorScheme.onSurface,
              );
    return Material(
      color: Colors.transparent,
      child: InkWell(
        borderRadius: BorderRadius.circular(999),
        onTap: onTap,
        child: Container(
          padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 3),
          decoration: BoxDecoration(
            color: pillBg,
            borderRadius: BorderRadius.circular(999),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: svgGlyph ?? OnboardingSvgGlyph.editPen,
                fallbackIcon: icon,
                size: _iconSize,
                color: effectiveAccent,
              ),
              if (badgeText != null && badgeText!.isNotEmpty) ...<Widget>[
                const SizedBox(width: 4),
                Container(
                  padding:
                      const EdgeInsets.symmetric(horizontal: 5, vertical: 1),
                  decoration: BoxDecoration(
                    color: badgeBg,
                    borderRadius: BorderRadius.circular(4),
                  ),
                  child: Text(
                    badgeText!,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.labelSmall?.copyWith(
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                      fontSize: 10.0,
                      fontWeight: FontWeight.w700,
                      color: effectiveAccent,
                    ),
                  ),
                ),
              ],
              const SizedBox(width: 5),
              ConstrainedBox(
                constraints: const BoxConstraints(maxWidth: 180),
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    fontSize: 10.5,
                    fontWeight: FontWeight.w600,
                    color: labelFg,
                  ),
                ),
              ),
              if (onRemove != null) ...<Widget>[
                const SizedBox(width: 4),
                InkWell(
                  key: removeKey,
                  borderRadius: BorderRadius.circular(999),
                  onTap: onRemove,
                  child: Icon(
                    Icons.close_rounded,
                    size: _iconSize,
                    color: isOnPrimaryBubble
                        ? labelFg
                        : theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
