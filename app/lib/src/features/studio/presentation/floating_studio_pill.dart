import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/studio_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../models/artifact.dart';
import '../providers/studio_provider.dart';

/// Floating studio pill bar anchored above mobile composer.
class FloatingStudioPill extends StatelessWidget {
  final ArtifactRecord? artifact;
  final int? errorCount;
  final VoidCallback? onTap;

  const FloatingStudioPill({
    super.key,
    this.artifact,
    this.errorCount,
    this.onTap,
  });

  @override
  Widget build(BuildContext context) {
    if (artifact != null) {
      return _buildPill(
        context: context,
        artifact: artifact!,
        errorCount: errorCount ?? 0,
        isOpen: false,
        onTap: onTap ?? () {},
      );
    }

    return Consumer(
      builder: (BuildContext context, WidgetRef ref, _) {
        final StudioState studio = ref.watch(studioProvider);
        final ArtifactRecord? activeArtifact = studio.activeArtifact;
        if (activeArtifact == null) {
          return const SizedBox.shrink();
        }
        return _buildPill(
          context: context,
          artifact: activeArtifact,
          errorCount: errorCount ?? studio.errorCount,
          isOpen: studio.isOpen,
          onTap: onTap ??
              () {
                if (studio.isOpen) {
                  ref.read(studioProvider.notifier).setSheetSnapPoint(
                      StudioConstants.sheetExpandedChildSize);
                } else {
                  ref.read(studioProvider.notifier).openArtifact(
                        activeArtifact,
                        snapPoint: StudioConstants.sheetMinChildSize,
                      );
                }
              },
        );
      },
    );
  }

  Widget _buildPill({
    required BuildContext context,
    required ArtifactRecord artifact,
    required int errorCount,
    required bool isOpen,
    required VoidCallback onTap,
  }) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final bool isDark = theme.brightness == Brightness.dark;

    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingTiny,
      ),
      child: Center(
        child: Material(
          elevation: isDark
              ? StudioConstants.floatingPillDarkElevation
              : StudioConstants.floatingPillLightElevation,
          shadowColor: Colors.black.withValues(
            alpha: StudioConstants.floatingPillShadowAlpha,
          ),
          surfaceTintColor: Colors.transparent,
          color: isDark
              ? ThemeConstants.darkContainerHigh
              : colors.surfaceContainerLowest,
          shape: StadiumBorder(
            side: BorderSide(
              color: colors.onSurface.withValues(
                alpha: StudioConstants.floatingPillBorderAlpha,
              ),
              width: StudioConstants.floatingPillBorderWidth,
            ),
          ),
          child: InkWell(
            key: const Key(StudioConstants.floatingPillKey),
            onTap: onTap,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            child: Container(
              constraints: const BoxConstraints(
                minHeight: LayoutConstants.minTouchTargetSize,
                maxWidth: StudioConstants.floatingPillMaxWidth,
              ),
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingLarge,
                vertical: LayoutConstants.spacingSmall,
              ),
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Icon(
                    artifact.kind.icon,
                    size: LayoutConstants.iconSizeSmall,
                    color: isOpen ? colors.primary : colors.onSurfaceVariant,
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Flexible(
                    child: Text(
                      artifact.title,
                      style: theme.textTheme.labelMedium?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                  ),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  if (errorCount > 0) ...<Widget>[
                    _buildErrorBadge(errorCount),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                  ],
                  _buildActionBadge(theme, colors, isOpen),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildErrorBadge(int errorCount) {
    return Container(
      key: const Key(StudioConstants.floatingPillErrorBadgeKey),
      padding: const EdgeInsets.symmetric(
        horizontal: StudioConstants.floatingPillBadgeHorizontalPad,
        vertical: StudioConstants.floatingPillErrorVerticalPad,
      ),
      decoration: BoxDecoration(
        color: ThemeConstants.budgetRedColor,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          const Icon(
            Icons.warning_amber_rounded,
            size: StudioConstants.floatingPillErrorIconSize,
            color: Colors.white,
          ),
          const SizedBox(width: StudioConstants.floatingPillErrorGap),
          Text(
            '$errorCount',
            style: const TextStyle(
              color: Colors.white,
              fontSize: StudioConstants.floatingPillBadgeFontSize,
              fontWeight: FontWeight.bold,
              fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildActionBadge(
    ThemeData theme,
    ColorScheme colors,
    bool isOpen,
  ) {
    return Container(
      key: const Key(StudioConstants.floatingPillActionKey),
      padding: const EdgeInsets.symmetric(
        horizontal: StudioConstants.floatingPillBadgeHorizontalPad,
        vertical: StudioConstants.floatingPillActionVerticalPad,
      ),
      decoration: BoxDecoration(
        color: isOpen
            ? colors.primary.withValues(
                alpha: StudioConstants.floatingPillActionBgAlpha,
              )
            : colors.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Text(
            isOpen
                ? StudioConstants.pillActiveLabel
                : StudioConstants.pillOpenLabel,
            style: theme.textTheme.labelSmall?.copyWith(
              color: isOpen ? colors.primary : colors.onSurfaceVariant,
              fontWeight: FontWeight.w600,
              fontSize: StudioConstants.floatingPillBadgeFontSize,
            ),
          ),
          const SizedBox(width: StudioConstants.floatingPillActionGap),
          Icon(
            Icons.keyboard_arrow_up_rounded,
            size: StudioConstants.floatingPillActionIconSize,
            color: isOpen ? colors.primary : colors.onSurfaceVariant,
          ),
        ],
      ),
    );
  }
}
