import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/studio_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/router/route_paths.dart';
import '../../composer/models/trajectory_ref.dart';
import '../../composer/providers/composer_provider.dart';
import '../models/artifact.dart';
import '../models/studio_tab.dart';
import '../providers/studio_provider.dart';

/// Touch-friendly Studio header featuring version scrubber, tab bar, diff toggle, and actions.
class StudioHeader extends ConsumerWidget {
  final ArtifactRecord artifact;
  final bool showTabs;
  final bool showCloseButton;
  final VoidCallback? onClose;
  final StudioTab? activeTab;
  final ValueChanged<StudioTab>? onTabSelected;
  final ValueChanged<int>? onVersionSelected;
  final bool isSearchActive;
  final VoidCallback? onToggleSearch;

  const StudioHeader({
    super.key,
    required this.artifact,
    this.showTabs = true,
    this.showCloseButton = true,
    this.onClose,
    this.activeTab,
    this.onTabSelected,
    this.onVersionSelected,
    this.isSearchActive = false,
    this.onToggleSearch,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final StudioState studio = ref.watch(studioProvider);
    final bool isCompact =
        MediaQuery.of(context).size.width < LayoutConstants.phoneBreakpoint;

    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: 4.0,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface,
        border: Border(
          bottom: BorderSide(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: ThemeConstants.borderOpacitySubtle,
            ),
          ),
        ),
      ),
      child: LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          final bool isNarrow = constraints.maxWidth < 440.0;
          final bool isWideToolbar =
              constraints.maxWidth >= LayoutConstants.desktopBreakpoint;
          final bool hasMultipleVersions = artifact.versions.length > 1;
          final Widget kindBadge = _buildKindBadge(theme, isNarrow: isNarrow);
          final Widget actionButtons = _buildActionButtons(ref, theme, studio);

          if (isWideToolbar) {
            return _buildWideHeader(
              context,
              ref,
              theme,
              studio,
              kindBadge: kindBadge,
              actionButtons: actionButtons,
              isCompact: isCompact,
              hasMultipleVersions: hasMultipleVersions,
            );
          }

          return _buildCompactHeader(
            context,
            ref,
            theme,
            studio,
            kindBadge: kindBadge,
            actionButtons: actionButtons,
            hasMultipleVersions: hasMultipleVersions,
          );
        },
      ),
    );
  }

  Widget _buildKindBadge(ThemeData theme, {required bool isNarrow}) {
    final bool isDark = theme.brightness == Brightness.dark;
    final Color fgColor = artifact.kind.foregroundBadgeColor(isDark: isDark);
    final Color bgTint = Color(artifact.kind.badgeColorValue).withValues(
      alpha: isDark ? 0.24 : 0.14,
    );
    return Tooltip(
      message: artifact.kind.displayName,
      child: Container(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: 2.0,
        ),
        decoration: BoxDecoration(
          color: bgTint,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Icon(artifact.kind.icon, size: 13.0, color: fgColor),
            if (!isNarrow) ...<Widget>[
              const SizedBox(width: LayoutConstants.spacingTiny),
              Text(
                artifact.kind.displayName,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: fgColor,
                  fontWeight: FontWeight.bold,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildActionButtons(
    WidgetRef ref,
    ThemeData theme,
    StudioState studio,
  ) {
    final ButtonStyle compactIconBtnStyle = IconButton.styleFrom(
      minimumSize: const Size(28.0, 28.0),
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      padding: const EdgeInsets.all(4.0),
    );

    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (onToggleSearch != null)
          IconButton(
            key: const Key(StudioConstants.studioHeaderSearchToggleKey),
            style: compactIconBtnStyle,
            icon: Icon(
              isSearchActive ? Icons.search_off_rounded : Icons.search_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: isSearchActive ? theme.colorScheme.primary : null,
            ),
            tooltip: StringConstants.searchWithinArtifactTooltip,
            onPressed: onToggleSearch,
          ),
        IconButton(
          key: const Key(StudioConstants.studioReferenceButtonKey),
          style: compactIconBtnStyle,
          icon: const Icon(
            Icons.add_link_rounded,
            size: LayoutConstants.iconSizeMedium,
          ),
          tooltip: StringConstants.referenceArtifact,
          onPressed: () {
            ref.read(composerProvider.notifier).addReference(
                  TrajectoryRef.artifact(
                    artifactId: artifact.id,
                    title: artifact.title,
                    version: artifact.currentVersion,
                    content: artifact.content,
                  ),
                );
          },
        ),
        IconButton(
          key: const Key(StudioConstants.studioFullScreenButtonKey),
          style: compactIconBtnStyle,
          icon: Icon(
            studio.isFullScreen
                ? Icons.fullscreen_exit_rounded
                : Icons.fullscreen_rounded,
            size: LayoutConstants.iconSizeLarge,
          ),
          tooltip: studio.isFullScreen
              ? StudioConstants.exitFullScreen
              : StringConstants.fullScreen,
          onPressed: () {
            final bool nextFull = !studio.isFullScreen;
            ref.read(studioProvider.notifier).setFullScreen(nextFull);
            final bool isPhone = MediaQuery.sizeOf(ref.context).width <
                LayoutConstants.phoneBreakpoint;
            if (!isPhone) {
              final router = ref.read(routerProvider);
              if (router.currentRoute == AppRoute.studio) {
                ref.read(routerProvider.notifier).pop();
              } else if (nextFull) {
                ref.read(routerProvider.notifier).openStudio();
              }
            }
          },
        ),
        if (showCloseButton)
          IconButton(
            key: const Key(StudioConstants.studioCloseButtonKey),
            style: compactIconBtnStyle,
            icon: const Icon(
              Icons.close_rounded,
              size: LayoutConstants.iconSizeLarge,
            ),
            tooltip: StudioAndAttachmentStrings.closeStudio,
            onPressed: onClose ??
                () => ref.read(studioProvider.notifier).closeStudio(),
          ),
      ],
    );
  }

  Widget _buildWideHeader(
    BuildContext context,
    WidgetRef ref,
    ThemeData theme,
    StudioState studio, {
    required Widget kindBadge,
    required Widget actionButtons,
    required bool isCompact,
    required bool hasMultipleVersions,
  }) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          children: <Widget>[
            kindBadge,
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                artifact.title,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingMedium),
            if (showTabs && !isCompact) ...<Widget>[
              _buildTabSelector(context, ref, theme, studio),
              const SizedBox(width: LayoutConstants.spacingMedium),
            ],
            actionButtons,
          ],
        ),
        if (hasMultipleVersions) ...<Widget>[
          const SizedBox(height: 4.0),
          _buildVersionScrubber(context, ref, theme, studio),
        ],
      ],
    );
  }

  Widget _buildCompactHeader(
    BuildContext context,
    WidgetRef ref,
    ThemeData theme,
    StudioState studio, {
    required Widget kindBadge,
    required Widget actionButtons,
    required bool hasMultipleVersions,
  }) {
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          children: <Widget>[
            kindBadge,
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                artifact.title,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
            ),
            actionButtons,
          ],
        ),
        if (hasMultipleVersions) ...<Widget>[
          const SizedBox(height: 4.0),
          _buildVersionScrubber(context, ref, theme, studio),
        ],
        if (showTabs) ...<Widget>[
          const SizedBox(height: 4.0),
          _buildTabSelector(context, ref, theme, studio),
        ],
      ],
    );
  }

  Widget _buildVersionScrubber(
    BuildContext context,
    WidgetRef ref,
    ThemeData theme,
    StudioState studio,
  ) {
    final List<ArtifactVersion> versions = artifact.versions;
    final bool hasMultipleVersions = versions.length > 1;

    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        children: <Widget>[
          for (final ArtifactVersion ver in versions)
            _buildVersionPill(ref, theme, ver),
          if (hasMultipleVersions) ...<Widget>[
            const SizedBox(width: LayoutConstants.spacingSmall),
            _buildDiffToggleChip(ref, theme, studio),
          ],
        ],
      ),
    );
  }

  Widget _buildVersionPill(
    WidgetRef ref,
    ThemeData theme,
    ArtifactVersion ver,
  ) {
    final bool isCurrent = ver.versionNumber == artifact.currentVersion;
    final bool isLatest = ver.versionNumber == artifact.latestVersionNumber;

    return Padding(
      padding: const EdgeInsets.only(right: LayoutConstants.spacingTiny),
      child: InkWell(
        key: Key(StudioConstants.studioVersionPillKey(ver.versionNumber)),
        onTap: () {
          if (onVersionSelected != null) {
            onVersionSelected!(ver.versionNumber);
          } else {
            ref
                .read(studioProvider.notifier)
                .scrubVersion(artifact.id, ver.versionNumber);
          }
        },
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        child: Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: 4.0,
          ),
          decoration: BoxDecoration(
            color: isCurrent
                ? theme.colorScheme.primaryContainer
                : theme.colorScheme.surfaceContainerHigh,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
          child: Text(
            isLatest
                ? StudioConstants.versionPillLatest(
                    ver.versionNumber,
                    StringConstants.latestVersionSuffix,
                  )
                : StudioConstants.versionPill(ver.versionNumber),
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: isCurrent ? FontWeight.bold : FontWeight.w500,
              color: isCurrent
                  ? theme.colorScheme.onPrimaryContainer
                  : theme.colorScheme.onSurface,
            ),
          ),
        ),
      ),
    );
  }

  static const String _compactActivityLabel = 'Activity';

  Widget _buildDiffToggleChip(
    WidgetRef ref,
    ThemeData theme,
    StudioState studio,
  ) {
    return FilterChip(
      key: const Key(StudioConstants.studioDiffToggleKey),
      showCheckmark: false,
      avatar: Icon(
        Icons.difference_outlined,
        size: 14.0,
        color: studio.compareDiff
            ? theme.colorScheme.primary
            : theme.colorScheme.onSurfaceVariant,
      ),
      label: Text(
        studio.compareDiff
            ? '${StringConstants.diffActivePrefix} (v${studio.compareOldVersion} <-> v${artifact.currentVersion})'
            : StringConstants.compareDiff,
        style: theme.textTheme.labelSmall?.copyWith(
          fontWeight: studio.compareDiff ? FontWeight.bold : FontWeight.normal,
        ),
      ),
      selected: studio.compareDiff,
      onSelected: (bool selected) {
        ref.read(studioProvider.notifier).toggleCompareDiff(enabled: selected);
      },
    );
  }

  Widget _buildTabSelector(
    BuildContext context,
    WidgetRef ref,
    ThemeData theme,
    StudioState studio,
  ) {
    final currentTab = activeTab ?? studio.activeTab;
    return LayoutBuilder(
      builder: (context, constraints) {
        final double availWidth = constraints.maxWidth.isFinite
            ? constraints.maxWidth
            : MediaQuery.sizeOf(context).width;
        final isNarrow = availWidth < 420.0;
        final isCompactActivity = availWidth < 560.0;
        final isUltraNarrow = availWidth < 250.0;
        return Container(
          padding: const EdgeInsets.all(2.0),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerHighest.withValues(
              alpha: 0.45,
            ),
            borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: StudioTab.values.map((tab) {
              final isSelected = tab == currentTab;
              final tabText =
                  (tab == StudioTab.activityConsole && isCompactActivity)
                      ? _compactActivityLabel
                      : (isNarrow ? tab.shortLabel : tab.displayName);
              return Flexible(
                child: Tooltip(
                  message: tab.displayName,
                  child: InkWell(
                    key: Key(StudioConstants.studioTabSegmentKey(tab.name)),
                    borderRadius: BorderRadius.circular(
                      LayoutConstants.radiusSmall - 2.0,
                    ),
                    onTap: () {
                      if (onTabSelected != null) {
                        onTabSelected!(tab);
                      } else {
                        ref.read(studioProvider.notifier).selectTab(tab);
                      }
                    },
                    child: Container(
                      padding: EdgeInsets.symmetric(
                        horizontal: isNarrow ? 7.0 : 10.0,
                        vertical: 4.0,
                      ),
                      decoration: BoxDecoration(
                        color: isSelected
                            ? theme.colorScheme.secondaryContainer
                            : Colors.transparent,
                        borderRadius: BorderRadius.circular(
                          LayoutConstants.radiusSmall - 2.0,
                        ),
                      ),
                      child: Row(
                        mainAxisSize: MainAxisSize.min,
                        children: <Widget>[
                          Icon(
                            isSelected ? tab.activeIcon : tab.icon,
                            size: 13.5,
                            color: isSelected
                                ? theme.colorScheme.onSecondaryContainer
                                : theme.colorScheme.onSurfaceVariant,
                          ),
                          if (!isUltraNarrow) ...<Widget>[
                            const SizedBox(width: 4.0),
                            Flexible(
                              child: Text(
                                tabText,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                softWrap: false,
                                style: TextStyle(
                                  fontSize: 10.5,
                                  fontWeight: isSelected
                                      ? FontWeight.w700
                                      : FontWeight.w600,
                                  color: isSelected
                                      ? theme.colorScheme.onSecondaryContainer
                                      : theme.colorScheme.onSurfaceVariant,
                                ),
                              ),
                            ),
                          ],
                        ],
                      ),
                    ),
                  ),
                ),
              );
            }).toList(),
          ),
        );
      },
    );
  }
}
