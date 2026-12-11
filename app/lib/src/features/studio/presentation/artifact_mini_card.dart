import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/studio_constants.dart';
import '../../../core/router/app_router.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../models/artifact.dart';
import '../providers/studio_provider.dart';

/// Compact interactive artifact mini-card rendered inside message bubble stream.
class ArtifactMiniCard extends ConsumerWidget {
  final ArtifactRecord artifact;
  final VoidCallback? onOpen;

  const ArtifactMiniCard({super.key, required this.artifact, this.onOpen});

  void _handleOpen(BuildContext context, WidgetRef ref) {
    ref.read(studioProvider.notifier).openArtifact(artifact);
    final double width = MediaQuery.sizeOf(context).width;
    if (width >= LayoutConstants.desktopBreakpoint) {
      if (ref.read(routerProvider).isSecondaryRoute) {
        ref.read(routerProvider.notifier).openChat();
      }
      ref
          .read(desktopLayoutProvider.notifier)
          .selectTab(DesktopWorkbenchTab.studio);
    } else if (width < LayoutConstants.phoneBreakpoint) {
      ref.read(routerProvider.notifier).openStudio();
    }
    onOpen?.call();
  }

  String _getSummary() {
    switch (artifact.kind) {
      case ArtifactKind.document:
        final words = artifact.latestContent
            .trim()
            .split(RegExp(r'\s+'))
            .where((w) => w.isNotEmpty)
            .length;
        final minutes = (words / 200).ceil();
        return StudioConstants.wordsAndReadTime(words, minutes);
      case ArtifactKind.dataSheet:
        final lines = artifact.latestContent
            .trim()
            .split('\n')
            .where((l) => l.isNotEmpty)
            .length;
        return StudioConstants.rowsSummary(lines);
      case ArtifactKind.visualDiagram:
        return StudioConstants.vectorSummary;
      case ArtifactKind.studyDeck:
        final cards =
            artifact.latestContent.split(RegExp(r'(\n|^)Q:|\n---')).length;
        return StudioConstants.flashcardsSummary(cards);
      case ArtifactKind.interactiveWebApp:
        return StudioConstants.webAppSummary;
      case ArtifactKind.codeSnippet:
        final lines = artifact.latestContent.split('\n').length;
        return StudioConstants.linesSummary(lines);
    }
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final Color badgeColor = Color(artifact.kind.badgeColorValue);

    return Container(
      key: Key(StudioConstants.artifactMiniCardKey(artifact.id)),
      margin: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingTiny,
      ),
      constraints:
          const BoxConstraints(maxWidth: StudioConstants.miniCardMaxWidth),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Material(
        color: Colors.transparent,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        child: InkWell(
          onTap: () => _handleOpen(context, ref),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
          child: LayoutBuilder(
            builder: (BuildContext context, BoxConstraints constraints) {
              final bool isNarrow = constraints.maxWidth < 340.0 ||
                  MediaQuery.sizeOf(context).width <
                      LayoutConstants.phoneBreakpoint;
              return Padding(
                padding: EdgeInsets.symmetric(
                  horizontal: isNarrow
                      ? LayoutConstants.spacingSmall
                      : LayoutConstants.spacingMedium,
                  vertical: isNarrow
                      ? LayoutConstants.spacingTiny
                      : LayoutConstants.spacingSmall,
                ),
                child: Row(
                  children: <Widget>[
                    _buildKindAvatar(badgeColor, isNarrow: isNarrow),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Expanded(child: _buildTitleAndSummary(theme)),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    _buildOpenButton(context, ref, theme, isNarrow: isNarrow),
                  ],
                ),
              );
            },
          ),
        ),
      ),
    );
  }

  Widget _buildKindAvatar(Color badgeColor, {required bool isNarrow}) {
    return Container(
      width: isNarrow ? 28.0 : 32.0,
      height: isNarrow ? 28.0 : 32.0,
      decoration: BoxDecoration(
        color: badgeColor.withValues(alpha: 0.12),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Icon(
        artifact.kind.icon,
        color: badgeColor,
        size: isNarrow ? 16.0 : 18.0,
      ),
    );
  }

  Widget _buildTitleAndSummary(ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Expanded(
              child: Text(
                artifact.title,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                  height: 1.2,
                ),
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingTiny),
            Container(
              padding: const EdgeInsets.symmetric(
                horizontal: 6.0,
                vertical: 1.0,
              ),
              decoration: BoxDecoration(
                color: theme.colorScheme.primaryContainer,
                borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
              ),
              child: Text(
                'v${artifact.currentVersion}',
                style: theme.textTheme.labelSmall?.copyWith(
                  fontSize: 10.0,
                  fontWeight: FontWeight.bold,
                  color: theme.colorScheme.onPrimaryContainer,
                ),
              ),
            ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingMicro),
        Text(
          _getSummary(),
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ],
    );
  }

  Widget _buildOpenButton(
    BuildContext context,
    WidgetRef ref,
    ThemeData theme, {
    required bool isNarrow,
  }) {
    return FilledButton.tonal(
      key: Key(StudioConstants.artifactMiniCardOpenButtonKey(artifact.id)),
      onPressed: () => _handleOpen(context, ref),
      style: FilledButton.styleFrom(
        visualDensity: VisualDensity.compact,
        padding: EdgeInsets.symmetric(
          horizontal: isNarrow
              ? LayoutConstants.spacingSmall
              : LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
      ),
      child: const Text(StringConstants.open),
    );
  }
}
