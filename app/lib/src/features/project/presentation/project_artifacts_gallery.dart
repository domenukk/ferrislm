import 'package:ferrislm_app/src/core/constants/artifacts_and_console_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/router/app_router.dart';
import '../../../core/widgets/ui_search_bar.dart';
import '../../composer/models/trajectory_ref.dart';
import '../../composer/providers/composer_provider.dart';
import '../../layout/providers/desktop_layout_provider.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../studio/models/artifact_kind.dart';
import '../../studio/models/artifact_record.dart';
import '../../studio/providers/studio_provider.dart';
import '../models/project_workspace.dart';
import '../providers/project_provider.dart';

/// Category filter for artifacts gallery.
enum ArtifactGalleryFilter {
  all(label: 'All'),
  documents(label: 'Documents'),
  visualizations(label: 'Visualizations'),
  apps(label: 'Apps');

  final String label;
  const ArtifactGalleryFilter({required this.label});
}

/// Unified shelf & gallery of documents, study decks, charts, and interactive mini-apps in a project.
class ProjectArtifactsGallery extends ConsumerStatefulWidget {
  const ProjectArtifactsGallery({super.key});

  @override
  ConsumerState<ProjectArtifactsGallery> createState() =>
      _ProjectArtifactsGalleryState();
}

class _ProjectArtifactsGalleryState
    extends ConsumerState<ProjectArtifactsGallery> {
  ArtifactGalleryFilter _selectedFilter = ArtifactGalleryFilter.all;
  String _searchQuery = '';

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final projectState = ref.watch(projectProvider);
    final activeProject = projectState.activeProject;
    final allArtifacts = activeProject?.artifacts ?? <ProjectArtifact>[];
    final filtered = _filterArtifacts(allArtifacts);

    return Container(
      key: const Key(ArtifactsAndConsoleConstants.artifactsGalleryKey),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Padding(
            padding: const EdgeInsets.fromLTRB(
              LayoutConstants.spacingMedium,
              LayoutConstants.spacingSmall,
              LayoutConstants.spacingMedium,
              0.0,
            ),
            child: UiSearchBar(
              searchFieldKey: const Key(
                ArtifactsAndConsoleConstants.artifactsSearchFieldKey,
              ),
              clearButtonKey: const Key(
                ArtifactsAndConsoleConstants.artifactsSearchClearButtonKey,
              ),
              hintText: StringConstants.searchStudioArtifactsPlaceholder,
              query: _searchQuery,
              matchCount: filtered.length,
              totalCount: allArtifacts.length,
              onQueryChanged: (v) => setState(() => _searchQuery = v),
            ),
          ),
          _buildFilterBar(theme),
          const Divider(height: 1.0),
          Expanded(
            child: filtered.isEmpty
                ? _buildEmptyState(theme)
                : _buildArtifactGrid(theme, filtered),
          ),
        ],
      ),
    );
  }

  Widget _buildFilterBar(ThemeData theme) {
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      child: Row(
        children: ArtifactGalleryFilter.values.map((filter) {
          final isSelected = filter == _selectedFilter;
          return Padding(
            padding: const EdgeInsets.only(right: LayoutConstants.spacingTiny),
            child: ChoiceChip(
              key: Key(
                ArtifactsAndConsoleConstants.artifactsFilterChipKey(
                  filter.name,
                ),
              ),
              showCheckmark: false,
              visualDensity: VisualDensity.compact,
              labelPadding: const EdgeInsets.symmetric(horizontal: 4.0),
              avatar: OnboardingSvgIcon(
                glyph: switch (filter) {
                  ArtifactGalleryFilter.all => OnboardingSvgGlyph.compass,
                  ArtifactGalleryFilter.documents =>
                    OnboardingSvgGlyph.fileNote,
                  ArtifactGalleryFilter.visualizations =>
                    OnboardingSvgGlyph.visionEye,
                  ArtifactGalleryFilter.apps => OnboardingSvgGlyph.modelsCube,
                },
                size: 13.0,
                isHighlighted: isSelected,
              ),
              label: Text(
                filter.label,
                style: const TextStyle(fontSize: 12.0),
              ),
              selected: isSelected,
              onSelected: (selected) {
                if (selected) {
                  setState(() {
                    _selectedFilter = filter;
                  });
                }
              },
            ),
          );
        }).toList(),
      ),
    );
  }

  Widget _buildEmptyState(ThemeData theme) {
    return Center(
      key: const Key(ArtifactsAndConsoleConstants.artifactsEmptyStateKey),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingLarge),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.modelsCube,
              fallbackIcon: Icons.auto_awesome_mosaic_outlined,
              size: ArtifactsAndConsoleConstants.emptyIconSize,
              color: theme.colorScheme.outline,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              ArtifactsAndConsoleConstants.emptyCategoryMessage,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildArtifactGrid(ThemeData theme, List<ProjectArtifact> artifacts) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow =
            constraints.maxWidth < LayoutConstants.phoneBreakpoint;
        if (isNarrow) {
          return ListView.separated(
            padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            itemCount: artifacts.length,
            separatorBuilder: (_, __) =>
                const SizedBox(height: LayoutConstants.spacingSmall),
            itemBuilder: (context, index) {
              final item = artifacts[index];
              return _buildArtifactCard(theme, item, isNarrow: true);
            },
          );
        }
        return GridView.builder(
          padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
          gridDelegate: const SliverGridDelegateWithMaxCrossAxisExtent(
            maxCrossAxisExtent:
                ArtifactsAndConsoleConstants.gridMaxCrossAxisExtent,
            mainAxisSpacing: LayoutConstants.spacingMedium,
            crossAxisSpacing: LayoutConstants.spacingMedium,
            mainAxisExtent: ArtifactsAndConsoleConstants.gridMainAxisExtent,
          ),
          itemCount: artifacts.length,
          itemBuilder: (context, index) {
            final item = artifacts[index];
            return _buildArtifactCard(theme, item, isNarrow: false);
          },
        );
      },
    );
  }

  Widget _buildArtifactCard(
    ThemeData theme,
    ProjectArtifact item, {
    bool isNarrow = false,
  }) {
    if (isNarrow) {
      return _buildNarrowArtifactCard(theme, item);
    }
    return _buildDesktopArtifactCard(theme, item);
  }

  Widget _buildNarrowArtifactCard(ThemeData theme, ProjectArtifact item) {
    return Card(
      key: Key(ArtifactsAndConsoleConstants.artifactCardKey(item.id)),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: () => _openInStudio(item),
        child: IntrinsicHeight(
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildCardThumbnail(theme, item, isNarrow: true),
              Expanded(
                child: Padding(
                  padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: <Widget>[
                      Text(
                        item.title,
                        style: theme.textTheme.titleSmall?.copyWith(
                          fontWeight: FontWeight.bold,
                        ),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                      const SizedBox(height: LayoutConstants.spacingTiny),
                      Text(
                        ArtifactsAndConsoleConstants.artifactMetaText(
                          item.kind.displayName,
                          item.version,
                          item.tokenCount,
                        ),
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                          fontSize: ArtifactsAndConsoleConstants.metaFontSize,
                        ),
                      ),
                      const SizedBox(height: LayoutConstants.spacingTiny),
                      Text(
                        item.previewSnippet,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant.withValues(
                            alpha: ArtifactsAndConsoleConstants
                                .previewSnippetAlpha,
                          ),
                        ),
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                      ),
                      const SizedBox(height: LayoutConstants.spacingTiny),
                      Align(
                        alignment: Alignment.centerRight,
                        child: _buildInsertRefButton(
                          item,
                          minHeight: ArtifactsAndConsoleConstants
                              .mobileButtonMinHeight,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildDesktopArtifactCard(ThemeData theme, ProjectArtifact item) {
    return Card(
      key: Key(ArtifactsAndConsoleConstants.artifactCardKey(item.id)),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: () => _openInStudio(item),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildCardThumbnail(theme, item, isNarrow: false),
            Expanded(
              child: Padding(
                padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Text(
                      item.title,
                      style: theme.textTheme.titleSmall?.copyWith(
                        fontWeight: FontWeight.bold,
                      ),
                      maxLines: 1,
                      overflow: TextOverflow.ellipsis,
                    ),
                    const SizedBox(height: LayoutConstants.spacingTiny),
                    Text(
                      ArtifactsAndConsoleConstants.artifactMetaText(
                        item.kind.displayName,
                        item.version,
                        item.tokenCount,
                      ),
                      style: theme.textTheme.bodySmall?.copyWith(
                        color: theme.colorScheme.onSurfaceVariant,
                        fontSize: ArtifactsAndConsoleConstants.metaFontSize,
                      ),
                    ),
                    const SizedBox(height: LayoutConstants.spacingTiny),
                    Expanded(
                      child: Text(
                        item.previewSnippet,
                        style: theme.textTheme.bodySmall?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant.withValues(
                            alpha: ArtifactsAndConsoleConstants
                                .previewSnippetAlpha,
                          ),
                        ),
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                      ),
                    ),
                    const SizedBox(height: LayoutConstants.spacingTiny),
                    Align(
                      alignment: Alignment.centerRight,
                      child: _buildInsertRefButton(
                        item,
                        minHeight:
                            ArtifactsAndConsoleConstants.desktopButtonMinHeight,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildInsertRefButton(
    ProjectArtifact item, {
    required double minHeight,
  }) {
    return TextButton.icon(
      key:
          Key(ArtifactsAndConsoleConstants.artifactInsertRefButtonKey(item.id)),
      style: TextButton.styleFrom(
        padding: const EdgeInsets.symmetric(horizontal: 8.0),
        minimumSize: Size(0, minHeight),
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      ),
      icon: const Icon(
        Icons.reply,
        size: ArtifactsAndConsoleConstants.actionIconSize,
      ),
      label: const Text(
        StringConstants.insertRef,
        style: TextStyle(fontSize: ArtifactsAndConsoleConstants.actionFontSize),
      ),
      onPressed: () => _insertReference(item),
    );
  }

  Widget _buildCardThumbnail(
    ThemeData theme,
    ProjectArtifact item, {
    bool isNarrow = false,
  }) {
    return Container(
      width:
          isNarrow ? ArtifactsAndConsoleConstants.mobileThumbnailWidth : null,
      height:
          isNarrow ? null : ArtifactsAndConsoleConstants.desktopThumbnailHeight,
      color: theme.colorScheme.surfaceContainerHighest.withValues(
        alpha: ArtifactsAndConsoleConstants.thumbnailBgAlpha,
      ),
      alignment: Alignment.center,
      child: Icon(
        _getKindIcon(item.kind),
        size: isNarrow
            ? ArtifactsAndConsoleConstants.mobileKindIconSize
            : ArtifactsAndConsoleConstants.desktopKindIconSize,
        color: ThemeConstants.rustAccentGlow.withValues(
          alpha: ArtifactsAndConsoleConstants.thumbnailIconAlpha,
        ),
      ),
    );
  }

  List<ProjectArtifact> _filterArtifacts(List<ProjectArtifact> all) {
    final byCategory = switch (_selectedFilter) {
      ArtifactGalleryFilter.all => all,
      ArtifactGalleryFilter.documents => all
          .where(
            (a) =>
                a.kind == ArtifactKind.document ||
                a.kind == ArtifactKind.studyDeck ||
                a.kind == ArtifactKind.codeSnippet,
          )
          .toList(),
      ArtifactGalleryFilter.visualizations => all
          .where(
            (a) =>
                a.kind == ArtifactKind.visualDiagram ||
                a.kind == ArtifactKind.dataSheet,
          )
          .toList(),
      ArtifactGalleryFilter.apps =>
        all.where((a) => a.kind == ArtifactKind.interactiveWebApp).toList(),
    };
    final q = _searchQuery.trim().toLowerCase();
    if (q.isEmpty) return byCategory;
    return byCategory.where((a) {
      return a.title.toLowerCase().contains(q) ||
          a.kind.displayName.toLowerCase().contains(q) ||
          a.previewSnippet.toLowerCase().contains(q);
    }).toList(growable: false);
  }

  IconData _getKindIcon(ArtifactKind kind) {
    switch (kind) {
      case ArtifactKind.document:
        return Icons.article_outlined;
      case ArtifactKind.dataSheet:
        return Icons.table_chart_outlined;
      case ArtifactKind.visualDiagram:
        return Icons.schema_outlined;
      case ArtifactKind.studyDeck:
        return Icons.quiz_outlined;
      case ArtifactKind.interactiveWebApp:
        return Icons.widgets_outlined;
      case ArtifactKind.codeSnippet:
        return Icons.code_outlined;
    }
  }

  String _resolveArtifactContent(ProjectArtifact item) {
    final notifier = ref.read(projectProvider.notifier);
    final String? candidatePath = item.sourcePath;
    if (candidatePath != null && candidatePath.isNotEmpty) {
      final String? loaded = notifier.findLoadedFile(candidatePath)?.content;
      if (loaded != null && loaded.isNotEmpty) {
        return loaded;
      }
    }
    final String? byTitle = notifier.findLoadedFile(item.title)?.content;
    if (byTitle != null && byTitle.isNotEmpty) {
      return byTitle;
    }
    return item.previewSnippet;
  }

  void _openInStudio(ProjectArtifact item) {
    final String fullContent = _resolveArtifactContent(item);
    final record = ArtifactRecord.initial(
      id: item.id,
      title: item.title,
      kind: item.kind,
      content: fullContent,
    );
    ref.read(studioProvider.notifier).openArtifact(record, snapPoint: 0.92);
    ref
        .read(desktopLayoutProvider.notifier)
        .selectTab(DesktopWorkbenchTab.studio);
    ref.read(routerProvider.notifier).openStudio();
  }

  void _insertReference(ProjectArtifact item) {
    final String fullContent = _resolveArtifactContent(item);
    ref.read(composerProvider.notifier).addReference(
          TrajectoryRef.artifact(
            artifactId: item.id,
            title: item.title,
            version: item.version,
            content: fullContent,
          ),
        );
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(
        content: Text(
          ArtifactsAndConsoleConstants.insertedReferenceSnackBar(item.title),
        ),
        duration: const Duration(seconds: 2),
      ),
    );
  }
}
