import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../rust/api/dto.dart';
import 'hub_model_card.dart';
import 'onboarding_svg_icons.dart';

/// Strongly-typed task & capability filter chip for Hugging Face Hub discovery (`L165.F.1`).
enum HubTaskModalityFilter {
  all(
    id: 'all',
    label: 'All Tasks',
    shortLabel: 'All',
    glyph: OnboardingSvgGlyph.huggingFaceHub,
  ),
  vision(
    id: 'vision',
    label: 'Vision',
    shortLabel: 'Vision',
    glyph: OnboardingSvgGlyph.visionEye,
  ),
  audio(
    id: 'audio',
    label: 'Audio',
    shortLabel: 'Audio',
    glyph: OnboardingSvgGlyph.audioWave,
  ),
  thinking(
    id: 'thinking',
    label: 'Reasoning',
    shortLabel: 'Think',
    glyph: OnboardingSvgGlyph.reasoningSpark,
  ),
  tools(
    id: 'tools',
    label: 'Tools',
    shortLabel: 'Tools',
    glyph: OnboardingSvgGlyph.compass,
  ),
  moe(
    id: 'moe',
    label: 'MoE',
    shortLabel: 'MoE',
    glyph: OnboardingSvgGlyph.moeRouter,
  ),
  baseOnly(
    id: 'base',
    label: 'Base Only',
    shortLabel: 'Base',
    glyph: OnboardingSvgGlyph.memoryChip,
  );

  const HubTaskModalityFilter({
    required this.id,
    required this.label,
    required this.shortLabel,
    required this.glyph,
  });

  final String id;
  final String label;
  final String shortLabel;
  final OnboardingSvgGlyph glyph;

  static final RegExp _kInstructWordPattern = RegExp(
    r'(?:^|[/\-_\s.])(instruct|it|chat)(?=$|[/\-_\s.])',
    caseSensitive: false,
  );
  static final RegExp _kBaseSuffixPattern = RegExp(
    r'(?:^|[/\-_\s.])base(?=$|[/\-_\s.])',
    caseSensitive: false,
  );

  /// Returns `true` when [item] matches this task/modality filter.
  bool matches(HubModelSummaryDto item) {
    if (this == HubTaskModalityFilter.all) return true;
    final List<HubModelCapabilityBadge> badges =
        HubModelCapabilityBadge.resolveForHubModel(item);
    switch (this) {
      case HubTaskModalityFilter.all:
        return true;
      case HubTaskModalityFilter.vision:
        return badges.contains(HubModelCapabilityBadge.visionMultimodal);
      case HubTaskModalityFilter.audio:
        return badges.contains(HubModelCapabilityBadge.audio);
      case HubTaskModalityFilter.thinking:
        return badges.contains(HubModelCapabilityBadge.thinkingReasoning);
      case HubTaskModalityFilter.tools:
        return badges.contains(HubModelCapabilityBadge.toolCalling);
      case HubTaskModalityFilter.moe:
        return badges.contains(HubModelCapabilityBadge.moe);
      case HubTaskModalityFilter.baseOnly:
        final String nameCorpus = '${item.repoId} ${item.modelName}';
        final bool hasBase = _kBaseSuffixPattern.hasMatch(nameCorpus) ||
            item.tags.any((String t) => t.trim().toLowerCase() == 'base');
        final bool hasInstruct = _kInstructWordPattern.hasMatch(nameCorpus) ||
            item.tags.any(
              (String t) => _kInstructWordPattern.hasMatch(t.trim()),
            );
        return hasBase && !hasInstruct;
    }
  }
}

/// Top search field and category/sort filter chips for [HubExplorerPanel] (`L98.D.1`).
class HubExplorerFilterBar extends StatelessWidget {
  static const String _kCompactSearchHint = 'Search models or owner/repo...';
  static const String _kWideSearchHint =
      'Search Hugging Face Hub (edge0-35b, qwen, gemma, inkling) or owner/repo...';

  const HubExplorerFilterBar({
    required this.searchController,
    required this.selectedBucket,
    required this.selectedSort,
    required this.compatibleOnly,
    required this.buckets,
    required this.onSearchChanged,
    required this.onSearchSubmitted,
    required this.onClearSearch,
    required this.onBucketSelected,
    required this.onSortSelected,
    required this.onCompatibleOnlyChanged,
    this.selectedTaskFilter = HubTaskModalityFilter.all,
    this.onTaskFilterSelected,
    this.compact = false,
    super.key,
  });

  final TextEditingController searchController;
  final ModelSizeBucketDto selectedBucket;
  final HubSortOrderDto selectedSort;
  final HubTaskModalityFilter selectedTaskFilter;
  final bool compatibleOnly;
  final List<ModelSizeBucketDescriptorDto> buckets;
  final ValueChanged<String> onSearchChanged;
  final ValueChanged<String> onSearchSubmitted;
  final VoidCallback onClearSearch;
  final ValueChanged<ModelSizeBucketDto> onBucketSelected;
  final ValueChanged<HubSortOrderDto> onSortSelected;
  final ValueChanged<HubTaskModalityFilter>? onTaskFilterSelected;
  final ValueChanged<bool> onCompatibleOnlyChanged;
  final bool compact;

  static const double _pillVerticalPad = 6.0;
  static const double _pillHorizontalPad = 10.0;
  static const double _toolbarGlyphSize = 14.0;
  static const String _sizeMenuPrefix = 'Size';

  static OnboardingSvgGlyph _glyphForSort(HubSortOrderDto order) =>
      switch (order) {
        HubSortOrderDto.optimal => OnboardingSvgGlyph.recommendedStar,
        HubSortOrderDto.trending => OnboardingSvgGlyph.bolt,
        HubSortOrderDto.createdAt => OnboardingSvgGlyph.clockHistory,
        HubSortOrderDto.lastModified => OnboardingSvgGlyph.editPen,
        HubSortOrderDto.downloads => OnboardingSvgGlyph.download,
        HubSortOrderDto.likes => OnboardingSvgGlyph.heart,
        HubSortOrderDto.sizeAsc => OnboardingSvgGlyph.sortAsc,
        HubSortOrderDto.sizeDesc => OnboardingSvgGlyph.sortDesc,
      };

  Widget _buildToolbarPill(
    ThemeData theme, {
    required OnboardingSvgGlyph glyph,
    required String label,
    required bool isActive,
    bool showChevron = true,
  }) {
    final Color fg = isActive
        ? theme.colorScheme.primary
        : theme.colorScheme.onSurfaceVariant;
    final Color bg = isActive
        ? ThemeConstants.primarySeedColor.withValues(alpha: 0.16)
        : theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.72);
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: _pillHorizontalPad,
        vertical: _pillVerticalPad,
      ),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: glyph,
            size: _toolbarGlyphSize,
            color: fg,
            isHighlighted: isActive,
          ),
          const SizedBox(width: 5.0),
          Text(
            label,
            style: theme.textTheme.labelMedium?.copyWith(
              color: fg,
              fontWeight: isActive ? FontWeight.w600 : FontWeight.w500,
            ),
          ),
          if (showChevron) ...<Widget>[
            const SizedBox(width: 3.0),
            OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.chevronDown,
              size: 12.0,
              color: fg,
            ),
          ],
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isPhone = compact ||
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    const List<HubSortOrderDto> orderedSorts = <HubSortOrderDto>[
      HubSortOrderDto.optimal,
      HubSortOrderDto.trending,
      HubSortOrderDto.createdAt,
      HubSortOrderDto.lastModified,
      HubSortOrderDto.downloads,
      HubSortOrderDto.likes,
      HubSortOrderDto.sizeAsc,
      HubSortOrderDto.sizeDesc,
    ];
    final ModelSizeBucketDescriptorDto? activeBucketDesc = buckets
        .where((ModelSizeBucketDescriptorDto d) => d.bucket == selectedBucket)
        .firstOrNull;
    final bool hasCustomSize = selectedBucket != ModelSizeBucketDto.all;
    final String sizePillLabel = hasCustomSize
        ? (activeBucketDesc?.shortLabel ?? _sizeMenuPrefix)
        : _sizeMenuPrefix;

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        TextField(
          key: const Key('hub_explorer_search_field'),
          controller: searchController,
          decoration: InputDecoration(
            prefixIcon: Padding(
              padding: const EdgeInsets.all(11.0),
              child: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.searchLens,
                fallbackIcon: Icons.search_rounded,
                size: 16.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            prefixIconConstraints: compact
                ? const BoxConstraints(minWidth: 34.0, minHeight: 30.0)
                : null,
            contentPadding: compact
                ? const EdgeInsets.symmetric(horizontal: 10.0, vertical: 7.0)
                : null,
            hintText: isPhone ? _kCompactSearchHint : _kWideSearchHint,
            hintStyle: isPhone
                ? theme.textTheme.bodySmall?.copyWith(
                    fontSize: 12.0,
                    color: theme.colorScheme.onSurfaceVariant,
                  )
                : null,
            suffixIcon: searchController.text.isNotEmpty
                ? IconButton(
                    key: const Key('hub_explorer_search_clear'),
                    tooltip: 'Clear search',
                    icon: OnboardingSvgIcon(
                      glyph: OnboardingSvgGlyph.cancel,
                      fallbackIcon: Icons.clear_rounded,
                      size: 16.0,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    onPressed: onClearSearch,
                  )
                : null,
            filled: true,
            fillColor:
                theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.65),
            border: OutlineInputBorder(
              borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
              borderSide: BorderSide.none,
            ),
            isDense: true,
          ),
          onChanged: onSearchChanged,
          onSubmitted: onSearchSubmitted,
        ),
        SizedBox(height: compact ? 6.0 : LayoutConstants.spacingSmall),
        SingleChildScrollView(
          scrollDirection: Axis.horizontal,
          child: Row(
            children: <Widget>[
              PopupMenuButton<HubSortOrderDto>(
                key: const Key('hub_sort_menu'),
                tooltip: 'Sort Hugging Face models',
                onSelected: onSortSelected,
                itemBuilder: (BuildContext _) => orderedSorts
                    .map(
                      (HubSortOrderDto order) => PopupMenuItem<HubSortOrderDto>(
                        key: Key('hub_sort_${order.name}'),
                        value: order,
                        child: Row(
                          children: <Widget>[
                            OnboardingSvgIcon(
                              glyph: _glyphForSort(order),
                              size: 15.0,
                              color: selectedSort == order
                                  ? theme.colorScheme.primary
                                  : theme.colorScheme.onSurfaceVariant,
                              isHighlighted: selectedSort == order,
                            ),
                            const SizedBox(width: 10.0),
                            Text(
                              order.displayLabel,
                              style: TextStyle(
                                fontWeight: selectedSort == order
                                    ? FontWeight.w600
                                    : FontWeight.normal,
                              ),
                            ),
                          ],
                        ),
                      ),
                    )
                    .toList(growable: false),
                child: _buildToolbarPill(
                  theme,
                  glyph: _glyphForSort(selectedSort),
                  label: selectedSort.displayLabel,
                  isActive: selectedSort != HubSortOrderDto.optimal,
                ),
              ),
              if (buckets.isNotEmpty) ...<Widget>[
                const SizedBox(width: 6.0),
                PopupMenuButton<ModelSizeBucketDto>(
                  key: const Key('hub_size_menu'),
                  tooltip: 'Filter by model size',
                  onSelected: onBucketSelected,
                  itemBuilder: (BuildContext _) => buckets
                      .map(
                        (ModelSizeBucketDescriptorDto descriptor) =>
                            PopupMenuItem<ModelSizeBucketDto>(
                          key: Key('hub_size_bucket_${descriptor.id}'),
                          value: descriptor.bucket,
                          child: Row(
                            children: <Widget>[
                              OnboardingSvgIcon(
                                glyph: OnboardingSvgGlyph.memoryChip,
                                size: 15.0,
                                color: selectedBucket == descriptor.bucket
                                    ? theme.colorScheme.primary
                                    : theme.colorScheme.onSurfaceVariant,
                                isHighlighted:
                                    selectedBucket == descriptor.bucket,
                              ),
                              const SizedBox(width: 10.0),
                              Text(
                                descriptor.label,
                                style: TextStyle(
                                  fontWeight:
                                      selectedBucket == descriptor.bucket
                                          ? FontWeight.w600
                                          : FontWeight.normal,
                                ),
                              ),
                            ],
                          ),
                        ),
                      )
                      .toList(growable: false),
                  child: _buildToolbarPill(
                    theme,
                    glyph: OnboardingSvgGlyph.memoryChip,
                    label: sizePillLabel,
                    isActive: hasCustomSize,
                  ),
                ),
              ],
              const SizedBox(width: 6.0),
              Semantics(
                button: true,
                toggled: compatibleOnly,
                selected: compatibleOnly,
                label: 'Compatible models only',
                child: InkWell(
                  key: const Key('hub_filter_compatible_only'),
                  borderRadius:
                      BorderRadius.circular(LayoutConstants.radiusPill),
                  onTap: () => onCompatibleOnlyChanged(!compatibleOnly),
                  child: _buildToolbarPill(
                    theme,
                    glyph: OnboardingSvgGlyph.readyCheck,
                    label: 'Compatible',
                    isActive: compatibleOnly,
                    showChevron: false,
                  ),
                ),
              ),
              if (onTaskFilterSelected != null) ...<Widget>[
                Container(
                  width: 1.0,
                  height: 18.0,
                  margin: const EdgeInsets.symmetric(horizontal: 8.0),
                  color:
                      theme.colorScheme.outlineVariant.withValues(alpha: 0.35),
                ),
                ...HubTaskModalityFilter.values
                    .map((HubTaskModalityFilter filter) {
                  final bool isSelected = selectedTaskFilter == filter;
                  final Color fg = isSelected
                      ? theme.colorScheme.primary
                      : theme.colorScheme.onSurfaceVariant;
                  return Padding(
                    padding: const EdgeInsets.only(right: 4.0),
                    child: Semantics(
                      button: true,
                      selected: isSelected,
                      label: filter.label,
                      child: InkWell(
                        key: Key('hub_task_filter_${filter.id}'),
                        borderRadius:
                            BorderRadius.circular(LayoutConstants.radiusPill),
                        onTap: () => onTaskFilterSelected!(filter),
                        child: Container(
                          padding: const EdgeInsets.symmetric(
                            horizontal: _pillHorizontalPad,
                            vertical: _pillVerticalPad,
                          ),
                          decoration: BoxDecoration(
                            color: isSelected
                                ? theme.colorScheme.primary
                                    .withValues(alpha: 0.16)
                                : Colors.transparent,
                            borderRadius: BorderRadius.circular(
                              LayoutConstants.radiusPill,
                            ),
                          ),
                          child: Row(
                            mainAxisSize: MainAxisSize.min,
                            children: <Widget>[
                              OnboardingSvgIcon(
                                glyph: filter.glyph,
                                size: _toolbarGlyphSize,
                                color: fg,
                                isHighlighted: isSelected,
                              ),
                              const SizedBox(width: 5.0),
                              Text(
                                isPhone ? filter.shortLabel : filter.label,
                                style: theme.textTheme.labelMedium?.copyWith(
                                  color: fg,
                                  fontWeight: isSelected
                                      ? FontWeight.w600
                                      : FontWeight.w500,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  );
                }),
              ],
            ],
          ),
        ),
      ],
    );
  }
}
