import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/storage_analyzer_workbench_constants.dart';
import '../../../core/widgets/ui_search_bar.dart';
import '../models/storage_analyzer_models.dart';

/// Search, sort, and quick-filter control bar for Storage Analyzer Workbench.
class StorageAnalyzerFilterBar extends StatelessWidget {
  final String searchQuery;
  final ValueChanged<String> onQueryChanged;
  final int matchCount;
  final int totalCount;
  final StorageAnalyzerSortField sortField;
  final ValueChanged<StorageAnalyzerSortField> onSortFieldChanged;
  final StorageAnalyzerQuickFilter quickFilter;
  final ValueChanged<StorageAnalyzerQuickFilter> onQuickFilterChanged;

  const StorageAnalyzerFilterBar({
    super.key,
    required this.searchQuery,
    required this.onQueryChanged,
    required this.matchCount,
    required this.totalCount,
    required this.sortField,
    required this.onSortFieldChanged,
    required this.quickFilter,
    required this.onQuickFilterChanged,
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: 4.0,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildSearchAndSortRow(),
          const SizedBox(height: 4.0),
          _buildQuickFiltersRow(),
        ],
      ),
    );
  }

  Widget _buildSearchAndSortRow() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow =
            constraints.maxWidth < LayoutConstants.phoneBreakpoint;
        return Row(
          children: <Widget>[
            Expanded(
              child: UiSearchBar(
                searchFieldKey: const Key(
                  StorageAnalyzerWorkbenchConstants.searchFieldKey,
                ),
                hintText: isNarrow
                    ? StorageAnalyzerConstants.searchHintCompact
                    : StorageAnalyzerConstants.searchHint,
                query: searchQuery,
                onQueryChanged: onQueryChanged,
                matchCount: matchCount,
                totalCount: totalCount,
                dense: true,
              ),
            ),
            const SizedBox(width: 8.0),
            DropdownButtonHideUnderline(
              child: DropdownButton<StorageAnalyzerSortField>(
                key: const Key(
                  StorageAnalyzerWorkbenchConstants.sortDropdownKey,
                ),
                value: sortField,
                isDense: true,
                selectedItemBuilder: isNarrow
                    ? (BuildContext context) => StorageAnalyzerSortField.values
                        .map(
                          (StorageAnalyzerSortField field) => Center(
                            child: Icon(
                              field.icon,
                              size: StorageAnalyzerWorkbenchConstants
                                  .sortIconSize,
                            ),
                          ),
                        )
                        .toList(growable: false)
                    : null,
                items: StorageAnalyzerSortField.values
                    .map(
                      (StorageAnalyzerSortField field) =>
                          DropdownMenuItem<StorageAnalyzerSortField>(
                        value: field,
                        child: Row(
                          mainAxisSize: MainAxisSize.min,
                          children: <Widget>[
                            Icon(
                              field.icon,
                              size: StorageAnalyzerWorkbenchConstants
                                  .sortIconSize,
                            ),
                            const SizedBox(width: 6.0),
                            Text(
                              field.label,
                              style: const TextStyle(
                                fontSize: StorageAnalyzerWorkbenchConstants
                                    .sortDropdownFontSize,
                              ),
                            ),
                          ],
                        ),
                      ),
                    )
                    .toList(),
                onChanged: (StorageAnalyzerSortField? next) {
                  if (next != null) {
                    onSortFieldChanged(next);
                  }
                },
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _buildQuickFiltersRow() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints quickConstraints) {
        final bool isNarrow =
            quickConstraints.maxWidth < LayoutConstants.phoneBreakpoint;
        final bool isCompact = quickConstraints.maxWidth <
            StorageAnalyzerWorkbenchConstants.lowHeightThreshold;
        final List<Widget> chips = <Widget>[
          for (final StorageAnalyzerQuickFilter preset
              in StorageAnalyzerQuickFilter.values)
            FilterChip(
              key: Key(
                StorageAnalyzerWorkbenchConstants.quickFilterChipKey(
                  preset.name,
                ),
              ),
              selected: quickFilter == preset,
              label: Text(
                isNarrow ? preset.compactLabel : preset.label,
                style: const TextStyle(
                  fontSize:
                      StorageAnalyzerWorkbenchConstants.quickFilterFontSize,
                ),
              ),
              visualDensity: VisualDensity.compact,
              materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
              onSelected: (_) => onQuickFilterChanged(preset),
            ),
        ];
        if (isCompact) {
          return SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: Row(
              children: <Widget>[
                for (int i = 0; i < chips.length; i++) ...<Widget>[
                  if (i > 0) const SizedBox(width: LayoutConstants.spacingFine),
                  chips[i],
                ],
              ],
            ),
          );
        }
        return Wrap(
          spacing: LayoutConstants.spacingFine,
          runSpacing: isNarrow
              ? LayoutConstants.spacingTiny
              : LayoutConstants.spacingFine,
          children: chips,
        );
      },
    );
  }
}
