import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import 'datasheet_chart_visualizer.dart';

/// Supported export formats for [`DataSheetControlToolbar`] and [`DataSheetView`].
enum DataSheetExportFormat {
  csv(
    wireValue: 'csv',
    label: StudioAndAttachmentStrings.copyAsCsv,
    icon: Icons.download_outlined,
    copiedMessage: 'CSV copied to clipboard',
  ),
  json(
    wireValue: 'json',
    label: StudioAndAttachmentStrings.copyAsJson,
    icon: Icons.data_object_outlined,
    copiedMessage: 'JSON copied to clipboard',
  ),
  markdown(
    wireValue: 'md',
    label: StudioAndAttachmentStrings.copyMarkdownTable,
    icon: Icons.table_chart_outlined,
    copiedMessage: 'Markdown table copied to clipboard',
  );

  const DataSheetExportFormat({
    required this.wireValue,
    required this.label,
    required this.icon,
    required this.copiedMessage,
  });

  final String wireValue;
  final String label;
  final IconData icon;
  final String copiedMessage;
}

/// Interactive toolbar for switching data sheet view modes, exporting tables, and filtering rows.
class DataSheetControlToolbar extends StatelessWidget {
  final DataSheetViewMode viewMode;
  final int rowCount;
  final int columnCount;
  final TextEditingController filterController;
  final String filterQuery;
  final ValueChanged<DataSheetViewMode> onViewModeChanged;
  final ValueChanged<String> onFilterChanged;
  final VoidCallback onClearFilter;
  final ValueChanged<DataSheetExportFormat> onExportSelected;

  const DataSheetControlToolbar({
    super.key,
    required this.viewMode,
    required this.rowCount,
    required this.columnCount,
    required this.filterController,
    required this.filterQuery,
    required this.onViewModeChanged,
    required this.onFilterChanged,
    required this.onClearFilter,
    required this.onExportSelected,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow = constraints.maxWidth < 360.0;
        final bool isCompact = constraints.maxWidth < 480.0;
        final String dimensionText = isNarrow
            ? '$rowCount×$columnCount'
            : isCompact
                ? '${rowCount}r · ${columnCount}c'
                : '$rowCount rows · $columnCount cols';

        return Container(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall,
            vertical: LayoutConstants.spacingSmall,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerLow,
            border: Border(
              bottom: BorderSide(
                color: theme.colorScheme.outlineVariant.withValues(
                  alpha: ThemeConstants.borderOpacitySubtle,
                ),
              ),
            ),
          ),
          child: Column(
            children: <Widget>[
              Row(
                children: <Widget>[
                  _buildViewModeSelector(),
                  if (!isNarrow) ...<Widget>[
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Expanded(
                      child: Align(
                        alignment: Alignment.centerRight,
                        child: Text(
                          dimensionText,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.labelSmall?.copyWith(
                            color: theme.colorScheme.onSurfaceVariant,
                            fontFeatures: const <FontFeature>[
                              FontFeature.tabularFigures(),
                            ],
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 4.0),
                  ] else ...<Widget>[
                    const Spacer(),
                  ],
                  _buildExportMenu(),
                ],
              ),
              if (viewMode == DataSheetViewMode.table) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                _buildFilterField(),
              ],
            ],
          ),
        );
      },
    );
  }

  Widget _buildViewModeSelector() {
    return SegmentedButton<DataSheetViewMode>(
      showSelectedIcon: false,
      segments: const <ButtonSegment<DataSheetViewMode>>[
        ButtonSegment<DataSheetViewMode>(
          value: DataSheetViewMode.table,
          icon: Icon(Icons.table_rows_outlined, size: 15.0),
          tooltip: StudioAndAttachmentStrings.tableGrid,
        ),
        ButtonSegment<DataSheetViewMode>(
          value: DataSheetViewMode.barChart,
          icon: Icon(Icons.bar_chart_outlined, size: 15.0),
          tooltip: StudioAndAttachmentStrings.barChart,
        ),
        ButtonSegment<DataSheetViewMode>(
          value: DataSheetViewMode.lineChart,
          icon: Icon(Icons.show_chart_outlined, size: 15.0),
          tooltip: StudioAndAttachmentStrings.lineChart,
        ),
        ButtonSegment<DataSheetViewMode>(
          value: DataSheetViewMode.pieChart,
          icon: Icon(Icons.pie_chart_outline, size: 15.0),
          tooltip: StudioAndAttachmentStrings.pieChart,
        ),
      ],
      selected: <DataSheetViewMode>{viewMode},
      onSelectionChanged: (Set<DataSheetViewMode> set) {
        if (set.isNotEmpty) {
          onViewModeChanged(set.first);
        }
      },
      style: const ButtonStyle(
        visualDensity: VisualDensity(
          horizontal: -3.0,
          vertical: -3.0,
        ),
        tapTargetSize: MaterialTapTargetSize.shrinkWrap,
        padding: WidgetStatePropertyAll<EdgeInsets>(
          EdgeInsets.symmetric(horizontal: 5.0, vertical: 2.0),
        ),
      ),
    );
  }

  Widget _buildExportMenu() {
    return PopupMenuButton<DataSheetExportFormat>(
      tooltip: StudioAndAttachmentStrings.exportData,
      icon: Icon(
        Icons.adaptive.more,
        size: LayoutConstants.iconSizeSmall,
      ),
      onSelected: onExportSelected,
      itemBuilder: (BuildContext ctx) => DataSheetExportFormat.values
          .map(
            (DataSheetExportFormat fmt) => PopupMenuItem<DataSheetExportFormat>(
              value: fmt,
              child: Row(
                children: <Widget>[
                  Icon(fmt.icon, size: 16.0),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  Text(fmt.label),
                ],
              ),
            ),
          )
          .toList(growable: false),
    );
  }

  Widget _buildFilterField() {
    return TextField(
      controller: filterController,
      decoration: InputDecoration(
        hintText: StudioAndAttachmentStrings.filterTableRows,
        prefixIcon: const Icon(Icons.search, size: 16.0),
        suffixIcon: filterQuery.isNotEmpty
            ? IconButton(
                icon: const Icon(Icons.clear, size: 16.0),
                onPressed: onClearFilter,
              )
            : null,
        isDense: true,
        contentPadding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
      ),
      onChanged: onFilterChanged,
    );
  }
}
