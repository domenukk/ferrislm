import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/studio_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/notifications/notification_coordinator.dart';
import '../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../core/widgets/separated_selection_scope.dart';
import '../models/artifact.dart';
import '../models/table_data_model.dart';
import 'datasheet_chart_visualizer.dart';
import 'datasheet_control_toolbar.dart';

export 'datasheet_chart_visualizer.dart';
export 'datasheet_control_toolbar.dart';

/// Interactive sortable/filterable table and chart visualizer for `ArtifactKind.dataSheet`.
class DataSheetView extends StatefulWidget {
  final ArtifactRecord artifact;

  const DataSheetView({super.key, required this.artifact});

  @override
  State<DataSheetView> createState() => _DataSheetViewState();
}

class _DataSheetViewState extends State<DataSheetView> {
  static const double _compactColumnSpacing = 12.0;
  static const double _wideColumnSpacing = 28.0;
  static const double _compactHorizontalMargin = 8.0;
  static const double _wideHorizontalMargin = 20.0;
  static const double _emptyIconAlpha = 0.5;
  static const String _emptyDatasetMessage = 'No tabular rows found in dataset';
  static const String _naUpper = 'N/A';
  static const String _naDash = '—';
  static const String _naHyphen = '-';

  late TableDataModel _model;
  DataSheetViewMode _viewMode = DataSheetViewMode.table;
  int? _sortColumnIndex;
  bool _sortAscending = true;
  final TextEditingController _filterController = TextEditingController();
  final ScrollController _horizontalScrollController = ScrollController();
  String _filterQuery = '';

  @override
  void initState() {
    super.initState();
    _loadModel();
  }

  @override
  void didUpdateWidget(covariant DataSheetView oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.artifact.currentContent != widget.artifact.currentContent) {
      _loadModel();
    }
  }

  void _loadModel() {
    _model = TableDataModel.parse(widget.artifact.currentContent);
    _sortColumnIndex = null;
    _sortAscending = true;
  }

  static String _formatHeaderLabel(String raw) {
    if (raw.isEmpty) return raw;
    return raw
        .replaceAll('_ms', ' (ms)')
        .replaceAll('_tok_s', ' (tok/s)')
        .replaceAll('_GB_s', ' (GB/s)')
        .replaceAll('_MB_s', ' (MB/s)')
        .replaceAll('_KB_s', ' (KB/s)')
        .replaceAll('_MB', ' (MB)')
        .replaceAll('_KB', ' (KB)')
        .replaceAll('_GB', ' (GB)')
        .replaceAll('_s', ' (s)')
        .replaceAll('_', ' ');
  }

  static bool _isNumericCell(String cell) {
    final String trimmed = cell.trim();
    if (trimmed.isEmpty) return false;
    final String stripped = trimmed
        .replaceAll(RegExp(r'[%$,\s]'), '')
        .replaceFirst(
          RegExp(r'(?:tok/s|GB/s|MB/s|KB/s|ms|µs|GB|MB|KB|x)$'),
          '',
        )
        .trim();
    return stripped.isNotEmpty && double.tryParse(stripped) != null;
  }

  static List<bool> _detectNumericColumns(TableDataModel model) {
    final int colCount = model.columns.length;
    return List<bool>.generate(colCount, (int colIdx) {
      bool sawNumeric = false;
      for (final List<String> row in model.rows) {
        if (colIdx >= row.length) continue;
        final String cell = row[colIdx].trim();
        if (cell.isEmpty ||
            cell == _naDash ||
            cell == _naHyphen ||
            cell.toUpperCase() == _naUpper) {
          continue;
        }
        if (!_isNumericCell(cell)) {
          return false;
        }
        sawNumeric = true;
      }
      return sawNumeric;
    }, growable: false);
  }

  @override
  void dispose() {
    _filterController.dispose();
    _horizontalScrollController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final TableDataModel displayModel =
        _filterQuery.isEmpty ? _model : _model.filter(_filterQuery);

    return Material(
      color: theme.colorScheme.surface,
      child: Column(
        children: <Widget>[
          DataSheetControlToolbar(
            viewMode: _viewMode,
            rowCount: displayModel.rowCount,
            columnCount: displayModel.columnCount,
            filterController: _filterController,
            filterQuery: _filterQuery,
            onViewModeChanged: (DataSheetViewMode mode) =>
                setState(() => _viewMode = mode),
            onFilterChanged: (String val) => setState(() => _filterQuery = val),
            onClearFilter: () {
              _filterController.clear();
              setState(() => _filterQuery = '');
            },
            onExportSelected: (DataSheetExportFormat action) =>
                _exportData(action, displayModel),
          ),
          Expanded(
            child: displayModel.isEmpty
                ? _buildEmptyState(theme)
                : _buildActiveView(theme, displayModel),
          ),
        ],
      ),
    );
  }

  Widget _buildActiveView(ThemeData theme, TableDataModel model) {
    if (_viewMode == DataSheetViewMode.table) {
      return _buildTableGrid(theme, model);
    }
    return DataSheetChartVisualizer(
      model: model,
      mode: _viewMode,
    );
  }

  Widget _buildTableGrid(ThemeData theme, TableDataModel model) {
    final List<bool> numericColumns = _detectNumericColumns(model);
    final ScrollbarThemeData mutedScrollbarTheme = ScrollbarThemeData(
      thumbColor: WidgetStatePropertyAll<Color>(
        theme.colorScheme.onSurfaceVariant.withValues(
          alpha: StudioConstants.mutedScrollbarThumbAlpha,
        ),
      ),
      trackColor: const WidgetStatePropertyAll<Color>(Colors.transparent),
      trackBorderColor: const WidgetStatePropertyAll<Color>(Colors.transparent),
      thickness: const WidgetStatePropertyAll<double>(
        StudioConstants.mutedScrollbarThickness,
      ),
      radius: const Radius.circular(LayoutConstants.radiusPill),
    );

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
                LayoutConstants.phoneBreakpoint ||
            MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
        return FlmCommentableSelectionArea(
          sourceLabel: widget.artifact.title,
          fullSourceText: widget.artifact.currentContent,
          isWorkspaceFile: widget.artifact.title.contains('/') ||
              widget.artifact.title.contains('.'),
          child: ScrollbarTheme(
            data: mutedScrollbarTheme,
            child: SingleChildScrollView(
              scrollDirection: Axis.vertical,
              child: Scrollbar(
                controller: _horizontalScrollController,
                thumbVisibility: true,
                child: SingleChildScrollView(
                  controller: _horizontalScrollController,
                  scrollDirection: Axis.horizontal,
                  child: ConstrainedBox(
                    constraints: BoxConstraints(minWidth: constraints.maxWidth),
                    child: SeparatedSelectionScope(
                      isTabularGrid: true,
                      child: DataTable(
                        columnSpacing: isCompact
                            ? _compactColumnSpacing
                            : _wideColumnSpacing,
                        horizontalMargin: isCompact
                            ? _compactHorizontalMargin
                            : _wideHorizontalMargin,
                        sortColumnIndex: _sortColumnIndex,
                        sortAscending: _sortAscending,
                        headingRowColor: WidgetStateProperty.all(
                          theme.colorScheme.surfaceContainerHighest,
                        ),
                        columns: List<DataColumn>.generate(
                          model.columns.length,
                          (int colIdx) {
                            final String col = model.columns[colIdx];
                            final bool isNumCol = numericColumns[colIdx];
                            return DataColumn(
                              numeric: isNumCol,
                              label: Text(
                                _formatHeaderLabel(col),
                                textAlign:
                                    isNumCol ? TextAlign.right : TextAlign.left,
                                style: const TextStyle(
                                  fontWeight: FontWeight.bold,
                                  fontFeatures: <FontFeature>[
                                    FontFeature.tabularFigures(),
                                  ],
                                ),
                              ),
                              onSort: (int idx, bool ascending) {
                                setState(() {
                                  _sortColumnIndex = idx;
                                  _sortAscending = ascending;
                                  _model = _model.sortByColumn(
                                    idx,
                                    ascending: ascending,
                                  );
                                });
                              },
                            );
                          },
                          growable: false,
                        ),
                        rows: model.rows.map((List<String> row) {
                          return DataRow(
                            cells: List<DataCell>.generate(
                              model.columns.length,
                              (int colIdx) {
                                final String cell =
                                    colIdx < row.length ? row[colIdx] : '';
                                final bool isNumeric = numericColumns[colIdx] ||
                                    _isNumericCell(cell);
                                return DataCell(
                                  Text(
                                    cell,
                                    textAlign: isNumeric
                                        ? TextAlign.right
                                        : TextAlign.left,
                                    style: isNumeric
                                        ? const TextStyle(
                                            fontFamily: ThemeConstants
                                                .monospaceFontFamily,
                                            fontFamilyFallback: ThemeConstants
                                                .monospaceFontFallback,
                                            fontFeatures: <FontFeature>[
                                              FontFeature.tabularFigures(),
                                            ],
                                          )
                                        : null,
                                  ),
                                );
                              },
                              growable: false,
                            ),
                          );
                        }).toList(growable: false),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
      },
    );
  }

  Widget _buildEmptyState(ThemeData theme) {
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.table_chart_outlined,
            size: LayoutConstants.iconSizeXLarge,
            color: theme.colorScheme.onSurfaceVariant.withValues(
              alpha: _emptyIconAlpha,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingMedium),
          Text(
            _emptyDatasetMessage,
            style: theme.textTheme.bodyMedium?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }

  void _exportData(DataSheetExportFormat format, TableDataModel model) {
    final String text = switch (format) {
      DataSheetExportFormat.csv => model.toCsv(),
      DataSheetExportFormat.json => model.toJsonString(),
      DataSheetExportFormat.markdown => model.toMarkdownTable(),
    };

    unawaited(Clipboard.setData(ClipboardData(text: text)));
    NotificationCoordinator.notifyFromSnackBar(
      context,
      SnackBar(content: Text(format.copiedMessage)),
    );
  }
}
