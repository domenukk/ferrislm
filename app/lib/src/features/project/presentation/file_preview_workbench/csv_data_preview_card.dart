import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/rich_media_and_data_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/notifications/notification_coordinator.dart';
import '../../../../core/widgets/flm_commentable_selection_area.dart';
import '../../../../core/widgets/separated_selection_scope.dart';

/// Rich table preview for CSV and TSV tabular data files.
class FlmCsvDataPreviewCard extends StatefulWidget {
  final String csvText;
  final String? filePath;

  const FlmCsvDataPreviewCard({
    super.key,
    required this.csvText,
    this.filePath,
  });

  @override
  State<FlmCsvDataPreviewCard> createState() => _FlmCsvDataPreviewCardState();
}

class _FlmCsvDataPreviewCardState extends State<FlmCsvDataPreviewCard> {
  late ({
    bool isEmpty,
    String delimiter,
    List<String> headers,
    List<List<String>> rows,
  }) _cachedCsv;

  @override
  void initState() {
    super.initState();
    _cachedCsv = _parseCsv(widget.csvText);
  }

  @override
  void didUpdateWidget(covariant FlmCsvDataPreviewCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.csvText != widget.csvText) {
      _cachedCsv = _parseCsv(widget.csvText);
    }
  }

  static ({
    bool isEmpty,
    String delimiter,
    List<String> headers,
    List<List<String>> rows,
  }) _parseCsv(String csvText) {
    final List<String> lines = csvText
        .trim()
        .split('\n')
        .where((String l) => l.trim().isNotEmpty)
        .toList(growable: false);
    if (lines.isEmpty) {
      return (
        isEmpty: true,
        delimiter: ',',
        headers: const <String>[],
        rows: const <List<String>>[],
      );
    }
    final String firstLine = lines.first;
    final String delimiter = firstLine.contains('\t') &&
            firstLine.split('\t').length > firstLine.split(',').length
        ? '\t'
        : ',';
    final List<String> headers = firstLine.split(delimiter);
    final List<List<String>> rows = lines
        .skip(1)
        .map((String l) => l.split(delimiter))
        .toList(growable: false);
    return (
      isEmpty: false,
      delimiter: delimiter,
      headers: headers,
      rows: rows,
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    if (_cachedCsv.isEmpty) {
      return Center(
        key: RichMediaAndDataConstants.csvEmptyNoticeKey,
        child: Text(
          RichMediaAndDataConstants.emptyCsvMessage,
          style: theme.textTheme.bodyMedium,
        ),
      );
    }

    final String delimiter = _cachedCsv.delimiter;
    final List<String> headers = _cachedCsv.headers;
    final List<List<String>> rows = _cachedCsv.rows;

    return SingleChildScrollView(
      key: RichMediaAndDataConstants.csvDataCardKey,
      child: Container(
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerHighest.withValues(
            alpha: RichMediaAndDataConstants.csvSurfaceAlpha,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          border: Border.all(
            color: theme.colorScheme.outlineVariant.withValues(
              alpha: RichMediaAndDataConstants.containerBorderAlpha,
            ),
          ),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildSummaryBadge(
              theme,
              rowCount: rows.length,
              columnCount: headers.length,
              delimiter: delimiter,
            ),
            FlmCommentableSelectionArea(
              sourceLabel:
                  widget.filePath ?? SelectionCommentConstants.defaultCsvLabel,
              fullSourceText: widget.csvText,
              isWorkspaceFile: widget.filePath != null,
              child: SingleChildScrollView(
                key: RichMediaAndDataConstants.csvDataTableKey,
                scrollDirection: Axis.horizontal,
                child: SeparatedSelectionScope(
                  isTabularGrid: true,
                  child: _buildDataTable(theme, headers: headers, rows: rows),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSummaryBadge(
    ThemeData theme, {
    required int rowCount,
    required int columnCount,
    required String delimiter,
  }) {
    return Container(
      key: RichMediaAndDataConstants.csvRowCountBadgeKey,
      margin: const EdgeInsets.only(bottom: 6.0),
      padding: const EdgeInsets.symmetric(horizontal: 8.0, vertical: 4.0),
      decoration: BoxDecoration(
        color: theme.colorScheme.surface.withValues(
          alpha: RichMediaAndDataConstants.footerBgAlpha,
        ),
        borderRadius: BorderRadius.circular(4.0),
      ),
      child: Row(
        children: <Widget>[
          const Icon(
            Icons.table_chart_outlined,
            size: 13.0,
            color: ThemeConstants.rustAccentGlow,
          ),
          const SizedBox(width: 6.0),
          Text(
            RichMediaAndDataConstants.rowSummary(rowCount, columnCount),
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: RichMediaAndDataConstants.statusFontSize,
              fontWeight: FontWeight.w600,
            ),
          ),
          const Spacer(),
          Text(
            delimiter == '\t' ? 'TSV' : 'CSV',
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontSize: RichMediaAndDataConstants.statusFontSize,
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(width: 6.0),
          InkWell(
            key: const Key('csv_preview_copy_button'),
            borderRadius: BorderRadius.circular(4.0),
            onTap: () async {
              await Clipboard.setData(ClipboardData(text: widget.csvText));
              if (mounted) {
                NotificationCoordinator.notifyFromSnackBar(
                  context,
                  const SnackBar(
                    content:
                        Text(SelectionCommentConstants.copiedTableDataNotice),
                    duration: SelectionCommentConstants.copyNoticeDuration,
                  ),
                );
              }
            },
            child: Padding(
              padding:
                  const EdgeInsets.symmetric(horizontal: 4.0, vertical: 2.0),
              child: Icon(
                Icons.copy_outlined,
                size: 13.0,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildDataTable(
    ThemeData theme, {
    required List<String> headers,
    required List<List<String>> rows,
  }) {
    return DataTable(
      columnSpacing: RichMediaAndDataConstants.csvColumnSpacing,
      horizontalMargin: RichMediaAndDataConstants.csvHorizontalMargin,
      headingRowHeight: RichMediaAndDataConstants.csvHeadingRowHeight,
      dataRowMinHeight: RichMediaAndDataConstants.csvDataRowMinHeight,
      dataRowMaxHeight: RichMediaAndDataConstants.csvDataRowMaxHeight,
      columns: headers
          .map(
            (String h) => DataColumn(
              label: Text(
                h.trim(),
                style: theme.textTheme.labelMedium?.copyWith(
                  fontWeight: FontWeight.bold,
                  fontSize: RichMediaAndDataConstants.csvHeaderFontSize,
                  color: ThemeConstants.rustAccentGlow,
                ),
              ),
            ),
          )
          .toList(),
      rows: rows
          .map(
            (List<String> r) => DataRow(
              cells: List<DataCell>.generate(
                headers.length,
                (int index) => DataCell(
                  Text(
                    index < r.length ? r[index].trim() : '',
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontSize: RichMediaAndDataConstants.csvCellFontSize,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                    ),
                  ),
                ),
              ),
            ),
          )
          .toList(),
    );
  }
}
