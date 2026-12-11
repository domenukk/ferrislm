import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../constants/layout_constants.dart';
import '../constants/string_constants.dart';
import '../constants/theme_constants.dart';
import '../notifications/notification_coordinator.dart';
import 'flm_markdown_ast.dart';

/// Horizontally scrollable GFM table widget with cell alignment, rich inlines,
/// and one-click "Copy Table" action.
class FlmMarkdownTableView extends StatelessWidget {
  final List<TextAlign> alignments;
  final List<List<FlmMdInline>> headers;
  final List<List<List<FlmMdInline>>> rows;
  final List<InlineSpan> Function(ThemeData theme, List<FlmMdInline> inlines)
      inlineSpanBuilder;

  const FlmMarkdownTableView({
    super.key,
    required this.alignments,
    required this.headers,
    required this.rows,
    required this.inlineSpanBuilder,
  });

  TextAlign _alignForCol(int col) {
    if (col >= alignments.length) {
      return TextAlign.left;
    }
    return alignments[col];
  }

  String _toMarkdownSource() {
    final StringBuffer buf = StringBuffer();
    final int colCount = headers.isNotEmpty
        ? headers.length
        : (rows.isNotEmpty ? rows.first.length : 0);
    if (colCount == 0) return '';

    if (headers.isNotEmpty) {
      buf.write('| ');
      for (int c = 0; c < colCount; c++) {
        final List<FlmMdInline> cell =
            c < headers.length ? headers[c] : const <FlmMdInline>[];
        buf.write(_inlinesToPlainText(cell));
        buf.write(' | ');
      }
      buf.writeln();

      buf.write('| ');
      for (int c = 0; c < colCount; c++) {
        final TextAlign align = _alignForCol(c);
        switch (align) {
          case TextAlign.center:
            buf.write(':---: | ');
          case TextAlign.right:
            buf.write('---: | ');
          default:
            buf.write(':--- | ');
        }
      }
      buf.writeln();
    }

    for (final List<List<FlmMdInline>> row in rows) {
      buf.write('| ');
      for (int c = 0; c < colCount; c++) {
        final List<FlmMdInline> cell =
            c < row.length ? row[c] : const <FlmMdInline>[];
        buf.write(_inlinesToPlainText(cell));
        buf.write(' | ');
      }
      buf.writeln();
    }

    return buf.toString().trim();
  }

  static String _inlinesToPlainText(List<FlmMdInline> inlines) {
    final StringBuffer buf = StringBuffer();
    for (final FlmMdInline inline in inlines) {
      switch (inline) {
        case FlmMdTextInline(:final String text):
          buf.write(text);
        case FlmMdCodeInline(:final String code):
          buf.write('`$code`');
        case FlmMdStrongInline(:final List<FlmMdInline> children):
          buf.write('**${_inlinesToPlainText(children)}**');
        case FlmMdEmphasisInline(:final List<FlmMdInline> children):
          buf.write('*${_inlinesToPlainText(children)}*');
        case FlmMdStrikethroughInline(:final List<FlmMdInline> children):
          buf.write('~~${_inlinesToPlainText(children)}~~');
        case FlmMdLinkInline(
            :final List<FlmMdInline> children,
            :final String url
          ):
          buf.write('[${_inlinesToPlainText(children)}]($url)');
        case FlmMdImageInline(:final String alt, :final String url):
          buf.write('![$alt]($url)');
        case FlmMdTaskMarkerInline(:final bool checked):
          buf.write(checked ? '[x] ' : '[ ] ');
        case FlmMdSoftBreakInline():
          buf.write(' ');
        case FlmMdHardBreakInline():
          buf.write(' ');
        case FlmMdMathInline(:final String latex):
          buf.write('\$$latex\$');
      }
    }
    return buf.toString().trim();
  }

  Map<int, TableColumnWidth> _compactColumnWidths(int colCount) {
    final Map<int, TableColumnWidth> widths = <int, TableColumnWidth>{};
    for (int col = 0; col < colCount; col++) {
      int maxBodyPlainLen = 0;
      for (final List<List<FlmMdInline>> row in rows) {
        if (col < row.length) {
          final String plain = _inlinesToPlainText(row[col]);
          if (plain.length > maxBodyPlainLen) {
            maxBodyPlainLen = plain.length;
          }
        }
      }
      final String headerPlain =
          col < headers.length ? _inlinesToPlainText(headers[col]) : '';

      if (col == colCount - 1 && maxBodyPlainLen > 18) {
        widths[col] = const FlexColumnWidth(1.0);
      } else if (headerPlain.contains(' ') &&
          headerPlain.length >= 12 &&
          maxBodyPlainLen <= 10) {
        // Multi-word header over short numeric/code values (e.g. "Prefill Latency" over "`112.0 ms`")
        widths[col] = const FixedColumnWidth(58.0);
      } else {
        widths[col] = const IntrinsicColumnWidth();
      }
    }
    return widths;
  }

  Map<int, TableColumnWidth> _proportionalColumnWidths(int colCount) {
    final Map<int, TableColumnWidth> widths = <int, TableColumnWidth>{};
    for (int col = 0; col < colCount; col++) {
      int maxPlainLen =
          col < headers.length ? _inlinesToPlainText(headers[col]).length : 0;
      for (final List<List<FlmMdInline>> row in rows) {
        if (col < row.length) {
          final int len = _inlinesToPlainText(row[col]).length;
          if (len > maxPlainLen) {
            maxPlainLen = len;
          }
        }
      }
      final double weight = (maxPlainLen.clamp(8, 36)) / 12.0;
      widths[col] = FlexColumnWidth(weight);
    }
    return widths;
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int colCount = headers.isNotEmpty
        ? headers.length
        : (rows.isNotEmpty ? rows.first.length : 0);
    if (colCount == 0) {
      return const SizedBox.shrink();
    }

    final BorderSide cellBorder = BorderSide(
      color: theme.colorScheme.outlineVariant.withValues(
        alpha: ThemeConstants.borderOpacitySubtle,
      ),
    );

    return Container(
      margin: const EdgeInsets.symmetric(vertical: LayoutConstants.spacingTiny),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.45),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.fromBorderSide(cellBorder),
      ),
      clipBehavior: Clip.antiAlias,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          LayoutBuilder(
            builder: (BuildContext context, BoxConstraints viewConstraints) =>
                _buildTableLayout(theme, colCount, cellBorder, viewConstraints),
          ),
          SelectionContainer.disabled(
            child: _buildCopyTableBar(context, theme),
          ),
        ],
      ),
    );
  }

  Widget _buildTableLayout(
    ThemeData theme,
    int colCount,
    BorderSide cellBorder,
    BoxConstraints viewConstraints,
  ) {
    final double minTableWidth =
        viewConstraints.hasBoundedWidth && viewConstraints.maxWidth.isFinite
            ? viewConstraints.maxWidth
            : 260.0;
    final bool isCompactTable =
        minTableWidth < 580.0 && colCount >= 4 && colCount <= 5;
    final ThemeData cellTheme = isCompactTable
        ? theme.copyWith(
            textTheme: theme.textTheme.copyWith(
              bodyMedium: theme.textTheme.bodyMedium?.copyWith(fontSize: 10.0),
              bodySmall: theme.textTheme.bodySmall?.copyWith(fontSize: 10.0),
            ),
          )
        : theme;
    final double hPad = isCompactTable ? 4.0 : LayoutConstants.spacingCompact;
    final double vPad = isCompactTable ? 5.5 : 6.5;

    final Map<int, TableColumnWidth> colWidths = isCompactTable
        ? _compactColumnWidths(colCount)
        : _proportionalColumnWidths(colCount);
    final double boundedMinWidth =
        minTableWidth < 260.0 ? 260.0 : minTableWidth;
    final double desktopTargetWidth =
        colCount * 96.0 > boundedMinWidth ? colCount * 96.0 : boundedMinWidth;

    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: ConstrainedBox(
        constraints: BoxConstraints(
          minWidth: isCompactTable ? boundedMinWidth : desktopTargetWidth,
          maxWidth: isCompactTable ? boundedMinWidth : desktopTargetWidth,
        ),
        child: DefaultTextStyle.merge(
          style: TextStyle(fontSize: isCompactTable ? 10.0 : 12.0),
          child: Table(
            defaultVerticalAlignment: TableCellVerticalAlignment.middle,
            defaultColumnWidth: const FlexColumnWidth(1.0),
            columnWidths: colWidths,
            border: TableBorder(horizontalInside: cellBorder),
            children: <TableRow>[
              if (headers.isNotEmpty)
                _buildTableRow(
                  theme: theme,
                  cellTheme: cellTheme,
                  cells: headers,
                  colCount: colCount,
                  hPad: hPad,
                  vPad: vPad,
                  isCompactTable: isCompactTable,
                  isHeader: true,
                  cellBorder: cellBorder,
                ),
              for (final List<List<FlmMdInline>> row in rows)
                _buildTableRow(
                  theme: theme,
                  cellTheme: cellTheme,
                  cells: row,
                  colCount: colCount,
                  hPad: hPad,
                  vPad: vPad,
                  isCompactTable: isCompactTable,
                  isHeader: false,
                  cellBorder: cellBorder,
                ),
            ],
          ),
        ),
      ),
    );
  }

  TableRow _buildTableRow({
    required ThemeData theme,
    required ThemeData cellTheme,
    required List<List<FlmMdInline>> cells,
    required int colCount,
    required double hPad,
    required double vPad,
    required bool isCompactTable,
    required bool isHeader,
    required BorderSide cellBorder,
  }) {
    return TableRow(
      decoration: isHeader
          ? BoxDecoration(
              color: theme.colorScheme.surfaceContainerHighest.withValues(
                alpha: 0.25,
              ),
              border: Border(bottom: cellBorder),
            )
          : null,
      children: List<Widget>.generate(colCount, (int col) {
        final List<FlmMdInline> cell =
            col < cells.length ? cells[col] : const <FlmMdInline>[];
        return Padding(
          padding: EdgeInsets.symmetric(horizontal: hPad, vertical: vPad),
          child: Text.rich(
            TextSpan(
              style: isHeader
                  ? theme.textTheme.labelMedium?.copyWith(
                      fontSize: isCompactTable ? 10.5 : null,
                      fontWeight: FontWeight.w600,
                      color: theme.colorScheme.onSurfaceVariant,
                    )
                  : theme.textTheme.bodySmall?.copyWith(
                      fontSize: isCompactTable ? 10.5 : null,
                      color: theme.colorScheme.onSurface,
                      height: 1.32,
                    ),
              children: inlineSpanBuilder(cellTheme, cell),
            ),
            textAlign: _alignForCol(col),
          ),
        );
      }),
    );
  }

  Widget _buildCopyTableBar(BuildContext context, ThemeData theme) {
    return Align(
      alignment: Alignment.centerRight,
      child: Padding(
        padding: const EdgeInsets.fromLTRB(8, 2, 8, 4),
        child: InkWell(
          borderRadius: BorderRadius.circular(4),
          onTap: () async {
            final String md = _toMarkdownSource();
            await Clipboard.setData(ClipboardData(text: md));
            if (context.mounted) {
              NotificationCoordinator.notifyFromSnackBar(
                context,
                const SnackBar(
                  content: Text(StudioAndAttachmentStrings.copyMarkdownTable),
                  duration: Duration(milliseconds: 1400),
                ),
              );
            }
          },
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 4, vertical: 2),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Icon(
                  Icons.copy_rounded,
                  size: 10.5,
                  color:
                      theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.6),
                ),
                const SizedBox(width: 3),
                Text(
                  'Copy Table',
                  style: theme.textTheme.labelSmall?.copyWith(
                    fontSize: 9.5,
                    color: theme.colorScheme.onSurfaceVariant
                        .withValues(alpha: 0.6),
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
