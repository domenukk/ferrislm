import 'dart:convert';

import 'package:flutter/foundation.dart';

/// Tabular dataset representation for `ArtifactKind.dataSheet`.
class TableDataModel {
  final List<String> columns;
  final List<List<String>> rows;

  const TableDataModel({required this.columns, required this.rows});

  bool get isEmpty => columns.isEmpty || rows.isEmpty;
  int get columnCount => columns.length;
  int get rowCount => rows.length;
  List<String> get headers => columns;

  /// Convenience factory for parsing CSV.
  static TableDataModel fromCsv(String csv) => parse(csv);

  /// Convenience factory for parsing JSON tabular data.
  static TableDataModel fromJsonString(String json) => parse(json);

  /// Parses CSV, TSV, or JSON array data into a [`TableDataModel`].
  static TableDataModel parse(String content) {
    final trimmed = content.trim();
    if (trimmed.isEmpty) {
      return const TableDataModel(columns: <String>[], rows: <List<String>>[]);
    }

    // Try parsing as JSON array of objects or 2D array
    if (trimmed.startsWith('[') && trimmed.endsWith(']')) {
      try {
        final dynamic decoded = jsonDecode(trimmed);
        if (decoded is List && decoded.isNotEmpty) {
          if (decoded.first is Map<String, dynamic>) {
            final colSet = <String>{};
            for (final item in decoded) {
              if (item is Map<String, dynamic>) {
                colSet.addAll(item.keys);
              }
            }
            final cols = colSet.toList();
            final rowList = <List<String>>[];
            for (final item in decoded) {
              if (item is Map<String, dynamic>) {
                final row = cols.map((c) => item[c]?.toString() ?? '').toList();
                rowList.add(row);
              }
            }
            return TableDataModel(columns: cols, rows: rowList);
          } else if (decoded.first is List) {
            final firstList = decoded.first as List;
            final cols = firstList.map((e) => e.toString()).toList();
            final rowList = <List<String>>[];
            for (var idx = 1; idx < decoded.length; idx++) {
              if (decoded[idx] is List) {
                final r =
                    (decoded[idx] as List).map((e) => e.toString()).toList();
                rowList.add(r);
              }
            }
            return TableDataModel(columns: cols, rows: rowList);
          }
        }
      } catch (err, stackTrace) {
        debugPrint(
          'TableDataModel JSON decode failed, falling back to CSV/TSV: $err\n$stackTrace',
        );
      }
    }

    // Parse CSV or TSV lines
    final lines = trimmed
        .split('\n')
        .map((l) => l.trim())
        .where((l) => l.isNotEmpty)
        .toList();

    if (lines.isEmpty) {
      return const TableDataModel(columns: <String>[], rows: <List<String>>[]);
    }

    // Filter out Markdown table separator lines like |---|---|
    final cleanLines =
        lines.where((l) => !RegExp(r'^[\|\s\-:]+$').hasMatch(l)).toList();
    if (cleanLines.isEmpty) {
      return const TableDataModel(columns: <String>[], rows: <List<String>>[]);
    }

    final delimiter = _detectDelimiter(cleanLines.first);
    final header = _parseRow(cleanLines.first, delimiter);
    final rows = <List<String>>[];

    for (var idx = 1; idx < cleanLines.length; idx++) {
      final parsedRow = _parseRow(cleanLines[idx], delimiter);
      // Pad or truncate row to column length
      if (parsedRow.length < header.length) {
        final padded = List<String>.from(parsedRow);
        while (padded.length < header.length) {
          padded.add('');
        }
        rows.add(padded);
      } else {
        rows.add(parsedRow.sublist(0, header.length));
      }
    }

    return TableDataModel(columns: header, rows: rows);
  }

  static String _detectDelimiter(String line) {
    int tabCount = 0;
    int pipeCount = 0;
    int semiCount = 0;
    int commaCount = 0;
    bool inQuotes = false;
    for (int i = 0; i < line.length; i++) {
      final String ch = line[i];
      if (ch == '"') {
        if (inQuotes && i + 1 < line.length && line[i + 1] == '"') {
          i++;
        } else {
          inQuotes = !inQuotes;
        }
        continue;
      }
      if (!inQuotes) {
        switch (ch) {
          case '\t':
            tabCount++;
          case '|':
            pipeCount++;
          case ';':
            semiCount++;
          case ',':
            commaCount++;
        }
      }
    }
    if (tabCount > 0 &&
        tabCount >= pipeCount &&
        tabCount >= semiCount &&
        tabCount >= commaCount) {
      return '\t';
    }
    if (pipeCount > 0 && pipeCount >= semiCount && pipeCount >= commaCount) {
      return '|';
    }
    if (semiCount > 0 && semiCount > commaCount) {
      return ';';
    }
    return ',';
  }

  static List<String> _parseRow(String line, String delimiter) {
    var raw = line;
    if (delimiter == '|' && raw.startsWith('|') && raw.endsWith('|')) {
      raw = raw.substring(1, raw.length - 1);
    }
    final List<String> cells = <String>[];
    final StringBuffer current = StringBuffer();
    bool inQuotes = false;
    bool wasQuoted = false;
    for (int i = 0; i < raw.length; i++) {
      final String ch = raw[i];
      if (ch == '"') {
        if (inQuotes) {
          if (i + 1 < raw.length && raw[i + 1] == '"') {
            current.write('"');
            i++;
          } else {
            inQuotes = false;
          }
        } else if (current.isEmpty || current.toString().trim().isEmpty) {
          current.clear();
          inQuotes = true;
          wasQuoted = true;
        } else {
          current.write(ch);
        }
      } else if (!inQuotes && ch == delimiter) {
        final String val = current.toString();
        cells.add(wasQuoted ? val : val.trim());
        current.clear();
        wasQuoted = false;
      } else {
        current.write(ch);
      }
    }
    final String lastVal = current.toString();
    cells.add(wasQuoted ? lastVal : lastVal.trim());
    return cells;
  }

  static double? _tryParseNumericCell(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) return null;
    final String withoutCurrencyAndPct =
        trimmed.replaceAll(RegExp(r'^[\$\s]+|[%\s]+$'), '');
    final String normalized = withoutCurrencyAndPct.replaceAllMapped(
      RegExp(r'(?<=\d),(?=\d{3}(?:\b|[.,]))'),
      (_) => '',
    );
    return double.tryParse(normalized);
  }

  /// Sorts rows by column index ascending or descending.
  TableDataModel sortByColumn(int columnIndex, {bool ascending = true}) {
    if (columnIndex < 0 || columnIndex >= columns.length) {
      return this;
    }
    final sortedRows = List<List<String>>.from(rows);
    sortedRows.sort((a, b) {
      final valA = columnIndex < a.length ? a[columnIndex] : '';
      final valB = columnIndex < b.length ? b[columnIndex] : '';

      final numA = _tryParseNumericCell(valA);
      final numB = _tryParseNumericCell(valB);

      int cmp;
      if (numA != null && numB != null) {
        cmp = numA.compareTo(numB);
      } else {
        cmp = valA.compareTo(valB);
      }
      return ascending ? cmp : -cmp;
    });

    return TableDataModel(columns: columns, rows: sortedRows);
  }

  /// Filters rows matching search query across any cell.
  TableDataModel filter(String query) {
    if (query.trim().isEmpty) return this;
    final q = query.toLowerCase();
    final filtered = rows.where((row) {
      return row.any((cell) => cell.toLowerCase().contains(q));
    }).toList();

    return TableDataModel(columns: columns, rows: filtered);
  }

  /// Exports table contents as standard CSV.
  String toCsv() {
    final buffer = StringBuffer();
    buffer.writeln(columns.map(_escapeCsvCell).join(','));
    for (final row in rows) {
      buffer.writeln(row.map(_escapeCsvCell).join(','));
    }
    return buffer.toString();
  }

  /// Exports table contents as JSON array of objects.
  String toJsonString() {
    final list = <Map<String, dynamic>>[];
    for (final row in rows) {
      final map = <String, dynamic>{};
      for (var i = 0; i < columns.length; i++) {
        final val = i < row.length ? row[i] : '';
        final numVal = _tryParseNumericCell(val);
        map[columns[i]] = numVal ?? val;
      }
      list.add(map);
    }
    return const JsonEncoder.withIndent('  ').convert(list);
  }

  /// Exports table contents as Markdown table.
  String toMarkdownTable() {
    if (columns.isEmpty) return '';
    final buffer = StringBuffer();
    buffer.writeln('| ${columns.join(' | ')} |');
    buffer.writeln('| ${columns.map((_) => '---').join(' | ')} |');
    for (final row in rows) {
      buffer.writeln('| ${row.join(' | ')} |');
    }
    return buffer.toString();
  }

  static String _escapeCsvCell(String cell) {
    if (cell.contains(',') || cell.contains('"') || cell.contains('\n')) {
      return '"${cell.replaceAll('"', '""')}"';
    }
    return cell;
  }
}
