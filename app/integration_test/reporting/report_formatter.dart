import '../constants/report_constants.dart';

/// Formatting helpers for Markdown contact sheet generation.
abstract final class ReportFormatter {
  /// Formats status badge for a boolean result.
  static String formatStatusBadge(bool passed) {
    return passed ? ReportConstants.badgePass : ReportConstants.badgeFail;
  }

  /// Formats a markdown table row with padded column cells.
  static String formatTableRow(List<String> cells) {
    return '| ${cells.join(' | ')} |';
  }

  /// Formats a markdown table header and divider.
  static String formatTableHeader(List<String> headers) {
    final headerRow = formatTableRow(headers);
    final dividerRow = formatTableRow(headers.map((_) => '---').toList());
    return '$headerRow\n$dividerRow';
  }

  /// Formats an embedded markdown image link.
  static String formatImageLink(String label, String relativePath) {
    return '![$label]($relativePath)';
  }

  /// Formats a collapsible details disclosure section.
  static String formatDetailsSection(String title, String content) {
    return '<details>\n<summary><b>$title</b></summary>\n\n$content\n\n</details>';
  }
}
