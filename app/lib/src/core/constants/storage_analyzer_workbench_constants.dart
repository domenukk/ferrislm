import 'package:flutter/foundation.dart';
import '../../features/project/models/storage_analyzer_models.dart';

/// Centralized semantic constants, widget keys, layout metrics, and display strings
/// for [StorageAnalyzerWorkbench].
@immutable
abstract final class StorageAnalyzerWorkbenchConstants {
  // Widget Keys
  static const String workbenchKey = 'storage_analyzer_workbench';
  static const String summaryCardKey = 'storage_analyzer_summary_card';
  static const String stackedBarKey = 'storage_analyzer_stacked_bar';
  static const String statusBannerKey = 'storage_analyzer_status_banner';
  static const String itemListKey = 'storage_analyzer_item_list';
  static const String searchFieldKey = 'storage_analyzer_search_field';
  static const String sortDropdownKey = 'storage_analyzer_sort_dropdown';
  static const String smartCleanButtonKey = 'storage_smart_clean_button';
  static const String gcJjReposButtonKey = 'storage_gc_jj_repos_button';
  static const String compressFlmzButtonKey = 'storage_compress_flmz_button';
  static const String deleteSelectedButtonKey =
      'storage_delete_selected_button';
  static String categoryChipKey(String id) => 'storage_category_chip_$id';
  static String quickFilterChipKey(String name) => 'storage_quick_filter_$name';
  static String itemCardKey(String id) => 'storage_item_$id';
  static String itemCheckboxKey(String id) => 'storage_item_checkbox_$id';
  static String itemCompressButtonKey(String id) =>
      'storage_item_compress_button_$id';
  static String itemDeleteButtonKey(String id) =>
      'storage_item_delete_button_$id';

  // Semantic Labels, Messages & Formatted Text
  static const String totalFootprintLabel = 'Total Footprint';
  static const String fastReclaimableLabel = 'Fast Reclaimable';
  static const String olderThan30dLabel = 'Older than 30d';
  static const String freeableSuffix = 'freeable';
  static const String allFreeable = '100% freeable';
  static const String orphanedTag = 'Orphaned';
  static const String emptyFilterMessage =
      'No storage items match the active size/age filter.';
  static const String compressTooltip = 'Compress / Compact';
  static const String deleteItemTooltip = 'Delete item';
  static const String compactedCompressedSuffix = ' (Compacted)';
  static const String activeModelTag = 'Active';

  static String smartCleanStatus(int count, String reclaimed) =>
      'Smart Clean completed: processed $count items and reclaimed $reclaimed.';
  static String gcJjStatus(int count, String reclaimed) =>
      'Compacted $count version histories — reclaimed $reclaimed.';
  static String compressAllStatus(int count, String reclaimed) =>
      'Compressed $count conversations & tables — reclaimed $reclaimed.';
  static String deleteSelectedStatus(int count, String freed) =>
      'Cleared $count selected entries ($freed freed).';
  static String compressItemStatus(String title, String saved) =>
      'Compressed "$title" — saved $saved.';
  static String deleteItemStatus(String title, String freed) =>
      'Deleted "$title" ($freed freed).';
  static String scanStorageFailedStatus(String error) =>
      'Failed to scan storage footprint: $error';
  static String smartCleanWarningStatus(String error) =>
      'Smart Clean completed with warnings: $error';
  static String gcJjFailedStatus(String error) =>
      'Failed to compact version history: $error';
  static String compressAllFailedStatus(String error) =>
      'Failed to compress conversations: $error';
  static String deleteSelectedFailedStatus(String error) =>
      'Failed to delete selected items: $error';
  static String compressItemFailedStatus(String title, String error) =>
      'Failed to compress "$title": $error';
  static String deleteItemFailedStatus(String title, String error) =>
      'Failed to delete "$title": $error';
  static String categoryAllLabel(String totalBytes) => 'All · $totalBytes';
  static String categoryChipLabel(String label, String bytes) =>
      '$label · $bytes';
  static String deleteSelectedLabelWithCount(int count) =>
      '${StorageAnalyzerConstants.deleteSelectedLabel} ($count)';
  static String itemSubtitleText({
    required int ageDays,
    required String subtitle,
    required bool isOrphaned,
  }) {
    String cleaned = subtitle
        .replaceAll(
          RegExp(r'\s*•\s*\d+\s*(?:days?|d)\s*old', caseSensitive: false),
          '',
        )
        .replaceAll(RegExp(r'\s*\(\s*Orphaned\s*\)', caseSensitive: false), '')
        .trim();
    if (cleaned.endsWith('•')) {
      cleaned = cleaned.substring(0, cleaned.length - 1).trim();
    }
    return isOrphaned
        ? '${ageDays}d old • Orphaned • $cleaned'
        : '${ageDays}d old • $cleaned';
  }

  // Color Values
  static const int fastReclaimableColorValue = 0xFF10B981;
  static const int olderThan30dColorValue = 0xFFF59E0B;

  // Layout Metrics & Alphas
  static const double summaryCardRadius = 10.0;
  static const double bannerRadius = 8.0;
  static const double stackedBarRadius = 6.0;
  static const double stackedBarHeight = 10.0;
  static const double itemCardRadius = 8.0;
  static const double avatarRadius = 13.0;
  static const double avatarIconSize = 14.0;
  static const double statusIconSize = 16.0;
  static const double statusCloseIconSize = 15.0;
  static const double buttonIconSize = 15.0;
  static const double sortIconSize = 15.0;
  static const double categoryChipIconSize = 13.0;
  static const double categoryChipFontSize = 11.0;
  static const double quickFilterFontSize = 11.0;
  static const double sortDropdownFontSize = 12.0;
  static const double itemTitleFontSize = 13.0;
  static const double itemSubtitleFontSize = 11.5;
  static const double freeableFontSize = 10.0;
  static const double itemCardTouchMinSize = 36.0;
  static const double checkboxSize = 24.0;
  static const double listCacheExtent = 1200.0;
  static const double lowHeightThreshold = 560.0;
  static const int minBarFlex = 15;
  static const int maxBarFlex = 1000;
  static const double statusBannerAlpha = 0.14;
  static const double statusBannerBorderAlpha = 0.4;
  static const double summaryCardBorderAlpha = 0.5;
  static const double itemCardBorderAlpha = 0.45;
  static const double avatarBackgroundAlpha = 0.15;
}
