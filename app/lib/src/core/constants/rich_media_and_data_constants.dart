import 'package:flutter/material.dart';

/// Centralized widget keys, semantic labels, formatters, colors, and layout
/// metrics for rich media and data previews (images, SVG vectors, JSON trees,
/// CSV/TSV data tables, and audio waveforms).
abstract final class RichMediaAndDataConstants {
  // --- Widget Keys ---
  static const Key inlineImageCardKey = Key('flm_inline_image_preview');
  static const Key svgPreviewModeToggleKey = Key('svg_preview_mode_toggle');
  static const Key imageZoomOutButtonKey = Key('image_zoom_out_button');
  static const Key imageZoomResetButtonKey = Key('image_zoom_reset_button');
  static const Key imageZoomInButtonKey = Key('image_zoom_in_button');
  static const Key imageCanvasBgToggleKey = Key('image_canvas_bg_toggle');
  static const Key svgXmlSourcePreviewKey = Key('svg_xml_source_preview');
  static const Key imageCanvasKey = Key('flm_image_canvas');
  static const Key imageStatusBarKey = Key('flm_image_status_bar');

  static const Key jsonTreeCardKey = Key('file_preview_json_tree');
  static const Key jsonPreviewModeToggleKey = Key('json_preview_mode_toggle');
  static const Key jsonTreeViewKey = Key('json_tree_scroll_view');
  static const Key jsonRawViewKey = Key('json_raw_scroll_view');
  static const Key jsonParseErrorNoticeKey = Key('json_parse_error_notice');

  static const Key csvDataCardKey = Key('flm_csv_data_preview');
  static const Key csvDataTableKey = Key('csv_data_table');
  static const Key csvEmptyNoticeKey = Key('csv_empty_notice');
  static const Key csvRowCountBadgeKey = Key('csv_row_count_badge');

  static const Key audioPreviewCardKey = Key('flm_audio_preview_card');
  static const Key audioPlayPauseButtonKey = Key('audio_play_pause_button');
  static const Key audioWaveformCanvasKey = Key('audio_waveform_canvas');
  static const Key audioTimeProgressKey = Key('audio_time_progress');
  static const Key audioFormatBadgeKey = Key('audio_format_badge');

  static Key jsonNodeKey(String path) => Key('json_node_$path');

  // --- Semantic Labels & Strings ---
  static const String svgVectorLabel = 'Vector Canvas';
  static const String svgXmlLabel = 'SVG XML';
  static const String svgVectorType = 'SVG Vector';
  static const String defaultImageFallback = 'IMG';
  static const String defaultRasterSubtitle = 'Raster Image';
  static const String defaultSvgSubtitle = 'SVG Vector Graphic';

  static const String treeViewLabel = 'Tree View';
  static const String rawJsonLabel = 'Raw JSON';
  static const String rootNodeLabel = 'root';

  static const String emptyCsvMessage = 'Empty CSV file';
  static const String csvTitle = 'Table Data';

  static const String audioPlayingLabel = 'Playing';
  static const String audioPausedLabel = 'Paused';

  // --- Formatted Strings ---
  static String rasterTypeLabel(String ext) => '$ext Raster';
  static String zoomPercentage(double zoom) => '${(zoom * 100).round()}%';
  static String imageSizeBytesSummary(int bytes, double zoom) =>
      '$bytes B · Zoom ${(zoom * 100).round()}%';
  static String interactiveCanvasSummary(double zoom) =>
      'Interactive Canvas · Zoom ${(zoom * 100).round()}%';

  static String jsonTitle(String fileName) => 'JSON · $fileName';
  static String mapKeysSummary(int count) =>
      '{ $count ${count == 1 ? "key" : "keys"} }';
  static String listItemsSummary(int count) =>
      '[ $count ${count == 1 ? "item" : "items"} ]';
  static String parseErrorMessage(String err) => 'Malformed JSON: $err';

  static String csvRowSummary(int rows, int cols) =>
      '$rows ${rows == 1 ? "row" : "rows"} · $cols ${cols == 1 ? "column" : "columns"}';
  static String rowSummary(int rows, int cols) => csvRowSummary(rows, cols);

  static String audioTimeProgressText(int currentSec, int totalSec) =>
      '${_formatSeconds(currentSec)} / ${_formatSeconds(totalSec)}';

  static String _formatSeconds(int sec) {
    final int minutes = sec ~/ 60;
    final int remainder = sec % 60;
    return '$minutes:${remainder.toString().padLeft(2, '0')}';
  }

  // --- Colors ---
  static const Color checkerboardDarkBg = Color(0xFF160B08);
  static const Color checkerboardLightBg = Color(0xFFF5F2F0);
  static const Color checkerboardDarkCell = Color(0xFF21110D);
  static const Color checkerboardLightCell = Color(0xFFE8E2DE);
  static const Color diagramCardFill = Color(0xFF1F100C);
  static const Color diagramCardBorder = Color(0xFFE05A2B);
  static const Color diagramTitleColor = Color(0xFFFDE8E0);
  static const Color diagramSubtitleColor = Color(0xFFD4B8B0);

  static const Color jsonKeyObjectColor = Color(0xFF60A5FA);
  static const Color jsonKeyArrayColor = Color(0xFFFBBF24);
  static const Color jsonKeyFieldColor = Color(0xFF93C5FD);
  static const Color jsonValueStringColor = Color(0xFF34D399);
  static const Color jsonValueNumberColor = Color(0xFFFBBF24);
  static const Color jsonValueBoolColor = Color(0xFFA78BFA);

  static const Color audioAccentColor = Color(0xFFE05A2B);
  static const Color audioActiveBarColor = Color(0xFFF97316);
  static const Color audioInactiveBarColor = Color(0xFF4B5563);
  static const Color audioWaveformBgDark = Color(0xFF130906);
  static const Color audioWaveformBgLight = Color(0xFFF0EBE8);

  // --- Layout Metrics ---
  static const double imageCompactHeight = 170.0;
  static const double imageStandardHeight = 250.0;
  static const double minZoom = 0.5;
  static const double maxZoom = 3.0;
  static const double zoomStep = 0.25;
  static const double defaultZoom = 1.0;
  static const double checkerboardCell = 14.0;
  static const double cardBorderRadius = 10.0;
  static const double cardBorderWidth = 1.5;
  static const double cardWidthFraction = 0.84;
  static const double cardHeightFraction = 0.76;
  static const double cardMinWidth = 180.0;
  static const double cardMaxWidth = 420.0;
  static const double cardMinHeight = 110.0;
  static const double cardMaxHeight = 190.0;
  static const double headerIconSize = 14.5;
  static const double actionIconSize = 14.0;
  static const double bgToggleIconSize = 13.5;
  static const double maxTitleWidth = 190.0;
  static const double titleFontSize = 12.0;
  static const double subtitleFontSize = 10.5;
  static const double zoomFontSize = 10.5;
  static const double toggleButtonFontSize = 10.0;
  static const double statusFontSize = 10.0;

  static const double jsonTreeIndentStep = 12.0;
  static const double jsonNodeFontSize = 11.8;
  static const double jsonKeyFontSize = 12.0;
  static const double jsonCountFontSize = 10.5;
  static const double jsonHeaderIconSize = 15.0;
  static const double jsonToggleFontSize = 10.5;

  static const double csvColumnSpacing = 20.0;
  static const double csvHorizontalMargin = 12.0;
  static const double csvHeadingRowHeight = 36.0;
  static const double csvDataRowMinHeight = 32.0;
  static const double csvDataRowMaxHeight = 36.0;
  static const double csvCellFontSize = 12.0;
  static const double csvHeaderFontSize = 12.0;

  static const double audioWaveformHeight = 56.0;
  static const int audioBarCount = 32;
  static const double audioPlayIconSize = 18.0;
  static const double audioTimeFontSize = 11.0;

  static const double containerBgAlpha = 0.28;
  static const double containerBorderAlpha = 0.5;
  static const double headerBgAlpha = 0.55;
  static const double headerBorderAlpha = 0.4;
  static const double footerBgAlpha = 0.6;
  static const double footerBorderAlpha = 0.35;
  static const double diagramBorderAlpha = 0.65;
  static const double jsonContainerBgAlpha = 0.28;
  static const double jsonContainerBorderAlpha = 0.45;
  static const double csvSurfaceAlpha = 0.35;
  static const double audioSurfaceAlpha = 0.28;
}
