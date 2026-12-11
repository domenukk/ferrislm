import 'package:flutter/foundation.dart';

/// Centralized widget keys and layout metrics for MCP settings, traffic inspector, and reasoning cards.
@immutable
abstract final class McpAndReasoningConstants {
  // MCP Settings Widget Keys
  static const String mcpExternalServersEmptyCardKey =
      'mcp_external_servers_empty_card';
  static const String mcpEmptyStateAddServerButtonKey =
      'mcp_empty_state_add_server_button';

  // MCP Traffic Inspector Widget Keys
  static const String mcpTrafficSearchFieldKey = 'mcp_traffic_search_field';
  static const String mcpTrafficSearchClearButtonKey =
      'mcp_traffic_search_clear_button';
  static const String mcpTrafficTimestampBadgeKeyPrefix =
      'mcp_traffic_timestamp_badge_';

  // MCP Settings Layout & Visual Metrics
  static const double emptyStateButtonIconSize = 16.0;
  static const double healthPillIconSize = 11.0;
  static const double healthPillFillAlpha = 0.2;
  static const double taintBadgeFillAlpha = 0.2;
  static const double taintBadgeBorderAlpha = 0.5;
  static const double toolRowCompactBreakpoint = 420.0;

  // MCP Traffic Inspector Layout & Visual Metrics
  static const double trafficCompactSearchBreakpoint = 460.0;
  static const double trafficUltraCompactSearchBreakpoint = 360.0;
  static const String trafficUltraCompactSearchPlaceholder =
      'Filter MCP traffic...';
  static const double trafficEmptyStateIconAlpha = 0.4;
  static const double trafficBadgeVerticalPadding = 1.0;
  static const int trafficPayloadMaxLines = 4;

  // Reasoning Card Animation & Opacity Metrics
  static const int reasoningPulseDurationMs = 1800;
  static const double reasoningPhaseTwoPiFactor = 2.0;
  static const double reasoningPulseHalfAmplitude = 0.5;
  static const double reasoningCollapsedPreviewAlpha = 0.85;
  static const double reasoningCodeBlockOpacityMultiplier = 1.5;
  static const double reasoningHeaderMutedAlpha = 0.82;
  static const double reasoningHeaderDurationAlpha = 0.7;
  static const double reasoningHeaderReferenceIconAlpha = 0.65;
  static const double reasoningUltraCompactBreakpoint = 360.0;
  static const String reasoningUltraCompactTitle = 'Reasoning';
}
