import 'dart:convert';

import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/mcp_and_reasoning_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:ferrislm_app/src/core/constants/tool_action_constants.dart';
import 'package:ferrislm_app/src/core/utils/formatting_utils.dart';
import 'package:ferrislm_app/src/core/widgets/ui_search_bar.dart';
import 'package:flutter/material.dart';

import 'mcp_models.dart';

class McpTrafficInspectorSheet extends StatefulWidget {
  static const String logCardKeyPrefix = 'mcp_traffic_log_card_';
  static const String refreshButtonKey = 'mcp_traffic_refresh_button';
  static const String closeButtonKey = 'mcp_traffic_close_button';
  static const String refreshTooltip = 'Refresh';
  static const String _jsonErrorKey = 'error';

  final List<McpRpcLogEntry> logs;
  final String? filterServerId;
  final bool showCloseButton;
  final VoidCallback? onRefresh;

  const McpTrafficInspectorSheet({
    super.key,
    required this.logs,
    this.filterServerId,
    this.showCloseButton = true,
    this.onRefresh,
  });

  static String logEntryId(McpRpcLogEntry log) =>
      '${log.timestamp.microsecondsSinceEpoch}:${log.direction.name}:${log.serverId}:${log.method}:${log.jsonPayload.hashCode}';

  static Key logCardKey(McpRpcLogEntry log) =>
      Key('$logCardKeyPrefix${logEntryId(log)}');

  /// Checks whether [jsonPayload] is a valid JSON object containing a non-null
  /// top-level `'error'` key, avoiding false positives when result strings
  /// mention `"error":`.
  static bool hasTopLevelJsonRpcError(String jsonPayload) {
    final String trimmed = jsonPayload.trim();
    if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) {
      return false;
    }
    try {
      final Object? decoded = jsonDecode(trimmed);
      if (decoded is Map<String, dynamic>) {
        return decoded[_jsonErrorKey] != null;
      }
    } on FormatException catch (err) {
      debugPrint('McpTrafficInspectorSheet: malformed JSON payload: $err');
      return false;
    }
    return false;
  }

  static bool isErrorLog(McpRpcLogEntry log) =>
      log.method
          .toLowerCase()
          .contains(ToolActionConstants.methodErrorSnippet) ||
      hasTopLevelJsonRpcError(log.jsonPayload);

  @override
  State<McpTrafficInspectorSheet> createState() =>
      _McpTrafficInspectorSheetState();
}

class _McpTrafficInspectorSheetState extends State<McpTrafficInspectorSheet> {
  String _searchQuery = '';
  final Set<String> _expandedLogIds = <String>{};

  static String _logEntryId(McpRpcLogEntry log) =>
      McpTrafficInspectorSheet.logEntryId(log);

  void _toggleLogExpanded(String logId) {
    setState(() {
      if (_expandedLogIds.contains(logId)) {
        _expandedLogIds.remove(logId);
      } else {
        _expandedLogIds.add(logId);
      }
    });
  }

  bool _matchesLog(McpRpcLogEntry entry, String query) {
    final normalized = query.trim().toLowerCase();
    if (normalized.isEmpty) return true;
    final String formattedClock =
        FormattingUtils.formatTimeOfDayUtc(entry.timestamp).toLowerCase();
    return entry.serverId.toLowerCase().contains(normalized) ||
        entry.method.toLowerCase().contains(normalized) ||
        entry.jsonPayload.toLowerCase().contains(normalized) ||
        entry.direction.name.toLowerCase().contains(normalized) ||
        formattedClock.contains(normalized);
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final serverLogs = widget.logs
        .where(
          (l) =>
              widget.filterServerId == null ||
              l.serverId == widget.filterServerId,
        )
        .toList(growable: false);
    final filteredLogs = serverLogs
        .where((l) => _matchesLog(l, _searchQuery))
        .toList(growable: false);
    final Map<String, int> seenIdCounts = <String, int>{};
    final List<String> resolvedLogIds = <String>[
      for (int i = 0; i < filteredLogs.length; i++)
        () {
          final String baseId = _logEntryId(filteredLogs[i]);
          final int seen = seenIdCounts[baseId] ?? 0;
          seenIdCounts[baseId] = seen + 1;
          return seen == 0 ? baseId : '$baseId#$i';
        }(),
    ];

    return Padding(
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: Text(
                  StringConstants.liveTrafficTitle,
                  style: theme.textTheme.titleLarge,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
              ),
              if (widget.onRefresh != null)
                IconButton(
                  key: const Key(McpTrafficInspectorSheet.refreshButtonKey),
                  icon: const Icon(Icons.refresh_rounded),
                  tooltip: McpTrafficInspectorSheet.refreshTooltip,
                  onPressed: widget.onRefresh,
                ),
              if (widget.showCloseButton)
                IconButton(
                  key: const Key(McpTrafficInspectorSheet.closeButtonKey),
                  icon: const Icon(Icons.close_rounded),
                  tooltip: StringConstants.close,
                  onPressed: () => Navigator.of(context).maybePop(),
                ),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          _buildSearchBar(filteredLogs, serverLogs),
          const SizedBox(height: LayoutConstants.spacingMedium),
          Expanded(
            child: filteredLogs.isEmpty
                ? _buildEmptyState(theme, serverLogs.isNotEmpty)
                : ListView.builder(
                    itemCount: filteredLogs.length,
                    itemBuilder: (context, index) => _buildLogCard(
                      theme,
                      filteredLogs[index],
                      index,
                      resolvedLogIds[index],
                    ),
                  ),
          ),
        ],
      ),
    );
  }

  Widget _buildSearchBar(
    List<McpRpcLogEntry> filteredLogs,
    List<McpRpcLogEntry> serverLogs,
  ) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final String hintText = constraints.maxWidth <
                McpAndReasoningConstants.trafficUltraCompactSearchBreakpoint
            ? McpAndReasoningConstants.trafficUltraCompactSearchPlaceholder
            : (constraints.maxWidth <
                    McpAndReasoningConstants.trafficCompactSearchBreakpoint
                ? ToolActionConstants.filterMcpTrafficPlaceholder
                : StringConstants.searchMcpTrafficPlaceholder);
        return UiSearchBar(
          searchFieldKey: const Key(
            McpAndReasoningConstants.mcpTrafficSearchFieldKey,
          ),
          clearButtonKey: const Key(
            McpAndReasoningConstants.mcpTrafficSearchClearButtonKey,
          ),
          hintText: hintText,
          query: _searchQuery,
          onQueryChanged: (q) => setState(() => _searchQuery = q),
          matchCount: filteredLogs.length,
          totalCount: serverLogs.length,
          dense: true,
        );
      },
    );
  }

  Widget _buildEmptyState(ThemeData theme, bool hasServerLogs) {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(
              Icons.sync_alt_rounded,
              size: LayoutConstants.iconSizeXLarge,
              color: theme.colorScheme.onSurfaceVariant.withValues(
                alpha: McpAndReasoningConstants.trafficEmptyStateIconAlpha,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Text(
              hasServerLogs
                  ? StringConstants.searchNoMatchingItems
                  : ToolActionConstants.noMcpTrafficRecorded,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildLogCard(
    ThemeData theme,
    McpRpcLogEntry log,
    int index,
    String logId,
  ) {
    final bool isExpanded = _expandedLogIds.contains(logId);
    return Card(
      key: Key('${McpTrafficInspectorSheet.logCardKeyPrefix}$logId'),
      margin: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
      clipBehavior: Clip.antiAlias,
      child: InkWell(
        onTap: () => _toggleLogExpanded(logId),
        child: Padding(
          padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              _buildLogHeaderRow(theme, log, index),
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                log.jsonPayload,
                style: const TextStyle(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: LayoutConstants.fontSizeMicro,
                ),
                maxLines: isExpanded
                    ? null
                    : McpAndReasoningConstants.trafficPayloadMaxLines,
                overflow:
                    isExpanded ? TextOverflow.visible : TextOverflow.ellipsis,
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildLogHeaderRow(ThemeData theme, McpRpcLogEntry log, int index) {
    final bool isError = McpTrafficInspectorSheet.isErrorLog(log);
    final Color iconColor = isError
        ? theme.colorScheme.error
        : (log.direction == McpRpcDirection.inbound
            ? ThemeConstants.rustSuccess
            : ThemeConstants.trajectoryBadgeBlue);
    final IconData iconData = isError
        ? Icons.error_outline_rounded
        : (log.direction == McpRpcDirection.inbound
            ? Icons.arrow_downward
            : Icons.arrow_upward);

    return Row(
      children: [
        Icon(
          iconData,
          size: LayoutConstants.iconSizeSmall,
          color: iconColor,
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
        Expanded(
          child: Text(
            '${log.serverId} · ${log.method}',
            style: theme.textTheme.labelSmall?.copyWith(
              fontWeight: FontWeight.bold,
            ),
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingTiny),
        _buildTimestampBadge(theme, log, index),
        const SizedBox(width: LayoutConstants.spacingMicro),
        _buildLatencyBadge(theme, log),
      ],
    );
  }

  Widget _buildTimestampBadge(ThemeData theme, McpRpcLogEntry log, int index) {
    return Container(
      key: Key(
        '${McpAndReasoningConstants.mcpTrafficTimestampBadgeKeyPrefix}$index',
      ),
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingTiny,
        vertical: McpAndReasoningConstants.trafficBadgeVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        FormattingUtils.formatTimeOfDayUtc(log.timestamp),
        style: theme.textTheme.labelSmall?.copyWith(
          fontFamily: ThemeConstants.monospaceFontFamily,
          fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          fontSize: LayoutConstants.fontSizeMicro,
          color: theme.colorScheme.onSurfaceVariant,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
    );
  }

  Widget _buildLatencyBadge(ThemeData theme, McpRpcLogEntry log) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingTiny,
        vertical: McpAndReasoningConstants.trafficBadgeVerticalPadding,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        '${log.latencyMs}${ToolActionConstants.msSuffix}',
        style: theme.textTheme.labelSmall?.copyWith(
          fontSize: LayoutConstants.fontSizeMicro,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
    );
  }
}
