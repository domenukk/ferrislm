import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/studio_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../../rust/api/workspace_inspect.dart';
import '../models/webview_observation_event.dart';
import 'fix_with_ai_button.dart';

/// Console filter category.
enum ConsoleFilter { all, errors, warnings, logs }

/// Live console drawer displaying captured logs, runtime errors, and the "Fix with AI" action.
class StudioActivityTab extends StatefulWidget {
  final List<WebViewObservationEvent> events;
  final String? sourceCode;
  final StudioSnapshot? workspaceSnapshot;
  final VoidCallback? onRefreshSnapshot;
  final VoidCallback? onClearLogs;
  final VoidCallback? onInspectDom;
  final void Function(String repairPrompt)? onTriggerRepair;

  const StudioActivityTab({
    super.key,
    required this.events,
    this.sourceCode,
    this.workspaceSnapshot,
    this.onRefreshSnapshot,
    this.onClearLogs,
    this.onInspectDom,
    this.onTriggerRepair,
  });

  @override
  State<StudioActivityTab> createState() => _StudioActivityTabState();
}

class _StudioActivityTabState extends State<StudioActivityTab> {
  ConsoleFilter _activeFilter = ConsoleFilter.all;

  List<RuntimeErrorObservationEvent> get _runtimeErrors =>
      widget.events.whereType<RuntimeErrorObservationEvent>().toList();

  List<UnhandledRejectionObservationEvent> get _unhandledRejections =>
      widget.events.whereType<UnhandledRejectionObservationEvent>().toList();

  DomSnapshotObservationEvent? get _latestDomSnapshot {
    final snaps =
        widget.events.whereType<DomSnapshotObservationEvent>().toList();
    return snaps.isNotEmpty ? snaps.last : null;
  }

  int get _errorCount => _runtimeErrors.length + _unhandledRejections.length;

  int get _warningCount => widget.events
      .whereType<ConsoleLogObservationEvent>()
      .where((e) => e.level == LogLevel.warn)
      .length;

  List<WebViewObservationEvent> get _filteredEvents {
    switch (_activeFilter) {
      case ConsoleFilter.errors:
        return widget.events.where((e) {
          if (e is RuntimeErrorObservationEvent ||
              e is UnhandledRejectionObservationEvent) {
            return true;
          }
          if (e is ConsoleLogObservationEvent && e.level == LogLevel.error) {
            return true;
          }
          return false;
        }).toList();
      case ConsoleFilter.warnings:
        return widget.events.where((e) {
          return e is ConsoleLogObservationEvent && e.level == LogLevel.warn;
        }).toList();
      case ConsoleFilter.logs:
        return widget.events.where((e) {
          return e is ConsoleLogObservationEvent &&
              (e.level == LogLevel.log || e.level == LogLevel.info);
        }).toList();
      case ConsoleFilter.all:
        return widget.events;
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isDark = theme.brightness == Brightness.dark;

    return Container(
      color: isDark ? ThemeConstants.darkSurfaceLowest : Colors.white,
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingTiny,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          _buildHeaderBar(context, theme),
          const SizedBox(height: LayoutConstants.spacingTiny),
          if (_errorCount > 0) ...<Widget>[
            _buildErrorFixCard(context, theme),
            const SizedBox(height: LayoutConstants.spacingTiny),
          ],
          _buildFilterChips(context, theme),
          const SizedBox(height: LayoutConstants.spacingTiny),
          Expanded(
            child: _filteredEvents.isEmpty
                ? _buildEmptyState(context, theme)
                : _buildLogListView(context, theme, isDark),
          ),
        ],
      ),
    );
  }

  Widget _buildHeaderBar(BuildContext context, ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompactHeader = constraints.maxWidth < 420.0 ||
            MediaQuery.sizeOf(context).width < 420.0;
        final String headerTitle = isCompactHeader
            ? StringConstants.studioActivityShort
            : StringConstants.studioActivityTab;

        return Row(
          children: <Widget>[
            Expanded(
              child: Text(
                headerTitle,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
            if (widget.onRefreshSnapshot != null)
              IconButton(
                key: const Key(
                  StudioConstants.studioActivityRefreshSnapshotButtonKey,
                ),
                visualDensity: isCompactHeader
                    ? VisualDensity.compact
                    : VisualDensity.standard,
                constraints:
                    const BoxConstraints(minWidth: 32.0, minHeight: 32.0),
                padding: EdgeInsets.zero,
                icon: const Icon(
                  Icons.sync_rounded,
                  size: LayoutConstants.iconSizeSmall,
                ),
                tooltip: StudioConstants.refreshWorkspaceSnapshotTooltip,
                onPressed: widget.onRefreshSnapshot,
              ),
            if (widget.onInspectDom != null)
              _buildInspectDomAction(isCompactHeader: isCompactHeader),
            IconButton(
              visualDensity: isCompactHeader
                  ? VisualDensity.compact
                  : VisualDensity.standard,
              constraints:
                  const BoxConstraints(minWidth: 32.0, minHeight: 32.0),
              padding: EdgeInsets.zero,
              icon: const Icon(
                Icons.delete_sweep_outlined,
                size: LayoutConstants.iconSizeSmall,
              ),
              tooltip: StringConstants.clearLogs,
              onPressed: widget.onClearLogs,
            ),
          ],
        );
      },
    );
  }

  Widget _buildInspectDomAction({required bool isCompactHeader}) {
    if (isCompactHeader) {
      return IconButton(
        visualDensity: VisualDensity.compact,
        constraints: const BoxConstraints(minWidth: 32.0, minHeight: 32.0),
        padding: EdgeInsets.zero,
        icon: const Icon(
          Icons.screen_search_desktop_outlined,
          size: LayoutConstants.iconSizeSmall,
        ),
        tooltip: StringConstants.inspectDom,
        onPressed: widget.onInspectDom,
      );
    }
    return TextButton.icon(
      style: TextButton.styleFrom(
        visualDensity: VisualDensity.standard,
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
        ),
      ),
      icon: const Icon(
        Icons.screen_search_desktop_outlined,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: const Text(StringConstants.inspectDom),
      onPressed: widget.onInspectDom,
    );
  }

  Widget _buildErrorFixCard(BuildContext context, ThemeData theme) {
    final RuntimeErrorObservationEvent? firstError =
        _runtimeErrors.isNotEmpty ? _runtimeErrors.first : null;
    final UnhandledRejectionObservationEvent? firstRejection =
        _unhandledRejections.isNotEmpty ? _unhandledRejections.first : null;

    final String errorMsg =
        firstError?.message ?? firstRejection?.message ?? 'Runtime error';
    final String stack =
        firstError?.stackTrace ?? firstRejection?.stackTrace ?? '';

    return Container(
      key: const Key('card_runtime_error_alert'),
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: ThemeConstants.budgetRedColor.withValues(alpha: 0.08),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: ThemeConstants.budgetRedColor.withValues(alpha: 0.4),
        ),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              const Icon(
                Icons.error_outline,
                color: ThemeConstants.budgetRedColor,
                size: LayoutConstants.iconSizeMedium,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  errorMsg,
                  style: theme.textTheme.titleSmall?.copyWith(
                    color: ThemeConstants.budgetRedColor,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ],
          ),
          if (stack.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            Container(
              padding: const EdgeInsets.all(LayoutConstants.spacingTiny),
              decoration: BoxDecoration(
                color: Colors.black.withValues(alpha: 0.05),
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                stack,
                style: theme.textTheme.bodySmall?.copyWith(
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  fontSize: 11.0,
                ),
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
              ),
            ),
          ],
          const SizedBox(height: LayoutConstants.spacingSmall),
          FixWithAiButton(
            runtimeError: firstError,
            unhandledRejection: firstRejection,
            domSnapshot: _latestDomSnapshot,
            sourceCode: widget.sourceCode,
            onTriggerRepair: widget.onTriggerRepair,
          ),
        ],
      ),
    );
  }

  Widget _buildFilterChips(BuildContext context, ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
                LayoutConstants.phoneBreakpoint ||
            MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
        final double gap = isCompact
            ? LayoutConstants.spacingTiny
            : LayoutConstants.spacingSmall;
        return Wrap(
          spacing: gap,
          runSpacing: gap,
          children: <Widget>[
            _chip(
              label: '${StringConstants.filterAll} (${widget.events.length})',
              filter: ConsoleFilter.all,
              isCompact: isCompact,
            ),
            _chip(
              chipKey: _errorCount > 0 ? const Key('badge_error_count') : null,
              label: '${StringConstants.filterErrors} ($_errorCount)',
              filter: ConsoleFilter.errors,
              isCompact: isCompact,
              highlightColor:
                  _errorCount > 0 ? ThemeConstants.budgetRedColor : null,
            ),
            _chip(
              label: '${StringConstants.filterWarnings} ($_warningCount)',
              filter: ConsoleFilter.warnings,
              isCompact: isCompact,
              highlightColor:
                  _warningCount > 0 ? ThemeConstants.budgetAmberColor : null,
            ),
            _chip(
              label: StringConstants.filterLogs,
              filter: ConsoleFilter.logs,
              isCompact: isCompact,
            ),
          ],
        );
      },
    );
  }

  Widget _chip({
    Key? chipKey,
    required String label,
    required ConsoleFilter filter,
    required bool isCompact,
    Color? highlightColor,
  }) {
    final bool isSelected = _activeFilter == filter;
    return ChoiceChip(
      key: chipKey,
      label: Text(
        label,
        style: const TextStyle(
          fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
      visualDensity: isCompact ? VisualDensity.compact : VisualDensity.standard,
      labelPadding: isCompact
          ? const EdgeInsets.symmetric(horizontal: LayoutConstants.spacingTiny)
          : null,
      selected: isSelected,
      selectedColor: highlightColor?.withValues(alpha: 0.2) ??
          ThemeConstants.primarySeedColor.withValues(alpha: 0.2),
      onSelected: (_) => setState(() => _activeFilter = filter),
    );
  }

  Widget _buildEmptyState(BuildContext context, ThemeData theme) {
    final String? activeCwd = widget.workspaceSnapshot?.activeCwd.trim();
    return Center(
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.check_circle_outline,
            size: LayoutConstants.iconSizeXLarge,
            color: theme.colorScheme.outline,
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            StringConstants.noLogsRecorded,
            style: theme.textTheme.bodyMedium?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          if (activeCwd != null && activeCwd.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              activeCwd,
              key: const Key(
                StudioConstants.studioActivityWorkspaceCwdLabelKey,
              ),
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildLogListView(BuildContext context, ThemeData theme, bool isDark) {
    return ListView.separated(
      itemCount: _filteredEvents.length,
      separatorBuilder: (_, __) => const Divider(height: 1.0),
      itemBuilder: (BuildContext context, int idx) {
        final WebViewObservationEvent ev = _filteredEvents[idx];
        return _buildEventTile(context, theme, ev, isDark);
      },
    );
  }

  Widget _buildEventTile(
    BuildContext context,
    ThemeData theme,
    WebViewObservationEvent ev,
    bool isDark,
  ) {
    final String timeStr = FormattingUtils.formatTimeOfDayUtc(
      DateTime.fromMillisecondsSinceEpoch(ev.timestampMs, isUtc: true),
    );

    if (ev is RuntimeErrorObservationEvent) {
      return _buildRuntimeErrorTile(theme, ev, timeStr);
    }
    if (ev is ConsoleLogObservationEvent) {
      return _buildConsoleLogTile(theme, ev, timeStr);
    }
    return _buildGenericEventTile(theme, ev, timeStr);
  }

  Widget _buildRuntimeErrorTile(
    ThemeData theme,
    RuntimeErrorObservationEvent ev,
    String timeStr,
  ) {
    return Container(
      color: ThemeConstants.budgetRedColor.withValues(alpha: 0.06),
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Row(
            children: <Widget>[
              Text(
                'ERROR [line ${ev.sourceLine}]',
                style: theme.textTheme.labelSmall?.copyWith(
                  color: ThemeConstants.budgetRedColor,
                  fontWeight: FontWeight.bold,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
              const Spacer(),
              Text(
                timeStr,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
              IconButton(
                icon: const Icon(Icons.copy, size: 14.0),
                tooltip: StringConstants.copyStackTrace,
                onPressed: () {
                  Clipboard.setData(ClipboardData(text: ev.stackTrace));
                },
              ),
            ],
          ),
          Text(
            ev.message,
            style: theme.textTheme.bodySmall?.copyWith(
              fontWeight: FontWeight.w600,
              color: ThemeConstants.budgetRedColor,
            ),
          ),
          if (ev.stackTrace.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              ev.stackTrace,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 10.0,
              ),
              maxLines: 3,
              overflow: TextOverflow.ellipsis,
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildConsoleLogTile(
    ThemeData theme,
    ConsoleLogObservationEvent ev,
    String timeStr,
  ) {
    return Padding(
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingTiny,
        horizontal: LayoutConstants.spacingSmall,
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Container(
            padding: const EdgeInsets.symmetric(horizontal: 4.0, vertical: 2.0),
            decoration: BoxDecoration(
              color: ev.level.color.withValues(alpha: 0.15),
              borderRadius: BorderRadius.circular(4.0),
            ),
            child: Text(
              ev.level.label,
              style: theme.textTheme.labelSmall?.copyWith(
                color: ev.level.color,
                fontWeight: FontWeight.bold,
                fontSize: 9.0,
              ),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              ev.message,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontSize: 11.0,
              ),
            ),
          ),
          Text(
            timeStr,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: 10.0,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildGenericEventTile(
    ThemeData theme,
    WebViewObservationEvent ev,
    String timeStr,
  ) {
    return Padding(
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      child: Row(
        children: <Widget>[
          Icon(
            Icons.info_outline,
            size: 14.0,
            color: theme.colorScheme.primary,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(child: Text(ev.summary, style: theme.textTheme.bodySmall)),
          Text(
            timeStr,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: 10.0,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }
}
