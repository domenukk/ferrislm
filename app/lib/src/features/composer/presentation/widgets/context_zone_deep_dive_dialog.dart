import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/markdown/flm_markdown_view.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../../rust/api/diagnostics.dart';
import '../../models/context_budget.dart';
import 'attachment_dialog_helpers.dart';

/// View mode inside [ContextZoneDeepDiveDialog].
enum ContextDeepDiveViewMode {
  rendered('Rendered', Icons.article_outlined),
  source('Source', Icons.code_rounded);

  const ContextDeepDiveViewMode(this.label, this.icon);

  final String label;
  final IconData icon;
}

/// Interactive deep-dive dialog for inspecting the full content, token count, and UTF-8 byte size
/// of any context window zone (`System Prompt & Rules`, `Tool Schemas`, `Skills Catalog`,
/// `Memories & Workspace`, `Compaction Summary`, `Conversation & Tool Outputs`) or any individual
/// Tool schema or Skill (`SKILL.md`) on demand from the Rust `ContextPlanner`.
class ContextZoneDeepDiveDialog extends StatefulWidget {
  const ContextZoneDeepDiveDialog({
    super.key,
    required this.initialTarget,
    required this.fallbackTitle,
    required this.fallbackZoneBadge,
    required this.fallbackTokens,
    required this.fallbackBytes,
    required this.maxTokens,
    required this.supportsTools,
    this.subItems = const <ContextItemUsageEntry>[],
    this.fallbackBody,
  });

  final String initialTarget;
  final String fallbackTitle;
  final String fallbackZoneBadge;
  final int fallbackTokens;
  final int fallbackBytes;
  final int maxTokens;
  final bool supportsTools;
  final List<ContextItemUsageEntry> subItems;
  final String? fallbackBody;

  static const String _cachedZoneBadge = 'Cached';
  static const String _onDemandZoneBadge = 'On-demand';
  static const String _dynamicZoneBadge = 'Dynamic';

  /// Maps raw FFI or local zone badge identifiers to concise user-facing labels.
  static String normalizeZoneBadge(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) return _dynamicZoneBadge;
    final String lower = trimmed.toLowerCase();
    if (lower.contains('on-demand') || lower.contains('on demand')) {
      return _onDemandZoneBadge;
    }
    if (lower.contains('zone 0') ||
        lower.contains('pinned') ||
        lower.contains('cached')) {
      return _cachedZoneBadge;
    }
    if (lower.contains('zone') || lower.contains('dynamic')) {
      return _dynamicZoneBadge;
    }
    return trimmed;
  }

  static Future<void> showForZone(
    BuildContext context, {
    required ContextZoneCategory category,
    required BaselineContextBreakdown baseline,
    required int dynamicUsedTokens,
    required int maxTokens,
    String? fallbackBody,
  }) {
    final (int tokens, int bytes, List<ContextItemUsageEntry> items) =
        switch (category) {
      ContextZoneCategory.systemPrompt => (
          baseline.systemPromptTokens,
          baseline.systemPromptBytes,
          const <ContextItemUsageEntry>[],
        ),
      ContextZoneCategory.toolSchemas => (
          baseline.toolsTokens,
          baseline.toolsBytes,
          baseline.perToolEntries,
        ),
      ContextZoneCategory.skills => (
          baseline.skillsTokens,
          baseline.skillsBytes,
          baseline.perSkillEntries,
        ),
      ContextZoneCategory.memoriesAndWorkspace => (
          baseline.memoriesAndWorkspaceTokens,
          baseline.memoriesAndWorkspaceBytes,
          const <ContextItemUsageEntry>[],
        ),
      ContextZoneCategory.attachments => (
          baseline.attachmentsTokens,
          baseline.attachmentsBytes,
          const <ContextItemUsageEntry>[],
        ),
      ContextZoneCategory.rollingSummary => (
          baseline.summaryTokens,
          baseline.summaryBytes,
          const <ContextItemUsageEntry>[],
        ),
      ContextZoneCategory.dialogueAndOutputs ||
      ContextZoneCategory.composerDraft =>
        (
          dynamicUsedTokens,
          baseline.dialogueBytes,
          const <ContextItemUsageEntry>[],
        ),
    };
    final String zoneBadge =
        category.cachedInRadixKv ? _cachedZoneBadge : _dynamicZoneBadge;
    return _showDialog(
      context,
      ContextZoneDeepDiveDialog(
        initialTarget: category.drilldownTarget,
        fallbackTitle: category.label,
        fallbackZoneBadge: zoneBadge,
        fallbackTokens: tokens,
        fallbackBytes: bytes,
        maxTokens: maxTokens,
        supportsTools:
            baseline.toolsTokens > 0 || baseline.perToolEntries.isEmpty,
        subItems: items,
        fallbackBody: fallbackBody,
      ),
    );
  }

  static Future<void> showForItem(
    BuildContext context, {
    required ContextItemUsageEntry entry,
    required int maxTokens,
    required bool supportsTools,
  }) {
    final String zoneBadge =
        entry.cachedInZone0 ? _cachedZoneBadge : _dynamicZoneBadge;
    return _showDialog(
      context,
      ContextZoneDeepDiveDialog(
        initialTarget: entry.drilldownTarget,
        fallbackTitle: entry.name,
        fallbackZoneBadge: zoneBadge,
        fallbackTokens: entry.tokens,
        fallbackBytes: entry.bytes,
        maxTokens: maxTokens,
        supportsTools: supportsTools,
      ),
    );
  }

  static Future<void> _showDialog(
    BuildContext context,
    ContextZoneDeepDiveDialog dialog,
  ) {
    bool completed = false;
    Widget buildContent(BuildContext ctx) => ModalGateDisposeGuard(
          isCompleted: () => completed,
          child: Dialog(
            key: const Key('context_zone_deep_dive_dialog'),
            insetPadding: const EdgeInsets.all(LayoutConstants.spacingMedium),
            child: ConstrainedBox(
              constraints: const BoxConstraints(
                maxWidth: 760.0,
                maxHeight: 620.0,
              ),
              child: dialog,
            ),
          ),
        );
    // When already launched from inside a ModalGate modal (e.g. ContextInspectorSheet.show),
    // show directly so the drill-down opens immediately rather than queueing behind the sheet.
    final Future<void> routeFuture = ModalGate.activeModalCount > 0
        ? showDialog<void>(context: context, builder: buildContent)
        : ModalGate.show<void>(context: context, builder: buildContent);
    return routeFuture.whenComplete(() {
      completed = true;
    });
  }

  @override
  State<ContextZoneDeepDiveDialog> createState() =>
      _ContextZoneDeepDiveDialogState();
}

class _ContextZoneDeepDiveDialogState extends State<ContextZoneDeepDiveDialog> {
  static const Duration _copiedFeedbackDuration = Duration(milliseconds: 1500);

  late String _activeTarget;
  ContextDrilldownDetailDto? _detail;
  ContextDeepDiveViewMode _viewMode = ContextDeepDiveViewMode.rendered;
  bool _copied = false;
  Timer? _copiedResetTimer;

  @override
  void initState() {
    super.initState();
    _activeTarget = widget.initialTarget;
    _loadDrilldown(_activeTarget);
  }

  @override
  void dispose() {
    _copiedResetTimer?.cancel();
    super.dispose();
  }

  void _copyContent(String bodyToCopy) {
    unawaited(Clipboard.setData(ClipboardData(text: bodyToCopy)));
    _copiedResetTimer?.cancel();
    setState(() => _copied = true);
    _copiedResetTimer = Timer(_copiedFeedbackDuration, () {
      if (mounted) {
        setState(() => _copied = false);
      }
    });
  }

  void _loadDrilldown(String target) {
    final ContextDrilldownDetailDto? fetched = tryInspectContextDrilldownSync(
      target: target,
      maxContextTokens: widget.maxTokens > 0 ? widget.maxTokens : 131072,
      supportsTools: widget.supportsTools,
    );
    setState(() {
      _activeTarget = target;
      _detail = fetched;
    });
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ContextDrilldownDetailDto? detail = _detail;
    final String title = (detail != null && detail.title.isNotEmpty)
        ? detail.title
        : widget.fallbackTitle;
    final String zoneBadge = ContextZoneDeepDiveDialog.normalizeZoneBadge(
      (detail != null && detail.zoneBadge.isNotEmpty)
          ? detail.zoneBadge
          : widget.fallbackZoneBadge,
    );
    final int tokens = detail?.tokens ?? widget.fallbackTokens;
    final int bytes = detail?.bytes ?? widget.fallbackBytes;
    final double pct = widget.maxTokens > 0
        ? ((tokens / widget.maxTokens) * 100.0).clamp(0.0, 100.0)
        : 0.0;
    final String? providedFallback = _activeTarget == widget.initialTarget
        ? widget.fallbackBody?.trim()
        : null;
    final String bodyText = (detail != null && detail.body.trim().isNotEmpty)
        ? detail.body
        : (providedFallback != null && providedFallback.isNotEmpty)
            ? providedFallback
            : '_No content recorded in this zone yet._';

    return Padding(
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildHeaderRow(
            context,
            theme,
            title: title,
            zoneBadge: zoneBadge,
            tokens: tokens,
            bytes: bytes,
            pct: pct,
            bodyToCopy: bodyText,
          ),
          if (widget.subItems.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildSubItemSelectorRow(theme),
          ],
          const Divider(height: LayoutConstants.spacingMedium),
          Flexible(
            child: Container(
              decoration: BoxDecoration(
                color: theme.colorScheme.surfaceContainerLowest,
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusMedium,
                ),
              ),
              padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
              child: SingleChildScrollView(
                key: const Key('context_deep_dive_scroll_view'),
                child: _viewMode == ContextDeepDiveViewMode.source
                    ? FlmHighlightedCodeView(
                        code: bodyText,
                        filenameOrLang: detail?.syntax ?? 'markdown',
                        maxLinesBeforeCollapse: 1000,
                      )
                    : FlmMarkdownDocumentView(
                        markdown: bodyText,
                      ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildHeaderRow(
    BuildContext context,
    ThemeData theme, {
    required String title,
    required String zoneBadge,
    required int tokens,
    required int bytes,
    required double pct,
    required String bodyToCopy,
  }) {
    final String formattedBytes = formatCompactByteSize(bytes);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          children: <Widget>[
            Icon(
              Icons.troubleshoot_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(
              child: Text(
                title,
                key: const Key('context_deep_dive_title'),
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
            IconButton(
              key: const Key('context_deep_dive_copy_btn'),
              icon: Icon(
                _copied ? Icons.check_rounded : Icons.copy_rounded,
                size: 18.0,
                color: _copied ? ThemeConstants.budgetGreenColor : null,
              ),
              tooltip: _copied ? 'Copied' : 'Copy content',
              visualDensity: VisualDensity.compact,
              onPressed: () => _copyContent(bodyToCopy),
            ),
            IconButton(
              key: const Key('context_deep_dive_close_btn'),
              icon: const Icon(Icons.close_rounded, size: 18.0),
              tooltip: 'Close',
              visualDensity: VisualDensity.compact,
              onPressed: () => Navigator.of(context).maybePop(),
            ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        Wrap(
          spacing: LayoutConstants.spacingSmall,
          runSpacing: LayoutConstants.spacingTiny,
          crossAxisAlignment: WrapCrossAlignment.center,
          children: <Widget>[
            Container(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
                vertical: 2.0,
              ),
              decoration: BoxDecoration(
                color: zoneBadge == ContextZoneDeepDiveDialog._cachedZoneBadge
                    ? ThemeConstants.budgetGreenColor.withValues(alpha: 0.14)
                    : theme.colorScheme.surfaceContainerHighest,
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                zoneBadge,
                style: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w600,
                  color: zoneBadge == ContextZoneDeepDiveDialog._cachedZoneBadge
                      ? ThemeConstants.budgetGreenColor
                      : theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ),
            Container(
              key: const Key('context_deep_dive_metrics_pill'),
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingSmall,
                vertical: 2.0,
              ),
              decoration: BoxDecoration(
                color: theme.colorScheme.secondaryContainer,
                borderRadius: BorderRadius.circular(
                  LayoutConstants.radiusSmall,
                ),
              ),
              child: Text(
                '$tokens tok · $formattedBytes · ${pct.toStringAsFixed(1)}% of window',
                style: theme.textTheme.labelSmall?.copyWith(
                  fontWeight: FontWeight.w700,
                  color: theme.colorScheme.onSecondaryContainer,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ),
            Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                for (int i = 0;
                    i < ContextDeepDiveViewMode.values.length;
                    i++) ...<Widget>[
                  if (i > 0) const SizedBox(width: LayoutConstants.spacingTiny),
                  ChoiceChip(
                    key: Key(
                      'context_deep_dive_mode_${ContextDeepDiveViewMode.values[i].name}',
                    ),
                    visualDensity: VisualDensity.compact,
                    materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    side: BorderSide.none,
                    avatar: Icon(
                      ContextDeepDiveViewMode.values[i].icon,
                      size: 14.0,
                    ),
                    label: Text(
                      ContextDeepDiveViewMode.values[i].label,
                      style: theme.textTheme.labelSmall,
                    ),
                    selected: _viewMode == ContextDeepDiveViewMode.values[i],
                    onSelected: (bool selected) {
                      if (selected) {
                        setState(() {
                          _viewMode = ContextDeepDiveViewMode.values[i];
                        });
                      }
                    },
                  ),
                ],
              ],
            ),
          ],
        ),
      ],
    );
  }

  Widget _buildSubItemSelectorRow(ThemeData theme) {
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        children: <Widget>[
          Padding(
            padding: const EdgeInsets.only(right: LayoutConstants.spacingTiny),
            child: ChoiceChip(
              key: Key(
                'context_deep_dive_item_chip_${widget.initialTarget}',
              ),
              visualDensity: VisualDensity.compact,
              materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
              label: Text(
                'Overview (${widget.subItems.length})',
                style: theme.textTheme.labelSmall,
              ),
              selected: _activeTarget == widget.initialTarget,
              onSelected: (_) => _loadDrilldown(widget.initialTarget),
            ),
          ),
          for (final ContextItemUsageEntry entry in widget.subItems)
            Padding(
              padding:
                  const EdgeInsets.only(right: LayoutConstants.spacingTiny),
              child: ChoiceChip(
                key: Key(
                  'context_deep_dive_item_chip_${entry.drilldownTarget}',
                ),
                visualDensity: VisualDensity.compact,
                materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                label: Text(
                  entry.bytes > 0
                      ? '${entry.drilldownTarget} (${entry.tokens} tok · ${entry.formattedBytes})'
                      : '${entry.drilldownTarget} (${entry.tokens} tok)',
                  style: theme.textTheme.labelSmall,
                ),
                selected: _activeTarget == entry.drilldownTarget,
                onSelected: (_) => _loadDrilldown(entry.drilldownTarget),
              ),
            ),
        ],
      ),
    );
  }
}
