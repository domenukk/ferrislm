import 'dart:async';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/composer_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/markdown/rust_markdown_bridge.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/widgets/segmented_pill_gauge.dart';
import '../../../rust/api/diagnostics.dart';
import '../../chat/models/chat_message.dart';
import '../../chat/providers/chat_provider.dart';
import '../models/attachment_item.dart';
import '../models/context_budget.dart';
import '../providers/composer_provider.dart';
import 'widgets/attachment_dialog_helpers.dart';
import 'widgets/context_zone_deep_dive_dialog.dart';

final class _ZoneBreakdownRow {
  final ContextZoneCategory category;
  final int tokens;
  final int bytes;
  final Color color;

  const _ZoneBreakdownRow({
    required this.category,
    required this.tokens,
    required this.bytes,
    required this.color,
  });
}

/// Modal sheet allowing the user to inspect context window usage across zones,
/// view the active system prompt, tool schemas, skills, attachments, and conversation,
/// and trigger on-demand context compaction (`/compact`).
class ContextInspectorSheet extends ConsumerWidget {
  const ContextInspectorSheet({
    super.key,
    required this.budget,
    required this.dynamicUsedTokens,
    this.onTriggerCompaction,
    this.onClose,
    this.showTitleHeader = true,
    this.showTokenChipWhenHeaderHidden = true,
  });

  static const Key dragHandleKey = Key('context_inspector_drag_handle');
  static const Key viewSystemPromptButtonKey =
      Key('context_inspector_view_system_prompt_btn');
  static const Key viewConversationButtonKey =
      Key('context_inspector_view_turns_btn');
  static const Key usageGaugeKey = Key('context_inspector_usage_gauge');

  final ContextBudgetKnown budget;
  final int dynamicUsedTokens;
  final ValueChanged<CompactionOnDemandMode>? onTriggerCompaction;
  final VoidCallback? onClose;
  final bool showTitleHeader;
  final bool showTokenChipWhenHeaderHidden;

  static const double _compactionSingleRowBreakpoint = 520.0;
  static const double _narrowWidthBreakpoint = 500.0;
  static const double _gaugeHeight = 5.0;
  static const double _zoneDotSize = 7.0;

  static const String _viewSystemPromptLabel = 'System prompt';
  static const String _viewConversationLabel = 'Conversation';
  static const String inactiveToolsSubtitle =
      'Inactive until a tool-capable model is selected';
  static const String webOnDemandToolsSubtitle =
      'On-demand (up to 3 matching tools injected per turn)';
  static const String _browseOnDemandToolsLabel =
      'Browse on-demand browser tools';
  static const Key browseOnDemandToolsKey =
      Key('context_inspector_browse_on_demand_tools');

  /// Returns the Tool Schemas subtitle when `baseline.toolsTokens == 0`.
  static String resolveEmptyToolsSubtitle({
    required BaselineContextBreakdown baseline,
    required int maxTokens,
    bool isWebRuntime = kIsWeb,
  }) =>
      (isWebRuntime &&
              baseline.perToolEntries.isEmpty &&
              maxTokens > ComposerConstants.webOnDemandToolsContextFloorTokens)
          ? webOnDemandToolsSubtitle
          : inactiveToolsSubtitle;

  static Future<void> show(
    BuildContext context, {
    required ContextBudgetKnown budget,
    required int dynamicUsedTokens,
    ValueChanged<CompactionOnDemandMode>? onTriggerCompaction,
  }) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      builder: (BuildContext ctx) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: _DismissibleContextInspectorModal(
          budget: budget,
          dynamicUsedTokens: dynamicUsedTokens,
          onTriggerCompaction: onTriggerCompaction,
        ),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  /// Resolves [budget]'s baseline breakdown, enriching from the sync Rust bridge when empty.
  static BaselineContextBreakdown resolveEffectiveBaseline(
    ContextBudgetKnown budget,
  ) {
    final BaselineContextBreakdown current = budget.baseline;
    if (current.totalBaselineTokens > 0 ||
        current.perToolEntries.isNotEmpty ||
        current.perSkillEntries.isNotEmpty ||
        !RustMarkdownBridge.hasTerminalRpcBridge) {
      return current;
    }
    final Map<String, dynamic>? liveReport = tryInspectContextReportSync(
      maxContextTokens: budget.maxTokens,
      supportsTools: true,
    );
    if (liveReport == null) return current;
    return BaselineContextBreakdown.fromInspectorReportJson(
      liveReport,
      attachmentsTokens: current.attachmentsTokens,
      attachmentsBytes: current.attachmentsBytes,
    );
  }

  Color _colorForCategory(ThemeData theme, ContextZoneCategory category) =>
      switch (category) {
        ContextZoneCategory.systemPrompt => ThemeConstants.primarySeedColor,
        ContextZoneCategory.toolSchemas => theme.colorScheme.tertiary,
        ContextZoneCategory.skills => ThemeConstants.budgetGreenColor,
        ContextZoneCategory.memoriesAndWorkspace => theme.colorScheme.secondary,
        ContextZoneCategory.attachments => ThemeConstants.budgetAmberColor,
        ContextZoneCategory.rollingSummary => theme.colorScheme.outline,
        ContextZoneCategory.dialogueAndOutputs ||
        ContextZoneCategory.composerDraft =>
          theme.colorScheme.primary,
      };

  String? _buildFallbackBodyForZone(
    WidgetRef ref,
    ContextZoneCategory category,
  ) {
    if (category == ContextZoneCategory.dialogueAndOutputs) {
      final List<ChatMessage> messages = ref.read(chatProvider).messages;
      if (messages.isEmpty) return null;
      final StringBuffer buf = StringBuffer();
      for (int i = 0; i < messages.length; i++) {
        final ChatMessage msg = messages[i];
        if (i > 0) buf.writeln('\n---\n');
        buf.writeln('**${msg.role.name.toUpperCase()}**');
        buf.writeln(msg.content.trim());
      }
      return buf.toString();
    }
    if (category == ContextZoneCategory.attachments) {
      final List<AttachmentItem> attachments =
          ref.read(composerProvider).attachments;
      if (attachments.isEmpty) return null;
      return attachments
          .map(
            (AttachmentItem a) =>
                '- `${a.name}` (${formatCompactByteSize(a.sizeBytes)})',
          )
          .join('\n');
    }
    return null;
  }

  void _openZoneDeepDive(
    BuildContext context,
    WidgetRef ref, {
    required ContextZoneCategory category,
    required BaselineContextBreakdown baseline,
    required int maxTokens,
  }) {
    unawaited(
      ContextZoneDeepDiveDialog.showForZone(
        context,
        category: category,
        baseline: baseline,
        dynamicUsedTokens: dynamicUsedTokens,
        maxTokens: maxTokens,
        fallbackBody: _buildFallbackBodyForZone(ref, category),
      ),
    );
  }

  List<_ZoneBreakdownRow> _buildRows(
    ThemeData theme,
    BaselineContextBreakdown baseline,
  ) =>
      <_ZoneBreakdownRow>[
        _ZoneBreakdownRow(
          category: ContextZoneCategory.systemPrompt,
          tokens: baseline.systemPromptTokens,
          bytes: baseline.systemPromptBytes,
          color: _colorForCategory(theme, ContextZoneCategory.systemPrompt),
        ),
        _ZoneBreakdownRow(
          category: ContextZoneCategory.toolSchemas,
          tokens: baseline.toolsTokens,
          bytes: baseline.toolsBytes,
          color: _colorForCategory(theme, ContextZoneCategory.toolSchemas),
        ),
        _ZoneBreakdownRow(
          category: ContextZoneCategory.skills,
          tokens: baseline.skillsTokens,
          bytes: baseline.skillsBytes,
          color: _colorForCategory(theme, ContextZoneCategory.skills),
        ),
        _ZoneBreakdownRow(
          category: ContextZoneCategory.memoriesAndWorkspace,
          tokens: baseline.memoriesAndWorkspaceTokens,
          bytes: baseline.memoriesAndWorkspaceBytes,
          color: _colorForCategory(
            theme,
            ContextZoneCategory.memoriesAndWorkspace,
          ),
        ),
        if (baseline.attachmentsTokens > 0 || baseline.attachmentsBytes > 0)
          _ZoneBreakdownRow(
            category: ContextZoneCategory.attachments,
            tokens: baseline.attachmentsTokens,
            bytes: baseline.attachmentsBytes,
            color: _colorForCategory(theme, ContextZoneCategory.attachments),
          ),
        if (baseline.summaryTokens > 0 || baseline.summaryBytes > 0)
          _ZoneBreakdownRow(
            category: ContextZoneCategory.rollingSummary,
            tokens: baseline.summaryTokens,
            bytes: baseline.summaryBytes,
            color: _colorForCategory(theme, ContextZoneCategory.rollingSummary),
          ),
        _ZoneBreakdownRow(
          category: ContextZoneCategory.dialogueAndOutputs,
          tokens: dynamicUsedTokens,
          bytes: baseline.dialogueBytes,
          color: _colorForCategory(
            theme,
            ContextZoneCategory.dialogueAndOutputs,
          ),
        ),
      ];

  List<Widget> _buildSchemasAndSkillsTiles(
    BuildContext context,
    ThemeData theme,
    BaselineContextBreakdown baseline,
    int maxTokens,
    bool isNarrow,
  ) {
    final bool supportsTools =
        baseline.toolsTokens > 0 || baseline.perToolEntries.isEmpty;
    final String toolsTitleBytes = baseline.toolsBytes > 0
        ? ' · ${formatCompactByteSize(baseline.toolsBytes)}'
        : '';
    final String skillsTitleBytes = baseline.skillsBytes > 0
        ? ' · ${formatCompactByteSize(baseline.skillsBytes)}'
        : '';
    return <Widget>[
      ExpansionTile(
        initiallyExpanded: !isNarrow && baseline.toolsTokens > 0,
        shape: const Border(),
        collapsedShape: const Border(),
        visualDensity: VisualDensity.compact,
        tilePadding: const EdgeInsets.symmetric(horizontal: 4.0),
        childrenPadding: EdgeInsets.zero,
        title: Text(
          'Tool Schemas · ${baseline.toolsTokens} tok$toolsTitleBytes',
          style: theme.textTheme.titleSmall?.copyWith(
            fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
          ),
        ),
        subtitle: baseline.toolsTokens > 0
            ? null
            : Text(
                resolveEmptyToolsSubtitle(
                  baseline: baseline,
                  maxTokens: maxTokens,
                ),
              ),
        children: baseline.perToolEntries.isEmpty &&
                kIsWeb &&
                maxTokens > ComposerConstants.webOnDemandToolsContextFloorTokens
            ? <Widget>[
                ListTile(
                  key: browseOnDemandToolsKey,
                  dense: true,
                  visualDensity: VisualDensity.compact,
                  contentPadding: const EdgeInsets.symmetric(horizontal: 8.0),
                  leading: Icon(
                    Icons.handyman_outlined,
                    size: LayoutConstants.iconSizeSmallMedium,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  title: const Text(_browseOnDemandToolsLabel),
                  trailing: Icon(
                    Icons.chevron_right_rounded,
                    size: LayoutConstants.iconSizeSmallMedium,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  onTap: () => ContextZoneDeepDiveDialog.showForZone(
                    context,
                    category: ContextZoneCategory.toolSchemas,
                    baseline: baseline,
                    dynamicUsedTokens: dynamicUsedTokens,
                    maxTokens: maxTokens,
                  ),
                ),
              ]
            : baseline.perToolEntries
                .map(
                  (ContextItemUsageEntry entry) => ListTile(
                    key: Key('context_tool_item_${entry.drilldownTarget}'),
                    dense: true,
                    visualDensity: VisualDensity.compact,
                    contentPadding: const EdgeInsets.symmetric(horizontal: 8.0),
                    leading: Icon(
                      baseline.toolsTokens > 0
                          ? Icons.handyman_outlined
                          : Icons.radio_button_unchecked,
                      size: LayoutConstants.iconSizeSmallMedium,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                    title: Text(entry.name),
                    trailing: Text(
                      baseline.toolsTokens > 0
                          ? (entry.bytes > 0
                              ? '${entry.tokens} tok · ${entry.formattedBytes}'
                              : '${entry.tokens} tok')
                          : '0 tok (${entry.tokens} tok when active)',
                      style: theme.textTheme.labelMedium?.copyWith(
                        fontWeight: FontWeight.w700,
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                        color: baseline.toolsTokens > 0
                            ? null
                            : theme.colorScheme.onSurfaceVariant,
                      ),
                    ),
                    onTap: () => ContextZoneDeepDiveDialog.showForItem(
                      context,
                      entry: entry,
                      maxTokens: maxTokens,
                      supportsTools: supportsTools,
                    ),
                  ),
                )
                .toList(growable: false),
      ),
      if (baseline.perSkillEntries.isNotEmpty)
        ExpansionTile(
          initiallyExpanded: !isNarrow && baseline.skillsTokens > 0,
          shape: const Border(),
          collapsedShape: const Border(),
          visualDensity: VisualDensity.compact,
          tilePadding: const EdgeInsets.symmetric(horizontal: 4.0),
          childrenPadding: EdgeInsets.zero,
          title: Text(
            'Skills Catalog · ${baseline.skillsTokens} tok$skillsTitleBytes',
            style: theme.textTheme.titleSmall?.copyWith(
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
          children: baseline.perSkillEntries
              .map(
                (ContextItemUsageEntry entry) => ListTile(
                  key: Key('context_skill_item_${entry.drilldownTarget}'),
                  dense: true,
                  visualDensity: VisualDensity.compact,
                  contentPadding: const EdgeInsets.symmetric(horizontal: 8.0),
                  leading: Icon(
                    Icons.auto_awesome_outlined,
                    size: LayoutConstants.iconSizeSmallMedium,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                  title: Text(entry.name),
                  trailing: Text(
                    entry.bytes > 0
                        ? '${entry.tokens} tok · ${entry.formattedBytes}'
                        : '${entry.tokens} tok',
                    style: theme.textTheme.labelMedium?.copyWith(
                      fontWeight: FontWeight.w700,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                  onTap: () => ContextZoneDeepDiveDialog.showForItem(
                    context,
                    entry: entry,
                    maxTokens: maxTokens,
                    supportsTools: supportsTools,
                  ),
                ),
              )
              .toList(growable: false),
        ),
    ];
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final BaselineContextBreakdown baseline = resolveEffectiveBaseline(budget);
    final int totalUsed = baseline.totalBaselineTokens + dynamicUsedTokens;
    final int maxTokens = budget.maxTokens;
    final double ratio =
        maxTokens > 0 ? (totalUsed / maxTokens).clamp(0.0, 1.0) : 0.0;
    final double baselineRatio = maxTokens > 0
        ? (baseline.totalBaselineTokens / maxTokens).clamp(0.0, 1.0)
        : 0.0;
    final bool isNarrow =
        MediaQuery.sizeOf(context).width < _narrowWidthBreakpoint;
    final List<_ZoneBreakdownRow> rows = _buildRows(theme, baseline);
    final bool hasConversationMessages = dynamicUsedTokens > 0 ||
        ref.watch(chatProvider.select((s) => s.messages.isNotEmpty));

    return Material(
      color: theme.colorScheme.surface,
      child: Padding(
        padding: const EdgeInsets.symmetric(
          vertical: LayoutConstants.spacingTiny,
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            if (showTitleHeader || showTokenChipWhenHeaderHidden) ...<Widget>[
              buildHeaderRow(
                context,
                theme,
                totalUsed: totalUsed,
                maxTokens: maxTokens,
                ratio: ratio,
                showTitleHeader: showTitleHeader,
                onClose: onClose,
              ),
              const SizedBox(height: LayoutConstants.spacingTiny),
            ],
            SegmentedPillGauge(
              key: usageGaugeKey,
              height: _gaugeHeight,
              showLegend: false,
              totalCapacity: maxTokens > 0 ? maxTokens.toDouble() : null,
              segments: <SegmentedPillSegment>[
                for (final _ZoneBreakdownRow row in rows)
                  if (row.tokens > 0)
                    SegmentedPillSegment(
                      label: row.category.label,
                      value: row.tokens.toDouble(),
                      color: row.color,
                    ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Row(
              children: <Widget>[
                Expanded(
                  child: Text(
                    'Base ${baseline.totalBaselineTokens} tok'
                    '${baseline.totalBaselineBytes > 0 ? ' · ${formatCompactByteSize(baseline.totalBaselineBytes)}' : ''}'
                    ' (${(baselineRatio * 100).toStringAsFixed(1)}%)',
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      color: theme.colorScheme.onSurfaceVariant,
                      fontFeatures: const <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
                TextButton(
                  key: viewSystemPromptButtonKey,
                  style: TextButton.styleFrom(
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                    minimumSize: Size.zero,
                    padding: const EdgeInsets.symmetric(
                      horizontal: 6.0,
                      vertical: 2.0,
                    ),
                  ),
                  onPressed: () => _openZoneDeepDive(
                    context,
                    ref,
                    category: ContextZoneCategory.systemPrompt,
                    baseline: baseline,
                    maxTokens: maxTokens,
                  ),
                  child: const Text(
                    _viewSystemPromptLabel,
                    style: TextStyle(fontSize: 12.0),
                  ),
                ),
                if (hasConversationMessages)
                  TextButton(
                    key: viewConversationButtonKey,
                    style: TextButton.styleFrom(
                      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                      minimumSize: Size.zero,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 6.0,
                        vertical: 2.0,
                      ),
                    ),
                    onPressed: () => _openZoneDeepDive(
                      context,
                      ref,
                      category: ContextZoneCategory.dialogueAndOutputs,
                      baseline: baseline,
                      maxTokens: maxTokens,
                    ),
                    child: const Text(
                      _viewConversationLabel,
                      style: TextStyle(fontSize: 12.0),
                    ),
                  ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            _buildZoneBreakdownCard(
              context,
              ref,
              theme,
              baseline: baseline,
              rows: rows,
              maxTokens: maxTokens,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            ..._buildSchemasAndSkillsTiles(
              context,
              theme,
              baseline,
              maxTokens,
              isNarrow,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildCompressOnDemandSection(context, theme),
          ],
        ),
      ),
    );
  }

  /// Shared title bar with tabular usage chip and close button.
  static Widget buildHeaderRow(
    BuildContext context,
    ThemeData theme, {
    required int totalUsed,
    required int maxTokens,
    required double ratio,
    required bool showTitleHeader,
    VoidCallback? onClose,
  }) {
    final Widget tokenChip = Chip(
      visualDensity: VisualDensity.compact,
      materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
      side: BorderSide.none,
      backgroundColor:
          theme.colorScheme.surfaceContainerHigh.withValues(alpha: 0.72),
      label: Text(
        '$totalUsed / $maxTokens tok (${(ratio * 100).toStringAsFixed(1)}%)',
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.labelSmall?.copyWith(
          fontWeight: FontWeight.w700,
          fontFeatures: const <FontFeature>[
            FontFeature.tabularFigures(),
          ],
        ),
      ),
    );
    final VoidCallback effectiveClose =
        onClose ?? () => Navigator.of(context).maybePop();
    if (!showTitleHeader) {
      return Align(
        alignment: Alignment.centerLeft,
        child: tokenChip,
      );
    }
    final Widget closeButton = IconButton(
      icon: const Icon(Icons.close_rounded, size: 18.0),
      tooltip: 'Close',
      visualDensity: VisualDensity.compact,
      padding: EdgeInsets.zero,
      constraints: const BoxConstraints.tightFor(width: 32.0, height: 32.0),
      onPressed: effectiveClose,
    );
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final double maxChipWidth = (constraints.maxWidth * 0.56).clamp(
          120.0,
          360.0,
        );
        return Row(
          children: <Widget>[
            Expanded(
              child: FittedBox(
                fit: BoxFit.scaleDown,
                alignment: Alignment.centerLeft,
                child: Text(
                  StudioAndAttachmentStrings.contextInspectorTitle,
                  maxLines: 1,
                  style: theme.textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
              ),
            ),
            const SizedBox(width: 6.0),
            ConstrainedBox(
              constraints: BoxConstraints(maxWidth: maxChipWidth),
              child: tokenChip,
            ),
            closeButton,
          ],
        );
      },
    );
  }

  Widget _buildCompressOnDemandSection(BuildContext context, ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Text(
          'Compress On Demand',
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w700,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny + 2.0),
        _buildCompactionActions(context),
      ],
    );
  }

  Widget _buildCompactionActionButton(
    BuildContext context,
    CompactionOnDemandMode mode,
  ) {
    final VoidCallback effectiveClose =
        onClose ?? () => Navigator.of(context).maybePop();
    return ActionChip(
      visualDensity: VisualDensity.compact,
      materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
      side: BorderSide.none,
      labelPadding: const EdgeInsets.symmetric(horizontal: 4.0),
      avatar: const Icon(
        Icons.compress,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: FittedBox(
        fit: BoxFit.scaleDown,
        alignment: Alignment.centerLeft,
        child: Text(
          mode.title,
          maxLines: 1,
        ),
      ),
      tooltip: '${mode.subtitle} (${mode.slashCommand})',
      onPressed: () {
        onTriggerCompaction?.call(mode);
        effectiveClose();
      },
    );
  }

  Widget _buildCompactionActions(BuildContext context) {
    const List<CompactionOnDemandMode> modes = CompactionOnDemandMode.values;
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        if (constraints.maxWidth >= _compactionSingleRowBreakpoint) {
          return FittedBox(
            fit: BoxFit.scaleDown,
            alignment: Alignment.centerLeft,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                for (int i = 0; i < modes.length; i++) ...<Widget>[
                  if (i > 0)
                    const SizedBox(width: LayoutConstants.spacingSmall),
                  _buildCompactionActionButton(context, modes[i]),
                ],
              ],
            ),
          );
        }

        return Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            Row(
              children: <Widget>[
                Expanded(
                  child: _buildCompactionActionButton(context, modes[0]),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: _buildCompactionActionButton(context, modes[1]),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Row(
              children: <Widget>[
                Expanded(
                  child: _buildCompactionActionButton(context, modes[2]),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: _buildCompactionActionButton(context, modes[3]),
                ),
              ],
            ),
          ],
        );
      },
    );
  }

  Widget _buildZoneBreakdownCard(
    BuildContext context,
    WidgetRef ref,
    ThemeData theme, {
    required BaselineContextBreakdown baseline,
    required List<_ZoneBreakdownRow> rows,
    required int maxTokens,
  }) {
    return Container(
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerLow.withValues(alpha: 0.65),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingSmall,
          vertical: LayoutConstants.spacingTiny + 2.0,
        ),
        child: Column(
          children: rows.map((_ZoneBreakdownRow entry) {
            final double pct = maxTokens > 0
                ? ((entry.tokens / maxTokens) * 100.0).clamp(0.0, 100.0)
                : 0.0;
            final String valueLabel = entry.bytes > 0
                ? '${entry.tokens} tok · ${formatCompactByteSize(entry.bytes)} (${pct.toStringAsFixed(1)}%)'
                : '${entry.tokens} (${pct.toStringAsFixed(1)}%)';
            return InkWell(
              key: Key('context_zone_row_${entry.category.name}'),
              borderRadius: BorderRadius.circular(
                LayoutConstants.radiusSmall,
              ),
              onTap: () => _openZoneDeepDive(
                context,
                ref,
                category: entry.category,
                baseline: baseline,
                maxTokens: maxTokens,
              ),
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  vertical: 4.0,
                  horizontal: 4.0,
                ),
                child: Row(
                  children: <Widget>[
                    Container(
                      width: _zoneDotSize,
                      height: _zoneDotSize,
                      decoration: BoxDecoration(
                        color: entry.color,
                        shape: BoxShape.circle,
                      ),
                    ),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Expanded(
                      child: Text(
                        entry.category.label,
                        style: theme.textTheme.bodySmall,
                      ),
                    ),
                    const SizedBox(width: LayoutConstants.spacingSmall),
                    Text(
                      valueLabel,
                      style: theme.textTheme.labelSmall?.copyWith(
                        fontWeight: FontWeight.w700,
                        fontFeatures: const <FontFeature>[
                          FontFeature.tabularFigures(),
                        ],
                      ),
                    ),
                    const SizedBox(width: 2.0),
                    Icon(
                      Icons.chevron_right_rounded,
                      size: LayoutConstants.iconSizeSmall,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ],
                ),
              ),
            );
          }).toList(growable: false),
        ),
      ),
    );
  }
}

class _DismissibleContextInspectorModal extends StatefulWidget {
  final ContextBudgetKnown budget;
  final int dynamicUsedTokens;
  final ValueChanged<CompactionOnDemandMode>? onTriggerCompaction;

  const _DismissibleContextInspectorModal({
    required this.budget,
    required this.dynamicUsedTokens,
    this.onTriggerCompaction,
  });

  @override
  State<_DismissibleContextInspectorModal> createState() =>
      _DismissibleContextInspectorModalState();
}

class _DismissibleContextInspectorModalState
    extends State<_DismissibleContextInspectorModal> {
  static const double _desktopSheetMaxWidth = 680.0;
  static const double _tallViewportHeight = 760.0;
  static const double _initialSizeTall = 0.54;
  static const double _initialSizeCompact = 0.64;
  static const double _minSize = 0.0;
  static const double _maxSize = 0.92;
  static const double _dismissExtentThreshold = 0.24;
  static const double _handleDismissFractionOfInitial = 0.78;
  static const double _dismissVelocityPxPerSec = 280.0;
  static const double _handleBarWidth = 36.0;
  static const double _handleBarHeight = 4.0;
  static const double _handleTopPadding = 10.0;
  static const double _handleBottomPadding = 6.0;

  final DraggableScrollableController _sheetController =
      DraggableScrollableController();
  bool _dismissTriggered = false;

  @override
  void dispose() {
    _sheetController.dispose();
    super.dispose();
  }

  void _dismissOnce() {
    if (_dismissTriggered || !mounted) return;
    _dismissTriggered = true;
    Navigator.of(context).maybePop();
  }

  void _onHandleDragUpdate(DragUpdateDetails details, double viewportHeight) {
    if (_dismissTriggered ||
        !_sheetController.isAttached ||
        viewportHeight <= 0) {
      return;
    }
    final double deltaFraction =
        -(details.primaryDelta ?? 0.0) / viewportHeight;
    final double nextSize =
        (_sheetController.size + deltaFraction).clamp(_minSize, _maxSize);
    _sheetController.jumpTo(nextSize);
    if (nextSize <= _dismissExtentThreshold) {
      _dismissOnce();
    }
  }

  void _onHandleDragEnd(DragEndDetails details, double initialSize) {
    if (_dismissTriggered || !_sheetController.isAttached) return;
    final double velocity = details.primaryVelocity ?? 0.0;
    final double dismissCeiling = initialSize * _handleDismissFractionOfInitial;
    if (velocity > _dismissVelocityPxPerSec ||
        _sheetController.size <= dismissCeiling) {
      _dismissOnce();
      return;
    }
    final List<double> snaps = <double>[initialSize, _maxSize];
    double nearest = initialSize;
    double bestDist = (_sheetController.size - nearest).abs();
    for (final double snap in snaps) {
      final double dist = (_sheetController.size - snap).abs();
      if (dist < bestDist) {
        bestDist = dist;
        nearest = snap;
      }
    }
    unawaited(
      _sheetController.animateTo(
        nearest,
        duration: const Duration(milliseconds: 180),
        curve: Curves.easeOutCubic,
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final double viewportHeight = MediaQuery.sizeOf(context).height;
    final double initialSize = viewportHeight >= _tallViewportHeight
        ? _initialSizeTall
        : _initialSizeCompact;
    final BaselineContextBreakdown baseline =
        ContextInspectorSheet.resolveEffectiveBaseline(widget.budget);
    final int totalUsed =
        baseline.totalBaselineTokens + widget.dynamicUsedTokens;
    final int maxTokens = widget.budget.maxTokens;
    final double ratio =
        maxTokens > 0 ? (totalUsed / maxTokens).clamp(0.0, 1.0) : 0.0;

    return Align(
      alignment: Alignment.bottomCenter,
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: _desktopSheetMaxWidth),
        child: NotificationListener<DraggableScrollableNotification>(
          onNotification: (DraggableScrollableNotification notification) {
            if (notification.extent <= _dismissExtentThreshold) {
              _dismissOnce();
            }
            return false;
          },
          child: DraggableScrollableSheet(
            controller: _sheetController,
            expand: false,
            initialChildSize: initialSize,
            minChildSize: _minSize,
            maxChildSize: _maxSize,
            snap: true,
            snapSizes: <double>[initialSize, _maxSize],
            shouldCloseOnMinExtent: false,
            builder: (BuildContext _, ScrollController scrollController) =>
                Material(
              color: theme.colorScheme.surface,
              borderRadius: const BorderRadius.vertical(
                top: Radius.circular(LayoutConstants.radiusLarge),
              ),
              clipBehavior: Clip.antiAlias,
              child: SafeArea(
                top: false,
                child: Column(
                  children: <Widget>[
                    MouseRegion(
                      cursor: SystemMouseCursors.grab,
                      child: GestureDetector(
                        key: ContextInspectorSheet.dragHandleKey,
                        behavior: HitTestBehavior.opaque,
                        onVerticalDragUpdate: (DragUpdateDetails details) =>
                            _onHandleDragUpdate(details, viewportHeight),
                        onVerticalDragEnd: (DragEndDetails details) =>
                            _onHandleDragEnd(details, initialSize),
                        child: Padding(
                          padding: const EdgeInsets.fromLTRB(
                            LayoutConstants.spacingMedium,
                            _handleTopPadding,
                            LayoutConstants.spacingMedium,
                            _handleBottomPadding,
                          ),
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: <Widget>[
                              Center(
                                child: Container(
                                  width: _handleBarWidth,
                                  height: _handleBarHeight,
                                  decoration: BoxDecoration(
                                    color: theme.colorScheme.onSurfaceVariant
                                        .withValues(alpha: 0.36),
                                    borderRadius: BorderRadius.circular(
                                      LayoutConstants.radiusPill,
                                    ),
                                  ),
                                ),
                              ),
                              const SizedBox(
                                height: LayoutConstants.spacingSmall,
                              ),
                              ContextInspectorSheet.buildHeaderRow(
                                context,
                                theme,
                                totalUsed: totalUsed,
                                maxTokens: maxTokens,
                                ratio: ratio,
                                showTitleHeader: true,
                                onClose: _dismissOnce,
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                    Expanded(
                      child: SingleChildScrollView(
                        controller: scrollController,
                        padding: const EdgeInsets.fromLTRB(
                          LayoutConstants.spacingMedium,
                          0.0,
                          LayoutConstants.spacingMedium,
                          LayoutConstants.spacingMedium,
                        ),
                        child: ContextInspectorSheet(
                          budget: widget.budget,
                          dynamicUsedTokens: widget.dynamicUsedTokens,
                          onTriggerCompaction: widget.onTriggerCompaction,
                          onClose: _dismissOnce,
                          showTitleHeader: false,
                          showTokenChipWhenHeaderHidden: false,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
