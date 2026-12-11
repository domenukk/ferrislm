import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';

/// Immutable domain model representing a salience-aware context compaction event.
class CompactionInfo {
  final int beforeTokens;
  final int afterTokens;
  final int evictedTurns;
  final int removedMessages;
  final int preservedBookmarksCount;
  final int preservedUserPromptsCount;
  final String summaryPreview;

  const CompactionInfo({
    required this.beforeTokens,
    required this.afterTokens,
    this.evictedTurns = 0,
    this.removedMessages = 0,
    this.preservedBookmarksCount = 0,
    this.preservedUserPromptsCount = 0,
    required this.summaryPreview,
  });

  /// Percentage token reduction rounded to the nearest integer.
  int get reductionPercentage {
    if (beforeTokens <= 0 || afterTokens >= beforeTokens) {
      return 0;
    }
    return (((beforeTokens - afterTokens) / beforeTokens) * 100).round();
  }

  /// Parses compaction metadata from a summary message string if present.
  static CompactionInfo? tryParseFromMessageContent(String content) {
    final trimmed = content.trim();
    final isCompactionSummary =
        trimmed.contains(StringConstants.contextCompactedTitle) ||
            trimmed.contains(StringConstants.tagPreservedBookmarks) ||
            trimmed.contains(StringConstants.tagPreservedUserPrompts) ||
            trimmed.startsWith(StringConstants.tagContextCompactedPrefix) ||
            trimmed.contains(StringConstants.headerPreviousSummaryPrefix) ||
            trimmed.contains(StringConstants.compactionTitleFallback) ||
            trimmed.startsWith(StringConstants.tagSummaryPrefix);
    if (!isCompactionSummary) {
      return null;
    }

    int beforeTokens = 0;
    int afterTokens = 0;
    final tokenMatch =
        RegExp(r'(\d[\d,]*)\s*(?:->|→)\s*(\d[\d,]*)').firstMatch(trimmed);
    if (tokenMatch != null) {
      beforeTokens =
          int.tryParse(tokenMatch.group(1)!.replaceAll(',', '')) ?? 0;
      afterTokens = int.tryParse(tokenMatch.group(2)!.replaceAll(',', '')) ?? 0;
    }

    int bookmarksCount = 0;
    final bmMatches = RegExp(r'<bookmark\b').allMatches(trimmed).length;
    if (bmMatches > 0) {
      bookmarksCount = bmMatches;
    } else {
      final bmChipMatch =
          RegExp(r'(\d+)\s*Bookmarks Preserved').firstMatch(trimmed);
      if (bmChipMatch != null) {
        bookmarksCount = int.tryParse(bmChipMatch.group(1)!) ?? 0;
      }
    }

    int promptsCount = 0;
    final promptMatches = RegExp(r'<user_prompt\b').allMatches(trimmed).length;
    if (promptMatches > 0) {
      promptsCount = promptMatches;
    } else {
      final promptChipMatch =
          RegExp(r'(\d+)\s*Key Prompts Retained').firstMatch(trimmed);
      if (promptChipMatch != null) {
        promptsCount = int.tryParse(promptChipMatch.group(1)!) ?? 0;
      }
    }

    // Clean up summary preview text for presentation
    String cleanPreview = trimmed;
    final headerPrefix = StringConstants.headerPreviousSummaryPrefix;
    if (cleanPreview.startsWith(headerPrefix)) {
      cleanPreview = cleanPreview.substring(headerPrefix.length).trim();
      if (cleanPreview.endsWith(']')) {
        cleanPreview =
            cleanPreview.substring(0, cleanPreview.length - 1).trim();
      }
    }

    return CompactionInfo(
      beforeTokens: beforeTokens,
      afterTokens: afterTokens,
      preservedBookmarksCount: bookmarksCount,
      preservedUserPromptsCount: promptsCount,
      summaryPreview: cleanPreview.isNotEmpty ? cleanPreview : trimmed,
    );
  }
}

/// Sleek inline card displayed when a salience-aware compaction event or summary
/// message (`⚡ Context Compacted`) occurs in the conversation timeline.
class CompactionCard extends StatefulWidget {
  final int beforeTokens;
  final int afterTokens;
  final int preservedBookmarksCount;
  final int preservedUserPromptsCount;
  final String summaryPreview;
  final bool initiallyExpanded;

  const CompactionCard({
    super.key,
    required this.beforeTokens,
    required this.afterTokens,
    required this.preservedBookmarksCount,
    required this.preservedUserPromptsCount,
    required this.summaryPreview,
    this.initiallyExpanded = false,
  });

  /// Constructs a [CompactionCard] from a [CompactionInfo] instance.
  factory CompactionCard.fromInfo({
    Key? key,
    required CompactionInfo info,
    bool initiallyExpanded = false,
  }) {
    return CompactionCard(
      key: key,
      beforeTokens: info.beforeTokens,
      afterTokens: info.afterTokens,
      preservedBookmarksCount: info.preservedBookmarksCount,
      preservedUserPromptsCount: info.preservedUserPromptsCount,
      summaryPreview: info.summaryPreview,
      initiallyExpanded: initiallyExpanded,
    );
  }

  @override
  State<CompactionCard> createState() => _CompactionCardState();
}

class _CompactionCardState extends State<CompactionCard> {
  late bool _isExpanded;

  @override
  void initState() {
    super.initState();
    _isExpanded = widget.initiallyExpanded;
  }

  int get _reductionPercentage {
    if (widget.beforeTokens <= 0 || widget.afterTokens >= widget.beforeTokens) {
      return 0;
    }
    return (((widget.beforeTokens - widget.afterTokens) / widget.beforeTokens) *
            100)
        .round();
  }

  void _toggleExpanded() {
    setState(() {
      _isExpanded = !_isExpanded;
    });
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool hasValidTokenDelta =
        widget.beforeTokens > 0 && widget.afterTokens > 0;
    final String tokenSavingsText =
        '${widget.beforeTokens}${StringConstants.tokenSavingsArrow}${widget.afterTokens} (-$_reductionPercentage%)';
    final bool hasPreservedChips = widget.preservedBookmarksCount > 0 ||
        widget.preservedUserPromptsCount > 0;

    return Card(
      elevation: 0,
      color: theme.colorScheme.surfaceContainerLow,
      margin: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingSmall,
      ),
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        side: BorderSide.none,
      ),
      child: InkWell(
        key: const Key('compaction_card_inkwell'),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        onTap: _toggleExpanded,
        child: Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Row(
                children: <Widget>[
                  Expanded(
                    child: Wrap(
                      spacing: LayoutConstants.spacingSmall,
                      runSpacing: LayoutConstants.spacingTiny,
                      crossAxisAlignment: WrapCrossAlignment.center,
                      children: <Widget>[
                        Row(
                          mainAxisSize: MainAxisSize.min,
                          children: <Widget>[
                            Icon(
                              Icons.bolt_rounded,
                              size: LayoutConstants.iconSizeSmall,
                              color: theme.colorScheme.primary,
                            ),
                            const SizedBox(width: LayoutConstants.spacingMicro),
                            Flexible(
                              child: Text(
                                StringConstants.cleanContextCompactedTitle,
                                style: theme.textTheme.titleSmall?.copyWith(
                                  fontWeight: FontWeight.bold,
                                  color: theme.colorScheme.primary,
                                ),
                              ),
                            ),
                          ],
                        ),
                        if (hasValidTokenDelta)
                          _buildBadge(
                            context,
                            text: tokenSavingsText,
                            backgroundColor: theme.colorScheme.primaryContainer,
                            foregroundColor:
                                theme.colorScheme.onPrimaryContainer,
                          ),
                      ],
                    ),
                  ),
                  Icon(
                    _isExpanded
                        ? Icons.expand_less_rounded
                        : Icons.expand_more_rounded,
                    size: LayoutConstants.iconSizeMedium,
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ],
              ),
              if (hasPreservedChips) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                Wrap(
                  spacing: LayoutConstants.spacingSmall,
                  runSpacing: LayoutConstants.spacingTiny,
                  children: <Widget>[
                    if (widget.preservedBookmarksCount > 0)
                      _buildChip(
                        context,
                        icon: Icons.bookmark_outline_rounded,
                        text:
                            '${widget.preservedBookmarksCount} ${StringConstants.bookmarksPreservedSuffix}',
                      ),
                    if (widget.preservedUserPromptsCount > 0)
                      _buildChip(
                        context,
                        icon: Icons.person_outline_rounded,
                        text:
                            '${widget.preservedUserPromptsCount} ${StringConstants.keyPromptsRetainedSuffix}',
                      ),
                  ],
                ),
              ],
              if (_isExpanded) ..._buildExpandedSummaryPreview(theme),
            ],
          ),
        ),
      ),
    );
  }

  List<Widget> _buildExpandedSummaryPreview(ThemeData theme) {
    return <Widget>[
      const SizedBox(height: LayoutConstants.spacingMedium),
      const Divider(height: 1.0),
      const SizedBox(height: LayoutConstants.spacingSmall),
      Text(
        StringConstants.summaryPreviewHeader,
        style: theme.textTheme.labelSmall?.copyWith(
          fontWeight: FontWeight.bold,
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
      const SizedBox(height: LayoutConstants.spacingTiny),
      Container(
        width: double.infinity,
        padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
        decoration: BoxDecoration(
          color:
              theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.4),
          borderRadius: BorderRadius.circular(
            LayoutConstants.radiusSmall,
          ),
        ),
        child: Text(
          widget.summaryPreview,
          style: theme.textTheme.bodySmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
          ),
        ),
      ),
    ];
  }

  Widget _buildBadge(
    BuildContext context, {
    required String text,
    required Color backgroundColor,
    required Color foregroundColor,
  }) {
    final theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: backgroundColor,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Text(
        text,
        style: theme.textTheme.labelSmall?.copyWith(
          color: foregroundColor,
          fontWeight: FontWeight.w600,
          fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
    );
  }

  Widget _buildChip(
    BuildContext context, {
    required IconData icon,
    required String text,
  }) {
    final theme = Theme.of(context);
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(alpha: 0.6),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            icon,
            size: LayoutConstants.iconSizeSmall,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingMicro),
          Flexible(
            child: Text(
              text,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
                fontWeight: FontWeight.w500,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
