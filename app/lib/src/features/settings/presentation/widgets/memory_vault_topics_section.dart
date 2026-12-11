import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../rust/api/personal_assistant.dart';
import 'memory_vault_card_constants.dart';

/// Section displaying hybrid BM25 + RRF memory search and the list of on-demand
/// memory topics in `.flm/memory/*.md` with deletion controls.
class MemoryVaultTopicsSection extends StatelessWidget {
  final TextEditingController searchController;
  final ValueChanged<String> onSearchChanged;
  final String searchQuery;
  final List<MemorySearchHitDto> searchHits;
  final List<MemoryVaultTopicDto> topics;
  final ValueChanged<String> onDeleteTopic;
  final ValueChanged<String>? onSelectTopic;

  const MemoryVaultTopicsSection({
    super.key,
    required this.searchController,
    required this.onSearchChanged,
    required this.searchQuery,
    required this.searchHits,
    required this.topics,
    required this.onDeleteTopic,
    this.onSelectTopic,
  });

  Widget _buildSearchField() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final String searchHint =
            constraints.maxWidth < LayoutConstants.memoryVaultNarrowBreakpoint
                ? MemoryVaultCardConstants.searchNarrowHint
                : (constraints.maxWidth < LayoutConstants.memoryVaultBreakpoint
                    ? MemoryVaultCardConstants.searchCompactHint
                    : MemoryVaultCardConstants.searchHint);
        return TextField(
          key: const Key(
            ToolActionConstants.memoryVaultSearchFieldKey,
          ),
          controller: searchController,
          onChanged: onSearchChanged,
          decoration: InputDecoration(
            isDense: true,
            prefixIcon: const Icon(
              Icons.search_rounded,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            hintText: searchHint,
          ),
        );
      },
    );
  }

  List<Widget> _buildSearchHitsWidgets(ThemeData theme) {
    if (searchHits.isEmpty) {
      return <Widget>[
        Padding(
          padding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingSmall,
          ),
          child: Text(
            MemoryVaultCardConstants.emptySearchBanner(searchQuery),
            key: const Key(
              ToolActionConstants.memoryVaultEmptySearchBannerKey,
            ),
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontStyle: FontStyle.italic,
            ),
          ),
        ),
      ];
    }
    return <Widget>[
      for (int i = 0; i < searchHits.length; i++) ...<Widget>[
        if (i > 0) const Divider(height: LayoutConstants.resizeDividerWidth),
        ListTile(
          key: Key(
            '${ToolActionConstants.memoryVaultSearchHitPrefix}${searchHits[i].key}',
          ),
          dense: true,
          contentPadding: EdgeInsets.zero,
          onTap: onSelectTopic != null
              ? () => onSelectTopic!(searchHits[i].key)
              : null,
          title: Text(searchHits[i].key),
          subtitle: Text(
            searchHits[i].snippet,
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
          ),
        ),
      ],
    ];
  }

  List<Widget> _buildTopicsListWidgets(ThemeData theme) {
    if (topics.isEmpty) {
      return <Widget>[
        Padding(
          padding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingSmall,
          ),
          child: Text(
            MemoryVaultCardConstants.emptyTopicsBanner,
            key: const Key(
              ToolActionConstants.memoryVaultEmptyTopicsBannerKey,
            ),
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontStyle: FontStyle.italic,
            ),
          ),
        ),
      ];
    }
    return <Widget>[
      for (int i = 0; i < topics.length; i++) ...<Widget>[
        if (i > 0) const Divider(height: LayoutConstants.resizeDividerWidth),
        ListTile(
          key: Key(
            '${ToolActionConstants.memoryVaultTopicTilePrefix}${topics[i].key}',
          ),
          dense: true,
          contentPadding: EdgeInsets.zero,
          onTap: onSelectTopic != null
              ? () => onSelectTopic!(topics[i].key)
              : null,
          title: Text(topics[i].key),
          subtitle: Text(
            MemoryVaultCardConstants.formatTopicSubtitle(
              description: topics[i].description,
              relativePath: topics[i].relativePath,
              tags: topics[i].tags,
            ),
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
          ),
          trailing: IconButton(
            key: Key(
              '${ToolActionConstants.memoryVaultDeleteTopicPrefix}${topics[i].key}',
            ),
            icon: const Icon(
              Icons.delete_outline_rounded,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            tooltip: MemoryVaultCardConstants.deleteTopicTooltip,
            onPressed: () => onDeleteTopic(topics[i].key),
          ),
        ),
      ],
    ];
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _buildSearchField(),
        const SizedBox(height: LayoutConstants.spacingSmall),
        if (searchQuery.isNotEmpty)
          ..._buildSearchHitsWidgets(theme)
        else
          ..._buildTopicsListWidgets(theme),
      ],
    );
  }
}
