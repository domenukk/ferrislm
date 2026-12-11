import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/swarm_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:flutter/material.dart';

class CollapsibleSwarmTranscriptCard extends StatelessWidget {
  final String role;
  final String summary;
  final List<String> artifactRefs;
  final int totalCostTokens;
  final double tokensPerSecond;

  const CollapsibleSwarmTranscriptCard({
    super.key,
    required this.role,
    required this.summary,
    required this.artifactRefs,
    required this.totalCostTokens,
    required this.tokensPerSecond,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Card(
      clipBehavior: Clip.antiAlias,
      elevation: 0,
      color: theme.colorScheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      ),
      child: ExpansionTile(
        shape: const Border(),
        collapsedShape: const Border(),
        title: Text(
          role.toLowerCase().startsWith('primary')
              ? '$role${StringConstants.subagentSummarySuffix}'
              : '${StringConstants.subagentSummaryPrefix}$role${StringConstants.subagentSummarySuffix}',
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        subtitle: Padding(
          padding: const EdgeInsets.only(top: 2),
          child: Text(
            SwarmConstants.formatTranscriptSubtitle(
              totalCostTokens: totalCostTokens,
              tokensPerSecond: tokensPerSecond,
            ),
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ),
        children: <Widget>[
          _buildExpandedDetails(theme),
        ],
      ),
    );
  }

  Widget _buildExpandedDetails(ThemeData theme) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(
        LayoutConstants.spacingMedium,
        0,
        LayoutConstants.spacingMedium,
        LayoutConstants.spacingMedium,
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const Divider(height: 1),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Text(
            StringConstants.summary,
            style: theme.textTheme.labelMedium?.copyWith(
              fontWeight: FontWeight.bold,
              color: theme.colorScheme.primary,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingTiny),
          Text(
            summary,
            style: theme.textTheme.bodySmall?.copyWith(height: 1.4),
          ),
          if (artifactRefs.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingMedium),
            Text(
              StudioAndAttachmentStrings.artifactsProduced,
              style: theme.textTheme.labelMedium?.copyWith(
                fontWeight: FontWeight.bold,
                color: theme.colorScheme.primary,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Wrap(
              spacing: LayoutConstants.spacingSmall,
              runSpacing: LayoutConstants.spacingTiny,
              children: artifactRefs
                  .map((String ref) => _buildArtifactChip(theme, ref))
                  .toList(),
            ),
          ],
        ],
      ),
    );
  }

  Widget _buildArtifactChip(ThemeData theme, String ref) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: 4,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          Icon(
            Icons.insert_drive_file_outlined,
            size: 13,
            color: theme.colorScheme.primary,
          ),
          const SizedBox(width: 4),
          Flexible(
            child: Text(
              ref,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
