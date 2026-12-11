import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/storage_analyzer_workbench_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/utils/formatting_utils.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../models/storage_analyzer_models.dart';

/// Standalone interactive item card for [StorageAnalyzerWorkbench].
class StorageSpaceItemCard extends StatelessWidget {
  final StorageSpaceItem item;
  final bool isSelected;
  final ValueChanged<bool> onToggleSelect;
  final VoidCallback? onCompress;
  final VoidCallback? onDelete;

  const StorageSpaceItemCard({
    super.key,
    required this.item,
    required this.isSelected,
    required this.onToggleSelect,
    this.onCompress,
    this.onDelete,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Card(
      key: Key(StorageAnalyzerWorkbenchConstants.itemCardKey(item.id)),
      margin: EdgeInsets.zero,
      elevation: 0,
      color: isSelected
          ? theme.colorScheme.secondaryContainer.withValues(alpha: 0.65)
          : theme.colorScheme.surfaceContainerLow,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.circular(
          StorageAnalyzerWorkbenchConstants.itemCardRadius,
        ),
      ),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 6.0, vertical: 6.0),
        child: Row(
          children: <Widget>[
            SizedBox(
              width: StorageAnalyzerWorkbenchConstants.checkboxSize,
              height: StorageAnalyzerWorkbenchConstants.checkboxSize,
              child: Checkbox(
                key: Key(
                  StorageAnalyzerWorkbenchConstants.itemCheckboxKey(item.id),
                ),
                value: isSelected,
                visualDensity: VisualDensity.compact,
                materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                onChanged: (bool? checked) => onToggleSelect(checked ?? false),
              ),
            ),
            const SizedBox(width: 6.0),
            CircleAvatar(
              radius: StorageAnalyzerWorkbenchConstants.avatarRadius,
              backgroundColor: isSelected
                  ? item.category.accentColor.withValues(
                      alpha: StorageAnalyzerWorkbenchConstants
                          .avatarBackgroundAlpha,
                    )
                  : theme.colorScheme.surfaceContainerHighest
                      .withValues(alpha: 0.70),
              child: OnboardingSvgIcon(
                glyph: item.category.svgGlyph,
                fallbackIcon: item.category.icon,
                size: StorageAnalyzerWorkbenchConstants.avatarIconSize,
                color: isSelected
                    ? item.category.accentColor
                    : theme.colorScheme.onSurfaceVariant,
                isHighlighted: isSelected,
              ),
            ),
            const SizedBox(width: 8.0),
            Expanded(child: _buildDetailsColumn(context, theme)),
            if ((item.canCompress &&
                    item.reclaimableBytes > 0 &&
                    onCompress != null) ||
                (item.canDelete && onDelete != null))
              _buildActionsRow(theme),
          ],
        ),
      ),
    );
  }

  Widget _buildDetailsColumn(BuildContext context, ThemeData theme) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        Row(
          children: <Widget>[
            Expanded(
              child: Text(
                item.title,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodyMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                  fontSize: StorageAnalyzerWorkbenchConstants.itemTitleFontSize,
                ),
              ),
            ),
            const SizedBox(width: 6.0),
            Text(
              FormattingUtils.formatBytes(item.sizeBytes),
              maxLines: 1,
              style: theme.textTheme.bodySmall?.copyWith(
                fontWeight: FontWeight.bold,
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
            ),
          ],
        ),
        const SizedBox(height: 2.0),
        Row(
          children: <Widget>[
            Expanded(
              child: Text(
                StorageAnalyzerWorkbenchConstants.itemSubtitleText(
                  ageDays: item.ageDays,
                  subtitle: item.subtitle,
                  isOrphaned: item.isOrphaned,
                ),
                maxLines: MediaQuery.sizeOf(context).width <
                        LayoutConstants.phoneBreakpoint
                    ? 2
                    : 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                  fontSize:
                      StorageAnalyzerWorkbenchConstants.itemSubtitleFontSize,
                ),
              ),
            ),
            if (item.reclaimableBytes > 0) ...<Widget>[
              const SizedBox(width: 6.0),
              Text(
                item.reclaimableBytes == item.sizeBytes
                    ? StorageAnalyzerWorkbenchConstants.allFreeable
                    : '${FormattingUtils.formatBytes(item.reclaimableBytes)} ${StorageAnalyzerWorkbenchConstants.freeableSuffix}',
                maxLines: 1,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: const Color(
                    StorageAnalyzerWorkbenchConstants.fastReclaimableColorValue,
                  ),
                  fontSize: StorageAnalyzerWorkbenchConstants.freeableFontSize,
                ),
              ),
            ],
          ],
        ),
      ],
    );
  }

  Widget _buildActionsRow(ThemeData theme) {
    final ButtonStyle compactIconBtnStyle = IconButton.styleFrom(
      minimumSize: const Size(
        StorageAnalyzerWorkbenchConstants.itemCardTouchMinSize,
        StorageAnalyzerWorkbenchConstants.itemCardTouchMinSize,
      ),
      tapTargetSize: MaterialTapTargetSize.shrinkWrap,
      padding: const EdgeInsets.all(3.0),
    );
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (item.canCompress && item.reclaimableBytes > 0 && onCompress != null)
          IconButton(
            key: Key(
              StorageAnalyzerWorkbenchConstants.itemCompressButtonKey(item.id),
            ),
            tooltip: StorageAnalyzerWorkbenchConstants.compressTooltip,
            style: compactIconBtnStyle,
            icon: const Icon(
              Icons.compress_rounded,
              size: StorageAnalyzerWorkbenchConstants.buttonIconSize,
            ),
            onPressed: onCompress,
          ),
        if (item.canDelete && onDelete != null)
          IconButton(
            key: Key(
              StorageAnalyzerWorkbenchConstants.itemDeleteButtonKey(item.id),
            ),
            tooltip: StorageAnalyzerWorkbenchConstants.deleteItemTooltip,
            style: compactIconBtnStyle,
            icon: Icon(
              Icons.delete_outline_rounded,
              size: StorageAnalyzerWorkbenchConstants.buttonIconSize,
              color: theme.colorScheme.error,
            ),
            onPressed: onDelete,
          ),
      ],
    );
  }
}
