import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../model/models/model_item.dart';

/// Top header and capability badge for the multimodal attachment bottom sheet.
class AttachmentSheetHeader extends StatelessWidget {
  final ModelItem activeModel;
  final bool isNarrow;

  const AttachmentSheetHeader({
    super.key,
    required this.activeModel,
    required this.isNarrow,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool supportsVision = activeModel.supportsVision;

    final Widget capabilityBadge = Container(
      padding: const EdgeInsets.symmetric(
        horizontal: 8.0,
        vertical: 2.5,
      ),
      decoration: BoxDecoration(
        color: supportsVision
            ? ThemeConstants.primarySeedColor.withValues(alpha: 0.14)
            : theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(
          LayoutConstants.radiusPill,
        ),
      ),
      child: Text(
        supportsVision
            ? '${activeModel.name} · Vision + Audio'
            : activeModel.isNotInstalled
                ? 'Text & Speech-to-Text'
                : '${activeModel.name} · Text & STT',
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
        style: theme.textTheme.labelSmall?.copyWith(
          fontWeight: FontWeight.w600,
          color: supportsVision
              ? ThemeConstants.primarySeedColor
              : theme.colorScheme.onSurfaceVariant,
        ),
      ),
    );

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Center(
          child: Container(
            margin: const EdgeInsets.only(bottom: 6.0),
            width: 36.0,
            height: 4.0,
            decoration: BoxDecoration(
              color: theme.colorScheme.onSurfaceVariant.withValues(alpha: 0.35),
              borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
            ),
          ),
        ),
        Padding(
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
          ),
          child: isNarrow
              ? Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: <Widget>[
                    Row(
                      children: <Widget>[
                        Expanded(
                          child: Text(
                            StudioAndAttachmentStrings
                                .attachFileToConversationTitle,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                            style: theme.textTheme.titleMedium?.copyWith(
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ),
                        if (Navigator.of(context).canPop())
                          IconButton(
                            key: const Key('attachment_sheet_close_button'),
                            tooltip: 'Close',
                            visualDensity: VisualDensity.compact,
                            padding: EdgeInsets.zero,
                            constraints: const BoxConstraints.tightFor(
                              width: 28,
                              height: 28,
                            ),
                            icon: const Icon(Icons.close_rounded, size: 18),
                            onPressed: () => Navigator.of(context).maybePop(),
                          ),
                      ],
                    ),
                    const SizedBox(height: 4.0),
                    capabilityBadge,
                  ],
                )
              : Row(
                  mainAxisAlignment: MainAxisAlignment.spaceBetween,
                  children: <Widget>[
                    Expanded(
                      child: Row(
                        children: <Widget>[
                          Flexible(
                            child: Text(
                              StudioAndAttachmentStrings
                                  .attachFileToConversationTitle,
                              maxLines: 1,
                              overflow: TextOverflow.ellipsis,
                              style: theme.textTheme.titleMedium?.copyWith(
                                fontWeight: FontWeight.w600,
                              ),
                            ),
                          ),
                          const SizedBox(width: LayoutConstants.spacingSmall),
                          capabilityBadge,
                        ],
                      ),
                    ),
                    if (Navigator.of(context).canPop()) ...<Widget>[
                      const SizedBox(width: LayoutConstants.spacingSmall),
                      IconButton(
                        key: const Key('attachment_sheet_close_button'),
                        tooltip: 'Close',
                        visualDensity: VisualDensity.compact,
                        padding: EdgeInsets.zero,
                        constraints: const BoxConstraints.tightFor(
                          width: 28,
                          height: 28,
                        ),
                        icon: const Icon(Icons.close_rounded, size: 18),
                        onPressed: () => Navigator.of(context).maybePop(),
                      ),
                    ],
                  ],
                ),
        ),
        const SizedBox(height: 6.0),
        const Divider(height: 1.0),
      ],
    );
  }
}
