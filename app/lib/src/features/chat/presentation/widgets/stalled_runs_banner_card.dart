import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';

/// Stalled run summary item rendered in [`StalledRunsBannerCard`] (`L53.4`).
@immutable
class StalledRunBannerItem {
  const StalledRunBannerItem({
    required this.runId,
    required this.conversationTitle,
    required this.lifecycleState,
  });

  final String runId;
  final String conversationTitle;
  final String lifecycleState;
}

/// One-tap `"Resume All Stalled Chats"` banner widget (`StalledRunsBannerCard`, `L53.4`).
class StalledRunsBannerCard extends StatelessWidget {
  const StalledRunsBannerCard({
    required this.stalledRuns,
    required this.onResumeAll,
    super.key,
  });

  final List<StalledRunBannerItem> stalledRuns;
  final VoidCallback onResumeAll;

  @override
  Widget build(BuildContext context) {
    if (stalledRuns.isEmpty) {
      return const SizedBox.shrink();
    }
    final ThemeData theme = Theme.of(context);
    final String buttonText = StringConstants.resumeAllStalledChats;
    final String bannerTitle =
        '${StringConstants.stalledRunsBannerTitle}${ToolActionConstants.openParenthesis}${stalledRuns.length}${ToolActionConstants.closeParenthesis}';

    return Card(
      margin: const EdgeInsets.all(LayoutConstants.spacingSmall),
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            final bool isNarrow =
                constraints.maxWidth < LayoutConstants.bannerStackBreakpoint;
            if (isNarrow) {
              return Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Row(
                    children: <Widget>[
                      const Icon(
                        Icons.restore_rounded,
                        size: LayoutConstants.iconSizeMedium,
                      ),
                      const SizedBox(width: LayoutConstants.spacingSmall),
                      Expanded(
                        child: Text(
                          bannerTitle,
                          style: theme.textTheme.titleSmall,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: LayoutConstants.spacingSmall),
                  FilledButton.icon(
                    key: const Key(
                        ToolActionConstants.resumeAllStalledButtonKey),
                    onPressed: onResumeAll,
                    icon: const Icon(
                      Icons.play_arrow_rounded,
                      size: LayoutConstants.iconSizeSmall,
                    ),
                    label: Text(buttonText),
                  ),
                ],
              );
            }
            return Row(
              children: <Widget>[
                const Icon(
                  Icons.restore_rounded,
                  size: LayoutConstants.iconSizeMedium,
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Expanded(
                  child: Text(
                    bannerTitle,
                    style: theme.textTheme.titleSmall,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                FilledButton.icon(
                  key: const Key(ToolActionConstants.resumeAllStalledButtonKey),
                  onPressed: onResumeAll,
                  icon: const Icon(
                    Icons.play_arrow_rounded,
                    size: LayoutConstants.iconSizeSmall,
                  ),
                  label: Text(buttonText),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}
