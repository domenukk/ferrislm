import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import 'onboarding_svg_icons.dart';

/// Header above models that can be downloaded, with a shortcut to the Hugging Face browser.
class CategorizedModelListHeader extends StatelessWidget {
  const CategorizedModelListHeader({
    super.key,
    required this.onBrowseHub,
    this.showBrowseAction = true,
  });

  static const String _browseLabel = 'Browse Hub';

  final VoidCallback onBrowseHub;
  final bool showBrowseAction;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.only(bottom: LayoutConstants.spacingSmall),
      child: Row(
        children: <Widget>[
          Expanded(
            child: Text(
              ToolActionConstants.exampleModelsHeader,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.w700,
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
          if (showBrowseAction)
            Flexible(
              child: TextButton.icon(
                style: TextButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                ),
                icon: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.compass,
                  fallbackIcon: Icons.travel_explore_rounded,
                  size: 14.0,
                  color: theme.colorScheme.primary,
                ),
                label: const Text(
                  _browseLabel,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                ),
                onPressed: onBrowseHub,
              ),
            ),
        ],
      ),
    );
  }
}
