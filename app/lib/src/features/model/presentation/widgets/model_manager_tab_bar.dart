import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import 'onboarding_svg_icons.dart';

/// Segmented choice-chip tab selector for switching between Installed models
/// and the Hugging Face Hub Explorer.
class ModelManagerTabBar extends StatelessWidget {
  static const double _barBgAlpha = 0.72;
  static const double _selectedBgAlpha = 0.14;
  static const double _compactBreakpoint = 440.0;

  const ModelManagerTabBar({
    super.key,
    required this.showHubExplorer,
    required this.onTabSelected,
  });

  final bool showHubExplorer;
  final ValueChanged<bool> onTabSelected;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isCompact =
        MediaQuery.sizeOf(context).width < _compactBreakpoint;
    return Align(
      alignment: Alignment.centerLeft,
      child: Container(
        padding: EdgeInsets.all(isCompact ? 3.0 : 4.0),
        decoration: BoxDecoration(
          color: theme.colorScheme.surfaceContainerLow
              .withValues(alpha: _barBgAlpha),
          borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            _buildTabItem(
              theme: theme,
              key: const Key('model_manager_tab_installed'),
              glyph: OnboardingSvgGlyph.modelsCube,
              label: 'My models',
              selected: !showHubExplorer,
              isCompact: isCompact,
              flexible: false,
              onTap: () => onTabSelected(false),
            ),
            SizedBox(width: isCompact ? 3.0 : 4.0),
            _buildTabItem(
              theme: theme,
              key: const Key('model_manager_tab_hub_explorer'),
              glyph: OnboardingSvgGlyph.huggingFaceHub,
              label: 'Browse Hugging Face',
              selected: showHubExplorer,
              isCompact: isCompact,
              onTap: () => onTabSelected(true),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildTabItem({
    required ThemeData theme,
    required Key key,
    required OnboardingSvgGlyph glyph,
    required String label,
    required bool selected,
    required bool isCompact,
    required VoidCallback onTap,
    bool flexible = true,
  }) {
    final Color itemColor = selected
        ? theme.colorScheme.primary
        : theme.colorScheme.onSurfaceVariant;
    final Widget pill = Semantics(
      button: true,
      selected: selected,
      label: label,
      child: InkWell(
        key: key,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
        onTap: onTap,
        child: Container(
          padding: EdgeInsets.symmetric(
            horizontal: isCompact ? 8.0 : 12.0,
            vertical: isCompact ? 7.0 : 8.0,
          ),
          decoration: BoxDecoration(
            color: selected
                ? theme.colorScheme.primary.withValues(alpha: _selectedBgAlpha)
                : Colors.transparent,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusPill),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            mainAxisAlignment: MainAxisAlignment.center,
            children: <Widget>[
              OnboardingSvgIcon(
                glyph: glyph,
                size: isCompact ? 13.0 : 14.0,
                color: itemColor,
                isHighlighted: selected,
              ),
              SizedBox(width: isCompact ? 4.0 : 6.0),
              Flexible(
                child: Text(
                  label,
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: (isCompact
                          ? theme.textTheme.labelSmall?.copyWith(fontSize: 11.5)
                          : theme.textTheme.labelMedium)
                      ?.copyWith(
                    fontWeight: selected ? FontWeight.w700 : FontWeight.w500,
                    color: itemColor,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
    return flexible ? Flexible(fit: FlexFit.loose, child: pill) : pill;
  }
}
