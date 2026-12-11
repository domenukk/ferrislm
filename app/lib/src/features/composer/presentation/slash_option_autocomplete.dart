import 'dart:math' as math;
import 'dart:ui' show FlutterView;

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../domain/composer_ghost_completion.dart';
import '../models/slash_command_options.dart';
import 'widgets/composer_popup_dismiss_button.dart';
import 'widgets/swipe_right_to_accept_row.dart';

/// Interactive Stage-2 sub-option autocomplete popover rendered above `ChatComposer`
/// when a user types or accepts an enumerated slash command (e.g. `/compact `, `/bookmark `).
class SlashOptionAutocomplete extends StatelessWidget {
  static const Key popupKey = Key('slash_option_autocomplete');

  /// Touch-only header `×` that dismisses the Stage-2 option popover.
  static const Key dismissButtonKey = Key('slash_option_autocomplete_dismiss');

  /// Highlighted-row monospace `→` accept cue key.
  static const Key acceptCueKey = Key('slash_option_row_accept_cue');

  /// Deterministic per-row widget key (`slash_option_item_$index`).
  static Key itemKeyFor(int index) => Key('slash_option_item_$index');

  /// Fixed base height of a single option row so subtitles never clip.
  static const double rowExtent = 46.0;

  /// Vertical padding above and below the scrollable option rows.
  static const double verticalListPadding = LayoutConstants.spacingTiny;

  /// Maximum number of full rows visible without scrolling.
  static const int maxVisibleRows = 4;

  /// Slim header height matching `SlashCommandAutocomplete`.
  static const double headerHeight = 26.0;

  /// Maximum total popup height including header and 4 full rows.
  static const double maxPopupHeight = 224.0;

  static const double _reservedViewportHeight = 224.0;
  static const double _selectedRowOpacity = 0.38;
  static const double _headerIconSize = 13.0;
  static const double _headerIconGap = 6.0;
  static const double _headerBackgroundAlpha = 0.36;
  static const double _headerTitleAlpha = 0.86;
  static const double _headerCountFontSize = 10.5;
  static const double _headerCountAlpha = 0.78;
  static const double _rowVerticalPadding = 5.0;
  static const double _rowLineHeight = 1.2;
  static const double _titleSubtitleGap = 1.0;
  static const double _optionValueFontSize = 13.0;
  static const double _optionValueMaxWidth = 128.0;
  static const double _optionTitleGap = 8.0;
  static const double _optionTitleFontSize = 11.5;
  static const double _optionTitleAlpha = 0.76;
  static const double _subtitleFontSize = 11.5;
  static const double _acceptCueGap = 6.0;
  static const double _acceptCueFontSize = 11.5;
  static const double _acceptCueAlpha = 0.78;
  static const double _popupElevation = 6.0;

  final String parentCommand;
  final List<SlashCommandOption> options;
  final int selectedIndex;
  final ValueChanged<SlashCommandOption> onSelect;
  final VoidCallback? onDismiss;

  const SlashOptionAutocomplete({
    super.key = popupKey,
    required this.parentCommand,
    required this.options,
    required this.selectedIndex,
    required this.onSelect,
    this.onDismiss,
  });

  Widget _buildHeader(ThemeData theme, double scaledHeaderHeight) {
    final VoidCallback? dismiss = onDismiss;
    final bool showDismiss = dismiss != null &&
        ComposerPopupDismissButton.isTouchPlatform(theme.platform);
    return Container(
      height: scaledHeaderHeight,
      padding: EdgeInsets.only(
        left: LayoutConstants.spacingMedium,
        right: showDismiss ? 0.0 : LayoutConstants.spacingMedium,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: _headerBackgroundAlpha,
        ),
        borderRadius: const BorderRadius.vertical(
          top: Radius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      child: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.slashCommand,
            fallbackIcon: Icons.terminal_rounded,
            size: _headerIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: _headerIconGap),
          Expanded(
            child: Text(
              parentCommand,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontWeight: FontWeight.w700,
                color: theme.colorScheme.onSurface.withValues(
                  alpha: _headerTitleAlpha,
                ),
              ),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Text(
            '${options.length}',
            maxLines: 1,
            style: theme.textTheme.labelSmall?.copyWith(
              fontSize: _headerCountFontSize,
              fontWeight: FontWeight.w600,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              color: theme.colorScheme.onSurfaceVariant.withValues(
                alpha: _headerCountAlpha,
              ),
            ),
          ),
          if (showDismiss)
            ComposerPopupDismissButton(
              key: dismissButtonKey,
              onDismiss: dismiss,
              height: scaledHeaderHeight,
            ),
        ],
      ),
    );
  }

  Widget _buildOptionRow(
    ThemeData theme,
    int index,
    SlashCommandOption option,
    bool isSelected,
  ) {
    return SwipeRightToAcceptRow(
      onAccept: () => onSelect(option),
      child: Semantics(
        button: true,
        selected: isSelected,
        child: Material(
          key: itemKeyFor(index),
          color: isSelected
              ? theme.colorScheme.primaryContainer.withValues(
                  alpha: _selectedRowOpacity,
                )
              : Colors.transparent,
          child: InkWell(
            onTap: () => onSelect(option),
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingMedium,
                vertical: _rowVerticalPadding,
              ),
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                crossAxisAlignment: CrossAxisAlignment.start,
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.center,
                    children: <Widget>[
                      ConstrainedBox(
                        constraints: const BoxConstraints(
                          maxWidth: _optionValueMaxWidth,
                        ),
                        child: Text(
                          option.value,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.bodyMedium?.copyWith(
                            fontSize: _optionValueFontSize,
                            height: _rowLineHeight,
                            fontWeight:
                                isSelected ? FontWeight.w800 : FontWeight.w700,
                            fontFamily: ThemeConstants.monospaceFontFamily,
                            fontFamilyFallback:
                                ThemeConstants.monospaceFontFallback,
                          ),
                        ),
                      ),
                      const SizedBox(width: _optionTitleGap),
                      Expanded(
                        child: Text(
                          option.title,
                          maxLines: 1,
                          overflow: TextOverflow.ellipsis,
                          style: theme.textTheme.bodySmall?.copyWith(
                            fontSize: _optionTitleFontSize,
                            height: _rowLineHeight,
                            fontWeight: FontWeight.w500,
                            color: theme.colorScheme.onSurfaceVariant
                                .withValues(alpha: _optionTitleAlpha),
                          ),
                        ),
                      ),
                      if (isSelected) ...<Widget>[
                        const SizedBox(width: _acceptCueGap),
                        Text(
                          ComposerGhostCompletion.acceptCueGlyph,
                          key: acceptCueKey,
                          style: theme.textTheme.labelSmall?.copyWith(
                            fontFamily: ThemeConstants.monospaceFontFamily,
                            fontFamilyFallback:
                                ThemeConstants.monospaceFontFallback,
                            fontSize: _acceptCueFontSize,
                            height: _rowLineHeight,
                            fontWeight: FontWeight.w700,
                            color: theme.colorScheme.primary.withValues(
                              alpha: _acceptCueAlpha,
                            ),
                          ),
                        ),
                      ],
                    ],
                  ),
                  const SizedBox(height: _titleSubtitleGap),
                  Text(
                    option.description,
                    maxLines: 1,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.bodySmall?.copyWith(
                      fontSize: _subtitleFontSize,
                      height: _rowLineHeight,
                      color: theme.colorScheme.onSurfaceVariant,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    if (options.isEmpty) return const SizedBox.shrink();
    final int clampedSelected = selectedIndex.clamp(0, options.length - 1);
    final FlutterView? flutterView = View.maybeOf(context);
    final double rawViewInsetBottom = flutterView != null
        ? flutterView.viewInsets.bottom / flutterView.devicePixelRatio
        : 0.0;
    final double effectiveKeyboardInset = math.max(
      MediaQuery.viewInsetsOf(context).bottom,
      rawViewInsetBottom,
    );
    final TextScaler textScaler = MediaQuery.textScalerOf(context);
    final double textScale = math.max(
      1.0,
      textScaler.scale(_optionValueFontSize) / _optionValueFontSize,
    );
    final double scaledRowExtent = (rowExtent * textScale).ceilToDouble();
    final double scaledHeaderHeight = (headerHeight * textScale).ceilToDouble();
    final double scaledMaxPopupHeight = math.max(
      maxPopupHeight,
      scaledHeaderHeight +
          (maxVisibleRows * scaledRowExtent) +
          (verticalListPadding * 2),
    );
    final double usableHeight = MediaQuery.sizeOf(context).height -
        effectiveKeyboardInset -
        MediaQuery.paddingOf(context).vertical;
    final int dynamicMaxRows =
        ((usableHeight - _reservedViewportHeight) / scaledRowExtent)
            .floor()
            .clamp(1, maxVisibleRows);
    final int visibleRows = options.length.clamp(1, dynamicMaxRows);

    return Material(
      elevation: _popupElevation,
      borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      color: theme.colorScheme.surfaceContainerHigh,
      child: Container(
        constraints: BoxConstraints(maxHeight: scaledMaxPopupHeight),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildHeader(theme, scaledHeaderHeight),
            SizedBox(
              height: visibleRows * scaledRowExtent + (verticalListPadding * 2),
              child: ListView.builder(
                padding: const EdgeInsets.symmetric(
                  vertical: verticalListPadding,
                ),
                itemExtent: scaledRowExtent,
                itemCount: options.length,
                itemBuilder: (BuildContext _, int index) => _buildOptionRow(
                  theme,
                  index,
                  options[index],
                  index == clampedSelected,
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
