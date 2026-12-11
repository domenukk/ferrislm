import 'dart:math' as math;
import 'dart:ui' show FlutterView;

import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/theme_constants.dart';
import '../../../core/constants/tool_action_constants.dart';
import '../domain/composer_ghost_completion.dart';
import '../models/slash_command.dart';
import '../models/slash_command_options.dart';
import 'composer_overlay_types.dart';
import 'slash_command_autocomplete.dart';
import 'slash_option_autocomplete.dart';
import 'widgets/composer_popup_dismiss_button.dart';
import 'widgets/swipe_right_to_accept_row.dart';

/// Unified floating overlay hosting `/` slash command and `@` mention popups above `ChatComposer` (`L133.C.1`).
class ComposerOverlayPopups extends StatelessWidget {
  static const Key overlayKey = Key('composer_overlay_popups');
  static const Key atMentionPopupKey =
      Key(ComposerAndCardActionConstants.composerAtMentionPopupKey);
  static const Key mentionAcceptCueKey = Key('composer_mention_row_accept_cue');

  /// Touch-only header `×` dismissing the `@` mention popup.
  static const Key mentionDismissButtonKey =
      Key('composer_mention_popup_dismiss');

  /// Maximum width of the floating autocomplete popover on wide viewports (`>= 600 dp`).
  static const double widePopupMaxWidth = 408.0;

  /// Horizontal margin applied on wide viewports to align with `ComposerInputCapsule`.
  static const double wideHorizontalInset = LayoutConstants.spacingMedium;

  /// Horizontal margin applied on compact phone viewports (`< 600 dp`) to hug the capsule.
  static const double compactHorizontalInset = LayoutConstants.spacingSmall;

  static const double _compactInsetDivisor = 4.0;
  static const double _doubleInsetFactor = 2.0;

  /// Computes responsive `(leftOffset, popupWidth)` for the active autocomplete popover.
  ///
  /// On wide viewports (`>= phoneBreakpoint`), constrains width to [widePopupMaxWidth]
  /// and anchors the popover horizontally near [anchorOffsetX], clamped within the
  /// container's horizontal bounds. On compact phone viewports (`< phoneBreakpoint`),
  /// spans the container width minus symmetric [compactHorizontalInset] margins.
  static ({double leftOffset, double popupWidth}) resolveHorizontalPlacement({
    required double containerWidth,
    double? anchorOffsetX,
  }) {
    if (!containerWidth.isFinite || containerWidth <= 0.0) {
      return (leftOffset: 0.0, popupWidth: 0.0);
    }
    if (containerWidth < LayoutConstants.phoneBreakpoint) {
      final double inset = math.min(
        compactHorizontalInset,
        containerWidth / _compactInsetDivisor,
      );
      return (
        leftOffset: inset,
        popupWidth: math.max(0.0, containerWidth - inset * _doubleInsetFactor),
      );
    }
    final double inset = wideHorizontalInset;
    final double maxAvailable =
        math.max(0.0, containerWidth - inset * _doubleInsetFactor);
    final double popupWidth = math.min(widePopupMaxWidth, maxAvailable);
    final double rawLeft = anchorOffsetX ?? inset;
    final double maxLeft = math.max(inset, containerWidth - inset - popupWidth);
    final double clampedLeft = rawLeft.clamp(inset, maxLeft);
    return (leftOffset: clampedLeft, popupWidth: popupWidth);
  }

  final ComposerPopupKind? activePopupKind;
  final List<SlashCommand> matchedSlashCommands;
  final List<SlashCommandOption> matchedSlashOptions;
  final String? activeSlashOptionCommand;
  final List<ComposerMentionCandidate> matchedMentions;
  final int selectedIndex;
  final double? anchorOffsetX;
  final ValueChanged<SlashCommand> onSelectSlashCommand;
  final ValueChanged<SlashCommandOption>? onSelectSlashOption;
  final ValueChanged<ComposerMentionCandidate> onSelectMention;
  final VoidCallback onDismiss;

  const ComposerOverlayPopups({
    super.key = overlayKey,
    required this.activePopupKind,
    required this.matchedSlashCommands,
    this.matchedSlashOptions = const <SlashCommandOption>[],
    this.activeSlashOptionCommand,
    required this.matchedMentions,
    required this.selectedIndex,
    this.anchorOffsetX,
    required this.onSelectSlashCommand,
    this.onSelectSlashOption,
    required this.onSelectMention,
    required this.onDismiss,
  });

  Widget _wrapAnchoredPopover(Widget card) {
    return LayoutBuilder(
      builder: (BuildContext _, BoxConstraints constraints) {
        if (!constraints.maxWidth.isFinite) {
          return ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: widePopupMaxWidth),
            child: card,
          );
        }
        final ({double leftOffset, double popupWidth}) placement =
            resolveHorizontalPlacement(
          containerWidth: constraints.maxWidth,
          anchorOffsetX: anchorOffsetX,
        );
        return Align(
          alignment: Alignment.centerLeft,
          child: Padding(
            padding: EdgeInsets.only(left: placement.leftOffset),
            child: SizedBox(
              width: placement.popupWidth,
              child: card,
            ),
          ),
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ComposerPopupKind? kind = activePopupKind;
    if (kind == null) {
      return const SizedBox.shrink();
    }
    return switch (kind) {
      ComposerPopupKind.slashCommand => matchedSlashCommands.isEmpty
          ? const SizedBox.shrink()
          : _wrapAnchoredPopover(
              SlashCommandAutocomplete(
                commands: matchedSlashCommands,
                selectedIndex: selectedIndex,
                onSelect: onSelectSlashCommand,
                onDismiss: onDismiss,
              ),
            ),
      ComposerPopupKind.slashOption => (matchedSlashOptions.isEmpty ||
              activeSlashOptionCommand == null ||
              onSelectSlashOption == null)
          ? const SizedBox.shrink()
          : _wrapAnchoredPopover(
              SlashOptionAutocomplete(
                parentCommand: activeSlashOptionCommand!,
                options: matchedSlashOptions,
                selectedIndex: selectedIndex,
                onSelect: onSelectSlashOption!,
                onDismiss: onDismiss,
              ),
            ),
      ComposerPopupKind.atMention => matchedMentions.isEmpty
          ? const SizedBox.shrink()
          : _wrapAnchoredPopover(
              _AtMentionPopupCard(
                key: atMentionPopupKey,
                mentions: matchedMentions,
                selectedIndex: selectedIndex,
                onSelect: onSelectMention,
                onDismiss: onDismiss,
              ),
            ),
    };
  }
}

class _AtMentionPopupCard extends StatelessWidget {
  final List<ComposerMentionCandidate> mentions;
  final int selectedIndex;
  final ValueChanged<ComposerMentionCandidate> onSelect;
  final VoidCallback onDismiss;

  const _AtMentionPopupCard({
    super.key,
    required this.mentions,
    required this.selectedIndex,
    required this.onSelect,
    required this.onDismiss,
  });

  static const double _headerHeight = 26.0;
  static const double _headerIconSize = 13.0;
  static const double _headerIconGap = 6.0;
  static const double _headerBackgroundAlpha = 0.36;
  static const double _headerTitleAlpha = 0.86;
  static const double _headerCountFontSize = 10.5;
  static const double _headerCountAlpha = 0.78;
  static const double _leadingIconSize = LayoutConstants.iconSizeSmallMedium;
  static const double _leadingIconGap = 10.0;
  static const double _rowVerticalPadding = 5.0;
  static const double _titleSubtitleGap = 1.0;
  static const double _handleFontSize = 13.0;
  static const double _subtitleFontSize = 11.5;
  static const double _categoryFontSize = 10.5;
  static const double _categoryTextAlpha = 0.68;
  static const double _categoryMaxWidth = 96.0;
  static const double _acceptCueGap = 6.0;
  static const double _acceptCueFontSize = 11.5;
  static const double _acceptCueAlpha = 0.78;
  static const double _rowLineHeight = 1.2;

  Widget _buildHeader(ThemeData theme, double scaledHeaderHeight) {
    final bool showDismiss =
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
          Icon(
            ComposerPopupKind.atMention.icon,
            size: _headerIconSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: _headerIconGap),
          Expanded(
            child: Text(
              ComposerPopupKind.atMention.headerTitle,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                fontWeight: FontWeight.w600,
                color: theme.colorScheme.onSurface.withValues(
                  alpha: _headerTitleAlpha,
                ),
              ),
            ),
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Text(
            '${mentions.length}',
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
              key: ComposerOverlayPopups.mentionDismissButtonKey,
              onDismiss: onDismiss,
              height: scaledHeaderHeight,
            ),
        ],
      ),
    );
  }

  Widget _buildMentionTile(
    ThemeData theme,
    int index,
    ComposerMentionCandidate item,
    bool isSelected,
  ) {
    final Color badgeColor = item.category.badgeColor(theme.colorScheme);
    return SwipeRightToAcceptRow(
      onAccept: () => onSelect(item),
      child: Semantics(
        button: true,
        selected: isSelected,
        child: Material(
          key: Key('composer_mention_item_$index'),
          color: isSelected
              ? theme.colorScheme.primaryContainer.withValues(
                  alpha: ThemeConstants.atMentionSelectedAlpha,
                )
              : Colors.transparent,
          child: InkWell(
            onTap: () => onSelect(item),
            child: Padding(
              padding: const EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingMedium,
                vertical: _rowVerticalPadding,
              ),
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.center,
                children: <Widget>[
                  Icon(
                    item.category.icon,
                    size: _leadingIconSize,
                    color: badgeColor,
                  ),
                  const SizedBox(width: _leadingIconGap),
                  Expanded(
                    child: Column(
                      mainAxisAlignment: MainAxisAlignment.center,
                      crossAxisAlignment: CrossAxisAlignment.start,
                      mainAxisSize: MainAxisSize.min,
                      children: <Widget>[
                        Row(
                          children: <Widget>[
                            Expanded(
                              child: Text(
                                item.handle,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: theme.textTheme.bodyMedium?.copyWith(
                                  fontSize: _handleFontSize,
                                  height: _rowLineHeight,
                                  fontWeight: isSelected
                                      ? FontWeight.w800
                                      : FontWeight.w600,
                                  fontFamily:
                                      ThemeConstants.monospaceFontFamily,
                                  fontFamilyFallback:
                                      ThemeConstants.monospaceFontFallback,
                                ),
                              ),
                            ),
                            const SizedBox(width: LayoutConstants.spacingSmall),
                            ConstrainedBox(
                              constraints: const BoxConstraints(
                                maxWidth: _categoryMaxWidth,
                              ),
                              child: Text(
                                item.category.label,
                                maxLines: 1,
                                overflow: TextOverflow.ellipsis,
                                style: theme.textTheme.labelSmall?.copyWith(
                                  fontSize: _categoryFontSize,
                                  height: _rowLineHeight,
                                  fontWeight: FontWeight.w500,
                                  color: theme.colorScheme.onSurfaceVariant
                                      .withValues(alpha: _categoryTextAlpha),
                                ),
                              ),
                            ),
                            if (isSelected) ...<Widget>[
                              const SizedBox(width: _acceptCueGap),
                              Text(
                                ComposerGhostCompletion.acceptCueGlyph,
                                key: ComposerOverlayPopups.mentionAcceptCueKey,
                                style: theme.textTheme.labelSmall?.copyWith(
                                  fontFamily:
                                      ThemeConstants.monospaceFontFamily,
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
                          item.subtitle,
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
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  static const double _mentionRowExtent = 46.0;
  static const int _maxMentionVisibleRows = 4;
  static const double _maxMentionPopupHeight = 224.0;
  static const double _reservedViewportHeight = 224.0;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int clampedSelected =
        mentions.isEmpty ? 0 : selectedIndex.clamp(0, mentions.length - 1);
    final FlutterView? flutterView = View.maybeOf(context);
    final double rawViewInsetBottom = flutterView != null
        ? flutterView.viewInsets.bottom / flutterView.devicePixelRatio
        : 0.0;
    final double effectiveKeyboardInset = math.max(
      MediaQuery.viewInsetsOf(context).bottom,
      rawViewInsetBottom,
    );
    final TextScaler textScaler = MediaQuery.textScalerOf(context);
    final double textScale =
        math.max(1.0, textScaler.scale(_handleFontSize) / _handleFontSize);
    final double scaledRowExtent =
        (_mentionRowExtent * textScale).ceilToDouble();
    final double scaledHeaderHeight =
        (_headerHeight * textScale).ceilToDouble();
    final double scaledMaxPopupHeight = math.max(
      _maxMentionPopupHeight,
      scaledHeaderHeight +
          (_maxMentionVisibleRows * scaledRowExtent) +
          (LayoutConstants.spacingTiny * 2),
    );
    final double usableHeight = MediaQuery.sizeOf(context).height -
        effectiveKeyboardInset -
        MediaQuery.paddingOf(context).vertical;
    final int dynamicMaxRows =
        ((usableHeight - _reservedViewportHeight) / scaledRowExtent)
            .floor()
            .clamp(1, _maxMentionVisibleRows);
    final int visibleRows = mentions.length.clamp(1, dynamicMaxRows);

    return Material(
      elevation: 6,
      borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
      color: theme.colorScheme.surfaceContainerHigh,
      child: Container(
        constraints: BoxConstraints(
          maxHeight: scaledMaxPopupHeight,
        ),
        decoration: BoxDecoration(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildHeader(theme, scaledHeaderHeight),
            SizedBox(
              height: visibleRows * scaledRowExtent +
                  (LayoutConstants.spacingTiny * 2),
              child: ListView.builder(
                padding: const EdgeInsets.symmetric(
                  vertical: LayoutConstants.spacingTiny,
                ),
                itemExtent: scaledRowExtent,
                itemCount: mentions.length,
                itemBuilder: (context, index) => _buildMentionTile(
                  theme,
                  index,
                  mentions[index],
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

/// Compact notice banner rendered when voice dictation populated the composer (`L133.C.1`).
class ComposerSpeechToTextNoticeBanner extends StatelessWidget {
  final VoidCallback onClear;
  final bool usesNativeMultimodalAudio;

  const ComposerSpeechToTextNoticeBanner({
    super.key,
    required this.onClear,
    this.usesNativeMultimodalAudio = false,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String label = usesNativeMultimodalAudio
        ? 'Native Audio + Transcript: 16kHz WAV & phonetic hint attached'
        : 'Speech-to-Text Transcript: Voice transcript · phonetic & identifier hint attached';
    return Semantics(
      container: true,
      liveRegion: true,
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: 2.0,
        ),
        child: Container(
          key: const ValueKey<String>(
              ComposerAndCardActionConstants.composerSttNoticeBannerKey),
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingSmall + 2,
            vertical: 4.0,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.surfaceContainerHigh,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          ),
          child: Row(
            children: <Widget>[
              Icon(
                usesNativeMultimodalAudio
                    ? Icons.graphic_eq_rounded
                    : Icons.record_voice_over_rounded,
                size: 14.0,
                color: ThemeConstants.primarySeedColor,
              ),
              const SizedBox(width: 6.0),
              Expanded(
                child: Text(
                  label,
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurface,
                    fontWeight: FontWeight.w600,
                  ),
                ),
              ),
              IconButton(
                icon: const Icon(Icons.close, size: 14.0),
                padding: EdgeInsets.zero,
                constraints: const BoxConstraints(minWidth: 36, minHeight: 36),
                style: IconButton.styleFrom(
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                tooltip: 'Clear voice dictation hint',
                onPressed: onClear,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// Error banner displayed inside `ChatComposer` when an attachment or turn error occurs.
class ComposerErrorBanner extends StatelessWidget {
  final String errorMessage;
  final VoidCallback onClear;

  const ComposerErrorBanner({
    super.key,
    required this.errorMessage,
    required this.onClear,
  });

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Semantics(
      container: true,
      liveRegion: true,
      child: Padding(
        padding: const EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingTiny,
        ),
        child: Container(
          key: const Key(ComposerAndCardActionConstants.composerErrorBannerKey),
          padding: const EdgeInsets.symmetric(
            horizontal: LayoutConstants.spacingMedium,
            vertical: LayoutConstants.spacingSmall,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.errorContainer,
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          ),
          child: Row(
            children: <Widget>[
              Icon(
                Icons.error_outline,
                size: LayoutConstants.iconSizeMedium,
                color: theme.colorScheme.onErrorContainer,
              ),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(
                child: Text(
                  errorMessage,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onErrorContainer,
                    fontWeight: FontWeight.w500,
                  ),
                ),
              ),
              IconButton(
                icon: Icon(
                  Icons.close,
                  size: LayoutConstants.iconSizeSmall,
                  color: theme.colorScheme.onErrorContainer,
                ),
                padding: EdgeInsets.zero,
                constraints: const BoxConstraints(minWidth: 36, minHeight: 36),
                style: IconButton.styleFrom(
                  tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                ),
                tooltip: 'Dismiss error',
                onPressed: onClear,
              ),
            ],
          ),
        ),
      ),
    );
  }
}
