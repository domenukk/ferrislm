import 'package:flutter/material.dart';

import '../../../../core/constants/chat_screen_constants.dart';
import '../../../../core/constants/composer_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../chat/presentation/chat_composer.dart'
    show EnsembleDispatchPreset, SendButtonEnsembleGestureWrapper;
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';

export '../../../chat/presentation/chat_composer.dart'
    show EnsembleDispatchPreset;

/// Dedicated submit, stop, pause/resume, and queue button for the chat composer.
class ComposerSubmitButton extends StatelessWidget {
  static const double _compactButtonSize = 38.0;
  static const double _compactButtonPadding = 6.0;

  final bool isStreaming;
  final bool isTurnPaused;
  final bool hasInput;
  final bool canSubmit;
  final bool isQueueMode;
  final VoidCallback? onStop;
  final VoidCallback? onTogglePauseTurn;
  final VoidCallback? onQueue;
  final VoidCallback? onSend;
  final ValueChanged<EnsembleDispatchPreset>? onSelectPreset;

  const ComposerSubmitButton({
    super.key,
    required this.isStreaming,
    this.isTurnPaused = false,
    required this.hasInput,
    required this.canSubmit,
    this.isQueueMode = false,
    this.onStop,
    this.onTogglePauseTurn,
    this.onQueue,
    this.onSend,
    this.onSelectPreset,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final double viewportWidth = MediaQuery.sizeOf(context).width;
    final bool isCompactPhone = viewportWidth < LayoutConstants.phoneBreakpoint;
    final double buttonSize = isCompactPhone
        ? _compactButtonSize
        : LayoutConstants.minTouchTargetSize;
    final EdgeInsetsGeometry buttonPadding = EdgeInsets.all(
      isCompactPhone ? _compactButtonPadding : LayoutConstants.spacingSmall,
    );

    if (isStreaming) {
      final MaterialTapTargetSize streamingTapTargetSize = hasInput &&
              viewportWidth < ChatScreenConstants.compactIconOnlyBreakpoint
          ? MaterialTapTargetSize.shrinkWrap
          : MaterialTapTargetSize.padded;
      return _buildStreamingActionRow(
        theme,
        isCompactPhone: isCompactPhone,
        buttonSize: buttonSize,
        buttonPadding: buttonPadding,
        tapTargetSize: streamingTapTargetSize,
      );
    }

    final bool showQueueAffordance = isQueueMode && canSubmit;
    final Size buttonSquare = Size.square(buttonSize);
    final sendBtn = IconButton.filled(
      key: const Key(ComposerConstants.submitButtonKey),
      style: IconButton.styleFrom(
        backgroundColor: ThemeConstants.primarySeedColor,
        foregroundColor: Colors.white,
        disabledBackgroundColor:
            theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: ThemeConstants.disabledOpacity,
        ),
        disabledForegroundColor: theme.colorScheme.onSurfaceVariant.withValues(
          alpha: ThemeConstants.disabledOpacity,
        ),
        shape: const CircleBorder(),
        minimumSize: buttonSquare,
        fixedSize: buttonSquare,
        tapTargetSize: MaterialTapTargetSize.padded,
        padding: buttonPadding,
      ),
      icon: showQueueAffordance
          ? const OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.queueNext,
              fallbackIcon: Icons.schedule_send_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: Colors.white,
            )
          : OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.sendUp,
              fallbackIcon: Icons.send,
              size: LayoutConstants.iconSizeMedium,
              color: canSubmit
                  ? Colors.white
                  : theme.colorScheme.onSurfaceVariant.withValues(
                      alpha: ThemeConstants.disabledOpacity,
                    ),
            ),
      tooltip: showQueueAffordance
          ? StringConstants.queueNext
          : StringConstants.send,
      onPressed: canSubmit ? onSend : null,
    );

    if (onSelectPreset != null) {
      return SendButtonEnsembleGestureWrapper(
        enabled: canSubmit,
        onSelectPreset: onSelectPreset!,
        child: sendBtn,
      );
    }

    return sendBtn;
  }

  Widget _buildStreamingActionRow(
    ThemeData theme, {
    required bool isCompactPhone,
    required double buttonSize,
    required EdgeInsetsGeometry buttonPadding,
    required MaterialTapTargetSize tapTargetSize,
  }) {
    final Size buttonSquare = Size.square(buttonSize);
    final double trailingGap = isCompactPhone
        ? LayoutConstants.spacingTiny
        : LayoutConstants.spacingSmall;
    final Color pauseFg = isTurnPaused
        ? ThemeConstants.primarySeedColor
        : theme.colorScheme.onSurfaceVariant;
    final Widget? pauseResumeBtn = onTogglePauseTurn == null
        ? null
        : IconButton.filled(
            key: const Key(ComposerConstants.pauseResumeButtonKey),
            style: IconButton.styleFrom(
              backgroundColor: theme.colorScheme.surfaceContainerHighest,
              foregroundColor: pauseFg,
              shape: const CircleBorder(),
              minimumSize: buttonSquare,
              fixedSize: buttonSquare,
              tapTargetSize: tapTargetSize,
              padding: buttonPadding,
            ),
            icon: OnboardingSvgIcon(
              glyph: isTurnPaused
                  ? OnboardingSvgGlyph.resume
                  : OnboardingSvgGlyph.pause,
              fallbackIcon:
                  isTurnPaused ? Icons.play_arrow_rounded : Icons.pause_rounded,
              size: LayoutConstants.iconSizeMedium,
              color: pauseFg,
              isHighlighted: isTurnPaused,
            ),
            tooltip: isTurnPaused
                ? ComposerConstants.resumeTurnTooltip
                : ComposerConstants.pauseTurnTooltip,
            onPressed: onTogglePauseTurn,
          );

    final Widget stopBtn = IconButton.filled(
      key: const Key(ComposerConstants.stopButtonKey),
      style: IconButton.styleFrom(
        backgroundColor: theme.colorScheme.surfaceContainerHighest,
        foregroundColor: ThemeConstants.primarySeedColor,
        shape: const CircleBorder(),
        minimumSize: buttonSquare,
        fixedSize: buttonSquare,
        tapTargetSize: tapTargetSize,
        padding: buttonPadding,
      ),
      icon: const OnboardingSvgIcon(
        glyph: OnboardingSvgGlyph.stopSquare,
        fallbackIcon: Icons.stop,
        size: LayoutConstants.iconSizeMedium,
        color: ThemeConstants.primarySeedColor,
        isHighlighted: true,
      ),
      tooltip: StringConstants.stop,
      onPressed: onStop,
    );

    if (!hasInput) {
      if (pauseResumeBtn == null) {
        return stopBtn;
      }
      return Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          pauseResumeBtn,
          const SizedBox(width: LayoutConstants.spacingTiny),
          stopBtn,
        ],
      );
    }

    return Row(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        if (pauseResumeBtn != null) ...<Widget>[
          pauseResumeBtn,
          const SizedBox(width: LayoutConstants.spacingTiny),
        ],
        stopBtn,
        SizedBox(width: trailingGap),
        IconButton.filled(
          key: const Key(ComposerConstants.queueButtonKey),
          style: IconButton.styleFrom(
            backgroundColor: ThemeConstants.primarySeedColor,
            foregroundColor: Colors.white,
            shape: const CircleBorder(),
            minimumSize: buttonSquare,
            fixedSize: buttonSquare,
            tapTargetSize: tapTargetSize,
            padding: buttonPadding,
          ),
          icon: const OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.queueNext,
            fallbackIcon: Icons.forward_to_inbox_rounded,
            size: LayoutConstants.iconSizeMedium,
            color: Colors.white,
          ),
          tooltip: StringConstants.queueNext,
          onPressed: onQueue,
        ),
      ],
    );
  }
}
