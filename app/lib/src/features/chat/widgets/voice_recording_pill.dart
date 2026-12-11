import 'package:flutter/material.dart';

import '../../../core/constants/theme_constants.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Live waveform voice recording pill displayed inside [AttachmentTray] / [ChatComposer] (`L93.C.1`).
class VoiceRecordingPill extends StatelessWidget {
  final Duration elapsed;
  final List<double> waveformBars;
  final VoidCallback? onStopAndAttachWav;
  final VoidCallback? onCancel;

  const VoiceRecordingPill({
    super.key,
    this.elapsed = Duration.zero,
    this.waveformBars = const <double>[0.3, 0.7, 1.0, 0.6, 0.85, 0.4],
    this.onStopAndAttachWav,
    this.onCancel,
  });

  String get _formattedDuration {
    final int mins = elapsed.inMinutes;
    final int secs = elapsed.inSeconds % 60;
    return '$mins:${secs.toString().padLeft(2, '0')}';
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Container(
      key: const Key('voice_recording_waveform_pill'),
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: theme.colorScheme.errorContainer.withValues(alpha: 0.35),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: theme.colorScheme.error),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.audioWave,
            fallbackIcon: Icons.mic_rounded,
            size: 15,
            color: theme.colorScheme.error,
            isHighlighted: true,
          ),
          const SizedBox(width: 6),
          Text(
            _formattedDuration,
            key: const Key('voice_recording_duration_label'),
            style: theme.textTheme.labelSmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              fontWeight: FontWeight.w700,
            ),
          ),
          const SizedBox(width: 6),
          SizedBox(
            height: 14.0,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.center,
              children: List<Widget>.generate(waveformBars.length, (int i) {
                final double h = (waveformBars[i].clamp(0.15, 1.0)) * 14.0;
                return Container(
                  key: Key('voice_waveform_bar_$i'),
                  width: 3,
                  height: h,
                  margin: const EdgeInsets.symmetric(horizontal: 1.5),
                  decoration: BoxDecoration(
                    color: theme.colorScheme.error,
                    borderRadius: BorderRadius.circular(2),
                  ),
                );
              }),
            ),
          ),
          const SizedBox(width: 6),
          Flexible(
            child: TextButton(
              key: const Key('voice_recording_stop_attach_button'),
              style: TextButton.styleFrom(
                foregroundColor: theme.colorScheme.error,
                visualDensity: VisualDensity.compact,
                tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 2),
                minimumSize: const Size(0, 24),
              ),
              onPressed: onStopAndAttachWav,
              child: const Text(
                'Stop & Attach Audio',
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: TextStyle(
                  fontSize: 11.5,
                  fontWeight: FontWeight.w700,
                ),
              ),
            ),
          ),
          if (onCancel != null) ...<Widget>[
            const SizedBox(width: 4),
            IconButton(
              key: const Key('voice_recording_cancel_button'),
              iconSize: 15,
              color: theme.colorScheme.error,
              padding: EdgeInsets.zero,
              constraints: const BoxConstraints.tightFor(width: 22, height: 22),
              onPressed: onCancel,
              icon: const Icon(Icons.close_rounded),
            ),
          ],
        ],
      ),
    );
  }
}
