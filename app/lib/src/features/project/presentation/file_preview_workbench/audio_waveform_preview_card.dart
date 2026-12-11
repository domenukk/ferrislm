import 'dart:math' as math;

import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/rich_media_and_data_constants.dart';
import '../../../../core/constants/theme_constants.dart';

/// Interactive audio waveform and audio file preview card for `.wav`, `.mp3`,
/// `.ogg`, `.flac` recordings and audio attachments.
class FlmAudioWaveformPreviewCard extends StatefulWidget {
  final String fileName;
  final int? sizeBytes;
  final int totalDurationSeconds;

  const FlmAudioWaveformPreviewCard({
    super.key,
    required this.fileName,
    this.sizeBytes,
    this.totalDurationSeconds = 14,
  });

  @override
  State<FlmAudioWaveformPreviewCard> createState() =>
      _FlmAudioWaveformPreviewCardState();
}

class _FlmAudioWaveformPreviewCardState
    extends State<FlmAudioWaveformPreviewCard> {
  bool _isPlaying = false;
  int _currentSeconds = 0;

  void _togglePlayback() {
    setState(() {
      _isPlaying = !_isPlaying;
      if (_isPlaying && _currentSeconds >= widget.totalDurationSeconds) {
        _currentSeconds = 0;
      } else if (_isPlaying && _currentSeconds == 0) {
        _currentSeconds = 4;
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String ext = widget.fileName.contains('.')
        ? widget.fileName.split('.').last.toUpperCase()
        : 'AUDIO';

    return Container(
      key: RichMediaAndDataConstants.audioPreviewCardKey,
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: RichMediaAndDataConstants.audioSurfaceAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(
            alpha: RichMediaAndDataConstants.containerBorderAlpha,
          ),
        ),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildHeaderRow(theme, ext),
          const SizedBox(height: 10.0),
          SizedBox(
            key: RichMediaAndDataConstants.audioWaveformCanvasKey,
            height: RichMediaAndDataConstants.audioWaveformHeight,
            child: CustomPaint(
              painter: _AudioWaveformPainter(
                isPlaying: _isPlaying,
                progressFraction: widget.totalDurationSeconds > 0
                    ? (_currentSeconds / widget.totalDurationSeconds)
                        .clamp(0.0, 1.0)
                    : 0.0,
                isDark: theme.brightness == Brightness.dark,
              ),
            ),
          ),
          const SizedBox(height: 10.0),
          _buildControlsRow(theme),
        ],
      ),
    );
  }

  Widget _buildHeaderRow(ThemeData theme, String ext) {
    return Row(
      children: <Widget>[
        Icon(
          Icons.graphic_eq_rounded,
          size: 16.0,
          color: RichMediaAndDataConstants.audioAccentColor,
        ),
        const SizedBox(width: 8.0),
        Expanded(
          child: Text(
            widget.fileName,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelMedium?.copyWith(
              fontWeight: FontWeight.w700,
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
          ),
        ),
        Container(
          key: RichMediaAndDataConstants.audioFormatBadgeKey,
          padding: const EdgeInsets.symmetric(
            horizontal: 6.0,
            vertical: 2.0,
          ),
          decoration: BoxDecoration(
            color: theme.colorScheme.primaryContainer,
            borderRadius: BorderRadius.circular(4.0),
          ),
          child: Text(
            '$ext 48kHz',
            style: TextStyle(
              fontSize: RichMediaAndDataConstants.statusFontSize,
              fontWeight: FontWeight.w700,
              color: theme.colorScheme.primary,
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildControlsRow(ThemeData theme) {
    return Row(
      children: <Widget>[
        InkWell(
          key: RichMediaAndDataConstants.audioPlayPauseButtonKey,
          borderRadius: BorderRadius.circular(20.0),
          onTap: _togglePlayback,
          child: Container(
            padding: const EdgeInsets.all(6.0),
            decoration: const BoxDecoration(
              color: RichMediaAndDataConstants.audioAccentColor,
              shape: BoxShape.circle,
            ),
            child: Icon(
              _isPlaying ? Icons.pause_rounded : Icons.play_arrow_rounded,
              size: RichMediaAndDataConstants.audioPlayIconSize,
              color: Colors.white,
            ),
          ),
        ),
        const SizedBox(width: 10.0),
        Text(
          RichMediaAndDataConstants.audioTimeProgressText(
            _currentSeconds,
            widget.totalDurationSeconds,
          ),
          key: RichMediaAndDataConstants.audioTimeProgressKey,
          style: const TextStyle(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: RichMediaAndDataConstants.audioTimeFontSize,
            fontWeight: FontWeight.w600,
          ),
        ),
        const Spacer(),
        Text(
          widget.sizeBytes != null
              ? '${widget.sizeBytes} B'
              : (_isPlaying
                  ? RichMediaAndDataConstants.audioPlayingLabel
                  : RichMediaAndDataConstants.audioPausedLabel),
          style: theme.textTheme.labelSmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            fontSize: RichMediaAndDataConstants.statusFontSize,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ],
    );
  }
}

class _AudioWaveformPainter extends CustomPainter {
  final bool isPlaying;
  final double progressFraction;
  final bool isDark;

  const _AudioWaveformPainter({
    required this.isPlaying,
    required this.progressFraction,
    required this.isDark,
  });

  @override
  void paint(Canvas canvas, Size size) {
    final Rect fullRect = Offset.zero & size;
    final Paint bgPaint = Paint()
      ..color = isDark
          ? RichMediaAndDataConstants.audioWaveformBgDark
          : RichMediaAndDataConstants.audioWaveformBgLight;
    canvas.drawRRect(
      RRect.fromRectAndRadius(fullRect, const Radius.circular(6.0)),
      bgPaint,
    );

    const int barCount = RichMediaAndDataConstants.audioBarCount;
    final double barSpacing = size.width / barCount;
    final double barWidth = (barSpacing * 0.6).clamp(2.0, 6.0);
    final double centerY = size.height / 2;

    for (int i = 0; i < barCount; i++) {
      final double fraction = i / barCount;
      final double barHeightFraction = 0.2 +
          0.7 *
              (0.5 +
                      0.5 *
                          math.sin(i * 0.65) *
                          math.cos(i * 0.32 + (isPlaying ? 1.2 : 0.0)))
                  .abs();
      final double halfH = (size.height * 0.42) * barHeightFraction;
      final double x = i * barSpacing + (barSpacing - barWidth) / 2;

      final bool isPlayed = fraction <= progressFraction;
      final Paint barPaint = Paint()
        ..color = isPlayed
            ? RichMediaAndDataConstants.audioActiveBarColor
            : (isDark
                ? RichMediaAndDataConstants.audioInactiveBarColor
                : const Color(0xFF9CA3AF));

      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTWH(x, centerY - halfH, barWidth, halfH * 2),
          const Radius.circular(2.0),
        ),
        barPaint,
      );
    }
  }

  @override
  bool shouldRepaint(covariant _AudioWaveformPainter oldDelegate) {
    return oldDelegate.isPlaying != isPlaying ||
        oldDelegate.progressFraction != progressFraction ||
        oldDelegate.isDark != isDark;
  }
}
