import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../model/models/model_item.dart';
import '../../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Vision media options (Photo, Camera, Video, Camera Video) with semantic custom SVGs
/// and clear capability tooltips when the active model lacks vision/video support.
class AttachmentVisionOptionsList extends StatelessWidget {
  final bool enabled;
  final bool showCameraCapture;
  final String? disabledTooltip;
  final VoidCallback onPickImage;
  final VoidCallback onTakePhoto;
  final VoidCallback onPickVideo;
  final VoidCallback onRecordVideo;

  const AttachmentVisionOptionsList({
    super.key,
    this.enabled = true,
    this.showCameraCapture = true,
    this.disabledTooltip,
    required this.onPickImage,
    required this.onTakePhoto,
    required this.onPickVideo,
    required this.onRecordVideo,
  });

  Widget _wrapTooltipIfDisabled(Widget child) {
    final String? tip = disabledTooltip;
    if (enabled || tip == null || tip.trim().isEmpty) {
      return child;
    }
    return Tooltip(
      message: tip,
      waitDuration: const Duration(milliseconds: 250),
      child: Opacity(opacity: 0.45, child: child),
    );
  }

  @override
  Widget build(BuildContext context) {
    final Color iconColor = Theme.of(context).colorScheme.onSurfaceVariant;
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: <Widget>[
        _wrapTooltipIfDisabled(
          Material(
            type: MaterialType.transparency,
            child: ListTile(
              key: const ValueKey<String>('attach_photo_image_tile'),
              dense: true,
              enabled: enabled,
              visualDensity: VisualDensity.compact,
              leading: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.photoFrame,
                fallbackIcon: Icons.add_photo_alternate_outlined,
                size: LayoutConstants.iconSizeMedium,
                color: iconColor,
              ),
              title: const Text(StudioAndAttachmentStrings.addPhotoImageTitle),
              subtitle: const Text(
                StudioAndAttachmentStrings.addPhotoImageSubtitle,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
              onTap: enabled ? onPickImage : null,
            ),
          ),
        ),
        if (showCameraCapture)
          _wrapTooltipIfDisabled(
            Material(
              type: MaterialType.transparency,
              child: ListTile(
                key: const ValueKey<String>('attach_camera_photo_tile'),
                dense: true,
                enabled: enabled,
                visualDensity: VisualDensity.compact,
                leading: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.cameraLens,
                  fallbackIcon: Icons.photo_camera_outlined,
                  size: LayoutConstants.iconSizeMedium,
                  color: iconColor,
                ),
                title:
                    const Text(StudioAndAttachmentStrings.takePhotoCameraTitle),
                onTap: enabled ? onTakePhoto : null,
              ),
            ),
          ),
        _wrapTooltipIfDisabled(
          Material(
            type: MaterialType.transparency,
            child: ListTile(
              key: const ValueKey<String>('attach_video_tile'),
              dense: true,
              enabled: enabled,
              visualDensity: VisualDensity.compact,
              leading: OnboardingSvgIcon(
                glyph: OnboardingSvgGlyph.videoSlate,
                fallbackIcon: Icons.video_library_outlined,
                size: LayoutConstants.iconSizeMedium,
                color: iconColor,
              ),
              title: const Text(StudioAndAttachmentStrings.addVideoClipTitle),
              subtitle: const Text(
                StudioAndAttachmentStrings.addVideoClipSubtitle,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
              ),
              onTap: enabled ? onPickVideo : null,
            ),
          ),
        ),
        if (showCameraCapture)
          _wrapTooltipIfDisabled(
            Material(
              type: MaterialType.transparency,
              child: ListTile(
                key: const ValueKey<String>('attach_camera_video_tile'),
                dense: true,
                enabled: enabled,
                visualDensity: VisualDensity.compact,
                leading: OnboardingSvgIcon(
                  glyph: OnboardingSvgGlyph.videoSlate,
                  fallbackIcon: Icons.videocam_outlined,
                  size: LayoutConstants.iconSizeMedium,
                  color: iconColor,
                ),
                title: const Text(
                  StudioAndAttachmentStrings.recordVideoCameraTitle,
                ),
                onTap: enabled ? onRecordVideo : null,
              ),
            ),
          ),
      ],
    );
  }
}

/// Option tile for attaching voice and audio recordings.
class AttachmentAudioOptionTile extends StatelessWidget {
  final bool supportsAudio;
  final VoidCallback onPickAudio;

  const AttachmentAudioOptionTile({
    super.key,
    required this.supportsAudio,
    required this.onPickAudio,
  });

  @override
  Widget build(BuildContext context) {
    final Color iconColor = Theme.of(context).colorScheme.onSurfaceVariant;
    return Material(
      type: MaterialType.transparency,
      child: ListTile(
        key: const ValueKey<String>('attach_voice_audio_tile'),
        dense: true,
        visualDensity: VisualDensity.compact,
        leading: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.audioWave,
          fallbackIcon: Icons.graphic_eq_rounded,
          size: LayoutConstants.iconSizeMedium,
          color: iconColor,
        ),
        title: Text(
          supportsAudio
              ? StudioAndAttachmentStrings.addVoiceAudioTitle
              : StudioAndAttachmentStrings.addVoiceAudioSttTitle,
        ),
        subtitle: Text(
          supportsAudio
              ? StudioAndAttachmentStrings.addVoiceAudioSubtitle
              : StudioAndAttachmentStrings.addVoiceAudioSttSubtitle,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
        ),
        onTap: onPickAudio,
      ),
    );
  }
}

/// Option tile for speech-to-text dictation when active model does not natively support vision/audio.
class AttachmentSttDictationTile extends StatelessWidget {
  final ModelItem? readyVisionModel;
  final ValueChanged<String>? onSwitchToModel;
  final VoidCallback onRecordVoice;

  const AttachmentSttDictationTile({
    super.key,
    required this.readyVisionModel,
    this.onSwitchToModel,
    required this.onRecordVoice,
  });

  @override
  Widget build(BuildContext context) {
    final ModelItem? visionModel = readyVisionModel;
    final Color iconColor = Theme.of(context).colorScheme.onSurfaceVariant;
    return Material(
      type: MaterialType.transparency,
      child: ListTile(
        key: const ValueKey<String>('attach_stt_dictation_tile'),
        dense: true,
        visualDensity: VisualDensity.compact,
        leading: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.audioWave,
          fallbackIcon: Icons.record_voice_over_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: iconColor,
        ),
        title: const Text(StudioAndAttachmentStrings.recordVoiceSttTitle),
        trailing: visionModel == null
            ? null
            : TextButton(
                key: const ValueKey<String>(
                  'switch_to_multimodal_model_btn',
                ),
                onPressed: onSwitchToModel == null
                    ? null
                    : () => onSwitchToModel!(visionModel.id),
                child: Text('Switch to ${visionModel.name}'),
              ),
        onTap: onRecordVoice,
      ),
    );
  }
}
