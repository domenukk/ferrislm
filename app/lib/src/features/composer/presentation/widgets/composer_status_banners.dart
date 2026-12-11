import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../model/models/model_item.dart';
import '../../../model/providers/model_manager_provider.dart';
import '../../../platform/capability_gap_card.dart';
import '../../models/attachment_item.dart';
import '../../providers/composer_provider.dart';
import '../composer_overlay_cards.dart';

/// Renders conditional diagnostic and capability warning banners above the composer input capsule.
class ComposerStatusBanners extends ConsumerWidget {
  final ComposerState composer;

  const ComposerStatusBanners({
    super.key,
    required this.composer,
  });

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ModelItem? activeModel = ref.watch(
      modelManagerProvider.select((s) => s.activeModelOrNull),
    );

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        if (activeModel != null &&
            !activeModel.supportsVision &&
            composer.attachments
                .any((AttachmentItem a) => a.isImage || a.isVideo))
          VisionCapabilityGapCard(
            modelName: activeModel.name,
            onSwitchModel: () {
              final ModelItem? visionModel = ref
                  .read(modelManagerProvider)
                  .models
                  .where((ModelItem m) => m.supportsVision && m.isReady)
                  .firstOrNull;
              if (visionModel != null) {
                ref.read(composerProvider.notifier).setModelOverride(null);
                ref
                    .read(modelManagerProvider.notifier)
                    .selectActiveModel(visionModel.id);
              }
            },
            onRemoveAttachments: () {
              final List<String> ids = composer.attachments
                  .where((AttachmentItem a) => a.isImage || a.isVideo)
                  .map((AttachmentItem a) => a.id)
                  .toList(growable: false);
              for (final String id in ids) {
                ref.read(composerProvider.notifier).removeAttachment(id);
              }
            },
          ),
        if ((composer.isFromSpeechToText ||
                (composer.isFromMicrophone &&
                    composer.attachments
                        .any((AttachmentItem a) => a.isAudio))) &&
            !composer.isRecordingVoice)
          ComposerSpeechToTextNoticeBanner(
            usesNativeMultimodalAudio: (activeModel?.supportsAudio ?? false) &&
                composer.attachments.any((AttachmentItem a) => a.isAudio),
            onClear: () {
              ref.read(composerProvider.notifier).setSpeechToTextFlag(false);
              ref.read(composerProvider.notifier).setMicrophoneFlag(false);
            },
          ),
        if (composer.errorMessage != null)
          ComposerErrorBanner(
            errorMessage: composer.errorMessage!,
            onClear: () => ref.read(composerProvider.notifier).clearError(),
          ),
      ],
    );
  }
}
