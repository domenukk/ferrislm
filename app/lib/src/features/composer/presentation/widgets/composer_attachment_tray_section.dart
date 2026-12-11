import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/composer_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../chat/presentation/widgets/trajectory_link_chip.dart';
import '../../../chat/widgets/attachment_tray.dart';
import '../../../model/providers/model_manager_provider.dart';
import '../../../tool/presentation/interactive_file_diff_modal.dart';
import '../../models/trajectory_quote_link.dart';
import '../../providers/composer_provider.dart';
import '../trajectory_ref_chip.dart';

/// Renders the multimodal attachment tray, line comments, trajectory quotes, and voice recording waveforms for [ChatComposer].
class ComposerAttachmentTraySection extends ConsumerWidget {
  const ComposerAttachmentTraySection({
    super.key,
    required this.composer,
    required this.quoteLinks,
    required this.isDragHovering,
    required this.onSyncController,
  });

  final ComposerState composer;
  final List<TrajectoryQuoteLink> quoteLinks;
  final bool isDragHovering;
  final VoidCallback onSyncController;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final List<Widget> contextItems = <Widget>[
      for (final comment in composer.lineComments)
        UnifiedContextPill(
          key: Key(ComposerConstants.lineCommentPillKey(comment.id)),
          icon: Icons.rate_review_outlined,
          label: '${comment.locationLabel} — ${comment.comment}',
          onTap: () => InteractiveFileDiffModal.showForComment(
            context,
            comment: comment,
          ),
          onRemove: () =>
              ref.read(composerProvider.notifier).removeLineComment(comment.id),
        ),
      for (final link in quoteLinks)
        TrajectoryLinkChip(
          link: link,
          onDelete: () => ref
              .read(composerProvider.notifier)
              .removeTrajectoryQuoteLink(link),
        ),
      for (final refItem in composer.references)
        TrajectoryRefChip(
          reference: refItem,
          onRemove: () => ref
              .read(composerProvider.notifier)
              .removeReference(refItem.handle),
        ),
    ];

    return Padding(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingMedium,
        vertical: LayoutConstants.spacingTiny,
      ),
      child: AttachmentTray(
        attachments: composer.attachments
            .map(WireAttachment.fromAttachmentItem)
            .toList(growable: false),
        extraContextItems: contextItems,
        isRecordingVoice: composer.isRecordingVoice,
        voiceRecordingElapsed: composer.voiceRecordingElapsed,
        voiceWaveformBars: composer.voiceWaveformBars,
        isDragHovering: isDragHovering,
        onRemoveAttachment: (String hash) {
          final att = composer.attachments.firstWhere(
            (a) => a.contentHash == hash || a.name == hash || a.id == hash,
            orElse: () => composer.attachments.first,
          );
          ref.read(composerProvider.notifier).removeAttachment(att.id);
        },
        onStopVoiceRecording: () async {
          final supportsAudio =
              ref.read(modelManagerProvider).activeModel.supportsAudio;
          await ref
              .read(composerProvider.notifier)
              .stopVoiceRecordingAndAttachWav(
                supportsNativeAudio: supportsAudio,
              );
          onSyncController();
        },
        onCancelVoiceRecording: () async {
          await ref.read(composerProvider.notifier).cancelVoiceRecording();
          onSyncController();
        },
      ),
    );
  }
}
