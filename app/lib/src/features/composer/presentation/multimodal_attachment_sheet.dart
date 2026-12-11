import 'dart:async';

import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/services/attachment_file_picker.dart';
import '../../../core/services/file_picker_service.dart';
import '../../../core/services/runtime_permission_service.dart';
import '../../../core/utils/file_ingestion_helper.dart';
import '../../model/models/model_item.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';
import '../../model/providers/model_manager_provider.dart';
import '../../platform/clipboard_service.dart';
import '../../project/models/project_workspace.dart';
import '../../project/providers/project_provider.dart';
import '../../settings/providers/settings_provider.dart';
import '../models/attachment_item.dart';
import '../providers/composer_provider.dart';
import 'widgets/attachment_dialog_helpers.dart';
import 'widgets/attachment_media_options.dart';
import 'widgets/attachment_sheet_header.dart';

export 'widgets/attachment_dialog_helpers.dart';
export 'widgets/attachment_media_options.dart';
export 'widgets/attachment_sheet_header.dart';

/// Capability-aware attachment picker sheet for `ChatComposer`.
///
/// - When the active model supports Vision (`activeModel.supportsVision == true`),
///   exposes **Add Photo / Image**, **Take a Photo (Camera)**, **Add Video Clip**,
///   **Record Video (Camera)**, and **Add Voice / Audio File**; each action requests
///   its required OS/Browser permission Just-In-Time (`RuntimePermissionService`)
///   before opening the camera or file picker and persists chosen bytes in `AttachmentStoreService`.
/// - When the active model is text-only (`activeModel.supportsVision == false`),
///   **hides Photo / Image upload options**, displays the model's modality status from `flm-get`,
///   and allows recording voice via `speech_to_text` (tagging the prompt with `<SYSTEM>` transcription warning).
class MultimodalAttachmentSheet extends ConsumerWidget {
  const MultimodalAttachmentSheet({super.key});

  static const double maxDesktopSheetWidth = 640.0;

  static Future<void> show(BuildContext context) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      barrierColor: Colors.black54,
      builder: (_) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: Align(
          alignment: Alignment.bottomCenter,
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: maxDesktopSheetWidth),
            child: const SizedBox(
              width: double.infinity,
              child: MultimodalAttachmentSheet(),
            ),
          ),
        ),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  /// Requests the required OS/Browser permission Just-In-Time for [kind], opens the platform
  /// picker/camera on grant, runs [attach] on success, and closes the sheet.
  ///
  /// Permission denials or picker failures are reported through [ComposerNotifier.reportAttachmentFailure].
  static Future<void> _pickAndAttach(
    BuildContext context,
    WidgetRef ref, {
    required AttachmentPickKind kind,
    required FutureOr<void> Function(
      ComposerNotifier composer,
      PickedAttachmentFile file,
    ) attach,
  }) async {
    final RuntimePermissionService permService =
        ref.read(runtimePermissionServiceProvider);
    final ComposerNotifier composerNotifier =
        ref.read(composerProvider.notifier);
    final SettingsNotifier settingsNotifier =
        ref.read(settingsProvider.notifier);
    final AttachmentFilePicker picker = ref.read(attachmentFilePickerProvider);

    if (context.mounted) {
      Navigator.of(context).pop();
    }

    final RuntimePermissionOutcome permOutcome =
        await permService.ensurePermission(kind.requiredPermission);
    if (!permOutcome.isGranted) {
      composerNotifier
          .reportAttachmentFailure(permOutcome.userFacingErrorMessage);
      return;
    }
    if (kind.requiredPermission == RuntimePermissionKind.cameraWithMicrophone) {
      await settingsNotifier.setMicrophonePermissionGranted(true);
    }

    final AttachmentPickOutcome outcome = await picker.pick(kind);
    switch (outcome) {
      case AttachmentPicked(:final PickedAttachmentFile file):
        try {
          await attach(composerNotifier, file);
        } on EmptyAttachmentPayloadException catch (err, stackTrace) {
          debugPrint(
            '[MultimodalAttachmentSheet] EmptyAttachmentPayloadException: $err\n$stackTrace',
          );
          composerNotifier.reportAttachmentFailure(err.toString());
        }
      case AttachmentPickCancelled():
        break;
      case AttachmentPickFailed(:final String message):
        composerNotifier.reportAttachmentFailure(message);
    }
  }

  List<Widget> _buildBrowseAndPasteTiles(
    BuildContext context,
    WidgetRef ref, {
    required bool supportsVision,
    required String? visionDisabledTooltip,
  }) {
    final Color iconColor = Theme.of(context).colorScheme.onSurfaceVariant;
    final Widget pasteTile = Material(
      type: MaterialType.transparency,
      child: ListTile(
        key: const ValueKey<String>('paste_clipboard_image_tile'),
        dense: true,
        enabled: supportsVision,
        visualDensity: VisualDensity.compact,
        leading: OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.clipboardPaste,
          fallbackIcon: Icons.content_paste_go_outlined,
          size: LayoutConstants.iconSizeMedium,
          color: iconColor,
        ),
        title: const Text(StudioAndAttachmentStrings.pasteClipboardImageTitle),
        subtitle: const Text(
          StudioAndAttachmentStrings.pasteClipboardImageSubtitle,
          maxLines: 1,
          overflow: TextOverflow.ellipsis,
        ),
        onTap: !supportsVision
            ? null
            : () async {
                final ComposerNotifier composer =
                    ref.read(composerProvider.notifier);
                final bytes = await const PlatformClipboardService()
                    .pasteImageFromClipboard();
                if (bytes != null && bytes.isNotEmpty) {
                  final AttachmentItem attachment =
                      await FileIngestionHelper.createImageAttachmentAsync(
                    filename:
                        'clipboard_${DateTime.now().millisecondsSinceEpoch}.png',
                    pngBytes: bytes,
                  );
                  composer.addAttachment(attachment);
                } else {
                  composer.reportAttachmentFailure(
                    'No image found on the system clipboard.',
                  );
                }
                if (context.mounted) {
                  Navigator.of(context).pop();
                }
              },
      ),
    );
    return <Widget>[
      Material(
        type: MaterialType.transparency,
        child: ListTile(
          key: const ValueKey<String>('attach_browse_files_tile'),
          dense: true,
          visualDensity: VisualDensity.compact,
          leading: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.paperclip,
            fallbackIcon: Icons.attach_file_rounded,
            size: LayoutConstants.iconSizeMedium,
            color: iconColor,
          ),
          title: const Text(StudioAndAttachmentStrings.browseFilesTitle),
          subtitle: const Text(
            StudioAndAttachmentStrings.browseFilesSubtitle,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          onTap: () async {
            final FilePickerService filePicker =
                ref.read(filePickerServiceProvider);
            final ComposerNotifier composer =
                ref.read(composerProvider.notifier);
            if (context.mounted) {
              Navigator.of(context).pop();
            }
            final List<AttachmentItem> picked = await filePicker.pickFiles();
            for (final AttachmentItem item in picked) {
              composer.addAttachment(item);
            }
          },
        ),
      ),
      if (!supportsVision && visionDisabledTooltip != null)
        Tooltip(
          message: visionDisabledTooltip,
          waitDuration: const Duration(milliseconds: 250),
          child: Opacity(opacity: 0.45, child: pasteTile),
        )
      else
        pasteTile,
    ];
  }

  Widget _buildVisionOptions(
    BuildContext context,
    WidgetRef ref, {
    required bool supportsVision,
    required bool showCameraCapture,
    required String? disabledTooltip,
  }) {
    Future<void> attachImage(
      ComposerNotifier composer,
      PickedAttachmentFile file,
    ) async {
      final AttachmentItem item =
          await FileIngestionHelper.createImageAttachmentAsync(
        filename: file.name,
        pngBytes: file.bytes,
      );
      composer.addAttachment(item);
    }

    Future<void> attachVideo(
      ComposerNotifier composer,
      PickedAttachmentFile file,
    ) async {
      final AttachmentItem item =
          await FileIngestionHelper.createVideoAttachmentAsync(
        filename: file.name,
        videoBytes: file.bytes,
      );
      composer.addAttachment(item);
    }

    return AttachmentVisionOptionsList(
      enabled: supportsVision,
      showCameraCapture: showCameraCapture,
      disabledTooltip: disabledTooltip,
      onPickImage: () => _pickAndAttach(
        context,
        ref,
        kind: AttachmentPickKind.image,
        attach: attachImage,
      ),
      onTakePhoto: () => _pickAndAttach(
        context,
        ref,
        kind: AttachmentPickKind.cameraPhoto,
        attach: attachImage,
      ),
      onPickVideo: () => _pickAndAttach(
        context,
        ref,
        kind: AttachmentPickKind.video,
        attach: attachVideo,
      ),
      onRecordVideo: () => _pickAndAttach(
        context,
        ref,
        kind: AttachmentPickKind.cameraVideo,
        attach: attachVideo,
      ),
    );
  }

  static String _formatWorkspaceAttachmentTitle(ProjectWorkspace? project) {
    final String? rawName = project?.name.trim();
    if (rawName == null || rawName.isEmpty) {
      return 'Select from Workspace';
    }
    if (rawName.toLowerCase().contains('workspace')) {
      return 'Select from $rawName';
    }
    return 'Select from Workspace ($rawName)';
  }

  List<Widget> _buildNoteAndWorkspaceTiles(
    BuildContext context,
    WidgetRef ref,
    ProjectWorkspace? project,
    List<ProjectFileItem> projectFiles,
  ) {
    final Color iconColor = Theme.of(context).colorScheme.onSurfaceVariant;
    return <Widget>[
      Material(
        type: MaterialType.transparency,
        child: ListTile(
          dense: true,
          visualDensity: VisualDensity.compact,
          leading: OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.fileNote,
            fallbackIcon: Icons.note_add_outlined,
            size: LayoutConstants.iconSizeMedium,
            color: iconColor,
          ),
          title: const Text(StringConstants.addTextMarkdownNote),
          subtitle: const Text(
            StudioAndAttachmentStrings.addTextNoteSubtitle,
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          onTap: () {
            final BuildContext rootContext =
                Navigator.of(context, rootNavigator: true).context;
            Navigator.of(context).pop();
            showCreateTextAttachmentDialog(rootContext, ref);
          },
        ),
      ),
      if (projectFiles.isNotEmpty)
        Material(
          type: MaterialType.transparency,
          child: ListTile(
            dense: true,
            visualDensity: VisualDensity.compact,
            leading: OnboardingSvgIcon(
              glyph: OnboardingSvgGlyph.localFolder,
              fallbackIcon: Icons.folder_special_outlined,
              size: LayoutConstants.iconSizeMedium,
              color: iconColor,
            ),
            title: Text(
              _formatWorkspaceAttachmentTitle(project),
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
            subtitle: Text(
              '${projectFiles.length} attachable file${projectFiles.length == 1 ? '' : 's'} available',
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
            ),
            onTap: () {
              final BuildContext rootContext =
                  Navigator.of(context, rootNavigator: true).context;
              Navigator.of(context).pop();
              showProjectFileAttachmentDialog(rootContext, ref, projectFiles);
            },
          ),
        ),
    ];
  }

  /// Returns whether live camera capture tiles (**Take a Photo** / **Record Video**)
  /// should be shown: enabled on Web (`getUserMedia`) and mobile (`Android` / `iOS`),
  /// hidden on native Desktop (`Linux` / `macOS` / `Windows`).
  static bool shouldShowCameraCapture({
    required bool isWeb,
    required TargetPlatform platform,
  }) {
    final bool isDesktop = platform == TargetPlatform.linux ||
        platform == TargetPlatform.macOS ||
        platform == TargetPlatform.windows;
    return isWeb || !isDesktop;
  }

  Widget _buildAudioOptionTile(
    BuildContext context,
    WidgetRef ref, {
    required bool supportsAudio,
  }) {
    return AttachmentAudioOptionTile(
      supportsAudio: supportsAudio,
      onPickAudio: () => _pickAndAttach(
        context,
        ref,
        kind: AttachmentPickKind.audio,
        attach: (ComposerNotifier composer, PickedAttachmentFile file) async {
          if (supportsAudio) {
            final AttachmentItem item =
                await FileIngestionHelper.createAudioAttachmentAsync(
              filename: file.name,
              audioBytes: file.bytes,
            );
            composer.addAttachment(item);
          } else {
            await composer.attachAudioFileWithSpeechToText(
              filename: file.name,
              audioBytes: file.bytes,
            );
          }
        },
      ),
    );
  }

  Widget _wrapSheetSurface(ThemeData theme, Widget child) {
    final Color opaqueSurfaceColor =
        theme.colorScheme.surfaceContainerHigh.withValues(alpha: 1.0);
    return Material(
      color: opaqueSurfaceColor,
      surfaceTintColor: Colors.transparent,
      borderRadius: const BorderRadius.vertical(
        top: Radius.circular(LayoutConstants.radiusLarge),
      ),
      clipBehavior: Clip.antiAlias,
      child: Container(
        decoration: BoxDecoration(
          color: opaqueSurfaceColor,
          borderRadius: const BorderRadius.vertical(
            top: Radius.circular(LayoutConstants.radiusLarge),
          ),
        ),
        child: SafeArea(
          child: SingleChildScrollView(child: child),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final ThemeData theme = Theme.of(context);
    final ModelManagerState modelState = ref.watch(modelManagerProvider);
    final bool isDemoMode = ref.watch(
      settingsProvider.select((s) => s.demoMode),
    );
    final ModelItem activeModel = modelState.activeModel;
    final bool supportsVision =
        activeModel.supportsVision || isDemoMode || !modelState.hasReadyModel;
    final bool supportsAudio =
        activeModel.supportsAudio || isDemoMode || !modelState.hasReadyModel;
    final ModelItem? readyVisionModel = modelState.models
        .where((ModelItem m) => m.isReady && m.supportsVision)
        .firstOrNull;
    final ProjectWorkspace? project = ref.watch(projectProvider).activeProject;
    final List<ProjectFileItem> projectFiles = ref
        .watch(projectProvider)
        .currentFiles
        .where((ProjectFileItem f) => !f.isDirectory)
        .toList();
    final bool isNarrow =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final bool showCameraCapture = shouldShowCameraCapture(
      isWeb: kIsWeb,
      platform: theme.platform,
    );

    final String? visionDisabledTooltip = supportsVision
        ? null
        : '${activeModel.name} does not support photo or video attachments — switch to a vision model';

    final Widget contentColumn = SafeArea(
      top: false,
      child: Padding(
        padding: const EdgeInsets.only(
          top: LayoutConstants.spacingSmall,
          bottom: LayoutConstants.spacingMedium,
        ),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            AttachmentSheetHeader(
              activeModel: activeModel,
              isNarrow: isNarrow,
            ),
            ..._buildBrowseAndPasteTiles(
              context,
              ref,
              supportsVision: supportsVision,
              visionDisabledTooltip: visionDisabledTooltip,
            ),
            _buildVisionOptions(
              context,
              ref,
              supportsVision: supportsVision,
              showCameraCapture: showCameraCapture,
              disabledTooltip: visionDisabledTooltip,
            ),
            _buildAudioOptionTile(context, ref, supportsAudio: supportsAudio),
            if (!supportsVision)
              AttachmentSttDictationTile(
                readyVisionModel: readyVisionModel,
                onSwitchToModel: (String modelId) {
                  ref.read(composerProvider.notifier).setModelOverride(null);
                  ref
                      .read(modelManagerProvider.notifier)
                      .selectActiveModel(modelId);
                },
                onRecordVoice: () {
                  Navigator.of(context).pop();
                  ref
                      .read(composerProvider.notifier)
                      .toggleVoiceRecording(supportsNativeAudio: supportsAudio);
                },
              ),
            ..._buildNoteAndWorkspaceTiles(context, ref, project, projectFiles),
          ],
        ),
      ),
    );

    return _wrapSheetSurface(theme, contentColumn);
  }
}
