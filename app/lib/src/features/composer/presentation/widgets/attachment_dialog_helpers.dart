import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../../core/utils/file_ingestion_helper.dart';
import '../../../project/models/project_workspace.dart';
import '../../../project/providers/project_provider.dart';
import '../../providers/composer_provider.dart';

/// Completes the enclosing [ModalRoute] if its [Navigator] is unmounted (e.g.
/// between widget tests) while the dialog route is still open without popping.
class ModalGateDisposeGuard extends StatefulWidget {
  final Widget child;
  final bool Function() isCompleted;

  const ModalGateDisposeGuard({
    super.key,
    required this.child,
    required this.isCompleted,
  });

  @override
  State<ModalGateDisposeGuard> createState() => _ModalGateDisposeGuardState();
}

class _ModalGateDisposeGuardState extends State<ModalGateDisposeGuard> {
  ModalRoute<dynamic>? _route;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _route = ModalRoute.of(context);
  }

  @override
  void dispose() {
    if (!widget.isCompleted()) {
      final ModalRoute<dynamic>? route = _route;
      if (route != null && route.isCurrent) {
        try {
          route.didPop(null);
        } catch (err) {
          debugPrint(
              'ModalGateDisposeGuard: route.didPop cleanup skipped: $err');
        }
      }
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => widget.child;
}

/// Shows a dialog prompting for a filename and markdown content, attaching it to the conversation.
Future<void> showCreateTextAttachmentDialog(
  BuildContext context,
  WidgetRef _,
) {
  final TextEditingController nameCtrl = TextEditingController(text: 'note.md');
  final TextEditingController contentCtrl = TextEditingController();
  bool completed = false;

  return ModalGate.show<void>(
    context: context,
    builder: (BuildContext dialogCtx) => ModalGateDisposeGuard(
      isCompleted: () => completed,
      child: Consumer(
        builder: (BuildContext dialogCtx, WidgetRef dialogRef, _) =>
            AlertDialog(
          title: const Text(StringConstants.attachTextDocument),
          content: ConstrainedBox(
            constraints: const BoxConstraints(
              maxWidth: LayoutConstants.attachTextDialogWidth,
            ),
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  StudioAndAttachmentStrings.filenameLabel,
                  style: Theme.of(dialogCtx).textTheme.labelMedium?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                ),
                const SizedBox(height: LayoutConstants.spacingTiny),
                TextField(
                  controller: nameCtrl,
                  decoration: const InputDecoration(
                    hintText: StringConstants.attachDocumentPlaceholder,
                    isDense: true,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingMedium),
                Text(
                  StudioAndAttachmentStrings.contentLabel,
                  style: Theme.of(dialogCtx).textTheme.labelMedium?.copyWith(
                        fontWeight: FontWeight.w600,
                      ),
                ),
                const SizedBox(height: LayoutConstants.spacingTiny),
                TextField(
                  controller: contentCtrl,
                  maxLines: 5,
                  decoration: const InputDecoration(
                    hintText: StringConstants.pasteContentToHash,
                  ),
                ),
              ],
            ),
          ),
          actions: <Widget>[
            TextButton(
              onPressed: () => Navigator.of(dialogCtx).pop(),
              child: const Text(StringConstants.cancel),
            ),
            FilledButton(
              onPressed: () {
                final String filename = nameCtrl.text.trim();
                final String text = contentCtrl.text;
                if (filename.isNotEmpty) {
                  final att = FileIngestionHelper.createFromText(
                    filename: filename,
                    textContent: text,
                  );
                  dialogRef.read(composerProvider.notifier).addAttachment(att);
                }
                Navigator.of(dialogCtx).pop();
              },
              child: const Text(StringConstants.attach),
            ),
          ],
        ),
      ),
    ),
  ).whenComplete(() {
    completed = true;
    nameCtrl.dispose();
    contentCtrl.dispose();
  });
}

/// Shows a dialog displaying attachable files from the current workspace project.
Future<void> showProjectFileAttachmentDialog(
  BuildContext context,
  WidgetRef _,
  List<ProjectFileItem> files,
) {
  bool completed = false;
  return ModalGate.show<void>(
    context: context,
    builder: (BuildContext dialogCtx) => ModalGateDisposeGuard(
      isCompleted: () => completed,
      child: Consumer(
        builder: (BuildContext dialogCtx, WidgetRef dialogRef, _) {
          final bool isCompact = MediaQuery.sizeOf(dialogCtx).width <
              LayoutConstants.dialogDefaultMaxWidth;
          return AlertDialog(
            insetPadding: isCompact
                ? const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingLarge,
                    vertical: LayoutConstants.spacingXLarge,
                  )
                : const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.dialogInsetPaddingWide,
                    vertical: LayoutConstants.spacingXLarge,
                  ),
            title: const Text(StringConstants.attachProjectFile),
            content: ConstrainedBox(
              constraints: const BoxConstraints(
                maxWidth: LayoutConstants.attachTextDialogWidth,
                maxHeight: 360.0,
              ),
              child: SizedBox(
                width: double.maxFinite,
                child: ListView.builder(
                  shrinkWrap: true,
                  itemCount: files.length,
                  itemBuilder: (BuildContext context, int index) {
                    final ProjectFileItem file = files[index];
                    return ListTile(
                      leading: const Icon(Icons.insert_drive_file_outlined),
                      title: Text(file.name),
                      subtitle: Text(file.formattedSize),
                      onTap: () async {
                        await attachProjectFile(dialogRef, file);
                        if (dialogCtx.mounted) {
                          Navigator.of(dialogCtx).pop();
                        }
                      },
                    );
                  },
                ),
              ),
            ),
            actions: <Widget>[
              TextButton(
                onPressed: () => Navigator.of(dialogCtx).pop(),
                child: const Text(StringConstants.cancel),
              ),
            ],
          );
        },
      ),
    ),
  ).whenComplete(() {
    completed = true;
  });
}

/// Attaches the real text content of [file], loading it on demand first.
///
/// Files without text content (binary, read failure, directory) are reported through
/// [ComposerNotifier.reportAttachmentFailure] with the typed unavailability reason.
Future<void> attachProjectFile(
  WidgetRef ref,
  ProjectFileItem file,
) async {
  if (file.content == null && !file.isDirectory && !file.isBinary) {
    await ref.read(projectProvider.notifier).loadFileContent(file.path);
  }
  final ProjectFileItem loaded = ref
          .read(projectProvider)
          .currentFiles
          .where((ProjectFileItem item) => item.path == file.path)
          .firstOrNull ??
      file;
  final String? content = loaded.content;
  final ComposerNotifier composer = ref.read(composerProvider.notifier);
  if (content == null) {
    final FilePreviewUnavailableReason reason =
        loaded.previewUnavailableReason ??
            FilePreviewUnavailableReason.notLoaded;
    final String detail = loaded.contentError ?? reason.description;
    composer.reportAttachmentFailure(
      'Cannot attach "${loaded.name}": $detail',
    );
    return;
  }
  composer.addAttachment(
    FileIngestionHelper.createFromText(
      filename: loaded.name,
      textContent: content,
      mimeTypeOverride: loaded.mimeType,
    ),
  );
}
