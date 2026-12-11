import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/router/app_router.dart';
import '../../../core/services/attachment_store_service.dart';
import '../../../core/utils/file_ingestion_helper.dart';
import '../../composer/models/attachment_item.dart';
import '../../composer/models/trajectory_ref.dart';
import '../../composer/providers/composer_provider.dart';
import '../models/project_workspace.dart';
import '../providers/project_provider.dart';
import 'script_kind.dart';

/// Number of leading source lines used as the reference chip snippet.
const int kAttachSnippetLineCount = 2;

/// Returns true when [fileName] can be executed by one of the script runners.
bool isRunnableScriptFileName(String fileName) =>
    ScriptKind.forFileName(fileName) != null;

/// Computes the 64-character lowercase hex SHA-256 digest of [item]'s payload bytes.
String computeWorkspaceFileSha256(ProjectFileItem item) {
  final rawBytes = utf8.encode(item.content ?? item.path);
  return ContentAddressing.computeSha256Hex(rawBytes);
}

/// Attaches a workspace file to the chat composer as attachment + reference chip,
/// pins it to the active project when not yet pinned, and shows a snackbar with a
/// "Go to Chat" action.
///
/// When [runOutput] is non-null the console transcript is attached as a second
/// reference chip labelled as script output.
///
/// Shared by the workspace browser and the file preview workbench so that both
/// entry points produce byte-identical composer state.
void attachWorkspaceFileToChat({
  required BuildContext context,
  required WidgetRef ref,
  required ProjectFileItem item,
  String? runOutput,
  bool showSnackBar = true,
}) {
  final mime = item.mimeType;
  final payloadBytes = Uint8List.fromList(utf8.encode(item.content ?? ''));
  final effectiveSizeBytes =
      payloadBytes.isNotEmpty ? payloadBytes.length : item.sizeBytes;
  final contentHash = computeWorkspaceFileSha256(item);
  final attachmentId = 'att_file_${contentHash.substring(0, 16)}';

  if (payloadBytes.isNotEmpty) {
    AttachmentStoreService.instance.storeBytes(
      id: attachmentId,
      contentHash: contentHash,
      filename: item.name,
      mimeType: mime,
      bytes: payloadBytes,
    );
  }

  final attachment = AttachmentItem(
    id: attachmentId,
    name: item.name,
    mimeType: mime,
    sizeBytes: effectiveSizeBytes,
    contentHash: contentHash,
  );
  final snippet = (item.content ?? '')
      .trim()
      .split('\n')
      .take(kAttachSnippetLineCount)
      .join(' ');
  final refChip = TrajectoryRef.artifact(
    artifactId: 'file_${item.name}',
    title: item.name,
    kindLabel: isRunnableScriptFileName(item.name)
        ? 'Workspace Script'
        : 'Workspace File',
    snippet: snippet.isEmpty ? item.path : snippet,
  );

  final composer = ref.read(composerProvider.notifier);
  composer.addAttachment(attachment);
  composer.addReference(refChip);
  if (runOutput != null) {
    composer.addReference(
      TrajectoryRef.artifact(
        artifactId: 'run_output_${item.name}',
        title: '${item.name} output',
        kindLabel: 'Script Output',
        snippet: runOutput.isEmpty ? '(no output)' : runOutput,
      ),
    );
  }

  if (!item.isPinned) {
    final now = DateTime.now().millisecondsSinceEpoch;
    ref.read(projectProvider.notifier).pinDocument(
          PinnedDoc(
            id: 'pin_${contentHash.substring(0, 16)}',
            path: item.path,
            name: item.name,
            mimeType: mime,
            sizeBytes: effectiveSizeBytes,
            contentHash: contentHash,
            pinnedAtMs: now,
          ),
        );
  }

  if (showSnackBar) {
    _showAttachedSnackBar(context: context, ref: ref, fileName: item.name);
  }
}

void _showAttachedSnackBar({
  required BuildContext context,
  required WidgetRef ref,
  required String fileName,
}) {
  final messenger = ScaffoldMessenger.of(context);
  messenger.clearSnackBars();
  NotificationCoordinator.notifyMessenger(
    messenger,
    SnackBar(
      duration: const Duration(milliseconds: 2200),
      showCloseIcon: true,
      dismissDirection: DismissDirection.horizontal,
      behavior: SnackBarBehavior.floating,
      content: Text(
        'Added "$fileName" to Chat context',
        style: const TextStyle(
          fontFamily: 'Roboto',
          color: Color(0xFFF1F3F7),
          fontSize: 13.0,
          fontWeight: FontWeight.w500,
        ),
      ),
      action: SnackBarAction(
        label: 'Go to Chat',
        onPressed: () {
          messenger.clearSnackBars();
          ref.read(routerProvider.notifier).openChat();
        },
      ),
    ),
  );
}
