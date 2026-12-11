import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/utils/file_ingestion_helper.dart';
import '../../chat/models/wire_attachment.dart';
import '../../chat/widgets/wire_resource_link.dart';
import '../../project/models/project_workspace.dart';
import '../providers/composer_provider.dart';
import 'attachment_item.dart';
import 'trajectory_quote_link.dart';
import 'trajectory_ref.dart';

/// Strongly-typed payload hierarchy for universal drag-and-drop into [ChatComposer].
@immutable
sealed class ComposerDropPayload {
  const ComposerDropPayload();
}

/// Drag payload representing a workspace file or line-range slice.
@immutable
final class WorkspaceFileDropPayload extends ComposerDropPayload {
  final String filePath;
  final String? displayName;
  final int? startLine;
  final int? endLine;
  final String? snippet;
  final Uint8List? bytes;
  final String? mimeType;

  const WorkspaceFileDropPayload({
    required this.filePath,
    this.displayName,
    this.startLine,
    this.endLine,
    this.snippet,
    this.bytes,
    this.mimeType,
  });

  /// Clean filename/basename for compact pill rendering.
  String get effectiveFileName {
    final String? explicit = displayName?.trim();
    if (explicit != null && explicit.isNotEmpty) {
      return explicit;
    }
    return TrajectoryRef.extractFileBasename(filePath);
  }
}

/// Drag payload representing an active or completed child subagent.
@immutable
final class SubagentDropPayload extends ComposerDropPayload {
  final String subagentId;
  final String handle;
  final String? role;
  final String? status;
  final String? modelId;
  final String? snippet;

  const SubagentDropPayload({
    required this.subagentId,
    required this.handle,
    this.role,
    this.status,
    this.modelId,
    this.snippet,
  });

  /// Canonical `@handle` label for drag feedback pills.
  String get formattedHandle {
    String clean = handle.trim();
    if (clean.startsWith('@subagent:')) {
      clean = clean.substring(10).trim();
    } else if (clean.startsWith('@agent:')) {
      clean = clean.substring(7).trim();
    }
    if (clean.isEmpty) {
      clean = subagentId.trim();
    }
    return clean.startsWith('@') ? clean : '@$clean';
  }
}

/// Drag payload representing a marked text selection from a trajectory turn, editor, or external source.
@immutable
final class SelectedTextDropPayload extends ComposerDropPayload {
  final String selectedText;
  final String? messageId;
  final int? turnNumber;
  final String? roleName;
  final String? sourceFilePath;
  final int? startLine;
  final int? endLine;

  const SelectedTextDropPayload({
    required this.selectedText,
    this.messageId,
    this.turnNumber,
    this.roleName,
    this.sourceFilePath,
    this.startLine,
    this.endLine,
  });
}

/// Drag payload representing an external OS/browser file, photo, or audio clip dropped onto the composer.
@immutable
final class ExternalMediaOrFileDropPayload extends ComposerDropPayload {
  final String filename;
  final Uint8List bytes;
  final String? mimeType;
  final String? filePath;

  const ExternalMediaOrFileDropPayload({
    required this.filename,
    required this.bytes,
    this.mimeType,
    this.filePath,
  });
}

/// Universal drop dispatcher routing internal widget drags and external OS/browser drops into [ComposerNotifier].
abstract final class ComposerDropHandler {
  /// Applies any supported drop [data] to the active [composerProvider] via [ref].
  static bool applyDropToComposer({
    required WidgetRef ref,
    required Object data,
    int? cursorOffset,
    VoidCallback? onSyncController,
    ValueChanged<int>? onCursorUpdated,
  }) {
    return applyDropToNotifier(
      notifier: ref.read(composerProvider.notifier),
      currentText: ref.read(composerProvider).displayText,
      data: data,
      cursorOffset: cursorOffset,
      onSyncController: onSyncController,
      onCursorUpdated: onCursorUpdated,
    );
  }

  /// Applies any supported drop [data] directly to [notifier].
  static bool applyDropToNotifier({
    required ComposerNotifier notifier,
    required String currentText,
    required Object data,
    int? cursorOffset,
    VoidCallback? onSyncController,
    ValueChanged<int>? onCursorUpdated,
  }) {
    if (data is WorkspaceFileDropPayload) {
      final Uint8List? rawBytes = data.bytes;
      final String effectiveMime = (data.mimeType?.trim().isNotEmpty ?? false)
          ? data.mimeType!.trim().toLowerCase()
          : FileIngestionHelper.detectMimeType(data.effectiveFileName)
              .toLowerCase();
      final bool isMediaPayload = rawBytes != null &&
          rawBytes.isNotEmpty &&
          (effectiveMime.startsWith('image/') ||
              effectiveMime.startsWith('audio/') ||
              effectiveMime.startsWith('video/'));
      if (isMediaPayload) {
        unawaited(
          FileIngestionHelper.createFromBytesAsync(
            filename: data.effectiveFileName,
            bytes: rawBytes,
            mimeTypeOverride: effectiveMime,
          ).then(notifier.addAttachment),
        );
        return true;
      }
      notifier.addReference(
        TrajectoryRef.workspaceFile(
          filePath: data.filePath,
          startLine: data.startLine,
          endLine: data.endLine,
          snippet: data.snippet,
        ),
      );
      return true;
    }

    if (data is SubagentDropPayload) {
      notifier.addReference(
        TrajectoryRef.subagent(
          subagentId: data.subagentId,
          handle: data.handle,
          role: data.role,
          status: data.status,
          modelId: data.modelId,
          snippet: data.snippet,
        ),
      );
      return true;
    }

    if (data is SelectedTextDropPayload) {
      final String trimmedSelection = data.selectedText.trim();
      if (trimmedSelection.isEmpty) {
        return false;
      }
      final String? msgId = data.messageId?.trim();
      if (msgId != null && msgId.isNotEmpty) {
        notifier.insertTrajectoryQuote(
          TrajectoryQuoteLink.fromSelection(
            messageId: msgId,
            turnNumber: data.turnNumber,
            roleName: data.roleName ?? 'Assistant',
            selectedText: trimmedSelection,
          ),
        );
        onSyncController?.call();
        return true;
      }
      if (data.sourceFilePath != null &&
          data.sourceFilePath!.trim().isNotEmpty) {
        notifier.addReference(
          TrajectoryRef.workspaceFile(
            filePath: data.sourceFilePath!,
            startLine: data.startLine,
            endLine: data.endLine,
            snippet: trimmedSelection,
          ),
        );
      }
      _appendTextToComposer(
        notifier: notifier,
        currentText: currentText,
        addition: trimmedSelection,
        cursorOffset: cursorOffset,
        onSyncController: onSyncController,
        onCursorUpdated: onCursorUpdated,
      );
      return true;
    }

    if (data is ExternalMediaOrFileDropPayload) {
      final String cleanName = data.filename.trim().isNotEmpty
          ? TrajectoryRef.extractFileBasename(data.filename)
          : (data.filePath != null && data.filePath!.trim().isNotEmpty
              ? TrajectoryRef.extractFileBasename(data.filePath!)
              : 'dropped_file');
      unawaited(
        FileIngestionHelper.createFromBytesAsync(
          filename: cleanName,
          bytes: data.bytes,
          mimeTypeOverride: (data.mimeType?.trim().isNotEmpty ?? false)
              ? data.mimeType!.trim()
              : null,
        ).then(notifier.addAttachment),
      );
      return true;
    }

    if (data is AttachmentItem) {
      notifier.addAttachment(data);
      return true;
    }

    if (data is WireAttachment) {
      notifier.addAttachment(
        AttachmentItem(
          id: data.hash,
          name: data.name,
          mimeType: data.mimeType,
          sizeBytes: data.sizeBytes,
          contentHash: data.hash,
          measuredTokens: data.measuredTokens,
        ),
      );
      return true;
    }

    if (data is TrajectoryRef) {
      notifier.addReference(data);
      return true;
    }

    if (data is TrajectoryQuoteLink) {
      notifier.insertTrajectoryQuote(data);
      onSyncController?.call();
      return true;
    }

    if (data is ProjectFileItem) {
      if (data.isDirectory) {
        return false;
      }
      notifier.addReference(
        TrajectoryRef.workspaceFile(
          filePath: data.path,
          snippet: data.content,
        ),
      );
      return true;
    }

    if (data is WireResourceLink) {
      if (data.kind == ResourceLinkKind.file ||
          data.kind == ResourceLinkKind.symbol) {
        notifier.addReference(
          TrajectoryRef.workspaceFile(
            filePath: data.effectivePath,
            startLine: data.line,
            endLine: data.endLine,
          ),
        );
        return true;
      }
      return false;
    }

    if (data is String) {
      final String trimmed = data.trim();
      if (trimmed.isEmpty) {
        return false;
      }
      if (trimmed.startsWith('@file:')) {
        notifier.addReference(
          TrajectoryRef.workspaceFile(filePath: trimmed),
        );
        return true;
      }
      if (trimmed.startsWith('@subagent:') || trimmed.startsWith('@agent:')) {
        final String handlePart = trimmed.contains(':')
            ? trimmed.substring(trimmed.indexOf(':') + 1).trim()
            : trimmed;
        notifier.addReference(
          TrajectoryRef.subagent(
            subagentId: handlePart,
            handle: handlePart,
          ),
        );
        return true;
      }
      final TrajectoryRefKind? tokenKind = TrajectoryRefKind.fromToken(trimmed);
      if (tokenKind != null && !trimmed.contains(' ')) {
        notifier.addReference(
          TrajectoryRef(
            handle: trimmed,
            kind: tokenKind,
            title: trimmed,
            snippet: trimmed,
          ),
        );
        return true;
      }
      _appendTextToComposer(
        notifier: notifier,
        currentText: currentText,
        addition: trimmed,
        cursorOffset: cursorOffset,
        onSyncController: onSyncController,
        onCursorUpdated: onCursorUpdated,
      );
      return true;
    }

    return false;
  }

  static bool _isWhitespaceCodeUnit(int cu) =>
      cu == 0x20 || cu == 0x09 || cu == 0x0A || cu == 0x0D;

  static void _appendTextToComposer({
    required ComposerNotifier notifier,
    required String currentText,
    required String addition,
    int? cursorOffset,
    VoidCallback? onSyncController,
    ValueChanged<int>? onCursorUpdated,
  }) {
    if (cursorOffset != null) {
      final int clamped = cursorOffset.clamp(0, currentText.length);
      final String before = currentText.substring(0, clamped);
      final String after = currentText.substring(clamped);
      final String leading = (before.isNotEmpty &&
              !_isWhitespaceCodeUnit(before.codeUnitAt(before.length - 1)))
          ? ' '
          : '';
      final String trailing =
          (after.isNotEmpty && !_isWhitespaceCodeUnit(after.codeUnitAt(0)))
              ? ' '
              : '';
      final String combined = '$before$leading$addition$trailing$after';
      final int nextCursor = before.length +
          leading.length +
          addition.length +
          (trailing.isNotEmpty ? 1 : 0);
      notifier.updateText(combined);
      if (onCursorUpdated != null) {
        onCursorUpdated(nextCursor);
      } else {
        onSyncController?.call();
      }
      return;
    }
    final String existing = currentText.trimRight();
    final String combined = existing.isEmpty ? addition : '$existing $addition';
    notifier.updateText(combined);
    onSyncController?.call();
  }
}
