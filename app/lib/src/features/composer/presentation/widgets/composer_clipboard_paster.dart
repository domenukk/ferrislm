import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/utils/file_ingestion_helper.dart';
import '../../../platform/clipboard_service.dart';
import '../../../platform/long_paste_dialog.dart';
import '../../providers/composer_provider.dart';

/// Helper coordinating clipboard image pasting, debug image injections, and long-text attachment prompts.
final class ComposerClipboardPaster {
  const ComposerClipboardPaster({
    required this.ref,
    required this.controller,
    this.onTextInserted,
  });

  final WidgetRef ref;
  final TextEditingController controller;
  final ValueChanged<String>? onTextInserted;

  bool handleDebugClipboardImage() {
    final Uint8List? debugBytes =
        PlatformClipboardService.debugClipboardImageBytes;
    if (debugBytes != null && debugBytes.isNotEmpty) {
      unawaited(_ingestClipboardImageBytes(debugBytes));
      return true;
    }
    return false;
  }

  Future<void> _ingestClipboardImageBytes(Uint8List bytes) async {
    try {
      final attachment = await FileIngestionHelper.createImageAttachmentAsync(
        filename: 'clipboard_${DateTime.now().millisecondsSinceEpoch}',
        pngBytes: bytes,
      );
      if (!ref.context.mounted) return;
      ref.read(composerProvider.notifier).addAttachment(attachment);
    } catch (err, stackTrace) {
      debugPrint(
        '[ComposerClipboardPaster] Clipboard image ingestion failed: $err\n$stackTrace',
      );
      if (ref.context.mounted) {
        ref
            .read(composerProvider.notifier)
            .reportAttachmentFailure('Failed to paste clipboard image: $err');
      }
    }
  }

  Future<void> tryPasteClipboardAsync(BuildContext context) async {
    const PlatformClipboardService clipboard = PlatformClipboardService();
    Uint8List? bytes;
    try {
      bytes = await clipboard.pasteImageFromClipboard();
    } catch (err, stackTrace) {
      debugPrint(
        '[ComposerClipboardPaster] pasteImageFromClipboard failed: $err\n$stackTrace',
      );
    }
    if (!ref.context.mounted) return;
    if (bytes != null && bytes.isNotEmpty) {
      await _ingestClipboardImageBytes(bytes);
      return;
    }
    String? text;
    try {
      text = await clipboard.pasteTextFromClipboard();
    } catch (err, stackTrace) {
      debugPrint(
        '[ComposerClipboardPaster] pasteTextFromClipboard failed: $err\n$stackTrace',
      );
      return;
    }
    if (!ref.context.mounted || text == null || text.isEmpty) {
      return;
    }
    final String resolvedText = text;
    if (!clipboard.exceedsLongPasteThreshold(resolvedText)) {
      insertTextAtSelection(resolvedText);
      return;
    }
    if (!context.mounted) return;
    final PasteAction? action = await showDialog<PasteAction>(
      context: context,
      builder: (_) => LongPastePromptDialog(textToPaste: resolvedText),
    );
    if (!ref.context.mounted ||
        !context.mounted ||
        action == null ||
        action == PasteAction.cancel) {
      return;
    }
    if (action == PasteAction.attachAsFile) {
      try {
        final att = await FileIngestionHelper.createFromTextAsync(
          filename: 'pasted_${DateTime.now().millisecondsSinceEpoch}.txt',
          textContent: resolvedText,
        );
        if (!ref.context.mounted) return;
        ref.read(composerProvider.notifier).addAttachment(att);
      } catch (err, stackTrace) {
        debugPrint(
          '[ComposerClipboardPaster] Long-paste file attachment failed: $err\n$stackTrace',
        );
        if (ref.context.mounted) {
          ref
              .read(composerProvider.notifier)
              .reportAttachmentFailure('Failed to attach pasted text: $err');
        }
      }
    } else if (action == PasteAction.pasteInline) {
      insertTextAtSelection(resolvedText);
    }
  }

  /// Inserts [pastedText] at the active cursor or replaces the current
  /// selection in [controller], falling back to appending at the end when no
  /// valid selection exists.
  void insertTextAtSelection(String pastedText) {
    final String current = controller.text;
    final TextSelection selection = controller.selection;
    final String next;
    final int newCursorOffset;
    if (selection.isValid &&
        selection.start >= 0 &&
        selection.end <= current.length) {
      final int start = selection.start;
      final int end = selection.end;
      next = current.replaceRange(start, end, pastedText);
      newCursorOffset = start + pastedText.length;
    } else {
      next = '$current$pastedText';
      newCursorOffset = next.length;
    }
    final TextEditingValue updatedValue = TextEditingValue(
      text: next,
      selection: TextSelection.collapsed(offset: newCursorOffset),
    );
    ref.read(composerProvider.notifier).updateText(next);
    final String effectiveVisible = ref.read(composerProvider).displayText;
    final TextEditingValue finalValue = effectiveVisible == next
        ? updatedValue
        : TextEditingValue(
            text: effectiveVisible,
            selection: TextSelection.collapsed(
              offset: newCursorOffset.clamp(0, effectiveVisible.length),
            ),
          );
    controller.value = finalValue;
    onTextInserted?.call(effectiveVisible);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (ref.context.mounted &&
          ref.read(composerProvider).displayText == effectiveVisible &&
          controller.text != effectiveVisible) {
        controller.value = finalValue;
      }
    });
  }
}
