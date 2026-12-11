import 'package:ferrislm_app/src/core/notifications/notification_coordinator.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/features/platform/clipboard_image_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/features/platform/clipboard_image_io.dart'
    if (dart.library.js_interop) 'package:ferrislm_app/src/features/platform/clipboard_image_web.dart';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

/// The format of the content being copied.
enum CopyFormat {
  markdown('Markdown'),
  codeBlock('Code Block'),
  artifactContent('Artifact Content'),
  diffHunk('Diff Hunk'),
  conversationTranscript('Conversation Transcript');

  final String label;
  const CopyFormat(this.label);
}

/// The result of a user deciding what to do with pasted content.
enum PasteAction { attachAsFile, pasteInline, cancel }

/// A service to handle platform clipboard interactions safely.
/// Note: Clipboard access is strictly user-gesture driven in Flutter UI.
/// NO agent tool can read clipboard contents.
class PlatformClipboardService {
  const PlatformClipboardService();

  static const int longPasteCharThreshold = 2500;
  static const int longPasteLineThreshold = 60;

  /// Optional test injection hook for deterministic clipboard image paste widget tests.
  static Uint8List? debugClipboardImageBytes;

  /// Installs any platform paste event listener (e.g. Web DOM `paste`) eagerly.
  static void ensurePasteListenerInstalled() =>
      ensurePlatformClipboardPasteListenerInstalled();

  /// Copies text to the clipboard and shows a structured rich feedback toast.
  Future<void> copyToClipboard(
    BuildContext context,
    String text,
    CopyFormat format,
  ) async {
    await Clipboard.setData(ClipboardData(text: text));
    if (context.mounted) {
      NotificationCoordinator.notifyFromSnackBar(
        context,
        SnackBar(
          content: Text(
            '${StringConstants.copiedPrefix}${format.label}${StringConstants.toClipboardSuffix}',
          ),
          behavior: SnackBarBehavior.floating,
        ),
      );
    }
  }

  /// Pastes text from the clipboard.
  Future<String?> pasteTextFromClipboard() async {
    final String? direct = await readPlatformClipboardTextDirect();
    if (direct != null) {
      return direct;
    }
    final data = await Clipboard.getData(Clipboard.kTextPlain);
    return data?.text;
  }

  /// Reads image bytes (PNG/JPEG/WebP) from the clipboard if present.
  Future<Uint8List?> pasteImageFromClipboard() async {
    final override = debugClipboardImageBytes;
    if (override != null && override.isNotEmpty) {
      return override;
    }
    return readPlatformClipboardImageBytes();
  }

  /// Checks if the provided text exceeds the long paste threshold.
  bool exceedsLongPasteThreshold(String text) {
    if (text.length > longPasteCharThreshold) {
      return true;
    }
    final lineCount = '\n'.allMatches(text).length + 1;
    if (lineCount > longPasteLineThreshold) {
      return true;
    }
    return false;
  }
}
