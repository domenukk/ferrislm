import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/shortcuts_help_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:flutter/material.dart';

import 'clipboard_service.dart';

typedef LongPasteDialog = LongPastePromptDialog;

class LongPastePromptDialog extends StatelessWidget {
  final String textToPaste;

  const LongPastePromptDialog({super.key, required this.textToPaste});

  /// Displays [LongPastePromptDialog] via [ModalGate.show] (`max_concurrent_modals == 1`).
  static Future<PasteAction?> show(
    BuildContext context, {
    required String textToPaste,
  }) {
    return ModalGate.show<PasteAction>(
      context: context,
      builder: (_) => LongPastePromptDialog(textToPaste: textToPaste),
    );
  }

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    final double screenWidth = MediaQuery.sizeOf(context).width;
    final bool isCompact = screenWidth < LayoutConstants.dialogDefaultMaxWidth;

    return AlertDialog(
      key: const Key(ShortcutsHelpConstants.longPasteDialogKey),
      insetPadding: EdgeInsets.symmetric(
        horizontal: isCompact
            ? LayoutConstants.spacingLarge
            : LayoutConstants.dialogInsetPaddingWide,
        vertical: LayoutConstants.spacingXLarge,
      ),
      title: const Text(StringConstants.longTextDetected),
      content: Text(
        ShortcutsHelpConstants.longPasteDescription(textToPaste.length),
      ),
      actionsOverflowButtonSpacing: LayoutConstants.spacingSmall,
      actionsOverflowDirection: VerticalDirection.up,
      actions: [
        TextButton(
          key: const Key(ShortcutsHelpConstants.longPasteCancelButtonKey),
          onPressed: () => Navigator.of(context).pop(PasteAction.cancel),
          child: const Text(StringConstants.cancel),
        ),
        OutlinedButton.icon(
          key: const Key(ShortcutsHelpConstants.longPasteInlineButtonKey),
          icon: const Icon(
            Icons.notes_rounded,
            size: ShortcutsHelpConstants.buttonIconSize,
          ),
          style: OutlinedButton.styleFrom(
            foregroundColor: colors.onSurface,
            side: BorderSide(color: colors.outline),
          ),
          onPressed: () => Navigator.of(context).pop(PasteAction.pasteInline),
          label: const Text(StringConstants.pasteInlineComposer),
        ),
        FilledButton.icon(
          key: const Key(ShortcutsHelpConstants.longPasteAttachFileButtonKey),
          icon: const Icon(
            Icons.attach_file_rounded,
            size: ShortcutsHelpConstants.buttonIconSize,
          ),
          onPressed: () => Navigator.of(context).pop(PasteAction.attachAsFile),
          label: const Text(StringConstants.attachSandboxedFile),
        ),
      ],
    );
  }
}
