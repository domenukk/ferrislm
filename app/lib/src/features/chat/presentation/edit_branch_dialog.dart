import 'package:flutter/material.dart';

import '../../../core/constants/conversation_dialogs_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../composer/presentation/widgets/attachment_dialog_helpers.dart';

/// Dialog allowing user to modify prompt content and fork a new sibling conversational branch.
class EditBranchDialog extends StatefulWidget {
  final String initialText;
  final ValueChanged<String> onConfirm;

  const EditBranchDialog({
    super.key,
    required this.initialText,
    required this.onConfirm,
  });

  /// Displays the edit-and-branch dialog.
  static Future<void> show(
    BuildContext context, {
    required String initialText,
    required ValueChanged<String> onConfirm,
  }) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      builder: (context) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: EditBranchDialog(
          initialText: initialText,
          onConfirm: onConfirm,
        ),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  @override
  State<EditBranchDialog> createState() => _EditBranchDialogState();
}

class _EditBranchDialogState extends State<EditBranchDialog> {
  late final TextEditingController _controller;

  @override
  void initState() {
    super.initState();
    _controller = TextEditingController(text: widget.initialText);
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isNarrow =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return AlertDialog(
      key: const Key(ConversationDialogsConstants.editBranchDialogKey),
      insetPadding: EdgeInsets.symmetric(
        horizontal: isNarrow
            ? LayoutConstants.spacingLarge
            : LayoutConstants.dialogInsetPaddingWide,
        vertical: LayoutConstants.iconSizeMedium,
      ),
      title: Row(
        children: <Widget>[
          Expanded(
            child: Text(
              ConversationDialogsConstants.editBranchTitle,
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
          IconButton(
            icon: const Icon(Icons.close, size: 18.0),
            tooltip: StringConstants.close,
            visualDensity: VisualDensity.compact,
            onPressed: () => Navigator.of(context).pop(),
          ),
        ],
      ),
      content: SizedBox(
        width: ConversationDialogsConstants.editBranchDialogMaxWidth,
        child: TextField(
          key: const Key(ConversationDialogsConstants.editBranchInputFieldKey),
          controller: _controller,
          minLines: 3,
          maxLines: LayoutConstants.composerMaxLines,
          autofocus: true,
          decoration: const InputDecoration(
            hintText: StringConstants.editPromptHint,
          ),
        ),
      ),
      actionsOverflowDirection: VerticalDirection.up,
      actions: <Widget>[
        TextButton(
          key: const Key(
            ConversationDialogsConstants.editBranchCancelButtonKey,
          ),
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(ConversationDialogsConstants.cancelLabel),
        ),
        FilledButton(
          key: const Key(
            ConversationDialogsConstants.editBranchConfirmButtonKey,
          ),
          onPressed: () {
            final text = _controller.text.trim();
            if (text.isNotEmpty) {
              widget.onConfirm(text);
              Navigator.of(context).pop();
            }
          },
          child: const Text(ConversationDialogsConstants.editAndBranchLabel),
        ),
      ],
    );
  }
}
