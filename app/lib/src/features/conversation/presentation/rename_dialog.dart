import 'package:flutter/material.dart';

import '../../../core/constants/conversation_dialogs_constants.dart';
import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';

/// Modal dialog allowing the user to rename an existing conversation.
class RenameConversationDialog extends StatefulWidget {
  final String currentTitle;
  final ValueChanged<String> onRename;

  const RenameConversationDialog({
    super.key,
    required this.currentTitle,
    required this.onRename,
  });

  /// Displays the rename conversation dialog via [`ModalGate`] (`max_concurrent_modals == 1`).
  static Future<void> show(
    BuildContext context, {
    required String currentTitle,
    required ValueChanged<String> onRename,
  }) {
    return ModalGate.show<void>(
      context: context,
      builder: (context) => RenameConversationDialog(
        currentTitle: currentTitle,
        onRename: onRename,
      ),
    );
  }

  @override
  State<RenameConversationDialog> createState() =>
      _RenameConversationDialogState();
}

class _RenameConversationDialogState extends State<RenameConversationDialog> {
  late final TextEditingController _controller;

  @override
  void initState() {
    super.initState();
    _controller = TextEditingController(text: widget.currentTitle)
      ..selection = TextSelection(
        baseOffset: 0,
        extentOffset: widget.currentTitle.length,
      );
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _submit() {
    final text = _controller.text.trim();
    if (text.isNotEmpty) {
      widget.onRename(text);
      Navigator.of(context).pop();
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final bool isCompact = MediaQuery.sizeOf(context).width <
        ConversationDialogsConstants.renameCompactBreakpoint;
    return AlertDialog(
      key: const Key(ConversationDialogsConstants.renameDialogKey),
      insetPadding: EdgeInsets.symmetric(
        horizontal: isCompact ? 16.0 : 40.0,
        vertical: 24.0,
      ),
      actionsOverflowButtonSpacing: 8.0,
      actionsOverflowDirection: VerticalDirection.up,
      titleTextStyle: theme.textTheme.titleMedium?.copyWith(
        fontWeight: FontWeight.w700,
      ),
      title: Row(
        children: <Widget>[
          OnboardingSvgIcon(
            glyph: OnboardingSvgGlyph.editPen,
            fallbackIcon: Icons.edit_rounded,
            size: LayoutConstants.iconSizeMedium,
            color: theme.colorScheme.onSurfaceVariant,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          const Expanded(
            child: Text(
              StringConstants.renameTitle,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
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
      content: ConstrainedBox(
        constraints: const BoxConstraints(
          maxWidth: ConversationDialogsConstants.renameDialogMaxWidth,
        ),
        child: TextField(
          key: const Key(ConversationDialogsConstants.renameInputFieldKey),
          controller: _controller,
          autofocus: true,
          textInputAction: TextInputAction.done,
          onSubmitted: (_) => _submit(),
          decoration: const InputDecoration(
            hintText: StringConstants.titleInputHint,
          ),
        ),
      ),
      actions: <Widget>[
        TextButton(
          key: const Key(ConversationDialogsConstants.renameCancelButtonKey),
          onPressed: () => Navigator.of(context).pop(),
          child: const Text(StringConstants.cancel),
        ),
        FilledButton(
          key: const Key(ConversationDialogsConstants.renameConfirmButtonKey),
          onPressed: _submit,
          child: const Text(StringConstants.renameConversation),
        ),
      ],
    );
  }
}
