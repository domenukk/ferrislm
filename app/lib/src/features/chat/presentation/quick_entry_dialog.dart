import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/constants/string_constants.dart';
import '../../../core/notifications/modal_gate.dart';
import '../../../core/router/app_router.dart';
import '../../composer/models/attachment_item.dart';
import '../../composer/presentation/widgets/attachment_dialog_helpers.dart';
import '../../conversation/providers/conversation_list_provider.dart';
import '../../settings/providers/settings_provider.dart';
import '../providers/chat_provider.dart';

/// Floating Spotlight-style quick entry overlay bar summoned via Alt+Space on desktop.
class QuickEntryDialog extends ConsumerStatefulWidget {
  const QuickEntryDialog({super.key});

  /// Displays the quick entry dialog.
  static Future<void> show(BuildContext context) {
    bool completed = false;
    return ModalGate.show<void>(
      context: context,
      barrierDismissible: true,
      builder: (ctx) => ModalGateDisposeGuard(
        isCompleted: () => completed,
        child: const Align(
          alignment: Alignment.topCenter,
          child: Padding(
            padding: EdgeInsets.only(top: 80.0),
            child: Dialog(
              insetPadding: EdgeInsets.symmetric(
                horizontal: LayoutConstants.spacingLarge,
              ),
              child: QuickEntryDialog(),
            ),
          ),
        ),
      ),
    ).whenComplete(() {
      completed = true;
    });
  }

  @override
  ConsumerState<QuickEntryDialog> createState() => _QuickEntryDialogState();
}

class _QuickEntryDialogState extends ConsumerState<QuickEntryDialog> {
  final TextEditingController _controller = TextEditingController();

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  Future<void> _handleSubmit([bool forceNewChat = false]) async {
    final String text = _controller.text.trim();
    if (text.isEmpty && !forceNewChat) {
      return;
    }

    final chatNotifier = ref.read(chatProvider.notifier);
    final convNotifier = ref.read(conversationListProvider.notifier);
    final String preset = ref.read(settingsProvider).activePreset;
    final routerNotifier = ref.read(routerProvider.notifier);
    Navigator.of(context).pop();
    if (forceNewChat) {
      final String? newId = await convNotifier.createConversation(preset);
      if (newId != null) {
        await chatNotifier.loadConversation(newId);
        routerNotifier.openConversation(newId);
      }
      if (text.isEmpty) {
        return;
      }
    }
    await chatNotifier.sendMessage(text, const <AttachmentItem>[]);
  }

  Future<void> _pasteClipboard() async {
    final data = await Clipboard.getData(Clipboard.kTextPlain);
    if (data?.text != null && data!.text!.isNotEmpty) {
      _controller.text = '${_controller.text} ${data.text}'.trim();
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isPhone =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;

    return Container(
      constraints: const BoxConstraints(maxWidth: 580.0),
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHigh,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusLarge),
        boxShadow: <BoxShadow>[
          BoxShadow(
            color: Colors.black.withValues(alpha: 0.2),
            blurRadius: 20.0,
            offset: const Offset(0, 8),
          ),
        ],
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          _buildInputRow(context, theme),
          const Divider(height: LayoutConstants.spacingMedium),
          _buildQuickActionChips(theme, isPhone),
        ],
      ),
    );
  }

  Widget _buildInputRow(BuildContext context, ThemeData theme) {
    return Row(
      children: <Widget>[
        Icon(
          Icons.bolt,
          color: theme.colorScheme.onSurfaceVariant,
          size: LayoutConstants.iconSizeMedium,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: TextField(
            controller: _controller,
            autofocus: true,
            textInputAction: TextInputAction.send,
            onSubmitted: (_) => _handleSubmit(false),
            decoration: const InputDecoration(
              hintText: StringConstants.quickEntryPlaceholder,
              border: InputBorder.none,
              isDense: true,
            ),
          ),
        ),
        IconButton(
          icon: const Icon(Icons.send),
          tooltip: StringConstants.send,
          constraints: const BoxConstraints(
            minWidth: LayoutConstants.minTouchTargetSize,
            minHeight: LayoutConstants.minTouchTargetSize,
          ),
          onPressed: () => _handleSubmit(false),
        ),
        if (Navigator.of(context).canPop())
          IconButton(
            key: const Key('quick_entry_close_button'),
            icon: const Icon(Icons.close_rounded, size: 18),
            tooltip: 'Close',
            constraints: const BoxConstraints(
              minWidth: 32,
              minHeight: 32,
            ),
            onPressed: () => Navigator.of(context).maybePop(),
          ),
      ],
    );
  }

  Widget _buildQuickActionChips(ThemeData theme, bool isPhone) {
    return Wrap(
      spacing: LayoutConstants.spacingSmall,
      runSpacing: LayoutConstants.spacingTiny,
      crossAxisAlignment: WrapCrossAlignment.center,
      children: <Widget>[
        ActionChip(
          avatar: const Icon(
            Icons.content_paste,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text(StringConstants.pasteClipboard),
          onPressed: _pasteClipboard,
        ),
        ActionChip(
          avatar: const Icon(
            Icons.add,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text(StringConstants.newChat),
          onPressed: () => _handleSubmit(true),
        ),
        if (!isPhone) ...<Widget>[
          const SizedBox(width: LayoutConstants.spacingSmall),
          Text(
            StringConstants.quickEntryKeybindingsHint,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ],
    );
  }
}
