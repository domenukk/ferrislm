import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import 'memory_vault_card_constants.dart';

/// Responsive form for creating and persisting new memory topics with 3-tier
/// viewport adaptations (`isVeryNarrow` <340dp, `isCompact` <480dp, standard desktop row).
class MemoryVaultNewTopicForm extends StatelessWidget {
  final TextEditingController newTopicKeyController;
  final TextEditingController newTopicContentController;
  final VoidCallback onAddTopic;

  const MemoryVaultNewTopicForm({
    super.key,
    required this.newTopicKeyController,
    required this.newTopicContentController,
    required this.onAddTopic,
  });

  Widget _buildKeyField() {
    return TextField(
      key: const Key(
        ToolActionConstants.memoryVaultNewTopicKeyFieldKey,
      ),
      controller: newTopicKeyController,
      decoration: const InputDecoration(
        isDense: true,
        hintText: MemoryVaultCardConstants.newTopicKeyHint,
      ),
    );
  }

  Widget _buildContentField() {
    return TextField(
      key: const Key(
        ToolActionConstants.memoryVaultNewTopicContentFieldKey,
      ),
      controller: newTopicContentController,
      minLines: 1,
      maxLines: 4,
      decoration: const InputDecoration(
        isDense: true,
        hintText: MemoryVaultCardConstants.newTopicContentHint,
      ),
    );
  }

  Widget _buildAddButton() {
    return OutlinedButton.icon(
      key: const Key(
        ToolActionConstants.memoryVaultAddTopicButtonKey,
      ),
      icon: const Icon(
        Icons.add_rounded,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: const Text(
        MemoryVaultCardConstants.addTopicButtonLabel,
      ),
      onPressed: onAddTopic,
    );
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.memoryVaultBreakpoint;

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildKeyField(),
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildContentField(),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Align(
                alignment: Alignment.centerRight,
                child: _buildAddButton(),
              ),
            ],
          );
        }

        return Row(
          children: <Widget>[
            SizedBox(
              width: LayoutConstants.memoryVaultKeyFieldWidth,
              child: _buildKeyField(),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(child: _buildContentField()),
            const SizedBox(width: LayoutConstants.spacingSmall),
            _buildAddButton(),
          ],
        );
      },
    );
  }
}
