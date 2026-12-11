import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../rust/api/personal_assistant.dart';
import 'channels_and_webhooks_card_constants.dart';

/// Renders the inbound webhook endpoints section of [ChannelsAndWebhooksCard],
/// including the list of existing webhooks with their secrets, signature headers,
/// target conversations, delete actions, and the responsive creation form.
class WebhookEndpointsSection extends StatelessWidget {
  const WebhookEndpointsSection({
    super.key,
    required this.webhooks,
    required this.newHookIdController,
    required this.newHookSecretController,
    required this.newHookTargetConvController,
    required this.onRemoveWebhook,
    required this.onAddWebhook,
  });

  final List<WebhookEndpointEntryDto> webhooks;
  final TextEditingController newHookIdController;
  final TextEditingController newHookSecretController;
  final TextEditingController newHookTargetConvController;
  final ValueChanged<String> onRemoveWebhook;
  final VoidCallback onAddWebhook;

  static const Key newHookIdFieldKey =
      Key(ToolActionConstants.webhookNewHookIdFieldKey);
  static const Key newHookSecretFieldKey =
      Key(ToolActionConstants.webhookNewSecretFieldKey);
  static const Key newHookTargetConvFieldKey =
      Key(ToolActionConstants.webhookNewTargetConvFieldKey);
  static const Key addWebhookButtonKey =
      Key(ToolActionConstants.webhookAddButtonKey);

  static Key webhookTileKey(String hookId) =>
      Key('${ToolActionConstants.webhookTilePrefix}$hookId');
  static Key webhookDeleteButtonKey(String hookId) =>
      Key('${ToolActionConstants.webhookDeletePrefix}$hookId');

  Widget _buildWebhookTile(WebhookEndpointEntryDto webhook) {
    return ListTile(
      key: webhookTileKey(webhook.hookId),
      dense: true,
      contentPadding: EdgeInsets.zero,
      title: Text(webhook.hookId),
      subtitle: Text(
        ChannelsAndWebhooksCardConstants.webhookSubtitle(
          secret: webhook.secretKeyName,
          header: webhook.signatureHeader,
          target: webhook.targetConversationId,
        ),
        maxLines: 2,
        overflow: TextOverflow.ellipsis,
      ),
      trailing: IconButton(
        key: webhookDeleteButtonKey(webhook.hookId),
        icon: const Icon(
          Icons.delete_outline_rounded,
          size: LayoutConstants.iconSizeSmallMedium,
        ),
        constraints: const BoxConstraints(
          minWidth: 36.0,
          minHeight: 36.0,
        ),
        tooltip: ChannelsAndWebhooksCardConstants.removeWebhookTooltip,
        onPressed: () => onRemoveWebhook(webhook.hookId),
      ),
    );
  }

  Widget _buildFormFieldsLayout({
    required bool isVeryNarrow,
    required bool isCompact,
    required Widget hookIdField,
    required Widget secretField,
    required Widget convField,
    required Widget addButton,
  }) {
    if (isVeryNarrow) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          hookIdField,
          const SizedBox(height: LayoutConstants.spacingSmall),
          secretField,
          const SizedBox(height: LayoutConstants.spacingSmall),
          convField,
          const SizedBox(height: LayoutConstants.spacingSmall),
          addButton,
        ],
      );
    }

    if (isCompact) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          Row(
            children: <Widget>[
              Expanded(child: hookIdField),
              const SizedBox(width: LayoutConstants.spacingSmall),
              Expanded(child: secretField),
            ],
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Row(
            children: <Widget>[
              Expanded(child: convField),
              const SizedBox(width: LayoutConstants.spacingSmall),
              addButton,
            ],
          ),
        ],
      );
    }

    return Row(
      children: <Widget>[
        Expanded(child: hookIdField),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(child: secretField),
        const SizedBox(width: LayoutConstants.spacingSmall),
        SizedBox(
          width: LayoutConstants.webhookConvFieldWidth,
          child: convField,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        addButton,
      ],
    );
  }

  Widget _buildCreationForm() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.webhooksCompactBreakpoint;
        final bool isVeryNarrow =
            constraints.maxWidth < LayoutConstants.webhooksNarrowBreakpoint;
        final bool isMedium = constraints.maxWidth <
            ChannelsAndWebhooksCardConstants.mediumLabelBreakpoint;

        final Widget hookIdField = TextField(
          key: newHookIdFieldKey,
          controller: newHookIdController,
          decoration: InputDecoration(
            isDense: true,
            hintText: (isMedium && !isCompact && !isVeryNarrow)
                ? ChannelsAndWebhooksCardConstants.hookIdCompactHint
                : ChannelsAndWebhooksCardConstants.hookIdHint,
          ),
        );

        final Widget secretField = TextField(
          key: newHookSecretFieldKey,
          controller: newHookSecretController,
          decoration: const InputDecoration(
            isDense: true,
            hintText: ChannelsAndWebhooksCardConstants.secretKeyNameHint,
          ),
        );

        final Widget convField = TextField(
          key: newHookTargetConvFieldKey,
          controller: newHookTargetConvController,
          decoration: const InputDecoration(
            isDense: true,
            hintText: ChannelsAndWebhooksCardConstants.targetConvHint,
          ),
        );

        final Widget addButton = SizedBox(
          height: 38.0,
          child: OutlinedButton.icon(
            key: addWebhookButtonKey,
            icon: const Icon(
              Icons.add_rounded,
              size: LayoutConstants.iconSizeSmall,
            ),
            label: Text(
              isVeryNarrow
                  ? ChannelsAndWebhooksCardConstants
                      .addWebhookCompactButtonLabel
                  : ChannelsAndWebhooksCardConstants.addWebhookButtonLabel,
            ),
            style: OutlinedButton.styleFrom(
              minimumSize: const Size(64, 36),
            ),
            onPressed: onAddWebhook,
          ),
        );

        return _buildFormFieldsLayout(
          isVeryNarrow: isVeryNarrow,
          isCompact: isCompact,
          hookIdField: hookIdField,
          secretField: secretField,
          convField: convField,
          addButton: addButton,
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Text(
          ChannelsAndWebhooksCardConstants.webhooksSectionTitle,
          style: theme.textTheme.titleSmall?.copyWith(
            fontWeight: FontWeight.w600,
          ),
        ),
        const SizedBox(height: LayoutConstants.spacingTiny),
        for (int i = 0; i < webhooks.length; i++) ...<Widget>[
          if (i > 0) const Divider(height: 1.0),
          _buildWebhookTile(webhooks[i]),
        ],
        const SizedBox(height: LayoutConstants.spacingSmall),
        _buildCreationForm(),
      ],
    );
  }
}
