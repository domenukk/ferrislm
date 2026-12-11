import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../rust/api/personal_assistant.dart';
import 'channels_and_webhooks_card_constants.dart';

/// Renders a single messaging channel gateway row (Telegram, Slack, Discord, Webhook Chat)
/// with its enable/disable switch, token secret input, authorized sender IDs, save button,
/// and responsive layout adapting across desktop, tablet, and mobile viewports.
class ChannelGatewayRow extends StatelessWidget {
  const ChannelGatewayRow({
    super.key,
    required this.channel,
    required this.secretController,
    required this.allowlistController,
    this.errorText,
    required this.onToggleEnabled,
    required this.onSave,
  });

  final ChannelGatewayEntryDto channel;
  final TextEditingController secretController;
  final TextEditingController allowlistController;
  final String? errorText;
  final ValueChanged<bool> onToggleEnabled;
  final VoidCallback onSave;

  static Key channelRowKey(String id) =>
      Key('${ToolActionConstants.channelRowPrefix}${id}_row');
  static Key channelEnabledSwitchKey(String id) =>
      Key('${ToolActionConstants.channelEnabledPrefix}$id');
  static Key channelTokenFieldKey(String id) =>
      Key('${ToolActionConstants.channelTokenPrefix}$id');
  static Key channelAllowedUsersFieldKey(String id) =>
      Key('${ToolActionConstants.channelAllowedUsersPrefix}$id');
  static Key channelSaveButtonKey(String id) =>
      Key('${ToolActionConstants.channelSavePrefix}$id');
  static Key channelWarningKey(String id) =>
      Key('${ToolActionConstants.channelWarningPrefix}$id');

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String id = channel.channelId;

    return Column(
      key: channelRowKey(id),
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        SwitchListTile(
          key: channelEnabledSwitchKey(id),
          dense: true,
          contentPadding: EdgeInsets.zero,
          title: Text(
            ChannelsAndWebhooksCardConstants.channelLabel(id),
            style: theme.textTheme.bodyMedium?.copyWith(
              fontWeight: FontWeight.w600,
            ),
          ),
          subtitle: Text(
            ChannelsAndWebhooksCardConstants.channelSubtitle(
              mode: channel.defaultExecutionMode,
              senders: channel.allowedSenderIds,
            ),
          ),
          value: channel.enabled,
          onChanged: onToggleEnabled,
        ),
        LayoutBuilder(builder: _buildInputsLayout),
        if (errorText != null)
          Padding(
            padding: const EdgeInsets.only(top: LayoutConstants.spacingTiny),
            child: Text(
              errorText!,
              key: channelWarningKey(id),
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.error,
              ),
            ),
          ),
      ],
    );
  }

  Widget _buildInputsLayout(BuildContext context, BoxConstraints constraints) {
    final String id = channel.channelId;
    final bool isCompact =
        constraints.maxWidth < LayoutConstants.channelsCompactBreakpoint;
    final bool isVeryNarrow =
        constraints.maxWidth < LayoutConstants.webhooksNarrowBreakpoint;
    final bool isMedium = constraints.maxWidth <
        ChannelsAndWebhooksCardConstants.mediumLabelBreakpoint;

    final Widget secretField = TextField(
      key: channelTokenFieldKey(id),
      controller: secretController,
      decoration: InputDecoration(
        isDense: true,
        labelText: ChannelsAndWebhooksCardConstants.secretFieldLabel(
          id,
          isCompact: isCompact,
        ),
      ),
    );

    final Widget allowlistField = TextField(
      key: channelAllowedUsersFieldKey(id),
      controller: allowlistController,
      decoration: InputDecoration(
        isDense: true,
        labelText: ChannelsAndWebhooksCardConstants.allowedSendersFieldLabel(
          isCompact: isCompact,
          isVeryNarrow: isVeryNarrow,
          isMedium: isMedium,
        ),
        hintText: ChannelsAndWebhooksCardConstants.allowedSendersHint,
      ),
    );

    final Widget saveButton = SizedBox(
      height: 38.0,
      child: OutlinedButton(
        key: channelSaveButtonKey(id),
        onPressed: onSave,
        style: OutlinedButton.styleFrom(
          minimumSize: const Size(64, 36),
        ),
        child: const Text(
          ChannelsAndWebhooksCardConstants.saveChannelButtonLabel,
        ),
      ),
    );

    if (isCompact) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          secretField,
          const SizedBox(height: LayoutConstants.spacingSmall),
          Row(
            children: <Widget>[
              Expanded(child: allowlistField),
              const SizedBox(width: LayoutConstants.spacingSmall),
              saveButton,
            ],
          ),
        ],
      );
    }

    return Row(
      children: <Widget>[
        Expanded(child: secretField),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(child: allowlistField),
        const SizedBox(width: LayoutConstants.spacingSmall),
        saveButton,
      ],
    );
  }
}
