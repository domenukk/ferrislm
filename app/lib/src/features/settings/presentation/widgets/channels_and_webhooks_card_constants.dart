/// Centralized strings, keys, and layout constants for [ChannelsAndWebhooksCard].
abstract final class ChannelsAndWebhooksCardConstants {
  static const String cardTitle = 'Messaging Channels & Webhooks';
  static const String cardSubtitle =
      'Inbound messaging bridges and webhook endpoints for automated workflows.';
  static const String webhooksSectionTitle = 'Inbound Webhook Endpoints';
  static const String addWebhookButtonLabel = 'Add Webhook';
  static const String addWebhookCompactButtonLabel = 'Add';
  static const String removeWebhookTooltip = 'Remove webhook';
  static const String saveChannelButtonLabel = 'Save';
  static const String hookIdHint = 'hook_id (e.g. github_ci)';
  static const String hookIdCompactHint = 'hook_id';
  static const String secretKeyNameHint = 'Secret key name';
  static const String targetConvHint = 'Conversation ID';
  static const String allowedSendersHint = '123456789, @alice';
  static const String hookIdEmptyError = 'Hook ID cannot be empty';
  static const String defaultTargetConversation = 'default';
  static const double mediumLabelBreakpoint = 860.0;

  static const String telegramChannelLabel = 'Telegram Long-Poll Gateway';
  static const String slackChannelLabel = 'Slack Socket Mode Gateway';
  static const String discordChannelLabel = 'Discord Gateway';
  static const String webhookChatChannelLabel = 'Generic Webhook Chat Gateway';

  static String channelLabel(String channelId) => switch (channelId) {
        'telegram' => telegramChannelLabel,
        'slack' => slackChannelLabel,
        'discord' => discordChannelLabel,
        'webhook_chat' => webhookChatChannelLabel,
        _ => channelId,
      };

  static String savedChannelStatus(String channelId, bool enabled) =>
      'Saved [channels.$channelId] (${enabled ? "enabled" : "disabled"})';
  static String addedWebhookStatus(String hookId) =>
      'Added webhook endpoint /v1/webhooks/$hookId';
  static String removedWebhookStatus(String hookId) =>
      'Removed webhook endpoint $hookId';
  static String webhookSubtitle({
    required String secret,
    required String header,
    required String target,
  }) =>
      'Secret: $secret • Header: $header • Target: $target';
  static String channelSubtitle({
    required String mode,
    required List<String> senders,
  }) =>
      'Mode: $mode • Authorized senders: ${senders.isEmpty ? "none (closed)" : senders.join(", ")}';
  static String secretFieldLabel(String id, {required bool isCompact}) =>
      isCompact ? 'Secret ($id)' : 'Secret Key Name ($id)';
  static String allowedSendersFieldLabel({
    required bool isCompact,
    bool isVeryNarrow = false,
    bool isMedium = false,
  }) {
    if (isVeryNarrow) {
      return 'Allowed IDs';
    }
    if (isCompact) {
      return 'Allowed Senders';
    }
    if (isMedium) {
      return 'Allowed Sender IDs';
    }
    return 'Allowed Sender IDs (comma-separated)';
  }

  static String formatError(Object err) {
    String text = err.toString().trim();
    if (text.startsWith('Bad state: ')) {
      text = text.substring('Bad state: '.length);
    } else if (text.startsWith('Exception: ')) {
      text = text.substring('Exception: '.length);
    }
    return text;
  }
}
