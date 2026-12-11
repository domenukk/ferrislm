import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../rust/api/personal_assistant.dart';
import 'channel_gateway_row.dart';
import 'channels_and_webhooks_card_constants.dart';
import 'settings_card_header.dart';
import 'webhook_endpoints_section.dart';

export 'channel_gateway_row.dart';
export 'channels_and_webhooks_card_constants.dart';
export 'webhook_endpoints_section.dart';

/// Calm, flat-divider card for configuring `[channels]` gateways (Telegram, Slack,
/// Discord, Webhook Chat) with fail-closed `allowed_sender_ids` validation and
/// `[webhooks.<hook_id>]` HMAC-SHA256 / Bearer endpoints (`L138.H.3`).
class ChannelsAndWebhooksCard extends StatefulWidget {
  const ChannelsAndWebhooksCard({
    super.key,
    this.initialState,
    this.onSaveChannel,
    this.onAddWebhook,
    this.onRemoveWebhook,
  });

  final ChannelsAndWebhooksDto? initialState;
  final Future<void> Function(ChannelGatewayEntryDto ch)? onSaveChannel;
  final Future<void> Function(WebhookEndpointEntryDto hook)? onAddWebhook;
  final Future<void> Function(String hookId)? onRemoveWebhook;

  static const Key cardKey =
      Key(ToolActionConstants.channelsAndWebhooksCardKey);
  static const Key newHookIdFieldKey =
      WebhookEndpointsSection.newHookIdFieldKey;
  static const Key newHookSecretFieldKey =
      WebhookEndpointsSection.newHookSecretFieldKey;
  static const Key newHookTargetConvFieldKey =
      WebhookEndpointsSection.newHookTargetConvFieldKey;
  static const Key addWebhookButtonKey =
      WebhookEndpointsSection.addWebhookButtonKey;
  static const Key statusTextKey =
      Key(ToolActionConstants.channelsWebhooksStatusTextKey);

  static Key channelRowKey(String id) => ChannelGatewayRow.channelRowKey(id);
  static Key channelEnabledSwitchKey(String id) =>
      ChannelGatewayRow.channelEnabledSwitchKey(id);
  static Key channelTokenFieldKey(String id) =>
      ChannelGatewayRow.channelTokenFieldKey(id);
  static Key channelAllowedUsersFieldKey(String id) =>
      ChannelGatewayRow.channelAllowedUsersFieldKey(id);
  static Key channelSaveButtonKey(String id) =>
      ChannelGatewayRow.channelSaveButtonKey(id);
  static Key channelWarningKey(String id) =>
      ChannelGatewayRow.channelWarningKey(id);

  static Key webhookTileKey(String hookId) =>
      WebhookEndpointsSection.webhookTileKey(hookId);
  static Key webhookDeleteButtonKey(String hookId) =>
      WebhookEndpointsSection.webhookDeleteButtonKey(hookId);

  @override
  State<ChannelsAndWebhooksCard> createState() =>
      _ChannelsAndWebhooksCardState();
}

class _ChannelsAndWebhooksCardState extends State<ChannelsAndWebhooksCard> {
  ChannelsAndWebhooksDto _state = ChannelsAndWebhooksDto.defaults();
  final Map<String, TextEditingController> _secretControllers =
      <String, TextEditingController>{};
  final Map<String, TextEditingController> _allowlistControllers =
      <String, TextEditingController>{};
  final Map<String, String> _channelErrors = <String, String>{};
  String? _statusMessage;
  bool _statusIsError = false;

  late final TextEditingController _newHookIdController;
  late final TextEditingController _newHookSecretController;
  late final TextEditingController _newHookTargetConvController;

  @override
  void initState() {
    super.initState();
    _newHookIdController = TextEditingController();
    _newHookSecretController = TextEditingController();
    _newHookTargetConvController = TextEditingController(
      text: ChannelsAndWebhooksCardConstants.defaultTargetConversation,
    );
    if (widget.initialState != null) {
      _state = widget.initialState!;
    }
    _syncControllers(_state);
    if (widget.initialState == null) {
      _loadState();
    }
  }

  @override
  void didUpdateWidget(covariant ChannelsAndWebhooksCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.initialState != null &&
        widget.initialState != oldWidget.initialState) {
      setState(() {
        _state = widget.initialState!;
        _syncControllers(_state);
      });
    }
  }

  @override
  void dispose() {
    for (final TextEditingController c in _secretControllers.values) {
      c.dispose();
    }
    for (final TextEditingController c in _allowlistControllers.values) {
      c.dispose();
    }
    _newHookIdController.dispose();
    _newHookSecretController.dispose();
    _newHookTargetConvController.dispose();
    super.dispose();
  }

  void _syncControllers(ChannelsAndWebhooksDto dto) {
    for (final ChannelGatewayEntryDto ch in dto.channels) {
      _secretControllers
          .putIfAbsent(
            ch.channelId,
            () => TextEditingController(text: ch.botTokenSecret),
          )
          .text = ch.botTokenSecret;
      _allowlistControllers
          .putIfAbsent(
            ch.channelId,
            () => TextEditingController(text: ch.allowedSenderIds.join(', ')),
          )
          .text = ch.allowedSenderIds.join(', ');
    }
  }

  Future<void> _loadState() async {
    if (!PersonalAssistantFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    try {
      final ChannelsAndWebhooksDto loaded = await getChannelsAndWebhooksDto();
      if (!mounted) {
        return;
      }
      setState(() {
        _state = loaded;
        _syncControllers(loaded);
      });
    } on Object catch (err) {
      debugPrint(
        '[ChannelsAndWebhooksCard] getChannelsAndWebhooksDto failed: $err',
      );
    }
  }

  List<String> _parseCsv(String raw) {
    return raw
        .split(',')
        .map((String s) => s.trim())
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
  }

  Future<void> _saveChannel(
    ChannelGatewayEntryDto ch, {
    bool? enabledOverride,
  }) async {
    final String secret =
        _secretControllers[ch.channelId]?.text.trim() ?? ch.botTokenSecret;
    final List<String> senders = _parseCsv(
      _allowlistControllers[ch.channelId]?.text ?? '',
    );
    final ChannelGatewayEntryDto candidate = ch.copyWith(
      enabled: enabledOverride ?? ch.enabled,
      botTokenSecret: secret,
      allowedSenderIds: senders,
    );
    try {
      if (widget.onSaveChannel != null) {
        await widget.onSaveChannel!(candidate);
      } else {
        await setChannelGatewayDto(dto: candidate);
      }
      final ChannelsAndWebhooksDto refreshed = widget.onSaveChannel != null
          ? ChannelsAndWebhooksDto(
              channels: _state.channels
                  .map((ChannelGatewayEntryDto c) =>
                      c.channelId == candidate.channelId ? candidate : c)
                  .toList(growable: false),
              webhooks: _state.webhooks,
            )
          : await getChannelsAndWebhooksDto();
      if (!mounted) {
        return;
      }
      setState(() {
        _state = refreshed;
        _channelErrors.remove(ch.channelId);
        _statusMessage = ChannelsAndWebhooksCardConstants.savedChannelStatus(
          ch.channelId,
          candidate.enabled,
        );
        _statusIsError = false;
      });
    } on Object catch (err) {
      if (!mounted) {
        return;
      }
      final String formatted = ChannelsAndWebhooksCardConstants.formatError(
        err,
      );
      setState(() {
        _channelErrors[ch.channelId] = formatted;
        _statusMessage = formatted;
        _statusIsError = true;
      });
    }
  }

  Future<void> _addWebhook() async {
    final String hookId = _newHookIdController.text.trim();
    final String secretKey = _newHookSecretController.text.trim();
    final String targetConv = _newHookTargetConvController.text.trim();
    if (hookId.isEmpty) {
      setState(() {
        _statusMessage = ChannelsAndWebhooksCardConstants.hookIdEmptyError;
        _statusIsError = true;
      });
      return;
    }
    final WebhookEndpointEntryDto entry = WebhookEndpointEntryDto(
      hookId: hookId,
      secretKeyName: secretKey,
      targetConversationId: targetConv.isEmpty
          ? ChannelsAndWebhooksCardConstants.defaultTargetConversation
          : targetConv,
    );
    try {
      if (widget.onAddWebhook != null) {
        await widget.onAddWebhook!(entry);
      } else {
        await upsertWebhookEndpointDto(dto: entry);
      }
      final ChannelsAndWebhooksDto refreshed = widget.onAddWebhook != null
          ? ChannelsAndWebhooksDto(
              channels: _state.channels,
              webhooks: <WebhookEndpointEntryDto>[
                ..._state.webhooks.where(
                  (WebhookEndpointEntryDto w) => w.hookId != entry.hookId,
                ),
                entry,
              ],
            )
          : await getChannelsAndWebhooksDto();
      if (!mounted) {
        return;
      }
      setState(() {
        _state = refreshed;
        _newHookIdController.clear();
        _newHookSecretController.clear();
        _statusMessage =
            ChannelsAndWebhooksCardConstants.addedWebhookStatus(hookId);
        _statusIsError = false;
      });
    } on Object catch (err) {
      if (!mounted) {
        return;
      }
      setState(() {
        _statusMessage = ChannelsAndWebhooksCardConstants.formatError(err);
        _statusIsError = true;
      });
    }
  }

  Future<void> _removeWebhook(String hookId) async {
    try {
      if (widget.onRemoveWebhook != null) {
        await widget.onRemoveWebhook!(hookId);
      } else {
        await removeWebhookEndpointDto(hookId: hookId);
      }
      final ChannelsAndWebhooksDto refreshed = widget.onRemoveWebhook != null
          ? ChannelsAndWebhooksDto(
              channels: _state.channels,
              webhooks: _state.webhooks
                  .where((WebhookEndpointEntryDto w) => w.hookId != hookId)
                  .toList(growable: false),
            )
          : await getChannelsAndWebhooksDto();
      if (!mounted) {
        return;
      }
      setState(() {
        _state = refreshed;
        _statusMessage =
            ChannelsAndWebhooksCardConstants.removedWebhookStatus(hookId);
        _statusIsError = false;
      });
    } on Object catch (err) {
      if (!mounted) {
        return;
      }
      setState(() {
        _statusMessage = ChannelsAndWebhooksCardConstants.formatError(err);
        _statusIsError = true;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Card(
      key: ChannelsAndWebhooksCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.hub_outlined,
              title: ChannelsAndWebhooksCardConstants.cardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              ChannelsAndWebhooksCardConstants.cardSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (int i = 0; i < _state.channels.length; i++) ...<Widget>[
              if (i > 0) const Divider(height: LayoutConstants.spacingLarge),
              ChannelGatewayRow(
                channel: _state.channels[i],
                secretController: _secretControllers.putIfAbsent(
                  _state.channels[i].channelId,
                  () => TextEditingController(),
                ),
                allowlistController: _allowlistControllers.putIfAbsent(
                  _state.channels[i].channelId,
                  () => TextEditingController(),
                ),
                errorText: _channelErrors[_state.channels[i].channelId],
                onToggleEnabled: (bool nextEnabled) {
                  _saveChannel(
                    _state.channels[i],
                    enabledOverride: nextEnabled,
                  );
                },
                onSave: () => _saveChannel(_state.channels[i]),
              ),
            ],
            const Divider(height: LayoutConstants.spacingLarge),
            WebhookEndpointsSection(
              webhooks: _state.webhooks,
              newHookIdController: _newHookIdController,
              newHookSecretController: _newHookSecretController,
              newHookTargetConvController: _newHookTargetConvController,
              onRemoveWebhook: _removeWebhook,
              onAddWebhook: _addWebhook,
            ),
            if (_statusMessage != null) ...<Widget>[
              const Divider(height: LayoutConstants.spacingMedium),
              Text(
                _statusMessage!,
                key: ChannelsAndWebhooksCard.statusTextKey,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: _statusIsError
                      ? theme.colorScheme.error
                      : theme.colorScheme.onSurfaceVariant,
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
