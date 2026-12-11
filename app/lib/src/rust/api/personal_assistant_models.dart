// Models and DTOs for Personal Assistant settings & FFI (`L138.H.2`, `L138.H.3`, `L168.A.2`).

/// Closed discriminator for the three Zone 0 Persona & Pinned Memory Markdown files (`L138.H.2`).
enum PersonaMarkdownFileKind {
  soul(
    wireName: 'Soul',
    fileName: 'SOUL.md',
    displayTitle: 'SOUL.md',
    subtitle:
        'Core agent identity, communication style, and ethical boundaries.',
  ),
  user(
    wireName: 'User',
    fileName: 'USER.md',
    displayTitle: 'USER.md',
    subtitle:
        'User profile, domain preferences, and recurring workflow conventions.',
  ),
  memory(
    wireName: 'Memory',
    fileName: 'MEMORY.md',
    displayTitle: 'MEMORY.md',
    subtitle: 'Pinned cross-session memory (capped at 1,200 tokens in Zone 0).',
  );

  const PersonaMarkdownFileKind({
    required this.wireName,
    required this.fileName,
    required this.displayTitle,
    required this.subtitle,
  });

  final String wireName;
  final String fileName;
  final String displayTitle;
  final String subtitle;

  static PersonaMarkdownFileKind fromWire(String raw) {
    return switch (raw.trim().toLowerCase()) {
      'user' || 'user.md' => PersonaMarkdownFileKind.user,
      'memory' || 'memory.md' => PersonaMarkdownFileKind.memory,
      _ => PersonaMarkdownFileKind.soul,
    };
  }
}

/// DTO for a Zone 0 Persona or Pinned Memory Markdown file (`L138.H.2`).
class PersonaMarkdownSlotDto {
  const PersonaMarkdownSlotDto({
    required this.kind,
    required this.fileName,
    required this.path,
    required this.content,
    required this.tokenEstimate,
    this.wasSanitized = false,
  });

  factory PersonaMarkdownSlotDto.fromJson(
    Map<String, dynamic> json, {
    bool wasSanitized = false,
  }) {
    final PersonaMarkdownFileKind kind = PersonaMarkdownFileKind.fromWire(
      '${json['kind'] ?? 'Soul'}',
    );
    return PersonaMarkdownSlotDto(
      kind: kind,
      fileName: '${json['file_name'] ?? kind.fileName}',
      path: '${json['path'] ?? '.flm/${kind.fileName}'}',
      content: '${json['content'] ?? ''}',
      tokenEstimate: (json['token_estimate'] as num?)?.toInt() ?? 0,
      wasSanitized: wasSanitized,
    );
  }

  final PersonaMarkdownFileKind kind;
  final String fileName;
  final String path;
  final String content;
  final int tokenEstimate;
  final bool wasSanitized;
}

/// DTO for a single `.flm/memory/<key>.md` topic file (`L138.H.2`).
class MemoryVaultTopicDto {
  const MemoryVaultTopicDto({
    required this.key,
    required this.relativePath,
    required this.description,
    required this.tags,
    required this.content,
    this.updatedAt,
  });

  factory MemoryVaultTopicDto.fromJson(Map<String, dynamic> json) {
    final String key = '${json['key'] ?? ''}';
    final List<String> tags =
        (json['tags'] as List<dynamic>? ?? const <dynamic>[])
            .map((dynamic e) => '$e')
            .toList(growable: false);
    return MemoryVaultTopicDto(
      key: key,
      relativePath: '${json['relative_path'] ?? '.flm/memory/$key.md'}',
      description: '${json['description'] ?? ''}',
      tags: tags,
      updatedAt: json['updated_at'] as String?,
      content: '${json['content'] ?? ''}',
    );
  }

  final String key;
  final String relativePath;
  final String description;
  final List<String> tags;
  final String? updatedAt;
  final String content;
}

/// Hybrid Okapi BM25 + Cosine + Reciprocal Rank Fusion (`k = 60`) recall hit (`L138.H.2`).
class MemorySearchHitDto {
  const MemorySearchHitDto({
    required this.key,
    required this.description,
    required this.snippet,
    required this.bm25Score,
    required this.rrfScore,
    this.relativePath,
    this.cosineScore,
  });

  factory MemorySearchHitDto.fromJson(Map<String, dynamic> json) {
    return MemorySearchHitDto(
      key: '${json['key'] ?? ''}',
      relativePath: json['relative_path'] as String?,
      description: '${json['description'] ?? ''}',
      snippet: '${json['snippet'] ?? ''}',
      bm25Score: (json['bm25_score'] as num?)?.toDouble() ?? 0.0,
      cosineScore: (json['cosine_score'] as num?)?.toDouble(),
      rrfScore: (json['rrf_score'] as num?)?.toDouble() ?? 0.0,
    );
  }

  final String key;
  final String? relativePath;
  final String description;
  final String snippet;
  final double bm25Score;
  final double? cosineScore;
  final double rrfScore;
}

/// Preset check-in intervals for the two-stage proactive heartbeat (`L138.H.2`).
enum HeartbeatIntervalPreset {
  every15m(900, '15 min'),
  every30m(1800, '30 min'),
  every1h(3600, '1 hour'),
  every2h(7200, '2 hours');

  const HeartbeatIntervalPreset(this.seconds, this.label);

  final int seconds;
  final String label;

  static HeartbeatIntervalPreset fromSeconds(int secs) {
    for (final HeartbeatIntervalPreset preset
        in HeartbeatIntervalPreset.values) {
      if (preset.seconds == secs) {
        return preset;
      }
    }
    return HeartbeatIntervalPreset.every30m;
  }
}

/// Two-stage proactive heartbeat configuration (`[heartbeat]`, `L138.H.2`).
class HeartbeatConfigDto {
  const HeartbeatConfigDto({
    this.enabled = false,
    this.intervalSecs = 1800,
    this.checklistPath = '.flm/HEARTBEAT.md',
    this.gatekeeperScript = '.flm/heartbeat.py',
    this.quietHoursUtc = '22:00-07:00',
    this.targetConversationId = 'default',
  });

  factory HeartbeatConfigDto.fromJson(Map<String, dynamic> json) {
    return HeartbeatConfigDto(
      enabled: json['enabled'] as bool? ?? false,
      intervalSecs: (json['interval_secs'] as num?)?.toInt() ?? 1800,
      checklistPath: '${json['checklist_path'] ?? '.flm/HEARTBEAT.md'}',
      gatekeeperScript: json['gatekeeper_script'] as String?,
      quietHoursUtc: json['quiet_hours_utc'] as String?,
      targetConversationId: '${json['target_conversation_id'] ?? 'default'}',
    );
  }

  final bool enabled;
  final int intervalSecs;
  final String checklistPath;
  final String? gatekeeperScript;
  final String? quietHoursUtc;
  final String targetConversationId;

  Map<String, Object?> toJson() => <String, Object?>{
        'enabled': enabled,
        'interval_secs': intervalSecs,
        'checklist_path': checklistPath,
        'gatekeeper_script': gatekeeperScript,
        'quiet_hours_utc': quietHoursUtc,
        'target_conversation_id': targetConversationId,
      };

  HeartbeatConfigDto copyWith({
    bool? enabled,
    int? intervalSecs,
    String? checklistPath,
    String? gatekeeperScript,
    String? quietHoursUtc,
    String? targetConversationId,
  }) {
    return HeartbeatConfigDto(
      enabled: enabled ?? this.enabled,
      intervalSecs: intervalSecs ?? this.intervalSecs,
      checklistPath: checklistPath ?? this.checklistPath,
      gatekeeperScript: gatekeeperScript ?? this.gatekeeperScript,
      quietHoursUtc: quietHoursUtc ?? this.quietHoursUtc,
      targetConversationId: targetConversationId ?? this.targetConversationId,
    );
  }
}

/// Receipt from executing a two-stage proactive heartbeat check-in (`L138.H.2`).
class HeartbeatTickReceiptDto {
  const HeartbeatTickReceiptDto({
    required this.stageExecuted,
    required this.action,
    required this.inboxNotified,
    this.wakeReason,
  });

  factory HeartbeatTickReceiptDto.fromJson(Map<String, dynamic> json) {
    return HeartbeatTickReceiptDto(
      stageExecuted: '${json['stage_executed'] ?? 'disabled'}',
      action: '${json['action'] ?? 'none'}',
      wakeReason: json['wake_reason'] as String?,
      inboxNotified: json['inbox_notified'] as bool? ?? false,
    );
  }

  final String stageExecuted;
  final String action;
  final String? wakeReason;
  final bool inboxNotified;
}

/// Discovered skill and its platform/requirement eligibility (`L138.H.3`).
class SkillAuditEntryDto {
  const SkillAuditEntryDto({
    required this.name,
    required this.description,
    required this.scope,
    required this.tokenCount,
    required this.eligible,
    this.unmetReasons = const <String>[],
  });

  factory SkillAuditEntryDto.fromJson(Map<String, dynamic> json) {
    final List<String> unmet =
        (json['unmet_reasons'] as List<dynamic>? ?? const <dynamic>[])
            .map((dynamic e) => '$e')
            .toList(growable: false);
    return SkillAuditEntryDto(
      name: '${json['name'] ?? ''}',
      description: '${json['description'] ?? ''}',
      scope: '${json['scope'] ?? '.flm/skills/'}',
      tokenCount: (json['token_count'] as num?)?.toInt() ?? 0,
      eligible: json['eligible'] as bool? ?? true,
      unmetReasons: unmet,
    );
  }

  final String name;
  final String description;
  final String scope;
  final int tokenCount;
  final bool eligible;
  final List<String> unmetReasons;
}

/// Canonical `[web_sandbox]` backend mode options (`L138.H.3`).
enum WebSandboxBackendModeUi {
  pureRustHtmlDom('pure_rust_html_dom', 'Pure-Rust HTML DOM (Fast, Default)'),
  cdpChrome('cdp_chrome', 'Persistent CDP Browser (Chrome/Brave)'),
  nativeWebview('native_webview', 'Native OS WebView (Mobile)');

  const WebSandboxBackendModeUi(this.configValue, this.label);

  final String configValue;
  final String label;

  static WebSandboxBackendModeUi fromConfigValue(String raw) {
    return switch (raw.trim().toLowerCase()) {
      'cdp_chrome' || 'persistent_cdp' => WebSandboxBackendModeUi.cdpChrome,
      'native_webview' ||
      'system_webview' =>
        WebSandboxBackendModeUi.nativeWebview,
      _ => WebSandboxBackendModeUi.pureRustHtmlDom,
    };
  }
}

/// Web sandbox and persistent CDP browser configuration (`[web_sandbox]`, `L138.H.3`).
class WebSandboxConfigDto {
  const WebSandboxConfigDto({
    this.backendMode = 'pure_rust_html_dom',
    this.cdpEndpoint,
    this.userDataDir,
    this.allowJsEval = false,
    this.allowExternalNavigation = true,
  });

  factory WebSandboxConfigDto.fromJson(Map<String, dynamic> json) {
    return WebSandboxConfigDto(
      backendMode: '${json['backend_mode'] ?? 'pure_rust_html_dom'}',
      cdpEndpoint: json['cdp_endpoint'] as String?,
      userDataDir: json['user_data_dir'] as String?,
      allowJsEval: json['allow_js_eval'] as bool? ?? false,
      allowExternalNavigation:
          json['allow_external_navigation'] as bool? ?? true,
    );
  }

  final String backendMode;
  final String? cdpEndpoint;
  final String? userDataDir;
  final bool allowJsEval;
  final bool allowExternalNavigation;

  Map<String, Object?> toJson() => <String, Object?>{
        'backend_mode': backendMode,
        'cdp_endpoint': cdpEndpoint,
        'user_data_dir': userDataDir,
        'allow_js_eval': allowJsEval,
        'allow_external_navigation': allowExternalNavigation,
      };

  WebSandboxConfigDto copyWith({
    String? backendMode,
    String? cdpEndpoint,
    bool clearCdpEndpoint = false,
    String? userDataDir,
    bool clearUserDataDir = false,
    bool? allowJsEval,
    bool? allowExternalNavigation,
  }) {
    return WebSandboxConfigDto(
      backendMode: backendMode ?? this.backendMode,
      cdpEndpoint: clearCdpEndpoint ? null : (cdpEndpoint ?? this.cdpEndpoint),
      userDataDir: clearUserDataDir ? null : (userDataDir ?? this.userDataDir),
      allowJsEval: allowJsEval ?? this.allowJsEval,
      allowExternalNavigation:
          allowExternalNavigation ?? this.allowExternalNavigation,
    );
  }
}

/// Messaging channel gateway configuration entry (`[channels.<channel_id>]`, `L138.H.3`).
class ChannelGatewayEntryDto {
  const ChannelGatewayEntryDto({
    required this.channelId,
    required this.enabled,
    required this.botTokenSecret,
    required this.allowedSenderIds,
    this.defaultExecutionMode = 'standard',
  });

  factory ChannelGatewayEntryDto.fromJson(Map<String, dynamic> json) {
    final List<String> senders =
        (json['allowed_sender_ids'] as List<dynamic>? ?? const <dynamic>[])
            .map((dynamic e) => '$e')
            .toList(growable: false);
    return ChannelGatewayEntryDto(
      channelId: '${json['channel_id'] ?? ''}',
      enabled: json['enabled'] as bool? ?? false,
      botTokenSecret: '${json['bot_token_secret'] ?? ''}',
      allowedSenderIds: senders,
      defaultExecutionMode: '${json['default_execution_mode'] ?? 'standard'}',
    );
  }

  final String channelId;
  final bool enabled;
  final String botTokenSecret;
  final List<String> allowedSenderIds;
  final String defaultExecutionMode;

  Map<String, Object?> toJson() => <String, Object?>{
        'channel_id': channelId,
        'enabled': enabled,
        'bot_token_secret': botTokenSecret,
        'allowed_sender_ids': allowedSenderIds,
        'default_execution_mode': defaultExecutionMode,
      };

  ChannelGatewayEntryDto copyWith({
    bool? enabled,
    String? botTokenSecret,
    List<String>? allowedSenderIds,
    String? defaultExecutionMode,
  }) {
    return ChannelGatewayEntryDto(
      channelId: channelId,
      enabled: enabled ?? this.enabled,
      botTokenSecret: botTokenSecret ?? this.botTokenSecret,
      allowedSenderIds: allowedSenderIds ?? this.allowedSenderIds,
      defaultExecutionMode: defaultExecutionMode ?? this.defaultExecutionMode,
    );
  }
}

/// Inbound HTTP webhook endpoint configuration (`[webhooks.<hook_id>]`, `L138.H.3`).
class WebhookEndpointEntryDto {
  const WebhookEndpointEntryDto({
    required this.hookId,
    required this.secretKeyName,
    this.signatureHeader = 'x-hub-signature-256',
    this.targetConversationId = 'default',
    this.allowedToolsOverride = const <String>[],
  });

  factory WebhookEndpointEntryDto.fromJson(Map<String, dynamic> json) {
    final List<String> tools =
        (json['allowed_tools_override'] as List<dynamic>? ?? const <dynamic>[])
            .map((dynamic e) => '$e')
            .toList(growable: false);
    return WebhookEndpointEntryDto(
      hookId: '${json['hook_id'] ?? ''}',
      secretKeyName: '${json['secret_key_name'] ?? ''}',
      signatureHeader: '${json['signature_header'] ?? 'x-hub-signature-256'}',
      targetConversationId: '${json['target_conversation_id'] ?? 'default'}',
      allowedToolsOverride: tools,
    );
  }

  final String hookId;
  final String secretKeyName;
  final String signatureHeader;
  final String targetConversationId;
  final List<String> allowedToolsOverride;

  Map<String, Object?> toJson() => <String, Object?>{
        'hook_id': hookId,
        'secret_key_name': secretKeyName,
        'signatureHeader': signatureHeader,
        'signature_header': signatureHeader,
        'target_conversation_id': targetConversationId,
        'allowed_tools_override': allowedToolsOverride,
      };
}

/// Combined messaging channel gateways and webhook endpoints (`L138.H.3`).
class ChannelsAndWebhooksDto {
  const ChannelsAndWebhooksDto({
    required this.channels,
    required this.webhooks,
  });

  factory ChannelsAndWebhooksDto.fromJson(Map<String, dynamic> json) {
    final List<ChannelGatewayEntryDto> channels =
        (json['channels'] as List<dynamic>? ?? const <dynamic>[])
            .whereType<Map<String, dynamic>>()
            .map(ChannelGatewayEntryDto.fromJson)
            .toList(growable: false);
    final List<WebhookEndpointEntryDto> webhooks =
        (json['webhooks'] as List<dynamic>? ?? const <dynamic>[])
            .whereType<Map<String, dynamic>>()
            .map(WebhookEndpointEntryDto.fromJson)
            .toList(growable: false);
    return ChannelsAndWebhooksDto(channels: channels, webhooks: webhooks);
  }

  factory ChannelsAndWebhooksDto.defaults() {
    return const ChannelsAndWebhooksDto(
      channels: <ChannelGatewayEntryDto>[
        ChannelGatewayEntryDto(
          channelId: 'telegram',
          enabled: false,
          botTokenSecret: 'TELEGRAM_BOT_TOKEN',
          allowedSenderIds: <String>[],
        ),
        ChannelGatewayEntryDto(
          channelId: 'slack',
          enabled: false,
          botTokenSecret: 'SLACK_BOT_TOKEN',
          allowedSenderIds: <String>[],
        ),
        ChannelGatewayEntryDto(
          channelId: 'discord',
          enabled: false,
          botTokenSecret: 'DISCORD_BOT_TOKEN',
          allowedSenderIds: <String>[],
        ),
        ChannelGatewayEntryDto(
          channelId: 'webhook_chat',
          enabled: false,
          botTokenSecret: 'WEBHOOK_CHAT_SECRET',
          allowedSenderIds: <String>[],
        ),
      ],
      webhooks: <WebhookEndpointEntryDto>[],
    );
  }

  final List<ChannelGatewayEntryDto> channels;
  final List<WebhookEndpointEntryDto> webhooks;
}
