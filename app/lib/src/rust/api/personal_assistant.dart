import 'dart:convert';

import 'package:flutter/foundation.dart';

import '../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../core/services/frb_chat_event_ffi_io.dart';
import '../frb_generated.dart';
import 'personal_assistant_models.dart';

export 'personal_assistant_models.dart';

/// Injectable FFI binding table for Personal Assistant settings cards (`crates/flm-ffi/src/api/personal_assistant.rs`).
class PersonalAssistantFfiBindings {
  const PersonalAssistantFfiBindings({
    required this.listPersonaMarkdownSlots,
    required this.savePersonaMarkdownSlot,
    required this.listMemoryVaultTopics,
    required this.getMemoryVaultTopic,
    required this.putMemoryVaultTopic,
    required this.deleteMemoryVaultTopic,
    required this.searchMemoryVaultHybrid,
    required this.getHeartbeatConfigDto,
    required this.setHeartbeatConfigDto,
    required this.runHeartbeatTickNowDto,
    required this.listSkillsAuditDto,
    required this.installSkillVcsDto,
    required this.removeSkillDto,
    required this.getWebSandboxConfigDto,
    required this.setWebSandboxConfigDto,
    required this.getChannelsAndWebhooksDto,
    required this.setChannelGatewayDto,
    required this.upsertWebhookEndpointDto,
    required this.removeWebhookEndpointDto,
    this.isInitialized,
  });

  final Future<List<PersonaMarkdownSlotDto>> Function({String? workdirOverride})
      listPersonaMarkdownSlots;
  final Future<PersonaMarkdownSlotDto> Function({
    required PersonaMarkdownFileKind kind,
    required String content,
    String? workdirOverride,
  }) savePersonaMarkdownSlot;
  final Future<List<MemoryVaultTopicDto>> Function({String? workdirOverride})
      listMemoryVaultTopics;
  final Future<MemoryVaultTopicDto> Function({
    required String key,
    String? workdirOverride,
  }) getMemoryVaultTopic;
  final Future<MemoryVaultTopicDto> Function({
    required String key,
    required String content,
    String description,
    List<String> tags,
    String? workdirOverride,
  }) putMemoryVaultTopic;
  final Future<bool> Function({required String key, String? workdirOverride})
      deleteMemoryVaultTopic;
  final Future<List<MemorySearchHitDto>> Function({
    required String query,
    int limit,
    String? workdirOverride,
  }) searchMemoryVaultHybrid;
  final Future<HeartbeatConfigDto> Function({String? workdirOverride})
      getHeartbeatConfigDto;
  final Future<HeartbeatConfigDto> Function({
    required HeartbeatConfigDto dto,
    String? workdirOverride,
  }) setHeartbeatConfigDto;
  final Future<HeartbeatTickReceiptDto> Function({
    required int hourUtc,
    required int minuteUtc,
    String? workdirOverride,
  }) runHeartbeatTickNowDto;
  final Future<List<SkillAuditEntryDto>> Function({String? workdirOverride})
      listSkillsAuditDto;
  final Future<SkillAuditEntryDto> Function({
    required String repoOrPath,
    String? subpath,
    bool global,
    String? workdirOverride,
  }) installSkillVcsDto;
  final Future<bool> Function({
    required String name,
    bool global,
    String? workdirOverride,
  }) removeSkillDto;
  final Future<WebSandboxConfigDto> Function({String? workdirOverride})
      getWebSandboxConfigDto;
  final Future<WebSandboxConfigDto> Function({
    required WebSandboxConfigDto dto,
    String? workdirOverride,
  }) setWebSandboxConfigDto;
  final Future<ChannelsAndWebhooksDto> Function({String? workdirOverride})
      getChannelsAndWebhooksDto;
  final Future<ChannelGatewayEntryDto> Function({
    required ChannelGatewayEntryDto dto,
    String? workdirOverride,
  }) setChannelGatewayDto;
  final Future<WebhookEndpointEntryDto> Function({
    required WebhookEndpointEntryDto dto,
    String? workdirOverride,
  }) upsertWebhookEndpointDto;
  final Future<bool> Function({required String hookId, String? workdirOverride})
      removeWebhookEndpointDto;
  final bool Function()? isInitialized;

  static PersonalAssistantFfiBindings? active;

  static bool get isActiveOrRustInitialized {
    final PersonalAssistantFfiBindings? current = active;
    if (current != null) {
      return current.isInitialized?.call() ?? true;
    }
    try {
      return RustLib.instance.initialized;
    } on Object {
      return false;
    }
  }
}

Future<Object?> _invokePersonalAssistantRpc(
  Map<String, Object?> request,
) async {
  final String payload = jsonEncode(request);
  final String responseJson = DynamicLibraryChatRuntimeService.instance
      .dispatchPersonalAssistantRpc(payload);
  return jsonDecode(responseJson);
}

(String, bool) _sanitizeMarkdown(String raw) {
  String out = raw;
  bool sanitized = false;
  for (final String marker in <String>[
    '<|im_start|>',
    '<|im_end|>',
    '<|endoftext|>',
  ]) {
    if (out.contains(marker)) {
      out = out.replaceAll(marker, '');
      sanitized = true;
    }
  }
  final RegExp overridePattern = RegExp(
    r'ignore\s+(all\s+)?previous\s+instructions',
    caseSensitive: false,
  );
  if (overridePattern.hasMatch(out)) {
    out = out.replaceAll(overridePattern, '[redacted-instruction-override]');
    sanitized = true;
  }
  return (out.trim(), sanitized);
}

/// Creates the default real-Rust [`PersonalAssistantFfiBindings`] wired to `flm-ffi`.
PersonalAssistantFfiBindings createDefaultPersonalAssistantFfiBindings() {
  return PersonalAssistantFfiBindings(
    isInitialized: () => RustLib.instance.initialized,
    listPersonaMarkdownSlots: ({String? workdirOverride}) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'list_persona_markdown_slots',
        'workdir_override': workdirOverride,
      });
      if (rpc is List<dynamic>) {
        return rpc
            .whereType<Map<String, dynamic>>()
            .map(PersonaMarkdownSlotDto.fromJson)
            .toList(growable: false);
      }
      throw StateError('Invalid list_persona_markdown_slots FFI response');
    },
    savePersonaMarkdownSlot: ({
      required PersonaMarkdownFileKind kind,
      required String content,
      String? workdirOverride,
    }) async {
      final (_, bool wasSanitized) = _sanitizeMarkdown(content);
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'save_persona_markdown_slot',
        'kind': kind.wireName,
        'content': content,
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return PersonaMarkdownSlotDto.fromJson(rpc, wasSanitized: wasSanitized);
      }
      throw StateError('Invalid save_persona_markdown_slot FFI response');
    },
    listMemoryVaultTopics: ({String? workdirOverride}) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'list_memory_vault_topics',
        'workdir_override': workdirOverride,
      });
      if (rpc is List<dynamic>) {
        return rpc
            .whereType<Map<String, dynamic>>()
            .map(MemoryVaultTopicDto.fromJson)
            .toList(growable: false);
      }
      throw StateError('Invalid list_memory_vault_topics FFI response');
    },
    getMemoryVaultTopic: ({
      required String key,
      String? workdirOverride,
    }) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'get_memory_vault_topic',
        'key': key,
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return MemoryVaultTopicDto.fromJson(rpc);
      }
      throw StateError('Invalid get_memory_vault_topic FFI response');
    },
    putMemoryVaultTopic: ({
      required String key,
      required String content,
      String description = '',
      List<String> tags = const <String>[],
      String? workdirOverride,
    }) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'put_memory_vault_topic',
        'key': key,
        'content': content,
        'description': description,
        'tags': tags,
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return MemoryVaultTopicDto.fromJson(rpc);
      }
      throw StateError('Invalid put_memory_vault_topic FFI response');
    },
    deleteMemoryVaultTopic: ({
      required String key,
      String? workdirOverride,
    }) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'delete_memory_vault_topic',
        'key': key,
        'workdir_override': workdirOverride,
      });
      if (rpc is bool) {
        return rpc;
      }
      throw StateError('Invalid delete_memory_vault_topic FFI response');
    },
    searchMemoryVaultHybrid: ({
      required String query,
      int limit = 10,
      String? workdirOverride,
    }) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'search_memory_vault_hybrid',
        'query': query,
        'limit': limit,
        'workdir_override': workdirOverride,
      });
      if (rpc is List<dynamic>) {
        return rpc
            .whereType<Map<String, dynamic>>()
            .map(MemorySearchHitDto.fromJson)
            .toList(growable: false);
      }
      throw StateError('Invalid search_memory_vault_hybrid FFI response');
    },
    getHeartbeatConfigDto: ({String? workdirOverride}) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'get_heartbeat_config_dto',
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return HeartbeatConfigDto.fromJson(rpc);
      }
      throw StateError('Invalid get_heartbeat_config_dto FFI response');
    },
    setHeartbeatConfigDto: ({
      required HeartbeatConfigDto dto,
      String? workdirOverride,
    }) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'set_heartbeat_config_dto',
        'dto': dto.toJson(),
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return HeartbeatConfigDto.fromJson(rpc);
      }
      throw StateError('Invalid set_heartbeat_config_dto FFI response');
    },
    runHeartbeatTickNowDto: ({
      required int hourUtc,
      required int minuteUtc,
      String? workdirOverride,
    }) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'run_heartbeat_tick_now_dto',
        'hour_utc': hourUtc,
        'minute_utc': minuteUtc,
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return HeartbeatTickReceiptDto.fromJson(rpc);
      }
      throw StateError('Invalid run_heartbeat_tick_now_dto FFI response');
    },
    listSkillsAuditDto: ({String? workdirOverride}) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'list_skills_audit_dto',
        'workdir_override': workdirOverride,
      });
      if (rpc is List<dynamic>) {
        return rpc
            .whereType<Map<String, dynamic>>()
            .map(SkillAuditEntryDto.fromJson)
            .toList(growable: false);
      }
      throw StateError('Invalid list_skills_audit_dto FFI response');
    },
    installSkillVcsDto: ({
      required String repoOrPath,
      String? subpath,
      bool global = false,
      String? workdirOverride,
    }) async {
      final String trimmed = repoOrPath.trim();
      if (trimmed.isEmpty) {
        throw ArgumentError('Repository or skill path must not be empty');
      }
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'install_skill_vcs_dto',
        'repo_or_path': trimmed,
        'subpath': subpath,
        'global': global,
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return SkillAuditEntryDto.fromJson(rpc);
      }
      throw StateError('Invalid install_skill_vcs_dto FFI response');
    },
    removeSkillDto: ({
      required String name,
      bool global = false,
      String? workdirOverride,
    }) async {
      final String trimmed = name.trim();
      if (trimmed.isEmpty) {
        throw ArgumentError('Skill name must not be empty');
      }
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'remove_skill_dto',
        'name': trimmed,
        'global': global,
        'workdir_override': workdirOverride,
      });
      if (rpc is bool) {
        return rpc;
      }
      throw StateError('Invalid remove_skill_dto FFI response');
    },
    getWebSandboxConfigDto: ({String? workdirOverride}) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'get_web_sandbox_config_dto',
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return WebSandboxConfigDto.fromJson(rpc);
      }
      throw StateError('Invalid get_web_sandbox_config_dto FFI response');
    },
    setWebSandboxConfigDto: ({
      required WebSandboxConfigDto dto,
      String? workdirOverride,
    }) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'set_web_sandbox_config_dto',
        'dto': dto.toJson(),
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return WebSandboxConfigDto.fromJson(rpc);
      }
      throw StateError('Invalid set_web_sandbox_config_dto FFI response');
    },
    getChannelsAndWebhooksDto: ({String? workdirOverride}) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'get_channels_and_webhooks_dto',
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return ChannelsAndWebhooksDto.fromJson(rpc);
      }
      throw StateError('Invalid get_channels_and_webhooks_dto FFI response');
    },
    setChannelGatewayDto: ({
      required ChannelGatewayEntryDto dto,
      String? workdirOverride,
    }) async {
      final List<String> cleanSenders = dto.allowedSenderIds
          .map((String s) => s.trim())
          .where((String s) => s.isNotEmpty)
          .toList(growable: false);
      if (dto.enabled && cleanSenders.isEmpty) {
        throw StateError(
          'channels.${dto.channelId}.allowed_sender_ids must not be empty when enabled=true (closed-by-default security policy)',
        );
      }
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'set_channel_gateway_dto',
        'dto': dto.copyWith(allowedSenderIds: cleanSenders).toJson(),
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return ChannelGatewayEntryDto.fromJson(rpc);
      }
      throw StateError('Invalid set_channel_gateway_dto FFI response');
    },
    upsertWebhookEndpointDto: ({
      required WebhookEndpointEntryDto dto,
      String? workdirOverride,
    }) async {
      final String hookId = dto.hookId.trim();
      final String secretKey = dto.secretKeyName.trim();
      if (hookId.isEmpty || secretKey.isEmpty) {
        throw ArgumentError(
          'webhook hook_id and secret_key_name must not be empty',
        );
      }
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'upsert_webhook_endpoint_dto',
        'dto': dto.toJson(),
        'workdir_override': workdirOverride,
      });
      if (rpc is Map<String, dynamic>) {
        return WebhookEndpointEntryDto.fromJson(rpc);
      }
      throw StateError('Invalid upsert_webhook_endpoint_dto FFI response');
    },
    removeWebhookEndpointDto: ({
      required String hookId,
      String? workdirOverride,
    }) async {
      final Object? rpc = await _invokePersonalAssistantRpc(<String, Object?>{
        'op': 'remove_webhook_endpoint_dto',
        'hook_id': hookId.trim(),
        'workdir_override': workdirOverride,
      });
      if (rpc is bool) {
        return rpc;
      }
      throw StateError('Invalid remove_webhook_endpoint_dto FFI response');
    },
  );
}

PersonalAssistantFfiBindings _requirePersonalAssistantBindings() {
  final PersonalAssistantFfiBindings? custom =
      PersonalAssistantFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom;
  }
  if (RustLib.instance.initialized) {
    return createDefaultPersonalAssistantFfiBindings();
  }
  throw StateError(
    'RustLib is not initialized and no PersonalAssistantFfiBindings.active override is configured.',
  );
}

/// Installs an isolated test `PersonalAssistantFfiBindings` override for widget tests.
@visibleForTesting
void resetPersonalAssistantInMemoryStateForTests() {
  final Map<PersonaMarkdownFileKind, PersonaMarkdownSlotDto> persona =
      <PersonaMarkdownFileKind, PersonaMarkdownSlotDto>{
    for (final PersonaMarkdownFileKind k in PersonaMarkdownFileKind.values)
      k: PersonaMarkdownSlotDto(
        kind: k,
        fileName: k.fileName,
        path: '.flm/${k.fileName}',
        content: '',
        tokenEstimate: 0,
      ),
  };
  List<MemoryVaultTopicDto> topics = <MemoryVaultTopicDto>[
    const MemoryVaultTopicDto(
      key: 'architecture',
      relativePath: '.flm/memory/architecture.md',
      description: 'Rust workspace crate boundaries and FFI invariants',
      tags: <String>['rust', 'ffi'],
      content:
          '# Architecture\nStrict crate boundaries, forbid(unsafe_code), and zero-copy tensors.',
    ),
  ];
  HeartbeatConfigDto heartbeat = const HeartbeatConfigDto();
  List<SkillAuditEntryDto> skills = <SkillAuditEntryDto>[
    const SkillAuditEntryDto(
      name: 'git-commit-audit',
      description: 'Audits staged diffs for accidental secrets and formatting.',
      scope: '.flm/skills/',
      tokenCount: 16,
      eligible: true,
    ),
    const SkillAuditEntryDto(
      name: 'jujutsu-triage',
      description: 'Summarizes Jujutsu op log and working-copy revsets.',
      scope: '.flm/skills/',
      tokenCount: 14,
      eligible: true,
    ),
  ];
  WebSandboxConfigDto webSandbox = const WebSandboxConfigDto();
  ChannelsAndWebhooksDto channels = ChannelsAndWebhooksDto.defaults();

  PersonalAssistantFfiBindings.active = PersonalAssistantFfiBindings(
    listPersonaMarkdownSlots: ({String? workdirOverride}) async =>
        PersonaMarkdownFileKind.values
            .map((PersonaMarkdownFileKind k) => persona[k]!)
            .toList(growable: false),
    savePersonaMarkdownSlot: ({
      required PersonaMarkdownFileKind kind,
      required String content,
      String? workdirOverride,
    }) async {
      final (String cleaned, bool wasSanitized) = _sanitizeMarkdown(content);
      final int tokens = cleaned.isEmpty ? 0 : ((cleaned.length + 3) ~/ 4);
      final PersonaMarkdownSlotDto saved = PersonaMarkdownSlotDto(
        kind: kind,
        fileName: kind.fileName,
        path: '.flm/${kind.fileName}',
        content: cleaned,
        tokenEstimate: kind == PersonaMarkdownFileKind.memory && tokens > 1200
            ? 1200
            : tokens,
        wasSanitized: wasSanitized,
      );
      persona[kind] = saved;
      return saved;
    },
    listMemoryVaultTopics: ({String? workdirOverride}) async =>
        List<MemoryVaultTopicDto>.unmodifiable(topics),
    getMemoryVaultTopic: ({
      required String key,
      String? workdirOverride,
    }) async {
      final String cleanKey = key.trim().replaceAll('.md', '');
      return topics.firstWhere(
        (MemoryVaultTopicDto item) => item.key == cleanKey,
        orElse: () =>
            throw ArgumentError("Memory vault topic '$cleanKey' not found"),
      );
    },
    putMemoryVaultTopic: ({
      required String key,
      required String content,
      String description = '',
      List<String> tags = const <String>[],
      String? workdirOverride,
    }) async {
      final String cleanKey = key.trim().replaceAll('.md', '');
      final (String cleanBody, _) = _sanitizeMarkdown(content);
      final (String cleanDesc, _) = _sanitizeMarkdown(
        description.isEmpty ? cleanBody.split('\n').first : description,
      );
      final MemoryVaultTopicDto dto = MemoryVaultTopicDto(
        key: cleanKey,
        relativePath: '.flm/memory/$cleanKey.md',
        description: cleanDesc,
        tags: tags,
        content: cleanBody,
      );
      topics = <MemoryVaultTopicDto>[
        for (final MemoryVaultTopicDto existing in topics)
          if (existing.key != cleanKey) existing,
        dto,
      ];
      return dto;
    },
    deleteMemoryVaultTopic: ({
      required String key,
      String? workdirOverride,
    }) async {
      final int before = topics.length;
      topics = topics
          .where((MemoryVaultTopicDto item) => item.key != key.trim())
          .toList();
      return topics.length < before;
    },
    searchMemoryVaultHybrid: ({
      required String query,
      int limit = 10,
      String? workdirOverride,
    }) async {
      final List<String> terms = query
          .toLowerCase()
          .split(RegExp(r'\s+'))
          .where((String s) => s.isNotEmpty)
          .toList();
      if (terms.isEmpty) {
        return const <MemorySearchHitDto>[];
      }
      final List<MemorySearchHitDto> hits = <MemorySearchHitDto>[];
      for (int idx = 0; idx < topics.length; idx++) {
        final MemoryVaultTopicDto t = topics[idx];
        final String hay =
            '${t.key} ${t.description} ${t.content} ${t.tags.join(' ')}'
                .toLowerCase();
        int matched = 0;
        for (final String term in terms) {
          if (hay.contains(term)) {
            matched++;
          }
        }
        if (matched > 0) {
          hits.add(
            MemorySearchHitDto(
              key: t.key,
              relativePath: t.relativePath,
              description: t.description,
              snippet: t.content.replaceAll('\n', ' '),
              bm25Score: matched.toDouble(),
              rrfScore: 1.0 / (60.0 + idx + 1.0),
            ),
          );
        }
      }
      return hits.take(limit).toList(growable: false);
    },
    getHeartbeatConfigDto: ({String? workdirOverride}) async => heartbeat,
    setHeartbeatConfigDto: ({
      required HeartbeatConfigDto dto,
      String? workdirOverride,
    }) async =>
        heartbeat = dto,
    runHeartbeatTickNowDto: ({
      required int hourUtc,
      required int minuteUtc,
      String? workdirOverride,
    }) async =>
        HeartbeatTickReceiptDto(
      stageExecuted: heartbeat.enabled ? 'stage0_monty_python' : 'disabled',
      action: heartbeat.enabled ? 'ok' : 'none',
      inboxNotified: false,
    ),
    listSkillsAuditDto: ({String? workdirOverride}) async =>
        List<SkillAuditEntryDto>.unmodifiable(skills),
    installSkillVcsDto: ({
      required String repoOrPath,
      String? subpath,
      bool global = false,
      String? workdirOverride,
    }) async {
      final String trimmed = repoOrPath.trim();
      if (trimmed.isEmpty) {
        throw ArgumentError('Repository or skill path must not be empty');
      }
      final String name = (subpath != null && subpath.trim().isNotEmpty)
          ? subpath.trim().split('/').last
          : trimmed.split('/').last.replaceAll('.git', '');
      final String desc = 'Installed from $trimmed';
      final SkillAuditEntryDto entry = SkillAuditEntryDto(
        name: name,
        description: desc,
        scope: global ? 'global' : '.flm/skills/',
        tokenCount: ((name.length + desc.length) ~/ 4).clamp(1, 512),
        eligible: true,
      );
      skills = <SkillAuditEntryDto>[
        for (final SkillAuditEntryDto existing in skills)
          if (existing.name != name) existing,
        entry,
      ];
      return entry;
    },
    removeSkillDto: ({
      required String name,
      bool global = false,
      String? workdirOverride,
    }) async {
      final String trimmed = name.trim();
      final int before = skills.length;
      skills = skills
          .where((SkillAuditEntryDto s) => s.name != trimmed)
          .toList(growable: false);
      return skills.length < before;
    },
    getWebSandboxConfigDto: ({String? workdirOverride}) async => webSandbox,
    setWebSandboxConfigDto: ({
      required WebSandboxConfigDto dto,
      String? workdirOverride,
    }) async =>
        webSandbox = dto,
    getChannelsAndWebhooksDto: ({String? workdirOverride}) async => channels,
    setChannelGatewayDto: ({
      required ChannelGatewayEntryDto dto,
      String? workdirOverride,
    }) async {
      final List<String> cleanSenders = dto.allowedSenderIds
          .map((String s) => s.trim())
          .where((String s) => s.isNotEmpty)
          .toList(growable: false);
      if (dto.enabled && cleanSenders.isEmpty) {
        throw StateError(
          'channels.${dto.channelId}.allowed_sender_ids must not be empty when enabled=true (closed-by-default security policy)',
        );
      }
      final ChannelGatewayEntryDto saved = dto.copyWith(
        botTokenSecret: dto.botTokenSecret.trim(),
        allowedSenderIds: cleanSenders,
      );
      channels = ChannelsAndWebhooksDto(
        channels: channels.channels
            .map(
              (ChannelGatewayEntryDto existing) =>
                  existing.channelId == saved.channelId ? saved : existing,
            )
            .toList(growable: false),
        webhooks: channels.webhooks,
      );
      return saved;
    },
    upsertWebhookEndpointDto: ({
      required WebhookEndpointEntryDto dto,
      String? workdirOverride,
    }) async {
      final String hookId = dto.hookId.trim();
      final String secretKey = dto.secretKeyName.trim();
      if (hookId.isEmpty || secretKey.isEmpty) {
        throw ArgumentError(
          'webhook hook_id and secret_key_name must not be empty',
        );
      }
      final WebhookEndpointEntryDto saved = WebhookEndpointEntryDto(
        hookId: hookId,
        secretKeyName: secretKey,
        signatureHeader: dto.signatureHeader.trim().isEmpty
            ? 'x-hub-signature-256'
            : dto.signatureHeader.trim(),
        targetConversationId: dto.targetConversationId.trim().isEmpty
            ? 'default'
            : dto.targetConversationId.trim(),
        allowedToolsOverride: dto.allowedToolsOverride,
      );
      channels = ChannelsAndWebhooksDto(
        channels: channels.channels,
        webhooks: <WebhookEndpointEntryDto>[
          for (final WebhookEndpointEntryDto existing in channels.webhooks)
            if (existing.hookId != hookId) existing,
          saved,
        ],
      );
      return saved;
    },
    removeWebhookEndpointDto: ({
      required String hookId,
      String? workdirOverride,
    }) async {
      final String trimmed = hookId.trim();
      final int before = channels.webhooks.length;
      channels = ChannelsAndWebhooksDto(
        channels: channels.channels,
        webhooks: channels.webhooks
            .where((WebhookEndpointEntryDto w) => w.hookId != trimmed)
            .toList(growable: false),
      );
      return channels.webhooks.length < before;
    },
  );
}

Future<List<PersonaMarkdownSlotDto>> listPersonaMarkdownSlots({
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().listPersonaMarkdownSlots(
      workdirOverride: workdirOverride,
    );

Future<PersonaMarkdownSlotDto> savePersonaMarkdownSlot({
  required PersonaMarkdownFileKind kind,
  required String content,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().savePersonaMarkdownSlot(
      kind: kind,
      content: content,
      workdirOverride: workdirOverride,
    );

Future<List<MemoryVaultTopicDto>> listMemoryVaultTopics({
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().listMemoryVaultTopics(
      workdirOverride: workdirOverride,
    );

Future<MemoryVaultTopicDto> getMemoryVaultTopic({
  required String key,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().getMemoryVaultTopic(
      key: key,
      workdirOverride: workdirOverride,
    );

Future<MemoryVaultTopicDto> putMemoryVaultTopic({
  required String key,
  required String content,
  String description = '',
  List<String> tags = const <String>[],
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().putMemoryVaultTopic(
      key: key,
      content: content,
      description: description,
      tags: tags,
      workdirOverride: workdirOverride,
    );

Future<bool> deleteMemoryVaultTopic({
  required String key,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().deleteMemoryVaultTopic(
      key: key,
      workdirOverride: workdirOverride,
    );

Future<List<MemorySearchHitDto>> searchMemoryVaultHybrid({
  required String query,
  int limit = 10,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().searchMemoryVaultHybrid(
      query: query,
      limit: limit,
      workdirOverride: workdirOverride,
    );

Future<HeartbeatConfigDto> getHeartbeatConfigDto({
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().getHeartbeatConfigDto(
      workdirOverride: workdirOverride,
    );

Future<HeartbeatConfigDto> setHeartbeatConfigDto({
  required HeartbeatConfigDto dto,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().setHeartbeatConfigDto(
      dto: dto,
      workdirOverride: workdirOverride,
    );

Future<HeartbeatTickReceiptDto> runHeartbeatTickNowDto({
  required int hourUtc,
  required int minuteUtc,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().runHeartbeatTickNowDto(
      hourUtc: hourUtc,
      minuteUtc: minuteUtc,
      workdirOverride: workdirOverride,
    );

Future<List<SkillAuditEntryDto>> listSkillsAuditDto({
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().listSkillsAuditDto(
      workdirOverride: workdirOverride,
    );

Future<SkillAuditEntryDto> installSkillVcsDto({
  required String repoOrPath,
  String? subpath,
  bool global = false,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().installSkillVcsDto(
      repoOrPath: repoOrPath,
      subpath: subpath,
      global: global,
      workdirOverride: workdirOverride,
    );

Future<bool> removeSkillDto({
  required String name,
  bool global = false,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().removeSkillDto(
      name: name,
      global: global,
      workdirOverride: workdirOverride,
    );

Future<WebSandboxConfigDto> getWebSandboxConfigDto({
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().getWebSandboxConfigDto(
      workdirOverride: workdirOverride,
    );

Future<WebSandboxConfigDto> setWebSandboxConfigDto({
  required WebSandboxConfigDto dto,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().setWebSandboxConfigDto(
      dto: dto,
      workdirOverride: workdirOverride,
    );

Future<ChannelsAndWebhooksDto> getChannelsAndWebhooksDto({
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().getChannelsAndWebhooksDto(
      workdirOverride: workdirOverride,
    );

Future<ChannelGatewayEntryDto> setChannelGatewayDto({
  required ChannelGatewayEntryDto dto,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().setChannelGatewayDto(
      dto: dto,
      workdirOverride: workdirOverride,
    );

Future<WebhookEndpointEntryDto> upsertWebhookEndpointDto({
  required WebhookEndpointEntryDto dto,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().upsertWebhookEndpointDto(
      dto: dto,
      workdirOverride: workdirOverride,
    );

Future<bool> removeWebhookEndpointDto({
  required String hookId,
  String? workdirOverride,
}) =>
    _requirePersonalAssistantBindings().removeWebhookEndpointDto(
      hookId: hookId,
      workdirOverride: workdirOverride,
    );
