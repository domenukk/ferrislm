import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../features/settings/data/browser_config_storage.dart';
import '../../rust/api/mirror/ids.dart';
import '../../rust/api/mirror/models.dart';

/// Preserved user turn metadata returned when popping or truncating for `regenerate` or `editAndBranch`.
final class RegeneratedOrEditedTurnContext {
  final String promptText;
  final String? userMsgId;
  final String? modelOverride;
  final List<AttachmentRef> attachments;

  const RegeneratedOrEditedTurnContext({
    required this.promptText,
    this.userMsgId,
    this.modelOverride,
    this.attachments = const <AttachmentRef>[],
  });
}

/// Lightweight synchronous metadata cache for browser conversation summaries.
///
/// Persists only compact sidebar summary rows (no message trajectories or attachments)
/// in `BrowserConfigStorage` so Flutter Web renders either `"No conversations yet"` or
/// the returning user's conversation titles on frame 1 without blocking behind WASM
/// compilation and OPFS worker hydration.
abstract final class WebGpuConversationSummaryCache {
  static const String storageKey = 'flm_webgpu_conv_summary_cache_v1';
  static const int _schemaVersion = 1;
  static const int _maxCachedSummaries = 100;

  static const String _keyVersion = 'v';
  static const String _keyItems = 'items';
  static const String _keyId = 'id';
  static const String _keyTitle = 'title';
  static const String _keyCreatedAt = 'created_at';
  static const String _keyUpdatedAt = 'updated_at';
  static const String _keyMessageCount = 'message_count';
  static const String _keyActiveBranch = 'active_branch';
  static const String _keyPreset = 'preset';

  static const String _defaultBranch = 'main';
  static const String _defaultPreset = 'assistant';

  /// Reads synchronously cached summaries, returning `null` if never cached or unreadable.
  static List<ConversationSummary>? read(BrowserConfigStorage? storage) {
    if (storage == null) return null;
    final String? raw = storage.read(storageKey);
    if (raw == null || raw.trim().isEmpty) return null;
    try {
      final Object? decoded = jsonDecode(raw);
      if (decoded is! Map<String, dynamic>) return null;
      if (decoded[_keyVersion] != _schemaVersion) return null;
      final Object? rawItems = decoded[_keyItems];
      if (rawItems is! List<dynamic>) return null;
      final List<ConversationSummary> out = <ConversationSummary>[];
      for (final Object? entry in rawItems) {
        if (entry is! Map<String, dynamic>) continue;
        final String id = (entry[_keyId] as String? ?? '').trim();
        if (id.isEmpty) continue;
        final String title = (entry[_keyTitle] as String? ?? '').trim();
        final int createdAt = (entry[_keyCreatedAt] as num?)?.toInt() ?? 0;
        final int updatedAt =
            (entry[_keyUpdatedAt] as num?)?.toInt() ?? createdAt;
        final int messageCount =
            (entry[_keyMessageCount] as num?)?.toInt() ?? 0;
        final String branch = (entry[_keyActiveBranch] as String? ?? '').trim();
        final String preset = (entry[_keyPreset] as String? ?? '').trim();
        out.add(
          ConversationSummary(
            id: ConversationId(field0: id),
            title: title.isEmpty ? 'New Chat' : title,
            createdAt: BigInt.from(createdAt),
            updatedAt: BigInt.from(updatedAt),
            messageCount: BigInt.from(messageCount),
            activeBranch:
                BranchId(field0: branch.isEmpty ? _defaultBranch : branch),
            preset: PresetId(field0: preset.isEmpty ? _defaultPreset : preset),
          ),
        );
      }
      return out;
    } on Object catch (err) {
      debugPrint(
        '[WebGpuConversationSummaryCache] Failed to decode cached summaries: $err',
      );
      return null;
    }
  }

  /// Writes compact sidebar summaries so subsequent browser opens hydrate instantaneously.
  static void write(
    BrowserConfigStorage? storage,
    List<ConversationSummary> summaries,
  ) {
    if (storage == null) return;
    try {
      final List<Map<String, Object?>> encoded = <Map<String, Object?>>[
        for (final ConversationSummary item
            in summaries.take(_maxCachedSummaries))
          <String, Object?>{
            _keyId: item.id.field0,
            _keyTitle: item.title,
            _keyCreatedAt: item.createdAt.toInt(),
            _keyUpdatedAt: item.updatedAt.toInt(),
            _keyMessageCount: item.messageCount.toInt(),
            _keyActiveBranch: item.activeBranch.field0,
            _keyPreset: item.preset.field0,
          },
      ];
      storage.write(
        storageKey,
        jsonEncode(<String, Object?>{
          _keyVersion: _schemaVersion,
          _keyItems: encoded,
        }),
      );
    } on Object catch (err) {
      debugPrint(
        '[WebGpuConversationSummaryCache] Failed to persist summary cache: $err',
      );
    }
  }
}
