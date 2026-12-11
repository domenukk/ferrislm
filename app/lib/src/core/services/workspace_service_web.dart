import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import 'workspace_service.dart';

export 'workspace_service_models.dart'
    show kBrowserWorkspaceCorruptStorageKey, kBrowserWorkspaceStorageKey;

/// Creates a browser-persisted [SandboxMemoryWorkspaceService] backed by [web.window.localStorage].
WorkspaceService createLocalWorkspaceService() {
  Map<String, Object?>? initialSnapshot;
  String? raw;
  try {
    raw = web.window.localStorage.getItem(kBrowserWorkspaceStorageKey);
    if (raw != null && raw.isNotEmpty) {
      final decoded = jsonDecode(raw);
      if (decoded is Map) {
        initialSnapshot = <String, Object?>{
          for (final entry in decoded.entries)
            if (entry.key is String) entry.key as String: entry.value,
        };
      } else {
        debugPrint(
          '[WorkspaceServiceWeb] Expected JSON Map in $kBrowserWorkspaceStorageKey, got ${decoded.runtimeType}; quarantining.',
        );
        web.window.localStorage
            .setItem(kBrowserWorkspaceCorruptStorageKey, raw);
      }
    }
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[WorkspaceServiceWeb] Failed to load browser workspace snapshot: $err\n$stackTrace',
    );
    if (raw != null && raw.isNotEmpty) {
      try {
        web.window.localStorage
            .setItem(kBrowserWorkspaceCorruptStorageKey, raw);
      } on Object catch (backupErr, backupSt) {
        debugPrint(
          '[WorkspaceServiceWeb] Failed quarantining corrupt workspace snapshot: $backupErr\n$backupSt',
        );
      }
    }
    initialSnapshot = null;
  }

  return SandboxMemoryWorkspaceService.fromSnapshot(
    initialSnapshot,
    onSnapshotChanged: (Map<String, Object?> snapshot) {
      try {
        web.window.localStorage.setItem(
          kBrowserWorkspaceStorageKey,
          jsonEncode(snapshot),
        );
      } on Object catch (err, stackTrace) {
        debugPrint(
          '[WorkspaceServiceWeb] Failed to persist browser workspace snapshot: $err\n$stackTrace',
        );
      }
    },
  );
}
