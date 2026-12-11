import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint, kIsWeb;

import '../../features/settings/data/browser_config_storage.dart';
import '../markdown/rust_markdown_bridge.dart';
import 'web_worker_transport.dart';
import 'webgpu_worker_store_codec.dart';

/// OPFS and Rust WASM `BoxVfs`-backed workspace storage for the WebGPU worker backend.
class WebGpuWorkspaceStorage {
  static const String _kStatusKey = 'status';
  static const String _kStatusOk = 'ok';
  static const String _kStatusError = 'error';
  static const String _kTypeKey = 'type';
  static const String _kPathKey = 'path';
  static const String _kFilePathKey = 'file_path';
  static const String _kTargetFileKey = 'target_file';
  static const String _kContentKey = 'content';
  static const String _kTextKey = 'text';
  static const String _kCodeContentKey = 'code_content';
  static const String _kOldStringKey = 'old_string';
  static const String _kOldTextKey = 'old_text';
  static const String _kTargetContentKey = 'target_content';
  static const String _kNewStringKey = 'new_string';
  static const String _kNewTextKey = 'new_text';
  static const String _kReplacementContentKey = 'replacement_content';
  static const String _kEditsKey = 'edits';
  static const String _kRootsKey = 'roots';
  static const String _kEntriesKey = 'entries';
  static const String _kNameKey = 'name';
  static const String _kToolWriteFile = 'write_file';
  static const String _kToolFileWrite = 'file_write';
  static const String _kToolWorkspaceWriteFile = 'workspace_write_file';
  static const String _kToolEditFile = 'edit_file';
  static const String _kToolMultiedit = 'multiedit';
  static const String _kRpcWorkspaceRoots = 'workspace_roots';
  static const String _kRpcWorkspaceListDir = 'workspace_list_dir';
  static const String _kRpcWorkspaceReadFile = 'workspace_read_file';
  static const String _kRpcWorkspaceWriteFile = 'workspace_write_file';

  final WebWorkerRpcTransport? transport;
  final BrowserConfigStorage? _browserStorage;
  final String _browserStorageKey;
  final Map<String, String> files = <String, String>{};

  WebGpuWorkspaceStorage({
    this.transport,
    BrowserConfigStorage? browserStorage,
    String browserStorageKey = WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey,
  })  : _browserStorage =
            browserStorage ?? (kIsWeb ? const BrowserConfigStorage() : null),
        _browserStorageKey = browserStorageKey {
    _hydrateFromBrowserStorage();
  }

  /// Clears in-memory mirror entries and reloads persisted workspace files from browser storage.
  void reloadFromBrowserStorage() {
    files.clear();
    _hydrateFromBrowserStorage();
  }

  void _hydrateFromBrowserStorage() {
    final BrowserConfigStorage? storage = _browserStorage;
    if (storage == null) return;
    final String? raw = storage.read(_browserStorageKey);
    if (raw == null || raw.isEmpty) return;
    try {
      final Object? decoded = jsonDecode(raw);
      if (decoded is! Map) {
        storage.quarantine(_browserStorageKey, raw);
        return;
      }
      decoded.forEach((Object? k, Object? v) {
        if (k is String && v is String && k.isNotEmpty) {
          files[k] = v;
          _dispatchWorkspaceWrite('/workspace/$k', v);
        }
      });
    } on Object catch (err, st) {
      debugPrint(
        '[WebGpuWorkspaceStorage] Failed hydrating workspace files: $err\n$st',
      );
      storage.quarantine(_browserStorageKey, raw);
    }
  }

  void _persistToBrowserStorage() {
    final BrowserConfigStorage? storage = _browserStorage;
    if (storage == null) return;
    try {
      storage.write(_browserStorageKey, jsonEncode(files));
    } on Object catch (err, st) {
      debugPrint(
        '[WebGpuWorkspaceStorage] Failed persisting workspace files: $err\n$st',
      );
    }
  }

  static String cleanKey(String rawPath) => _cleanKey(rawPath);

  /// Loads persisted workspace files from [browserStorage] (or `BrowserConfigStorage` on Web).
  static Map<String, String> loadPersistedFiles({
    BrowserConfigStorage? browserStorage,
    String browserStorageKey = WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey,
  }) {
    final BrowserConfigStorage? storage =
        browserStorage ?? (kIsWeb ? const BrowserConfigStorage() : null);
    if (storage == null) return const <String, String>{};
    final String? raw = storage.read(browserStorageKey);
    if (raw == null || raw.isEmpty) return const <String, String>{};
    try {
      final Object? decoded = jsonDecode(raw);
      if (decoded is! Map) return const <String, String>{};
      return <String, String>{
        for (final MapEntry<Object?, Object?> entry in decoded.entries)
          if (entry.key is String &&
              entry.value is String &&
              (entry.key as String).isNotEmpty)
            entry.key as String: entry.value as String,
      };
    } on Object catch (err, st) {
      debugPrint(
        '[WebGpuWorkspaceStorage] Failed loading persisted files: $err\n$st',
      );
      return const <String, String>{};
    }
  }

  static final RegExp _opfsWorkspacePrefix = RegExp('^opfs://workspace/?');
  static final RegExp _slashWorkspacePrefix = RegExp('^/workspace/?');
  static final RegExp _leadingSlashes = RegExp('^/+');

  static String _cleanKey(String rawPath) => rawPath
      .trim()
      .replaceFirst(_opfsWorkspacePrefix, '')
      .replaceFirst(_slashWorkspacePrefix, '')
      .replaceFirst(_leadingSlashes, '');

  /// Synchronizes local `files` mirror when a tool call mutates a file on the worker.
  void syncToolCallMutation(
    String toolName,
    Map<String, Object?> params,
    Map<String, Object?> result,
  ) {
    if (result[_kStatusKey] == _kStatusError) return;
    final String norm = toolName.trim().toLowerCase();
    final String rawPath = (params[_kPathKey] ??
            params[_kFilePathKey] ??
            params[_kTargetFileKey] ??
            result[_kPathKey] ??
            '')
        .toString()
        .trim();
    if (rawPath.isEmpty) return;
    final String key = _cleanKey(rawPath);
    if (norm == _kToolWriteFile ||
        norm == _kToolFileWrite ||
        norm == _kToolWorkspaceWriteFile) {
      final String content = (params[_kContentKey] ??
              params[_kTextKey] ??
              params[_kCodeContentKey] ??
              '')
          .toString();
      files[key] = content;
      _persistToBrowserStorage();
    } else if (norm == _kToolEditFile) {
      final String oldText = (params[_kOldStringKey] ??
              params[_kOldTextKey] ??
              params[_kTargetContentKey] ??
              '')
          .toString();
      final String newText = (params[_kNewStringKey] ??
              params[_kNewTextKey] ??
              params[_kReplacementContentKey] ??
              params[_kContentKey] ??
              '')
          .toString();
      final String existing = files[key] ?? '';
      files[key] = oldText.isEmpty
          ? '$existing$newText'
          : existing.replaceFirst(oldText, newText);
      _persistToBrowserStorage();
    } else if (norm == _kToolMultiedit) {
      final Object? editsRaw = params[_kEditsKey];
      if (editsRaw is List) {
        String updated = files[key] ?? '';
        for (final Object? edit in editsRaw) {
          if (edit is Map) {
            final String oldText =
                (edit[_kOldStringKey] ?? edit[_kOldTextKey] ?? '').toString();
            final String newText =
                (edit[_kNewStringKey] ?? edit[_kNewTextKey] ?? '').toString();
            if (oldText.isNotEmpty) {
              updated = updated.replaceFirst(oldText, newText);
            }
          }
        }
        files[key] = updated;
        _persistToBrowserStorage();
      }
    }
  }

  List<String> roots() {
    final Map<String, dynamic>? resp =
        RustMarkdownBridge.tryDispatchTerminalRpc(
      const <String, Object?>{_kTypeKey: _kRpcWorkspaceRoots},
    );
    final Object? rawRoots = resp?[_kRootsKey];
    if (rawRoots is List) {
      final List<String> parsed = rawRoots
          .map((Object? e) => '$e')
          .where((String s) => s.isNotEmpty)
          .toList();
      if (parsed.isNotEmpty) {
        return parsed;
      }
    }
    return const <String>['opfs://workspace', '/workspace'];
  }

  List<String> listDir(String p) {
    final String prefix = _cleanKey(p);
    final Set<String> combined = files.keys
        .where((String k) => prefix.isEmpty || k.startsWith(prefix))
        .toSet();
    final Map<String, dynamic>? resp =
        RustMarkdownBridge.tryDispatchTerminalRpc(
      <String, Object?>{_kTypeKey: _kRpcWorkspaceListDir, _kPathKey: p},
    );
    final Object? entries = resp?[_kEntriesKey];
    if (entries is List) {
      for (final Object? entry in entries) {
        if (entry is Map) {
          final String path =
              (entry[_kPathKey] ?? entry[_kNameKey] ?? '').toString().trim();
          if (path.isNotEmpty) {
            combined.add(_cleanKey(path));
          }
        }
      }
    }
    return combined.toList()..sort();
  }

  String readFile(String p) {
    final String key = _cleanKey(p);
    final Map<String, dynamic>? resp =
        RustMarkdownBridge.tryDispatchTerminalRpc(
      <String, Object?>{_kTypeKey: _kRpcWorkspaceReadFile, _kPathKey: p},
    );
    if (resp != null && resp[_kStatusKey] == _kStatusOk) {
      final String content = (resp[_kContentKey] ?? '').toString();
      files[key] = content;
      return content;
    }
    return files[key] ?? '';
  }

  void _dispatchWorkspaceWrite(String path, String content) {
    final Map<String, Object?> rpc = <String, Object?>{
      _kTypeKey: _kRpcWorkspaceWriteFile,
      _kPathKey: path,
      _kContentKey: content,
    };
    RustMarkdownBridge.tryDispatchTerminalRpc(rpc);
    final WebWorkerRpcTransport? activeTransport = transport;
    if (activeTransport != null) {
      unawaited(activeTransport.sendRequestJson(rpc));
    }
  }

  void writeFile(String p, String c) {
    final String key = _cleanKey(p);
    files[key] = c;
    _persistToBrowserStorage();
    _dispatchWorkspaceWrite(p, c);
  }
}
