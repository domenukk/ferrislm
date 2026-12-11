import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../features/settings/data/browser_config_storage.dart';
import '../../rust/api/workspace.dart'
    show WorkspaceRoot, WorkspaceRootAccess, WorkspaceRootKind;

export '../../rust/api/workspace.dart'
    show WorkspaceRoot, WorkspaceRootAccess, WorkspaceRootKind;

/// Byte caps applied by the Dart side when reading workspace files.
abstract final class WorkspaceReadLimits {
  /// Maximum bytes requested for an inline text preview.
  static const int inlinePreviewMaxBytes = 262144;

  /// Files larger than this are never read eagerly while listing a directory.
  static const int eagerPreviewMaxFileBytes = 65536;

  /// Maximum number of files read eagerly per directory listing.
  static const int eagerPreviewMaxFiles = 24;
}

/// Workspace operations a [WorkspaceService] may declare unavailable.
enum WorkspaceOperation {
  roots('workspace_roots'),
  listDir('workspace_list_dir'),
  readFile('workspace_read_file'),
  writeFile('workspace_write_file'),
  delete('workspace_delete'),
  mkdir('workspace_mkdir'),
  registerRoot('workspace_register_root'),
  unregisterRoot('workspace_unregister_root'),
  pickFolder('storage_access.pick_folder');

  const WorkspaceOperation(this.wireName);

  /// Stable identifier matching the Rust FFI / platform channel entrypoint.
  final String wireName;
}

/// Why no real filesystem workspace can be offered in the current configuration.
enum WorkspaceUnavailableReason {
  remoteBackend(
    'The remote flm-serve backend publishes no filesystem routes; the File Browser '
    'only works against the local Rust store.',
  ),
  demoMode(
    'Demo mode runs without the Rust runtime, so no sandboxed filesystem exists.',
  ),
  webWorkerHasNoFilesystemApi(
    'The browser WebGPU worker exposes no local browser storage file-browsing API '
    '(only model cache management), so no workspace root is available on web.',
  ),
  platformStubOnly(
    'This build target has neither dart:io nor a browser runtime; no filesystem '
    'access is possible.',
  );

  const WorkspaceUnavailableReason(this.description);

  /// User-facing explanation.
  final String description;
}

/// Availability of a real workspace for the active backend.
sealed class WorkspaceAvailability {
  const WorkspaceAvailability();
}

/// A real, policy-sandboxed workspace backed by Rust / the platform layer.
final class WorkspaceAvailable extends WorkspaceAvailability {
  const WorkspaceAvailable();
}

/// No workspace exists; [reason] explains why so the UI can say so.
final class WorkspaceUnavailable extends WorkspaceAvailability {
  /// Why the workspace is unavailable.
  final WorkspaceUnavailableReason reason;

  const WorkspaceUnavailable(this.reason);
}

/// Typed error raised when a [WorkspaceService] cannot perform [operation].
///
/// Raised instead of returning fabricated entries so callers can surface the gap.
class WorkspaceUnsupportedBackendOperation implements Exception {
  /// The operation that is unavailable.
  final WorkspaceOperation operation;

  /// Runtime type name of the service that declined the operation.
  final String backendName;

  /// Why the operation is unavailable.
  final WorkspaceUnavailableReason reason;

  const WorkspaceUnsupportedBackendOperation({
    required this.operation,
    required this.backendName,
    required this.reason,
  });

  @override
  String toString() =>
      'WorkspaceUnsupportedBackendOperation(${operation.wireName} via '
      '$backendName): ${reason.description}';
}

/// Whether the platform can open a native folder picker.
sealed class FolderPickerAvailability {
  const FolderPickerAvailability();
}

/// A native folder picker exists on this platform.
final class FolderPickerAvailable extends FolderPickerAvailability {
  const FolderPickerAvailable();
}

/// No folder picker exists; [detail] names the missing piece.
final class FolderPickerUnavailable extends FolderPickerAvailability {
  /// Explanation shown to the user.
  final String detail;

  const FolderPickerUnavailable(this.detail);
}

/// Canonical LocalStorage key used to persist browser sandboxed workspace files across reloads.
const String kBrowserWorkspaceStorageKey = 'flm_browser_workspace_v1';

/// Legacy flat-map LocalStorage key previously written exclusively by the WebGPU worker;
/// kept synchronized with [kBrowserWorkspaceStorageKey] for backwards-compatible state bundles
/// and migrated automatically on first read (`P0-6`).
const String kLegacyWebGpuWorkspaceStorageKey = 'flm_webgpu_workspace_files_v1';

/// Quarantine LocalStorage key used when [kBrowserWorkspaceStorageKey] contains malformed JSON.
const String kBrowserWorkspaceCorruptStorageKey =
    'flm_browser_workspace_v1.corrupt';

/// Unified browser `localStorage` workspace synchronizer bridging
/// [kBrowserWorkspaceStorageKey] (`WorkspaceBrowser` / `FilePreviewWorkbench`) and
/// [kLegacyWebGpuWorkspaceStorageKey] (`WebGpuWorkspaceStorage`) with live change
/// broadcasting and automatic legacy migration on first read (`P0-6`).
abstract final class BrowserWorkspaceStorageSync {
  static final StreamController<Map<String, String>> _changesController =
      StreamController<Map<String, String>>.broadcast();

  /// Broadcast stream emitting unified workspace file maps whenever the Web agent
  /// mutates files so [ProjectNotifier] and [WorkspaceBrowser] refresh live.
  static Stream<Map<String, String>> get workspaceFilesSyncStream =>
      _changesController.stream;

  /// Reads and migrates workspace files across [kBrowserWorkspaceStorageKey] and
  /// legacy [kLegacyWebGpuWorkspaceStorageKey], persisting newly migrated entries
  /// into [kBrowserWorkspaceStorageKey] on first read.
  static Map<String, String> readAndMigrateWorkspaceFiles({
    BrowserConfigStorage storage = const BrowserConfigStorage(),
  }) {
    final ({Map<String, String> files, List<String> dirs}) primary =
        _readStructured(storage);
    final Map<String, String> legacy = _readFlat(storage);
    bool migrated = false;
    final Map<String, String> merged = <String, String>{...primary.files};
    legacy.forEach((String k, String v) {
      if (!merged.containsKey(k)) {
        merged[k] = v;
        migrated = true;
      }
    });
    if (migrated) {
      _writeStructured(storage, merged, primary.dirs);
    }
    return merged;
  }

  /// Mirrors Web worker file mutations into [kBrowserWorkspaceStorageKey] and
  /// [kLegacyWebGpuWorkspaceStorageKey] and notifies live UI subscribers.
  static void mirrorWorkerFilesToBrowserStorage(
    Map<String, String> workerFiles, {
    Set<String> deletedPaths = const <String>{},
    BrowserConfigStorage storage = const BrowserConfigStorage(),
  }) {
    final ({Map<String, String> files, List<String> dirs}) existing =
        _readStructured(storage);
    final Map<String, String> merged = <String, String>{
      ...existing.files,
      ...workerFiles,
    };
    for (final String deleted in deletedPaths) {
      merged.remove(deleted);
      merged.removeWhere((String k, _) => k.startsWith('$deleted/'));
    }
    _writeStructured(storage, merged, existing.dirs);
    try {
      storage.write(kLegacyWebGpuWorkspaceStorageKey, jsonEncode(merged));
    } on Object catch (err, st) {
      debugPrint(
        '[BrowserWorkspaceStorageSync] worker mirror write failed: $err\n$st',
      );
    }
    if (!_changesController.isClosed) {
      _changesController.add(Map<String, String>.unmodifiable(merged));
    }
  }

  /// Mirrors a File Browser create/edit/delete into [kLegacyWebGpuWorkspaceStorageKey]
  /// so the Web agent observes user workspace edits immediately.
  static void mirrorBrowserFileToWorkerStorage({
    required String relPath,
    String? content,
    BrowserConfigStorage storage = const BrowserConfigStorage(),
  }) {
    final String clean = relPath.trim().replaceFirst(RegExp('^/+'), '');
    if (clean.isEmpty) return;
    final Map<String, String> flat = _readFlat(storage);
    if (content == null) {
      flat.remove(clean);
      flat.removeWhere((String k, _) => k.startsWith('$clean/'));
    } else {
      flat[clean] = content;
    }
    try {
      storage.write(kLegacyWebGpuWorkspaceStorageKey, jsonEncode(flat));
    } on Object catch (err, st) {
      debugPrint(
        '[BrowserWorkspaceStorageSync] browser->worker sync failed: $err\n$st',
      );
    }
  }

  static ({Map<String, String> files, List<String> dirs}) _readStructured(
    BrowserConfigStorage storage,
  ) {
    final String? raw = storage.read(kBrowserWorkspaceStorageKey);
    if (raw == null || raw.isEmpty) {
      return (files: <String, String>{}, dirs: <String>[]);
    }
    try {
      final Object? decoded = jsonDecode(raw);
      if (decoded is! Map) {
        return (files: <String, String>{}, dirs: <String>[]);
      }
      final Map<String, String> files = <String, String>{};
      final Object? rawFiles = decoded['files'];
      if (rawFiles is Map) {
        rawFiles.forEach((Object? k, Object? v) {
          if (k is String && v is String && k.isNotEmpty) files[k] = v;
        });
      }
      final List<String> dirs = <String>[
        if (decoded['dirs'] case final List<Object?> rawDirs)
          for (final Object? d in rawDirs)
            if (d is String && d.isNotEmpty) d,
      ];
      return (files: files, dirs: dirs);
    } on Object catch (err, st) {
      debugPrint(
        '[BrowserWorkspaceStorageSync] read structured workspace failed: $err\n$st',
      );
      return (files: <String, String>{}, dirs: <String>[]);
    }
  }

  static Map<String, String> _readFlat(BrowserConfigStorage storage) {
    final String? raw = storage.read(kLegacyWebGpuWorkspaceStorageKey);
    if (raw == null || raw.isEmpty) return <String, String>{};
    try {
      final Object? decoded = jsonDecode(raw);
      if (decoded is! Map) return <String, String>{};
      return <String, String>{
        for (final MapEntry<Object?, Object?> e in decoded.entries)
          if (e.key is String &&
              e.value is String &&
              (e.key as String).isNotEmpty)
            e.key as String: e.value as String,
      };
    } on Object catch (err, st) {
      debugPrint(
        '[BrowserWorkspaceStorageSync] read flat workspace failed: $err\n$st',
      );
      return <String, String>{};
    }
  }

  static void _writeStructured(
    BrowserConfigStorage storage,
    Map<String, String> files,
    List<String> dirs,
  ) {
    try {
      storage.write(
        kBrowserWorkspaceStorageKey,
        jsonEncode(<String, Object?>{'files': files, 'dirs': dirs}),
      );
    } on Object catch (err, st) {
      debugPrint(
        '[BrowserWorkspaceStorageSync] write structured workspace failed: $err\n$st',
      );
    }
  }
}

/// Default workspace root offered by [SandboxMemoryWorkspaceService].
const WorkspaceRoot defaultSandboxWorkspaceRoot = WorkspaceRoot(
  id: 'sandbox',
  kind: WorkspaceRootKind.sandboxWorkspace,
  access: WorkspaceRootAccess.nativeFs,
  displayName: 'Project Files',
  pathOrUri: '/workspace',
  writable: true,
);

/// Default starter files seeded into a fresh browser workspace so the
/// File Explorer opens with Markdown, Python, and WGSL examples ready.
const Map<String, String> defaultWorkspaceStarterFiles = <String, String>{
  'README.md': '''# ferrisLM Workspace Architecture

Welcome to your **Project Files** workspace. All Markdown rendering and multi-language syntax highlighting are powered by the shared Rust `flm-markdown` crate.

## Supported Capabilities

| Subsystem | Engine | Status |
| :--- | :--- | :--- |
| Markdown AST & GFM Tables | `flm-markdown` (Rust / WASM) | Active |
| Syntax Highlighting | `syntect` + Lexical Analyzer | 15+ Languages |
| Embedded Script Runner | Monty Python & Shell | Ready |

## Verification Checklist

- [x] Render GitHub Flavored Markdown tables and task lists
- [x] Highlight fenced `python`, `rust`, and `wgsl` code blocks
- [x] Inspect structured JSON (`model_config.json`)
- [ ] Run `scripts/verify_pipeline.py` in the interactive Console tab
''',
  'model_config.json': '''{
  "model_id": "gemma-3-4b-it-q4_k_m",
  "quantization": "Q4_K_M",
  "context_length": 32768,
  "gpu_dispatch": {
    "backend": "vk-compute-wgsl",
    "workgroup_size": [64, 1, 1],
    "flash_attention": true,
    "kv_cache_dtype": "f16"
  },
  "sampling": {
    "temperature": 0.7,
    "top_p": 0.95,
    "min_p": 0.05
  }
}
''',
  'compute_kernel.wgsl':
      '''// WebGPU Q4_K Dequantization & Matrix-Vector Multiply Kernel
struct QuantBlockQ4 {
    scale: f32,
    zero_point: f32,
    packed_weights: array<u32, 8>,
};

@group(0) @binding(0) var<storage, read> weights: array<QuantBlockQ4>;
@group(0) @binding(1) var<storage, read> activations: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row: u32 = gid.x;
    let block = weights[row];
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let word: u32 = block.packed_weights[i];
        let nibble: f32 = f32(word & 0xFu);
        acc = acc + (nibble - block.zero_point) * block.scale * activations[i];
    }
    output[row] = acc;
}
''',
  'scripts/verify_pipeline.py': '''#!/usr/bin/env python3
"""Verify on-device tier routing and sandbox pipeline health."""

if __name__ == "__main__":
    print("[verify_pipeline] Tier router + Python sandbox check: OK")
''',
};
