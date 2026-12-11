// FFI bindings for the Storage & Space Analyzer Workbench
// (`crates/flm-ffi/src/api/storage.rs`, `L113.A.1`, `L139.A.4`).
// ignore_for_file: invalid_use_of_internal_member

import 'dart:convert';

import '../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../core/services/frb_chat_event_ffi_io.dart';
import '../frb_generated.dart';

/// Canonical storage categories matching [`flm_chat::StorageCategory`] (`crates/flm-chat/src/storage/storage_analyzer.rs:14`).
enum FfiStorageCategory {
  models('models'),
  prefixCaches('prefix_caches'),
  conversations('conversations'),
  jujutsuHistory('jujutsu_history'),
  workspaceFiles('workspace_files'),
  orphanedBlobs('orphaned_blobs');

  const FfiStorageCategory(this.id);
  final String id;

  static FfiStorageCategory parseId(String raw) {
    final String normalized = raw.trim().toLowerCase();
    return switch (normalized) {
      'models' || 'model_cache' => FfiStorageCategory.models,
      'prefix_caches' => FfiStorageCategory.prefixCaches,
      'conversations' ||
      'trajectory' ||
      'database' =>
        FfiStorageCategory.conversations,
      'jujutsu_history' || 'jj_repository' => FfiStorageCategory.jujutsuHistory,
      'orphaned_blobs' ||
      'media_attachment' =>
        FfiStorageCategory.orphanedBlobs,
      _ => FfiStorageCategory.workspaceFiles,
    };
  }
}

/// Summary of bytes and item count for a single [`FfiStorageCategory`] (`L139.A.4`).
class StorageCategoryBreakdownDto {
  final FfiStorageCategory category;
  final int bytes;
  final int itemCount;
  final int reclaimableBytes;

  const StorageCategoryBreakdownDto({
    required this.category,
    required this.bytes,
    required this.itemCount,
    required this.reclaimableBytes,
  });

  factory StorageCategoryBreakdownDto.fromJson(Map<String, dynamic> json) {
    return StorageCategoryBreakdownDto(
      category: FfiStorageCategory.parseId('${json['category'] ?? ''}'),
      bytes:
          (json['bytes'] as num? ?? json['total_bytes'] as num?)?.toInt() ?? 0,
      itemCount: (json['item_count'] as num?)?.toInt() ?? 0,
      reclaimableBytes: (json['reclaimable_bytes'] as num?)?.toInt() ?? 0,
    );
  }
}

/// A single inspectable storage item reported by [`scanStorage`] (`L139.A.4`).
class StorageItemEntryDto {
  final String id;
  final String label;
  final FfiStorageCategory category;
  final int bytes;
  final String path;
  final bool reclaimable;
  final bool compressible;
  final String detail;
  final int ageDaysValue;
  final int reclaimableBytesValue;
  final bool isOrphanedValue;

  const StorageItemEntryDto({
    required this.id,
    required this.label,
    required this.category,
    required this.bytes,
    required this.path,
    required this.reclaimable,
    required this.compressible,
    required this.detail,
    this.ageDaysValue = 0,
    this.reclaimableBytesValue = 0,
    this.isOrphanedValue = false,
  });

  factory StorageItemEntryDto.fromJson(Map<String, dynamic> json) {
    final String id = '${json['id'] ?? ''}';
    final bool isOrphaned = json['is_orphaned'] as bool? ?? false;
    final FfiStorageCategory parsedCat =
        FfiStorageCategory.parseId('${json['category'] ?? ''}');
    final FfiStorageCategory cat =
        (isOrphaned && parsedCat != FfiStorageCategory.models)
            ? FfiStorageCategory.orphanedBlobs
            : parsedCat;
    final int sizeBytes =
        (json['bytes'] as num? ?? json['size_bytes'] as num?)?.toInt() ?? 0;
    final int reclaimableBytes =
        (json['reclaimable_bytes'] as num?)?.toInt() ?? 0;
    return StorageItemEntryDto(
      id: id,
      label: '${json['label'] ?? json['title'] ?? id}',
      category: cat,
      bytes: sizeBytes,
      path: '${json['path'] ?? json['subtitle_or_path'] ?? ''}',
      reclaimable: json['reclaimable'] as bool? ??
          json['can_delete'] as bool? ??
          (reclaimableBytes > 0),
      compressible: json['compressible'] as bool? ??
          json['can_compress'] as bool? ??
          false,
      detail: '${json['detail'] ?? ''}',
      ageDaysValue: (json['age_days'] as num?)?.toInt() ?? 0,
      reclaimableBytesValue: reclaimableBytes > 0
          ? reclaimableBytes
          : ((json['reclaimable'] == true || json['compressible'] == true)
              ? sizeBytes
              : 0),
      isOrphanedValue: isOrphaned,
    );
  }

  String get title => label;
  String get subtitle => detail.isNotEmpty ? '$path • $detail' : path;
  int get sizeBytes => bytes;
  int get reclaimableBytes => reclaimableBytesValue;
  int get ageDays => ageDaysValue;
  bool get isOrphaned =>
      isOrphanedValue || category == FfiStorageCategory.orphanedBlobs;
  bool get canCompress => compressible;
  bool get canDelete => reclaimable;
}

/// Complete itemized storage breakdown report returned by [`scanStorage`] (`L139.A.4`).
class StorageBreakdownReportDto {
  final int totalBytes;
  final int freeBytes;
  final int reclaimableBytes;
  final List<StorageCategoryBreakdownDto> categories;
  final List<StorageItemEntryDto> items;

  const StorageBreakdownReportDto({
    required this.totalBytes,
    required this.freeBytes,
    required this.reclaimableBytes,
    required this.categories,
    required this.items,
  });

  factory StorageBreakdownReportDto.fromJson(Map<String, dynamic> json) {
    final List<StorageItemEntryDto> items =
        (json['items'] as List<dynamic>? ?? const <dynamic>[])
            .whereType<Map<String, dynamic>>()
            .map(StorageItemEntryDto.fromJson)
            .toList(growable: false);
    final List<StorageCategoryBreakdownDto> categories =
        (json['categories'] as List<dynamic>? ?? const <dynamic>[])
            .whereType<Map<String, dynamic>>()
            .map(StorageCategoryBreakdownDto.fromJson)
            .toList(growable: false);
    return StorageBreakdownReportDto(
      totalBytes: (json['total_bytes'] as num?)?.toInt() ?? 0,
      freeBytes: (json['free_bytes'] as num?)?.toInt() ?? 0,
      reclaimableBytes: (json['reclaimable_bytes'] as num? ??
                  json['total_reclaimable_bytes'] as num?)
              ?.toInt() ??
          0,
      categories: categories,
      items: items,
    );
  }
}

/// Explicit cleanup operation executed by [`cleanStorageItems`] (`L139.A.4`).
class StorageCleanupActionDto {
  static const String compressTrajectoriesAndDbs = 'compress_trajectory';
  static const String deleteSelected = 'delete_orphaned_blob';

  final String kind;
  final String? path;
  final String? itemId;
  final String? conversationId;
  final String? workspaceRoot;

  const StorageCleanupActionDto({
    required this.kind,
    this.path,
    this.itemId,
    this.conversationId,
    this.workspaceRoot,
  });

  const StorageCleanupActionDto.deleteItem({required String this.itemId})
      : kind = 'delete_item',
        path = null,
        conversationId = null,
        workspaceRoot = null;

  const StorageCleanupActionDto.deleteOrphanedBlob({required String this.path})
      : kind = 'delete_orphaned_blob',
        itemId = null,
        conversationId = null,
        workspaceRoot = null;

  const StorageCleanupActionDto.deletePrefixCache({required String this.path})
      : kind = 'delete_prefix_cache',
        itemId = null,
        conversationId = null,
        workspaceRoot = null;

  const StorageCleanupActionDto.compressTrajectory({
    required String this.conversationId,
  })  : kind = 'compress_trajectory',
        path = null,
        itemId = null,
        workspaceRoot = null;

  const StorageCleanupActionDto.compactJujutsuOpLog({
    required String this.workspaceRoot,
  })  : kind = 'compact_jujutsu_op_log',
        path = null,
        itemId = null,
        conversationId = null;

  const StorageCleanupActionDto.deleteModelArchive({required String this.path})
      : kind = 'delete_model_archive',
        itemId = null,
        conversationId = null,
        workspaceRoot = null;

  Map<String, Object?> toJson() => <String, Object?>{
        'kind': kind,
        if (path != null) 'path': path,
        if (itemId != null) 'item_id': itemId,
        if (conversationId != null) 'conversation_id': conversationId,
        if (workspaceRoot != null) 'workspace_root': workspaceRoot,
      };
}

/// Receipt returned after running storage cleanup actions (`L139.A.4`).
class StorageCleanupReceiptDto {
  final int reclaimedBytes;
  final int compressedTrajectories;
  final int deletedBlobs;
  final int deletedPrefixCaches;
  final int compactedJjRepos;
  final int deletedModels;
  final String summary;

  const StorageCleanupReceiptDto({
    required this.reclaimedBytes,
    this.compressedTrajectories = 0,
    this.deletedBlobs = 0,
    this.deletedPrefixCaches = 0,
    this.compactedJjRepos = 0,
    this.deletedModels = 0,
    this.summary = '',
  });

  factory StorageCleanupReceiptDto.fromJson(Map<String, dynamic> json) {
    return StorageCleanupReceiptDto(
      reclaimedBytes: (json['reclaimed_bytes'] as num?)?.toInt() ?? 0,
      compressedTrajectories:
          (json['compressed_trajectories'] as num?)?.toInt() ?? 0,
      deletedBlobs: (json['deleted_blobs'] as num?)?.toInt() ?? 0,
      deletedPrefixCaches:
          (json['deleted_prefix_caches'] as num?)?.toInt() ?? 0,
      compactedJjRepos: (json['compacted_jj_repos'] as num? ??
                  json['compacted_databases'] as num?)
              ?.toInt() ??
          0,
      deletedModels: (json['deleted_models'] as num?)?.toInt() ?? 0,
      summary: '${json['summary'] ?? ''}',
    );
  }

  int get affectedItems =>
      compressedTrajectories +
      deletedBlobs +
      deletedPrefixCaches +
      compactedJjRepos +
      deletedModels;
}

/// Injectable FFI binding table for `StorageAnalyzerWorkbench` (`crates/flm-ffi/src/api/storage.rs`, `L139.A.4`).
class StorageAnalyzerFfiBindings {
  const StorageAnalyzerFfiBindings({
    required this.scanStorage,
    required this.cleanStorageItems,
    required this.pruneOrphanedStorage,
    required this.pruneColdPrefixCaches,
    required this.compactJujutsuStores,
    this.isInitialized,
  });

  final Future<StorageBreakdownReportDto> Function({
    required List<String> workspaceRoots,
    int? freeDiskBytes,
  }) scanStorage;

  final Future<StorageCleanupReceiptDto> Function({
    required List<StorageCleanupActionDto> actions,
  }) cleanStorageItems;

  final Future<StorageCleanupReceiptDto> Function({
    required List<String> workspaceRoots,
  }) pruneOrphanedStorage;

  final Future<StorageCleanupReceiptDto> Function({
    required List<String> workspaceRoots,
  }) pruneColdPrefixCaches;

  final Future<StorageCleanupReceiptDto> Function({
    required List<String> workspaceRoots,
  }) compactJujutsuStores;

  final bool Function()? isInitialized;

  static StorageAnalyzerFfiBindings? active;

  static bool get isActiveOrRustInitialized {
    final StorageAnalyzerFfiBindings? current = active;
    if (current != null) {
      return current.isInitialized?.call() ?? true;
    }
    try {
      return isRealRustLibBridgeReady;
    } on Object {
      return false;
    }
  }
}

/// Creates the default [`StorageAnalyzerFfiBindings`] wired to `flm-ffi` (`L139.A.4`, `L168.A.2`).
StorageAnalyzerFfiBindings createDefaultStorageAnalyzerFfiBindings() {
  return StorageAnalyzerFfiBindings(
    isInitialized: () => isRealRustLibBridgeReady,
    scanStorage: _defaultScanStorage,
    cleanStorageItems: _defaultCleanStorageItems,
    pruneOrphanedStorage: _defaultPruneOrphanedStorage,
    pruneColdPrefixCaches: _defaultPruneColdPrefixCaches,
    compactJujutsuStores: _defaultCompactJujutsuStores,
  );
}

Future<StorageBreakdownReportDto> _defaultScanStorage({
  required List<String> workspaceRoots,
  int? freeDiskBytes,
}) async {
  if (!isRealRustLibBridgeReady) {
    throw StateError('RustLib is not initialized for scanStorage');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'scan_storage',
    'workspace_roots': workspaceRoots,
    'free_disk_bytes': freeDiskBytes,
  });
  String? raw;
  try {
    raw = await RustLib.instance.api
        .crateApiWorkspaceInspectAppStorageJson(filterJson: '');
  } on Object {
    raw = null;
  }
  if (raw == null || raw.trim().isEmpty) {
    raw = DynamicLibraryChatRuntimeService.instance.dispatchStorageRpc(payload);
  }
  final Object? decoded = jsonDecode(raw);
  if (decoded is Map<String, dynamic>) {
    return StorageBreakdownReportDto.fromJson(decoded);
  }
  throw StateError('Invalid FFI response for scanStorage: $raw');
}

Future<StorageCleanupReceiptDto> _defaultCleanStorageItems({
  required List<StorageCleanupActionDto> actions,
}) async {
  if (!isRealRustLibBridgeReady) {
    throw StateError('RustLib is not initialized for cleanStorageItems');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'clean_storage_items',
    'actions': actions.map((StorageCleanupActionDto a) => a.toJson()).toList(),
  });
  final String raw =
      DynamicLibraryChatRuntimeService.instance.dispatchStorageRpc(payload);
  final Object? decoded = jsonDecode(raw);
  if (decoded is Map<String, dynamic>) {
    return StorageCleanupReceiptDto.fromJson(decoded);
  }
  throw StateError('Invalid FFI response for cleanStorageItems: $raw');
}

Future<StorageCleanupReceiptDto> _defaultPruneOrphanedStorage({
  required List<String> workspaceRoots,
}) async {
  if (!isRealRustLibBridgeReady) {
    throw StateError('RustLib is not initialized for pruneOrphanedStorage');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'prune_orphaned_storage',
    'workspace_roots': workspaceRoots,
  });
  final String raw =
      DynamicLibraryChatRuntimeService.instance.dispatchStorageRpc(payload);
  final Object? decoded = jsonDecode(raw);
  if (decoded is Map<String, dynamic>) {
    return StorageCleanupReceiptDto.fromJson(decoded);
  }
  throw StateError('Invalid FFI response for pruneOrphanedStorage: $raw');
}

Future<StorageCleanupReceiptDto> _defaultPruneColdPrefixCaches({
  required List<String> workspaceRoots,
}) async {
  if (!isRealRustLibBridgeReady) {
    throw StateError('RustLib is not initialized for pruneColdPrefixCaches');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'prune_cold_prefix_caches',
    'workspace_roots': workspaceRoots,
  });
  final String raw =
      DynamicLibraryChatRuntimeService.instance.dispatchStorageRpc(payload);
  final Object? decoded = jsonDecode(raw);
  if (decoded is Map<String, dynamic>) {
    return StorageCleanupReceiptDto.fromJson(decoded);
  }
  throw StateError('Invalid FFI response for pruneColdPrefixCaches: $raw');
}

Future<StorageCleanupReceiptDto> _defaultCompactJujutsuStores({
  required List<String> workspaceRoots,
}) async {
  if (!isRealRustLibBridgeReady) {
    throw StateError('RustLib is not initialized for compactJujutsuStores');
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'compact_jujutsu_stores',
    'workspace_roots': workspaceRoots,
  });
  final String raw =
      DynamicLibraryChatRuntimeService.instance.dispatchStorageRpc(payload);
  final Object? decoded = jsonDecode(raw);
  if (decoded is Map<String, dynamic>) {
    return StorageCleanupReceiptDto.fromJson(decoded);
  }
  throw StateError('Invalid FFI response for compactJujutsuStores: $raw');
}

/// Scans itemized disk storage across the 6 canonical [`FfiStorageCategory`] buckets (`crates/flm-ffi/src/api/storage.rs:28`, `L139.A.4`).
Future<StorageBreakdownReportDto> scanStorage({
  List<String> workspaceRoots = const <String>[],
  int? freeDiskBytes,
}) async {
  final StorageAnalyzerFfiBindings? custom = StorageAnalyzerFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom.scanStorage(
      workspaceRoots: workspaceRoots,
      freeDiskBytes: freeDiskBytes,
    );
  }
  return _defaultScanStorage(
    workspaceRoots: workspaceRoots,
    freeDiskBytes: freeDiskBytes,
  );
}

/// Executes explicit [`StorageCleanupActionDto`] operations (`crates/flm-ffi/src/api/storage.rs:47`, `L139.A.4`).
Future<StorageCleanupReceiptDto> cleanStorageItems({
  List<StorageCleanupActionDto> actions = const <StorageCleanupActionDto>[],
  String? action,
  List<String>? itemIds,
}) async {
  final List<StorageCleanupActionDto> effectiveActions =
      actions.isNotEmpty || action == null
          ? actions
          : (itemIds ?? const <String>[])
              .map(
                (String id) => StorageCleanupActionDto(
                  kind: action,
                  path: id,
                  conversationId: id,
                ),
              )
              .toList(growable: false);
  final StorageAnalyzerFfiBindings? custom = StorageAnalyzerFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom.cleanStorageItems(actions: effectiveActions);
  }
  return _defaultCleanStorageItems(actions: effectiveActions);
}

/// Prunes all orphaned `.part`/`.tmp` downloads and unreferenced CAS blobs (`crates/flm-ffi/src/api/storage.rs:61`, `L139.A.4`).
Future<StorageCleanupReceiptDto> pruneOrphanedStorage({
  List<String> workspaceRoots = const <String>[],
}) async {
  final StorageAnalyzerFfiBindings? custom = StorageAnalyzerFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom.pruneOrphanedStorage(workspaceRoots: workspaceRoots);
  }
  return _defaultPruneOrphanedStorage(workspaceRoots: workspaceRoots);
}

/// Prunes cold `.flmprefix` prefix cache snapshots (`crates/flm-ffi/src/api/storage.rs:76`, `L139.A.4`).
Future<StorageCleanupReceiptDto> pruneColdPrefixCaches({
  List<String> workspaceRoots = const <String>[],
}) async {
  final StorageAnalyzerFfiBindings? custom = StorageAnalyzerFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom.pruneColdPrefixCaches(workspaceRoots: workspaceRoots);
  }
  return _defaultPruneColdPrefixCaches(workspaceRoots: workspaceRoots);
}

/// Compacts all discovered Jujutsu `.jj/repo/op_store` & `store` repositories (`crates/flm-ffi/src/api/storage.rs:91`, `L139.A.4`).
Future<StorageCleanupReceiptDto> compactJujutsuStores({
  List<String> workspaceRoots = const <String>[],
}) async {
  final StorageAnalyzerFfiBindings? custom = StorageAnalyzerFfiBindings.active;
  if (custom != null && (custom.isInitialized?.call() ?? true)) {
    return custom.compactJujutsuStores(workspaceRoots: workspaceRoots);
  }
  return _defaultCompactJujutsuStores(workspaceRoots: workspaceRoots);
}
