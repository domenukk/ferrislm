// ignore_for_file: invalid_use_of_internal_member, non_constant_identifier_names

import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter_rust_bridge/flutter_rust_bridge_for_generated.dart';

import '../../core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) '../../core/services/frb_chat_event_ffi_io.dart';
import '../../features/settings/data/web_state_bundle_codec.dart';
import '../../features/settings/presentation/widgets/state_export_import_types.dart';
import '../../features/settings/state_export_import_modal.dart';
import '../frb_generated.dart' show RustLib;

/// Deep storage and configuration salvage summary returned by [`recoverAppStorageAndConfigs`].
abstract class DeepStorageRecoverySummary implements RustOpaqueInterface {
  const factory DeepStorageRecoverySummary({
    int conversationsRecovered,
    int messagesRecovered,
    int eventsRecovered,
    int checkpointsRecovered,
    List<String> configKeysSalvaged,
    List<String> inspectedFiles,
    bool draftTextRecovered,
    bool ledgerRecovered,
  }) = DartDeepStorageRecoverySummary;

  static DeepStorageRecoverySummary fromJson(Map<String, dynamic> json) =>
      DartDeepStorageRecoverySummary.fromJson(json);
}

class DartDeepStorageRecoverySummary implements DeepStorageRecoverySummary {
  @override
  void dispose() {}

  @override
  bool get isDisposed => false;

  final int conversationsRecovered;
  final int messagesRecovered;
  final int eventsRecovered;
  final int checkpointsRecovered;
  final List<String> configKeysSalvaged;
  final List<String> inspectedFiles;
  final bool draftTextRecovered;
  final bool ledgerRecovered;

  const DartDeepStorageRecoverySummary({
    this.conversationsRecovered = 0,
    this.messagesRecovered = 0,
    this.eventsRecovered = 0,
    this.checkpointsRecovered = 0,
    this.configKeysSalvaged = const <String>[],
    this.inspectedFiles = const <String>[],
    this.draftTextRecovered = false,
    this.ledgerRecovered = false,
  });

  factory DartDeepStorageRecoverySummary.fromJson(Map<String, dynamic> json) {
    return DartDeepStorageRecoverySummary(
      conversationsRecovered:
          (json['conversations_recovered'] as num?)?.toInt() ?? 0,
      messagesRecovered: (json['messages_recovered'] as num?)?.toInt() ?? 0,
      eventsRecovered: (json['events_recovered'] as num?)?.toInt() ?? 0,
      checkpointsRecovered:
          (json['checkpoints_recovered'] as num?)?.toInt() ?? 0,
      configKeysSalvaged:
          (json['config_keys_salvaged'] as List<dynamic>? ?? const <dynamic>[])
              .map((Object? e) => e.toString())
              .toList(growable: false),
      inspectedFiles:
          (json['inspected_files'] as List<dynamic>? ?? const <dynamic>[])
              .map((Object? e) => e.toString())
              .toList(growable: false),
      draftTextRecovered: json['draft_text_recovered'] as bool? ?? false,
      ledgerRecovered: json['ledger_recovered'] as bool? ?? false,
    );
  }
}

extension DeepStorageRecoverySummaryFields on DeepStorageRecoverySummary {
  int get conversationsRecovered => this is DartDeepStorageRecoverySummary
      ? (this as DartDeepStorageRecoverySummary).conversationsRecovered
      : 0;
  int get messagesRecovered => this is DartDeepStorageRecoverySummary
      ? (this as DartDeepStorageRecoverySummary).messagesRecovered
      : 0;
  int get eventsRecovered => this is DartDeepStorageRecoverySummary
      ? (this as DartDeepStorageRecoverySummary).eventsRecovered
      : 0;
  int get checkpointsRecovered => this is DartDeepStorageRecoverySummary
      ? (this as DartDeepStorageRecoverySummary).checkpointsRecovered
      : 0;
  List<String> get configKeysSalvaged => this is DartDeepStorageRecoverySummary
      ? (this as DartDeepStorageRecoverySummary).configKeysSalvaged
      : const [];
  List<String> get inspectedFiles => this is DartDeepStorageRecoverySummary
      ? (this as DartDeepStorageRecoverySummary).inspectedFiles
      : const [];
  bool get draftTextRecovered => this is DartDeepStorageRecoverySummary
      ? (this as DartDeepStorageRecoverySummary).draftTextRecovered
      : false;
  bool get ledgerRecovered => this is DartDeepStorageRecoverySummary
      ? (this as DartDeepStorageRecoverySummary).ledgerRecovered
      : false;
}

Future<String> _dispatchStateBundleJson(String payload) async {
  try {
    if (RustLib.instance.initialized) {
      final String res = await RustLib.instance.api
          .crateApiStateBundleHandleStateBundleRpcJson(payload: payload);
      if (res.trim().isNotEmpty) {
        return res;
      }
    }
  } on Object {
    // Fall through to native C-FFI state bundle dispatch.
  }
  return DynamicLibraryChatRuntimeService.instance
      .dispatchStateBundleRpc(payload);
}

/// Exports the portable `.flmstate` archive bytes directly over FFI (`crates/flm-ffi/src/api/state_bundle.rs:30`, `L168.A.2`).
Future<Uint8List> exportStateBundleBytes({
  int? trajectoryDays,
  bool includeAttachments = true,
  bool includeBoxVfsWorkspace = true,
  bool includeSecrets = false,
}) async {
  if (kIsWeb && !RustLib.instance.initialized) {
    return WebStateBundleCodec.exportBrowserState(
      trajectoryDays: trajectoryDays,
      includeAttachments: includeAttachments,
      includeBoxVfsWorkspace: includeBoxVfsWorkspace,
      includeSecrets: includeSecrets,
    );
  }
  if (DynamicLibraryChatRuntimeService.instance.hasBoundDomainRpcSymbols) {
    return DynamicLibraryChatRuntimeService.instance.exportStateBundleBytes(
      trajectoryDays: trajectoryDays,
      includeAttachments: includeAttachments,
      includeBoxVfsWorkspace: includeBoxVfsWorkspace,
      includeSecrets: includeSecrets,
    );
  }
  final String payload = jsonEncode(<String, Object?>{
    'op': 'export',
    'options': <String, Object?>{
      'trajectory_days': trajectoryDays,
      'include_attachments': includeAttachments,
      'include_box_vfs_workspace': includeBoxVfsWorkspace,
      'include_secrets': includeSecrets,
    },
  });
  try {
    final String responseJson = await _dispatchStateBundleJson(payload);
    final Map<String, dynamic> decoded =
        jsonDecode(responseJson) as Map<String, dynamic>;
    final List<int> rawBytes =
        (decoded['bytes'] as List<dynamic>? ?? const <dynamic>[])
            .map((Object? b) => (b as num).toInt())
            .toList(growable: false);
    return Uint8List.fromList(rawBytes);
  } on UnsupportedError {
    return WebStateBundleCodec.exportBrowserState(
      trajectoryDays: trajectoryDays,
      includeAttachments: includeAttachments,
      includeBoxVfsWorkspace: includeBoxVfsWorkspace,
      includeSecrets: includeSecrets,
    );
  }
}

/// Snake-case FFI alias for [exportStateBundleBytes] (`L168.A.2`).
Future<Uint8List> export_state_bundle_bytes({
  int? trajectoryDays,
  bool includeAttachments = true,
  bool includeBoxVfsWorkspace = true,
  bool includeSecrets = false,
}) =>
    exportStateBundleBytes(
      trajectoryDays: trajectoryDays,
      includeAttachments: includeAttachments,
      includeBoxVfsWorkspace: includeBoxVfsWorkspace,
      includeSecrets: includeSecrets,
    );

/// Imports a portable `.flmstate` archive (`bytes`) directly over FFI (`crates/flm-ffi/src/api/state_bundle.rs:64`, `L168.A.2`).
Future<StateImportSummary> importStateBundleBytes({
  required List<int> bytes,
  required StateImportPolicy policy,
}) async {
  if (kIsWeb && !RustLib.instance.initialized) {
    return WebStateBundleCodec.importBrowserState(bytes: bytes, policy: policy);
  }
  final bool replaceAll = policy == StateImportPolicy.replaceAll;
  final String responseJson;
  if (DynamicLibraryChatRuntimeService.instance.hasBoundDomainRpcSymbols) {
    responseJson =
        DynamicLibraryChatRuntimeService.instance.importStateBundleBytes(
      bytes: bytes,
      replaceAll: replaceAll,
    );
  } else {
    final String wirePolicy = switch (policy) {
      StateImportPolicy.replaceAll => 'ReplaceAll',
      StateImportPolicy.mergeKeepNewer => 'MergeKeepNewer',
    };
    final String payload = jsonEncode(<String, Object?>{
      'op': 'import',
      'bytes': bytes,
      'policy': wirePolicy,
    });
    try {
      responseJson = await _dispatchStateBundleJson(payload);
    } on UnsupportedError {
      return WebStateBundleCodec.importBrowserState(
        bytes: bytes,
        policy: policy,
      );
    }
  }
  final Map<String, dynamic> decoded =
      jsonDecode(responseJson) as Map<String, dynamic>;
  return StateImportSummary(
    conversationsImported:
        (decoded['conversations_imported'] as num?)?.toInt() ?? 0,
    timersRearmed: (decoded['timers_rearmed'] as num?)?.toInt() ?? 0,
    scriptsRestored: (decoded['scripts_restored'] as num?)?.toInt() ?? 0,
    permissionGrantsLoaded:
        (decoded['permission_grants_loaded'] as num?)?.toInt() ?? 0,
    checkpointsResumed: (decoded['checkpoints_resumed'] as num?)?.toInt() ?? 0,
  );
}

/// Snake-case FFI alias for [importStateBundleBytes] (`L168.A.2`).
Future<StateImportSummary> import_state_bundle_bytes({
  required List<int> bytes,
  required StateImportPolicy policy,
}) =>
    importStateBundleBytes(bytes: bytes, policy: policy);

Future<Uint8List> exportAppStateBundle({
  required StateExportOptions options,
}) async {
  try {
    return await exportStateBundleBytes(
      trajectoryDays: options.trajectoryDays,
      includeAttachments: options.includeAttachments,
      includeBoxVfsWorkspace: options.includeBoxVfsWorkspace,
      includeSecrets: options.includeSecrets,
    );
  } catch (err, stackTrace) {
    debugPrint(
      '[state_bundle] exportAppStateBundle failed: $err\n$stackTrace',
    );
    rethrow;
  }
}

/// Imports a portable `.flmstate` archive (`bytes`) into the running `ChatApp` under `policy`
/// (`ReplaceAll` or `MergeKeepNewer`), automatically falling back to section and binary carving
/// salvage if the archive was truncated or damaged on copy (`L73.F.2`, `L168.A.2`).
Future<StateImportSummary> importAppStateBundle({
  required List<int> bytes,
  required StateImportPolicy policy,
}) async {
  try {
    return await importStateBundleBytes(bytes: bytes, policy: policy);
  } catch (err, stackTrace) {
    debugPrint(
      '[state_bundle] importAppStateBundle failed: $err\n$stackTrace',
    );
    rethrow;
  }
}

/// Scans `store_dir` (and optional `extraFile`) for any quarantined `.corrupt*` files,
/// `.bak*` backups, `trajectories_journal.jsonl`, or damaged `.flmstate` / `agent.toml` files,
/// carving and merging all recoverable trajectories, events, checkpoints, drafts, and configs (`L168.A.2`).
Future<DeepStorageRecoverySummary> recoverAppStorageAndConfigs({
  String? extraFile,
}) async {
  if (kIsWeb && !RustLib.instance.initialized) {
    return WebStateBundleCodec.recoverBrowserStorage();
  }
  try {
    final String? trimmedExtra = extraFile?.trim();
    final String payload = jsonEncode(<String, Object?>{
      'op': 'recover',
      'extra_file': (trimmedExtra != null && trimmedExtra.isNotEmpty)
          ? trimmedExtra
          : null,
    });
    final String responseJson = await _dispatchStateBundleJson(payload);
    final Map<String, dynamic> decoded =
        jsonDecode(responseJson) as Map<String, dynamic>;
    return DeepStorageRecoverySummary.fromJson(decoded);
  } on UnsupportedError {
    return WebStateBundleCodec.recoverBrowserStorage();
  } catch (err, stackTrace) {
    debugPrint(
      '[state_bundle] recoverAppStorageAndConfigs failed: $err\n$stackTrace',
    );
    rethrow;
  }
}
