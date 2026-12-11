// GENERATED CODE - DO NOT MODIFY BY HAND.
// Chat, download-progress, OPFS and capability payloads.
// Source of truth: crates/flm-web/src/protocol.rs
// Regenerate with: python3 scripts/gen_worker_protocol.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';
import 'wire.dart';

/// Single content segment inside a [WorkerChatMessage] matching `flm_agent::ContentPart`.
@immutable
sealed class WorkerContentPart {
  const WorkerContentPart();
  const factory WorkerContentPart.text(String text) = WorkerContentPartText;
  const factory WorkerContentPart.reasoning(String text) =
      WorkerContentPartReasoning;
  Map<String, dynamic> toJson();

  /// Parses the externally tagged `flm_agent::ContentPart` shape (`{"Text": ..}` / `{"Reasoning": ..}`).
  factory WorkerContentPart.fromJson(Object? raw) {
    if (raw is Map) {
      final Map<String, dynamic> map = Map<String, dynamic>.from(raw);
      if (map.containsKey('Text')) {
        return WorkerContentPart.text(
            requireWorkerString(map, 'Text', 'ContentPart::Text'));
      }
      if (map.containsKey('Reasoning')) {
        return WorkerContentPart.reasoning(
            requireWorkerString(map, 'Reasoning', 'ContentPart::Reasoning'));
      }
    }
    throw FormatException('Invalid WorkerContentPart payload: $raw');
  }
}

@immutable
final class WorkerContentPartText extends WorkerContentPart {
  final String text;
  const WorkerContentPartText(this.text);
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{'Text': text};
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerContentPartText && other.text == text);
  @override
  int get hashCode => text.hashCode;
}

@immutable
final class WorkerContentPartReasoning extends WorkerContentPart {
  final String text;
  const WorkerContentPartReasoning(this.text);
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{'Reasoning': text};
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerContentPartReasoning && other.text == text);
  @override
  int get hashCode => text.hashCode;
}

/// Metadata attached to a [WorkerChatMessage] matching `flm_agent::MessageMeta`.
@immutable
class WorkerMessageMeta {
  final int? tokenCount;
  final String? model;
  final int? createdAt;
  final String? stats;
  final String? parent;
  const WorkerMessageMeta({
    this.tokenCount,
    this.model,
    this.createdAt,
    this.stats,
    this.parent,
  });
  Map<String, dynamic> toJson() => <String, dynamic>{
        'token_count': tokenCount,
        'model': model,
        'created_at': createdAt,
        'stats': stats,
        'parent': parent,
      };

  /// Parses `flm_agent::MessageMeta`; every field is `Option` in Rust and stays nullable here.
  factory WorkerMessageMeta.fromJson(Map<String, dynamic> json) {
    return WorkerMessageMeta(
      tokenCount: (json['token_count'] as num?)?.toInt(),
      model: json['model'] as String?,
      createdAt: (json['created_at'] as num?)?.toInt(),
      stats: json['stats'] as String?,
      parent: json['parent'] as String?,
    );
  }
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerMessageMeta &&
          other.tokenCount == tokenCount &&
          other.model == model &&
          other.createdAt == createdAt &&
          other.stats == stats &&
          other.parent == parent);
  @override
  int get hashCode => Object.hash(tokenCount, model, createdAt, stats, parent);
}

/// Structured conversation message matching `flm_agent::Message`.
@immutable
class WorkerChatMessage {
  final String id;
  final WorkerChatRole role;
  final List<WorkerContentPart> content;
  final WorkerMessageMeta meta;
  const WorkerChatMessage({
    required this.id,
    required this.role,
    required this.content,
    this.meta = const WorkerMessageMeta(),
  });
  factory WorkerChatMessage.text({
    required String id,
    required WorkerChatRole role,
    required String text,
    WorkerMessageMeta meta = const WorkerMessageMeta(),
  }) {
    return WorkerChatMessage(
      id: id,
      role: role,
      content: <WorkerContentPart>[WorkerContentPart.text(text)],
      meta: meta,
    );
  }
  Map<String, dynamic> toJson() => <String, dynamic>{
        'id': id,
        'role': role.wireName,
        'content': content.map((WorkerContentPart p) => p.toJson()).toList(),
        'meta': meta.toJson(),
      };
  factory WorkerChatMessage.fromJson(Map<String, dynamic> json) {
    const String variant = 'Message';
    final String id = requireWorkerString(json, 'id', variant);
    final WorkerChatRole role =
        WorkerChatRole.fromWireName(requireWorkerString(json, 'role', variant));
    final Object? rawContent = json['content'];
    if (rawContent is! List) {
      throw FormatException('$variant is missing list field "content": $json');
    }
    final List<WorkerContentPart> parts = rawContent
        .map((Object? item) => WorkerContentPart.fromJson(item))
        .toList(growable: false);
    final Object? rawMeta = json['meta'];
    if (rawMeta is! Map) {
      throw FormatException('$variant is missing object field "meta": $json');
    }
    return WorkerChatMessage(
      id: id,
      role: role,
      content: parts,
      meta: WorkerMessageMeta.fromJson(Map<String, dynamic>.from(rawMeta)),
    );
  }
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerChatMessage &&
          other.id == id &&
          other.role == role &&
          listEquals(other.content, content) &&
          other.meta == meta);
  @override
  int get hashCode => Object.hash(id, role, Object.hashAll(content), meta);
}

/// Structured tool call item matching `flm_web::WorkerToolCallItem`.
@immutable
class WorkerToolCallItem {
  final String id;
  final String name;
  final String argumentsJson;
  const WorkerToolCallItem({
    required this.id,
    required this.name,
    required this.argumentsJson,
  });
  Map<String, dynamic> toJson() => <String, dynamic>{
        'id': id,
        'name': name,
        'arguments_json': argumentsJson,
      };
  factory WorkerToolCallItem.fromJson(Object? raw) {
    if (raw is Map) {
      const String variant = 'WorkerToolCallItem';
      final Map<String, dynamic> map = Map<String, dynamic>.from(raw);
      return WorkerToolCallItem(
        id: requireWorkerString(map, 'id', variant),
        name: requireWorkerString(map, 'name', variant),
        argumentsJson: requireWorkerString(map, 'arguments_json', variant),
      );
    }
    throw FormatException('Invalid WorkerToolCallItem payload: $raw');
  }
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerToolCallItem &&
          other.id == id &&
          other.name == name &&
          other.argumentsJson == argumentsJson);
  @override
  int get hashCode => Object.hash(id, name, argumentsJson);
}

/// Summary of a verified HuggingFace model cached in browser OPFS (`flm_web::OpfsCachedModelEntry`).
@immutable
class WorkerOpfsCachedModelEntry {
  final String repoId;
  final int totalBytes;
  final int verifiedFiles;
  const WorkerOpfsCachedModelEntry({
    required this.repoId,
    required this.totalBytes,
    required this.verifiedFiles,
  });
  Map<String, dynamic> toJson() => <String, dynamic>{
        'repo_id': repoId,
        'total_bytes': totalBytes,
        'verified_files': verifiedFiles,
      };
  factory WorkerOpfsCachedModelEntry.fromJson(Object? raw) {
    if (raw is Map) {
      const String variant = 'OpfsCachedModelEntry';
      final Map<String, dynamic> map = Map<String, dynamic>.from(raw);
      return WorkerOpfsCachedModelEntry(
        repoId: requireWorkerString(map, 'repo_id', variant).trim(),
        totalBytes: requireWorkerInt(map, 'total_bytes', variant),
        verifiedFiles: requireWorkerInt(map, 'verified_files', variant),
      );
    }
    throw FormatException('Invalid WorkerOpfsCachedModelEntry payload: $raw');
  }
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerOpfsCachedModelEntry &&
          other.repoId == repoId &&
          other.totalBytes == totalBytes &&
          other.verifiedFiles == verifiedFiles);
  @override
  int get hashCode => Object.hash(repoId, totalBytes, verifiedFiles);
}

/// Granular download progress payload matching `flm_web::DownloadProgress`.
@immutable
sealed class WorkerDownloadProgressPayload {
  const WorkerDownloadProgressPayload();
  const factory WorkerDownloadProgressPayload.downloading({
    required int doneBytes,
    required int totalBytes,
    required double bytesPerS,
    int? etaSecs,
  }) = WorkerDownloadProgressDownloading;
  const factory WorkerDownloadProgressPayload.verifying({
    required int bytesDone,
    required int bytesTotal,
  }) = WorkerDownloadProgressVerifying;
  const factory WorkerDownloadProgressPayload.ready({
    required String path,
    required int bytesOnDisk,
  }) = WorkerDownloadProgressReady;
  const factory WorkerDownloadProgressPayload.failed({
    required String error,
  }) = WorkerDownloadProgressFailed;
  Map<String, dynamic> toJson();
  factory WorkerDownloadProgressPayload.fromJson(Map<String, dynamic> json) {
    if (json.containsKey('Downloading') && json['Downloading'] is Map) {
      const String variant = 'WorkerDownloadProgressPayload.Downloading';
      final Map<String, dynamic> inner =
          Map<String, dynamic>.from(json['Downloading'] as Map);
      return WorkerDownloadProgressPayload.downloading(
        doneBytes: requireWorkerInt(inner, 'done_bytes', variant),
        totalBytes: requireWorkerInt(inner, 'total_bytes', variant),
        bytesPerS: requireWorkerDouble(inner, 'bytes_per_s', variant),
        etaSecs: (inner['eta_secs'] as num?)?.toInt(),
      );
    }
    if (json.containsKey('Verifying') && json['Verifying'] is Map) {
      const String variant = 'WorkerDownloadProgressPayload.Verifying';
      final Map<String, dynamic> inner =
          Map<String, dynamic>.from(json['Verifying'] as Map);
      return WorkerDownloadProgressPayload.verifying(
        bytesDone: requireWorkerInt(inner, 'bytes_done', variant),
        bytesTotal: requireWorkerInt(inner, 'bytes_total', variant),
      );
    }
    if (json.containsKey('Ready') && json['Ready'] is Map) {
      const String variant = 'WorkerDownloadProgressPayload.Ready';
      final Map<String, dynamic> inner =
          Map<String, dynamic>.from(json['Ready'] as Map);
      return WorkerDownloadProgressPayload.ready(
        path: requireWorkerString(inner, 'path', variant),
        bytesOnDisk: requireWorkerInt(inner, 'bytes_on_disk', variant),
      );
    }
    if (json.containsKey('Failed') && json['Failed'] is Map) {
      const String variant = 'WorkerDownloadProgressPayload.Failed';
      final Map<String, dynamic> inner =
          Map<String, dynamic>.from(json['Failed'] as Map);
      return WorkerDownloadProgressPayload.failed(
        error: requireWorkerString(inner, 'error', variant),
      );
    }
    throw FormatException(
      'Invalid WorkerDownloadProgressPayload: expected one of Downloading/Verifying/Ready/Failed, got $json',
    );
  }
}

@immutable
final class WorkerDownloadProgressDownloading
    extends WorkerDownloadProgressPayload {
  final int doneBytes;
  final int totalBytes;
  final double bytesPerS;
  final int? etaSecs;
  const WorkerDownloadProgressDownloading({
    required this.doneBytes,
    required this.totalBytes,
    required this.bytesPerS,
    this.etaSecs,
  });
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'Downloading': <String, dynamic>{
          'done_bytes': doneBytes,
          'total_bytes': totalBytes,
          'bytes_per_s': bytesPerS,
          'eta_secs': etaSecs,
        },
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerDownloadProgressDownloading &&
          other.doneBytes == doneBytes &&
          other.totalBytes == totalBytes &&
          other.bytesPerS == bytesPerS &&
          other.etaSecs == etaSecs);
  @override
  int get hashCode => Object.hash(doneBytes, totalBytes, bytesPerS, etaSecs);
}

@immutable
final class WorkerDownloadProgressVerifying
    extends WorkerDownloadProgressPayload {
  final int bytesDone;
  final int bytesTotal;
  const WorkerDownloadProgressVerifying({
    required this.bytesDone,
    required this.bytesTotal,
  });
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'Verifying': <String, dynamic>{
          'bytes_done': bytesDone,
          'bytes_total': bytesTotal,
        },
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerDownloadProgressVerifying &&
          other.bytesDone == bytesDone &&
          other.bytesTotal == bytesTotal);
  @override
  int get hashCode => Object.hash(bytesDone, bytesTotal);
}

@immutable
final class WorkerDownloadProgressReady extends WorkerDownloadProgressPayload {
  final String path;
  final int bytesOnDisk;
  const WorkerDownloadProgressReady({
    required this.path,
    required this.bytesOnDisk,
  });
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'Ready': <String, dynamic>{
          'path': path,
          'bytes_on_disk': bytesOnDisk,
        },
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerDownloadProgressReady &&
          other.path == path &&
          other.bytesOnDisk == bytesOnDisk);
  @override
  int get hashCode => Object.hash(path, bytesOnDisk);
}

@immutable
final class WorkerDownloadProgressFailed extends WorkerDownloadProgressPayload {
  final String error;
  const WorkerDownloadProgressFailed({required this.error});
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        'Failed': <String, dynamic>{
          'error': error,
        },
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerDownloadProgressFailed && other.error == error);
  @override
  int get hashCode => error.hashCode;
}

/// Capability probe status matching `flm_web::WebGpuCapabilityStatus`.
///
/// Wire shape is the serde internally tagged form `{"status": "<name>", ..fields}`;
/// the `status` names are pinned by `crates/flm-web/tests/test_probe_status_wire.rs`.
@immutable
sealed class WorkerCapabilityProbeStatus {
  const WorkerCapabilityProbeStatus();

  /// Key carrying the variant name.
  static const String statusKey = 'status';

  /// Wire name of [WorkerCapabilitySupported].
  static const String supportedWireName = 'supported';

  /// Wire name of [WorkerCapabilityMissingWebGpu] (`WebGpuCapabilityStatus::as_str`).
  static const String missingWebGpuWireName = 'missing_webgpu';

  /// Wire name of [WorkerCapabilityInsufficientLimits].
  static const String insufficientLimitsWireName = 'insufficient_limits';

  /// Wire name of [WorkerCapabilityQuotaRefused].
  static const String quotaRefusedWireName = 'quota_refused';

  /// Wire name of [WorkerCapabilityPersistenceRefused].
  static const String persistenceRefusedWireName = 'persistence_refused';

  /// Wire name of [WorkerCapabilityModelMissing].
  static const String modelMissingWireName = 'model_missing';
  const factory WorkerCapabilityProbeStatus.supported() =
      WorkerCapabilitySupported;
  const factory WorkerCapabilityProbeStatus.missingWebGpu() =
      WorkerCapabilityMissingWebGpu;
  const factory WorkerCapabilityProbeStatus.insufficientLimits({
    required String reason,
  }) = WorkerCapabilityInsufficientLimits;
  const factory WorkerCapabilityProbeStatus.quotaRefused({
    required int requiredBytes,
    required int availableBytes,
  }) = WorkerCapabilityQuotaRefused;
  const factory WorkerCapabilityProbeStatus.persistenceRefused() =
      WorkerCapabilityPersistenceRefused;
  const factory WorkerCapabilityProbeStatus.modelMissing({
    required String modelName,
  }) = WorkerCapabilityModelMissing;

  /// Wire name carried under [statusKey].
  String get wireName;
  Map<String, dynamic> toJsonFields();

  /// Parses the flat `status`-keyed form; anything else is a [FormatException].
  factory WorkerCapabilityProbeStatus.fromJson(Map<String, dynamic> json) {
    const String variant = 'WebGpuCapabilityStatus';
    final String rawStatus =
        requireWorkerString(json, statusKey, variant).trim();
    return switch (rawStatus) {
      supportedWireName => const WorkerCapabilityProbeStatus.supported(),
      missingWebGpuWireName =>
        const WorkerCapabilityProbeStatus.missingWebGpu(),
      persistenceRefusedWireName =>
        const WorkerCapabilityProbeStatus.persistenceRefused(),
      insufficientLimitsWireName =>
        WorkerCapabilityProbeStatus.insufficientLimits(
          reason: requireWorkerString(json, 'reason', variant),
        ),
      quotaRefusedWireName => WorkerCapabilityProbeStatus.quotaRefused(
          requiredBytes: requireWorkerInt(json, 'required_bytes', variant),
          availableBytes: requireWorkerInt(json, 'available_bytes', variant),
        ),
      modelMissingWireName => WorkerCapabilityProbeStatus.modelMissing(
          modelName: requireWorkerString(json, 'model_name', variant),
        ),
      _ => throw FormatException('Unknown $variant "$rawStatus": $json'),
    };
  }
}

@immutable
final class WorkerCapabilitySupported extends WorkerCapabilityProbeStatus {
  const WorkerCapabilitySupported();
  @override
  String get wireName => WorkerCapabilityProbeStatus.supportedWireName;
  @override
  Map<String, dynamic> toJsonFields() =>
      <String, dynamic>{WorkerCapabilityProbeStatus.statusKey: wireName};
  @override
  bool operator ==(Object other) =>
      identical(this, other) || other is WorkerCapabilitySupported;
  @override
  int get hashCode => 1;
}

@immutable
final class WorkerCapabilityMissingWebGpu extends WorkerCapabilityProbeStatus {
  const WorkerCapabilityMissingWebGpu();
  @override
  String get wireName => WorkerCapabilityProbeStatus.missingWebGpuWireName;
  @override
  Map<String, dynamic> toJsonFields() =>
      <String, dynamic>{WorkerCapabilityProbeStatus.statusKey: wireName};
  @override
  bool operator ==(Object other) =>
      identical(this, other) || other is WorkerCapabilityMissingWebGpu;
  @override
  int get hashCode => 2;
}

@immutable
final class WorkerCapabilityInsufficientLimits
    extends WorkerCapabilityProbeStatus {
  final String reason;
  const WorkerCapabilityInsufficientLimits({required this.reason});
  @override
  String get wireName => WorkerCapabilityProbeStatus.insufficientLimitsWireName;
  @override
  Map<String, dynamic> toJsonFields() => <String, dynamic>{
        WorkerCapabilityProbeStatus.statusKey: wireName,
        'reason': reason,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerCapabilityInsufficientLimits && other.reason == reason);
  @override
  int get hashCode => reason.hashCode;
}

@immutable
final class WorkerCapabilityQuotaRefused extends WorkerCapabilityProbeStatus {
  final int requiredBytes;
  final int availableBytes;
  const WorkerCapabilityQuotaRefused({
    required this.requiredBytes,
    required this.availableBytes,
  });
  @override
  String get wireName => WorkerCapabilityProbeStatus.quotaRefusedWireName;
  @override
  Map<String, dynamic> toJsonFields() => <String, dynamic>{
        WorkerCapabilityProbeStatus.statusKey: wireName,
        'required_bytes': requiredBytes,
        'available_bytes': availableBytes,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerCapabilityQuotaRefused &&
          other.requiredBytes == requiredBytes &&
          other.availableBytes == availableBytes);
  @override
  int get hashCode => Object.hash(requiredBytes, availableBytes);
}

@immutable
final class WorkerCapabilityPersistenceRefused
    extends WorkerCapabilityProbeStatus {
  const WorkerCapabilityPersistenceRefused();
  @override
  String get wireName => WorkerCapabilityProbeStatus.persistenceRefusedWireName;
  @override
  Map<String, dynamic> toJsonFields() =>
      <String, dynamic>{WorkerCapabilityProbeStatus.statusKey: wireName};
  @override
  bool operator ==(Object other) =>
      identical(this, other) || other is WorkerCapabilityPersistenceRefused;
  @override
  int get hashCode => 5;
}

@immutable
final class WorkerCapabilityModelMissing extends WorkerCapabilityProbeStatus {
  final String modelName;
  const WorkerCapabilityModelMissing({required this.modelName});
  @override
  String get wireName => WorkerCapabilityProbeStatus.modelMissingWireName;
  @override
  Map<String, dynamic> toJsonFields() => <String, dynamic>{
        WorkerCapabilityProbeStatus.statusKey: wireName,
        'model_name': modelName,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerCapabilityModelMissing && other.modelName == modelName);
  @override
  int get hashCode => modelName.hashCode;
}
