// GENERATED CODE - DO NOT MODIFY BY HAND.
// WorkerResponse messages.
// Source of truth: crates/flm-web/src/protocol.rs
// Regenerate with: python3 scripts/gen_worker_protocol.py
// Checked in CI by: python3 scripts/check_generated.py
import 'dart:convert';
import 'package:collection/collection.dart';
import 'package:flutter/foundation.dart';
import 'payloads.dart';
import 'wire.dart';

/// Sealed Dart protocol representation of `flm_web::WorkerResponse` (`L67.6.1`).
@immutable
sealed class WorkerResponseMessage {
  const WorkerResponseMessage();
  const factory WorkerResponseMessage.initResult({
    required bool success,
    String? error,
  }) = WorkerResponseInitResult;
  const factory WorkerResponseMessage.tokenChunk({
    required int requestId,
    required String text,
    required bool isReasoning,
  }) = WorkerResponseTokenChunk;
  const factory WorkerResponseMessage.toolCalls({
    required int requestId,
    required List<WorkerToolCallItem> calls,
  }) = WorkerResponseToolCalls;
  const factory WorkerResponseMessage.finish({
    required int requestId,
    required String reason,
  }) = WorkerResponseFinish;
  const factory WorkerResponseMessage.error({
    required int requestId,
    required String error,
  }) = WorkerResponseError;
  const factory WorkerResponseMessage.probeResult(
    WorkerCapabilityProbeStatus status,
  ) = WorkerResponseProbeResult;
  const factory WorkerResponseMessage.downloadProgress({
    required int requestId,
    required String repoId,
    required WorkerDownloadProgressPayload progress,
  }) = WorkerResponseDownloadProgress;
  const factory WorkerResponseMessage.cachedModelsList({
    required int requestId,
    required List<WorkerOpfsCachedModelEntry> models,
  }) = WorkerResponseCachedModelsList;
  const factory WorkerResponseMessage.modelDeleted({
    required int requestId,
    required String repoId,
  }) = WorkerResponseModelDeleted;
  const factory WorkerResponseMessage.markdownDocument({
    required int requestId,
    required Map<String, dynamic> documentJson,
  }) = WorkerResponseMarkdownDocument;
  const factory WorkerResponseMessage.highlightedCode({
    required int requestId,
    required List<Map<String, dynamic>> linesJson,
  }) = WorkerResponseHighlightedCode;
  WorkerResponseWireType get wireType;
  int? get requestId;
  Map<String, dynamic> toJson();
  String toJsonString() => jsonEncode(toJson());
  factory WorkerResponseMessage.fromJsonString(String raw) {
    final Object? decoded = jsonDecode(raw);
    if (decoded is! Map) {
      throw FormatException('Expected JSON object for WorkerResponseMessage');
    }
    return WorkerResponseMessage.fromJson(Map<String, dynamic>.from(decoded));
  }
  factory WorkerResponseMessage.fromJson(Map<String, dynamic> json) {
    final Object? rawTag = json[kWorkerProtocolTypeKey];
    if (rawTag is! String) {
      throw const FormatException(
          'Missing "type" string in WorkerResponse JSON');
    }
    final WorkerResponseWireType kind =
        WorkerResponseWireType.fromWireName(rawTag);
    final String variant = 'WorkerResponse::${kind.wireName}';
    return switch (kind) {
      WorkerResponseWireType.initResult => WorkerResponseInitResult(
          success: requireWorkerBool(json, 'success', variant),
          error: json['error'] as String?,
        ),
      WorkerResponseWireType.tokenChunk => WorkerResponseTokenChunk(
          requestId: requireWorkerInt(json, 'request_id', variant),
          text: requireWorkerString(json, 'text', variant),
          isReasoning: requireWorkerBool(json, 'is_reasoning', variant),
        ),
      WorkerResponseWireType.toolCalls => WorkerResponseToolCalls(
          requestId: requireWorkerInt(json, 'request_id', variant),
          calls: requireWorkerList(json, 'calls', variant)
              .map((Object? item) => WorkerToolCallItem.fromJson(item))
              .toList(growable: false),
        ),
      WorkerResponseWireType.finish => WorkerResponseFinish(
          requestId: requireWorkerInt(json, 'request_id', variant),
          reason: requireWorkerString(json, 'reason', variant),
        ),
      WorkerResponseWireType.error => WorkerResponseError(
          requestId: requireWorkerInt(json, 'request_id', variant),
          error: requireWorkerString(json, 'error', variant),
        ),
      WorkerResponseWireType.probeResult => WorkerResponseProbeResult(
          WorkerCapabilityProbeStatus.fromJson(json),
        ),
      WorkerResponseWireType.downloadProgress => WorkerResponseDownloadProgress(
          requestId: requireWorkerInt(json, 'request_id', variant),
          repoId: requireWorkerString(json, 'repo_id', variant),
          progress: WorkerDownloadProgressPayload.fromJson(
            requireWorkerMap(json, 'progress', variant),
          ),
        ),
      WorkerResponseWireType.cachedModelsList => WorkerResponseCachedModelsList(
          requestId: requireWorkerInt(json, 'request_id', variant),
          models: requireWorkerList(json, 'models', variant)
              .map(
                (Object? entry) => WorkerOpfsCachedModelEntry.fromJson(entry),
              )
              .toList(growable: false),
        ),
      WorkerResponseWireType.modelDeleted => WorkerResponseModelDeleted(
          requestId: requireWorkerInt(json, 'request_id', variant),
          repoId: requireWorkerString(json, 'repo_id', variant),
        ),
      WorkerResponseWireType.markdownDocument => WorkerResponseMarkdownDocument(
          requestId: requireWorkerInt(json, 'request_id', variant),
          documentJson: requireWorkerMap(json, 'document', variant),
        ),
      WorkerResponseWireType.highlightedCode => WorkerResponseHighlightedCode(
          requestId: requireWorkerInt(json, 'request_id', variant),
          linesJson: requireWorkerObjectList(json, 'lines', variant),
        ),
    };
  }
}

@immutable
final class WorkerResponseInitResult extends WorkerResponseMessage {
  final bool success;
  final String? error;
  const WorkerResponseInitResult({
    required this.success,
    this.error,
  });
  @override
  WorkerResponseWireType get wireType => WorkerResponseWireType.initResult;
  @override
  int? get requestId => null;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'success': success,
        'error': error,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseInitResult &&
          other.success == success &&
          other.error == error);
  @override
  int get hashCode => Object.hash(wireType, success, error);
}

@immutable
final class WorkerResponseTokenChunk extends WorkerResponseMessage {
  @override
  final int requestId;
  final String text;
  final bool isReasoning;
  const WorkerResponseTokenChunk({
    required this.requestId,
    required this.text,
    required this.isReasoning,
  });
  @override
  WorkerResponseWireType get wireType => WorkerResponseWireType.tokenChunk;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'text': text,
        'is_reasoning': isReasoning,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseTokenChunk &&
          other.requestId == requestId &&
          other.text == text &&
          other.isReasoning == isReasoning);
  @override
  int get hashCode => Object.hash(wireType, requestId, text, isReasoning);
}

@immutable
final class WorkerResponseToolCalls extends WorkerResponseMessage {
  @override
  final int requestId;
  final List<WorkerToolCallItem> calls;
  const WorkerResponseToolCalls({
    required this.requestId,
    required this.calls,
  });
  @override
  WorkerResponseWireType get wireType => WorkerResponseWireType.toolCalls;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'calls': calls.map((WorkerToolCallItem c) => c.toJson()).toList(),
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseToolCalls &&
          other.requestId == requestId &&
          listEquals(other.calls, calls));
  @override
  int get hashCode => Object.hash(wireType, requestId, Object.hashAll(calls));
}

@immutable
final class WorkerResponseFinish extends WorkerResponseMessage {
  @override
  final int requestId;
  final String reason;
  const WorkerResponseFinish({
    required this.requestId,
    required this.reason,
  });
  @override
  WorkerResponseWireType get wireType => WorkerResponseWireType.finish;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'reason': reason,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseFinish &&
          other.requestId == requestId &&
          other.reason == reason);
  @override
  int get hashCode => Object.hash(wireType, requestId, reason);
}

@immutable
final class WorkerResponseError extends WorkerResponseMessage {
  @override
  final int requestId;
  final String error;
  const WorkerResponseError({
    required this.requestId,
    required this.error,
  });
  @override
  WorkerResponseWireType get wireType => WorkerResponseWireType.error;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'error': error,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseError &&
          other.requestId == requestId &&
          other.error == error);
  @override
  int get hashCode => Object.hash(wireType, requestId, error);
}

@immutable
final class WorkerResponseProbeResult extends WorkerResponseMessage {
  final WorkerCapabilityProbeStatus status;
  const WorkerResponseProbeResult(this.status);
  @override
  WorkerResponseWireType get wireType => WorkerResponseWireType.probeResult;
  @override
  int? get requestId => null;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        ...status.toJsonFields(),
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseProbeResult && other.status == status);
  @override
  int get hashCode => Object.hash(wireType, status);
}

@immutable
final class WorkerResponseDownloadProgress extends WorkerResponseMessage {
  @override
  final int requestId;
  final String repoId;
  final WorkerDownloadProgressPayload progress;
  const WorkerResponseDownloadProgress({
    required this.requestId,
    required this.repoId,
    required this.progress,
  });
  @override
  WorkerResponseWireType get wireType =>
      WorkerResponseWireType.downloadProgress;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'repo_id': repoId,
        'progress': progress.toJson(),
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseDownloadProgress &&
          other.requestId == requestId &&
          other.repoId == repoId &&
          other.progress == progress);
  @override
  int get hashCode => Object.hash(wireType, requestId, repoId, progress);
}

@immutable
final class WorkerResponseCachedModelsList extends WorkerResponseMessage {
  @override
  final int requestId;
  final List<WorkerOpfsCachedModelEntry> models;
  const WorkerResponseCachedModelsList({
    required this.requestId,
    required this.models,
  });
  @override
  WorkerResponseWireType get wireType =>
      WorkerResponseWireType.cachedModelsList;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'models':
            models.map((WorkerOpfsCachedModelEntry m) => m.toJson()).toList(),
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseCachedModelsList &&
          other.requestId == requestId &&
          listEquals(other.models, models));
  @override
  int get hashCode => Object.hash(wireType, requestId, Object.hashAll(models));
}

@immutable
final class WorkerResponseModelDeleted extends WorkerResponseMessage {
  @override
  final int requestId;
  final String repoId;
  const WorkerResponseModelDeleted({
    required this.requestId,
    required this.repoId,
  });
  @override
  WorkerResponseWireType get wireType => WorkerResponseWireType.modelDeleted;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'repo_id': repoId,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseModelDeleted &&
          other.requestId == requestId &&
          other.repoId == repoId);
  @override
  int get hashCode => Object.hash(wireType, requestId, repoId);
}

/// `WorkerResponse::MarkdownDocument` (`L84.C.4`).
///
/// [documentJson] is the serde wire form of `flm_markdown::MdDocument`; decode it with
/// `FlmMdDocument.fromJson` (`app/lib/src/core/markdown/flm_markdown_ast.dart`) for typed access.
@immutable
final class WorkerResponseMarkdownDocument extends WorkerResponseMessage {
  @override
  final int requestId;
  final Map<String, dynamic> documentJson;
  const WorkerResponseMarkdownDocument({
    required this.requestId,
    required this.documentJson,
  });
  @override
  WorkerResponseWireType get wireType =>
      WorkerResponseWireType.markdownDocument;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'document': documentJson,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseMarkdownDocument &&
          other.requestId == requestId &&
          const DeepCollectionEquality()
              .equals(other.documentJson, documentJson));
  @override
  int get hashCode => Object.hash(
      wireType, requestId, const DeepCollectionEquality().hash(documentJson));
}

/// `WorkerResponse::HighlightedCode` (`L84.C.4`).
///
/// [linesJson] is the serde wire form of `Vec<flm_markdown::HighlightedLine>`; decode each entry
/// with `FlmHighlightedLine.fromJson` for typed access.
@immutable
final class WorkerResponseHighlightedCode extends WorkerResponseMessage {
  @override
  final int requestId;
  final List<Map<String, dynamic>> linesJson;
  const WorkerResponseHighlightedCode({
    required this.requestId,
    required this.linesJson,
  });
  @override
  WorkerResponseWireType get wireType => WorkerResponseWireType.highlightedCode;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'lines': linesJson,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerResponseHighlightedCode &&
          other.requestId == requestId &&
          const DeepCollectionEquality().equals(other.linesJson, linesJson));
  @override
  int get hashCode => Object.hash(
      wireType, requestId, const DeepCollectionEquality().hash(linesJson));
}
