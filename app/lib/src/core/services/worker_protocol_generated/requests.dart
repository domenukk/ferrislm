// GENERATED CODE - DO NOT MODIFY BY HAND.
// WorkerRequest messages.
// Source of truth: crates/flm-web/src/protocol.rs
// Regenerate with: python3 scripts/gen_worker_protocol.py
// Checked in CI by: python3 scripts/check_generated.py
import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'payloads.dart';
import 'wire.dart';

/// Sealed Dart protocol representation of `flm_web::WorkerRequest` (`L67.6.1`).
@immutable
sealed class WorkerRequestMessage {
  const WorkerRequestMessage();
  const factory WorkerRequestMessage.initialize({
    required String modelName,
    int? maxContextLength,
  }) = WorkerRequestInitialize;
  const factory WorkerRequestMessage.generate({
    required int requestId,
    required List<WorkerChatMessage> messages,
    required double temperature,
    required double topP,
    int? topK,
    int? maxTokens,
    int? seed,
    String? sessionId,
    bool? enableThinking,
    int? reasoningBudget,
    bool? clientHandlesToolCalls,
  }) = WorkerRequestGenerate;
  const factory WorkerRequestMessage.abort({
    required int requestId,
  }) = WorkerRequestAbort;
  const factory WorkerRequestMessage.probe() = WorkerRequestProbe;
  const factory WorkerRequestMessage.downloadHfModel({
    required int requestId,
    required String repoId,
    String? revision,
    String? hfToken,
    String? baseUrl,
  }) = WorkerRequestDownloadHfModel;
  const factory WorkerRequestMessage.listCachedOpfsModels({
    required int requestId,
  }) = WorkerRequestListCachedOpfsModels;
  const factory WorkerRequestMessage.deleteOpfsModel({
    required int requestId,
    required String repoId,
  }) = WorkerRequestDeleteOpfsModel;
  const factory WorkerRequestMessage.renderMarkdown({
    required int requestId,
    required String text,
  }) = WorkerRequestRenderMarkdown;
  const factory WorkerRequestMessage.renderHighlightedCode({
    required int requestId,
    required String language,
    required String code,
  }) = WorkerRequestRenderHighlightedCode;
  WorkerRequestWireType get wireType;
  Map<String, dynamic> toJson();
  String toJsonString() => jsonEncode(toJson());
  factory WorkerRequestMessage.fromJsonString(String raw) {
    final Object? decoded = jsonDecode(raw);
    if (decoded is! Map) {
      throw FormatException('Expected JSON object for WorkerRequestMessage');
    }
    return WorkerRequestMessage.fromJson(Map<String, dynamic>.from(decoded));
  }
  factory WorkerRequestMessage.fromJson(Map<String, dynamic> json) {
    final Object? rawTag = json[kWorkerProtocolTypeKey];
    if (rawTag is! String) {
      throw const FormatException(
          'Missing "type" string in WorkerRequest JSON');
    }
    final WorkerRequestWireType kind =
        WorkerRequestWireType.fromWireName(rawTag);
    final String variant = 'WorkerRequest::${kind.wireName}';
    return switch (kind) {
      WorkerRequestWireType.initialize => WorkerRequestInitialize(
          modelName: requireWorkerString(json, 'model_name', variant),
          maxContextLength: (json['max_context_length'] as num?)?.toInt(),
        ),
      WorkerRequestWireType.generate => WorkerRequestGenerate(
          requestId: requireWorkerInt(json, 'request_id', variant),
          messages: requireWorkerList(json, 'messages', variant)
              .map(
                (Object? item) => WorkerChatMessage.fromJson(
                  Map<String, dynamic>.from(item as Map),
                ),
              )
              .toList(growable: false),
          temperature: requireWorkerDouble(json, 'temperature', variant),
          topP: requireWorkerDouble(json, 'top_p', variant),
          topK: (json[kWorkerProtocolTopKKey] as num?)?.toInt(),
          maxTokens: (json['max_tokens'] as num?)?.toInt(),
          seed: (json[kWorkerProtocolSeedKey] as num?)?.toInt(),
          sessionId: json[kWorkerProtocolSessionIdKey] as String?,
          enableThinking: json[kWorkerProtocolEnableThinkingKey] as bool?,
          reasoningBudget:
              (json[kWorkerProtocolReasoningBudgetKey] as num?)?.toInt(),
          clientHandlesToolCalls:
              json[kWorkerProtocolClientHandlesToolCallsKey] as bool?,
        ),
      WorkerRequestWireType.abort => WorkerRequestAbort(
          requestId: requireWorkerInt(json, 'request_id', variant),
        ),
      WorkerRequestWireType.probe => const WorkerRequestProbe(),
      WorkerRequestWireType.downloadHfModel => WorkerRequestDownloadHfModel(
          requestId: requireWorkerInt(json, 'request_id', variant),
          repoId: requireWorkerString(json, 'repo_id', variant),
          revision: json['revision'] as String?,
          hfToken: json['hf_token'] as String?,
          baseUrl: json['base_url'] as String?,
        ),
      WorkerRequestWireType.listCachedOpfsModels =>
        WorkerRequestListCachedOpfsModels(
          requestId: requireWorkerInt(json, 'request_id', variant),
        ),
      WorkerRequestWireType.deleteOpfsModel => WorkerRequestDeleteOpfsModel(
          requestId: requireWorkerInt(json, 'request_id', variant),
          repoId: requireWorkerString(json, 'repo_id', variant),
        ),
      WorkerRequestWireType.renderMarkdown => WorkerRequestRenderMarkdown(
          requestId: requireWorkerInt(json, 'request_id', variant),
          text: requireWorkerString(json, 'text', variant),
        ),
      WorkerRequestWireType.renderHighlightedCode =>
        WorkerRequestRenderHighlightedCode(
          requestId: requireWorkerInt(json, 'request_id', variant),
          language: requireWorkerString(json, 'language', variant),
          code: requireWorkerString(json, 'code', variant),
        ),
    };
  }
}

@immutable
final class WorkerRequestInitialize extends WorkerRequestMessage {
  final String modelName;
  final int? maxContextLength;
  const WorkerRequestInitialize({
    required this.modelName,
    this.maxContextLength,
  });
  @override
  WorkerRequestWireType get wireType => WorkerRequestWireType.initialize;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'model_name': modelName,
        'max_context_length': maxContextLength,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerRequestInitialize &&
          other.modelName == modelName &&
          other.maxContextLength == maxContextLength);
  @override
  int get hashCode => Object.hash(wireType, modelName, maxContextLength);
}

@immutable
final class WorkerRequestGenerate extends WorkerRequestMessage {
  final int requestId;
  final List<WorkerChatMessage> messages;
  final double temperature;
  final double topP;
  final int? topK;
  final int? maxTokens;
  final int? seed;
  final String? sessionId;
  final bool? enableThinking;
  final int? reasoningBudget;
  final bool? clientHandlesToolCalls;
  const WorkerRequestGenerate({
    required this.requestId,
    required this.messages,
    required this.temperature,
    required this.topP,
    this.topK,
    this.maxTokens,
    this.seed,
    this.sessionId,
    this.enableThinking,
    this.reasoningBudget,
    this.clientHandlesToolCalls,
  });
  @override
  WorkerRequestWireType get wireType => WorkerRequestWireType.generate;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'messages': messages.map((WorkerChatMessage m) => m.toJson()).toList(),
        'temperature': temperature,
        'top_p': topP,
        if (topK != null) kWorkerProtocolTopKKey: topK,
        'max_tokens': maxTokens,
        if (seed != null) kWorkerProtocolSeedKey: seed,
        if (sessionId != null) kWorkerProtocolSessionIdKey: sessionId,
        if (enableThinking != null)
          kWorkerProtocolEnableThinkingKey: enableThinking,
        if (reasoningBudget != null)
          kWorkerProtocolReasoningBudgetKey: reasoningBudget,
        if (clientHandlesToolCalls == true)
          kWorkerProtocolClientHandlesToolCallsKey: true,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerRequestGenerate &&
          other.requestId == requestId &&
          listEquals(other.messages, messages) &&
          (other.temperature - temperature).abs() < 1e-6 &&
          (other.topP - topP).abs() < 1e-6 &&
          other.topK == topK &&
          other.maxTokens == maxTokens &&
          other.seed == seed &&
          other.sessionId == sessionId &&
          other.enableThinking == enableThinking &&
          other.reasoningBudget == reasoningBudget &&
          (other.clientHandlesToolCalls ?? false) ==
              (clientHandlesToolCalls ?? false));
  @override
  int get hashCode => Object.hash(
      wireType,
      requestId,
      Object.hashAll(messages),
      temperature,
      topP,
      topK,
      maxTokens,
      seed,
      sessionId,
      enableThinking,
      reasoningBudget,
      clientHandlesToolCalls ?? false);
}

@immutable
final class WorkerRequestAbort extends WorkerRequestMessage {
  final int requestId;
  const WorkerRequestAbort({required this.requestId});
  @override
  WorkerRequestWireType get wireType => WorkerRequestWireType.abort;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerRequestAbort && other.requestId == requestId);
  @override
  int get hashCode => Object.hash(wireType, requestId);
}

@immutable
final class WorkerRequestProbe extends WorkerRequestMessage {
  const WorkerRequestProbe();
  @override
  WorkerRequestWireType get wireType => WorkerRequestWireType.probe;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) || other is WorkerRequestProbe;
  @override
  int get hashCode => wireType.hashCode;
}

@immutable
final class WorkerRequestDownloadHfModel extends WorkerRequestMessage {
  final int requestId;
  final String repoId;
  final String? revision;
  final String? hfToken;
  final String? baseUrl;
  const WorkerRequestDownloadHfModel({
    required this.requestId,
    required this.repoId,
    this.revision,
    this.hfToken,
    this.baseUrl,
  });
  @override
  WorkerRequestWireType get wireType => WorkerRequestWireType.downloadHfModel;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'repo_id': repoId,
        'revision': revision,
        'hf_token': hfToken,
        'base_url': baseUrl,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerRequestDownloadHfModel &&
          other.requestId == requestId &&
          other.repoId == repoId &&
          other.revision == revision &&
          other.hfToken == hfToken &&
          other.baseUrl == baseUrl);
  @override
  int get hashCode =>
      Object.hash(wireType, requestId, repoId, revision, hfToken, baseUrl);
}

@immutable
final class WorkerRequestListCachedOpfsModels extends WorkerRequestMessage {
  final int requestId;
  const WorkerRequestListCachedOpfsModels({required this.requestId});
  @override
  WorkerRequestWireType get wireType =>
      WorkerRequestWireType.listCachedOpfsModels;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerRequestListCachedOpfsModels &&
          other.requestId == requestId);
  @override
  int get hashCode => Object.hash(wireType, requestId);
}

@immutable
final class WorkerRequestDeleteOpfsModel extends WorkerRequestMessage {
  final int requestId;
  final String repoId;
  const WorkerRequestDeleteOpfsModel({
    required this.requestId,
    required this.repoId,
  });
  @override
  WorkerRequestWireType get wireType => WorkerRequestWireType.deleteOpfsModel;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'repo_id': repoId,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerRequestDeleteOpfsModel &&
          other.requestId == requestId &&
          other.repoId == repoId);
  @override
  int get hashCode => Object.hash(wireType, requestId, repoId);
}

/// `WorkerRequest::RenderMarkdown` (`L84.C.4`): parse Markdown with the worker's `flm-markdown`.
@immutable
final class WorkerRequestRenderMarkdown extends WorkerRequestMessage {
  final int requestId;
  final String text;
  const WorkerRequestRenderMarkdown({
    required this.requestId,
    required this.text,
  });
  @override
  WorkerRequestWireType get wireType => WorkerRequestWireType.renderMarkdown;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'text': text,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerRequestRenderMarkdown &&
          other.requestId == requestId &&
          other.text == text);
  @override
  int get hashCode => Object.hash(wireType, requestId, text);
}

/// `WorkerRequest::RenderHighlightedCode` (`L84.C.4`): highlight one snippet; [language] is a fence token or file name.
@immutable
final class WorkerRequestRenderHighlightedCode extends WorkerRequestMessage {
  final int requestId;
  final String language;
  final String code;
  const WorkerRequestRenderHighlightedCode({
    required this.requestId,
    required this.language,
    required this.code,
  });
  @override
  WorkerRequestWireType get wireType =>
      WorkerRequestWireType.renderHighlightedCode;
  @override
  Map<String, dynamic> toJson() => <String, dynamic>{
        kWorkerProtocolTypeKey: wireType.wireName,
        'request_id': requestId,
        'language': language,
        'code': code,
      };
  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is WorkerRequestRenderHighlightedCode &&
          other.requestId == requestId &&
          other.language == language &&
          other.code == code);
  @override
  int get hashCode => Object.hash(wireType, requestId, language, code);
}
