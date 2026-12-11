#!/usr/bin/env python3
"""Dart fragments for the `L84.C.4` markdown worker messages spliced into gen_worker_protocol.py.

Kept in a separate module so `scripts/gen_worker_protocol.py` stays below the 1200-line limit.
The fragments are plain strings (single braces); `gen_worker_protocol.py` interpolates them into
its f-string templates, so they are never re-parsed as format strings.
"""

from __future__ import annotations

REQUEST_VARIANTS: tuple[tuple[str, str], ...] = (
    ("RenderMarkdown", "render_markdown"),
    ("RenderHighlightedCode", "render_highlighted_code"),
)

RESPONSE_VARIANTS: tuple[tuple[str, str], ...] = (
    ("MarkdownDocument", "markdown_document"),
    ("HighlightedCode", "highlighted_code"),
)

WIRE_HELPERS = """/// Reads a required list of JSON objects, throwing [FormatException] when absent, not a list, or holding a non-object entry.
List<Map<String, dynamic>> requireWorkerObjectList(Map<String, dynamic> map, String key, String variant) {
  final List<Object?> entries = requireWorkerList(map, key, variant);
  return entries.map((Object? entry) {
    if (entry is Map) return Map<String, dynamic>.from(entry);
    throw FormatException('$variant has a non-object entry in list field "$key": $entry');
  }).toList(growable: false);
}
"""

REQUEST_WIRE_ENTRIES = """  renderMarkdown('render_markdown'),
  renderHighlightedCode('render_highlighted_code');"""

RESPONSE_WIRE_ENTRIES = """  markdownDocument('markdown_document'),
  highlightedCode('highlighted_code');"""

REQUEST_FACTORIES = """  const factory WorkerRequestMessage.renderMarkdown({required int requestId, required String text,}) = WorkerRequestRenderMarkdown;
  const factory WorkerRequestMessage.renderHighlightedCode({required int requestId, required String language, required String code,}) = WorkerRequestRenderHighlightedCode;"""

REQUEST_FROM_JSON_ARMS = """      WorkerRequestWireType.renderMarkdown => WorkerRequestRenderMarkdown(
          requestId: requireWorkerInt(json, 'request_id', variant),
          text: requireWorkerString(json, 'text', variant),
        ),
      WorkerRequestWireType.renderHighlightedCode =>
        WorkerRequestRenderHighlightedCode(
          requestId: requireWorkerInt(json, 'request_id', variant),
          language: requireWorkerString(json, 'language', variant),
          code: requireWorkerString(json, 'code', variant),
        ),"""

REQUEST_CLASSES = """/// `WorkerRequest::RenderMarkdown` (`L84.C.4`): parse Markdown with the worker's `flm-markdown`.
@immutable final class WorkerRequestRenderMarkdown extends WorkerRequestMessage {
  final int requestId;
  final String text;
  const WorkerRequestRenderMarkdown({required this.requestId, required this.text,});
  @override WorkerRequestWireType get wireType => WorkerRequestWireType.renderMarkdown;
  @override Map<String, dynamic> toJson() => <String, dynamic>{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'text': text,};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerRequestRenderMarkdown && other.requestId == requestId && other.text == text);
  @override int get hashCode => Object.hash(wireType, requestId, text);
}
/// `WorkerRequest::RenderHighlightedCode` (`L84.C.4`): highlight one snippet; [language] is a fence token or file name.
@immutable final class WorkerRequestRenderHighlightedCode extends WorkerRequestMessage {
  final int requestId;
  final String language;
  final String code;
  const WorkerRequestRenderHighlightedCode({required this.requestId, required this.language, required this.code,});
  @override WorkerRequestWireType get wireType => WorkerRequestWireType.renderHighlightedCode;
  @override Map<String, dynamic> toJson() => <String, dynamic>{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'language': language, 'code': code,};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerRequestRenderHighlightedCode && other.requestId == requestId && other.language == language && other.code == code);
  @override int get hashCode => Object.hash(wireType, requestId, language, code);
}
"""

RESPONSE_FACTORIES = """  const factory WorkerResponseMessage.markdownDocument({required int requestId, required Map<String, dynamic> documentJson,}) = WorkerResponseMarkdownDocument;
  const factory WorkerResponseMessage.highlightedCode({required int requestId, required List<Map<String, dynamic>> linesJson,}) = WorkerResponseHighlightedCode;"""

RESPONSE_FROM_JSON_ARMS = """      WorkerResponseWireType.markdownDocument => WorkerResponseMarkdownDocument(
          requestId: requireWorkerInt(json, 'request_id', variant),
          documentJson: requireWorkerMap(json, 'document', variant),
        ),
      WorkerResponseWireType.highlightedCode => WorkerResponseHighlightedCode(
          requestId: requireWorkerInt(json, 'request_id', variant),
          linesJson: requireWorkerObjectList(json, 'lines', variant),
        ),"""

RESPONSE_CLASSES = """/// `WorkerResponse::MarkdownDocument` (`L84.C.4`).
///
/// [documentJson] is the serde wire form of `flm_markdown::MdDocument`; decode it with
/// `FlmMdDocument.fromJson` (`app/lib/src/core/markdown/flm_markdown_ast.dart`) for typed access.
@immutable final class WorkerResponseMarkdownDocument extends WorkerResponseMessage {
  @override final int requestId;
  final Map<String, dynamic> documentJson;
  const WorkerResponseMarkdownDocument({required this.requestId, required this.documentJson,});
  @override WorkerResponseWireType get wireType => WorkerResponseWireType.markdownDocument;
  @override Map<String, dynamic> toJson() => <String, dynamic>{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'document': documentJson,};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseMarkdownDocument && other.requestId == requestId && const DeepCollectionEquality().equals(other.documentJson, documentJson));
  @override int get hashCode => Object.hash(wireType, requestId, const DeepCollectionEquality().hash(documentJson));
}
/// `WorkerResponse::HighlightedCode` (`L84.C.4`).
///
/// [linesJson] is the serde wire form of `Vec<flm_markdown::HighlightedLine>`; decode each entry
/// with `FlmHighlightedLine.fromJson` for typed access.
@immutable final class WorkerResponseHighlightedCode extends WorkerResponseMessage {
  @override final int requestId;
  final List<Map<String, dynamic>> linesJson;
  const WorkerResponseHighlightedCode({required this.requestId, required this.linesJson,});
  @override WorkerResponseWireType get wireType => WorkerResponseWireType.highlightedCode;
  @override Map<String, dynamic> toJson() => <String, dynamic>{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'lines': linesJson,};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseHighlightedCode && other.requestId == requestId && const DeepCollectionEquality().equals(other.linesJson, linesJson));
  @override int get hashCode => Object.hash(wireType, requestId, const DeepCollectionEquality().hash(linesJson));
}
"""
