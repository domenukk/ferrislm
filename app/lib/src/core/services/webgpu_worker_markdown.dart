import 'dart:async';

import '../markdown/flm_markdown_ast.dart';
import 'web_worker_transport.dart';
import 'webgpu_worker_providers.dart';
import 'worker_protocol_generated.dart';

/// Markdown rendering over the `flm-web` Dedicated Web Worker (`L84.C.4`).
///
/// Sends `WorkerRequest::RenderMarkdown` through [transport] and decodes the
/// `WorkerResponse::MarkdownDocument` reply into the typed [FlmMdDocument] AST.
/// The worker answers synchronously from `flm-markdown`; the inference engine is
/// never touched, so this works before any model is loaded.
class WebGpuWorkerMarkdownRenderer {
  const WebGpuWorkerMarkdownRenderer(this.transport);

  final WebWorkerRpcTransport transport;

  /// Maximum time to wait for the worker's `markdown_document` reply.
  static const Duration renderTimeout = Duration(seconds: 10);

  /// Parses [text] in the worker and returns the typed AST.
  ///
  /// Throws [WebGpuWorkerException] when the worker answers with an error or an
  /// unexpected message, [TimeoutException] after [renderTimeout], and
  /// [FormatException] when the reply is outside the generated protocol.
  Future<FlmMdDocument> renderMarkdown(
    String text, {
    required int requestId,
  }) async {
    final Future<Map<String, dynamic>> reply = transport.responses
        .where((Map<String, dynamic> msg) => _isReplyFor(msg, requestId))
        .first
        .timeout(renderTimeout);
    await transport.sendRequestJson(
      WorkerRequestMessage.renderMarkdown(
        requestId: requestId,
        text: text,
      ).toJson(),
    );
    final WorkerResponseMessage response = WorkerResponseMessage.fromJson(
      await reply,
    );
    return switch (response) {
      WorkerResponseMarkdownDocument(
        :final Map<String, dynamic> documentJson,
      ) =>
        FlmMdDocument.fromJson(documentJson),
      WorkerResponseError(:final String error) => throw WebGpuWorkerException(
          requestId: requestId,
          error: error,
        ),
      _ => throw WebGpuWorkerException(
          requestId: requestId,
          error: 'unexpected worker reply ${response.wireType.wireName}',
        ),
    };
  }

  static bool _isReplyFor(Map<String, dynamic> msg, int requestId) {
    final int? msgRequestId = (msg['request_id'] as num?)?.toInt();
    final Object? tag = msg[kWorkerProtocolTypeKey];
    return msgRequestId == requestId &&
        (tag == WorkerResponseWireType.markdownDocument.wireName ||
            tag == WorkerResponseWireType.error.wireName);
  }
}
