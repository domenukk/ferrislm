import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/markdown/flm_markdown_ast.dart';
import '../../../core/markdown/rust_markdown_bridge.dart';
import '../../../core/network/http_transport.dart';

/// Provider exposing the [HttpTransport] used by the Workspace File Browser's `wget` fetcher.
final workspaceHttpTransportProvider = Provider<HttpTransport>((ref) {
  return HttpTransport();
});

/// Result of fetching and converting a webpage into reader-mode Markdown.
class WebpageMarkdownDocument {
  final String fileName;
  final String title;
  final String markdown;

  const WebpageMarkdownDocument({
    required this.fileName,
    required this.title,
    required this.markdown,
  });
}

/// Converts raw HTML or plain text fetched from [url] into clean reader-mode Markdown.
///
/// Delegates to the shared Rust `flm-markdown::reader::extract_reader_mode_markdown`
/// engine via `RustMarkdownBridge.extractReaderMarkdown` (native C-FFI `libflm_markdown` /
/// `libflm_ffi` and browser WASM `flm_web_bg.wasm`).
WebpageMarkdownDocument extractReaderModeMarkdown({
  required String url,
  required String rawBody,
}) {
  final FlmExtractedWebDocument rustDoc =
      RustMarkdownBridge.extractReaderMarkdown(url, rawBody);
  return WebpageMarkdownDocument(
    fileName: rustDoc.fileName,
    title: rustDoc.title,
    markdown: rustDoc.markdown,
  );
}
