/// Whether the current platform can start an in-process loopback HTTP preview server.
const bool kSupportsLocalHtmlPreviewServer = false;

/// Stub preview server on platforms without `dart:io` sockets (such as Flutter Web).
class LocalHtmlPreviewServer {
  LocalHtmlPreviewServer._();

  static final LocalHtmlPreviewServer shared = LocalHtmlPreviewServer._();

  /// Always throws [UnsupportedError] on non-IO platforms.
  Future<Uri> publishHtml(String html) {
    throw UnsupportedError(
      'Local loopback HTML preview server is unavailable on this platform.',
    );
  }

  /// No-op on non-IO platforms.
  Future<void> close() async {}
}
