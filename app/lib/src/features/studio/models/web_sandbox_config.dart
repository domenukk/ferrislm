/// User-configurable web sandbox execution backend mode (`L136.A.1`).
enum WebSandboxBackendMode {
  auto('auto', 'Auto'),
  playwrightHeadless('playwright_headless', 'Playwright'),
  nativePlatformWebView('native_platform_webview', 'Native WebView'),
  webIframeSrcDoc('web_iframe_srcdoc', 'Web Iframe'),
  embeddedDomEngine('embedded_dom_engine', 'Embedded DOM');

  final String wireName;
  final String label;
  const WebSandboxBackendMode(this.wireName, this.label);

  static WebSandboxBackendMode fromWireName(String raw) {
    final normalized = raw.trim().toLowerCase();
    for (final mode in WebSandboxBackendMode.values) {
      if (mode.wireName == normalized ||
          mode.name.toLowerCase() == normalized) {
        return mode;
      }
    }
    return WebSandboxBackendMode.auto;
  }
}

/// User-facing configuration for the web sandbox (`L136.A.1`).
class WebSandboxUserConfig {
  final WebSandboxBackendMode preferredBackend;
  final String? customBrowserExecutable;
  final String? cdpEndpoint;
  final bool headless;
  final int viewportWidth;
  final int viewportHeight;
  final List<String> initScripts;
  final bool allowCustomHostApis;

  const WebSandboxUserConfig({
    this.preferredBackend = WebSandboxBackendMode.auto,
    this.customBrowserExecutable,
    this.cdpEndpoint,
    this.headless = true,
    this.viewportWidth = 1280,
    this.viewportHeight = 800,
    this.initScripts = const <String>[],
    this.allowCustomHostApis = true,
  });

  WebSandboxUserConfig copyWith({
    WebSandboxBackendMode? preferredBackend,
    String? customBrowserExecutable,
    String? cdpEndpoint,
    bool? headless,
    int? viewportWidth,
    int? viewportHeight,
    List<String>? initScripts,
    bool? allowCustomHostApis,
  }) {
    return WebSandboxUserConfig(
      preferredBackend: preferredBackend ?? this.preferredBackend,
      customBrowserExecutable:
          customBrowserExecutable ?? this.customBrowserExecutable,
      cdpEndpoint: cdpEndpoint ?? this.cdpEndpoint,
      headless: headless ?? this.headless,
      viewportWidth: viewportWidth ?? this.viewportWidth,
      viewportHeight: viewportHeight ?? this.viewportHeight,
      initScripts: initScripts ?? this.initScripts,
      allowCustomHostApis: allowCustomHostApis ?? this.allowCustomHostApis,
    );
  }
}
