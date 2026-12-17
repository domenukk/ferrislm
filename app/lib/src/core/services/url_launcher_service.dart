import 'url_launcher_stub.dart'
    if (dart.library.io) 'url_launcher_io.dart'
    if (dart.library.js_interop) 'url_launcher_web.dart';

/// How an external URI should be opened on the host platform.
enum UrlLaunchMode {
  /// Launch in the system default browser or registered external application.
  externalApplication(nonBrowserOnly: false),

  /// Launch strictly in a registered non-browser desktop/mobile application
  /// (e.g. `vscode://`, `cursor://`, `zed://`), returning `false` if only a web browser matches.
  externalNonBrowserApplication(nonBrowserOnly: true);

  const UrlLaunchMode({required this.nonBrowserOnly});

  /// Whether plain `http`/`https` browser fallback must be suppressed.
  final bool nonBrowserOnly;
}

const Set<String> _kBlockedUrlSchemes = <String>{'javascript', 'vbscript'};
const Set<String> _kBrowserOnlyUrlSchemes = <String>{'http', 'https', 'data'};

/// First-party external URL launcher backed by `flm-ffi` on desktop, `package:web` (`window.open`)
/// on Web, and `com.ferrislm.app/url_launcher` `MethodChannel` handlers on Android and iOS.
abstract final class UrlLauncherService {
  /// Optional test override allowing widget tests to intercept URL launches deterministically.
  static Future<bool> Function(Uri uri, UrlLaunchMode mode)?
      debugOverrideLauncher;

  /// Returns whether [uri] carries a non-blocked scheme permitted for [mode] on desktop/web.
  static bool isSafeScheme(Uri uri) {
    final String scheme = uri.scheme.toLowerCase();
    return scheme.isNotEmpty && !_kBlockedUrlSchemes.contains(scheme);
  }

  /// Returns `true` when [uri] uses a plain browser scheme (`http`/`https`/`data`).
  static bool isBrowserOnlyScheme(Uri uri) =>
      _kBrowserOnlyUrlSchemes.contains(uri.scheme.toLowerCase());

  /// Opens [uri] externally according to [mode], returning `true` when accepted by the host OS.
  static Future<bool> launch(
    Uri uri, {
    UrlLaunchMode mode = UrlLaunchMode.externalApplication,
  }) {
    final Future<bool> Function(Uri, UrlLaunchMode)? override =
        debugOverrideLauncher;
    if (override != null) {
      return override(uri, mode);
    }
    return launchPlatformUrl(uri, mode);
  }
}
