import 'platform_detector.dart';

/// Adapter coordinating WebGPU in-browser compute and RemoteBackend validation on Web (`L67.6.4`).
class WebPlatformAdapter {
  /// Creates a web platform adapter.
  const WebPlatformAdapter({PlatformDetector? detector})
      : _detector = detector ?? const DefaultPlatformDetector();

  final PlatformDetector _detector;

  /// Validates whether the active platform allows native Vulkan local engine execution.
  bool get allowsLocalEngine => !_detector.isWeb;

  /// Validates whether WebGPU in-browser local engine acceleration is allowed.
  bool get allowsWebGpuEngine => _detector.isWeb;

  /// Ensures that only permitted inference backend configurations are allowed.
  ///
  /// Throws [UnsupportedError] if a native Vulkan local engine backend is requested on Web
  /// without WebGPU mode enabled.
  void validateBackendSelection({
    required bool isRemote,
    bool isWebGpu = false,
  }) {
    if (_detector.isWeb && !isRemote && !isWebGpu) {
      throw UnsupportedError(
        'Native Vulkan local backend is not supported in web browsers; select WebGPU (Browser) or Remote Server.',
      );
    }
  }

  /// Validates remote endpoint URL format and protocol security for web fetch.
  bool isValidRemoteEndpoint(String url) {
    if (url.trim().isEmpty) {
      return false;
    }
    final Uri? parsed = Uri.tryParse(url);
    if (parsed == null || !parsed.hasScheme) {
      return false;
    }

    final String scheme = parsed.scheme.toLowerCase();
    return scheme == 'http' ||
        scheme == 'https' ||
        scheme == 'ws' ||
        scheme == 'wss';
  }
}
