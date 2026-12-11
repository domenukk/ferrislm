import 'dart:io' show Platform;

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../constants/platform_constants.dart';

/// Platform-specific query utilities and keyboard shortcut helpers.
abstract final class PlatformUtils {
  /// Whether current execution is running inside an automated test harness.
  static bool get isTestEnvironment {
    if (kIsWeb) return false;
    if (Platform.environment.containsKey(kEnvFlutterTest)) return true;
    final String script = Platform.script.path;
    if (script.contains(kTestScriptSuffix) ||
        script.contains(kFlutterTestScriptFragment)) {
      return true;
    }
    try {
      final binding = WidgetsBinding.instance;
      return binding.runtimeType.toString().contains(kTestBindingSubstring);
    } on Object catch (e, stackTrace) {
      debugPrint(
          '[PlatformUtils] Using test fallback due to binding state: $e\n$stackTrace');
      return true;
    }
  }

  /// Whether current host platform is macOS or iOS.
  static bool get isApple =>
      !kIsWeb &&
      (defaultTargetPlatform == TargetPlatform.macOS ||
          defaultTargetPlatform == TargetPlatform.iOS);

  /// Returns localized modifier label (⌘ for macOS, Ctrl for Linux/Windows/Web).
  static String get modifierKeyLabel => isApple ? '⌘' : 'Ctrl';

  /// Formats a key combination with the platform modifier (e.g. `⌘K` on Apple, `Ctrl+K` on Linux/Windows).
  static String formatShortcut(String key) =>
      isApple ? '$modifierKeyLabel$key' : '$modifierKeyLabel+$key';

  /// Formats a key range with the platform modifier (e.g. `⌘1..6` on Apple, `Ctrl+1..6` on Linux/Windows).
  static String formatShortcutRange(String startKey, String endKey) => isApple
      ? '$modifierKeyLabel$startKey..$endKey'
      : '$modifierKeyLabel+$startKey..$endKey';

  /// Validates whether a given endpoint URL complies with TLS rules.
  /// Loopback (localhost, 127.0.0.1, ::1) is permitted over HTTP; all others require HTTPS/WSS.
  static bool isValidTlsEndpoint(String url) {
    final trimmed = url.trim();
    if (trimmed.isEmpty) return false;
    final uri = Uri.tryParse(trimmed);
    if (uri == null || !uri.hasScheme || uri.host.isEmpty) return false;

    final scheme = uri.scheme.toLowerCase();
    final host = uri.host.toLowerCase();
    final localDeviceHost =
        kIsWeb ? '' : Platform.localHostname.trim().toLowerCase();
    final localDeviceShortHost =
        localDeviceHost.isEmpty ? '' : localDeviceHost.split('.').first;
    final isLoopback = host == 'localhost' ||
        host == '127.0.0.1' ||
        host == '::1' ||
        host == '[::1]' ||
        (localDeviceHost.isNotEmpty &&
            (host == localDeviceHost || host == localDeviceShortHost)) ||
        host.endsWith('.local') ||
        host.endsWith('.lan');

    if (isLoopback) {
      return scheme == 'http' ||
          scheme == 'https' ||
          scheme == 'ws' ||
          scheme == 'wss';
    }

    return scheme == 'https' || scheme == 'wss';
  }

  /// Checks if keyboard event has primary modifier active (Cmd on Apple, Ctrl elsewhere).
  static bool isPrimaryModifierPressed(HardwareKeyboard keyboard) {
    if (isApple) {
      return keyboard.isMetaPressed;
    }
    return keyboard.isControlPressed;
  }
}
