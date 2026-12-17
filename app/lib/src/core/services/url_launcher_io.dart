import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../../rust/api/keybindings.dart';
import '../../rust/frb_generated.dart';
import 'frb_chat_event_ffi_io.dart';
import 'url_launcher_service.dart';

const MethodChannel _kMobileUrlLauncherChannel = MethodChannel(
  'com.ferrislm.app/url_launcher',
);
const String _kMethodLaunchUrl = 'launchUrl';
const String _kHostPlatformRpcPrefix = '__host_platform__:';
const String _kFieldLaunched = 'launched';

Future<bool> launchPlatformUrl(Uri uri, UrlLaunchMode mode) async {
  if (!UrlLauncherService.isSafeScheme(uri)) {
    return false;
  }
  if (Platform.isAndroid || Platform.isIOS) {
    try {
      final bool? launched =
          await _kMobileUrlLauncherChannel.invokeMethod<bool>(
        _kMethodLaunchUrl,
        <String, Object>{
          'url': uri.toString(),
          'nonBrowserOnly': mode.nonBrowserOnly,
        },
      );
      return launched ?? false;
    } on MissingPluginException catch (err) {
      debugPrint(
        '[UrlLauncherService] Mobile url_launcher channel unavailable: $err',
      );
      return false;
    } on PlatformException catch (err, stackTrace) {
      debugPrint(
        '[UrlLauncherService] Mobile launchUrl failed (${err.code}): $err\n$stackTrace',
      );
      return false;
    }
  }

  if (mode.nonBrowserOnly && UrlLauncherService.isBrowserOnlyScheme(uri)) {
    return false;
  }

  final bool canInvokeFfi = RustLib.instance.initialized ||
      DynamicLibraryChatRuntimeService.instance.hasBoundKeyActionSymbols;
  if (!canInvokeFfi) {
    return false;
  }

  final String payload = jsonEncode(<String, Object>{
    'op': 'open_external_url',
    'url': uri.toString(),
    'non_browser_only': mode.nonBrowserOnly,
  });
  try {
    final String rawResp = await dispatchKeyAction(
      actionId: '$_kHostPlatformRpcPrefix$payload',
    );
    final Object? decoded = jsonDecode(rawResp);
    if (decoded is Map<String, Object?>) {
      return decoded[_kFieldLaunched] == true;
    }
    return false;
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[UrlLauncherService] Desktop FFI open_external_url failed: $err\n$stackTrace',
    );
    return false;
  }
}
