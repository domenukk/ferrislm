import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import 'url_launcher_service.dart';

const String _kTargetBlank = '_blank';
const String _kWindowFeatures = 'noopener,noreferrer';

Future<bool> launchPlatformUrl(Uri uri, UrlLaunchMode mode) async {
  if (!UrlLauncherService.isSafeScheme(uri)) {
    return false;
  }
  if (mode.nonBrowserOnly && UrlLauncherService.isBrowserOnlyScheme(uri)) {
    return false;
  }
  try {
    web.window.open(uri.toString(), _kTargetBlank, _kWindowFeatures);
    return true;
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[UrlLauncherService] Browser window.open failed for $uri: $err\n$stackTrace',
    );
    return false;
  }
}
