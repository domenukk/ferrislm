import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

/// Probes the Origin-Private File System (OPFS) and origin storage quota using
/// `navigator.storage.estimate` when running inside a secure context (`HTTPS` / `localhost`).
Future<({int quotaBytes, int usageBytes})?> probeWebOpfsStorageQuota() async {
  if (!web.window.isSecureContext) {
    return null;
  }
  final JSObject navigatorObj = web.window.navigator as JSObject;
  if (!navigatorObj.has('storage')) {
    return null;
  }
  try {
    final storage = web.window.navigator.storage;
    final estimate = await storage.estimate().toDart;
    final int quota = estimate.quota;
    final int usage = estimate.usage;
    if (quota > 0) {
      return (quotaBytes: quota, usageBytes: usage);
    }
    return null;
  } catch (err, stackTrace) {
    debugPrint(
      '[OpfsQuotaProbeWeb] OPFS storage quota probe failed: $err\n$stackTrace',
    );
    return null;
  }
}
