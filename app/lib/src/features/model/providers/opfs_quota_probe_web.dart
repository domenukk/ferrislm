import 'dart:async' show unawaited;
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

bool _didRequestPersistence = false;

/// Requests persistent origin storage on `window` so cached model weights are less likely to be evicted.
Future<bool?> requestWebOpfsPersistentStorage({bool force = false}) async {
  if (!web.window.isSecureContext) {
    return null;
  }
  if (!force && _didRequestPersistence) {
    return null;
  }
  final JSObject navigatorObj = web.window.navigator as JSObject;
  if (!navigatorObj.has('storage')) {
    return null;
  }
  final web.StorageManager storage = web.window.navigator.storage;
  final JSObject storageObj = storage as JSObject;
  if (!storageObj.has('persist')) {
    return null;
  }
  _didRequestPersistence = true;
  try {
    final JSBoolean granted = await storage.persist().toDart;
    return granted.toDart;
  } catch (err, stackTrace) {
    debugPrint(
      '[OpfsQuotaProbeWeb] navigator.storage.persist failed: $err\n$stackTrace',
    );
    return null;
  }
}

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
    unawaited(requestWebOpfsPersistentStorage());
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
