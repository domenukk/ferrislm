import 'opfs_quota_probe_stub.dart'
    if (dart.library.js_interop) 'opfs_quota_probe_web.dart';

/// Signature of an OPFS storage quota probe returning quota and usage in bytes.
typedef OpfsQuotaProbe = Future<({int quotaBytes, int usageBytes})?> Function();

/// Probes browser OPFS storage quota and usage on Web; returns `null` on non-web
/// or when `navigator.storage.estimate` is unavailable.
Future<({int quotaBytes, int usageBytes})?> probeOpfsStorageQuota() =>
    probeWebOpfsStorageQuota();
