/// Web-only storage quota probe stub for non-web environments.
Future<({int quotaBytes, int usageBytes})?> probeWebOpfsStorageQuota() async =>
    null;

/// Web-only persistent storage request stub for non-web environments.
Future<bool?> requestWebOpfsPersistentStorage() async => null;
