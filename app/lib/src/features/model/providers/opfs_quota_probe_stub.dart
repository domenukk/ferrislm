/// Web-only storage quota probe stub for non-web environments.
Future<({int quotaBytes, int usageBytes})?> probeWebOpfsStorageQuota() async =>
    null;
