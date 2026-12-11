import 'browser_config_storage_stub.dart'
    if (dart.library.js_interop) 'browser_config_storage_web.dart';

/// Platform-adaptive key-value storage used by `BrowserSettingsConfigGateway`.
final class BrowserConfigStorage {
  const BrowserConfigStorage();

  /// Reads the stored JSON payload for [key].
  String? read(String key) => readBrowserStorageValue(key);

  /// Writes the JSON payload [value] for [key].
  void write(String key, String value) => writeBrowserStorageValue(key, value);

  /// Removes any stored entry for [key].
  void delete(String key) => deleteBrowserStorageValue(key);

  /// Quarantines a corrupted [rawValue] under `$key.corrupt`.
  void quarantine(String key, String rawValue) =>
      quarantineBrowserStorageValue(key, rawValue);
}
