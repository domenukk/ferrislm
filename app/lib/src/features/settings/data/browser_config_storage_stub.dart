import 'package:flutter/foundation.dart';

/// Stub in-memory implementation of browser local configuration storage for non-web targets.
final Map<String, String> _inMemoryStorage = <String, String>{};

/// Reads the stored value under [key] from the platform storage backend.
String? readBrowserStorageValue(String key) => _inMemoryStorage[key];

/// Writes [value] under [key] to the platform storage backend.
void writeBrowserStorageValue(String key, String value) {
  _inMemoryStorage[key] = value;
}

/// Removes any stored value under [key] from the platform storage backend.
void deleteBrowserStorageValue(String key) {
  _inMemoryStorage.remove(key);
}

/// Quarantines a corrupted [rawValue] under `$key.corrupt` in the platform storage backend.
void quarantineBrowserStorageValue(String key, String rawValue) {
  final corruptKey = '$key.corrupt';
  debugPrint(
    '[BrowserConfigStorage] Quarantining corrupted storage payload from $key to $corruptKey',
  );
  _inMemoryStorage[corruptKey] = rawValue;
}
