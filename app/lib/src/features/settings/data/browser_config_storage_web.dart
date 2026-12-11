import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

/// Reads the stored value under [key] from `window.localStorage`.
String? readBrowserStorageValue(String key) {
  try {
    return web.window.localStorage.getItem(key);
  } catch (err, stackTrace) {
    debugPrint(
      '[BrowserConfigStorage] Failed to read localStorage key $key: $err\n$stackTrace',
    );
    return null;
  }
}

/// Writes [value] under [key] to `window.localStorage`.
void writeBrowserStorageValue(String key, String value) {
  try {
    web.window.localStorage.setItem(key, value);
  } catch (err, stackTrace) {
    debugPrint(
      '[BrowserConfigStorage] Failed to write localStorage key $key: $err\n$stackTrace',
    );
  }
}

/// Removes any stored value under [key] from `window.localStorage`.
void deleteBrowserStorageValue(String key) {
  try {
    web.window.localStorage.removeItem(key);
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[BrowserConfigStorage] Failed to remove localStorage key $key: $err\n$stackTrace',
    );
  }
}

/// Quarantines a corrupted [rawValue] under `$key.corrupt` in `window.localStorage`.
void quarantineBrowserStorageValue(String key, String rawValue) {
  final corruptKey = '$key.corrupt';
  debugPrint(
    '[BrowserConfigStorage] Quarantining corrupted localStorage payload from $key to $corruptKey',
  );
  writeBrowserStorageValue(corruptKey, rawValue);
}
