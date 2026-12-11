import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

const String _pageHideEventName = 'pagehide';
bool _pageHideHookRegistered = false;

/// Registers a single `window.pagehide` listener that flushes any pending
/// debounced autosave payload before browser tab unload or navigation.
void registerFerrisAutosavePageHideHook(void Function() onPageHide) {
  if (_pageHideHookRegistered) {
    return;
  }
  _pageHideHookRegistered = true;
  try {
    web.window.addEventListener(
      _pageHideEventName,
      ((web.Event _) {
        try {
          onPageHide();
        } on Object catch (err, stackTrace) {
          debugPrint(
            '[FerrisSessionStorageWeb] pagehide autosave flush failed: $err\n$stackTrace',
          );
        }
      }).toJS,
    );
  } on Object catch (err, stackTrace) {
    debugPrint(
      '[FerrisSessionStorageWeb] failed to register pagehide listener: $err\n$stackTrace',
    );
  }
}
