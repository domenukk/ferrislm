import 'dart:convert';
import 'dart:ffi' as ffi;

import 'package:flutter/foundation.dart';

import '../../../core/services/flm_native_library.dart';

typedef _CountTokensNative = ffi.Uint32 Function(
  ffi.Pointer<ffi.Uint8> textPtr,
  ffi.Size textLen,
);
typedef _CountTokensDart = int Function(
  ffi.Pointer<ffi.Uint8> textPtr,
  int textLen,
);

bool _ffiLookupAttempted = false;
_CountTokensDart? _countTokensFn;

void _ensureFfiLoaded() {
  if (_ffiLookupAttempted) {
    return;
  }
  _ffiLookupAttempted = true;

  try {
    final ffi.DynamicLibrary dylib = FlmNativeLibrary.instance.dynamicLibrary;
    _countTokensFn = dylib.lookupFunction<_CountTokensNative, _CountTokensDart>(
      NativeFfiConstants.symbolCountTokens,
    );
  } catch (err, stackTrace) {
    debugPrint(
      '[ComposerTokenCounter] Native token counter symbol lookup failed: $err\n$stackTrace',
    );
  }
}

/// Returns `true` when `flm_ffi_count_tokens` is bound in `libflm_ffi` on native IO targets.
bool get isNativeTokenCounterReady {
  _ensureFfiLoaded();
  return _countTokensFn != null;
}

/// Counts tokens via `flm_ffi_count_tokens` in `libflm_ffi` when available on native IO targets (`L150.D.1`).
int? tryCountTokensViaNativeFfi(String text) {
  _ensureFfiLoaded();
  final _CountTokensDart? countFn = _countTokensFn;
  if (countFn == null) {
    return null;
  }
  if (text.isEmpty) {
    return 0;
  }
  final Uint8List utf8Bytes = utf8.encode(text);
  final ffi.Pointer<ffi.Uint8> buf =
      FlmNativeLibrary.instance.malloc(utf8Bytes.length + 1);
  try {
    buf.asTypedList(utf8Bytes.length).setAll(0, utf8Bytes);
    buf[utf8Bytes.length] = 0;
    return countFn(buf, utf8Bytes.length);
  } finally {
    FlmNativeLibrary.instance.free(buf);
  }
}
