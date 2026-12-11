import 'dart:convert';
import 'dart:ffi';
import 'dart:typed_data';

import 'flm_native_library.dart';

typedef _SshVaultDispatchNative = Size Function(
  Pointer<Uint8> reqPtr,
  Size reqLen,
);
typedef _SshVaultDispatchDart = int Function(
  Pointer<Uint8> reqPtr,
  int reqLen,
);

typedef _LastSshVaultPtrNative = Pointer<Uint8> Function();
typedef _LastSshVaultPtrDart = Pointer<Uint8> Function();

_SshVaultDispatchDart? _dispatchFn;
_LastSshVaultPtrDart? _lastPtrFn;

void _ensureLoaded() {
  if (_dispatchFn != null && _lastPtrFn != null) {
    return;
  }
  final DynamicLibrary dylib = FlmNativeLibrary.instance.dynamicLibrary;
  _dispatchFn =
      dylib.lookupFunction<_SshVaultDispatchNative, _SshVaultDispatchDart>(
    NativeFfiConstants.symbolSshVaultDispatch,
  );
  _lastPtrFn =
      dylib.lookupFunction<_LastSshVaultPtrNative, _LastSshVaultPtrDart>(
    NativeFfiConstants.symbolLastSshVaultPtr,
  );
}

/// Dispatches a strongly-typed JSON request to `flm_ffi_ssh_vault_dispatch` in `libflm_ffi`
/// and returns the decoded JSON response map.
Map<String, dynamic> dispatchRustSshVaultJson(Map<String, dynamic> request) {
  _ensureLoaded();
  final _SshVaultDispatchDart? dispatch = _dispatchFn;
  final _LastSshVaultPtrDart? lastPtr = _lastPtrFn;
  if (dispatch == null || lastPtr == null) {
    throw StateError(NativeFfiConstants.errSshVaultNotBound);
  }

  final Uint8List reqBytes = utf8.encode(jsonEncode(request));
  final Pointer<Uint8> buf =
      FlmNativeLibrary.instance.malloc(reqBytes.length + 1);
  try {
    buf.asTypedList(reqBytes.length).setAll(0, reqBytes);
    buf[reqBytes.length] = 0;
    final int respLen = dispatch(buf, reqBytes.length);
    if (respLen <= 0) {
      throw StateError(NativeFfiConstants.errEmptySshVaultResponse);
    }
    final Pointer<Uint8> respPtr = lastPtr();
    final String jsonStr = utf8.decode(
      respPtr.asTypedList(respLen),
      allowMalformed: true,
    );
    return jsonDecode(jsonStr) as Map<String, dynamic>;
  } finally {
    FlmNativeLibrary.instance.free(buf);
  }
}
