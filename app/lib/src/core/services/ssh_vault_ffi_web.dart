import 'dart:convert';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

const String _rustBridgeGlobalKey = '__flm_rust_markdown';
const String _sshVaultDispatchMethodName = 'sshVaultDispatchJson';

JSObject? _rustBridgeObject() {
  final JSAny? raw = globalContext.getProperty<JSAny?>(
    _rustBridgeGlobalKey.toJS,
  );
  if (raw != null && raw.isA<JSObject>()) {
    return raw as JSObject;
  }
  return null;
}

/// Dispatches a strongly-typed JSON request to `flm_ssh_vault_dispatch_json`
/// in the compiled Rust `flm_web_bg.wasm` module (`crates/flm-web`).
Map<String, dynamic> dispatchRustSshVaultJson(Map<String, dynamic> request) {
  final JSObject? bridge = _rustBridgeObject();
  if (bridge == null) {
    throw StateError(
      'Rust WASM bridge ($_rustBridgeGlobalKey) is not initialized yet '
      '(${request["op"]}).',
    );
  }
  final String encodedReq = jsonEncode(request);
  final JSAny? result = bridge.callMethodVarArgs<JSAny?>(
    _sshVaultDispatchMethodName.toJS,
    <JSAny?>[encodedReq.toJS],
  );
  if (result != null && result.isA<JSString>()) {
    final String jsonStr = (result as JSString).toDart;
    return jsonDecode(jsonStr) as Map<String, dynamic>;
  }
  throw StateError(
    'Empty or non-string response from Rust WASM $_sshVaultDispatchMethodName '
    '(${request["op"]}).',
  );
}
