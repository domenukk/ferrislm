import 'dart:convert' show jsonEncode;

import '../core/markdown/rust_markdown_bridge.dart';

const String _kRpcKeyType = 'type';
const String _kRpcTypeParseDeeplink = 'parse_deeplink';
const String _kRpcKeyUri = 'uri';
const String _kJsonKeyOk = 'ok';
const String _kJsonKeyError = 'error';
const String _kErrWebDeeplinkParserUnavailable =
    'Web WASM deep-link parser (parse_deeplink) is unavailable';
const String _kErrWebDirectFsReadPrefix =
    'Direct host filesystem read is unavailable on Web (';
const String _kErrWebDirectFsReadSuffix = ').';

/// Parses and validates a deep-link URI on Web via `RustMarkdownBridge.tryDispatchTerminalRpc`.
String? platformParseDeeplinkFfi(String rawUri) {
  final Map<String, dynamic>? resp =
      RustMarkdownBridge.tryDispatchTerminalRpc(<String, Object?>{
    _kRpcKeyType: _kRpcTypeParseDeeplink,
    _kRpcKeyUri: rawUri,
  });
  if (resp == null) {
    return jsonEncode(const <String, Object?>{
      _kJsonKeyOk: false,
      _kJsonKeyError: _kErrWebDeeplinkParserUnavailable,
    });
  }
  return jsonEncode(resp);
}

/// Stub implementation of host filesystem read for `flm://open` on Web (`D-04`).
Future<String> platformReadDeepLinkFile(
  String filePath, {
  required String? workspaceRoot,
}) =>
    Future<String>.error(
      UnsupportedError(
        '$_kErrWebDirectFsReadPrefix$filePath$_kErrWebDirectFsReadSuffix',
      ),
    );

/// Returns `0` on Web where direct host file stat is unavailable.
int platformTryStatRegularFileBytes(String pathOrUri) => 0;
