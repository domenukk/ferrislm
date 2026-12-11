import 'dart:convert';
import 'dart:typed_data';

import '../../../core/utils/file_ingestion_helper.dart';

/// Decoded contents of a native binary `FLMSTATE` v1 archive imported into Web storage.
final class DecodedNativeFlmStateBundle {
  final Map<String, String> files;
  final Set<String> dirs;
  final Set<String> binaryFiles;
  final Map<String, dynamic> conversationStore;
  final Map<String, dynamic> portableConfig;
  final Map<String, dynamic> scheduledTimers;
  final Map<String, dynamic> scheduledScripts;
  final List<dynamic> permissionGrants;
  final List<dynamic> generationCheckpoints;
  final bool archiveIncludedWorkspace;
  final int timersCount;
  final int scriptsCount;
  final int permissionGrantsCount;
  final int checkpointsCount;

  const DecodedNativeFlmStateBundle({
    required this.files,
    required this.dirs,
    this.binaryFiles = const <String>{},
    required this.conversationStore,
    required this.portableConfig,
    this.scheduledTimers = const <String, dynamic>{},
    this.scheduledScripts = const <String, dynamic>{},
    this.permissionGrants = const <dynamic>[],
    this.generationCheckpoints = const <dynamic>[],
    required this.archiveIncludedWorkspace,
    required this.timersCount,
    required this.scriptsCount,
    required this.permissionGrantsCount,
    required this.checkpointsCount,
  });
}

/// Cross-format reader decoding native Rust `FLMSTATE` v1 binary archives on Web (`SEC-05`).
abstract final class FlmStateBinaryWebBridge {
  static const List<int> magicBytes = <int>[
    0x46, // F
    0x4C, // L
    0x4D, // M
    0x53, // S
    0x54, // T
    0x41, // A
    0x54, // T
    0x45, // E
  ];
  static const int headerByteLength = 52;
  static const int formatVersionPlain = 1;
  static const int formatVersionKeyEncrypted = 2;
  static const int formatVersionPassphraseEncrypted = 3;
  static const int maxDecompressedBytes = 64 * 1024 * 1024;
  static const int _rleEscapeByte = 0xFF;
  static const Set<String> _requiredManifestSections = <String>{
    'config',
    'trajectories',
    'timers',
    'tasks',
    'grants',
    'session',
  };

  /// Returns `true` when [bytes] begins with the 8-byte `FLMSTATE` binary header magic.
  static bool hasBinaryMagic(List<int> bytes) {
    if (bytes.length < magicBytes.length) return false;
    for (int i = 0; i < magicBytes.length; i++) {
      if ((bytes[i] & 0xFF) != magicBytes[i]) return false;
    }
    return true;
  }

  /// Verifies outer SHA-256, decompresses RLE payload, checks manifest invariants, and converts
  /// a native `FLMSTATE` v1 binary archive into Web storage structures.
  static DecodedNativeFlmStateBundle decodeNativeArchive({
    required List<int> bytes,
    required String Function(String rawRel) validateRelativePath,
    required int maxFiles,
    required int maxFileChars,
    required int maxTotalChars,
  }) {
    if (bytes.length < headerByteLength || !hasBinaryMagic(bytes)) {
      throw const FormatException(
        'Invalid .flmstate binary header (truncated or bad magic).',
      );
    }
    final Uint8List raw =
        bytes is Uint8List ? bytes : Uint8List.fromList(bytes);
    final ByteData header = ByteData.sublistView(raw, 0, headerByteLength);
    final int version = header.getUint32(8, Endian.little);
    if (version == formatVersionKeyEncrypted ||
        version == formatVersionPassphraseEncrypted) {
      throw FormatException(
        'Encrypted .flmstate archive (v$version) requires native vault or passphrase decryption.',
      );
    }
    if (version != formatVersionPlain) {
      throw FormatException(
        'Unsupported .flmstate format version: $version.',
      );
    }

    final int uncompressedLo = header.getUint32(12, Endian.little);
    final int uncompressedHi = header.getUint32(16, Endian.little);
    if (uncompressedHi != 0 || uncompressedLo > maxDecompressedBytes) {
      throw const FormatException(
        'Decompressed .flmstate payload exceeds maximum 64 MiB limit.',
      );
    }
    final int expectedLen = uncompressedLo;
    final Uint8List expectedSha = Uint8List.sublistView(raw, 20, 52);
    final Uint8List payload = Uint8List.sublistView(raw, headerByteLength);
    final Uint8List actualSha = ContentAddressing.computeSha256Bytes(payload);
    if (!_constantTimeEquals(actualSha, expectedSha)) {
      throw const FormatException(
        'SHA-256 integrity verification failed for .flmstate payload.',
      );
    }

    final Uint8List jsonBytes = _decompressRlePayload(payload, expectedLen);
    final Object? parsed = jsonDecode(utf8.decode(jsonBytes));
    if (parsed is! Map<String, dynamic>) {
      throw const FormatException('Invalid .flmstate bundle JSON document.');
    }

    _verifyManifestInvariants(parsed['manifest']);
    final ({
      Map<String, String> files,
      Set<String> dirs,
      Set<String> binaryFiles
    }) ws = _decodeBoxVfsWorkspace(
      parsed,
      validateRelativePath: validateRelativePath,
      maxFiles: maxFiles,
      maxFileChars: maxFileChars,
      maxTotalChars: maxTotalChars,
    );
    final Map<String, dynamic> convStore = _convertConversationsToWebStore(
      parsed['conversations'],
      parsed['session_state'],
    );
    final Object? rawConfig = parsed['config'];
    final Map<String, dynamic> portableConfig =
        rawConfig is Map<String, dynamic>
            ? <String, dynamic>{'portable_flm_config': rawConfig}
            : <String, dynamic>{};

    final Map<String, dynamic> scheduledTimers =
        parsed['scheduled_timers'] is Map
            ? Map<String, dynamic>.from(parsed['scheduled_timers'] as Map)
            : const <String, dynamic>{};
    final Map<String, dynamic> scheduledScripts =
        parsed['scheduled_scripts'] is Map
            ? Map<String, dynamic>.from(parsed['scheduled_scripts'] as Map)
            : const <String, dynamic>{};
    final List<dynamic> permissionGrants = parsed['permission_grants'] is List
        ? List<dynamic>.from(parsed['permission_grants'] as List)
        : const <dynamic>[];
    final List<dynamic> generationCheckpoints =
        parsed['generation_checkpoints'] is List
            ? List<dynamic>.from(parsed['generation_checkpoints'] as List)
            : const <dynamic>[];
    final int scriptFilesCount = ws.files.keys
        .where((String k) => k.endsWith('.py') || k.endsWith('.sh'))
        .length;

    return DecodedNativeFlmStateBundle(
      files: ws.files,
      dirs: ws.dirs,
      binaryFiles: ws.binaryFiles,
      conversationStore: convStore,
      portableConfig: portableConfig,
      scheduledTimers: scheduledTimers,
      scheduledScripts: scheduledScripts,
      permissionGrants: permissionGrants,
      generationCheckpoints: generationCheckpoints,
      archiveIncludedWorkspace: ws.files.isNotEmpty || ws.dirs.isNotEmpty,
      timersCount: scheduledTimers.length,
      scriptsCount: scheduledScripts.length + scriptFilesCount,
      permissionGrantsCount: permissionGrants.length,
      checkpointsCount: generationCheckpoints.length,
    );
  }

  static bool _constantTimeEquals(Uint8List a, Uint8List b) {
    if (a.length != b.length) return false;
    int diff = 0;
    for (int i = 0; i < a.length; i++) {
      diff |= a[i] ^ b[i];
    }
    return diff == 0;
  }

  static Uint8List _decompressRlePayload(Uint8List input, int expectedLen) {
    final BytesBuilder out = BytesBuilder(copy: false);
    int total = 0;
    int i = 0;
    while (i < input.length) {
      final int current = input[i];
      if (current == _rleEscapeByte) {
        if (i + 2 >= input.length) {
          throw const FormatException(
            'Corrupted .flmstate compressed stream (truncated RLE token).',
          );
        }
        final int count = input[i + 1];
        final int value = input[i + 2];
        total += count;
        if (total > maxDecompressedBytes) {
          throw const FormatException(
            'Decompressed .flmstate payload exceeds maximum 64 MiB limit.',
          );
        }
        if (count > 0) {
          out.add(Uint8List(count)..fillRange(0, count, value));
        }
        i += 3;
      } else {
        total += 1;
        if (total > maxDecompressedBytes) {
          throw const FormatException(
            'Decompressed .flmstate payload exceeds maximum 64 MiB limit.',
          );
        }
        out.addByte(current);
        i += 1;
      }
    }
    final Uint8List built = out.takeBytes();
    if (built.length != expectedLen) {
      throw FormatException(
        'Corrupted .flmstate payload length: expected $expectedLen bytes, got ${built.length}.',
      );
    }
    return built;
  }

  static const int _sha256HexLength = 64;

  static bool _isSha256Hex(String value) {
    if (value.length != _sha256HexLength) {
      return false;
    }
    for (int i = 0; i < value.length; i++) {
      final int cu = value.codeUnitAt(i);
      final bool isDigit = cu >= 0x30 && cu <= 0x39;
      final bool isUpper = cu >= 0x41 && cu <= 0x46;
      final bool isLower = cu >= 0x61 && cu <= 0x66;
      if (!isDigit && !isUpper && !isLower) {
        return false;
      }
    }
    return true;
  }

  static void _verifyManifestInvariants(Object? rawManifest) {
    if (rawManifest is! Map<String, dynamic>) {
      throw const FormatException('Missing manifest in .flmstate archive.');
    }
    if (rawManifest['includes_secrets'] == true) {
      throw const FormatException(
        'Refusing unencrypted .flmstate archive claiming includes_secrets=true.',
      );
    }
    final Object? digests = rawManifest['section_digests'];
    if (digests is! Map) {
      throw const FormatException(
        'Invalid .flmstate manifest: missing section digests.',
      );
    }
    for (final String requiredSection in _requiredManifestSections) {
      final Object? hex = digests[requiredSection];
      if (hex is! String || !_isSha256Hex(hex)) {
        throw FormatException(
          'Missing or invalid section digest `$requiredSection` in .flmstate manifest.',
        );
      }
    }
  }

  static ({
    Map<String, String> files,
    Set<String> dirs,
    Set<String> binaryFiles
  }) _decodeBoxVfsWorkspace(
    Map<String, dynamic> bundle, {
    required String Function(String rawRel) validateRelativePath,
    required int maxFiles,
    required int maxFileChars,
    required int maxTotalChars,
  }) {
    final Map<String, String> files = <String, String>{};
    final Set<String> dirs = <String>{};
    final Set<String> binaryFiles = <String>{};
    int totalChars = 0;

    final Object? rawFiles = bundle['box_vfs_files'];
    if (rawFiles != null) {
      if (rawFiles is! Map) {
        throw const FormatException('box_vfs_files must be a JSON object.');
      }
      rawFiles.forEach((Object? rawPath, Object? rawBytes) {
        if (rawPath is! String || rawBytes is! List) {
          throw const FormatException(
            'box_vfs_files entries must map paths to byte arrays.',
          );
        }
        final String cleanRel = validateRelativePath(rawPath);
        final Uint8List byteBuf = Uint8List(rawBytes.length);
        for (int i = 0; i < rawBytes.length; i++) {
          final Object? b = rawBytes[i];
          if (b is! int || b < 0 || b > 255) {
            throw FormatException('Invalid byte in box_vfs_files `$cleanRel`.');
          }
          byteBuf[i] = b;
        }
        final ({String encoded, bool isRawBinary}) encoded =
            _encodeWorkspaceBytesForBrowser(
          cleanRel,
          byteBuf,
        );
        if (encoded.encoded.length > maxFileChars) {
          throw FormatException(
            'box_vfs_files `$cleanRel` exceeds maximum allowed size.',
          );
        }
        totalChars += encoded.encoded.length;
        if (totalChars > maxTotalChars) {
          throw const FormatException(
            'Cumulative box_vfs_files size exceeds maximum allowed limit.',
          );
        }
        files[cleanRel] = encoded.encoded;
        if (encoded.isRawBinary) {
          binaryFiles.add(cleanRel);
        }
        if (files.length > maxFiles) {
          throw const FormatException(
            'box_vfs_files entry count exceeds maximum allowed limit.',
          );
        }
      });
    }

    final Object? rawDirs = bundle['box_vfs_dirs'];
    if (rawDirs != null) {
      if (rawDirs is! List) {
        throw const FormatException('box_vfs_dirs must be a JSON array.');
      }
      for (final Object? item in rawDirs) {
        if (item is! String) {
          throw const FormatException('box_vfs_dirs entries must be strings.');
        }
        dirs.add(validateRelativePath(item));
        if (dirs.length > maxFiles) {
          throw const FormatException(
            'box_vfs_dirs entry count exceeds maximum allowed limit.',
          );
        }
      }
    }
    return (files: files, dirs: dirs, binaryFiles: binaryFiles);
  }

  static ({String encoded, bool isRawBinary}) _encodeWorkspaceBytesForBrowser(
    String fileName,
    Uint8List bytes,
  ) {
    final String mime = FileIngestionHelper.detectMimeType(fileName);
    final bool isSvg =
        mime == 'image/svg+xml' || fileName.toLowerCase().endsWith('.svg');
    if (mime.startsWith('image/') && !isSvg) {
      return (
        encoded: 'data:$mime;base64,${base64Encode(bytes)}',
        isRawBinary: false,
      );
    }
    try {
      return (
        encoded: utf8.decode(bytes, allowMalformed: false),
        isRawBinary: false,
      );
    } on FormatException {
      return (encoded: base64Encode(bytes), isRawBinary: true);
    }
  }

  static Map<String, dynamic> _convertConversationsToWebStore(
    Object? rawConversations,
    Object? rawSessionState,
  ) {
    final List<Map<String, Object?>> summaries = <Map<String, Object?>>[];
    final Map<String, List<Map<String, Object?>>> trajectories =
        <String, List<Map<String, Object?>>>{};
    if (rawConversations is List) {
      for (final Object? entry in rawConversations) {
        if (entry is! Map) continue;
        final String? convId =
            (entry['conversation_id'] ?? entry['id']) as String?;
        if (convId == null || convId.isEmpty) continue;
        final List<Map<String, Object?>> orderedNodes = _linearizeActiveBranch(
          entry['nodes'],
          entry['cursor'] as String?,
          entry['root'] as String?,
        );
        summaries.add(<String, Object?>{
          'id': convId,
          'title': (entry['title'] as String?) ?? 'New Conversation',
          'created_at': (entry['created_at'] as num?)?.toInt() ?? 0,
          'updated_at': (entry['updated_at'] as num?)?.toInt() ?? 0,
          'message_count': orderedNodes.length,
          'active_branch':
              (entry['active_branch_override'] as String?) ?? 'main',
          'preset': (entry['preset'] as String?) ?? 'assistant',
        });
        trajectories[convId] = orderedNodes;
      }
    }
    return <String, dynamic>{
      'conversations': summaries,
      'trajectories': trajectories,
      if (rawSessionState is Map)
        'session_state': Map<String, dynamic>.from(rawSessionState),
    };
  }

  static List<Map<String, Object?>> _linearizeActiveBranch(
    Object? rawNodes,
    String? cursorId,
    String? rootId,
  ) {
    if (rawNodes is! Map || rawNodes.isEmpty) {
      return const <Map<String, Object?>>[];
    }
    final List<Map<dynamic, dynamic>> chain = <Map<dynamic, dynamic>>[];
    final Set<String> visited = <String>{};
    if (cursorId != null && rawNodes[cursorId] is Map) {
      String? curr = cursorId;
      while (curr != null && visited.add(curr)) {
        final Object? node = rawNodes[curr];
        if (node is! Map) break;
        chain.add(node);
        curr = node['parent'] as String?;
      }
      return chain.reversed.map(_convertNodeToWebTrajectoryRow).toList();
    }
    if (rootId != null && rawNodes[rootId] is Map) {
      String? curr = rootId;
      while (curr != null && visited.add(curr)) {
        final Object? node = rawNodes[curr];
        if (node is! Map) break;
        chain.add(node);
        final Object? children = node['children'];
        curr = (children is List && children.isNotEmpty)
            ? children.last as String?
            : null;
      }
    }
    return chain.map(_convertNodeToWebTrajectoryRow).toList();
  }

  static Map<String, Object?> _convertNodeToWebTrajectoryRow(
    Map<dynamic, dynamic> node,
  ) {
    final Map<dynamic, dynamic> msg = node['message'] is Map
        ? node['message'] as Map
        : const <dynamic, dynamic>{};
    final Map<dynamic, dynamic> meta =
        msg['meta'] is Map ? msg['meta'] as Map : const <dynamic, dynamic>{};
    return <String, Object?>{
      'id': (node['id'] ?? msg['id'] ?? '').toString(),
      'role': _normalizeRoleWire((msg['role'] ?? 'User').toString()),
      'content': msg['content'] is List ? msg['content'] : const <Object?>[],
      'created_at_secs': (node['created_at'] as num?)?.toInt(),
      'model': (meta['model'] ?? meta['model_id']) as String?,
      'execution_status': node['execution_status'],
      'attachments':
          node['attachments'] is List ? node['attachments'] : const <Object?>[],
      'sibling_branches': const <String>[],
      'active_sibling_index': 0,
      'tool_timings': node['tool_timings'] is List
          ? node['tool_timings']
          : const <Object?>[],
    };
  }

  static String _normalizeRoleWire(String raw) =>
      switch (raw.trim().toLowerCase()) {
        'system' => 'System',
        'assistant' => 'Assistant',
        'tool' => 'Tool',
        _ => 'User',
      };
}
