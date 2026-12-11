import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show debugPrint;

import '../../../core/services/webgpu_worker_store_codec.dart';
import '../../../core/services/workspace_service_models.dart';
import '../presentation/widgets/state_export_import_types.dart';
import 'browser_config_storage.dart';
import 'flmstate_binary_web_bridge.dart';

/// Pure-Dart browser local state serializer, importer, and salvage engine for Web `.flmstate` bundles.
abstract final class WebStateBundleCodec {
  static const String bundleFormat = 'flmstate-web-v1';
  static const String browserConfigStorageKey = 'flm_browser_config_v1';
  static const String browserNativeDomainsStorageKey =
      'flm_browser_native_domains_v1';
  static const int _secondsPerDay = 86400;
  static const String _keyFiles = 'files';
  static const String _keyDirs = 'dirs';
  static const String _keyBinaryFiles = 'binary_files';
  static const String _kOctetStreamBase64Prefix =
      'data:application/octet-stream;base64,';
  static const int maxWorkspaceFiles = 2048;
  static const int maxWorkspaceFileChars = 4 * 1024 * 1024;
  static const int maxWorkspaceTotalChars = 32 * 1024 * 1024;

  /// Returns `true` when [relPath] refers to a credential/secret file that must be
  /// omitted from exports when `includeSecrets` is `false` (parity with Rust `is_secret_workspace_rel_path`).
  static bool isSecretWorkspaceRelativePath(String relPath) {
    final String lower = relPath.trim().toLowerCase();
    final int lastSep =
        math.max(lower.lastIndexOf('/'), lower.lastIndexOf(r'\'));
    final String base = lastSep < 0 ? lower : lower.substring(lastSep + 1);
    return base == '.env' ||
        base.startsWith('.env.') ||
        base == 'secrets.toml' ||
        base == 'agent.local.toml' ||
        base == 'keystore_vault.enc' ||
        base.endsWith('.enc.key') ||
        base.endsWith('.pem') ||
        base.endsWith('.key') ||
        base == 'id_ed25519' ||
        base == 'id_rsa';
  }

  /// Validates and normalizes a relative workspace path fail-closed (parity with Rust
  /// `validate_clean_box_vfs_relative_path`), rejecting empty strings, NUL bytes,
  /// backslashes, leading `/`, drive/scheme `:` prefixes, `.`, and `..` traversal segments.
  static String validateCleanWorkspaceRelativePath(String rawRel) {
    if (rawRel.isEmpty || rawRel.trim().isEmpty) {
      throw const FormatException('workspace_files path must not be empty.');
    }
    if (rawRel.contains('\u0000')) {
      throw const FormatException(
        'workspace_files path must not contain NUL bytes.',
      );
    }
    if (rawRel.contains(r'\')) {
      throw FormatException(
        'workspace_files path `$rawRel` must not contain backslashes.',
      );
    }
    if (rawRel.startsWith('/')) {
      throw FormatException(
        'workspace_files path `$rawRel` must be relative (leading `/` rejected).',
      );
    }
    final List<String> parts = rawRel.split('/');
    for (int idx = 0; idx < parts.length; idx++) {
      final String seg = parts[idx];
      if (seg.isEmpty || seg == '.' || seg == '..') {
        throw FormatException(
          'workspace_files path `$rawRel` contains forbidden empty, `.`, or `..` traversal segment.',
        );
      }
      if (idx == 0 && seg.contains(':')) {
        throw FormatException(
          'workspace_files path `$rawRel` must not contain drive or scheme prefix (`:`).',
        );
      }
    }
    return parts.join('/');
  }

  /// Serializes browser configuration, conversations, trajectories, and workspace files into `.flmstate` JSON bytes.
  static Uint8List exportBrowserState({
    BrowserConfigStorage storage = const BrowserConfigStorage(),
    int? trajectoryDays,
    bool includeAttachments = true,
    bool includeBoxVfsWorkspace = true,
    bool includeSecrets = false,
  }) {
    if (includeSecrets) {
      throw const FormatException(
        'Refusing plaintext flmstate-web-v1 export with includeSecrets=true; '
        'use an encrypted native archive to transfer secrets.',
      );
    }
    final Map<String, dynamic> configPayload = _readJsonMap(
      storage.read(browserConfigStorageKey),
    );
    final Map<String, dynamic> sanitizedConfig =
        _scrubConfigSecrets(configPayload);

    final Map<String, dynamic> convPayload = _filterConversationPayload(
      _readJsonMap(storage.read(WebGpuWorkerStoreCodec.webGpuStoreStorageKey)),
      trajectoryDays: trajectoryDays,
      includeAttachments: includeAttachments,
    );

    final Map<String, Object?> workspacePayload = includeBoxVfsWorkspace
        ? _buildExportWorkspacePayload(
            storage,
            includeSecrets: false,
          )
        : const <String, Object?>{};
    final Map<String, dynamic> nativeDomains = _readJsonMap(
      storage.read(browserNativeDomainsStorageKey),
    );

    final Map<String, Object?> envelope = <String, Object?>{
      'format': bundleFormat,
      'exported_at': DateTime.now().toUtc().toIso8601String(),
      'options': <String, Object?>{
        'trajectory_days': trajectoryDays,
        'include_attachments': includeAttachments,
        'include_box_vfs_workspace': includeBoxVfsWorkspace,
        'include_secrets': false,
      },
      'config': sanitizedConfig,
      'conversation_store': convPayload,
      'workspace_files': workspacePayload,
      if (nativeDomains.isNotEmpty) 'native_domains': nativeDomains,
    };

    return Uint8List.fromList(
      utf8.encode(const JsonEncoder.withIndent('  ').convert(envelope)),
    );
  }

  /// Imports a `.flmstate` archive (either Web JSON `flmstate-web-v1` or native Rust binary
  /// `FLMSTATE` v1) into browser storage under [policy].
  static StateImportSummary importBrowserState({
    required List<int> bytes,
    required StateImportPolicy policy,
    BrowserConfigStorage storage = const BrowserConfigStorage(),
  }) {
    if (FlmStateBinaryWebBridge.hasBinaryMagic(bytes)) {
      return _importNativeBinaryState(
        bytes: bytes,
        policy: policy,
        storage: storage,
      );
    }
    final String rawJson = utf8.decode(bytes);
    final Object? decoded = jsonDecode(rawJson);
    if (decoded is! Map<String, dynamic> || decoded['format'] != bundleFormat) {
      throw const FormatException(
        'Invalid or unsupported .flmstate archive format.',
      );
    }

    // Validate workspace_files upfront (fail-closed) before mutating any storage key.
    final Object? rawWorkspace = decoded['workspace_files'];
    final Object? rawOptions = decoded['options'];
    if (rawOptions is Map && rawOptions['include_secrets'] == true) {
      throw const FormatException(
        'Refusing unencrypted flmstate-web-v1 archive claiming include_secrets=true.',
      );
    }
    final bool archiveExcludedWorkspace =
        rawOptions is Map && rawOptions['include_box_vfs_workspace'] == false;
    final ({Map<String, String> files, Set<String> dirs})? parsedWorkspace =
        rawWorkspace is Map<String, dynamic>
            ? _parseAndValidateIncomingWorkspace(rawWorkspace)
            : (rawWorkspace == null
                ? null
                : throw const FormatException(
                    'Invalid workspace_files section in .flmstate archive.',
                  ));

    final bool replaceAll = policy == StateImportPolicy.replaceAll;
    int conversationsImported = 0;
    int scriptsRestored = 0;
    int permissionGrantsLoaded = 0;
    int workspaceFilesRestored = 0;

    final Object? rawConfig = decoded['config'];
    if (rawConfig is Map<String, dynamic>) {
      final Map<String, dynamic> nextConfig = replaceAll
          ? rawConfig
          : <String, dynamic>{
              ..._readJsonMap(storage.read(browserConfigStorageKey)),
              ...rawConfig,
            };
      if (nextConfig.isNotEmpty) {
        storage.write(browserConfigStorageKey, jsonEncode(nextConfig));
        permissionGrantsLoaded = 1;
      }
    }

    final Object? rawConvStore = decoded['conversation_store'];
    if (rawConvStore is Map<String, dynamic>) {
      final Map<String, dynamic> mergedStore = replaceAll
          ? rawConvStore
          : _mergeConversationStores(
              existing: _readJsonMap(
                storage.read(WebGpuWorkerStoreCodec.webGpuStoreStorageKey),
              ),
              incoming: rawConvStore,
            );
      final Object? convList = mergedStore['conversations'];
      if (convList is List) {
        conversationsImported = convList.length;
      }
      storage.write(
        WebGpuWorkerStoreCodec.webGpuStoreStorageKey,
        jsonEncode(mergedStore),
      );
    }

    if (parsedWorkspace != null && (!archiveExcludedWorkspace || replaceAll)) {
      final ({
        Map<String, String> files,
        Set<String> dirs,
        Set<String> binaryFiles,
      }) existingWs = replaceAll
          ? (
              files: <String, String>{},
              dirs: <String>{},
              binaryFiles: <String>{},
            )
          : _readCombinedWorkspaceSnapshot(storage);
      final Map<String, String> nextFiles = <String, String>{
        ...existingWs.files,
      };
      final Set<String> nextBinaryFiles = <String>{...existingWs.binaryFiles};
      parsedWorkspace.files.forEach((String k, String v) {
        if (v.startsWith(_kOctetStreamBase64Prefix)) {
          nextFiles[k] = v.substring(_kOctetStreamBase64Prefix.length);
          nextBinaryFiles.add(k);
        } else {
          nextFiles[k] = v;
        }
      });
      final List<String> nextDirs = <String>{
        ...existingWs.dirs,
        ...parsedWorkspace.dirs,
      }.toList()
        ..sort();
      final List<String> sortedBinaryFiles = nextBinaryFiles.toList()..sort();
      workspaceFilesRestored = parsedWorkspace.files.length;
      scriptsRestored = parsedWorkspace.files.keys
          .where((String k) => k.endsWith('.py') || k.endsWith('.sh'))
          .length;
      storage.write(
        kBrowserWorkspaceStorageKey,
        jsonEncode(<String, Object?>{
          _keyFiles: nextFiles,
          _keyDirs: nextDirs,
          if (sortedBinaryFiles.isNotEmpty) _keyBinaryFiles: sortedBinaryFiles,
        }),
      );
      storage.write(
        WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey,
        jsonEncode(nextFiles),
      );
    }

    final Object? rawNativeDomains = decoded['native_domains'];
    if (rawNativeDomains is Map<String, dynamic> &&
        rawNativeDomains.isNotEmpty) {
      final Map<String, dynamic> nextNative = replaceAll
          ? rawNativeDomains
          : <String, dynamic>{
              ..._readJsonMap(storage.read(browserNativeDomainsStorageKey)),
              ...rawNativeDomains,
            };
      storage.write(browserNativeDomainsStorageKey, jsonEncode(nextNative));
    }

    return StateImportSummary(
      conversationsImported: conversationsImported,
      timersRearmed: 0,
      scriptsRestored: scriptsRestored,
      permissionGrantsLoaded: permissionGrantsLoaded,
      checkpointsResumed: 0,
      workspaceFilesRestored: workspaceFilesRestored,
    );
  }

  static StateImportSummary _importNativeBinaryState({
    required List<int> bytes,
    required StateImportPolicy policy,
    required BrowserConfigStorage storage,
  }) {
    final DecodedNativeFlmStateBundle nativeBundle =
        FlmStateBinaryWebBridge.decodeNativeArchive(
      bytes: bytes,
      validateRelativePath: validateCleanWorkspaceRelativePath,
      maxFiles: maxWorkspaceFiles,
      maxFileChars: maxWorkspaceFileChars,
      maxTotalChars: maxWorkspaceTotalChars,
    );
    final bool replaceAll = policy == StateImportPolicy.replaceAll;
    if (nativeBundle.portableConfig.isNotEmpty) {
      final Map<String, dynamic> nextCfg = replaceAll
          ? nativeBundle.portableConfig
          : <String, dynamic>{
              ..._readJsonMap(storage.read(browserConfigStorageKey)),
              ...nativeBundle.portableConfig,
            };
      storage.write(browserConfigStorageKey, jsonEncode(nextCfg));
    }

    final Map<String, dynamic> mergedStore = replaceAll
        ? nativeBundle.conversationStore
        : _mergeConversationStores(
            existing: _readJsonMap(
              storage.read(WebGpuWorkerStoreCodec.webGpuStoreStorageKey),
            ),
            incoming: nativeBundle.conversationStore,
          );
    final int conversationsImported = (mergedStore['conversations'] is List)
        ? (mergedStore['conversations'] as List).length
        : 0;
    storage.write(
      WebGpuWorkerStoreCodec.webGpuStoreStorageKey,
      jsonEncode(mergedStore),
    );

    if (nativeBundle.archiveIncludedWorkspace || replaceAll) {
      final ({
        Map<String, String> files,
        Set<String> dirs,
        Set<String> binaryFiles,
      }) existingWs = replaceAll
          ? (
              files: <String, String>{},
              dirs: <String>{},
              binaryFiles: <String>{},
            )
          : _readCombinedWorkspaceSnapshot(storage);
      final Map<String, String> nextFiles = <String, String>{
        ...existingWs.files,
        ...nativeBundle.files,
      };
      final List<String> nextDirs = <String>{
        ...existingWs.dirs,
        ...nativeBundle.dirs,
      }.toList()
        ..sort();
      final List<String> nextBinaryFiles = <String>{
        ...existingWs.binaryFiles,
        ...nativeBundle.binaryFiles,
      }.toList()
        ..sort();
      storage.write(
        kBrowserWorkspaceStorageKey,
        jsonEncode(<String, Object?>{
          _keyFiles: nextFiles,
          _keyDirs: nextDirs,
          if (nextBinaryFiles.isNotEmpty) _keyBinaryFiles: nextBinaryFiles,
        }),
      );
      storage.write(
        WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey,
        jsonEncode(nextFiles),
      );
    }

    final Map<String, dynamic> existingNativeDomains = replaceAll
        ? <String, dynamic>{}
        : _readJsonMap(storage.read(browserNativeDomainsStorageKey));
    final Map<String, dynamic> mergedTimers = <String, dynamic>{
      if (existingNativeDomains['scheduled_timers'] is Map)
        ...Map<String, dynamic>.from(
          existingNativeDomains['scheduled_timers'] as Map,
        ),
      ...nativeBundle.scheduledTimers,
    };
    final Map<String, dynamic> mergedScripts = <String, dynamic>{
      if (existingNativeDomains['scheduled_scripts'] is Map)
        ...Map<String, dynamic>.from(
          existingNativeDomains['scheduled_scripts'] as Map,
        ),
      ...nativeBundle.scheduledScripts,
    };
    final List<dynamic> mergedGrants = <dynamic>[
      if (existingNativeDomains['permission_grants'] is List)
        ...(existingNativeDomains['permission_grants'] as List),
      ...nativeBundle.permissionGrants,
    ];
    final List<dynamic> mergedCheckpoints = <dynamic>[
      if (existingNativeDomains['generation_checkpoints'] is List)
        ...(existingNativeDomains['generation_checkpoints'] as List),
      ...nativeBundle.generationCheckpoints,
    ];
    if (mergedTimers.isNotEmpty ||
        mergedScripts.isNotEmpty ||
        mergedGrants.isNotEmpty ||
        mergedCheckpoints.isNotEmpty) {
      storage.write(
        browserNativeDomainsStorageKey,
        jsonEncode(<String, Object?>{
          'scheduled_timers': mergedTimers,
          'scheduled_scripts': mergedScripts,
          'permission_grants': mergedGrants,
          'generation_checkpoints': mergedCheckpoints,
        }),
      );
    }

    return StateImportSummary(
      conversationsImported: conversationsImported,
      timersRearmed: nativeBundle.timersCount,
      scriptsRestored: nativeBundle.scriptsCount,
      permissionGrantsLoaded: nativeBundle.permissionGrantsCount,
      checkpointsResumed: nativeBundle.checkpointsCount,
      workspaceFilesRestored: nativeBundle.files.length,
    );
  }

  /// Scans browser local storage (including `.corrupt` quarantined keys) and returns a recovery summary.
  static DeepStorageRecoverySummary recoverBrowserStorage({
    BrowserConfigStorage storage = const BrowserConfigStorage(),
  }) {
    final List<String> inspectedKeys = <String>[];
    final List<String> salvagedConfigKeys = <String>[];
    int conversationsRecovered = 0;
    int messagesRecovered = 0;

    for (final String key in const <String>[
      browserConfigStorageKey,
      '$browserConfigStorageKey.corrupt',
      WebGpuWorkerStoreCodec.webGpuStoreStorageKey,
      '${WebGpuWorkerStoreCodec.webGpuStoreStorageKey}.corrupt',
      kBrowserWorkspaceStorageKey,
      kBrowserWorkspaceCorruptStorageKey,
      WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey,
      '${WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey}.corrupt',
    ]) {
      final String? val = storage.read(key);
      if (val == null || val.isEmpty) continue;
      inspectedKeys.add(key);
      final Map<String, dynamic> parsed = _readJsonMap(val);
      if (key.startsWith(browserConfigStorageKey)) {
        for (final String cfgKey in parsed.keys) {
          if (!salvagedConfigKeys.contains(cfgKey)) {
            salvagedConfigKeys.add(cfgKey);
          }
        }
      } else if (key.startsWith(WebGpuWorkerStoreCodec.webGpuStoreStorageKey)) {
        final Object? convs = parsed['conversations'];
        if (convs is List) {
          conversationsRecovered += convs.length;
        }
        final Object? trajs = parsed['trajectories'];
        if (trajs is Map) {
          for (final Object? nodes in trajs.values) {
            if (nodes is List) {
              messagesRecovered += nodes.length;
            }
          }
        }
      }
    }

    return DeepStorageRecoverySummary(
      conversationsRecovered: conversationsRecovered,
      messagesRecovered: messagesRecovered,
      eventsRecovered: messagesRecovered,
      checkpointsRecovered: 0,
      configKeysSalvaged: salvagedConfigKeys,
      inspectedFiles: inspectedKeys,
      draftTextRecovered: false,
      ledgerRecovered: conversationsRecovered > 0,
    );
  }

  static ({
    Map<String, String> files,
    Set<String> dirs,
    Set<String> binaryFiles
  }) _readCombinedWorkspaceSnapshot(BrowserConfigStorage storage) {
    final Map<String, String> files = <String, String>{};
    final Set<String> dirs = <String>{};
    final Set<String> binaryFiles = <String>{};

    // Read worker/legacy flat map first so user File Browser edits in kBrowserWorkspaceStorageKey win.
    final Map<String, dynamic> workerMap = _readJsonMap(
      storage.read(WebGpuWorkerStoreCodec.webGpuWorkspaceStorageKey),
    );
    _absorbLooseWorkspaceMap(
      workerMap,
      files: files,
      dirs: dirs,
      binaryFiles: binaryFiles,
    );

    final Map<String, dynamic> browserMap = _readJsonMap(
      storage.read(kBrowserWorkspaceStorageKey),
    );
    _absorbLooseWorkspaceMap(
      browserMap,
      files: files,
      dirs: dirs,
      binaryFiles: binaryFiles,
    );

    return (files: files, dirs: dirs, binaryFiles: binaryFiles);
  }

  static void _absorbLooseWorkspaceMap(
    Map<String, dynamic> raw, {
    required Map<String, String> files,
    required Set<String> dirs,
    required Set<String> binaryFiles,
  }) {
    if (raw.isEmpty) return;
    final bool isStructured = raw[_keyFiles] is Map || raw[_keyDirs] is List;
    if (isStructured) {
      final Object? rawFiles = raw[_keyFiles];
      if (rawFiles is Map) {
        rawFiles.forEach((Object? k, Object? v) {
          if (k is String && v is String && k.isNotEmpty) {
            files[k] = v;
          }
        });
      }
      final Object? rawDirs = raw[_keyDirs];
      if (rawDirs is List) {
        for (final Object? item in rawDirs) {
          if (item is String && item.isNotEmpty) {
            dirs.add(item);
          }
        }
      }
      final Object? rawBin = raw[_keyBinaryFiles];
      if (rawBin is List) {
        for (final Object? item in rawBin) {
          if (item is String && item.isNotEmpty) {
            binaryFiles.add(item);
          }
        }
      }
      return;
    }
    raw.forEach((String k, dynamic v) {
      if (k.isNotEmpty && v is String) {
        files[k] = v;
      }
    });
  }

  static Map<String, Object?> _buildExportWorkspacePayload(
    BrowserConfigStorage storage, {
    required bool includeSecrets,
  }) {
    final ({
      Map<String, String> files,
      Set<String> dirs,
      Set<String> binaryFiles,
    }) combined = _readCombinedWorkspaceSnapshot(storage);
    final List<String> sortedKeys = combined.files.keys.toList()..sort();
    final Map<String, String> exportedFiles = <String, String>{};
    int totalChars = 0;
    for (final String rawKey in sortedKeys) {
      if (exportedFiles.length >= maxWorkspaceFiles) break;
      final String cleanKey;
      try {
        cleanKey = validateCleanWorkspaceRelativePath(rawKey);
      } on FormatException catch (err) {
        debugPrint(
          '[WebStateBundleCodec] Skipping invalid workspace file path `$rawKey` on export: $err',
        );
        continue;
      }
      if (!includeSecrets && isSecretWorkspaceRelativePath(cleanKey)) {
        continue;
      }
      final String rawContent = combined.files[rawKey]!;
      final String content = (combined.binaryFiles.contains(rawKey) ||
                  combined.binaryFiles.contains(cleanKey)) &&
              !rawContent.startsWith('data:')
          ? '$_kOctetStreamBase64Prefix$rawContent'
          : rawContent;
      if (content.length > maxWorkspaceFileChars ||
          totalChars + content.length > maxWorkspaceTotalChars) {
        continue;
      }
      totalChars += content.length;
      exportedFiles[cleanKey] = content;
    }
    final List<String> exportedDirs = <String>[];
    final List<String> sortedDirs = combined.dirs.toList()..sort();
    for (final String rawDir in sortedDirs) {
      if (exportedDirs.length >= maxWorkspaceFiles) break;
      try {
        exportedDirs.add(validateCleanWorkspaceRelativePath(rawDir));
      } on FormatException catch (err) {
        debugPrint(
          '[WebStateBundleCodec] Skipping invalid workspace dir path `$rawDir` on export: $err',
        );
        continue;
      }
    }
    return <String, Object?>{
      _keyFiles: exportedFiles,
      _keyDirs: exportedDirs,
    };
  }

  static ({Map<String, String> files, Set<String> dirs})
      _parseAndValidateIncomingWorkspace(Map<String, dynamic> rawWorkspace) {
    final Map<String, String> files = <String, String>{};
    final Set<String> dirs = <String>{};
    if (rawWorkspace.isEmpty) {
      return (files: files, dirs: dirs);
    }

    final bool isStructured = rawWorkspace.containsKey(_keyFiles) &&
            rawWorkspace[_keyFiles] is Map ||
        rawWorkspace.containsKey(_keyDirs) && rawWorkspace[_keyDirs] is List;
    int totalChars = 0;

    void addValidatedFile(Object? rawKey, Object? rawValue) {
      if (rawKey is! String || rawValue is! String) {
        throw const FormatException(
          'workspace_files entries must map string paths to string contents.',
        );
      }
      final String cleanRel = validateCleanWorkspaceRelativePath(rawKey);
      if (rawValue.length > maxWorkspaceFileChars) {
        throw FormatException(
          'workspace_files `$cleanRel` exceeds maximum allowed size ($maxWorkspaceFileChars chars).',
        );
      }
      totalChars += rawValue.length;
      if (totalChars > maxWorkspaceTotalChars) {
        throw const FormatException(
          'Cumulative workspace_files size exceeds maximum allowed limit.',
        );
      }
      files[cleanRel] = rawValue;
      if (files.length > maxWorkspaceFiles) {
        throw const FormatException(
          'workspace_files entry count exceeds maximum allowed limit ($maxWorkspaceFiles).',
        );
      }
    }

    if (isStructured) {
      final Object? rawFiles = rawWorkspace[_keyFiles];
      if (rawFiles != null) {
        if (rawFiles is! Map) {
          throw const FormatException(
            'workspace_files.files must be a JSON object.',
          );
        }
        rawFiles.forEach(addValidatedFile);
      }
      final Object? rawDirs = rawWorkspace[_keyDirs];
      if (rawDirs != null) {
        if (rawDirs is! List) {
          throw const FormatException(
            'workspace_files.dirs must be a JSON array.',
          );
        }
        for (final Object? item in rawDirs) {
          if (item is! String) {
            throw const FormatException(
              'workspace_files.dirs entries must be strings.',
            );
          }
          dirs.add(validateCleanWorkspaceRelativePath(item));
          if (dirs.length > maxWorkspaceFiles) {
            throw const FormatException(
              'workspace_files.dirs entry count exceeds maximum allowed limit ($maxWorkspaceFiles).',
            );
          }
        }
      }
    } else {
      rawWorkspace.forEach(addValidatedFile);
    }

    return (files: files, dirs: dirs);
  }

  static Map<String, dynamic> _readJsonMap(String? raw) {
    if (raw == null || raw.trim().isEmpty) {
      return <String, dynamic>{};
    }
    try {
      final Object? parsed = jsonDecode(raw);
      if (parsed is Map<String, dynamic>) {
        return Map<String, dynamic>.from(parsed);
      }
    } on FormatException {
      return <String, dynamic>{};
    }
    return <String, dynamic>{};
  }

  static Map<String, dynamic> _scrubConfigSecrets(Map<String, dynamic> config) {
    final Map<String, dynamic> copy = Map<String, dynamic>.from(config);
    final Object? rawToml = copy['toml_text'];
    if (rawToml is String && rawToml.isNotEmpty) {
      final List<String> cleanedLines = <String>[
        for (final String line in rawToml.split('\n'))
          if (!line.trimLeft().startsWith('server_auth_token') &&
              !line.trimLeft().startsWith('bearer_token') &&
              !line.trimLeft().startsWith('api_key'))
            line,
      ];
      copy['toml_text'] = cleanedLines.join('\n');
    }
    final Object? rawMcp = copy['mcp_json_text'];
    if (rawMcp is String && rawMcp.isNotEmpty) {
      final Map<String, dynamic> mcpMap = _readJsonMap(rawMcp);
      final Object? servers = mcpMap['mcpServers'];
      if (servers is Map<String, dynamic>) {
        final Map<String, dynamic> scrubbedServers = <String, dynamic>{};
        servers.forEach((String id, dynamic spec) {
          if (spec is Map<String, dynamic>) {
            final Map<String, dynamic> s = Map<String, dynamic>.from(spec)
              ..remove('auth_token');
            scrubbedServers[id] = s;
          } else {
            scrubbedServers[id] = spec;
          }
        });
        mcpMap['mcpServers'] = scrubbedServers;
        copy['mcp_json_text'] = jsonEncode(mcpMap);
      }
    }
    return copy;
  }

  static Map<String, dynamic> _filterConversationPayload(
    Map<String, dynamic> store, {
    required int? trajectoryDays,
    required bool includeAttachments,
  }) {
    if (trajectoryDays == 0) {
      return const <String, dynamic>{
        'conversations': <Object?>[],
        'trajectories': <String, Object?>{},
      };
    }
    final int? cutoffEpochSecs = trajectoryDays == null
        ? null
        : (DateTime.now().millisecondsSinceEpoch ~/ 1000) -
            (trajectoryDays * _secondsPerDay);
    final List<Map<String, dynamic>> keptConvs = <Map<String, dynamic>>[];
    final Set<String> keptIds = <String>{};
    final Object? rawConvs = store['conversations'];
    if (rawConvs is List) {
      for (final Object? entry in rawConvs) {
        if (entry is! Map) continue;
        final Map<String, dynamic> conv = Map<String, dynamic>.from(entry);
        final int updatedSecs = (conv['updated_at'] as num?)?.toInt() ?? 0;
        if (cutoffEpochSecs != null &&
            updatedSecs > 0 &&
            updatedSecs < cutoffEpochSecs) {
          continue;
        }
        final String? id = conv['id'] as String?;
        if (id != null && id.isNotEmpty) {
          keptIds.add(id);
          keptConvs.add(conv);
        }
      }
    }

    final Map<String, Object?> keptTrajs = <String, Object?>{};
    final Object? rawTrajs = store['trajectories'];
    if (rawTrajs is Map) {
      rawTrajs.forEach((Object? key, Object? nodes) {
        if (key is! String || !keptIds.contains(key) || nodes is! List) return;
        if (includeAttachments) {
          keptTrajs[key] = nodes;
        } else {
          keptTrajs[key] = <Map<String, dynamic>>[
            for (final Object? n in nodes)
              if (n is Map)
                <String, dynamic>{
                  ...Map<String, dynamic>.from(n),
                  'attachments': const <Object?>[],
                },
          ];
        }
      });
    }

    return <String, dynamic>{
      'conversations': keptConvs,
      'trajectories': keptTrajs,
      if (store['session_state'] != null)
        'session_state': store['session_state'],
    };
  }

  static Map<String, dynamic> _mergeConversationStores({
    required Map<String, dynamic> existing,
    required Map<String, dynamic> incoming,
  }) {
    final Map<String, Map<String, dynamic>> convById =
        <String, Map<String, dynamic>>{};
    for (final Object? item
        in (existing['conversations'] as List<dynamic>? ?? const <dynamic>[])) {
      if (item is Map && item['id'] is String) {
        convById[item['id'] as String] = Map<String, dynamic>.from(item);
      }
    }
    final Set<String> newerIncomingIds = <String>{};
    for (final Object? item
        in (incoming['conversations'] as List<dynamic>? ?? const <dynamic>[])) {
      if (item is! Map || item['id'] is! String) continue;
      final String id = item['id'] as String;
      final Map<String, dynamic> next = Map<String, dynamic>.from(item);
      final Map<String, dynamic>? prev = convById[id];
      final int prevUpdated = (prev?['updated_at'] as num?)?.toInt() ?? -1;
      final int nextUpdated = (next['updated_at'] as num?)?.toInt() ?? 0;
      if (prev == null || nextUpdated >= prevUpdated) {
        convById[id] = next;
        newerIncomingIds.add(id);
      }
    }

    final Map<String, dynamic> mergedTrajs = <String, dynamic>{};
    final Object? existingTrajs = existing['trajectories'];
    if (existingTrajs is Map) {
      existingTrajs.forEach((Object? k, Object? v) {
        if (k is String) mergedTrajs[k] = v;
      });
    }
    final Object? incomingTrajs = incoming['trajectories'];
    if (incomingTrajs is Map) {
      incomingTrajs.forEach((Object? k, Object? v) {
        if (k is String &&
            (newerIncomingIds.contains(k) || !mergedTrajs.containsKey(k))) {
          mergedTrajs[k] = v;
        }
      });
    }

    return <String, dynamic>{
      'conversations': convById.values.toList(growable: false),
      'trajectories': mergedTrajs,
      'session_state': incoming['session_state'] ?? existing['session_state'],
    };
  }
}
