import 'dart:async' show unawaited;
import 'dart:convert' show jsonDecode, jsonEncode;

import 'package:flutter/foundation.dart'
    show debugPrint, kIsWeb, visibleForTesting;
import 'package:flutter/services.dart'
    show MethodCall, MethodChannel, MissingPluginException;
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../core/markdown/rust_markdown_bridge.dart';
import '../core/router/app_router.dart';
import '../core/services/workspace_service_models.dart'
    show defaultSandboxWorkspaceRoot;
import '../core/startup/app_startup_controller.dart';
import '../features/composer/providers/composer_provider.dart';
import '../features/project/models/project_workspace.dart';
import '../features/project/providers/project_provider.dart';
import '../features/settings/providers/settings_provider.dart';
import '../features/studio/models/artifact.dart';
import '../features/studio/models/studio_tab.dart';
import '../features/studio/providers/studio_provider.dart';
import 'deeplink_ffi_stub.dart' if (dart.library.io) 'deeplink_ffi_io.dart';
import 'deeplink_security_policy.dart';

/// Canonical scheme for ferrisLM deep links (`L84.I.3`).
const String kFlmDeepLinkScheme = 'flm';

/// Deep-link route hosts (`L84.I.3`).
const String kDeepLinkHostChat = 'chat';
const String kDeepLinkHostOpen = 'open';
const String kDeepLinkHostPreset = 'preset';

/// Deep-link query parameter keys (`L84.I.3`).
const String kDeepLinkParamPrompt = 'prompt';
const String kDeepLinkParamFile = 'file';
const String kDeepLinkParamLine = 'line';
const String kDeepLinkParamId = 'id';

/// Maximum allowed byte/character length for an `flm://` URI.
const int kMaxDeepLinkUriLength = 4096;

/// Maximum allowed character length for a preset identifier.
const int kMaxPresetIdLength = 128;

/// Maximum allowed character length for a chat prompt in `flm://chat`.
const int kMaxDeepLinkPromptLength = 2048;

/// Maximum allowed character length for a single path component in `flm://open`.
const int kMaxPathComponentLength = 255;

const String _kFfiJsonKeyOk = 'ok';
const String _kFfiJsonKeyError = 'error';
const String _kFfiJsonKeyDeeplink = 'deeplink';
const String _kFfiJsonKeyKind = 'kind';
const String _kRpcKeyType = 'type';
const String _kRpcTypeParseDeeplink = 'parse_deeplink';
const String _kRpcKeyUri = 'uri';
const String _kColon = ':';
const String _kSourceArtifactIdPrefix = 'source:';
const String _kExceptionPrefix = 'DeepLinkFormatException(';
const String _kExceptionUriInfix = ', uri: ';
const String _kExceptionSuffix = ')';
const String _kErrFfiFallback = 'Deep link validation failed in Rust';
const String _kErrFfiUnavailable =
    'Native Rust deep-link parser (flm_ffi_parse_deeplink) is unavailable';
const String _kErrMissingWorkspaceRoot =
    'Cannot open deep-link file without an active configured workspace root';
const String _kErrWorkspaceRootFilesystemRoot =
    'Configured workspace root must not be a filesystem, drive, or UNC share root';
const String _kErrSensitivePathPrefix =
    'Refusing to open sensitive system or credential path: ';
const String _kErrUnknownKindPrefix = 'Unknown kind ';
const String _kErrOpenFileReadPrefix = 'Failed to read file "';
const String _kErrOpenFileReadMid = '": ';
const String _kLogTryParsePrefix = '[DeepLinkService] tryParse(';
const String _kLogHandleUriPrefix = '[DeepLinkService] handleUri(';
const String _kLogOpenFileFailedPrefix = '[DeepLinkService] openFile(';
const String _kLogFailedMid = ') failed: ';
const String _kNewline = '\n';

/// Callback signature reading a validated in-workspace regular source file for `flm://open`.
typedef DeepLinkFileReader = Future<String> Function(
  String filePath, {
  required String? workspaceRoot,
});

/// Exception thrown when an `flm://` deep-link URI fails parsing or security validation.
class DeepLinkFormatException implements Exception {
  final String message;
  final String rawUri;
  final bool isParserUnavailable;

  const DeepLinkFormatException(
    this.message, {
    required this.rawUri,
    this.isParserUnavailable = false,
  });

  @override
  String toString() =>
      '$_kExceptionPrefix$message$_kExceptionUriInfix$rawUri$_kExceptionSuffix';
}

/// Strongly-typed representation of a validated `flm://` deep link (`L84.I.3`, `D-04`).
sealed class FlmDeepLink {
  const FlmDeepLink();

  /// Optional override for testing or custom native deeplink parser injection.
  @visibleForTesting
  static String? Function(String rawUri)? ffiDeeplinkParserOverride;

  /// Returns `true` when either [ffiDeeplinkParserOverride] or the native/WASM Rust parser is ready.
  static bool get isParserAvailable {
    final String? Function(String rawUri)? override = ffiDeeplinkParserOverride;
    if (override != null) {
      return override('flm://chat?prompt=probe') != null;
    }
    return _resolvePlatformOrWasmParser('flm://chat?prompt=probe') != null;
  }

  static String? _resolvePlatformOrWasmParser(String rawUri) {
    final String? nativeJson = platformParseDeeplinkFfi(rawUri);
    if (nativeJson != null) {
      return nativeJson;
    }
    final Map<String, dynamic>? wasmResp =
        RustMarkdownBridge.tryDispatchTerminalRpc(<String, Object?>{
      _kRpcKeyType: _kRpcTypeParseDeeplink,
      _kRpcKeyUri: rawUri,
    });
    if (wasmResp != null &&
        (wasmResp.containsKey(_kFfiJsonKeyOk) ||
            wasmResp.containsKey(_kFfiJsonKeyDeeplink))) {
      return jsonEncode(wasmResp);
    }
    return null;
  }

  /// Parses and validates a raw `flm://` URI string (`flm://chat`, `flm://open`, `flm://preset`)
  /// strictly via the Rust backend SSOT (`flm_ffi_parse_deeplink` -> `parse_flm_deeplink`, `D-04`).
  static FlmDeepLink parse(String rawUri) {
    final String? Function(String rawUri)? override = ffiDeeplinkParserOverride;
    final String? ffiResult = override != null
        ? override(rawUri)
        : _resolvePlatformOrWasmParser(rawUri);
    if (ffiResult == null) {
      throw DeepLinkFormatException(
        _kErrFfiUnavailable,
        rawUri: rawUri,
        isParserUnavailable: true,
      );
    }
    final Map<String, Object?> map =
        jsonDecode(ffiResult) as Map<String, Object?>;
    if (map[_kFfiJsonKeyOk] != true) {
      throw DeepLinkFormatException(
        (map[_kFfiJsonKeyError] as String?) ?? _kErrFfiFallback,
        rawUri: rawUri,
      );
    }
    final Map<String, Object?> dMap =
        map[_kFfiJsonKeyDeeplink] as Map<String, Object?>;
    final String kind = dMap[_kFfiJsonKeyKind] as String;
    return switch (kind) {
      kDeepLinkHostChat => FlmChatDeepLink(
          prompt: dMap[kDeepLinkParamPrompt] as String,
        ),
      kDeepLinkHostOpen => FlmOpenDeepLink(
          filePath: dMap[kDeepLinkParamFile] as String,
          line: (dMap[kDeepLinkParamLine] as num?)?.toInt(),
        ),
      kDeepLinkHostPreset => FlmPresetDeepLink(
          presetId: dMap[kDeepLinkParamId] as String,
        ),
      _ => throw DeepLinkFormatException(
          '$_kErrUnknownKindPrefix$kind',
          rawUri: rawUri,
        ),
    };
  }

  /// Attempts to parse `rawUri`, returning `null` if validation fails.
  static FlmDeepLink? tryParse(String rawUri) {
    try {
      return parse(rawUri);
    } on DeepLinkFormatException catch (err, stackTrace) {
      debugPrint(
        '$_kLogTryParsePrefix$rawUri$_kLogFailedMid$err$_kNewline$stackTrace',
      );
      return null;
    }
  }
}

/// Deep-link payload for `flm://chat?prompt=...`.
final class FlmChatDeepLink extends FlmDeepLink {
  final String prompt;

  const FlmChatDeepLink({required this.prompt});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is FlmChatDeepLink && other.prompt == prompt);

  @override
  int get hashCode => prompt.hashCode;
}

/// Deep-link payload for `flm://open?file=/abs/path&line=42`.
final class FlmOpenDeepLink extends FlmDeepLink {
  final String filePath;
  final int? line;

  const FlmOpenDeepLink({required this.filePath, this.line});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is FlmOpenDeepLink &&
          other.filePath == filePath &&
          other.line == line);

  @override
  int get hashCode => Object.hash(filePath, line);
}

/// Deep-link payload for `flm://preset?id=...`.
final class FlmPresetDeepLink extends FlmDeepLink {
  final String presetId;

  const FlmPresetDeepLink({required this.presetId});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is FlmPresetDeepLink && other.presetId == presetId);

  @override
  int get hashCode => presetId.hashCode;
}

/// Observable state tracked by [DeepLinkService] after routing a deep link.
class DeepLinkNavigationState {
  final FlmDeepLink? lastLink;
  final String? activeChatPrompt;
  final String? activeFilePath;
  final int? activeLine;
  final String? activePresetId;
  final int handledCount;
  final String? lastError;

  const DeepLinkNavigationState({
    this.lastLink,
    this.activeChatPrompt,
    this.activeFilePath,
    this.activeLine,
    this.activePresetId,
    this.handledCount = 0,
    this.lastError,
  });

  DeepLinkNavigationState copyWith({
    FlmDeepLink? lastLink,
    String? activeChatPrompt,
    String? activeFilePath,
    int? activeLine,
    bool clearActiveLine = false,
    String? activePresetId,
    int? handledCount,
    String? lastError,
    bool clearLastError = false,
  }) {
    return DeepLinkNavigationState(
      lastLink: lastLink ?? this.lastLink,
      activeChatPrompt: activeChatPrompt ?? this.activeChatPrompt,
      activeFilePath: activeFilePath ?? this.activeFilePath,
      activeLine: clearActiveLine ? null : (activeLine ?? this.activeLine),
      activePresetId: activePresetId ?? this.activePresetId,
      handledCount: handledCount ?? this.handledCount,
      lastError: clearLastError ? null : (lastError ?? this.lastError),
    );
  }
}

/// Resolves the active user-configured host workspace root for `flm://open` containment checks,
/// returning `null` when only the default in-memory placeholder workspace is active.
final Provider<String?> deepLinkWorkspaceRootProvider =
    Provider<String?>((Ref ref) {
  final ProjectWorkspace? activeProject =
      ref.watch(projectProvider).activeProject;
  if (activeProject == null ||
      activeProject.id == defaultSandboxWorkspaceRoot.id) {
    return null;
  }
  final String trimmed = activeProject.rootPath.trim();
  return trimmed.isEmpty ? null : trimmed;
});

const String _kDeepLinkChannelName = 'com.ferrislm.app/deeplink';
const String _kMethodOnDeepLink = 'onDeepLink';
const String _kMethodConsumeInitialDeepLink = 'consumeInitialDeepLink';

/// Maximum number of raw `flm://` URIs buffered while native Rust bootstrap is still running.
const int kMaxPendingColdStartDeepLinks = 16;

/// Service that parses and routes `flm://` deep links across the application (`L84.I.3`, `D-04`).
class DeepLinkService extends StateNotifier<DeepLinkNavigationState> {
  static final Set<DeepLinkService> _mountedInstances = <DeepLinkService>{};
  static DeepLinkService? _latestInstance;

  /// Latest mounted [DeepLinkService] instance, if any (used by cold-start runtime bootstrap).
  static DeepLinkService? get instance => _latestInstance;

  /// Flushes queued cold-start deep links across all mounted [DeepLinkService] instances.
  static Future<int> flushAllPendingRawDeepLinks() async {
    int total = 0;
    for (final DeepLinkService svc
        in List<DeepLinkService>.of(_mountedInstances)) {
      if (svc.mounted) {
        total += await svc.flushPendingRawDeepLinks();
      }
    }
    return total;
  }

  final Ref _ref;
  final DeepLinkFileReader _fileReader;
  final MethodChannel _platformChannel;
  final List<({String rawUri, String? workspaceRoot})> _pendingRawDeepLinks =
      <({String rawUri, String? workspaceRoot})>[];

  /// Pending cold-start raw URIs currently queued awaiting native Rust parser availability.
  List<String> get pendingRawDeepLinks => List<String>.unmodifiable(
        _pendingRawDeepLinks.map((e) => e.rawUri),
      );

  DeepLinkService(
    this._ref, {
    DeepLinkFileReader? fileReader,
    MethodChannel? platformChannel,
  })  : _fileReader = fileReader ?? platformReadDeepLinkFile,
        _platformChannel =
            platformChannel ?? const MethodChannel(_kDeepLinkChannelName),
        super(const DeepLinkNavigationState()) {
    _mountedInstances.add(this);
    _latestInstance = this;
    _ref.listen<bool>(
      appStartupProvider.select((s) => s.isBootstrapComplete),
      (bool? prev, bool next) {
        if (next && prev != true && mounted) {
          unawaited(flushPendingRawDeepLinks());
        }
      },
    );
    if (!kIsWeb) {
      _attachPlatformDeepLinkChannel();
    }
  }

  @override
  void dispose() {
    _mountedInstances.remove(this);
    if (identical(_latestInstance, this)) {
      _latestInstance =
          _mountedInstances.isNotEmpty ? _mountedInstances.last : null;
    }
    super.dispose();
  }

  void _enqueuePendingRawDeepLink(String rawUri, {String? workspaceRoot}) {
    final String trimmed = rawUri.trim();
    if (trimmed.isEmpty) return;
    if (_pendingRawDeepLinks.isNotEmpty &&
        _pendingRawDeepLinks.last.rawUri == trimmed &&
        _pendingRawDeepLinks.last.workspaceRoot == workspaceRoot) {
      return;
    }
    if (_pendingRawDeepLinks.length >= kMaxPendingColdStartDeepLinks) {
      _pendingRawDeepLinks.removeAt(0);
    }
    _pendingRawDeepLinks.add((rawUri: trimmed, workspaceRoot: workspaceRoot));
  }

  /// Handles an inbound OS / launch deep-link URI immediately when the native Rust parser is ready,
  /// or queues it deterministically in FIFO order until [flushPendingRawDeepLinks] runs after bootstrap.
  Future<FlmDeepLink?> handleOrQueueInboundUri(
    String rawUri, {
    String? workspaceRoot,
  }) async {
    final String trimmed = rawUri.trim();
    if (trimmed.isEmpty) return null;
    try {
      return await handleUri(trimmed, workspaceRoot: workspaceRoot);
    } on DeepLinkFormatException catch (err, st) {
      if (err.isParserUnavailable) {
        _enqueuePendingRawDeepLink(trimmed, workspaceRoot: workspaceRoot);
        return null;
      }
      debugPrint(
        '$_kLogHandleUriPrefix$trimmed$_kLogFailedMid$err$_kNewline$st',
      );
      rethrow;
    }
  }

  /// Drains queued cold-start `flm://` deep links once the native Rust parser becomes available.
  Future<int> flushPendingRawDeepLinks() async {
    if (_pendingRawDeepLinks.isEmpty || !mounted) {
      return 0;
    }
    if (!FlmDeepLink.isParserAvailable) {
      return 0;
    }
    final List<({String rawUri, String? workspaceRoot})> snapshot =
        List<({String rawUri, String? workspaceRoot})>.of(_pendingRawDeepLinks);
    _pendingRawDeepLinks.clear();
    int dispatched = 0;
    for (int i = 0; i < snapshot.length; i++) {
      if (!mounted) break;
      final ({String rawUri, String? workspaceRoot}) item = snapshot[i];
      try {
        await handleUri(item.rawUri, workspaceRoot: item.workspaceRoot);
        dispatched++;
      } on DeepLinkFormatException catch (err, st) {
        if (err.isParserUnavailable) {
          for (int rem = i; rem < snapshot.length; rem++) {
            _enqueuePendingRawDeepLink(
              snapshot[rem].rawUri,
              workspaceRoot: snapshot[rem].workspaceRoot,
            );
          }
          break;
        }
        debugPrint(
          '$_kLogHandleUriPrefix${item.rawUri}$_kLogFailedMid$err$_kNewline$st',
        );
      }
    }
    return dispatched;
  }

  void _attachPlatformDeepLinkChannel() {
    _platformChannel.setMethodCallHandler((MethodCall call) async {
      if (call.method == _kMethodOnDeepLink && call.arguments is String) {
        final String rawUri = (call.arguments as String).trim();
        if (rawUri.isNotEmpty && mounted) {
          try {
            await handleOrQueueInboundUri(rawUri);
          } on DeepLinkFormatException catch (err, st) {
            debugPrint(
              '$_kLogHandleUriPrefix$rawUri$_kLogFailedMid$err$_kNewline$st',
            );
          }
        }
      }
      return null;
    });
    unawaited(_consumePendingInitialDeepLink());
  }

  Future<void> _consumePendingInitialDeepLink() async {
    try {
      final String? initial = await _platformChannel.invokeMethod<String>(
        _kMethodConsumeInitialDeepLink,
      );
      if (initial != null && initial.trim().isNotEmpty && mounted) {
        await handleOrQueueInboundUri(initial.trim());
      }
    } on MissingPluginException {
      return;
    } on DeepLinkFormatException catch (err, st) {
      debugPrint(
        '$_kLogHandleUriPrefix$err$_kNewline$st',
      );
    } on Object catch (err, st) {
      debugPrint(
          '[DeepLinkService] initial deep-link check skipped: $err\n$st');
    }
  }

  /// Parses `rawUri` and navigates to the target chat, Studio source tab, or preset.
  ///
  /// Throws [DeepLinkFormatException] and records `lastError` when parsing or workspace
  /// security validation fails.
  Future<FlmDeepLink> handleUri(
    String rawUri, {
    String? workspaceRoot,
  }) async {
    try {
      final FlmDeepLink parsed = FlmDeepLink.parse(rawUri);
      await dispatch(parsed, workspaceRoot: workspaceRoot);
      return parsed;
    } on DeepLinkFormatException catch (err, stackTrace) {
      debugPrint(
        '$_kLogHandleUriPrefix$rawUri$_kLogFailedMid$err$_kNewline$stackTrace',
      );
      state = state.copyWith(lastError: err.message);
      rethrow;
    }
  }

  /// Dispatches an already-parsed [FlmDeepLink] to the router, studio, composer, and settings providers.
  ///
  /// For [FlmOpenDeepLink], fails closed with [DeepLinkFormatException] if [workspaceRoot] (or
  /// [deepLinkWorkspaceRootProvider]) is unset, if the target path touches a sensitive credential/system
  /// path, or if canonical path containment / regular-file verification fails.
  Future<void> dispatch(
    FlmDeepLink link, {
    String? workspaceRoot,
  }) async {
    switch (link) {
      case FlmChatDeepLink(:final prompt):
        _ref.read(routerProvider.notifier).openChat();
        _ref.read(composerProvider.notifier).updateText(prompt);
        state = state.copyWith(
          lastLink: link,
          activeChatPrompt: prompt,
          handledCount: state.handledCount + 1,
          clearLastError: true,
        );
      case FlmOpenDeepLink(:final filePath, :final line):
        final String? violation =
            DeepLinkSecurityPolicy.detectSensitivePathViolation(filePath);
        if (violation != null) {
          final DeepLinkFormatException secErr = DeepLinkFormatException(
            '$_kErrSensitivePathPrefix$violation',
            rawUri: filePath,
          );
          state = state.copyWith(lastError: secErr.message);
          throw secErr;
        }
        final String? effectiveWorkspaceRoot =
            (workspaceRoot != null && workspaceRoot.trim().isNotEmpty)
                ? workspaceRoot.trim()
                : _ref.read(deepLinkWorkspaceRootProvider);
        if (effectiveWorkspaceRoot == null ||
            effectiveWorkspaceRoot.trim().isEmpty) {
          final DeepLinkFormatException rootErr = DeepLinkFormatException(
            _kErrMissingWorkspaceRoot,
            rawUri: filePath,
          );
          state = state.copyWith(lastError: rootErr.message);
          throw rootErr;
        }
        if (DeepLinkSecurityPolicy.isFilesystemOrShareRoot(
          effectiveWorkspaceRoot,
        )) {
          final DeepLinkFormatException fsRootErr = DeepLinkFormatException(
            _kErrWorkspaceRootFilesystemRoot,
            rawUri: filePath,
          );
          state = state.copyWith(lastError: fsRootErr.message);
          throw fsRootErr;
        }
        final String resolvedContent;
        try {
          resolvedContent = await _fileReader(
            filePath,
            workspaceRoot: effectiveWorkspaceRoot,
          );
        } on DeepLinkFormatException catch (err) {
          state = state.copyWith(lastError: err.message);
          rethrow;
        } on Object catch (err, stackTrace) {
          debugPrint(
            '$_kLogOpenFileFailedPrefix$filePath$_kLogFailedMid$err$_kNewline$stackTrace',
          );
          final DeepLinkFormatException wrapped = DeepLinkFormatException(
            '$_kErrOpenFileReadPrefix$filePath$_kErrOpenFileReadMid$err',
            rawUri: filePath,
          );
          state = state.copyWith(lastError: wrapped.message);
          throw wrapped;
        }
        final String title = line != null ? '$filePath$_kColon$line' : filePath;
        final ArtifactRecord sourceArtifact = ArtifactRecord.initial(
          id: '$_kSourceArtifactIdPrefix$filePath',
          kind: ArtifactKind.codeSnippet,
          title: title,
          content: resolvedContent,
        );
        _ref.read(studioProvider.notifier).openArtifact(
              sourceArtifact,
              tab: StudioTab.source,
            );
        _ref.read(studioProvider.notifier).selectTab(StudioTab.source);
        _ref.read(routerProvider.notifier).openStudio();
        state = state.copyWith(
          lastLink: link,
          activeFilePath: filePath,
          activeLine: line,
          clearActiveLine: line == null,
          handledCount: state.handledCount + 1,
          clearLastError: true,
        );
      case FlmPresetDeepLink(:final presetId):
        await _ref.read(settingsProvider.notifier).setActivePreset(presetId);
        _ref.read(routerProvider.notifier).openChat();
        state = state.copyWith(
          lastLink: link,
          activePresetId: presetId,
          handledCount: state.handledCount + 1,
          clearLastError: true,
        );
    }
  }
}

/// Global Riverpod provider for [DeepLinkService] (`L84.I.3`).
final deepLinkServiceProvider =
    StateNotifierProvider<DeepLinkService, DeepLinkNavigationState>((ref) {
  return DeepLinkService(ref);
});
