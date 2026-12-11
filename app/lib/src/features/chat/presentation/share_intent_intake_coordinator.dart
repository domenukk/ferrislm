import 'package:flutter/foundation.dart'
    show TargetPlatform, defaultTargetPlatform, kIsWeb;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/string_constants.dart';
import '../../../core/services/host_device_bridge.dart';
import '../../../core/utils/platform_utils.dart';
import '../../../services/deeplink_ffi_stub.dart'
    if (dart.library.io) '../../../services/deeplink_ffi_io.dart'
    show platformTryStatRegularFileBytes;
import '../../composer/models/attachment_item.dart';
import '../../composer/providers/composer_provider.dart';
import '../../platform/share_intake_sheet.dart';

/// Callback signature draining inbound OS `share_sheet_payload` events (`drain_share_sheet_intents`).
typedef ShareIntentEventsPoller
    = Future<HostBridgeResult<Map<Object?, Object?>>> Function();

/// Riverpod provider supplying the inbound OS share-intent poller (`D-02`).
final Provider<ShareIntentEventsPoller> shareIntentPollerProvider =
    Provider<ShareIntentEventsPoller>((Ref ref) {
  return () {
    final bool isSupportedShareTarget = !kIsWeb &&
        (PlatformUtils.isTestEnvironment ||
            defaultTargetPlatform == TargetPlatform.android ||
            defaultTargetPlatform == TargetPlatform.iOS);
    if (!isSupportedShareTarget) {
      return Future<HostBridgeResult<Map<Object?, Object?>>>.value(
        const HostBridgeUnavailable<Map<Object?, Object?>>(
          HostBridgeUnavailableReason.missingPlugin,
          method: ShareIntentIntakeConstants.drainShareSheetIntentsMethod,
        ),
      );
    }
    return const FlutterHostDeviceBridge().drainShareSheetIntents();
  };
});

/// Centralized wire keys, limits, MIME constants, and prompt templates for [`ShareIntentIntakeCoordinator`].
abstract final class ShareIntentIntakeConstants {
  static const String drainShareSheetIntentsMethod =
      StringConstants.methodDrainShareSheetIntents;
  static const String mobileEventsPollMethod =
      StringConstants.methodMobileEventsPoll;
  static const int maxSharedTextChars = 16384;
  static const int maxSharedUris = 10;
  static const String keyPendingAiIntents = 'pending_ai_intents';
  static const String keyIntentId = 'intent_id';
  static const String keyKind = 'kind';
  static const String keySelectedText = 'selected_text';
  static const String keyInstruction = 'instruction';
  static const String keySharedUris = 'shared_uris';
  static const String schemeHttp = 'http';
  static const String schemeHttps = 'https';
  static const String defaultImageMimeType = 'image/png';
  static const String defaultFileMimeType = 'application/octet-stream';
  static const String sharedAttachmentIdPrefix = 'shared_';
  static const String pathSeparator = '/';
  static const String windowsSeparator = r'\';
  static const String querySeparator = '?';
  static const String fragmentSeparator = '#';
  static const String extensionDot = '.';
  static const String paragraphSeparator = '\n\n';
  static const String logPrefix = '[ShareIntentIntakeCoordinator]';

  static const List<String> imageExtensions = <String>[
    '.png',
    '.jpg',
    '.jpeg',
    '.webp',
    '.gif',
    '.bmp',
    '.heic',
    '.heif',
    '.svg',
  ];

  static const Map<String, String> mimeByExtension = <String, String>{
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.webp': 'image/webp',
    '.gif': 'image/gif',
    '.bmp': 'image/bmp',
    '.heic': 'image/heic',
    '.heif': 'image/heif',
    '.svg': 'image/svg+xml',
    '.pdf': 'application/pdf',
    '.txt': 'text/plain',
    '.log': 'text/plain',
    '.md': 'text/markdown',
    '.markdown': 'text/markdown',
    '.json': 'application/json',
    '.csv': 'text/csv',
    '.html': 'text/html',
    '.htm': 'text/html',
    '.xml': 'application/xml',
    '.mp3': 'audio/mpeg',
    '.wav': 'audio/wav',
    '.m4a': 'audio/mp4',
    '.ogg': 'audio/ogg',
    '.flac': 'audio/flac',
    '.mp4': 'video/mp4',
    '.webm': 'video/webm',
    '.mov': 'video/quicktime',
    '.zip': 'application/zip',
  };

  static String fetchAndSummarizePrompt(Uri url) => 'Fetch and summarize $url';
  static String saveToProjectContextPrompt(Uri url) =>
      'Save to project context: $url';
  static String askAboutUrlPrompt(Uri url) => '$url\n\n';
  static String summarizeTextPrompt(String text) =>
      'Summarize the following:\n\n$text';
  static String explainFactCheckPrompt(String text) =>
      'Explain and fact-check the following:\n\n$text';
  static String createDocumentArtifactPrompt(String text) =>
      'Create a document artifact from the following:\n\n$text';
  static String importMediaPrompt(List<String> paths) =>
      'Import shared files into workspace: ${paths.join(", ")}';
  static String analyzeMediaPrompt(List<String> paths) =>
      'Analyze shared media: ${paths.join(", ")}';
}

/// Coordinates draining Android/iOS inbound `share_sheet_payload` intents, presenting
/// [`ShareIntakeSheet`], and routing the chosen action into [`ComposerNotifier`] (`D-02`).
class ShareIntentIntakeCoordinator {
  final Set<String> _handledIntentIds = <String>{};
  bool _isPolling = false;

  /// Polls pending share-sheet intents and presents [`ShareIntakeSheet`] for each unhandled share payload.
  Future<void> pollAndPresent({
    required BuildContext context,
    required WidgetRef ref,
  }) async {
    if (_isPolling || !context.mounted) {
      return;
    }
    _isPolling = true;
    try {
      final ShareIntentEventsPoller poller =
          ref.read(shareIntentPollerProvider);
      final HostBridgeResult<Map<Object?, Object?>> pollResult = await poller();
      if (pollResult is! HostBridgeValue<Map<Object?, Object?>> ||
          !context.mounted) {
        return;
      }
      final List<SharedPayload> payloads = _extractPayloads(pollResult.value);
      for (final SharedPayload payload in payloads) {
        if (!context.mounted) {
          break;
        }
        final Object? selection = await ShareIntakeSheet.show<Object>(
          context,
          payload: payload,
        );
        if (selection != null && context.mounted) {
          applySelectedAction(
            composer: ref.read(composerProvider.notifier),
            payload: payload,
            selection: selection,
          );
        }
      }
    } on Object catch (err, stackTrace) {
      debugPrint(
        '${ShareIntentIntakeConstants.logPrefix} poll failed: $err\n$stackTrace',
      );
    } finally {
      _isPolling = false;
    }
  }

  List<SharedPayload> _extractPayloads(Map<Object?, Object?> wireMap) {
    final Object? rawIntents =
        wireMap[ShareIntentIntakeConstants.keyPendingAiIntents];
    if (rawIntents is! List<dynamic>) {
      return const <SharedPayload>[];
    }
    final List<SharedPayload> parsed = <SharedPayload>[];
    for (final Object? entry in rawIntents) {
      if (entry is! Map<Object?, Object?>) {
        continue;
      }
      final String kind =
          (entry[ShareIntentIntakeConstants.keyKind] ?? '').toString().trim();
      if (kind != AiIntentKind.shareSheetPayload.wireKey) {
        continue;
      }
      final String intentId =
          (entry[ShareIntentIntakeConstants.keyIntentId] ?? '')
              .toString()
              .trim();
      if (intentId.isNotEmpty && !_handledIntentIds.add(intentId)) {
        continue;
      }
      final SharedPayload? payload = parseWireShareIntent(entry);
      if (payload != null) {
        parsed.add(payload);
      }
    }
    return parsed;
  }

  /// Parses a single `share_sheet_payload` wire map into a typed [`SharedPayload`],
  /// enforcing `<= 16_384` chars on text and `<= 10` items on `shared_uris`.
  static SharedPayload? parseWireShareIntent(Map<Object?, Object?> entry) {
    final Object? rawUris = entry[ShareIntentIntakeConstants.keySharedUris];
    final List<String> uris = rawUris is List<dynamic>
        ? rawUris
            .map((Object? item) => (item ?? '').toString().trim())
            .where((String s) => s.isNotEmpty)
            .take(ShareIntentIntakeConstants.maxSharedUris)
            .toList(growable: false)
        : const <String>[];
    if (uris.isNotEmpty) {
      final bool allImages = uris.every(_hasImageExtension);
      return allImages ? SharedImages(uris) : SharedFiles(uris);
    }

    final String selectedText =
        (entry[ShareIntentIntakeConstants.keySelectedText] ?? '')
            .toString()
            .trim();
    final String instruction =
        (entry[ShareIntentIntakeConstants.keyInstruction] ?? '')
            .toString()
            .trim();
    final String rawEffectiveText =
        selectedText.isNotEmpty ? selectedText : instruction;
    if (rawEffectiveText.isEmpty) {
      return null;
    }
    final String effectiveText =
        rawEffectiveText.length > ShareIntentIntakeConstants.maxSharedTextChars
            ? rawEffectiveText.substring(
                0,
                ShareIntentIntakeConstants.maxSharedTextChars,
              )
            : rawEffectiveText;
    final Uri? maybeUrl = _tryParseSingleHttpUri(effectiveText);
    if (maybeUrl != null) {
      return SharedUrl(maybeUrl);
    }
    return SharedText(effectiveText);
  }

  static String _stripQueryAndFragment(String uriOrPath) {
    String clean = uriOrPath;
    final int qIdx = clean.indexOf(ShareIntentIntakeConstants.querySeparator);
    if (qIdx >= 0) {
      clean = clean.substring(0, qIdx);
    }
    final int fIdx =
        clean.indexOf(ShareIntentIntakeConstants.fragmentSeparator);
    if (fIdx >= 0) {
      clean = clean.substring(0, fIdx);
    }
    return clean;
  }

  static bool _hasImageExtension(String uriOrPath) {
    final String clean = _stripQueryAndFragment(uriOrPath).toLowerCase();
    return ShareIntentIntakeConstants.imageExtensions.any(clean.endsWith);
  }

  /// Infers an accurate MIME type from the file extension of [uriOrPath].
  static String inferMimeType(String uriOrPath, {required bool isImage}) {
    final String clean =
        _baseName(_stripQueryAndFragment(uriOrPath)).toLowerCase();
    final int dotIdx =
        clean.lastIndexOf(ShareIntentIntakeConstants.extensionDot);
    if (dotIdx >= 0) {
      final String ext = clean.substring(dotIdx);
      final String? matched = ShareIntentIntakeConstants.mimeByExtension[ext];
      if (matched != null) {
        return matched;
      }
    }
    return isImage
        ? ShareIntentIntakeConstants.defaultImageMimeType
        : ShareIntentIntakeConstants.defaultFileMimeType;
  }

  static Uri? _tryParseSingleHttpUri(String text) {
    if (text.contains(' ') || text.contains('\n') || text.contains('\t')) {
      return null;
    }
    final Uri? uri = Uri.tryParse(text);
    if (uri == null || uri.host.isEmpty) {
      return null;
    }
    if (uri.scheme != ShareIntentIntakeConstants.schemeHttp &&
        uri.scheme != ShareIntentIntakeConstants.schemeHttps) {
      return null;
    }
    return uri;
  }

  static String _readCurrentComposerText(ComposerNotifier composer) {
    String current = '';
    final void Function() unsubscribe = composer.addListener(
      (ComposerState s) {
        current = s.text;
      },
    );
    unsubscribe();
    return current;
  }

  static void _appendOrSetPromptText(ComposerNotifier composer, String prompt) {
    final String existing = _readCurrentComposerText(composer).trimRight();
    if (existing.isEmpty) {
      composer.updateText(prompt);
    } else {
      composer.updateText(
        '$existing${ShareIntentIntakeConstants.paragraphSeparator}$prompt',
      );
    }
  }

  /// Applies the user's selected [`ShareIntakeSheet`] action onto [`ComposerNotifier`],
  /// appending onto any existing composer draft instead of clobbering it.
  static void applySelectedAction({
    required ComposerNotifier composer,
    required SharedPayload payload,
    required Object selection,
  }) {
    switch (payload) {
      case SharedUrl(:final Uri url):
        if (selection is SharedUrlAction) {
          final String prompt = switch (selection) {
            SharedUrlAction.fetchAndSummarize =>
              ShareIntentIntakeConstants.fetchAndSummarizePrompt(url),
            SharedUrlAction.saveToProjectContext =>
              ShareIntentIntakeConstants.saveToProjectContextPrompt(url),
            SharedUrlAction.askAboutUrl =>
              ShareIntentIntakeConstants.askAboutUrlPrompt(url),
          };
          _appendOrSetPromptText(composer, prompt);
        }
      case SharedText(:final String text):
        if (selection is SharedTextAction) {
          final String prompt = switch (selection) {
            SharedTextAction.summarize =>
              ShareIntentIntakeConstants.summarizeTextPrompt(text),
            SharedTextAction.explainFactCheck =>
              ShareIntentIntakeConstants.explainFactCheckPrompt(text),
            SharedTextAction.createDocumentArtifact =>
              ShareIntentIntakeConstants.createDocumentArtifactPrompt(text),
          };
          _appendOrSetPromptText(composer, prompt);
        }
      case SharedFiles(:final List<String> paths):
        if (selection is SharedMediaAction) {
          _attachPathsAndPrompt(
            composer: composer,
            paths: paths,
            isImage: false,
            action: selection,
          );
        }
      case SharedImages(:final List<String> paths):
        if (selection is SharedMediaAction) {
          _attachPathsAndPrompt(
            composer: composer,
            paths: paths,
            isImage: true,
            action: selection,
          );
        }
    }
  }

  static void _attachPathsAndPrompt({
    required ComposerNotifier composer,
    required List<String> paths,
    required bool isImage,
    required SharedMediaAction action,
  }) {
    final Iterable<String> boundedPaths =
        paths.take(ShareIntentIntakeConstants.maxSharedUris);
    final List<String> effectivePaths = boundedPaths.toList(growable: false);
    for (int i = 0; i < effectivePaths.length; i++) {
      final String path = effectivePaths[i];
      final String baseName = _baseName(_stripQueryAndFragment(path));
      final String mimeType = inferMimeType(path, isImage: isImage);
      final int sizeBytes = platformTryStatRegularFileBytes(path);
      final String idSuffix =
          '${i}_${path.hashCode.abs().toRadixString(16)}_$baseName';
      composer.addAttachment(
        AttachmentItem(
          id: '${ShareIntentIntakeConstants.sharedAttachmentIdPrefix}$idSuffix',
          name: baseName,
          mimeType: mimeType,
          sizeBytes: sizeBytes,
          contentHash: path,
        ),
      );
    }
    final String prompt = switch (action) {
      SharedMediaAction.importToWorkspace =>
        ShareIntentIntakeConstants.importMediaPrompt(effectivePaths),
      SharedMediaAction.analyzeInNewTurn =>
        ShareIntentIntakeConstants.analyzeMediaPrompt(effectivePaths),
    };
    _appendOrSetPromptText(composer, prompt);
  }

  static String _baseName(String path) {
    final String normalized = path.replaceAll(
      ShareIntentIntakeConstants.windowsSeparator,
      ShareIntentIntakeConstants.pathSeparator,
    );
    final int sep =
        normalized.lastIndexOf(ShareIntentIntakeConstants.pathSeparator);
    if (sep >= 0 && sep + 1 < normalized.length) {
      return normalized.substring(sep + 1);
    }
    return path;
  }
}
