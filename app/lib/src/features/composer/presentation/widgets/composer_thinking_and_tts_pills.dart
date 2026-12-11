import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/composer_constants.dart';
import '../../../../core/services/backend_service_provider.dart';
import '../../../../core/services/tts_service.dart';
import '../../providers/composer_provider.dart';
import 'composer_toolbar.dart';

/// Builder helpers for TTS speaking pill and thinking mode selector pill in the composer toolbar.
abstract final class ComposerThinkingAndTtsPills {
  static Widget? buildTtsPill(WidgetRef ref) {
    if (!ref.watch(ttsProvider.select((s) => s.isSpeaking))) return null;
    return ComposerTtsSpeakingPill(
      onStop: () => ref.read(ttsProvider.notifier).stop(),
    );
  }

  static Widget buildThinkingPill(WidgetRef ref, ComposerState composer) {
    switch (ref.watch(backendCapsProvider)) {
      case AsyncData(:final value) when value.supportsReasoning:
        break;
      case AsyncData():
        return const SizedBox.shrink(
          key: Key(ComposerConstants.thinkingPillUnsupportedKey),
        );
      case AsyncError():
        return const SizedBox.shrink(
          key: Key(ComposerConstants.thinkingPillCapsUnavailableKey),
        );
      default:
        return const SizedBox.shrink(
          key: Key(ComposerConstants.thinkingPillCapsLoadingKey),
        );
    }
    return ComposerThinkingModePill(
      mode: composer.thinkingMode,
      onSelected: (selected) =>
          ref.read(composerProvider.notifier).setThinkingMode(selected),
    );
  }
}
