import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../core/constants/string_constants.dart';
import '../../../core/services/tts_service.dart';
import '../../model/presentation/widgets/onboarding_svg_icons.dart';

export '../../../core/services/tts_service.dart' show TtsPlaybackSpeed;

class TtsReadAloudController extends ChangeNotifier {
  static const MethodChannel _flutterTtsChannel = MethodChannel(
    'com.ferrislm.app/flutter_tts',
  );
  static const MethodChannel _legacyFlutterTtsChannel = MethodChannel(
    'flutter_tts',
  );

  bool _isPlaying = false;
  bool get isPlaying => _isPlaying;

  int _activeSentenceIndex = -1;
  int get activeSentenceIndex => _activeSentenceIndex;

  TtsPlaybackSpeed _speed = TtsPlaybackSpeed.speed1_0;
  TtsPlaybackSpeed get speed => _speed;

  String _activeText = '';
  String get activeText => _activeText;

  void setText(String text) {
    _activeText = text.trim();
  }

  void setSpeed(TtsPlaybackSpeed newSpeed) {
    _speed = newSpeed;
    if (_isPlaying) {
      unawaited(_invokeSpeakOnChannel());
    }
    notifyListeners();
  }

  void play([String? text]) {
    if (text != null && text.trim().isNotEmpty) {
      _activeText = text.trim();
    }
    _isPlaying = true;
    _activeSentenceIndex = 0;
    unawaited(_invokeSpeakOnChannel());
    notifyListeners();
  }

  void pause() {
    _isPlaying = false;
    unawaited(_invokeStopOnChannel());
    notifyListeners();
  }

  void stop() {
    _isPlaying = false;
    _activeSentenceIndex = -1;
    unawaited(_invokeStopOnChannel());
    notifyListeners();
  }

  void updateHighlight(int sentenceIndex) {
    _activeSentenceIndex = sentenceIndex;
    notifyListeners();
  }

  Future<void> _invokeSpeakOnChannel() async {
    final String payloadText = _activeText.isNotEmpty
        ? _activeText
        : 'Reading sentence ${(_activeSentenceIndex >= 0 ? _activeSentenceIndex : 0) + 1}';
    try {
      await _flutterTtsChannel.invokeMethod<dynamic>(
        'speak',
        <String, Object>{
          'text': payloadText,
          'rate': _speed.value,
        },
      );
    } on MissingPluginException {
      try {
        await _legacyFlutterTtsChannel.invokeMethod<dynamic>(
          'speak',
          payloadText,
        );
      } catch (err) {
        debugPrint('Legacy TTS speak channel error: $err');
      }
    } catch (err) {
      debugPrint('TTS speak channel error: $err');
    }
  }

  Future<void> _invokeStopOnChannel() async {
    try {
      await _flutterTtsChannel.invokeMethod<dynamic>('stop');
    } on MissingPluginException {
      try {
        await _legacyFlutterTtsChannel.invokeMethod<dynamic>('stop');
      } catch (err) {
        debugPrint('Legacy TTS stop channel error: $err');
      }
    } catch (err) {
      debugPrint('TTS stop channel error: $err');
    }
  }
}

class TtsPlayerBar extends ConsumerWidget {
  final TtsReadAloudController? controller;

  const TtsPlayerBar({super.key, this.controller});

  String _resolveStatusLabel(
    TtsState ttsState,
    TtsReadAloudController? localCtrl,
  ) {
    if (ttsState.activeSentenceIndex >= 0) {
      final int idx1 = ttsState.activeSentenceIndex + 1;
      final int total = ttsState.activeSentences.length;
      final String? preview = ttsState.currentSentenceText;
      if (ttsState.isPaused) {
        return total > 0
            ? 'Paused ($idx1/$total)${preview != null && preview.isNotEmpty ? " · $preview" : ""}'
            : 'Paused sentence $idx1';
      }
      if (total > 1 && preview != null && preview.isNotEmpty) {
        return 'Reading sentence $idx1/$total · $preview';
      }
      return 'Reading sentence $idx1...';
    }
    if (localCtrl != null && localCtrl.activeSentenceIndex >= 0) {
      return 'Reading sentence ${localCtrl.activeSentenceIndex + 1}...';
    }
    return StringConstants.ttsVoiceReadAloudTitle;
  }

  List<Widget> _buildPlaybackButtons(
    TtsNotifier ttsNotifier,
    TtsReadAloudController? localCtrl, {
    required bool isPlaying,
    required bool useProvider,
  }) {
    return <Widget>[
      IconButton(
        key: const Key('tts_player_stop_button'),
        icon: const OnboardingSvgIcon(
          glyph: OnboardingSvgGlyph.cancel,
          fallbackIcon: Icons.stop,
          size: 18.0,
        ),
        tooltip: StringConstants.ttsStopTooltip,
        visualDensity: VisualDensity.compact,
        padding: EdgeInsets.zero,
        constraints: const BoxConstraints(
          minWidth: 36,
          minHeight: 36,
        ),
        onPressed: () {
          localCtrl?.stop();
          unawaited(ttsNotifier.stop());
        },
      ),
      IconButton(
        key: const Key('tts_player_play_pause_button'),
        icon: OnboardingSvgIcon(
          glyph:
              isPlaying ? OnboardingSvgGlyph.pause : OnboardingSvgGlyph.resume,
          fallbackIcon: isPlaying ? Icons.pause : Icons.play_arrow,
          size: 18.0,
          isHighlighted: isPlaying,
        ),
        tooltip: isPlaying
            ? StringConstants.ttsPauseTooltip
            : StringConstants.ttsResumeTooltip,
        visualDensity: VisualDensity.compact,
        padding: EdgeInsets.zero,
        constraints: const BoxConstraints(
          minWidth: 36,
          minHeight: 36,
        ),
        onPressed: () {
          if (isPlaying) {
            if (!useProvider) localCtrl?.pause();
            unawaited(ttsNotifier.pause());
          } else {
            if (!useProvider) localCtrl?.play();
            unawaited(ttsNotifier.resume());
          }
        },
      ),
    ];
  }

  Widget _buildSpeedDropdown(
    ThemeData theme,
    TtsNotifier ttsNotifier,
    TtsReadAloudController? localCtrl,
    TtsPlaybackSpeed activeSpeed, {
    required bool useProvider,
  }) {
    return DropdownButtonHideUnderline(
      child: DropdownButton<TtsPlaybackSpeed>(
        key: const Key('tts_player_speed_dropdown'),
        value: activeSpeed,
        isDense: true,
        onChanged: (TtsPlaybackSpeed? val) {
          if (val != null) {
            if (!useProvider) {
              localCtrl?.setSpeed(val);
            }
            ttsNotifier.setSpeed(val);
          }
        },
        items: TtsPlaybackSpeed.values.map((TtsPlaybackSpeed speed) {
          return DropdownMenuItem<TtsPlaybackSpeed>(
            value: speed,
            child: Text(
              speed.label,
              style: theme.textTheme.labelSmall?.copyWith(
                fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
              ),
            ),
          );
        }).toList(),
      ),
    );
  }

  Widget _buildBarContent(
    BuildContext context,
    WidgetRef ref,
    TtsState ttsState,
  ) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme colors = theme.colorScheme;
    final TtsNotifier ttsNotifier = ref.read(ttsProvider.notifier);
    final TtsReadAloudController? localCtrl = controller;

    final bool useProvider =
        ttsState.hasActiveSession || ttsState.lastSpokenText != null;
    final bool isPlaying =
        ttsState.isSpeaking || (localCtrl != null && localCtrl.isPlaying);
    final TtsPlaybackSpeed activeSpeed =
        useProvider || localCtrl == null ? ttsState.speed : localCtrl.speed;
    final String statusLabel = _resolveStatusLabel(ttsState, localCtrl);

    return Material(
      color: colors.surfaceContainer,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 2),
        decoration: BoxDecoration(
          border: Border(
            top: BorderSide(color: theme.dividerColor),
          ),
        ),
        child: Row(
          children: <Widget>[
            ..._buildPlaybackButtons(
              ttsNotifier,
              localCtrl,
              isPlaying: isPlaying,
              useProvider: useProvider,
            ),
            Expanded(
              child: Text(
                statusLabel,
                key: const Key('tts_player_status_label'),
                textAlign: TextAlign.center,
                maxLines: 1,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelSmall?.copyWith(
                  color: colors.onSurfaceVariant,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ),
            _buildSpeedDropdown(
              theme,
              ttsNotifier,
              localCtrl,
              activeSpeed,
              useProvider: useProvider,
            ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final TtsState ttsState = ref.watch(ttsProvider);
    final TtsReadAloudController? localCtrl = controller;
    if (localCtrl != null) {
      return ListenableBuilder(
        listenable: localCtrl,
        builder: (BuildContext ctx, Widget? _) =>
            _buildBarContent(ctx, ref, ttsState),
      );
    }
    return _buildBarContent(context, ref, ttsState);
  }
}
