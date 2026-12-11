import 'dart:convert';
import 'dart:ffi' as ffi;
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../utils/platform_utils.dart';
import 'flm_native_library.dart';

typedef _CleanSpeechNative = ffi.Size Function(
  ffi.Pointer<ffi.Uint8> rawPtr,
  ffi.Size rawLen,
);
typedef _CleanSpeechDart = int Function(
  ffi.Pointer<ffi.Uint8> rawPtr,
  int rawLen,
);
typedef _LastCleanedSpeechPtrNative = ffi.Pointer<ffi.Uint8> Function();
typedef _LastCleanedSpeechPtrDart = ffi.Pointer<ffi.Uint8> Function();

abstract final class _TtsConstants {
  static const String channelName = 'flutter_tts';
  static const String methodSpeak = 'speak';
  static const String methodStop = 'stop';
  static const String macosTtsBinary = 'say';
  static const String linuxTtsBinary = 'spd-say';
  static const String linuxWaitFlag = '-w';
  static const String linuxCancelFlag = '-C';
  static const String linuxEspeakNgBinary = 'espeak-ng';
  static const String linuxEspeakBinary = 'espeak';
  static const String endOfOptionsFlag = '--';
  static const String windowsPowerShellBinary = 'powershell.exe';
  static const String flagNoProfile = '-NoProfile';
  static const String flagNonInteractive = '-NonInteractive';
  static const String flagCommand = '-Command';
  static const double defaultRate = 1.0;

  static String windowsTtsScriptForRate(double rate) {
    final int sapiRate =
        ((rate.clamp(0.5, 2.0) - 1.0) * 10.0).round().clamp(-10, 10);
    return 'Add-Type -AssemblyName System.Speech; '
        '\$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; '
        '\$s.Rate = $sapiRate; '
        '\$s.Speak([Console]::In.ReadToEnd())';
  }
}

const MethodChannel _flutterTtsChannel = MethodChannel(
  _TtsConstants.channelName,
);

Process? _activeFallbackProcess;
bool _activeFallbackUsedSpdSay = false;
double? _lastSentChannelRate;
bool _speechFfiLookupAttempted = false;
_CleanSpeechDart? _cleanSpeechFn;
_LastCleanedSpeechPtrDart? _lastCleanedSpeechPtrFn;

bool _isTestEnvironment() => PlatformUtils.isTestEnvironment;

void _ensureSpeechFfiLoaded() {
  if (_speechFfiLookupAttempted) {
    return;
  }
  _speechFfiLookupAttempted = true;

  final String? explicitPath =
      Platform.environment[NativeFfiConstants.envLibFlmFfiPath];
  if (_isTestEnvironment() && (explicitPath == null || explicitPath.isEmpty)) {
    return;
  }

  try {
    final ffi.DynamicLibrary dylib = FlmNativeLibrary.instance.dynamicLibrary;
    _cleanSpeechFn = dylib.lookupFunction<_CleanSpeechNative, _CleanSpeechDart>(
      NativeFfiConstants.symbolCleanSpeech,
    );
    _lastCleanedSpeechPtrFn = dylib
        .lookupFunction<_LastCleanedSpeechPtrNative, _LastCleanedSpeechPtrDart>(
      NativeFfiConstants.symbolLastCleanedSpeechPtr,
    );
  } catch (err, stackTrace) {
    debugPrint(
      '[TtsService] Native speech cleaner symbol lookup failed: $err\n$stackTrace',
    );
  }
}

/// Sanitizes [raw] assistant text via the Rust `flm_ffi_clean_text_for_speech` C-ABI symbol
/// when `libflm_ffi` is loaded, or returns `null` when native FFI is unavailable (`L150.E.3`).
String? platformCleanTextForSpeechFfi(String raw) {
  _ensureSpeechFfiLoaded();
  final _CleanSpeechDart? cleanFn = _cleanSpeechFn;
  final _LastCleanedSpeechPtrDart? ptrFn = _lastCleanedSpeechPtrFn;
  if (cleanFn == null || ptrFn == null) {
    return null;
  }
  if (raw.isEmpty) {
    return '';
  }
  final Uint8List rawBytes = utf8.encode(raw);
  final ffi.Pointer<ffi.Uint8> buf =
      FlmNativeLibrary.instance.malloc(rawBytes.length + 1);
  try {
    buf.asTypedList(rawBytes.length).setAll(0, rawBytes);
    buf[rawBytes.length] = 0;
    final int cleanedLen = cleanFn(buf, rawBytes.length);
    if (cleanedLen <= 0) {
      return '';
    }
    final ffi.Pointer<ffi.Uint8> cleanedPtr = ptrFn();
    return utf8.decode(
      cleanedPtr.asTypedList(cleanedLen),
      allowMalformed: true,
    );
  } finally {
    FlmNativeLibrary.instance.free(buf);
  }
}

bool _hasNoTestMockHandler() {
  if (!_isTestEnvironment()) {
    return false;
  }
  try {
    final dynamic messenger = ServicesBinding.instance.defaultBinaryMessenger;
    return messenger.checkMockMessageHandler(_TtsConstants.channelName, null) ==
        true;
  } on Object catch (e, st) {
    debugPrint('[TtsServiceIO] checkMockMessageHandler fallback: $e\n$st');
    return true;
  }
}

void _killActiveFallbackProcess() {
  final proc = _activeFallbackProcess;
  final bool wasSpdSay = _activeFallbackUsedSpdSay;
  _activeFallbackUsedSpdSay = false;
  if (proc != null) {
    proc.kill();
    _activeFallbackProcess = null;
  }
  if (wasSpdSay && Platform.isLinux && !_isTestEnvironment()) {
    try {
      Process.runSync(
        _TtsConstants.linuxTtsBinary,
        const <String>[_TtsConstants.linuxCancelFlag],
      );
    } catch (err) {
      debugPrint('[TtsServiceIO] spd-say cancel skipped: $err');
    }
  }
}

Future<void> platformSpeakText(String text, {double rate = 1.0}) async {
  _killActiveFallbackProcess();
  if (_hasNoTestMockHandler()) {
    return;
  }
  final double clampedRate = rate.clamp(0.25, 4.0);
  try {
    final bool needsRateUpdate = _lastSentChannelRate != null
        ? (_lastSentChannelRate! - clampedRate).abs() > 0.01
        : (clampedRate - _TtsConstants.defaultRate).abs() > 0.01;
    if (needsRateUpdate) {
      try {
        await _flutterTtsChannel.invokeMethod<dynamic>(
          'setSpeechRate',
          clampedRate,
        );
        _lastSentChannelRate = clampedRate;
      } catch (rateErr) {
        debugPrint(
            '[TtsServiceIO] setSpeechRate optional call ignored: $rateErr');
      }
    }
    await _flutterTtsChannel.invokeMethod<dynamic>(
      _TtsConstants.methodSpeak,
      text,
    );
  } catch (e, st) {
    if (_isTestEnvironment()) {
      return;
    }
    debugPrint(
      '[TtsServiceIO] flutter_tts speak channel failed, falling back to OS TTS: $e\n$st',
    );
    try {
      if (Platform.isMacOS) {
        final int wpm = (180.0 * clampedRate.clamp(0.5, 2.5)).round();
        final proc = await Process.start(_TtsConstants.macosTtsBinary, <String>[
          '-r',
          '$wpm',
          text,
        ]);
        _activeFallbackProcess = proc;
        await proc.exitCode;
        if (identical(_activeFallbackProcess, proc)) {
          _activeFallbackProcess = null;
        }
      } else if (Platform.isLinux) {
        await _speakLinuxFallback(text, clampedRate);
      } else if (Platform.isWindows) {
        final proc = await Process.start(
          _TtsConstants.windowsPowerShellBinary,
          <String>[
            _TtsConstants.flagNoProfile,
            _TtsConstants.flagNonInteractive,
            _TtsConstants.flagCommand,
            _TtsConstants.windowsTtsScriptForRate(clampedRate),
          ],
        );
        _activeFallbackProcess = proc;
        proc.stdin.write(text);
        await proc.stdin.close();
        await proc.exitCode;
        if (identical(_activeFallbackProcess, proc)) {
          _activeFallbackProcess = null;
        }
      }
    } catch (fallbackErr, fallbackSt) {
      debugPrint(
        '[TtsServiceIO] OS TTS fallback failed: $fallbackErr\n$fallbackSt',
      );
    }
  }
}

Future<void> _speakLinuxFallback(String text, double rate) async {
  final int spdRate =
      ((rate.clamp(0.5, 2.0) - 1.0) * 100.0).round().clamp(-100, 100);
  final int espeakWpm = (175.0 * rate.clamp(0.5, 2.5)).round();
  final List<(String, List<String>, bool)> candidates =
      <(String, List<String>, bool)>[
    (
      _TtsConstants.linuxTtsBinary,
      <String>[
        _TtsConstants.linuxWaitFlag,
        '-r',
        '$spdRate',
        _TtsConstants.endOfOptionsFlag,
        text,
      ],
      true,
    ),
    (
      _TtsConstants.linuxEspeakNgBinary,
      <String>['-s', '$espeakWpm', _TtsConstants.endOfOptionsFlag, text],
      false,
    ),
    (
      _TtsConstants.linuxEspeakBinary,
      <String>['-s', '$espeakWpm', _TtsConstants.endOfOptionsFlag, text],
      false,
    ),
  ];
  for (final (String bin, List<String> args, bool isSpdSay) in candidates) {
    try {
      final Process proc = await Process.start(bin, args);
      _activeFallbackProcess = proc;
      _activeFallbackUsedSpdSay = isSpdSay;
      final int code = await proc.exitCode;
      if (identical(_activeFallbackProcess, proc)) {
        _activeFallbackProcess = null;
        _activeFallbackUsedSpdSay = false;
      }
      if (code == 0) {
        return;
      }
    } catch (err) {
      debugPrint('[TtsServiceIO] Linux TTS candidate $bin unavailable: $err');
    }
  }
}

Future<void> platformStopSpeaking() async {
  _killActiveFallbackProcess();
  if (_hasNoTestMockHandler()) {
    return;
  }
  try {
    await _flutterTtsChannel.invokeMethod<dynamic>(_TtsConstants.methodStop);
  } catch (e, st) {
    if (_isTestEnvironment()) {
      return;
    }
    debugPrint('[TtsServiceIO] platformStopSpeaking failed: $e\n$st');
  }
}
