import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import '../../features/composer/models/attachment_item.dart';
import '../utils/file_ingestion_helper.dart';
import '../utils/platform_utils.dart';
import 'acoustic_vad_detector.dart';
import 'tts_service.dart';
import 'voice_dictation_service.dart';
import 'voice_transcript_accumulator.dart';

export 'acoustic_vad_detector.dart';

/// Error surfaced when the io build has no speech-to-text engine wired.
const String kIoVoiceDictationUnavailableMessage =
    'Voice dictation is unavailable in this build: no on-device speech-to-text engine is wired for this platform.';

abstract final class _VoiceDictationIoConstants {
  static const String channelName = 'com.ferrislm.app/voice_dictation';
  static const String methodStart = 'startRecording';
  static const String methodStop = 'stopRecording';
  static const String methodTranscribeWav = 'transcribeWav';
  static const String callbackTranscriptDelta = 'onTranscriptDelta';
  static const String callbackSessionEnded = 'onSessionEnded';
  static const String callbackPcmFrame = 'onPcmFrame';
  static const String callbackError = 'onError';
  static const String keyTranscript = 'transcript';
  static const String keyDiagnosticError = 'diagnosticError';
  static const String keyWavBytes = 'wavBytes';
  static const String keyWavPath = 'wavPath';
  static const String keyFilename = 'filename';
  static const String defaultRecordingFilename = 'voice_recording.wav';
}

const MethodChannel _voiceDictationChannel = MethodChannel(
  _VoiceDictationIoConstants.channelName,
);

/// Native IO implementation of [VoiceDictationService] wired with real-time [AcousticVadDetector]
/// for speech onset, reactive 6-bar waveform levels, hands-free TTS barge-in, and automatic silence endpointing (`L127.C.1`).
class IoVoiceDictationService implements VoiceDictationService {
  /// Optional process-wide callback invoked when hands-free barge-in is detected during TTS playback.
  static VoidCallback? onGlobalBargeInDetected;

  /// Optional process-wide callback invoked when automatic silence endpointing stops dictation.
  static VoidCallback? onGlobalSilenceEndpoint;

  static WeakReference<IoVoiceDictationService>? _activeServiceRef;

  static void _handleSpeakingStateChanged(bool speaking) {
    _activeServiceRef?.target?.vadDetector.isTtsPlaybackActive = speaking;
  }

  /// Real-time acoustic VAD detector evaluating live microphone PCM frames.
  final AcousticVadDetector vadDetector;

  ValueChanged<String>? _onTranscript;
  ValueChanged<AttachmentItem>? _onAudioClip;
  ValueChanged<String>? _onError;
  ValueChanged<List<double>>? _onWaveformUpdated;
  VoidCallback? _onSessionBargeIn;
  VoidCallback? _onSessionSilenceEndpoint;
  Future<void>? _pendingEndpointStopFuture;
  Future<void>? _activeStopFuture;
  bool _suppressSilenceEndpointCallback = false;
  int _sessionGeneration = 0;
  bool _emittedLiveTranscript = false;
  String _lastLiveTranscript = '';
  String _sapiAccumulatedTranscript = '';
  String? _lastDiagnosticError;
  Process? _desktopRecorderProcess;

  @override
  String? get lastDiagnosticError => _lastDiagnosticError;
  File? _desktopRecordingFile;
  Timer? _pcmMonitorTimer;
  int _lastProcessedFileOffset = 44;
  bool _usingChannel = false;

  IoVoiceDictationService({
    AcousticVadDetector? vadDetector,
    VoidCallback? onBargeInDetected,
    VoidCallback? onSilenceEndpoint,
  }) : vadDetector = vadDetector ?? AcousticVadDetector() {
    _activeServiceRef = WeakReference<IoVoiceDictationService>(this);
    TtsNotifier.onSpeakingStateChanged = _handleSpeakingStateChanged;

    final VoidCallback? existingBargeIn = this.vadDetector.onBargeInDetected;
    this.vadDetector.onBargeInDetected = () {
      existingBargeIn?.call();
      _onSessionBargeIn?.call();
      onBargeInDetected?.call();
      onGlobalBargeInDetected?.call();
    };
    final VoidCallback? existingEndpoint = this.vadDetector.onSilenceEndpoint;
    this.vadDetector.onSilenceEndpoint = () {
      existingEndpoint?.call();
      onSilenceEndpoint?.call();
      onGlobalSilenceEndpoint?.call();
      final Future<void> stopFuture =
          _stopRecordingInternal(triggeredBySilenceEndpoint: true);
      _pendingEndpointStopFuture = stopFuture;
      unawaited(stopFuture);
    };
    final ValueChanged<List<double>>? existingWaveform =
        this.vadDetector.onWaveformUpdated;
    this.vadDetector.onWaveformUpdated = (List<double> bars) {
      existingWaveform?.call(bars);
      _onWaveformUpdated?.call(bars);
    };
  }

  bool get _hasDebugSession =>
      kDebugMode &&
      (VoiceDictationService.debugSimulatedTranscript != null ||
          VoiceDictationService.debugSimulatedAudioAttachment != null);

  /// Feeds a live 16-bit PCM frame through [vadDetector], triggering barge-in or auto-stopping on silence endpoint.
  Future<VadFrameMetrics> ingestPcm16Frame(
    Uint8List pcm16LeBytes, {
    int? frameDurationMs,
    bool? ttsActive,
  }) async {
    final VadFrameMetrics metrics = vadDetector.processPcm16Bytes(
      pcm16LeBytes,
      frameDurationMs: frameDurationMs,
      ttsActive: ttsActive,
    );
    final Future<void>? pendingStop = _pendingEndpointStopFuture;
    if (pendingStop != null) {
      _pendingEndpointStopFuture = null;
      await pendingStop;
    }
    return metrics;
  }

  void _clearSessionCallbacks() {
    _onTranscript = null;
    _onAudioClip = null;
    _onError = null;
    _onWaveformUpdated = null;
    _onSessionBargeIn = null;
    _onSessionSilenceEndpoint = null;
  }

  @override
  Future<void> startRecording({
    required ValueChanged<String> onTranscriptDelta,
    required ValueChanged<AttachmentItem> onAudioClipRecorded,
    ValueChanged<String>? onError,
    ValueChanged<List<double>>? onWaveformUpdated,
    VoidCallback? onBargeInDetected,
    VoidCallback? onSilenceEndpoint,
    bool preferRawAudio = false,
  }) async {
    final int sessionId = ++_sessionGeneration;
    _activeStopFuture = null;
    _pendingEndpointStopFuture = null;
    _suppressSilenceEndpointCallback = true;
    vadDetector.reset();
    _lastProcessedFileOffset = 44;
    _emittedLiveTranscript = false;
    _lastLiveTranscript = '';
    _sapiAccumulatedTranscript = '';
    _lastDiagnosticError = null;
    _onError = onError;
    _onWaveformUpdated = onWaveformUpdated;
    _onSessionBargeIn = onBargeInDetected;
    _onSessionSilenceEndpoint = onSilenceEndpoint;
    if (_hasDebugSession) {
      _onTranscript = onTranscriptDelta;
      _onAudioClip = onAudioClipRecorded;
      _usingChannel = false;
      onWaveformUpdated?.call(const <double>[0.35, 0.65, 0.9, 0.55, 0.8, 0.45]);
      return;
    }
    _onTranscript = onTranscriptDelta;
    _onAudioClip = onAudioClipRecorded;
    _voiceDictationChannel.setMethodCallHandler((MethodCall call) async {
      if (sessionId != _sessionGeneration) {
        return null;
      }
      if (call.method == _VoiceDictationIoConstants.callbackTranscriptDelta) {
        final Object? arg = call.arguments;
        if (arg is String && arg.trim().isNotEmpty) {
          final String trimmed = arg.trim();
          if (trimmed == _lastLiveTranscript) {
            return null;
          }
          _emittedLiveTranscript = true;
          _lastLiveTranscript = trimmed;
          _onTranscript?.call(trimmed);
        }
      } else if (call.method == _VoiceDictationIoConstants.callbackPcmFrame) {
        final Object? arg = call.arguments;
        if (arg is Uint8List &&
            arg.isNotEmpty &&
            _usingChannel &&
            _activeStopFuture == null) {
          await ingestPcm16Frame(arg);
        }
      } else if (call.method ==
          _VoiceDictationIoConstants.callbackSessionEnded) {
        if (_usingChannel && _activeStopFuture == null) {
          unawaited(_stopRecordingInternal(triggeredBySilenceEndpoint: true));
        }
      } else if (call.method == _VoiceDictationIoConstants.callbackError) {
        final Object? arg = call.arguments;
        if (arg is String && arg.trim().isNotEmpty) {
          final String trimmed = arg.trim();
          debugPrint('[VoiceDictationIo] Platform STT error: $trimmed');
          final ValueChanged<String>? errCb = _onError;
          _usingChannel = false;
          _lastDiagnosticError = trimmed;
          _sessionGeneration++;
          _clearSessionCallbacks();
          _voiceDictationChannel.setMethodCallHandler(null);
          errCb?.call(trimmed);
        }
      }
      return null;
    });

    try {
      await _voiceDictationChannel.invokeMethod<dynamic>(
        _VoiceDictationIoConstants.methodStart,
      );
      if (sessionId != _sessionGeneration) {
        return;
      }
      _usingChannel = true;
      return;
    } on MissingPluginException catch (e, stackTrace) {
      debugPrint(
          '[VoiceDictationIo] voice_dictation plugin channel not registered: $e\n$stackTrace');
      _usingChannel = false;
    } on PlatformException catch (err, st) {
      debugPrint('voice_dictation channel start PlatformException: $err\n$st');
      _usingChannel = false;
      if (sessionId != _sessionGeneration) {
        return;
      }
      final String detail = (err.message ?? '').trim();
      final String message =
          detail.isNotEmpty ? detail : kIoVoiceDictationUnavailableMessage;
      _lastDiagnosticError = message;
      final ValueChanged<String>? errCb = _onError;
      _sessionGeneration++;
      _clearSessionCallbacks();
      _voiceDictationChannel.setMethodCallHandler(null);
      errCb?.call(message);
      return;
    } catch (err, st) {
      debugPrint('voice_dictation channel start error: $err\n$st');
      _usingChannel = false;
    }

    if (PlatformUtils.isTestEnvironment) {
      _clearSessionCallbacks();
      _voiceDictationChannel.setMethodCallHandler(null);
      onError?.call(kIoVoiceDictationUnavailableMessage);
      return;
    }

    final bool startedCli = await _tryStartDesktopWavRecorder();
    if (!startedCli) {
      _clearSessionCallbacks();
      _voiceDictationChannel.setMethodCallHandler(null);
      onError?.call(kIoVoiceDictationUnavailableMessage);
    }
  }

  void _startDesktopWavVadMonitor(File wavFile) {
    _pcmMonitorTimer?.cancel();
    _lastProcessedFileOffset = 44;
    _pcmMonitorTimer = Timer.periodic(const Duration(milliseconds: 100), (_) {
      if (!wavFile.existsSync()) {
        return;
      }
      try {
        final int len = wavFile.lengthSync();
        if (len <= _lastProcessedFileOffset + 64) {
          return;
        }
        final RandomAccessFile raf = wavFile.openSync(mode: FileMode.read);
        try {
          raf.setPositionSync(_lastProcessedFileOffset);
          final int bytesToRead =
              (len - _lastProcessedFileOffset) & ~1; // align to 16-bit sample
          if (bytesToRead > 0) {
            final Uint8List chunk = raf.readSync(bytesToRead);
            _lastProcessedFileOffset += bytesToRead;
            vadDetector.processPcm16Bytes(chunk);
          }
        } finally {
          raf.closeSync();
        }
      } catch (err, stackTrace) {
        debugPrint(
          '[VoiceDictationIo] Error monitoring live WAV PCM frames: $err\n$stackTrace',
        );
      }
    });
  }

  Future<bool> _tryStartDesktopWavRecorder() async {
    try {
      final Directory tempDir = Directory.systemTemp;
      final int ts = DateTime.now().millisecondsSinceEpoch;
      final File outFile = File('${tempDir.path}/flm_voice_$ts.wav');
      _desktopRecordingFile = outFile;

      if (Platform.isWindows) {
        if (await _tryStartWindowsSapiRecorder(outFile)) {
          return true;
        }
      }

      if (Platform.isMacOS || Platform.isLinux || Platform.isWindows) {
        final List<List<String>> candidates = <List<String>>[
          if (Platform.isLinux)
            <String>[
              'pw-record',
              '--rate=16000',
              '--channels=1',
              '--format=s16',
              outFile.path,
            ],
          if (Platform.isLinux)
            <String>[
              'arecord',
              '-q',
              '-f',
              'S16_LE',
              '-r',
              '16000',
              '-c',
              '1',
              outFile.path,
            ],
          <String>[
            'rec',
            '-q',
            '-r',
            '16000',
            '-c',
            '1',
            '-b',
            '16',
            outFile.path,
          ],
        ];
        for (final List<String> cmd in candidates) {
          try {
            _desktopRecorderProcess = await Process.start(
              cmd.first,
              cmd.sublist(1),
            );
            _startDesktopWavVadMonitor(outFile);
            return true;
          } catch (e, stackTrace) {
            debugPrint(
                '[VoiceDictationIo] Desktop audio recorder candidate ${cmd.first} unavailable: $e\n$stackTrace');
          }
        }
      }
    } catch (e, st) {
      debugPrint('Failed to start desktop WAV recorder: $e\n$st');
    }
    _desktopRecordingFile = null;
    return false;
  }

  Future<bool> _tryStartWindowsSapiRecorder(File outFile) async {
    try {
      final Uint8List minimalWavHeader = Uint8List.fromList(<int>[
        0x52, 0x49, 0x46, 0x46, 0x24, 0x00, 0x00, 0x00, // RIFF + size
        0x57, 0x41, 0x56, 0x45, 0x66, 0x6D, 0x74, 0x20, // WAVEfmt
        0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, // PCM mono
        0x80, 0x3E, 0x00, 0x00, 0x00, 0x7D, 0x00, 0x00, // 16000 Hz, 32000 B/s
        0x02, 0x00, 0x10, 0x00, 0x64, 0x61, 0x74, 0x61, // 16-bit, data
        0x00, 0x00, 0x00, 0x00,
      ]);
      await outFile.writeAsBytes(minimalWavHeader, flush: true);
      final String escapedWavPath = outFile.path.replaceAll("'", "''");
      final String windowsSttScript = 'Add-Type -AssemblyName System.Speech; '
          '\$rec = New-Object System.Speech.Recognition.SpeechRecognitionEngine; '
          '\$rec.SetInputToDefaultAudioDevice(); '
          '\$rec.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar)); '
          'while (\$true) { '
          '  \$res = \$rec.Recognize(); '
          '  if (\$res -ne \$null) { '
          '    if (\$res.Audio -ne \$null) { '
          '      \$fs = [System.IO.File]::OpenWrite(\'$escapedWavPath\'); '
          '      \$res.Audio.WriteToWaveStream(\$fs); '
          '      \$fs.Dispose(); '
          '    } '
          '    if (\$res.Text) { '
          '      [Console]::Out.WriteLine(\$res.Text); '
          '      [Console]::Out.Flush(); '
          '    } '
          '  } '
          '}';
      final Process proc = await Process.start(
        'powershell.exe',
        <String>[
          '-NoProfile',
          '-NonInteractive',
          '-Command',
          windowsSttScript,
        ],
      );
      _desktopRecorderProcess = proc;
      _startDesktopWavVadMonitor(outFile);
      proc.stdout
          .transform(utf8.decoder)
          .transform(const LineSplitter())
          .listen((String line) {
        final String trimmed = line.trim();
        if (trimmed.isNotEmpty) {
          _emittedLiveTranscript = true;
          _sapiAccumulatedTranscript =
              VoiceTranscriptAccumulator.appendCommittedSegment(
            _sapiAccumulatedTranscript,
            trimmed,
            nextIsFinal: true,
          );
          _lastLiveTranscript = _sapiAccumulatedTranscript;
          _onTranscript?.call(_sapiAccumulatedTranscript);
        }
      });
      return true;
    } catch (e, st) {
      debugPrint('Windows SAPI SpeechRecognitionEngine unavailable: $e\n$st');
      return false;
    }
  }

  Future<String?> _tryTranscribeWavFile(File wavFile, Uint8List bytes) async {
    try {
      final Object? transcribed =
          await _voiceDictationChannel.invokeMethod<dynamic>(
        _VoiceDictationIoConstants.methodTranscribeWav,
        <String, Object>{
          _VoiceDictationIoConstants.keyWavPath: wavFile.path,
          _VoiceDictationIoConstants.keyWavBytes: bytes,
        },
      );
      if (transcribed is String && transcribed.trim().isNotEmpty) {
        return transcribed.trim();
      }
    } catch (err, st) {
      debugPrint(
          '[VoiceDictationIo] Optional transcribeWav channel unavailable: $err\n$st');
    }
    if (PlatformUtils.isTestEnvironment) {
      return null;
    }
    const List<List<String>> sttCandidates = <List<String>>[
      <String>['whisper-cli', '-np', '-nt'],
      <String>['whisper-cpp', '-np', '-nt'],
    ];
    for (final List<String> cmd in sttCandidates) {
      try {
        final ProcessResult res = await Process.run(
          cmd.first,
          <String>[...cmd.sublist(1), '-f', wavFile.path],
        ).timeout(const Duration(seconds: 6));
        if (res.exitCode == 0) {
          final String out = res.stdout.toString().trim();
          if (out.isNotEmpty) {
            return out;
          }
        }
      } catch (e, stackTrace) {
        debugPrint(
            '[VoiceDictationIo] Desktop CLI STT candidate ${cmd.first} unavailable: $e\n$stackTrace');
      }
    }
    return null;
  }

  @override
  Future<void> stopRecording() =>
      _stopRecordingInternal(triggeredBySilenceEndpoint: false);

  Future<void> _stopRecordingInternal({
    required bool triggeredBySilenceEndpoint,
  }) {
    final Future<void>? existing = _activeStopFuture;
    if (existing != null) {
      if (!triggeredBySilenceEndpoint) {
        _suppressSilenceEndpointCallback = true;
      }
      return existing;
    }

    final int stopSessionId = _sessionGeneration;
    _suppressSilenceEndpointCallback = !triggeredBySilenceEndpoint;
    final VoidCallback? sessionEndpoint = _onSessionSilenceEndpoint;
    _pcmMonitorTimer?.cancel();
    _pcmMonitorTimer = null;
    final ValueChanged<String>? onTranscript = _onTranscript;
    final ValueChanged<AttachmentItem>? onAudioClip = _onAudioClip;
    _clearSessionCallbacks();

    bool finished = false;
    Future<void>? stopFuture;
    final Future<void> future = () async {
      try {
        if (_hasDebugSession) {
          if (onTranscript == null || onAudioClip == null) {
            return;
          }
          final String? transcript =
              VoiceDictationService.debugSimulatedTranscript;
          if (transcript != null) {
            onTranscript(transcript);
          }
          final AttachmentItem? clip =
              VoiceDictationService.debugSimulatedAudioAttachment;
          if (clip != null) {
            onAudioClip(clip);
          }
        } else if (_usingChannel) {
          _usingChannel = false;
          await _stopChannelRecording(
            stopSessionId: stopSessionId,
            onTranscript: onTranscript,
            onAudioClip: onAudioClip,
          );
          if (stopSessionId == _sessionGeneration) {
            _voiceDictationChannel.setMethodCallHandler(null);
          }
        } else {
          await _stopDesktopProcessRecording(
            onTranscript: onTranscript,
            onAudioClip: onAudioClip,
          );
        }
        if (triggeredBySilenceEndpoint &&
            !_suppressSilenceEndpointCallback &&
            stopSessionId == _sessionGeneration) {
          sessionEndpoint?.call();
        }
      } finally {
        finished = true;
        if (stopSessionId == _sessionGeneration) {
          _sessionGeneration++;
        }
        if (stopFuture != null && identical(_activeStopFuture, stopFuture)) {
          _activeStopFuture = null;
        }
      }
    }();
    if (!finished && stopSessionId == _sessionGeneration) {
      stopFuture = future;
      _activeStopFuture = future;
    }
    return future;
  }

  Future<void> _stopChannelRecording({
    required int stopSessionId,
    required ValueChanged<String>? onTranscript,
    required ValueChanged<AttachmentItem>? onAudioClip,
  }) async {
    try {
      final Object? res = await _voiceDictationChannel.invokeMethod<dynamic>(
        _VoiceDictationIoConstants.methodStop,
      );
      if (stopSessionId != _sessionGeneration) {
        return;
      }
      if (res is Map<Object?, Object?>) {
        final Object? diagnosticObj =
            res[_VoiceDictationIoConstants.keyDiagnosticError];
        if (diagnosticObj is String &&
            diagnosticObj.trim().isNotEmpty &&
            _lastDiagnosticError == null) {
          _lastDiagnosticError = diagnosticObj.trim();
        }
        final Object? transcriptObj =
            res[_VoiceDictationIoConstants.keyTranscript];
        if (transcriptObj is String &&
            transcriptObj.trim().isNotEmpty &&
            onTranscript != null) {
          final String trimmedStop = transcriptObj.trim();
          if (!_emittedLiveTranscript ||
              trimmedStop.toLowerCase() != _lastLiveTranscript.toLowerCase()) {
            onTranscript(trimmedStop);
          }
        }
        final Object? wavObj = res[_VoiceDictationIoConstants.keyWavBytes];
        final String filename =
            (res[_VoiceDictationIoConstants.keyFilename] as String?) ??
                _VoiceDictationIoConstants.defaultRecordingFilename;
        if (wavObj is Uint8List && wavObj.isNotEmpty && onAudioClip != null) {
          final AttachmentItem item =
              await FileIngestionHelper.createAudioAttachmentAsync(
            filename: filename,
            audioBytes: wavObj,
          );
          if (stopSessionId == _sessionGeneration) {
            onAudioClip(item);
          }
        }
      }
    } catch (err, st) {
      debugPrint('voice_dictation channel stop error: $err\n$st');
    }
  }

  Future<void> _stopDesktopProcessRecording({
    required ValueChanged<String>? onTranscript,
    required ValueChanged<AttachmentItem>? onAudioClip,
  }) async {
    final Process? proc = _desktopRecorderProcess;
    _desktopRecorderProcess = null;
    if (proc != null) {
      if (Platform.isWindows) {
        proc.kill();
      } else {
        proc.kill(ProcessSignal.sigint);
      }
      try {
        await proc.exitCode.timeout(const Duration(seconds: 2));
      } catch (e, stackTrace) {
        debugPrint(
            '[VoiceDictationIo] Timed out waiting for desktop recorder exit: $e\n$stackTrace');
        proc.kill();
      }
    }
    final File? recordedFile = _desktopRecordingFile;
    _desktopRecordingFile = null;
    if (recordedFile != null && recordedFile.existsSync()) {
      try {
        final Uint8List bytes = await recordedFile.readAsBytes();
        if (!_emittedLiveTranscript &&
            bytes.isNotEmpty &&
            onTranscript != null) {
          final String? transcribed =
              await _tryTranscribeWavFile(recordedFile, bytes);
          if (transcribed != null && transcribed.isNotEmpty) {
            onTranscript(transcribed);
          }
        }
        await recordedFile.delete();
        if (bytes.isNotEmpty && onAudioClip != null) {
          final AttachmentItem item =
              await FileIngestionHelper.createAudioAttachmentAsync(
            filename: _VoiceDictationIoConstants.defaultRecordingFilename,
            audioBytes: bytes,
          );
          onAudioClip(item);
        }
      } catch (e, st) {
        debugPrint('Failed reading desktop recorded WAV file: $e\n$st');
      }
    }
  }
}

VoiceDictationService createVoiceDictationService() =>
    IoVoiceDictationService();
