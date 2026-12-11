import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// Native `dart:io` audio player with bounded subprocess concurrency on desktop
/// and lightweight system sound ticks on mobile.
abstract final class FerrisPlatformSoundPlayer {
  static const int _maxConcurrentDesktopProcesses = 2;
  static const String _tempDirPrefix = 'ferris_lagoon_sfx_';
  static const String _wavExtension = '.wav';
  static const String _tmpExtension = '.tmp';
  static const String _linuxAudioCmd = 'aplay';
  static const String _linuxQuietFlag = '-q';
  static const String _macAudioCmd = 'afplay';

  static final Map<String, String> _tempFileCache = <String, String>{};
  static final Map<String, Future<String>> _inFlightCueWrites =
      <String, Future<String>>{};
  static Future<Directory>? _sessionTempDirFuture;
  static int _activeDesktopProcesses = 0;
  static int _atomicWriteSeq = 0;

  static Future<Directory> _ensureSessionTempDirAsync() {
    final Future<Directory>? existing = _sessionTempDirFuture;
    if (existing != null) {
      return existing;
    }
    final Future<Directory> created = Directory.systemTemp.createTemp(
      '$_tempDirPrefix${pid}_',
    );
    _sessionTempDirFuture = created;
    return created;
  }

  /// Writes [wavBytes] for [wireName] into an isolated per-process temp
  /// directory using a unique staging file and atomic rename.
  @visibleForTesting
  static Future<String> ensureAtomicWavFileAsync({
    required String wireName,
    required Uint8List wavBytes,
  }) async {
    final String? cachedPath = _tempFileCache[wireName];
    if (cachedPath != null && await File(cachedPath).exists()) {
      return cachedPath;
    }
    final Future<String>? pending = _inFlightCueWrites[wireName];
    if (pending != null) {
      return pending;
    }
    final Future<String> writeOp = () async {
      final Directory dir = await _ensureSessionTempDirAsync();
      final String sanitizedWire =
          wireName.replaceAll(RegExp(r'[^a-zA-Z0-9_-]'), '_');
      final String targetPath = '${dir.path}/$sanitizedWire$_wavExtension';
      final File stagingFile = File(
        '${dir.path}/$sanitizedWire.$pid.${++_atomicWriteSeq}$_tmpExtension',
      );
      try {
        await stagingFile.writeAsBytes(wavBytes, flush: true);
        await stagingFile.rename(targetPath);
        _tempFileCache[wireName] = targetPath;
        return targetPath;
      } on Object catch (err) {
        debugPrint(
          '[FerrisSoundEffectsIO] atomic WAV write failed for $wireName: $err',
        );
        try {
          if (await stagingFile.exists()) {
            await stagingFile.delete();
          }
        } on Object catch (cleanupErr) {
          debugPrint(
            '[FerrisSoundEffectsIO] staging cleanup failed: $cleanupErr',
          );
        }
        rethrow;
      } finally {
        _inFlightCueWrites.remove(wireName);
      }
    }();
    _inFlightCueWrites[wireName] = writeOp;
    return writeOp;
  }

  static void playWav({
    required String wireName,
    required Uint8List wavBytes,
    required bool isInteractive,
  }) {
    if (Platform.isAndroid || Platform.isIOS) {
      if (isInteractive) {
        unawaited(
          SystemSound.play(SystemSoundType.click).then<void>(
            (_) {},
            onError: (Object err, StackTrace st) {
              debugPrint('[FerrisSoundEffectsIO] mobile click skipped: $err');
            },
          ),
        );
      }
      return;
    }
    if (!Platform.isLinux && !Platform.isMacOS) {
      return;
    }
    if (_activeDesktopProcesses >= _maxConcurrentDesktopProcesses) {
      return;
    }
    _activeDesktopProcesses += 1;
    unawaited(_playDesktopWavAsync(wireName: wireName, wavBytes: wavBytes));
  }

  static Future<void> _playDesktopWavAsync({
    required String wireName,
    required Uint8List wavBytes,
  }) async {
    try {
      final String filePath = await ensureAtomicWavFileAsync(
        wireName: wireName,
        wavBytes: wavBytes,
      );
      final String cmd = Platform.isLinux ? _linuxAudioCmd : _macAudioCmd;
      final List<String> args = Platform.isLinux
          ? <String>[_linuxQuietFlag, filePath]
          : <String>[filePath];
      final Process process = await Process.start(cmd, args);
      final Future<void> drainStdout = process.stdout.drain<void>().then<void>(
        (void _) {},
        onError: (Object err, StackTrace st) {
          debugPrint('[FerrisSoundEffectsIO] stdout drain error: $err');
        },
      );
      final Future<void> drainStderr = process.stderr.drain<void>().then<void>(
        (void _) {},
        onError: (Object err, StackTrace st) {
          debugPrint('[FerrisSoundEffectsIO] stderr drain error: $err');
        },
      );
      unawaited(
        process.stdin.close().then<void>(
          (void _) {},
          onError: (Object err, StackTrace st) {
            debugPrint('[FerrisSoundEffectsIO] stdin close error: $err');
          },
        ),
      );
      await Future.wait<Object?>(<Future<Object?>>[
        drainStdout,
        drainStderr,
        process.exitCode,
      ]);
    } on Object catch (err) {
      debugPrint('[FerrisSoundEffectsIO] desktop audio skipped: $err');
    } finally {
      if (_activeDesktopProcesses > 0) {
        _activeDesktopProcesses -= 1;
      }
    }
  }
}
