import 'dart:convert';
import 'dart:developer' as developer;
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart' show WidgetsBinding;

const String _clipboardChannelName = 'com.ferrislm.app/clipboard';
const String _methodGetClipboardImage = 'getClipboardImage';
const String _windowsClipboardPsScript =
    'Add-Type -AssemblyName System.Windows.Forms; '
    'Add-Type -AssemblyName System.Drawing; '
    'if ([System.Windows.Forms.Clipboard]::ContainsImage()) { '
    '  \$img = [System.Windows.Forms.Clipboard]::GetImage(); '
    '  if (\$null -ne \$img) { '
    '    \$ms = New-Object System.IO.MemoryStream; '
    '    \$img.Save(\$ms, [System.Drawing.Imaging.ImageFormat]::Png); '
    '    [Console]::Out.Write([Convert]::ToBase64String(\$ms.ToArray())); '
    '    \$ms.Dispose(); '
    '    \$img.Dispose(); '
    '  } '
    '} elseif ([System.Windows.Forms.Clipboard]::ContainsFileDropList()) { '
    '  \$files = [System.Windows.Forms.Clipboard]::GetFileDropList(); '
    '  foreach (\$f in \$files) { '
    '    if (\$f -match "\\.(png|jpg|jpeg|webp|gif|bmp)\$") { '
    '      [Console]::Out.Write([Convert]::ToBase64String([System.IO.File]::ReadAllBytes(\$f))); '
    '      break; '
    '    } '
    '  } '
    '}';

Future<Uint8List?> _readWindowsClipboardImage() async {
  try {
    final result = await Process.run(
      'powershell.exe',
      <String>[
        '-NoProfile',
        '-NonInteractive',
        '-Sta',
        '-Command',
        _windowsClipboardPsScript,
      ],
    ).timeout(const Duration(seconds: 3));
    if (result.exitCode == 0) {
      final b64 = (result.stdout as String).trim();
      if (b64.isNotEmpty) {
        return base64Decode(b64);
      }
    }
  } catch (e, st) {
    developer.log(
      'Windows clipboard image extraction failed',
      name: 'PlatformClipboardService',
      error: e,
      stackTrace: st,
    );
  }
  return null;
}

const List<String> _linuxClipboardImageMimeTypes = <String>[
  'image/png',
  'image/jpeg',
  'image/webp',
];

const Duration _fastClipboardProbeTimeout = Duration(milliseconds: 500);

Future<Uint8List?> _readLinuxClipboardImage() async {
  final Map<String, String> env = Platform.environment;
  final String? waylandDisplay = env['WAYLAND_DISPLAY'];
  if (waylandDisplay != null && waylandDisplay.isNotEmpty) {
    try {
      final typesRes = await Process.run(
        'wl-paste',
        const <String>['--list-types'],
      ).timeout(_fastClipboardProbeTimeout);
      if (typesRes.exitCode == 0) {
        final String advertised = (typesRes.stdout as String).toLowerCase();
        for (final String mime in _linuxClipboardImageMimeTypes) {
          if (!advertised.contains(mime)) continue;
          final result = await Process.run(
            'wl-paste',
            <String>['--type', mime],
            stdoutEncoding: null,
          ).timeout(_fastClipboardProbeTimeout);
          if (result.exitCode == 0 && result.stdout is List<int>) {
            final bytes = Uint8List.fromList(result.stdout as List<int>);
            if (bytes.isNotEmpty) {
              return bytes;
            }
          }
        }
      }
    } catch (e, st) {
      developer.log(
        'Linux wl-paste clipboard image check failed',
        name: 'PlatformClipboardService',
        error: e,
        stackTrace: st,
      );
    }
  }

  final String? xDisplay = env['DISPLAY'];
  if (xDisplay != null && xDisplay.isNotEmpty) {
    try {
      final targetsRes = await Process.run(
        'xclip',
        const <String>['-selection', 'clipboard', '-t', 'TARGETS', '-o'],
      ).timeout(_fastClipboardProbeTimeout);
      if (targetsRes.exitCode == 0) {
        final String targets = (targetsRes.stdout as String).toLowerCase();
        for (final String mime in _linuxClipboardImageMimeTypes) {
          if (!targets.contains(mime)) continue;
          final result = await Process.run(
            'xclip',
            <String>['-selection', 'clipboard', '-t', mime, '-o'],
            stdoutEncoding: null,
          ).timeout(_fastClipboardProbeTimeout);
          if (result.exitCode == 0 && result.stdout is List<int>) {
            final bytes = Uint8List.fromList(result.stdout as List<int>);
            if (bytes.isNotEmpty) {
              return bytes;
            }
          }
        }
      }
    } catch (e, st) {
      developer.log(
        'Linux xclip clipboard image check failed',
        name: 'PlatformClipboardService',
        error: e,
        stackTrace: st,
      );
    }
  }
  return null;
}

Future<Uint8List?> _readMacOsClipboardImage() async {
  final File tempPng = File(
    '${Directory.systemTemp.path}/flm_clipboard_${DateTime.now().millisecondsSinceEpoch}.png',
  );
  try {
    final String escapedPath = tempPng.path.replaceAll('"', r'\"');
    final String appleScript = 'try\n'
        '  set pngData to the clipboard as «class PNGf»\n'
        '  set outFile to open for access POSIX file "$escapedPath" with write permission\n'
        '  set eof outFile to 0\n'
        '  write pngData to outFile\n'
        '  close access outFile\n'
        'on error\n'
        '  try\n'
        '    close access POSIX file "$escapedPath"\n'
        '  end try\n'
        'end try';
    final result = await Process.run(
      'osascript',
      <String>['-e', appleScript],
    ).timeout(const Duration(seconds: 3));
    if (result.exitCode == 0 && tempPng.existsSync()) {
      final Uint8List bytes = await tempPng.readAsBytes();
      await tempPng.delete();
      if (bytes.isNotEmpty) {
        return bytes;
      }
    }
  } catch (e, st) {
    developer.log(
      'macOS osascript clipboard image check failed',
      name: 'PlatformClipboardService',
      error: e,
      stackTrace: st,
    );
  } finally {
    if (tempPng.existsSync()) {
      try {
        tempPng.deleteSync();
      } catch (err, st) {
        developer.log(
          'Failed deleting temporary macOS clipboard PNG',
          name: 'PlatformClipboardService',
          error: err,
          stackTrace: st,
        );
      }
    }
  }
  return null;
}

/// Reads PNG/image bytes from the native OS clipboard on Android, iOS, Windows, macOS, and Linux.
Future<Uint8List?> readPlatformClipboardImageBytes() async {
  final bool isTestBinding = Platform.environment.containsKey('FLUTTER_TEST') ||
      WidgetsBinding.instance.runtimeType.toString().contains('Test');

  // Fast-path: check Clipboard.hasStrings() BEFORE querying the native image
  // channel or spawning external OS subprocesses. On Android 13+, avoiding
  // primaryClip reads when plain text is copied prevents spurious system paste
  // toasts on every normal text paste.
  if (!isTestBinding) {
    try {
      if (await Clipboard.hasStrings()) {
        return null;
      }
    } catch (e, st) {
      developer.log(
        'Clipboard.hasStrings() probe failed; continuing to native image channel',
        name: 'PlatformClipboardService',
        error: e,
        stackTrace: st,
      );
    }
  }

  const channel = MethodChannel(_clipboardChannelName);
  try {
    final bytes =
        await channel.invokeMethod<Uint8List>(_methodGetClipboardImage);
    if (bytes != null && bytes.isNotEmpty) {
      return bytes;
    }
  } on MissingPluginException catch (e, st) {
    developer.log(
      'Native clipboard image channel not registered; falling back to OS helper',
      name: 'PlatformClipboardService',
      error: e,
      stackTrace: st,
    );
  } on PlatformException catch (e, st) {
    developer.log(
      'Platform clipboard image channel returned error',
      name: 'PlatformClipboardService',
      error: e,
      stackTrace: st,
    );
  }

  if (isTestBinding) {
    return null;
  }

  if (Platform.isWindows) {
    return _readWindowsClipboardImage();
  }
  if (Platform.isLinux) {
    return _readLinuxClipboardImage();
  }
  if (Platform.isMacOS) {
    return _readMacOsClipboardImage();
  }
  return null;
}

/// No-op on native IO platforms (clipboard is read on demand via MethodChannel / OS helpers).
void ensurePlatformClipboardPasteListenerInstalled() {}

/// Optional direct platform text clipboard reader (`null` delegates to Flutter `Clipboard.getData`).
Future<String?> readPlatformClipboardTextDirect() async => null;
