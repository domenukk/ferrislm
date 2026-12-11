import 'dart:async';
import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import 'attachment_file_picker.dart';
import 'runtime_permission_service.dart';
import 'runtime_permission_service_web.dart';

/// Default maximum duration in seconds for Web `MediaRecorder` video capture (`L127.C.1`).
const int kDefaultWebVideoMaxDurationSeconds = 15;

const int _kVideoPlayWarmupTimeoutMs = 400;
const int _kFallbackFrameWidth = 640;
const int _kFallbackFrameHeight = 480;
const int _kMinVideoDurationSeconds = 1;
const int _kMaxVideoDurationSeconds = 300;
const int _kRecorderTimesliceMs = 200;
const String _kInputTypeFile = 'file';
const String _kCaptureAttr = 'capture';
const String _kEventCancel = 'cancel';
const String _kEventChange = 'change';
const String _kEventDataAvailable = 'dataavailable';
const String _kEventStop = 'stop';
const String _kRecorderStateRecording = 'recording';
const String _kCanvas2dContextId = '2d';
const String _kMimeImagePng = 'image/png';
const String _kMimeVideoWebm = 'video/webm';
const String _kFacingEnvironment = 'environment';
const String _kConstraintVideo = 'video';
const String _kConstraintAudio = 'audio';
const String _kConstraintFacingMode = 'facingMode';
const String _kConstraintIdeal = 'ideal';

/// User-configurable maximum recording duration in seconds for Web `MediaRecorder` video clips.
int webVideoCaptureMaxDurationSeconds = kDefaultWebVideoMaxDurationSeconds;

/// Unified Web Browser camera & file capture implementation using feature detection
/// (`navigator.mediaDevices.getUserMedia` stream capture first, falling back to
/// `<input type="file" accept="..." capture="environment">` if `mediaDevices` is unavailable)
/// with zero User-Agent or mobile-vs-desktop branching.
Future<AttachmentPickOutcome?> pickWithBrowserCaptureInput(
  AttachmentPickKind kind, {
  int? maxDurationSeconds,
}) async {
  if (kind == AttachmentPickKind.cameraPhoto) {
    final AttachmentPickOutcome? capturedPhoto = await _captureStreamPhoto();
    if (capturedPhoto != null) {
      return capturedPhoto;
    }
  }

  if (kind == AttachmentPickKind.cameraVideo) {
    final AttachmentPickOutcome? capturedVideo = await _captureStreamVideoClip(
      maxDurationSeconds:
          maxDurationSeconds ?? webVideoCaptureMaxDurationSeconds,
    );
    if (capturedVideo != null) {
      return capturedVideo;
    }
  }

  final web.HTMLInputElement input = web.HTMLInputElement()
    ..type = _kInputTypeFile
    ..accept = kind.browserAcceptMime;
  final String? captureMode = kind.browserCaptureMode;
  if (captureMode != null) {
    input.setAttribute(_kCaptureAttr, captureMode);
  }

  final Completer<AttachmentPickOutcome> completer =
      Completer<AttachmentPickOutcome>();

  input.addEventListener(
    _kEventCancel,
    (web.Event _) {
      if (!completer.isCompleted) {
        completer.complete(const AttachmentPickCancelled());
      }
    }.toJS,
  );

  input.addEventListener(
    _kEventChange,
    (web.Event _) {
      unawaited(_handleFileInputChanged(input, completer));
    }.toJS,
  );

  input.click();
  return completer.future;
}

Future<void> _handleFileInputChanged(
  web.HTMLInputElement input,
  Completer<AttachmentPickOutcome> completer,
) async {
  final web.FileList? files = input.files;
  final web.File? file =
      (files != null && files.length > 0) ? files.item(0) : null;
  if (file == null) {
    if (!completer.isCompleted) {
      completer.complete(const AttachmentPickCancelled());
    }
    return;
  }
  try {
    final Uint8List bytes = await _readBlobBytes(file);
    if (bytes.isEmpty) {
      if (!completer.isCompleted) {
        completer.complete(
          AttachmentPickFailed(
            'Browser file input returned empty payload for "${file.name}".',
          ),
        );
      }
      return;
    }
    if (!completer.isCompleted) {
      completer.complete(
        AttachmentPicked(
          PickedAttachmentFile(name: file.name, bytes: bytes),
        ),
      );
    }
  } catch (err, stackTrace) {
    debugPrint(
      '[attachment_file_picker_web] Failed reading "${file.name}": $err\n$stackTrace',
    );
    if (!completer.isCompleted) {
      completer.complete(
        AttachmentPickFailed(
          'Browser FileReader failed reading "${file.name}": $err',
        ),
      );
    }
  }
}

/// Captures a PNG frame via standard W3C `getUserMedia` (`{facingMode: {ideal: 'environment'}}`),
/// reusing the stream leased by [WebRuntimePermissionService.ensurePermission] when available.
Future<AttachmentPickOutcome?> _captureStreamPhoto() async {
  web.MediaStream? stream =
      takeLeasedWebMediaStream(RuntimePermissionKind.camera);
  if (stream == null) {
    final web.MediaDevices? mediaDevices = resolveBrowserMediaDevices();
    if (mediaDevices == null) {
      return null;
    }
    try {
      final JSAny? rawConstraints = const <String, Object?>{
        _kConstraintVideo: <String, Object?>{
          _kConstraintFacingMode: <String, Object?>{
            _kConstraintIdeal: _kFacingEnvironment,
          },
        },
      }.jsify();
      stream = await mediaDevices
          .getUserMedia(rawConstraints! as web.MediaStreamConstraints)
          .toDart;
    } catch (err, stackTrace) {
      debugPrint(
        '[attachment_file_picker_web] MediaStream photo getUserMedia fallback to <input type="file">: $err\n$stackTrace',
      );
      return null;
    }
  }
  try {
    final web.HTMLVideoElement video = web.HTMLVideoElement()
      ..autoplay = true
      ..muted = true
      ..srcObject = stream;
    await video.play().toDart.timeout(
          const Duration(milliseconds: _kVideoPlayWarmupTimeoutMs),
          onTimeout: () => null,
        );

    final int width =
        video.videoWidth > 0 ? video.videoWidth : _kFallbackFrameWidth;
    final int height =
        video.videoHeight > 0 ? video.videoHeight : _kFallbackFrameHeight;
    final web.HTMLCanvasElement canvas = web.HTMLCanvasElement()
      ..width = width
      ..height = height;
    final JSObject? rawCtx = canvas.getContext(_kCanvas2dContextId);
    if (rawCtx == null || !rawCtx.isA<web.CanvasRenderingContext2D>()) {
      return null;
    }
    final web.CanvasRenderingContext2D ctx2d =
        rawCtx as web.CanvasRenderingContext2D;
    ctx2d.drawImage(video, 0, 0);

    final web.Blob? blob = await _canvasToBlob(canvas, _kMimeImagePng);
    if (blob == null) {
      return null;
    }
    final Uint8List bytes = await _readBlobBytes(blob);
    if (bytes.isEmpty) {
      return null;
    }
    return AttachmentPicked(
      PickedAttachmentFile(
        name: 'camera_photo_${DateTime.now().millisecondsSinceEpoch}.png',
        bytes: bytes,
      ),
    );
  } catch (err, stackTrace) {
    debugPrint(
      '[attachment_file_picker_web] MediaStream photo capture fallback to <input type="file">: $err\n$stackTrace',
    );
    return null;
  } finally {
    for (final web.MediaStreamTrack track in stream.getTracks().toDart) {
      track.stop();
    }
  }
}

/// Records a clip via standard W3C `getUserMedia` + `MediaRecorder` across all browsers,
/// reusing the stream leased by [WebRuntimePermissionService.ensurePermission] when available.
Future<AttachmentPickOutcome?> _captureStreamVideoClip({
  int maxDurationSeconds = kDefaultWebVideoMaxDurationSeconds,
}) async {
  web.MediaStream? stream =
      takeLeasedWebMediaStream(RuntimePermissionKind.cameraWithMicrophone);
  if (stream == null) {
    final web.MediaDevices? mediaDevices = resolveBrowserMediaDevices();
    if (mediaDevices == null) {
      return null;
    }
    try {
      final JSAny? rawConstraints = const <String, Object?>{
        _kConstraintVideo: <String, Object?>{
          _kConstraintFacingMode: <String, Object?>{
            _kConstraintIdeal: _kFacingEnvironment,
          },
        },
        _kConstraintAudio: true,
      }.jsify();
      stream = await mediaDevices
          .getUserMedia(rawConstraints! as web.MediaStreamConstraints)
          .toDart;
    } catch (err, stackTrace) {
      debugPrint(
        '[attachment_file_picker_web] MediaStream video getUserMedia fallback to <input type="file">: $err\n$stackTrace',
      );
      return null;
    }
  }
  try {
    final List<web.Blob> chunks = <web.Blob>[];
    final web.MediaRecorder recorder = web.MediaRecorder(stream);
    final Completer<Uint8List> done = Completer<Uint8List>();

    recorder.addEventListener(
      _kEventDataAvailable,
      (web.Event event) {
        if (event.isA<web.BlobEvent>()) {
          final web.Blob data = (event as web.BlobEvent).data;
          if (data.size > 0) {
            chunks.add(data);
          }
        }
      }.toJS,
    );

    recorder.addEventListener(
      _kEventStop,
      (web.Event _) {
        unawaited(() async {
          final web.Blob combined = web.Blob(
            chunks.toJS,
            web.BlobPropertyBag(type: _kMimeVideoWebm),
          );
          final Uint8List bytes = await _readBlobBytes(combined);
          if (!done.isCompleted) {
            done.complete(bytes);
          }
        }());
      }.toJS,
    );

    final int effectiveMaxSeconds = maxDurationSeconds.clamp(
      _kMinVideoDurationSeconds,
      _kMaxVideoDurationSeconds,
    );
    recorder.start(_kRecorderTimesliceMs);
    await Future<void>.delayed(Duration(seconds: effectiveMaxSeconds));
    if (recorder.state == _kRecorderStateRecording) {
      recorder.stop();
    }

    final Uint8List recordedBytes = await done.future;
    if (recordedBytes.isEmpty) {
      return null;
    }
    return AttachmentPicked(
      PickedAttachmentFile(
        name: 'camera_video_${DateTime.now().millisecondsSinceEpoch}.webm',
        bytes: recordedBytes,
      ),
    );
  } catch (err, stackTrace) {
    debugPrint(
      '[attachment_file_picker_web] MediaStream video capture fallback to <input type="file">: $err\n$stackTrace',
    );
    return null;
  } finally {
    for (final web.MediaStreamTrack track in stream.getTracks().toDart) {
      track.stop();
    }
  }
}

Future<web.Blob?> _canvasToBlob(
  web.HTMLCanvasElement canvas,
  String mimeType,
) {
  final Completer<web.Blob?> completer = Completer<web.Blob?>();
  canvas.toBlob(
    (web.Blob? blob) {
      if (!completer.isCompleted) {
        completer.complete(blob);
      }
    }.toJS,
    mimeType,
  );
  return completer.future;
}

Future<Uint8List> _readBlobBytes(web.Blob blob) async {
  try {
    final JSArrayBuffer arrayBuffer = await blob.arrayBuffer().toDart;
    return arrayBuffer.toDart.asUint8List();
  } catch (err, stackTrace) {
    debugPrint(
      '[attachment_file_picker_web] Blob.arrayBuffer() failed, falling back to FileReader: $err\n$stackTrace',
    );
    return _readBlobViaFileReader(blob);
  }
}

Future<Uint8List> _readBlobViaFileReader(web.Blob blob) {
  final Completer<Uint8List> completer = Completer<Uint8List>();
  final web.FileReader reader = web.FileReader();
  reader.onerror = (web.Event event) {
    if (!completer.isCompleted) {
      completer.completeError(StateError('FileReader error: $event'));
    }
  }.toJS;
  reader.onloadend = (web.ProgressEvent _) {
    if (completer.isCompleted) {
      return;
    }
    final JSAny? raw = reader.result;
    if (raw != null && raw.isA<JSArrayBuffer>()) {
      completer.complete((raw as JSArrayBuffer).toDart.asUint8List());
    } else if (raw != null && raw.isA<JSUint8Array>()) {
      completer.complete((raw as JSUint8Array).toDart);
    } else {
      completer.complete(Uint8List(0));
    }
  }.toJS;
  reader.readAsArrayBuffer(blob);
  return completer.future;
}
