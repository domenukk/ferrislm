import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'attachment_file_picker_io.dart'
    if (dart.library.js_interop) 'attachment_file_picker_web.dart';
import 'native_file_dialog_service.dart';
import 'runtime_permission_service.dart';

/// Media class the attachment sheet asks the platform file picker or camera for.
enum AttachmentPickKind {
  image(
    fileFilter: NativeFileFilter.image,
    requiredPermission: RuntimePermissionKind.photoLibrary,
    browserAcceptMime: 'image/*',
    browserCaptureMode: null,
  ),
  cameraPhoto(
    fileFilter: NativeFileFilter.image,
    requiredPermission: RuntimePermissionKind.camera,
    browserAcceptMime: 'image/*',
    browserCaptureMode: 'environment',
  ),
  video(
    fileFilter: NativeFileFilter.video,
    requiredPermission: RuntimePermissionKind.videoLibrary,
    browserAcceptMime: 'video/*',
    browserCaptureMode: null,
  ),
  cameraVideo(
    fileFilter: NativeFileFilter.video,
    requiredPermission: RuntimePermissionKind.cameraWithMicrophone,
    browserAcceptMime: 'video/*',
    browserCaptureMode: 'environment',
  ),
  audio(
    fileFilter: NativeFileFilter.audio,
    requiredPermission: RuntimePermissionKind.audioLibrary,
    browserAcceptMime: 'audio/*',
    browserCaptureMode: null,
  );

  const AttachmentPickKind({
    required this.fileFilter,
    required this.requiredPermission,
    required this.browserAcceptMime,
    required this.browserCaptureMode,
  });

  /// Native file dialog filter applied across Desktop, Mobile, and Web.
  final NativeFileFilter fileFilter;

  /// The Just-In-Time OS/Browser permission required before opening this picker/camera.
  final RuntimePermissionKind requiredPermission;

  /// HTML5 `<input type="file" accept="...">` filter for Desktop & Android Browser workflows.
  final String browserAcceptMime;

  /// HTML5 `<input type="file" capture="...">` attribute (`"environment"` for mobile camera capture).
  final String? browserCaptureMode;

  bool get isCameraCapture =>
      this == AttachmentPickKind.cameraPhoto ||
      this == AttachmentPickKind.cameraVideo;
}

/// A file chosen by the user together with its complete byte payload.
@immutable
class PickedAttachmentFile {
  final String name;
  final Uint8List bytes;

  const PickedAttachmentFile({required this.name, required this.bytes});
}

/// Result of one attachment pick request.
sealed class AttachmentPickOutcome {
  const AttachmentPickOutcome();
}

/// The user chose a file and its bytes were read.
final class AttachmentPicked extends AttachmentPickOutcome {
  final PickedAttachmentFile file;

  const AttachmentPicked(this.file);
}

/// The user dismissed the dialog without choosing a file.
final class AttachmentPickCancelled extends AttachmentPickOutcome {
  const AttachmentPickCancelled();
}

/// The platform picker failed or returned a file without a byte payload.
final class AttachmentPickFailed extends AttachmentPickOutcome {
  final String message;

  const AttachmentPickFailed(this.message);
}

/// Opens a platform file dialog or camera capture and returns the chosen file with its bytes.
abstract interface class AttachmentFilePicker {
  Future<AttachmentPickOutcome> pick(AttachmentPickKind kind);
}

const MethodChannel cameraCaptureChannel = MethodChannel(
  'com.ferrislm.app/camera_capture',
);

/// [AttachmentFilePicker] backed by `com.ferrislm.app/camera_capture` (Android/iOS native camera),
/// `<input type="file" accept="..." capture="environment">` (Web / Android Browser), and `file_picker`.
class PlatformAttachmentFilePicker implements AttachmentFilePicker {
  const PlatformAttachmentFilePicker();

  @override
  Future<AttachmentPickOutcome> pick(AttachmentPickKind kind) async {
    if (kIsWeb) {
      final AttachmentPickOutcome? webOutcome =
          await pickWithBrowserCaptureInput(kind);
      if (webOutcome != null) {
        return webOutcome;
      }
    }

    if (kind.isCameraCapture) {
      try {
        final String method = kind == AttachmentPickKind.cameraPhoto
            ? 'capturePhoto'
            : 'captureVideo';
        final Object? captured =
            await cameraCaptureChannel.invokeMethod<Object?>(method);
        if (captured is Map<Object?, Object?>) {
          final Object? rawBytes = captured['bytes'];
          final String name = (captured['filename'] as String?) ??
              (kind == AttachmentPickKind.cameraPhoto
                  ? 'camera_photo.jpg'
                  : 'camera_video.mp4');
          if (rawBytes is Uint8List && rawBytes.isNotEmpty) {
            return AttachmentPicked(
              PickedAttachmentFile(name: name, bytes: rawBytes),
            );
          }
        }
      } on MissingPluginException catch (e) {
        debugPrint(
          '[AttachmentFilePicker] camera_capture channel not registered ($e); opening media file picker for $kind',
        );
      } on PlatformException catch (err, stackTrace) {
        debugPrint(
          '[AttachmentFilePicker] camera_capture PlatformException (${err.code}): $err\n$stackTrace',
        );
        if (err.code == 'PERMISSION_DENIED') {
          return AttachmentPickFailed(
            err.message ??
                '${kind.requiredPermission.displayName} permission denied.',
          );
        }
      }
    }

    final PickedPlatformFile? file;
    try {
      file = await NativeFileDialogService.pickFile(
        filter: kind.fileFilter,
      );
    } on MissingPluginException catch (err, stackTrace) {
      debugPrint(
        '[AttachmentFilePicker] Native dialog unavailable: $err\n$stackTrace',
      );
      return AttachmentPickFailed('File picker unavailable: $err');
    } on PlatformException catch (err, stackTrace) {
      debugPrint(
        '[AttachmentFilePicker] PlatformException picking file (${err.code}): $err\n$stackTrace',
      );
      return AttachmentPickFailed(
        'File picker failed (${err.code}): ${err.message ?? err.toString()}',
      );
    } on Exception catch (err, stackTrace) {
      debugPrint(
          '[AttachmentFilePicker] Exception picking file: $err\n$stackTrace');
      return AttachmentPickFailed('File picker failed: $err');
    }
    if (file == null) {
      return const AttachmentPickCancelled();
    }
    final Uint8List bytes;
    try {
      bytes = await file.readAsBytes();
    } on Exception catch (err, stackTrace) {
      debugPrint(
        '[AttachmentFilePicker] Failed reading "${file.name}": $err\n$stackTrace',
      );
      return AttachmentPickFailed(
          'File picker failed reading "${file.name}": $err');
    }
    if (bytes.isEmpty) {
      return AttachmentPickFailed(
        'File picker returned no byte payload for "${file.name}".',
      );
    }
    return AttachmentPicked(
      PickedAttachmentFile(name: file.name, bytes: bytes),
    );
  }
}

/// Picker used by the attachment sheet; tests override it with an in-memory fake.
final Provider<AttachmentFilePicker> attachmentFilePickerProvider =
    Provider<AttachmentFilePicker>(
  (Ref ref) => const PlatformAttachmentFilePicker(),
);
