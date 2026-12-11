import 'package:flutter/foundation.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import 'runtime_permission_service_io.dart'
    if (dart.library.js_interop) 'runtime_permission_service_web.dart';
export 'runtime_permission_service_io.dart'
    if (dart.library.js_interop) 'runtime_permission_service_web.dart'
    show createRuntimePermissionService;

/// Capability domains that require Just-In-Time (JIT) OS or Browser permission prompts.
enum RuntimePermissionKind {
  microphone(
    wireName: 'microphone',
    displayName: 'Microphone',
    rationale:
        'Microphone access is required to record voice dictation and multimodal audio clips.',
    androidPermissions: <String>['android.permission.RECORD_AUDIO'],
    iosPermissionKey: 'microphone',
    webPermissionName: 'microphone',
  ),
  camera(
    wireName: 'camera',
    displayName: 'Camera',
    rationale:
        'Camera access is required to capture photos directly into multimodal prompts.',
    androidPermissions: <String>['android.permission.CAMERA'],
    iosPermissionKey: 'camera',
    webPermissionName: 'camera',
  ),
  cameraWithMicrophone(
    wireName: 'camera_with_microphone',
    displayName: 'Camera & Microphone',
    rationale:
        'Camera and microphone access are required to record multimodal video clips with audio.',
    androidPermissions: <String>[
      'android.permission.CAMERA',
      'android.permission.RECORD_AUDIO',
    ],
    iosPermissionKey: 'camera_with_microphone',
    webPermissionName: 'camera_with_microphone',
  ),
  photoLibrary(
    wireName: 'photo_library',
    displayName: 'Photo Library',
    rationale:
        'Photo library access is required to attach images for visual analysis.',
    androidPermissions: <String>['android.permission.READ_MEDIA_IMAGES'],
    iosPermissionKey: 'photo_library',
    webPermissionName: 'file_picker_image',
  ),
  videoLibrary(
    wireName: 'video_library',
    displayName: 'Video Library',
    rationale:
        'Video library access is required to attach video clips for perceptual frame sampling.',
    androidPermissions: <String>['android.permission.READ_MEDIA_VIDEO'],
    iosPermissionKey: 'photo_library',
    webPermissionName: 'file_picker_video',
  ),
  audioLibrary(
    wireName: 'audio_library',
    displayName: 'Audio Library',
    rationale:
        'Audio file access is required to attach voice and audio recordings.',
    androidPermissions: <String>['android.permission.READ_MEDIA_AUDIO'],
    iosPermissionKey: 'media_library',
    webPermissionName: 'file_picker_audio',
  ),
  notifications(
    wireName: 'notifications',
    displayName: 'Notifications & Background Execution',
    rationale:
        'Notification permission is required to keep foreground inference active and notify when background turns complete.',
    androidPermissions: <String>['android.permission.POST_NOTIFICATIONS'],
    iosPermissionKey: 'notifications',
    webPermissionName: 'notifications',
  ),
  calendar(
    wireName: 'calendar',
    displayName: 'Calendar',
    rationale:
        'Calendar permission is required when you ask the assistant to inspect or schedule events.',
    androidPermissions: <String>[
      'android.permission.READ_CALENDAR',
      'android.permission.WRITE_CALENDAR',
    ],
    iosPermissionKey: 'calendar',
    webPermissionName: 'calendar',
  ),
  contacts(
    wireName: 'contacts',
    displayName: 'Contacts',
    rationale:
        'Contacts permission is required when you ask the assistant to look up people or contact details.',
    androidPermissions: <String>[
      'android.permission.READ_CONTACTS',
      'android.permission.WRITE_CONTACTS',
    ],
    iosPermissionKey: 'contacts',
    webPermissionName: 'contacts',
  ),
  location(
    wireName: 'location',
    displayName: 'Location',
    rationale:
        'Location permission is required when you invoke location-aware assistant tools.',
    androidPermissions: <String>[
      'android.permission.ACCESS_FINE_LOCATION',
      'android.permission.ACCESS_COARSE_LOCATION',
    ],
    iosPermissionKey: 'location',
    webPermissionName: 'geolocation',
  ),
  sensors(
    wireName: 'sensors',
    displayName: 'Motion & Activity Sensors',
    rationale:
        'Motion and sensor permissions are required when querying activity or hardware telemetry.',
    androidPermissions: <String>[
      'android.permission.ACTIVITY_RECOGNITION',
      'android.permission.BODY_SENSORS',
    ],
    iosPermissionKey: 'motion',
    webPermissionName: 'accelerometer',
  );

  const RuntimePermissionKind({
    required this.wireName,
    required this.displayName,
    required this.rationale,
    required this.androidPermissions,
    required this.iosPermissionKey,
    required this.webPermissionName,
  });

  final String wireName;
  final String displayName;
  final String rationale;
  final List<String> androidPermissions;
  final String iosPermissionKey;
  final String webPermissionName;
}

/// Result status of a Just-In-Time runtime permission check or prompt.
enum RuntimePermissionGrantStatus {
  granted('granted'),
  denied('denied'),
  permanentlyDenied('permanently_denied'),
  unsupported('unsupported');

  const RuntimePermissionGrantStatus(this.wireName);

  final String wireName;

  static RuntimePermissionGrantStatus fromWire(String raw) {
    for (final RuntimePermissionGrantStatus candidate in values) {
      if (candidate.wireName == raw) return candidate;
    }
    return RuntimePermissionGrantStatus.denied;
  }
}

/// Platform surface that handled the runtime permission request.
enum RuntimePermissionSurface {
  android('android'),
  ios('ios'),
  browser('browser'),
  desktopNative('desktop_native');

  const RuntimePermissionSurface(this.wireName);

  final String wireName;
}

/// Strongly-typed result of a Just-In-Time permission check or prompt.
@immutable
class RuntimePermissionOutcome {
  final RuntimePermissionKind kind;
  final RuntimePermissionGrantStatus status;
  final RuntimePermissionSurface surface;
  final String? message;

  const RuntimePermissionOutcome({
    required this.kind,
    required this.status,
    required this.surface,
    this.message,
  });

  bool get isGranted => status == RuntimePermissionGrantStatus.granted;

  String get userFacingErrorMessage =>
      message ??
      '${kind.displayName} permission was denied (${surface.wireName}). ${kind.rationale}';
}

/// Service that checks and requests OS / Browser permissions Just-In-Time (at the moment
/// a user triggers microphone recording, camera photo/video capture, media attachment, background service, or device tools).
abstract interface class RuntimePermissionService {
  /// Checks current grant status without displaying an OS/Browser prompt if possible.
  Future<RuntimePermissionOutcome> checkPermission(RuntimePermissionKind kind);

  /// Requests the permission Just-In-Time if not already granted.
  Future<RuntimePermissionOutcome> ensurePermission(RuntimePermissionKind kind);
}

/// Recorded browser `getUserMedia` or `Notification.requestPermission` invocation.
@immutable
class BrowserPermissionPromptCall {
  final RuntimePermissionKind kind;
  final RuntimePermissionSurface surface;
  final Map<String, Object?> mediaConstraints;
  final String? htmlInputAccept;
  final String? htmlInputCapture;

  const BrowserPermissionPromptCall({
    required this.kind,
    required this.surface,
    required this.mediaConstraints,
    this.htmlInputAccept,
    this.htmlInputCapture,
  });
}

/// Deterministic Web Browser (`RuntimePermissionSurface.browser`) implementation of
/// [RuntimePermissionService] that models standard W3C `navigator.permissions.query`,
/// `navigator.mediaDevices.getUserMedia({video: {facingMode: {ideal: 'environment'}}, audio: ...})`,
/// and `Notification.requestPermission()` uniformly across all desktop and mobile browsers.
class SimulatedBrowserRuntimePermissionService
    implements RuntimePermissionService {
  SimulatedBrowserRuntimePermissionService({
    Map<RuntimePermissionKind, RuntimePermissionGrantStatus>? initialGrants,
    this.promptResponder,
  }) : _grants = Map<RuntimePermissionKind, RuntimePermissionGrantStatus>.from(
          initialGrants ??
              const <RuntimePermissionKind, RuntimePermissionGrantStatus>{},
        );

  final Map<RuntimePermissionKind, RuntimePermissionGrantStatus> _grants;
  final RuntimePermissionGrantStatus Function(RuntimePermissionKind kind)?
      promptResponder;
  final List<BrowserPermissionPromptCall> promptCalls =
      <BrowserPermissionPromptCall>[];

  RuntimePermissionSurface get surface => RuntimePermissionSurface.browser;

  void setGrantStatus(
    RuntimePermissionKind kind,
    RuntimePermissionGrantStatus status,
  ) {
    _grants[kind] = status;
  }

  @override
  Future<RuntimePermissionOutcome> checkPermission(
    RuntimePermissionKind kind,
  ) async {
    final RuntimePermissionGrantStatus status =
        _grants[kind] ?? RuntimePermissionGrantStatus.denied;
    return RuntimePermissionOutcome(
      kind: kind,
      status: status,
      surface: surface,
      message: status == RuntimePermissionGrantStatus.granted
          ? null
          : '${kind.displayName} permission is currently ${status.wireName} in browser.',
    );
  }

  @override
  Future<RuntimePermissionOutcome> ensurePermission(
    RuntimePermissionKind kind,
  ) async {
    final Map<String, Object?> constraints = switch (kind) {
      RuntimePermissionKind.microphone => <String, Object?>{'audio': true},
      RuntimePermissionKind.camera => <String, Object?>{
          'video': <String, Object?>{
            'facingMode': <String, Object?>{'ideal': 'environment'},
          },
        },
      RuntimePermissionKind.cameraWithMicrophone => <String, Object?>{
          'video': <String, Object?>{
            'facingMode': <String, Object?>{'ideal': 'environment'},
          },
          'audio': true,
        },
      RuntimePermissionKind.notifications => <String, Object?>{
          'notificationPrompt': true,
        },
      _ => <String, Object?>{'fileInput': kind.webPermissionName},
    };

    final (String? accept, String? capture) = switch (kind) {
      RuntimePermissionKind.camera => ('image/*', 'environment'),
      RuntimePermissionKind.cameraWithMicrophone => ('video/*', 'environment'),
      RuntimePermissionKind.photoLibrary => ('image/*', null),
      RuntimePermissionKind.videoLibrary => ('video/*', null),
      RuntimePermissionKind.audioLibrary => ('audio/*', null),
      _ => (null, null),
    };

    promptCalls.add(
      BrowserPermissionPromptCall(
        kind: kind,
        surface: surface,
        mediaConstraints: constraints,
        htmlInputAccept: accept,
        htmlInputCapture: capture,
      ),
    );

    final RuntimePermissionGrantStatus resolved = _grants[kind] ??
        (promptResponder != null
            ? promptResponder!(kind)
            : RuntimePermissionGrantStatus.granted);
    _grants[kind] = resolved;

    return RuntimePermissionOutcome(
      kind: kind,
      status: resolved,
      surface: surface,
      message: resolved == RuntimePermissionGrantStatus.granted
          ? null
          : '${kind.displayName} access denied in browser. Please allow ${kind.displayName.toLowerCase()} in site settings.',
    );
  }
}

/// Riverpod provider for [RuntimePermissionService].
final Provider<RuntimePermissionService> runtimePermissionServiceProvider =
    Provider<RuntimePermissionService>((Ref ref) {
  return createRuntimePermissionService();
});
