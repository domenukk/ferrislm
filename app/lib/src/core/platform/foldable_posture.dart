import 'dart:async';
import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart'
    show TargetPlatform, defaultTargetPlatform, immutable, kIsWeb, listEquals;
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

/// Physical hinge posture reported by iOS 27.1+ (`UIHinge.Status`) or Android `DisplayFeature`.
enum FoldableHingeStatus {
  unknown,
  closed,
  partiallyOpen,
  fullyOpen;

  static FoldableHingeStatus fromWireName(String? raw) {
    switch (raw) {
      case 'closed':
        return FoldableHingeStatus.closed;
      case 'partiallyOpen':
      case 'partially_open':
        return FoldableHingeStatus.partiallyOpen;
      case 'fullyOpen':
      case 'fully_open':
        return FoldableHingeStatus.fullyOpen;
      default:
        return FoldableHingeStatus.unknown;
    }
  }
}

/// Reserved screen area reported by iOS 27.1+ (`UIView.ReservedRegion`) or Android `DisplayFeature`.
///
/// Covers both `.division` (fold/crease bands where dual-pane or tabletop UI should split)
/// and `.occlusion` (hardware cutouts such as the iPhone Duo inner camera).
@immutable
final class ReservedDisplayRegion {
  const ReservedDisplayRegion({
    required this.frame,
    required this.isActive,
    this.margins = EdgeInsets.zero,
  });

  /// Frame in logical screen points, including interaction margins.
  final Rect frame;

  /// Whether the system currently considers this region active.
  final bool isActive;

  /// Extra margins reserved around interactive controls.
  final EdgeInsets margins;

  /// True when the crease/region divides the viewport into left and right halves (book pose).
  bool get isVertical => frame.height > frame.width;

  /// True when the crease/region divides the viewport into top and bottom halves (tabletop pose).
  bool get isHorizontal => frame.width >= frame.height;

  static ReservedDisplayRegion? fromChannelMap(Object? raw) {
    if (raw is! Map<Object?, Object?>) {
      return null;
    }
    final double x = _asDouble(raw['x']);
    final double y = _asDouble(raw['y']);
    final double width = _asDouble(raw['width']);
    final double height = _asDouble(raw['height']);
    if (width <= 0 && height <= 0) {
      return null;
    }
    final bool isActive = raw['isActive'] == true;
    final EdgeInsets margins = EdgeInsets.fromLTRB(
      _asDouble(raw['marginLeft']),
      _asDouble(raw['marginTop']),
      _asDouble(raw['marginRight']),
      _asDouble(raw['marginBottom']),
    );
    return ReservedDisplayRegion(
      frame: Rect.fromLTWH(x, y, width, height),
      isActive: isActive,
      margins: margins,
    );
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        other is ReservedDisplayRegion &&
            frame == other.frame &&
            isActive == other.isActive &&
            margins == other.margins;
  }

  @override
  int get hashCode => Object.hash(frame, isActive, margins);
}

/// Unified cross-platform foldable geometry snapshot for iPhone Duo (iOS 27.1+)
/// and Android foldables (e.g. Pixel Fold via `MediaQuery.displayFeatures`).
@immutable
final class FoldablePosture {
  const FoldablePosture({
    this.hasHinge = false,
    this.status = FoldableHingeStatus.unknown,
    this.angleRad,
    this.divisionRegions = const <ReservedDisplayRegion>[],
    this.occlusionRegions = const <ReservedDisplayRegion>[],
  });

  static const FoldablePosture none = FoldablePosture();

  /// Whether the current display hierarchy exposes a physical foldable hinge or division region.
  final bool hasHinge;

  /// Current hinge posture.
  final FoldableHingeStatus status;

  /// Hinge angle in radians when reported by hardware (`0` closed -> `pi` flat).
  final double? angleRad;

  /// Crease/division regions in logical screen coordinates.
  final List<ReservedDisplayRegion> divisionRegions;

  /// Occlusion regions (e.g. inner camera) in logical screen coordinates.
  final List<ReservedDisplayRegion> occlusionRegions;

  /// Hinge angle in degrees, if reported.
  double? get angleDegrees =>
      angleRad == null ? null : angleRad! * (180.0 / math.pi);

  /// Active vertical division region (book pose or Android vertical hinge).
  Rect? get activeVerticalDivision {
    for (final ReservedDisplayRegion region in divisionRegions) {
      if (region.isActive && region.isVertical) {
        return region.frame;
      }
    }
    return null;
  }

  /// Active horizontal division region (tabletop / flex pose).
  Rect? get activeHorizontalDivision {
    for (final ReservedDisplayRegion region in divisionRegions) {
      if (region.isActive && region.isHorizontal) {
        return region.frame;
      }
    }
    return null;
  }

  /// Best vertical division crease for snapping dual-pane layouts, preferring an active
  /// division and falling back to an inactive physical crease when unfolded flat.
  Rect? get preferredVerticalDivision {
    final Rect? active = activeVerticalDivision;
    if (active != null) {
      return active;
    }
    for (final ReservedDisplayRegion region in divisionRegions) {
      if (region.isVertical) {
        return region.frame;
      }
    }
    return null;
  }

  /// True when the device is half-open with a horizontal crease (tabletop / flex mode).
  bool get isTabletop =>
      status == FoldableHingeStatus.partiallyOpen &&
      activeHorizontalDivision != null;

  /// True when the device is half-open with a vertical crease (book mode).
  bool get isBookFolded =>
      status == FoldableHingeStatus.partiallyOpen &&
      activeVerticalDivision != null;

  /// Converts this posture into standard Flutter [ui.DisplayFeature] entries so built-in
  /// foldable-aware widgets (`DisplayFeatureSubScreen`, `showDialog`, Material overlays)
  /// automatically avoid the iPhone Duo crease and inner camera just like on Android.
  List<ui.DisplayFeature> toDisplayFeatures() {
    if (divisionRegions.isEmpty && occlusionRegions.isEmpty) {
      return const <ui.DisplayFeature>[];
    }
    final ui.DisplayFeatureState featureState = switch (status) {
      FoldableHingeStatus.partiallyOpen =>
        ui.DisplayFeatureState.postureHalfOpened,
      FoldableHingeStatus.fullyOpen => ui.DisplayFeatureState.postureFlat,
      FoldableHingeStatus.closed ||
      FoldableHingeStatus.unknown =>
        ui.DisplayFeatureState.unknown,
    };
    final List<ui.DisplayFeature> out = <ui.DisplayFeature>[];
    for (final ReservedDisplayRegion region in divisionRegions) {
      out.add(
        ui.DisplayFeature(
          bounds: region.frame,
          type: region.isActive && status == FoldableHingeStatus.partiallyOpen
              ? ui.DisplayFeatureType.hinge
              : ui.DisplayFeatureType.fold,
          state: featureState,
        ),
      );
    }
    for (final ReservedDisplayRegion region in occlusionRegions) {
      if (region.isActive) {
        out.add(
          ui.DisplayFeature(
            bounds: region.frame,
            type: ui.DisplayFeatureType.cutout,
            state: ui.DisplayFeatureState.unknown,
          ),
        );
      }
    }
    return List<ui.DisplayFeature>.unmodifiable(out);
  }

  /// Extra top clearance needed beyond [viewPadding] to avoid an active top-edge
  /// `.occlusion` region (such as the iPhone Duo inner camera when activated).
  double topOcclusionClearance(EdgeInsets viewPadding) {
    const double topChromeBandMaxY = 80.0;
    double requiredTop = viewPadding.top;
    for (final ReservedDisplayRegion region in occlusionRegions) {
      if (!region.isActive) {
        continue;
      }
      if (region.frame.top <= topChromeBandMaxY &&
          region.frame.bottom > requiredTop) {
        requiredTop = region.frame.bottom;
      }
    }
    return math.max(0.0, requiredTop - viewPadding.top);
  }

  /// Parse a platform-channel snapshot emitted by `FoldablePosturePlugin.swift`.
  factory FoldablePosture.fromChannelMap(Map<Object?, Object?> raw) {
    final List<ReservedDisplayRegion> divisions = _parseRegions(
      raw['divisionRegions'],
    );
    final List<ReservedDisplayRegion> occlusions = _parseRegions(
      raw['occlusionRegions'],
    );
    final bool hasHinge = raw['hasHinge'] == true || divisions.isNotEmpty;
    final FoldableHingeStatus status = FoldableHingeStatus.fromWireName(
      raw['status'] as String?,
    );
    final Object? angleObj = raw['angleRad'];
    final double? angleRad =
        angleObj is num && angleObj.isFinite ? angleObj.toDouble() : null;
    return FoldablePosture(
      hasHinge: hasHinge,
      status: status,
      angleRad: angleRad,
      divisionRegions: divisions,
      occlusionRegions: occlusions,
    );
  }

  /// Build a unified [FoldablePosture] from Flutter's [MediaQueryData.displayFeatures]
  /// (populated natively on Android foldables such as Pixel Fold).
  factory FoldablePosture.fromDisplayFeatures(
    List<ui.DisplayFeature> features,
  ) {
    if (features.isEmpty) {
      return FoldablePosture.none;
    }
    final List<ReservedDisplayRegion> divisions = <ReservedDisplayRegion>[];
    final List<ReservedDisplayRegion> occlusions = <ReservedDisplayRegion>[];
    FoldableHingeStatus status = FoldableHingeStatus.unknown;

    for (final ui.DisplayFeature feature in features) {
      if (feature.type == ui.DisplayFeatureType.hinge ||
          feature.type == ui.DisplayFeatureType.fold) {
        final bool isHalfOpen =
            feature.state == ui.DisplayFeatureState.postureHalfOpened;
        final bool isFlat = feature.state == ui.DisplayFeatureState.postureFlat;
        if (isHalfOpen) {
          status = FoldableHingeStatus.partiallyOpen;
        } else if (isFlat && status == FoldableHingeStatus.unknown) {
          status = FoldableHingeStatus.fullyOpen;
        }
        divisions.add(
          ReservedDisplayRegion(
            frame: feature.bounds,
            isActive: isHalfOpen || feature.type == ui.DisplayFeatureType.hinge,
          ),
        );
      } else if (feature.type == ui.DisplayFeatureType.cutout) {
        occlusions.add(
          ReservedDisplayRegion(frame: feature.bounds, isActive: true),
        );
      }
    }

    if (divisions.isEmpty && occlusions.isEmpty) {
      return FoldablePosture.none;
    }
    return FoldablePosture(
      hasHinge: divisions.isNotEmpty,
      status: status,
      divisionRegions: divisions,
      occlusionRegions: occlusions,
    );
  }

  @override
  bool operator ==(Object other) {
    return identical(this, other) ||
        other is FoldablePosture &&
            hasHinge == other.hasHinge &&
            status == other.status &&
            angleRad == other.angleRad &&
            listEquals(divisionRegions, other.divisionRegions) &&
            listEquals(occlusionRegions, other.occlusionRegions);
  }

  @override
  int get hashCode => Object.hash(
        hasHinge,
        status,
        angleRad,
        Object.hashAll(divisionRegions),
        Object.hashAll(occlusionRegions),
      );
}

List<ReservedDisplayRegion> _parseRegions(Object? rawList) {
  if (rawList is! List<Object?>) {
    return const <ReservedDisplayRegion>[];
  }
  final List<ReservedDisplayRegion> parsed = <ReservedDisplayRegion>[];
  for (final Object? item in rawList) {
    final ReservedDisplayRegion? region =
        ReservedDisplayRegion.fromChannelMap(item);
    if (region != null) {
      parsed.add(region);
    }
  }
  return List<ReservedDisplayRegion>.unmodifiable(parsed);
}

double _asDouble(Object? value) =>
    value is num && value.isFinite ? value.toDouble() : 0.0;

const MethodChannel _kFoldableMethodChannel = MethodChannel(
  'com.ferrislm.app/foldable_posture',
);
const EventChannel _kFoldableEventChannel = EventChannel(
  'com.ferrislm.app/foldable_posture/events',
);

/// Streams live native iOS 27.1+ iPhone Duo hinge/reserved-region updates.
///
/// Returns an empty stream on non-iOS platforms (which read `MediaQuery.displayFeatures`)
/// and degrades safely to [FoldablePosture.none] when the plugin is absent in unit tests.
final StreamProvider<FoldablePosture> foldablePostureProvider =
    StreamProvider<FoldablePosture>((Ref ref) {
  if (kIsWeb || defaultTargetPlatform != TargetPlatform.iOS) {
    return Stream<FoldablePosture>.value(FoldablePosture.none);
  }
  final StreamController<FoldablePosture> controller =
      StreamController<FoldablePosture>();
  StreamSubscription<dynamic>? sub;

  Future<void> fetchInitial() async {
    try {
      final Object? raw = await _kFoldableMethodChannel.invokeMethod<Object?>(
        'getPosture',
      );
      if (!controller.isClosed && raw is Map<Object?, Object?>) {
        controller.add(FoldablePosture.fromChannelMap(raw));
      }
    } on MissingPluginException {
      if (!controller.isClosed) {
        controller.add(FoldablePosture.none);
      }
    } on PlatformException {
      if (!controller.isClosed) {
        controller.add(FoldablePosture.none);
      }
    }
  }

  unawaited(fetchInitial());

  try {
    sub = _kFoldableEventChannel.receiveBroadcastStream().listen(
      (dynamic event) {
        if (!controller.isClosed && event is Map<Object?, Object?>) {
          controller.add(FoldablePosture.fromChannelMap(event));
        }
      },
      onError: (Object error, StackTrace stackTrace) {
        if (!controller.isClosed) {
          controller.add(FoldablePosture.none);
        }
      },
    );
  } on MissingPluginException {
    if (!controller.isClosed) {
      controller.add(FoldablePosture.none);
    }
  } on PlatformException {
    if (!controller.isClosed) {
      controller.add(FoldablePosture.none);
    }
  }

  ref.onDispose(() {
    unawaited(sub?.cancel());
    unawaited(controller.close());
  });
  return controller.stream.distinct();
});

/// Merges native iOS 27.1+ [nativePosture] with Flutter's [MediaQuery.displayFeaturesOf].
FoldablePosture resolveEffectiveFoldablePosture(
  BuildContext context,
  FoldablePosture? nativePosture,
) {
  if (nativePosture != null &&
      (nativePosture.hasHinge ||
          nativePosture.divisionRegions.isNotEmpty ||
          nativePosture.occlusionRegions.isNotEmpty)) {
    return nativePosture;
  }
  final List<ui.DisplayFeature> features = MediaQuery.displayFeaturesOf(
    context,
  );
  return FoldablePosture.fromDisplayFeatures(features);
}
