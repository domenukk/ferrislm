import 'dart:math' as math;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../constants/layout_constants.dart';
import 'foldable_posture.dart';

/// Resolved local coordinates for splitting two panes cleanly across a hinge/crease.
@immutable
final class LocalHingeSplit {
  const LocalHingeSplit({
    required this.leadingExtent,
    required this.hingeGap,
    required this.trailingExtent,
  });

  final double leadingExtent;
  final double hingeGap;
  final double trailingExtent;
}

/// Returns the horizontal safe-area inset on the left edge already consumed by ancestor
/// [SafeArea] widgets (0 when no ancestor [SafeArea] stripped `viewPadding.left`).
double resolveConsumedLeftInset(MediaQueryData mediaQuery) {
  return math.max(0.0, mediaQuery.viewPadding.left - mediaQuery.padding.left);
}

/// Estimates the global X coordinate of a container anchored to the trailing (right) side
/// of the viewport (such as a route body beside `AdaptiveNavRail`), accounting for any
/// trailing safe-area inset already consumed by an ancestor [SafeArea].
double resolveRightAnchoredGlobalLeft(
  MediaQueryData mediaQuery,
  double containerWidth,
) {
  final double consumedRight =
      math.max(0.0, mediaQuery.viewPadding.right - mediaQuery.padding.right);
  return (mediaQuery.size.width - consumedRight - containerWidth)
      .clamp(0.0, mediaQuery.size.width);
}

/// Estimates the global Y coordinate of a container anchored above the bottom safe-area /
/// soft keyboard inset (such as a `Scaffold` body in tabletop mode).
double resolveBottomAnchoredGlobalTop(
  MediaQueryData mediaQuery,
  double containerHeight,
) {
  final double consumedBottom = math.max(
    math.max(0.0, mediaQuery.viewPadding.bottom - mediaQuery.padding.bottom),
    mediaQuery.viewInsets.bottom,
  );
  return (mediaQuery.size.height - consumedBottom - containerHeight)
      .clamp(0.0, mediaQuery.size.height);
}

/// Computes a safe left/right split aligned to a vertical hinge/division rect in global
/// screen coordinates, returning `null` if either pane would fall below its minimum width.
///
/// When [isActiveFold] is true (e.g. book pose on iPhone Duo, Pixel Fold, or Galaxy Z Fold),
/// a 0-width flexible OLED fold is symmetrically expanded to at least
/// [LayoutConstants.foldableActiveCreaseMinGap] so content never hugs the bent crease.
LocalHingeSplit? computeLocalVerticalHingeSplit({
  required Rect? globalHingeRect,
  required double containerGlobalLeft,
  required double containerWidth,
  required double minLeadingWidth,
  required double minTrailingWidth,
  bool isActiveFold = false,
}) {
  if (globalHingeRect == null || containerWidth <= 0) {
    return null;
  }
  final double rawGap = globalHingeRect.width;
  final double minGap = isActiveFold
      ? LayoutConstants.foldableActiveCreaseMinGap
      : LayoutConstants.resizeDividerWidth;
  final double maxGap = math.max(minGap, containerWidth * 0.2);
  final double hingeGap = rawGap.clamp(minGap, maxGap);
  final double extraCentered = math.max(0.0, hingeGap - rawGap) * 0.5;
  final double localLeft =
      globalHingeRect.left - containerGlobalLeft - extraCentered;
  final double trailingExtent = containerWidth - localLeft - hingeGap;
  if (localLeft < minLeadingWidth || trailingExtent < minTrailingWidth) {
    return null;
  }
  return LocalHingeSplit(
    leadingExtent: localLeft,
    hingeGap: hingeGap,
    trailingExtent: trailingExtent,
  );
}

/// Computes a safe top/bottom split aligned to a horizontal hinge/division rect in global
/// screen coordinates (iPhone Duo / Android clamshell & fold tabletop pose), returning
/// `null` if either half would fall below its minimum usable height.
///
/// Symmetrically expands 0-height Android `DisplayFeatureType.fold` lines to at least
/// [LayoutConstants.foldableActiveCreaseMinGap] so controls stay clear of the bent crease.
LocalHingeSplit? computeLocalHorizontalHingeSplit({
  required Rect? globalHingeRect,
  required double containerGlobalTop,
  required double containerHeight,
  required double minTopHeight,
  required double minBottomHeight,
}) {
  if (globalHingeRect == null || containerHeight <= 0) {
    return null;
  }
  final double rawGap = globalHingeRect.height;
  final double minGap = LayoutConstants.foldableActiveCreaseMinGap;
  final double maxGap = math.max(minGap, containerHeight * 0.2);
  final double hingeGap = rawGap.clamp(minGap, maxGap);
  final double extraCentered = math.max(0.0, hingeGap - rawGap) * 0.5;
  final double localTop =
      globalHingeRect.top - containerGlobalTop - extraCentered;
  final double bottomHeight = containerHeight - localTop - hingeGap;
  if (localTop < minTopHeight || bottomHeight < minBottomHeight) {
    return null;
  }
  return LocalHingeSplit(
    leadingExtent: localTop,
    hingeGap: hingeGap,
    trailingExtent: bottomHeight,
  );
}

/// Injects iOS 27.1+ iPhone Duo hinge/reserved regions into Flutter's
/// [MediaQueryData.displayFeatures] when the engine provides none, so built-in
/// foldable-aware widgets (`DisplayFeatureSubScreen`, `showDialog`, Material sheets)
/// behave identically across both iOS and Android foldables.
class FoldableMediaQueryBridge extends ConsumerWidget {
  const FoldableMediaQueryBridge({required this.child, super.key});

  final Widget child;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final MediaQueryData? existing = MediaQuery.maybeOf(context);
    if (existing == null || existing.displayFeatures.isNotEmpty) {
      return child;
    }
    final FoldablePosture? iosPosture =
        ref.watch(foldablePostureProvider).valueOrNull;
    if (iosPosture == null) {
      return child;
    }
    final synthesized = iosPosture.toDisplayFeatures();
    if (synthesized.isEmpty) {
      return child;
    }
    return MediaQuery(
      data: existing.copyWith(displayFeatures: synthesized),
      child: child,
    );
  }
}

/// Adds extra top padding only when an active iOS 27.1+ `.occlusion` region (such as the
/// iPhone Duo inner camera) extends below the existing [SafeArea] top inset.
class FoldableOcclusionGuard extends ConsumerWidget {
  const FoldableOcclusionGuard({required this.child, super.key});

  final Widget child;

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final FoldablePosture posture = resolveEffectiveFoldablePosture(
      context,
      ref.watch(foldablePostureProvider).valueOrNull,
    );
    final EdgeInsets viewPadding = MediaQuery.paddingOf(context);
    final double extraTop = posture.topOcclusionClearance(viewPadding);
    if (extraTop <= 0.0) {
      return child;
    }
    return Padding(
      key: const Key('foldable_occlusion_top_padding'),
      padding: EdgeInsets.only(top: extraTop),
      child: child,
    );
  }
}

/// Horizontal dual-pane split that snaps cleanly to an iPhone Duo / foldable vertical
/// crease when present, preventing content from straddling the hinge.
class FoldableVerticalSplit extends StatelessWidget {
  const FoldableVerticalSplit({
    required this.leftChild,
    required this.rightChild,
    required this.fallbackLeftWidth,
    required this.containerWidth,
    required this.containerGlobalLeft,
    required this.verticalHingeRect,
    this.isActiveFold = false,
    this.minLeftWidth = LayoutConstants.foldableMinPaneWidth,
    this.minRightWidth = LayoutConstants.foldableMinPaneWidth,
    this.leftPaneKey,
    super.key,
  });

  final Widget leftChild;
  final Widget rightChild;
  final double fallbackLeftWidth;
  final double containerWidth;
  final double containerGlobalLeft;
  final Rect? verticalHingeRect;
  final bool isActiveFold;
  final double minLeftWidth;
  final double minRightWidth;
  final Key? leftPaneKey;

  @override
  Widget build(BuildContext context) {
    final LocalHingeSplit? split = computeLocalVerticalHingeSplit(
      globalHingeRect: verticalHingeRect,
      containerGlobalLeft: containerGlobalLeft,
      containerWidth: containerWidth,
      minLeadingWidth: minLeftWidth,
      minTrailingWidth: minRightWidth,
      isActiveFold: isActiveFold,
    );

    if (split != null) {
      return Row(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          SizedBox(
            key: leftPaneKey,
            width: split.leadingExtent,
            child: leftChild,
          ),
          SizedBox(
            key: const Key('foldable_vertical_hinge_gap'),
            width: split.hingeGap,
            child: const Center(
              child: VerticalDivider(width: 1, thickness: 1),
            ),
          ),
          Expanded(child: rightChild),
        ],
      );
    }

    return Row(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        SizedBox(
          key: leftPaneKey,
          width: fallbackLeftWidth,
          child: leftChild,
        ),
        const VerticalDivider(width: 1, thickness: 1),
        Expanded(child: rightChild),
      ],
    );
  }
}

/// Vertical split for iPhone Duo tabletop / flex posture (`partiallyOpen` + horizontal
/// crease): anchors [topChild] on the upright upper screen and [bottomChild] on the
/// angled lower deck with an explicit crease-clearance gap between them.
class FoldableTabletopSplit extends StatelessWidget {
  const FoldableTabletopSplit({
    required this.topChild,
    required this.bottomChild,
    required this.posture,
    this.enabled = true,
    this.minTopHeight = LayoutConstants.foldableTabletopMinTopHeight,
    this.minBottomHeight = LayoutConstants.foldableTabletopMinBottomHeight,
    super.key,
  });

  final Widget topChild;
  final Widget bottomChild;
  final FoldablePosture posture;
  final bool enabled;
  final double minTopHeight;
  final double minBottomHeight;

  @override
  Widget build(BuildContext context) {
    if (!enabled || !posture.isTabletop) {
      return Column(
        children: <Widget>[
          Expanded(child: topChild),
          bottomChild,
        ],
      );
    }

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final MediaQueryData mq = MediaQuery.of(context);
        final double containerGlobalTop =
            resolveBottomAnchoredGlobalTop(mq, constraints.maxHeight);
        final LocalHingeSplit? split = computeLocalHorizontalHingeSplit(
          globalHingeRect: posture.activeHorizontalDivision,
          containerGlobalTop: containerGlobalTop,
          containerHeight: constraints.maxHeight,
          minTopHeight: minTopHeight,
          minBottomHeight: minBottomHeight,
        );

        if (split == null) {
          return Column(
            children: <Widget>[
              Expanded(child: topChild),
              bottomChild,
            ],
          );
        }

        final ThemeData theme = Theme.of(context);
        return Column(
          children: <Widget>[
            SizedBox(
              key: const Key('foldable_tabletop_upper_pane'),
              height: split.leadingExtent,
              child: topChild,
            ),
            SizedBox(
              key: const Key('foldable_horizontal_hinge_gap'),
              height: split.hingeGap,
              child: Center(
                child: Divider(
                  height: 1,
                  thickness: 1,
                  color: theme.colorScheme.outlineVariant.withValues(
                    alpha: 0.45,
                  ),
                ),
              ),
            ),
            Expanded(
              key: const Key('foldable_tabletop_lower_deck'),
              child: Align(
                alignment: Alignment.bottomCenter,
                child: SingleChildScrollView(
                  child: bottomChild,
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}
