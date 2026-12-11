import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/agent_settings_constants.dart';
import 'package:ferrislm_app/src/core/constants/composer_constants.dart';
import 'package:ferrislm_app/src/core/platform/foldable_posture.dart';
import 'package:ferrislm_app/src/core/platform/foldable_split_layout.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/chat/presentation/chat_screen.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_bottom_nav.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_nav_rail.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';

import '../helpers/mock_backend_service.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  ensureDefaultTestBackendRegistered();

  group('FoldablePosture iOS 27.1+ & Android model', () {
    test('parses iPhone Duo book pose and inner camera occlusion payload', () {
      final FoldablePosture posture = FoldablePosture.fromChannelMap(
        <Object?, Object?>{
          'hasHinge': true,
          'status': 'partiallyOpen',
          'angleRad': math.pi * 0.75,
          'divisionRegions': <Object?>[
            <Object?, Object?>{
              'x': 437.0,
              'y': 0.0,
              'width': 16.0,
              'height': 626.0,
              'isActive': true,
              'marginTop': 0.0,
              'marginLeft': 4.0,
              'marginBottom': 0.0,
              'marginRight': 4.0,
            },
          ],
          'occlusionRegions': <Object?>[
            <Object?, Object?>{
              'x': 640.0,
              'y': 8.0,
              'width': 32.0,
              'height': 32.0,
              'isActive': true,
            },
          ],
        },
      );

      expect(posture.hasHinge, isTrue);
      expect(posture.status, FoldableHingeStatus.partiallyOpen);
      expect(posture.angleDegrees, closeTo(135.0, 0.01));
      expect(posture.isBookFolded, isTrue);
      expect(posture.isTabletop, isFalse);
      expect(
        posture.activeVerticalDivision,
        const Rect.fromLTWH(437.0, 0.0, 16.0, 626.0),
      );
      expect(
        posture.topOcclusionClearance(const EdgeInsets.only(top: 20.0)),
        closeTo(20.0, 0.01),
      );
      expect(
        posture.topOcclusionClearance(const EdgeInsets.only(top: 44.0)),
        0.0,
      );
    });

    test('parses iPhone Duo tabletop pose (partiallyOpen + horizontal crease)',
        () {
      final FoldablePosture posture = FoldablePosture.fromChannelMap(
        <Object?, Object?>{
          'hasHinge': true,
          'status': 'partiallyOpen',
          'angleRad': math.pi * 0.55,
          'divisionRegions': <Object?>[
            <Object?, Object?>{
              'x': 0.0,
              'y': 305.0,
              'width': 890.0,
              'height': 16.0,
              'isActive': true,
            },
          ],
          'occlusionRegions': const <Object?>[],
        },
      );

      expect(posture.isTabletop, isTrue);
      expect(posture.isBookFolded, isFalse);
      expect(
        posture.activeHorizontalDivision,
        const Rect.fromLTWH(0.0, 305.0, 890.0, 16.0),
      );
    });

    test('prefers active division and falls back to flat physical crease', () {
      const FoldablePosture flatDuo = FoldablePosture(
        hasHinge: true,
        status: FoldableHingeStatus.fullyOpen,
        angleRad: math.pi,
        divisionRegions: <ReservedDisplayRegion>[
          ReservedDisplayRegion(
            frame: Rect.fromLTWH(309.0, 0.0, 8.0, 890.0),
            isActive: false,
          ),
        ],
      );

      expect(flatDuo.activeVerticalDivision, isNull);
      expect(
        flatDuo.preferredVerticalDivision,
        const Rect.fromLTWH(309.0, 0.0, 8.0, 890.0),
      );
    });

    test('unifies Android DisplayFeature hinge/fold into FoldablePosture', () {
      final FoldablePosture androidTabletop =
          FoldablePosture.fromDisplayFeatures(
        const <ui.DisplayFeature>[
          ui.DisplayFeature(
            bounds: Rect.fromLTWH(0.0, 340.0, 840.0, 12.0),
            type: ui.DisplayFeatureType.fold,
            state: ui.DisplayFeatureState.postureHalfOpened,
          ),
        ],
      );

      expect(androidTabletop.hasHinge, isTrue);
      expect(androidTabletop.status, FoldableHingeStatus.partiallyOpen);
      expect(androidTabletop.isTabletop, isTrue);
      expect(
        androidTabletop.activeHorizontalDivision,
        const Rect.fromLTWH(0.0, 340.0, 840.0, 12.0),
      );
    });
  });

  group('iPhone Duo Layout Widgets', () {
    testWidgets(
      'FoldableOcclusionGuard pads only when active inner camera exceeds SafeArea',
      (WidgetTester tester) async {
        const FoldablePosture duoOcclusion = FoldablePosture(
          hasHinge: true,
          status: FoldableHingeStatus.fullyOpen,
          occlusionRegions: <ReservedDisplayRegion>[
            ReservedDisplayRegion(
              frame: Rect.fromLTWH(640.0, 10.0, 28.0, 36.0),
              isActive: true,
            ),
          ],
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              foldablePostureProvider.overrideWith(
                (Ref ref) => Stream<FoldablePosture>.value(duoOcclusion),
              ),
            ],
            child: const MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(
                  size: Size(890, 626),
                  padding: EdgeInsets.only(top: 20),
                ),
                child: FoldableOcclusionGuard(
                  child: SizedBox(key: Key('guarded_child')),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder padFinder = find.byKey(
          const Key('foldable_occlusion_top_padding'),
        );
        expect(padFinder, findsOneWidget);
        final Padding padWidget = tester.widget<Padding>(padFinder);
        expect(padWidget.padding, const EdgeInsets.only(top: 26.0));
      },
    );

    testWidgets(
      'SettingsScreen adapts cleanly across iPhone Duo outer (466x678) and unfolded portrait/landscape creases',
      (WidgetTester tester) async {
        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);

        Future<void> pumpSettingsFor({
          required Size size,
          required FoldablePosture posture,
          EdgeInsets padding = EdgeInsets.zero,
        }) async {
          tester.view.physicalSize = size;
          tester.view.devicePixelRatio = 1.0;

          final ProviderContainer container = ProviderContainer(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              secureTokenStorageProvider.overrideWithValue(
                KeystoreSecureTokenStorage(
                  forceVolatileTestMode: true,
                  customMasterKey: Uint8List.fromList(
                    List<int>.filled(32, 0x5A),
                  ),
                ),
              ),
              foldablePostureProvider.overrideWith(
                (Ref ref) => Stream<FoldablePosture>.value(posture),
              ),
            ],
          );
          addTearDown(container.dispose);
          await container.read(settingsProvider.notifier).initialLoad;

          await tester.pumpWidget(
            UncontrolledProviderScope(
              container: container,
              child: MaterialApp(
                home: MediaQuery(
                  data: MediaQueryData(size: size, padding: padding),
                  child: const SettingsScreen(),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
        }

        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        // 1. iPhone Duo 5.4" outer display (466x678 pt): single-pane.
        await pumpSettingsFor(
          size: const Size(466, 678),
          posture: const FoldablePosture(
            hasHinge: true,
            status: FoldableHingeStatus.closed,
          ),
        );
        expect(
          find.byKey(
            const Key(AgentSettingsConstants.settingsCategoryLeftPaneKey),
          ),
          findsNothing,
        );

        // 2. iPhone Duo 7.6" unfolded landscape (890x626 pt) with vertical crease at x=437..453
        //    and asymmetric safe area.
        await pumpSettingsFor(
          size: const Size(890, 626),
          padding: const EdgeInsets.only(left: 16, right: 0),
          posture: const FoldablePosture(
            hasHinge: true,
            status: FoldableHingeStatus.partiallyOpen,
            angleRad: math.pi * 0.8,
            divisionRegions: <ReservedDisplayRegion>[
              ReservedDisplayRegion(
                frame: Rect.fromLTWH(437.0, 0.0, 16.0, 626.0),
                isActive: true,
              ),
            ],
          ),
        );
        final Finder leftPane = find.byKey(
          const Key(AgentSettingsConstants.settingsCategoryLeftPaneKey),
        );
        final Finder hingeGap = find.byKey(
          const Key('foldable_vertical_hinge_gap'),
        );
        expect(leftPane, findsOneWidget);
        expect(hingeGap, findsOneWidget);
        expect(tester.getSize(leftPane).width, closeTo(437.0, 0.5));
        expect(tester.getSize(hingeGap).width, closeTo(16.0, 0.5));

        // 3. iPhone Duo 7.6" unfolded portrait (626x890 pt) with physical vertical crease at x=305..321.
        await pumpSettingsFor(
          size: const Size(626, 890),
          posture: const FoldablePosture(
            hasHinge: true,
            status: FoldableHingeStatus.fullyOpen,
            angleRad: math.pi,
            divisionRegions: <ReservedDisplayRegion>[
              ReservedDisplayRegion(
                frame: Rect.fromLTWH(305.0, 0.0, 16.0, 890.0),
                isActive: false,
              ),
            ],
          ),
        );
        expect(leftPane, findsOneWidget);
        expect(hingeGap, findsOneWidget);
        expect(tester.getSize(leftPane).width, closeTo(305.0, 0.5));
      },
    );

    testWidgets(
      'ChatScreen enters tabletop split on iPhone Duo partiallyOpen horizontal crease',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(890, 626);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const FoldablePosture tabletopDuo = FoldablePosture(
          hasHinge: true,
          status: FoldableHingeStatus.partiallyOpen,
          angleRad: math.pi * 0.55,
          divisionRegions: <ReservedDisplayRegion>[
            ReservedDisplayRegion(
              frame: Rect.fromLTWH(0.0, 305.0, 890.0, 16.0),
              isActive: true,
            ),
          ],
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(
                MockBackendService(seedConversations: false),
              ),
              foldablePostureProvider.overrideWith(
                (Ref ref) => Stream<FoldablePosture>.value(tabletopDuo),
              ),
            ],
            child: const MaterialApp(
              home: ChatScreen(),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder upper = find.byKey(
          const Key('foldable_tabletop_upper_pane'),
        );
        final Finder gap = find.byKey(
          const Key('foldable_horizontal_hinge_gap'),
        );
        final Finder lower = find.byKey(
          const Key('foldable_tabletop_lower_deck'),
        );
        final Finder composer = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );

        expect(upper, findsOneWidget);
        expect(gap, findsOneWidget);
        expect(lower, findsOneWidget);
        expect(composer, findsOneWidget);

        final Rect gapRect = tester.getRect(gap);
        final Rect composerRect = tester.getRect(composer);
        expect(gapRect.top, closeTo(305.0, 1.0));
        expect(gapRect.height, closeTo(16.0, 0.5));
        expect(composerRect.top, greaterThanOrEqualTo(gapRect.bottom - 0.5));
      },
    );

    testWidgets(
      'AdaptiveScaffold switches outer->inner Duo layout and aligns open Studio drawer to vertical crease',
      (WidgetTester tester) async {
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        // 1. iPhone Duo 5.4" outer screen (466x678 pt): bottom navigation bar.
        tester.view.physicalSize = const Size(466, 678);
        tester.view.devicePixelRatio = 1.0;

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(
                MockBackendService(seedConversations: false),
              ),
              foldablePostureProvider.overrideWith(
                (Ref ref) => Stream<FoldablePosture>.value(
                  const FoldablePosture(
                    hasHinge: true,
                    status: FoldableHingeStatus.closed,
                  ),
                ),
              ),
            ],
            child: const MaterialApp(home: AdaptiveScaffold()),
          ),
        );
        await tester.pumpAndSettle();
        expect(find.byType(AdaptiveBottomNav), findsOneWidget);
        expect(find.byType(AdaptiveNavRail), findsNothing);

        // 2. iPhone Duo 7.6" unfolded landscape (890x626 pt) with open Studio artifact
        //    and vertical crease at x=437..453: NavRail + Chat left of crease + Studio right of crease.
        tester.view.physicalSize = const Size(890, 626);
        const FoldablePosture unfoldedBook = FoldablePosture(
          hasHinge: true,
          status: FoldableHingeStatus.fullyOpen,
          angleRad: math.pi,
          divisionRegions: <ReservedDisplayRegion>[
            ReservedDisplayRegion(
              frame: Rect.fromLTWH(437.0, 0.0, 16.0, 626.0),
              isActive: true,
            ),
          ],
        );

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(
              MockBackendService(seedConversations: false),
            ),
            foldablePostureProvider.overrideWith(
              (Ref ref) => Stream<FoldablePosture>.value(unfoldedBook),
            ),
          ],
        );
        addTearDown(container.dispose);

        container.read(studioProvider.notifier).openArtifact(
              ArtifactRecord.initial(
                kind: ArtifactKind.document,
                title: 'Duo Preview',
                content: '# Hello iPhone Duo',
              ),
            );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(home: AdaptiveScaffold()),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(AdaptiveNavRail), findsOneWidget);
        expect(find.byType(AdaptiveBottomNav), findsNothing);
        final Finder studioGap = find.byKey(
          const Key('foldable_studio_hinge_gap'),
        );
        expect(studioGap, findsOneWidget);
        final Rect studioGapRect = tester.getRect(studioGap);
        expect(studioGapRect.left, closeTo(437.0, 1.0));
        expect(studioGapRect.width, closeTo(16.0, 0.5));
      },
    );

    testWidgets(
      'FoldableMediaQueryBridge synthesizes DisplayFeature on iOS and preserves native Android DisplayFeatures',
      (WidgetTester tester) async {
        const FoldablePosture duoBook = FoldablePosture(
          hasHinge: true,
          status: FoldableHingeStatus.partiallyOpen,
          divisionRegions: <ReservedDisplayRegion>[
            ReservedDisplayRegion(
              frame: Rect.fromLTWH(437.0, 0.0, 16.0, 626.0),
              isActive: true,
            ),
          ],
          occlusionRegions: <ReservedDisplayRegion>[
            ReservedDisplayRegion(
              frame: Rect.fromLTWH(640.0, 8.0, 28.0, 28.0),
              isActive: true,
            ),
          ],
        );

        List<ui.DisplayFeature> captured = const <ui.DisplayFeature>[];
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              foldablePostureProvider.overrideWith(
                (Ref ref) => Stream<FoldablePosture>.value(duoBook),
              ),
            ],
            child: MaterialApp(
              builder: (BuildContext context, Widget? child) {
                return FoldableMediaQueryBridge(
                  child: child ?? const SizedBox.shrink(),
                );
              },
              home: Builder(
                builder: (BuildContext context) {
                  captured = MediaQuery.displayFeaturesOf(context);
                  return const SizedBox.shrink();
                },
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(captured.length, 2);
        expect(captured[0].type, ui.DisplayFeatureType.hinge);
        expect(captured[0].state, ui.DisplayFeatureState.postureHalfOpened);
        expect(
            captured[0].bounds, const Rect.fromLTWH(437.0, 0.0, 16.0, 626.0));
        expect(captured[1].type, ui.DisplayFeatureType.cutout);
      },
    );
  });

  group('Android Foldables (Pixel Fold, Galaxy Z Fold & Z Flip)', () {
    testWidgets(
      'Pixel Fold 0-px vertical DisplayFeature.fold centers 16dp crease gap in book pose and 1dp hairline when flat',
      (WidgetTester tester) async {
        final BrowserSettingsConfigGateway gateway =
            BrowserSettingsConfigGateway();
        addTearDown(gateway.dispose);
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        Future<void> pumpPixelFoldSettings(
          ui.DisplayFeatureState state,
        ) async {
          const Size pixelFoldInner = Size(841, 701);
          tester.view.physicalSize = pixelFoldInner;
          tester.view.devicePixelRatio = 1.0;

          final ProviderContainer container = ProviderContainer(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
              secureTokenStorageProvider.overrideWithValue(
                KeystoreSecureTokenStorage(
                  forceVolatileTestMode: true,
                  customMasterKey: Uint8List.fromList(
                    List<int>.filled(32, 0x5A),
                  ),
                ),
              ),
              foldablePostureProvider.overrideWith(
                (Ref ref) =>
                    Stream<FoldablePosture>.value(FoldablePosture.none),
              ),
            ],
          );
          addTearDown(container.dispose);
          await container.read(settingsProvider.notifier).initialLoad;

          await tester.pumpWidget(
            UncontrolledProviderScope(
              container: container,
              child: MaterialApp(
                home: MediaQuery(
                  data: MediaQueryData(
                    size: pixelFoldInner,
                    displayFeatures: <ui.DisplayFeature>[
                      ui.DisplayFeature(
                        bounds: const Rect.fromLTWH(420.0, 0.0, 0.0, 701.0),
                        type: ui.DisplayFeatureType.fold,
                        state: state,
                      ),
                    ],
                  ),
                  child: const SettingsScreen(),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
        }

        // Half-open book pose: 0-px fold expands symmetrically to 16 dp centered on x=420 (412..428).
        await pumpPixelFoldSettings(ui.DisplayFeatureState.postureHalfOpened);
        final Finder leftPane = find.byKey(
          const Key(AgentSettingsConstants.settingsCategoryLeftPaneKey),
        );
        final Finder gap = find.byKey(const Key('foldable_vertical_hinge_gap'));
        expect(leftPane, findsOneWidget);
        expect(gap, findsOneWidget);
        expect(tester.getSize(leftPane).width, closeTo(412.0, 0.5));
        expect(tester.getSize(gap).width, closeTo(16.0, 0.5));

        // Flat unfolded pose: razor-thin 1 dp hairline aligned dead-on the crease.
        await pumpPixelFoldSettings(ui.DisplayFeatureState.postureFlat);
        expect(leftPane, findsOneWidget);
        expect(gap, findsOneWidget);
        expect(tester.getSize(leftPane).width, closeTo(419.5, 0.6));
        expect(tester.getSize(gap).width, closeTo(1.0, 0.5));
      },
    );

    testWidgets(
      'Galaxy Z Flip narrow clamshell (412x892) enters centered tabletop split on 0-px horizontal DisplayFeature.fold',
      (WidgetTester tester) async {
        const Size zFlipSize = Size(412, 892);
        tester.view.physicalSize = zFlipSize;
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(
                MockBackendService(seedConversations: false),
              ),
              foldablePostureProvider.overrideWith(
                (Ref ref) =>
                    Stream<FoldablePosture>.value(FoldablePosture.none),
              ),
            ],
            child: const MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(
                  size: zFlipSize,
                  displayFeatures: <ui.DisplayFeature>[
                    ui.DisplayFeature(
                      bounds: Rect.fromLTWH(0.0, 446.0, 412.0, 0.0),
                      type: ui.DisplayFeatureType.fold,
                      state: ui.DisplayFeatureState.postureHalfOpened,
                    ),
                  ],
                ),
                child: ChatScreen(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder gap = find.byKey(
          const Key('foldable_horizontal_hinge_gap'),
        );
        final Finder composer = find.byKey(
          const Key(ComposerConstants.textFieldKey),
        );
        expect(gap, findsOneWidget);
        expect(composer, findsOneWidget);
        final Rect gapRect = tester.getRect(gap);
        expect(gapRect.height, closeTo(16.0, 0.5));
        expect(gapRect.center.dy, closeTo(446.0, 1.5));
        expect(
          tester.getRect(composer).top,
          greaterThanOrEqualTo(gapRect.bottom - 0.5),
        );
      },
    );

    testWidgets(
      'Galaxy Z Fold narrow cover screen (344x882) renders AdaptiveScaffold cleanly',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(344, 882);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(
                MockBackendService(seedConversations: false),
              ),
              foldablePostureProvider.overrideWith(
                (Ref ref) =>
                    Stream<FoldablePosture>.value(FoldablePosture.none),
              ),
            ],
            child: const MaterialApp(home: AdaptiveScaffold()),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.byType(AdaptiveBottomNav), findsOneWidget);
        expect(find.byType(AdaptiveNavRail), findsNothing);
      },
    );
  });
}
