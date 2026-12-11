import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart' show FlutterExceptionHandler;
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/constants/files_and_scripts_constants.dart';
import 'package:ferrislm_app/src/core/platform/foldable_posture.dart';
import 'package:ferrislm_app/src/core/platform/foldable_split_layout.dart';
import 'package:ferrislm_app/src/core/services/backend_service_provider.dart';
import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/core/services/workspace_service.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_provider.dart';
import 'package:ferrislm_app/src/features/conversation/presentation/conversation_rail.dart';
import 'package:ferrislm_app/src/features/layout/presentation/adaptive_scaffold.dart';
import 'package:ferrislm_app/src/features/model/presentation/model_manager_screen.dart';
import 'package:ferrislm_app/src/features/project/presentation/files_and_scripts_screen.dart';
import 'package:ferrislm_app/src/features/project/presentation/workspace_browser.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/presentation/settings_screen.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/features/studio/models/artifact.dart';
import 'package:ferrislm_app/src/features/studio/presentation/studio_screen.dart';
import 'package:ferrislm_app/src/features/studio/providers/studio_provider.dart';
import 'package:ferrislm_app/src/features/timeline/presentation/history_and_timeline_screen.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_execution.dart';
import 'package:ferrislm_app/src/features/tool/models/tool_lifecycle.dart';

import '../features/project/in_memory_workspace_service.dart';
import '../helpers/mock_backend_service.dart';

InMemoryWorkspaceService _buildSampleWorkspace() {
  const WorkspaceRoot root = WorkspaceRoot(
    id: 'ws_fold',
    kind: WorkspaceRootKind.sandboxWorkspace,
    access: WorkspaceRootAccess.nativeFs,
    displayName: 'Foldable Project',
    pathOrUri: 'sandbox://foldable_workspace',
    writable: true,
  );
  return InMemoryWorkspaceService(
    roots: const <WorkspaceRoot>[root],
    files: const <String, Map<String, String>>{
      'ws_fold': <String, String>{
        'README.md': '# Foldable Workspace\nClean split across hinge.\n',
        'main.py': 'print("hello foldable")\n',
      },
    },
  );
}

String _sampleDiffToolResultJson() {
  return jsonEncode(<String, Object?>{
    'ok': true,
    'visualization': <String, Object?>{
      'kind': 'file_diff',
      'path': 'main.py',
      'before_content': 'print("old")\n',
      'after_content': 'print("new")\n',
      'unified_diff': '@@ -1,1 +1,1 @@\n-print("old")\n+print("new")\n',
      'hunks': <Object?>[
        <String, Object?>{
          'header': '@@ -1,1 +1,1 @@',
          'lines': <Object?>[
            <String, Object?>{
              'kind': 'removed',
              'line_number_before': 1,
              'line_number_after': null,
              'text': 'print("old")',
            },
            <String, Object?>{
              'kind': 'added',
              'line_number_before': null,
              'line_number_after': 1,
              'text': 'print("new")',
            },
          ],
        },
      ],
      'lines_added': 1,
      'lines_removed': 1,
      'can_revert': true,
    },
  });
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  ensureDefaultTestBackendRegistered();

  group('Safe-Area & Cutout Hinge Coordinate Math', () {
    test('accounts for ancestor SafeArea consumed left/right/bottom & keyboard',
        () {
      // Landscape with right-side cutout (44 pt) consumed by SafeArea (padding.right == 0).
      const MediaQueryData rightCutoutSafe = MediaQueryData(
        size: Size(890, 626),
        viewPadding: EdgeInsets.only(right: 44, bottom: 20),
        padding: EdgeInsets.zero,
      );
      expect(resolveConsumedLeftInset(rightCutoutSafe), 0.0);
      // NavRail=57 + body=789 + rightSafe=44 == 890 -> body globalLeft must be 57.
      expect(resolveRightAnchoredGlobalLeft(rightCutoutSafe, 789.0), 57.0);

      // Landscape with left-side cutout (44 pt) consumed by SafeArea.
      const MediaQueryData leftCutoutSafe = MediaQueryData(
        size: Size(890, 626),
        viewPadding: EdgeInsets.only(left: 44, bottom: 20),
        padding: EdgeInsets.zero,
      );
      expect(resolveConsumedLeftInset(leftCutoutSafe), 44.0);
      // leftSafe=44 + NavRail=57 + body=789 == 890 -> body globalLeft must be 101.
      expect(resolveRightAnchoredGlobalLeft(leftCutoutSafe, 789.0), 101.0);

      // Standalone without SafeArea (padding == viewPadding) -> consumedRight == 0.
      const MediaQueryData unconsumed = MediaQueryData(
        size: Size(890, 626),
        viewPadding: EdgeInsets.only(right: 44, bottom: 20),
        padding: EdgeInsets.only(right: 44, bottom: 20),
      );
      expect(resolveRightAnchoredGlobalLeft(unconsumed, 890.0), 0.0);
      expect(resolveBottomAnchoredGlobalTop(unconsumed, 570.0), 56.0);

      // Tabletop inside SafeArea with home indicator (20) vs soft keyboard (260).
      expect(resolveBottomAnchoredGlobalTop(rightCutoutSafe, 530.0), 76.0);
      const MediaQueryData keyboardOpen = MediaQueryData(
        size: Size(890, 626),
        viewPadding: EdgeInsets.only(bottom: 20),
        viewInsets: EdgeInsets.only(bottom: 260),
        padding: EdgeInsets.zero,
      );
      expect(resolveBottomAnchoredGlobalTop(keyboardOpen, 290.0), 76.0);
    });
  });

  group('Book-Pose List-Detail Chat (iPhone Duo & Pixel Fold)', () {
    testWidgets(
      'AdaptiveScaffold docks ConversationRail left of crease and Chat right in Duo book pose (incl. right cutout) and swaps cleanly for Studio',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(890, 626);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        const FoldablePosture duoBook = FoldablePosture(
          hasHinge: true,
          status: FoldableHingeStatus.partiallyOpen,
          angleRad: math.pi * 0.72,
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
              (Ref ref) => Stream<FoldablePosture>.value(duoBook),
            ),
          ],
        );
        addTearDown(container.dispose);

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(
                  size: Size(890, 626),
                  viewPadding: EdgeInsets.only(right: 44),
                  padding: EdgeInsets.only(right: 44),
                ),
                child: AdaptiveScaffold(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder rail = find.byType(ConversationRail);
        final Finder bookGap = find.byKey(
          const Key('foldable_book_chat_hinge_gap'),
        );
        expect(rail, findsOneWidget);
        expect(bookGap, findsOneWidget);
        final Rect gapRect = tester.getRect(bookGap);
        expect(gapRect.left, closeTo(437.0, 1.0));
        expect(gapRect.width, closeTo(16.0, 0.5));
        expect(
          tester.getRect(rail).right,
          lessThanOrEqualTo(gapRect.left + 0.5),
        );

        // Opening Studio swaps mutually exclusively from Book Chat to Chat | Studio.
        container.read(studioProvider.notifier).openArtifact(
              ArtifactRecord.initial(
                kind: ArtifactKind.document,
                title: 'Spec',
                content: '# Book to Studio',
              ),
            );
        await tester.pumpAndSettle();

        expect(find.byKey(const Key('foldable_book_chat_hinge_gap')),
            findsNothing);
        expect(find.byType(ConversationRail), findsNothing);
        expect(
          find.byKey(const Key('foldable_studio_hinge_gap')),
          findsOneWidget,
        );
      },
    );

    testWidgets(
      'Pixel Fold half-open book pose (0-px DisplayFeature.fold) centers 16dp gap between ConversationRail and Chat',
      (WidgetTester tester) async {
        const Size pixelFold = Size(841, 701);
        tester.view.physicalSize = pixelFold;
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
                  size: pixelFold,
                  displayFeatures: <ui.DisplayFeature>[
                    ui.DisplayFeature(
                      bounds: Rect.fromLTWH(420.0, 0.0, 0.0, 701.0),
                      type: ui.DisplayFeatureType.fold,
                      state: ui.DisplayFeatureState.postureHalfOpened,
                    ),
                  ],
                ),
                child: AdaptiveScaffold(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder bookGap = find.byKey(
          const Key('foldable_book_chat_hinge_gap'),
        );
        expect(find.byType(ConversationRail), findsOneWidget);
        expect(bookGap, findsOneWidget);
        final Rect gapRect = tester.getRect(bookGap);
        expect(gapRect.width, closeTo(16.0, 0.5));
        expect(gapRect.center.dx, closeTo(420.0, 1.0));
      },
    );
  });

  group('WorkspaceBrowser, StudioScreen & Files Diffs Crease Splits', () {
    testWidgets(
      'WorkspaceBrowser unlocks hinge-aligned split on unfolded iPhone Duo portrait (<600dp inside NavRail) and Pixel Fold',
      (WidgetTester tester) async {
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        // 1. iPhone Duo unfolded portrait (626x890), 569dp wide body beside 57dp NavRail.
        tester.view.physicalSize = const Size(626, 890);
        tester.view.devicePixelRatio = 1.0;
        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              workspaceServiceProvider
                  .overrideWithValue(_buildSampleWorkspace()),
              foldablePostureProvider.overrideWith(
                (Ref ref) => Stream<FoldablePosture>.value(
                  const FoldablePosture(
                    hasHinge: true,
                    status: FoldableHingeStatus.fullyOpen,
                    divisionRegions: <ReservedDisplayRegion>[
                      ReservedDisplayRegion(
                        frame: Rect.fromLTWH(305.0, 0.0, 16.0, 890.0),
                        isActive: false,
                      ),
                    ],
                  ),
                ),
              ),
            ],
            child: const MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(size: Size(626, 890)),
                child: Row(
                  children: <Widget>[
                    SizedBox(width: 57),
                    Expanded(child: WorkspaceBrowser()),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder sidebar =
            find.byKey(const Key('workspace_browser_sidebar_pane'));
        final Finder gap =
            find.byKey(const Key('foldable_workspace_hinge_gap'));
        expect(sidebar, findsOneWidget);
        expect(gap, findsOneWidget);
        expect(tester.getRect(gap).left, closeTo(305.0, 1.0));
        expect(tester.getRect(gap).width, closeTo(16.0, 0.5));

        // 2. Pixel Fold book pose (841x701, 0-px vertical fold at x=420 -> 16dp centered gap).
        tester.view.physicalSize = const Size(841, 701);
        await tester.pumpWidget(
          ProviderScope(
            key: const ValueKey<String>('pixel_fold_workspace_scope'),
            overrides: <Override>[
              workspaceServiceProvider
                  .overrideWithValue(_buildSampleWorkspace()),
              foldablePostureProvider.overrideWith(
                (Ref ref) =>
                    Stream<FoldablePosture>.value(FoldablePosture.none),
              ),
            ],
            child: const MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(
                  size: Size(841, 701),
                  displayFeatures: <ui.DisplayFeature>[
                    ui.DisplayFeature(
                      bounds: Rect.fromLTWH(420.0, 0.0, 0.0, 701.0),
                      type: ui.DisplayFeatureType.fold,
                      state: ui.DisplayFeatureState.postureHalfOpened,
                    ),
                  ],
                ),
                child: WorkspaceBrowser(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(sidebar, findsOneWidget);
        expect(gap, findsOneWidget);
        expect(tester.getRect(gap).center.dx, closeTo(420.0, 1.0));
        expect(tester.getRect(gap).width, closeTo(16.0, 0.5));
      },
    );

    testWidgets(
      'StudioScreen unlocks crease-aligned split on iPhone Duo landscape (833dp) and Pixel Fold (784dp)',
      (WidgetTester tester) async {
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        Future<void> pumpStudio({
          required Size screenSize,
          required double navRailWidth,
          required FoldablePosture iosPosture,
          List<ui.DisplayFeature> displayFeatures = const <ui.DisplayFeature>[],
        }) async {
          tester.view.physicalSize = screenSize;
          tester.view.devicePixelRatio = 1.0;

          final ProviderContainer container = ProviderContainer(
            overrides: <Override>[
              backendServiceProvider.overrideWithValue(
                MockBackendService(seedConversations: false),
              ),
              foldablePostureProvider.overrideWith(
                (Ref ref) => Stream<FoldablePosture>.value(iosPosture),
              ),
            ],
          );
          addTearDown(container.dispose);

          container.read(studioProvider.notifier).openArtifact(
                ArtifactRecord.initial(
                  kind: ArtifactKind.document,
                  title: 'Foldable Architecture',
                  content: '# Dual Pane Studio',
                ),
              );

          await tester.pumpWidget(
            UncontrolledProviderScope(
              container: container,
              child: MaterialApp(
                home: MediaQuery(
                  data: MediaQueryData(
                    size: screenSize,
                    displayFeatures: displayFeatures,
                  ),
                  child: Row(
                    children: <Widget>[
                      SizedBox(width: navRailWidth),
                      const Expanded(child: StudioScreen()),
                    ],
                  ),
                ),
              ),
            ),
          );
          await tester.pumpAndSettle();
        }

        // iPhone Duo landscape inside 57dp NavRail -> 833dp (< 840dp legacy threshold!).
        await pumpStudio(
          screenSize: const Size(890, 626),
          navRailWidth: 57.0,
          iosPosture: const FoldablePosture(
            hasHinge: true,
            status: FoldableHingeStatus.partiallyOpen,
            divisionRegions: <ReservedDisplayRegion>[
              ReservedDisplayRegion(
                frame: Rect.fromLTWH(437.0, 0.0, 16.0, 626.0),
                isActive: true,
              ),
            ],
          ),
        );
        final Finder sidebar =
            find.byKey(const Key('studio_wide_sidebar_pane'));
        final Finder gap = find.byKey(const Key('foldable_vertical_hinge_gap'));
        expect(sidebar, findsOneWidget);
        expect(gap, findsOneWidget);
        expect(tester.getRect(gap).left, closeTo(437.0, 1.0));
        expect(tester.getRect(gap).width, closeTo(16.0, 0.5));

        // Pixel Fold inside 57dp NavRail -> 784dp (< 840dp legacy threshold!).
        await pumpStudio(
          screenSize: const Size(841, 701),
          navRailWidth: 57.0,
          iosPosture: FoldablePosture.none,
          displayFeatures: const <ui.DisplayFeature>[
            ui.DisplayFeature(
              bounds: Rect.fromLTWH(420.0, 0.0, 0.0, 701.0),
              type: ui.DisplayFeatureType.fold,
              state: ui.DisplayFeatureState.postureHalfOpened,
            ),
          ],
        );
        expect(sidebar, findsOneWidget);
        expect(gap, findsOneWidget);
        expect(tester.getRect(gap).center.dx, closeTo(420.0, 1.0));
        expect(tester.getRect(gap).width, closeTo(16.0, 0.5));
      },
    );

    testWidgets(
      'FilesAndScriptsScreen Diffs tab splits change list and DiffView cleanly across foldable vertical crease',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(890, 626);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(() {
          tester.view.resetPhysicalSize();
          tester.view.resetDevicePixelRatio();
        });

        final ProviderContainer container = ProviderContainer(
          overrides: <Override>[
            backendServiceProvider.overrideWithValue(
              MockBackendService(seedConversations: false),
            ),
            workspaceServiceProvider.overrideWithValue(_buildSampleWorkspace()),
            foldablePostureProvider.overrideWith(
              (Ref ref) => Stream<FoldablePosture>.value(
                const FoldablePosture(
                  hasHinge: true,
                  status: FoldableHingeStatus.partiallyOpen,
                  divisionRegions: <ReservedDisplayRegion>[
                    ReservedDisplayRegion(
                      frame: Rect.fromLTWH(437.0, 0.0, 16.0, 626.0),
                      isActive: true,
                    ),
                  ],
                ),
              ),
            ),
          ],
        );
        addTearDown(container.dispose);

        final ChatNotifier chatNotifier = container.read(chatProvider.notifier);
        chatNotifier.state = chatNotifier.state.copyWith(
          messages: <ChatMessage>[
            ChatMessage(
              id: 'msg_diff',
              role: MessageRole.assistant,
              content: 'Updated main.py.',
              createdAt: DateTime(2026, 11, 28),
              tools: <ToolExecution>[
                ToolExecution(
                  id: 'tool_1',
                  name: 'edit_file',
                  rawArgs: '{"path":"main.py"}',
                  lifecycle: ToolLifecycleState.done,
                  resultPreview: _sampleDiffToolResultJson(),
                ),
              ],
            ),
          ],
        );

        await tester.pumpWidget(
          UncontrolledProviderScope(
            container: container,
            child: const MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(size: Size(890, 626)),
                child: FilesAndScriptsScreen(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder diffsBtn =
            find.byKey(WorkspaceBrowserConstants.diffsSelectorKey);
        expect(diffsBtn, findsOneWidget);
        await tester.tap(diffsBtn);
        await tester.pumpAndSettle();

        final Finder listPane =
            find.byKey(const Key('files_diffs_list_left_pane'));
        final Finder gap = find.byKey(const Key('foldable_vertical_hinge_gap'));
        final Finder detail = find.byKey(
          const Key(FilesAndScriptsConstants.diffDetailContainerKey),
        );
        expect(listPane, findsOneWidget);
        expect(gap, findsOneWidget);
        expect(detail, findsOneWidget);
        expect(tester.getRect(gap).left, closeTo(437.0, 1.0));
        expect(tester.getRect(gap).width, closeTo(16.0, 0.5));
      },
    );

    testWidgets(
      'HistoryAndTimelineScreen shows Saved Threads and Turn Checkpoints side-by-side across foldable crease',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(890, 626);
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
                (Ref ref) => Stream<FoldablePosture>.value(
                  const FoldablePosture(
                    hasHinge: true,
                    status: FoldableHingeStatus.partiallyOpen,
                    divisionRegions: <ReservedDisplayRegion>[
                      ReservedDisplayRegion(
                        frame: Rect.fromLTWH(437.0, 0.0, 16.0, 626.0),
                        isActive: true,
                      ),
                    ],
                  ),
                ),
              ),
            ],
            child: const MaterialApp(
              home: MediaQuery(
                data: MediaQueryData(size: Size(890, 626)),
                child: HistoryAndTimelineScreen(),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder threadsLeft =
            find.byKey(const Key('history_foldable_threads_left_pane'));
        final Finder checkpointsRight =
            find.byKey(const Key('history_foldable_checkpoints_right_pane'));
        final Finder gap = find.byKey(const Key('foldable_vertical_hinge_gap'));
        expect(threadsLeft, findsOneWidget);
        expect(checkpointsRight, findsOneWidget);
        expect(gap, findsOneWidget);
        expect(tester.getRect(gap).left, closeTo(437.0, 1.0));
        expect(tester.getRect(gap).width, closeTo(16.0, 0.5));
      },
    );
  });

  group('Narrow Cover-Screen Zero-Overflow Audit (Z Fold 344dp & Duo 466dp)',
      () {
    for (final ({String label, Size size}) device
        in const <({String label, Size size})>[
      (label: 'Galaxy Z Fold cover (344x882)', size: Size(344, 882)),
      (label: 'iPhone Duo outer (466x678)', size: Size(466, 678)),
    ]) {
      testWidgets(
        '${device.label}: core screens render with zero layout overflow errors',
        (WidgetTester tester) async {
          tester.view.physicalSize = device.size;
          tester.view.devicePixelRatio = 1.0;
          addTearDown(() {
            tester.view.resetPhysicalSize();
            tester.view.resetDevicePixelRatio();
          });

          final List<FlutterErrorDetails> layoutErrors =
              <FlutterErrorDetails>[];
          final FlutterExceptionHandler? prevOnError = FlutterError.onError;
          FlutterError.onError = (FlutterErrorDetails details) {
            layoutErrors.add(details);
          };
          addTearDown(() {
            FlutterError.onError = prevOnError;
          });

          final BrowserSettingsConfigGateway gateway =
              BrowserSettingsConfigGateway();
          addTearDown(gateway.dispose);

          Future<void> pumpAndVerify(Widget screen) async {
            final ProviderContainer container = ProviderContainer(
              overrides: <Override>[
                backendServiceProvider.overrideWithValue(
                  MockBackendService(seedConversations: false),
                ),
                workspaceServiceProvider
                    .overrideWithValue(_buildSampleWorkspace()),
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
                  (Ref ref) => Stream<FoldablePosture>.value(
                    const FoldablePosture(
                      hasHinge: true,
                      status: FoldableHingeStatus.closed,
                    ),
                  ),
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
                    data: MediaQueryData(size: device.size),
                    child: screen,
                  ),
                ),
              ),
            );
            await tester.pumpAndSettle();
            expect(
              layoutErrors,
              isEmpty,
              reason:
                  'Unexpected layout/overflow errors on ${device.label} for ${screen.runtimeType}: '
                  '${layoutErrors.map((e) => e.exceptionAsString()).join('\n')}',
            );
          }

          await pumpAndVerify(const ModelManagerScreen());
          await pumpAndVerify(const HistoryAndTimelineScreen());
          await pumpAndVerify(const WorkspaceBrowser());
          await pumpAndVerify(const StudioScreen());
          await pumpAndVerify(const SettingsScreen());
        },
      );
    }
  });
}
