import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/notifications/modal_gate.dart';
import 'package:ferrislm_app/src/features/review/diff_comment_dialog.dart';
import 'package:ferrislm_app/src/features/review/diff_hunk_card.dart';
import 'package:ferrislm_app/src/features/review/diff_view_components.dart';
import 'package:ferrislm_app/src/features/review/recent_changes_view.dart';
import 'package:ferrislm_app/src/features/review/review_comment_sheet.dart';
import 'package:ferrislm_app/src/features/review/review_models.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_patches_ext.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/adapters_and_placement_card.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  setUp(() {
    ModalGate.resetForTesting();
  });

  group('RecentChangesView & ReviewSubmissionBar', () {
    testWidgets(
      'RecentChangesView renders comment count badge and places pills + actions on a single row at >= 520px',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(900, 700);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        final FileChangeSet changeWithComments = FileChangeSet(
          turnId: '7',
          authorRunText: 'write_file',
          timestamp: DateTime.utc(2026, 10, 16, 12, 0, 0),
          isApproved: false,
          filePath: 'crates/flm-engine/src/state_machine/record.rs',
          hunks: const <DiffHunk>[
            DiffHunk(
              header: '@@ -1,2 +1,3 @@',
              lines: <DiffLine>[
                AddedDiffLine(newLineNumber: 1, text: 'fn record() {}'),
              ],
            ),
          ],
          comments: const <ReviewCommentModel>[
            ReviewCommentModel(
              id: 'c1',
              lineNumber: 1,
              text: 'First comment',
            ),
            ReviewCommentModel(
              id: 'c2',
              lineNumber: 1,
              text: 'Second comment',
            ),
          ],
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SizedBox(
                width: 800,
                height: 600,
                child: RecentChangesView(
                  changes: <FileChangeSet>[changeWithComments],
                  onReviewDiff: (_) {},
                  onRevertTurn: (_) {},
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(find.text('2 comments'), findsOneWidget);

        final double badgeCenterY =
            tester.getCenter(find.text('2 comments')).dy;
        final double reviewBtnCenterY =
            tester.getCenter(find.text(StringConstants.reviewDiff)).dy;
        final double revertBtnCenterY =
            tester.getCenter(find.text(StringConstants.revertTurn)).dy;

        expect((badgeCenterY - reviewBtnCenterY).abs(), lessThan(20.0));
        expect((revertBtnCenterY - reviewBtnCenterY).abs(), lessThan(4.0));
      },
    );

    testWidgets(
      'ReviewSubmissionBar catches onSubmit exceptions without crashing',
      (WidgetTester tester) async {
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ReviewSubmissionBar(
                onSubmit: (_, __) async {
                  throw StateError('Simulated submission failure');
                },
              ),
            ),
          ),
        );

        await tester.enterText(find.byType(TextField), 'Summary text');
        await tester.tap(find.text(StringConstants.submitReview));
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
      },
    );
  });

  group('DiffHunkCard, DiffCommentDialog & DiffFileHeaderBar', () {
    testWidgets(
      'DiffHunkCard split view keeps rows vertically aligned when one side has inline comments',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(1280, 800);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        const DiffHunk hunk = DiffHunk(
          header: '@@ -10,3 +10,3 @@',
          lines: <DiffLine>[
            ContextDiffLine(
              oldLineNumber: 10,
              newLineNumber: 20,
              text: 'first_context_line();',
            ),
            RemovedDiffLine(
              oldLineNumber: 11,
              text: 'removed_with_comment();',
            ),
            ContextDiffLine(
              oldLineNumber: 12,
              newLineNumber: 21,
              text: 'aligned_after_comment();',
            ),
          ],
        );

        final FileChangeSet changeSet = FileChangeSet(
          turnId: '3',
          authorRunText:
              'very-long-author-model-name-that-must-be-constrained-in-header',
          timestamp: DateTime.utc(2026, 10, 16),
          isApproved: false,
          filePath: 'src/lib.rs',
          hunks: const <DiffHunk>[hunk],
          comments: const <ReviewCommentModel>[
            ReviewCommentModel(
              id: 'del-comment',
              lineNumber: 11,
              text:
                  'Multi-line review comment attached to the removed line on the left pane.',
              isDeletion: true,
            ),
          ],
        );

        DiffLine? tappedLine;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  DiffFileHeaderBar(changeSet: changeSet),
                  Expanded(
                    child: SingleChildScrollView(
                      child: DiffHunkCard(
                        hunk: hunk,
                        changeSet: changeSet,
                        isSplit: true,
                        isCompact: false,
                        onAddComment: (DiffLine line) {
                          tappedLine = line;
                        },
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        final Finder alignedLines = find.text('aligned_after_comment();');
        expect(alignedLines, findsNWidgets(2));
        final double leftAlignedY = tester.getTopLeft(alignedLines.first).dy;
        final double rightAlignedY = tester.getTopLeft(alignedLines.last).dy;
        expect(leftAlignedY, equals(rightAlignedY));

        // Tap left (old) pane comment button on context line (oldLineNumber: 10, newLineNumber: 20)
        final Finder oldLine10Button =
            find.byKey(const Key('add_comment_old_line_10'));
        expect(oldLine10Button, findsOneWidget);
        await tester.tap(oldLine10Button);
        await tester.pumpAndSettle();

        expect(tappedLine, isNotNull);
        expect(tappedLine!.oldLineNumber, 10);
      },
    );

    testWidgets(
      'showDiffAddCommentDialog uses ModalGate and honors preferOldLine',
      (WidgetTester tester) async {
        const ContextDiffLine contextLine = ContextDiffLine(
          oldLineNumber: 14,
          newLineNumber: 28,
          text: 'let x = compute();',
        );

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Builder(
                builder: (BuildContext context) {
                  return ElevatedButton(
                    onPressed: () {
                      showDiffAddCommentDialog(
                        context: context,
                        line: contextLine,
                        preferOldLine: true,
                      );
                    },
                    child: const Text('Open Comment Dialog'),
                  );
                },
              ),
            ),
          ),
        );

        await tester.tap(find.text('Open Comment Dialog'));
        await tester.pumpAndSettle();

        expect(ModalGate.activeModalCount, 1);
        expect(find.text('Add Comment on Line 14'), findsOneWidget);
      },
    );
  });

  group('ConfigAdaptersAndPlacementDto & AdaptersRemotePeersSection', () {
    test(
      'TOML round-trip preserves Windows backslashes, # in URLs, ClusterPeerEntryDto status/hostedModels, and ControlVectorEntryDto hashCode consistency',
      () {
        const ControlVectorEntryDto cvA = ControlVectorEntryDto(
          path: r'C:\models\vectors\rust_idioms"strict".safetensors',
          scale: 0.7500001,
        );
        const ControlVectorEntryDto cvB = ControlVectorEntryDto(
          path: r'C:\models\vectors\rust_idioms"strict".safetensors',
          scale: 0.7500002,
        );
        expect(cvA, equals(cvB));
        expect(cvA.hashCode, equals(cvB.hashCode));

        final ConfigAdaptersAndPlacementDto original =
            ConfigAdaptersAndPlacementDto.checked(
          splitMode: SplitModeUi.layer,
          routingMode: ClusterRoutingModeUi.layerRangePipeline,
          controlVectors: const <ControlVectorEntryDto>[cvA],
          controlVectorLayers: const LayerRangeDto(start: 4, end: 20),
          workerLayerRange: const LayerRangeDto(start: 0, end: 12),
          remotePeers: const <PlacementRemotePeerDto>[
            PlacementRemotePeerDto(
              url: 'https://peer1.internal:8443/v1#shard-a',
              layers: LayerRangeDto(start: 0, end: 12),
              tokenRef: 'env:PEER_1_TOKEN',
            ),
          ],
          clusterPeers: const <ClusterPeerEntryDto>[
            ClusterPeerEntryDto(
              slug: 'dgx-spark-node1',
              url: 'http://10.0.0.41:8080#node1',
              tokenRef: 'env:FLM_PEER_TOKEN_DGX',
              routing: true,
              pipeline: true,
              mcp: false,
              layers: LayerRangeDto(start: 12, end: 24),
              status: 'unreachable',
              hostedModels: <String>['qwen2.5-7b-instruct', 'llama-3.2-3b'],
            ),
          ],
        );

        const String seedToml = '''
[engine.placement]
split_mode = "none"

[placement]
remote = [{ url = "http://old.local:8000/#frag", layers = "0..4" }] # keep comment
''';

        final String serializedToml = original.applyToTomlText(seedToml);
        final ConfigAdaptersAndPlacementDto roundTripped =
            ConfigAdaptersAndPlacementDto.fromToml(serializedToml);

        expect(roundTripped, equals(original));
        expect(
          roundTripped.controlVectors.single.path,
          equals(r'C:\models\vectors\rust_idioms"strict".safetensors'),
        );
        expect(
          roundTripped.remotePeers.single.url,
          equals('https://peer1.internal:8443/v1#shard-a'),
        );
        expect(
          roundTripped.clusterPeers.single.status,
          equals('unreachable'),
        );
        expect(
          roundTripped.clusterPeers.single.hostedModels,
          equals(<String>['qwen2.5-7b-instruct', 'llama-3.2-3b']),
        );

        final AdaptersAndPlacementPatch remoteOnlyPatch =
            AdaptersAndPlacementPatch(
          remotePeers: original.remotePeers,
        );
        expect(
          structuredConfigPatchJson(remoteOnlyPatch)?['kind'],
          equals('placement_and_adapters'),
        );
        expect(
          structuredConfigPatchJson(remoteOnlyPatch)?['remote_peers'],
          isA<List<Object?>>(),
        );
        expect(
          ClusterPairingUriValidator.tryParse(
            'flm-node://pair?endpoint=%ZZ&token=abc&name=bad',
          ),
          isNull,
        );
      },
    );

    testWidgets(
      'AdaptersRemotePeersSection preserves input when onAddPeer returns false and clears when true, and AdaptersClusterPeersSection keeps badges on 1 row on 390px phone',
      (WidgetTester tester) async {
        tester.view.physicalSize = const Size(390, 844);
        tester.view.devicePixelRatio = 1.0;
        addTearDown(tester.view.resetPhysicalSize);
        addTearDown(tester.view.resetDevicePixelRatio);

        bool shouldAcceptPeer = false;

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: SingleChildScrollView(
                padding: const EdgeInsets.all(12),
                child: Column(
                  children: <Widget>[
                    AdaptersRemotePeersSection(
                      remotePeers: const <PlacementRemotePeerDto>[],
                      onAddPeer: (String url, String layersText) {
                        return shouldAcceptPeer;
                      },
                      onRemovePeer: (_) {},
                    ),
                    AdaptersClusterPeersSection(
                      routingMode: ClusterRoutingModeUi.auto,
                      clusterPeers: const <ClusterPeerEntryDto>[
                        ClusterPeerEntryDto(
                          slug: 'dgx-spark-node1',
                          url: 'http://192.168.1.50:8080',
                          routing: true,
                          pipeline: true,
                          mcp: true,
                          status: 'healthy',
                        ),
                      ],
                      onRoutingModeChanged: (_) {},
                      onActivationDtypeChanged: (_) {},
                      onTopologyChanged: (_) {},
                      onPairClusterNode: (_) => true,
                      onRemoveClusterPeer: (_) {},
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Verify all cluster peer badges stay on the exact same row next to dgx-spark-node1 on 390px phone
        final Finder peersList =
            find.byKey(AdaptersAndPlacementCard.clusterPeersListKey);
        final double slugY = tester
            .getCenter(
              find.descendant(
                of: peersList,
                matching: find.text('dgx-spark-node1'),
              ),
            )
            .dy;
        for (final String badge in <String>[
          'Healthy',
          'Routing',
          'Pipeline',
          'MCP',
        ]) {
          expect(
            tester
                .getCenter(
                  find.descendant(of: peersList, matching: find.text(badge)),
                )
                .dy,
            closeTo(slugY, 1e-6),
          );
        }

        // Open Add Peer form
        await tester.tap(
          find.byKey(AdaptersAndPlacementCard.addRemotePeerButtonKey),
        );
        await tester.pumpAndSettle();

        await tester.enterText(
          find.byKey(AdaptersAndPlacementCard.remotePeerUrlFieldKey),
          'invalid-url',
        );
        await tester.enterText(
          find.byKey(AdaptersAndPlacementCard.remotePeerLayersFieldKey),
          '16..8',
        );
        await tester.tap(
          find.byKey(AdaptersAndPlacementCard.confirmAddRemotePeerButtonKey),
        );
        await tester.pumpAndSettle();

        // Form stays open and preserves user input when onAddPeer returns false
        expect(
          find.byKey(AdaptersAndPlacementCard.remotePeerUrlFieldKey),
          findsOneWidget,
        );
        expect(find.text('invalid-url'), findsOneWidget);
        expect(find.text('16..8'), findsOneWidget);

        // Now allow adding peer -> form closes and clears
        shouldAcceptPeer = true;
        await tester.tap(
          find.byKey(AdaptersAndPlacementCard.confirmAddRemotePeerButtonKey),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(AdaptersAndPlacementCard.remotePeerUrlFieldKey),
          findsNothing,
        );
      },
    );
  });
}
