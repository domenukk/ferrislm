import 'package:ferrislm_app/src/core/providers/ferris_mood_provider.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_message.dart';
import 'package:ferrislm_app/src/features/chat/models/chat_state.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/presentation/inference_waiting_indicator.dart';
import 'package:ferrislm_app/src/features/ferris_game/constants/ferris_game_constants.dart';
import 'package:ferrislm_app/src/features/ferris_game/data/ferris_session_storage.dart';
import 'package:ferrislm_app/src/features/ferris_game/models/ferris_game_models.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/ferris_sanctuary_dock_widgets.dart';
import 'package:ferrislm_app/src/features/ferris_game/presentation/reef_foundry_controls_bar.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/ferris_game_provider.dart';
import 'package:ferrislm_app/src/features/ferris_game/providers/reef_tide_run.dart';
import 'package:ferrislm_app/src/features/model/presentation/download_progress_card.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'ferris_game_test_harness.dart';

void main() {
  group('Ferris Game Economy Pacing & UX Streamlining Gates', () {
    test(
      '60 seconds of live starter Reef ticks earns balanced Shells and scarce Sparks without runaway inflation',
      () {
        final storage = FerrisSessionStorage();
        final clock = FakeGameClock();
        final container = ProviderContainer(
          overrides: <Override>[
            clockedFerrisGameOverride(storage: storage, clock: clock),
          ],
        );
        addTearDown(container.dispose);

        final notifier = container.read(ferrisGameProvider.notifier);
        notifier.startNewGame();
        final initial = container.read(ferrisGameProvider);

        final int ticksPerMinute =
            60000 ~/ FerrisGameConstants.defaultTickIntervalMs;
        expect(ticksPerMinute, lessThanOrEqualTo(150));

        for (int t = 0; t < ticksPerMinute; t++) {
          notifier.stepSimulation(forceWhenPaused: true);
        }

        final afterOneMinute = container.read(ferrisGameProvider);
        final int shellsEarned =
            afterOneMinute.computeTokens - initial.computeTokens;
        final int sparksEarned =
            afterOneMinute.goldenSparks - initial.goldenSparks;

        // Starter Reef should earn a steady ~120-800 Shells/min (never 50,000+)
        expect(shellsEarned, greaterThanOrEqualTo(80));
        expect(shellsEarned, lessThanOrEqualTo(900));
        // Sparks stay scarce in passive starter play (never 500+/min)
        expect(sparksEarned, lessThanOrEqualTo(25));
      },
    );

    testWidgets(
      'ReefFoundryControlsBar swaps sandbox station dock for active Tide Run stream bar during Tide Runs',
      (WidgetTester tester) async {
        final storage = FerrisSessionStorage();
        final clock = FakeGameClock();
        final container = ProviderContainer(
          overrides: <Override>[
            clockedFerrisGameOverride(storage: storage, clock: clock),
          ],
        );
        addTearDown(container.dispose);

        final game = container.read(ferrisGameProvider);
        final notifier = container.read(ferrisGameProvider.notifier);

        // 1. Sandbox mode shows build stations with Shell costs
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ReefFoundryControlsBar(
                palette: FerrisGameThemePalette.dark,
                game: game,
                notifier: notifier,
              ),
            ),
          ),
        );
        expect(
            find.byKey(const Key('ferris_palette_harvester')), findsOneWidget);
        expect(find.textContaining('Spawn · 22'), findsOneWidget);

        // 2. Active Tide Run hides dead build dock and shows Streams + Sandbox exit
        bool exitedTideRun = false;
        final tideRun = TideRunState.initial(seed: 42);
        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: ReefFoundryControlsBar(
                palette: FerrisGameThemePalette.dark,
                game: game,
                notifier: notifier,
                tideRunState: tideRun,
                onExitTideRun: () => exitedTideRun = true,
              ),
            ),
          ),
        );
        expect(find.byKey(const Key('ferris_palette_harvester')), findsNothing);
        expect(
          find.text('Streams: ${tideRun.availableStreams}'),
          findsOneWidget,
        );
        await tester.tap(find.byKey(const Key('reef_tide_run_exit_button')));
        expect(exitedTideRun, isTrue);
      },
    );

    testWidgets(
      'Cozy SanctuaryCareDock labels Snack accurately as +Mood and mini-game remains a hidden Easter egg without text hints',
      (WidgetTester tester) async {
        const game = FerrisGameState(gridTiles: <ReefTile>[]);

        await tester.pumpWidget(
          MaterialApp(
            home: Scaffold(
              body: Column(
                children: <Widget>[
                  SanctuaryCareDock(
                    palette: FerrisGameThemePalette.dark,
                    game: game,
                    activePose: FerrisCompanionPose.chill,
                    selectedDockIndex: 0,
                    onSelectDockIndex: (_) {},
                    onTriggerCareAction: (_) {},
                  ),
                  const InferenceWaitingIndicator(
                    initiallyExpanded: true,
                  ),
                  DownloadProgressCard(
                    progress: DownloadProgress_Downloading(
                      doneBytes: BigInt.from(512 * 1024 * 1024),
                      totalBytes: BigInt.from(2048 * 1024 * 1024),
                      bytesPerS: 42.0 * 1024 * 1024,
                    ),
                  ),
                ],
              ),
            ),
          ),
        );

        expect(find.text('+Mood · 12'), findsOneWidget);
        expect(find.text('+Energy · 12'), findsNothing);
        expect(find.textContaining('Play mini-game'), findsNothing);
        expect(find.textContaining('mini-game'), findsNothing);

        final moodNotifier = FerrisMoodNotifier();
        expect(moodNotifier.state.gameLaunchTriggerCount, equals(0));
        for (int i = 0;
            i < FerrisMoodNotifier.quickGameLaunchTapThreshold - 1;
            i++) {
          moodNotifier.triggerInteractivePlay();
        }
        expect(moodNotifier.state.gameLaunchTriggerCount, equals(0));
        moodNotifier.triggerInteractivePlay();
        expect(moodNotifier.state.gameLaunchTriggerCount, equals(1));
        moodNotifier.dispose();
      },
    );

    test(
      'FerrisChatBridgeCoordinator emits 0 mid-stream updates when game is closed, throttles to 4 Hz when open, and dispatches turn completion immediately',
      () {
        final bridge = FerrisChatBridgeCoordinator();
        int emitCount = 0;
        final target = _CountingChatNotifier(() => emitCount++);

        ChatState streamingState(int tokens, String text) => ChatState(
              conversationId: 'conv_1',
              isStreaming: true,
              activeTurnId: 'turn_1',
              totalTokens: tokens,
              messages: <ChatMessage>[
                ChatMessage(
                  id: 'm1',
                  role: MessageRole.assistant,
                  content: text,
                  createdAt: DateTime.utc(2026, 11, 21),
                  isStreaming: true,
                ),
              ],
            );

        // 1. Turn start dispatches immediately even when game is closed
        final s0 = const ChatState(conversationId: 'conv_1');
        final s1 = streamingState(1, 'H');
        bridge.forwardTransition(
          previous: s0,
          next: s1,
          isGameOverlayOpen: false,
          target: target,
          nowEpochMsOverride: 1000,
        );
        expect(emitCount, equals(1));

        // 2. 50 mid-stream tokens with game CLOSED produce ZERO emissions
        ChatState prev = s1;
        for (int i = 2; i <= 51; i++) {
          final next = streamingState(i, 'Hello $i');
          bridge.forwardTransition(
            previous: prev,
            next: next,
            isGameOverlayOpen: false,
            target: target,
            nowEpochMsOverride: 1000 + i * 20,
          );
          prev = next;
        }
        expect(emitCount, equals(1));

        // 3. With game OPEN, 10ms-spaced tokens throttle strictly to >=250ms (4 Hz)
        for (int i = 1; i <= 30; i++) {
          final next = streamingState(51 + i, 'Streaming $i');
          bridge.forwardTransition(
            previous: prev,
            next: next,
            isGameOverlayOpen: true,
            target: target,
            nowEpochMsOverride: 2100 + i * 25,
          );
          prev = next;
        }
        // Over 750ms at 4 Hz, only ~3-4 banner updates fire instead of 30
        expect(emitCount, greaterThanOrEqualTo(3));
        expect(emitCount, lessThanOrEqualTo(5));

        // 4. Turn completion dispatches immediately with 0ms delay!
        final int beforeDone = emitCount;
        final doneState = prev.copyWith(
          isStreaming: false,
          activeTurnId: null,
        );
        bridge.forwardTransition(
          previous: prev,
          next: doneState,
          isGameOverlayOpen: true,
          target: target,
          nowEpochMsOverride: 2851,
        );
        expect(emitCount, equals(beforeDone + 1));
      },
    );
  });
}

final class _CountingChatNotifier extends FerrisObservedChatNotifier {
  final VoidCallback onEmit;
  _CountingChatNotifier(this.onEmit);

  @override
  void emitState(ChatState nextState) {
    onEmit();
    super.emitState(nextState);
  }
}
