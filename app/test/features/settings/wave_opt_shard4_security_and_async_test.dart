import 'dart:async';

import 'package:ferrislm_app/src/core/models/user_input.dart';
import 'package:ferrislm_app/src/core/services/backend_service.dart';
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:ferrislm_app/src/core/services/web_worker_transport.dart';
import 'package:ferrislm_app/src/core/services/webgpu_worker_backend_service.dart';
import 'package:ferrislm_app/src/core/utils/safe_async_helpers.dart';
import 'package:ferrislm_app/src/features/settings/data/hub_config_dto.dart';
import 'package:ferrislm_app/src/rust/api/dto.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';

import '../../helpers/mock_backend_service.dart';

final class _PauseRecordingCloudDelegate extends MockBackendService
    implements TurnPauseCapableBackendService {
  final List<String> pausedTurns = <String>[];
  final List<String> resumedTurns = <String>[];
  final List<String> stoppedTurns = <String>[];
  final Set<String> _paused = <String>{};
  final Completer<void> finishGate = Completer<void>();

  _PauseRecordingCloudDelegate()
      : super(catalogue: const <ModelCatalogueEntry>[]);

  @override
  Stream<TurnEvent> send(String conv, UserInput input) async* {
    yield const TurnStarted(turnId: 'cloud_turn_1', messageId: 'cloud_msg_1');
    yield const TextDelta('cloud-chunk-1');
    await finishGate.future;
  }

  @override
  bool isTurnPaused(String turn) => _paused.contains(turn);

  @override
  Future<void> pauseTurn(String turn) async {
    pausedTurns.add(turn);
    _paused.add(turn);
  }

  @override
  Future<void> resumeTurn(String turn) async {
    resumedTurns.add(turn);
    _paused.remove(turn);
  }

  @override
  Future<void> stop(String turn) async {
    stoppedTurns.add(turn);
    if (!finishGate.isCompleted) {
      finishGate.complete();
    }
    await super.stop(turn);
  }
}

void main() {
  group('Shard 4 Security, Wire Encoding & Async Hygiene', () {
    test(
      'HubSettingsPatch v2 wire encoding preserves omitted tokens and percent-encodes colon tokens/URLs',
      () {
        const HubSettingsPatch keepTokenPatch = HubSettingsPatch(
          endpoint: 'https://hf-mirror.com',
          maxParallelFiles: 8,
        );
        expect(
          keepTokenPatch.toWirePolicy(),
          'hub_settings:v2|set:https%3A%2F%2Fhf-mirror.com|8|keep',
        );

        const HubSettingsPatch envTokenPatch = HubSettingsPatch(
          endpoint: 'https://hub.example.org:8443/v1',
          maxParallelFiles: 4,
          token: 'env:HF_TOKEN',
        );
        expect(
          envTokenPatch.toWirePolicy(),
          'hub_settings:v2|set:https%3A%2F%2Fhub.example.org%3A8443%2Fv1|4|set:env%3AHF_TOKEN',
        );

        const HubSettingsPatch clearTokenPatch = HubSettingsPatch(token: '   ');
        expect(
          clearTokenPatch.toWirePolicy(),
          'hub_settings:v2|keep|keep|clear',
        );
      },
    );

    testWidgets(
      'runFutureSafely and cancelSubscriptionSafely handle SynchronousFuture errors and root-zone cancels in FakeAsync',
      (WidgetTester tester) async {
        Object? capturedSyncErr;
        runFutureSafely<int>(
          () => SynchronousFuture<int>(42),
          tag: 'TestSyncOk',
          onValue: (int v) => expect(v, 42),
        );

        runFutureSafely<int>(
          () => Future<int>.error(StateError('boom')),
          tag: 'TestAsyncErr',
          onValue: (_) => fail('must not succeed'),
          onError: (Object err, StackTrace _) => capturedSyncErr = err,
        );
        await tester.pump();
        expect(capturedSyncErr, isA<StateError>());

        final StreamController<int> broadcast =
            StreamController<int>.broadcast();
        final StreamSubscription<int> sub = broadcast.stream.listen((_) {});
        await cancelSubscriptionSafely(sub, tag: 'TestBroadcastCancel');
        await broadcast.close();
      },
    );

    test(
      'WebGpuWorkerBackendService delegates selected cloud:* model turns and pause/resume/stop controls to cloudTurnDelegate',
      () async {
        final _PauseRecordingCloudDelegate delegate =
            _PauseRecordingCloudDelegate();
        final InMemoryWorkerRpcTransport transport = InMemoryWorkerRpcTransport(
          onRequest: (Map<String, dynamic> req,
              void Function(Map<String, dynamic>) emit) {},
        );
        final WebGpuWorkerBackendService service = WebGpuWorkerBackendService(
          transport: transport,
        )..cloudTurnDelegate = delegate;

        final String convId = await service.createConversation('assistant');
        await service.executeSlashCommandOnBackend(
          convId,
          '/model cloud:anthropic/claude-sonnet-4-5',
        );

        final List<TurnEvent> events = <TurnEvent>[];
        final StreamSubscription<TurnEvent> turnSub = service
            .send(
              convId,
              const UserInput(
                text: 'hello cloud',
                attachments: <AttachmentRef>[],
                lineComments: <LineCommentAnchor>[],
                inputProvenance: InputProvenance.typed,
              ),
            )
            .listen(events.add);

        await Future<void>.delayed(Duration.zero);
        expect(events, isNotEmpty);

        await service.pauseTurn(convId);
        expect(delegate.pausedTurns, hasLength(1));
        expect(service.isTurnPaused(convId), isTrue);

        await service.resumeTurn(convId);
        expect(delegate.resumedTurns, hasLength(1));
        expect(service.isTurnPaused(convId), isFalse);

        await service.stop(convId);
        expect(delegate.stoppedTurns, isNotEmpty);
        await turnSub.cancel();
        service.dispose();
      },
    );
  });
}
