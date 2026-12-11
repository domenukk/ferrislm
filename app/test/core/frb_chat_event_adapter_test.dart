import 'package:ferrislm_app/src/core/services/frb_chat_event_adapter.dart';
import 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_stub.dart'
    if (dart.library.io) 'package:ferrislm_app/src/core/services/frb_chat_event_ffi_io.dart'
    as ffi_bridge;
import 'package:ferrislm_app/src/core/services/turn_event.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('FrbChatEventAdapter.decodeWireJson', () {
    test('decodes delta and reasoning events', () {
      final delta = FrbChatEventAdapter.decodeWireJson(
        '{"event_type":"delta","text":"Hello world"}',
      );
      expect(delta, isA<TextDelta>());
      expect((delta as TextDelta).text, equals('Hello world'));

      final reasoning = FrbChatEventAdapter.decodeWireJson(
        '{"event_type":"reasoning","text":"Thinking..."}',
      );
      expect(reasoning, isA<ReasoningDelta>());
      expect((reasoning as ReasoningDelta).text, equals('Thinking...'));
    });

    test('decodes live stats and completed turn telemetry accurately', () {
      final stats = FrbChatEventAdapter.decodeWireJson(
        '{"event_type":"stats","tokens_per_second":24.5,"ttft_ms":310.2,"inter_token_latency_ms":40.8}',
      );
      expect(stats, isA<TurnStatsSampled>());
      final s = stats as TurnStatsSampled;
      expect(s.tokensPerSecond, closeTo(24.5, 0.001));
      expect(s.ttftMs, closeTo(310.2, 0.001));
      expect(s.interTokenLatencyMs, closeTo(40.8, 0.001));

      final done = FrbChatEventAdapter.decodeWireJson(
        '{"event_type":"done","prompt_tokens":128,"completion_tokens":64,"tokens_per_second":23.8,"ttft_ms":305.0}',
      );
      expect(done, isA<TurnCompleted>());
      final d = done as TurnCompleted;
      expect(d.promptTokens, equals(128));
      expect(d.completionTokens, equals(64));
      expect(d.tokensPerSecond, closeTo(23.8, 0.001));
      expect(d.ttftMs, closeTo(305.0, 0.001));
    });
  });

  group('frb_chat_event_ffi & DynamicLibraryChatRuntimeService', () {
    test(
      'DynamicLibraryChatRuntimeService resolves library candidate paths',
      () {
        final service = ffi_bridge.createDefaultChatRuntimeService();
        expect(service,
            same(ffi_bridge.DynamicLibraryChatRuntimeService.instance));
        final candidates = service.buildCandidatePaths(
          'libflm_ffi.so',
          cargoTargetDir: '/tmp/cargo-target',
          explicitLibraryPath: '/opt/flm/libflm_ffi.so',
        );
        expect(candidates.first, equals('/opt/flm/libflm_ffi.so'));
        expect(candidates, contains('/tmp/cargo-target/release/libflm_ffi.so'));
        expect(candidates, contains('/tmp/cargo-target/debug/libflm_ffi.so'));
      },
    );
  });
}
