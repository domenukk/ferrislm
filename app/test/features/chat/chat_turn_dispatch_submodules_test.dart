import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../helpers/mock_backend_service.dart';
import 'package:ferrislm_app/src/features/chat/models/message_role.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_session_restore_coordinator.dart';
import 'package:ferrislm_app/src/features/chat/providers/chat_turn_dispatch_coordinator.dart';
import 'package:ferrislm_app/src/features/composer/models/attachment_item.dart';
import 'package:ferrislm_app/src/features/composer/models/thinking_mode.dart';
import 'package:ferrislm_app/src/features/settings/data/autoresume_policy.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/mirror/models.dart';

import '../../support/fixed_autoresume_settings.dart';

final _testRefProvider = Provider<Ref>((ref) => ref);

void main() {
  group('ChatTurnDispatchCoordinator Unit Tests', () {
    test('hasReadyModel returns false when ref is null', () {
      expect(ChatTurnDispatchCoordinator.hasReadyModel(ref: null), isFalse);
    });

    test('resolveModelBinding returns empty modelId when ref is null', () {
      final binding = ChatTurnDispatchCoordinator.resolveModelBinding(
        ref: null,
        prompt: 'Hello world',
        attachments: const <AttachmentItem>[],
      );
      expect(binding.modelId, isEmpty);
      expect(binding.reason, equals('Auto'));
    });

    test('resolveProvenance identifies typed provenance for plain text', () {
      final provenance = ChatTurnDispatchCoordinator.resolveProvenance(
        ref: null,
        text: 'Fix bug in engine',
        attachments: const <AttachmentItem>[],
        modelId: 'edge0-8b',
        usedMicrophone: false,
        hasSttSystemTag: false,
      );
      expect(provenance, equals(InputProvenance.typed));
    });

    test(
        'resolveProvenance identifies speechToText when usedMicrophone is true',
        () {
      final provenance = ChatTurnDispatchCoordinator.resolveProvenance(
        ref: null,
        text: 'Hello voice assistant',
        attachments: const <AttachmentItem>[],
        modelId: 'edge0-8b',
        usedMicrophone: true,
        hasSttSystemTag: false,
      );
      expect(provenance, equals(InputProvenance.speechToText));
    });

    test('resolveProvenance identifies speechToText from system tag in text',
        () {
      final provenance = ChatTurnDispatchCoordinator.resolveProvenance(
        ref: null,
        text:
            '<SYSTEM> The following text is from speech to text: Good morning',
        attachments: const <AttachmentItem>[],
        modelId: 'edge0-8b',
        usedMicrophone: false,
        hasSttSystemTag: true,
      );
      expect(provenance, equals(InputProvenance.speechToText));
    });

    test('createUserInput constructs valid wire struct', () {
      final input = ChatTurnDispatchCoordinator.createUserInput(
        text: 'Test user prompt',
        attachments: const <AttachmentItem>[],
        thinkingMode: ThinkingMode.compact,
        modelId: 'edge0-8b',
        provenance: InputProvenance.typed,
        explicitOverride: 'custom-expert',
      );
      expect(input.text, equals('Test user prompt'));
      expect(input.modelOverride, equals('custom-expert'));
      expect(input.enableThinking, isTrue);
      expect(input.inputProvenance, equals(InputProvenance.typed));
      expect(input.attachments, isEmpty);
    });

    test('createTurnMessages constructs paired user and assistant messages',
        () {
      final turnMessages = ChatTurnDispatchCoordinator.createTurnMessages(
        text: 'Run tests',
        attachments: const <AttachmentItem>[],
        assistantMsgId: 'msg_test_assistant_1',
        resolvedBinding: (modelId: 'edge0-8b', reason: 'Auto'),
        isAwaitingCompute: false,
        seq: 42,
        nowMicros: 1000000,
      );

      expect(turnMessages.userMsg.role, equals(MessageRole.user));
      expect(turnMessages.userMsg.content, equals('Run tests'));
      expect(turnMessages.userMsg.id, equals('msg_1000000_42_u'));

      expect(turnMessages.assistantMsg.role, equals(MessageRole.assistant));
      expect(turnMessages.assistantMsg.isStreaming, isTrue);
      expect(turnMessages.assistantMsg.isAwaitingCompute, isFalse);
      expect(turnMessages.assistantMsg.id, equals('msg_test_assistant_1'));
      expect(
          turnMessages.assistantMsg.modelBinding?.modelId, equals('edge0-8b'));
      expect(turnMessages.assistantMsg.modelBinding?.backend, equals('local'));
    });
  });

  group('ChatSessionRestoreCoordinator Unit Tests', () {
    test('persistActiveConversation succeeds with mock backend', () async {
      final backend = MockBackendService();
      String? recordedError;

      await ChatSessionRestoreCoordinator.persistActiveConversation(
        backend: backend,
        convId: 'conv_unit_test_123',
        onError: (err) => recordedError = err,
      );

      expect(recordedError, isNull);
    });

    test('scheduleRestoreLastSession triggers onRestore if policy known',
        () async {
      final container = ProviderContainer(
        overrides: [
          settingsProvider.overrideWith(
            (ref) => FixedAutoresumeSettingsNotifier(
              policy: AutoresumePolicy.restoreView,
            ),
          ),
        ],
      );
      addTearDown(container.dispose);

      final ref = container.read(_testRefProvider);
      AutoresumePolicy? restoredPolicy;
      final sub = ChatSessionRestoreCoordinator.scheduleRestoreLastSession(
        ref: ref,
        onRestore: (policy) async {
          restoredPolicy = policy;
        },
      );

      expect(sub, isNull);
      expect(restoredPolicy, equals(AutoresumePolicy.restoreView));
    });
  });
}
