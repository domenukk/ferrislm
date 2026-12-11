import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/features/settings/data/settings_config_error.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/models/agent_config.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_category.dart';
import 'package:ferrislm_app/src/features/settings/providers/agent_config_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_category_provider.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_load_state.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';
import 'package:ferrislm_app/src/rust/api/mirror/errors.dart';

import 'recording_config_gateway.dart';

void main() {
  late RecordingConfigGateway gateway;
  late ProviderContainer container;

  setUp(() {
    gateway = RecordingConfigGateway(current: baseConfigDto);
    container = ProviderContainer(
      overrides: <Override>[
        settingsConfigGatewayProvider.overrideWithValue(gateway),
      ],
    );
    addTearDown(container.dispose);
  });

  tearDown(() async {
    await gateway.external.close();
  });

  Future<void> ready() async {
    await container.read(settingsProvider.notifier).initialLoad;
  }

  group('agentConfigProvider — default session mode via the gateway', () {
    test(
      'seeds from the snapshot and persists through config_apply only once',
      () async {
        gateway.current = copyDto(
          baseConfigDto,
          defaultSessionMode: ConfigSessionMode.yolo,
        );
        await ready();

        final AgentConfigNotifier notifier = container.read(
          agentConfigProvider.notifier,
        );
        expect(notifier.state.config.defaultMode, SessionExecutionMode.yolo);

        final SettingsConfigError? outcome = await notifier
            .setDefaultExecutionMode(SessionExecutionMode.anonymous);

        expect(outcome, isNull);
        expect(
            gateway.applied,
            <Matcher>[
              isA<DefaultSessionModePatch>().having(
                (DefaultSessionModePatch patch) => patch.mode,
                'mode',
                SessionExecutionMode.anonymous,
              ),
            ],
            reason: 'projecting the reply must not re-apply the patch');
        expect(
          container.read(settingsProvider).overviewDto?.defaultSessionMode,
          ConfigSessionMode.anonymous,
        );
        expect(
          notifier.state.config.defaultMode,
          SessionExecutionMode.anonymous,
        );
      },
    );

    test(
      'an external snapshot change is mirrored without writing back',
      () async {
        await ready();
        final AgentConfigNotifier notifier = container.read(
          agentConfigProvider.notifier,
        );
        expect(
          notifier.state.config.defaultMode,
          SessionExecutionMode.standard,
        );

        gateway.external.add(
          copyDto(baseConfigDto, defaultSessionMode: ConfigSessionMode.yolo),
        );
        await Future<void>.delayed(Duration.zero);

        expect(notifier.state.config.defaultMode, SessionExecutionMode.yolo);
        expect(gateway.applied, isEmpty);
      },
    );

    test(
      'a rejected write rolls back and is recorded as typed state',
      () async {
        await ready();
        final AgentConfigNotifier notifier = container.read(
          agentConfigProvider.notifier,
        );
        gateway.applyError = const ConfigStoreFailure(
          error: ChatError.invalidArgument(reason: 'mode not permitted'),
        );

        final SettingsConfigError? outcome =
            await notifier.setDefaultExecutionMode(SessionExecutionMode.yolo);

        expect(outcome, isA<ConfigStoreFailure>());
        expect(
          notifier.state.config.defaultMode,
          SessionExecutionMode.standard,
        );
        expect(
          notifier.state.activeExecutionMode,
          SessionExecutionMode.standard,
        );
        expect(notifier.state.errorMessage, outcome?.message);
        expect(
          container.read(settingsLoadStateProvider),
          isA<SettingsReady>().having(
            (SettingsReady state) => state.lastApplyError,
            'lastApplyError',
            isA<ConfigStoreFailure>(),
          ),
        );
      },
    );
  });

  group('settingsCategoryProvider — last category via the gateway', () {
    test('seeds from the snapshot and persists a selection once', () async {
      await ready();
      final SettingsCategoryNotifier notifier = container.read(
        settingsCategoryProvider.notifier,
      );
      expect(notifier.state, SettingsCategory.assistant);

      final SettingsConfigError? outcome = await notifier.select(
        SettingsCategory.developer,
      );

      expect(outcome, isNull);
      expect(gateway.applied, <Matcher>[
        isA<SettingsLastCategoryPatch>().having(
          (SettingsLastCategoryPatch patch) => patch.category,
          'category',
          SettingsCategory.developer,
        ),
      ]);
      expect(
        container.read(settingsProvider).overviewDto?.settingsLastCategory,
        SettingsCategory.developer.name,
      );
      expect(notifier.state, SettingsCategory.developer);
    });

    test('the assignment form persists through the same path', () async {
      await ready();
      final SettingsCategoryNotifier notifier = container.read(
        settingsCategoryProvider.notifier,
      );

      notifier.state = SettingsCategory.developer;
      await Future<void>.delayed(Duration.zero);

      expect(gateway.applied, hasLength(1));
      expect(gateway.applied.single, isA<SettingsLastCategoryPatch>());
    });

    test(
      'an unknown persisted category is reported, not defaulted silently',
      () async {
        gateway.current = copyDto(baseConfigDto, settingsLastCategory: 'bogus');
        await ready();

        final SettingsCategory selected = container.read(
          settingsCategoryProvider,
        );

        expect(selected, SettingsCategory.appearance);
        expect(
          container.read(settingsLoadStateProvider),
          isA<SettingsReady>().having(
            (SettingsReady state) => state.lastApplyError,
            'lastApplyError',
            isA<ConfigSnapshotInvalid>().having(
              (ConfigSnapshotInvalid error) => error.value,
              'value',
              'bogus',
            ),
          ),
        );
      },
    );

    test(
      'a rejected write keeps the selection and records the error',
      () async {
        await ready();
        final SettingsCategoryNotifier notifier = container.read(
          settingsCategoryProvider.notifier,
        );
        gateway.applyError = const ConfigStoreUnavailable(reason: 'offline');

        final SettingsConfigError? outcome = await notifier.select(
          SettingsCategory.developer,
        );

        expect(outcome, isA<ConfigStoreUnavailable>());
        expect(notifier.state, SettingsCategory.developer);
        expect(
          container.read(settingsLoadStateProvider),
          isA<SettingsLoadFailed>(),
        );
      },
    );
  });
}
