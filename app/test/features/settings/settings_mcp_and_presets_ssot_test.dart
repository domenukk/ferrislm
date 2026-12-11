import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

import 'package:ferrislm_app/src/core/services/secure_token_storage.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/models/settings_state.dart';
import 'package:ferrislm_app/src/features/settings/providers/settings_provider.dart';
import 'package:ferrislm_app/src/rust/api/config.dart';

import 'recording_config_gateway.dart';

void main() {
  group('Settings MCP & Presets SSOT & Typed Patches (L151.A.1)', () {
    test('BrowserSettingsConfigGateway roundtrips McpServerExposureScopePatch',
        () async {
      final BrowserSettingsConfigGateway gateway =
          BrowserSettingsConfigGateway();
      final ConfigOverviewDto initial = await gateway.snapshot();
      expect(initial.tomlText.isNotEmpty, isTrue);

      final ConfigOverviewDto updatedUnix = await gateway.apply(
        const McpServerExposureScopePatch(
            McpServerExposureScopeUi.unixSocketOnly),
      );
      final SettingsState stateUnix = SettingsState.fromDto(updatedUnix);
      expect(stateUnix.mcpServerExposureScope,
          McpServerExposureScopeUi.unixSocketOnly);
      expect(stateUnix.exposeBuiltinToolsAsServer, isTrue);
      expect(
          updatedUnix.tomlText
              .contains('server_exposure_scope = "unix_socket_only"'),
          isTrue);
      expect(
          updatedUnix.tomlText
              .contains('expose_builtin_tools_as_server = true'),
          isTrue);

      final ConfigOverviewDto updatedDisabled = await gateway.apply(
        const McpServerExposureScopePatch(McpServerExposureScopeUi.disabled),
      );
      final SettingsState stateDisabled =
          SettingsState.fromDto(updatedDisabled);
      expect(stateDisabled.mcpServerExposureScope,
          McpServerExposureScopeUi.disabled);
      expect(stateDisabled.exposeBuiltinToolsAsServer, isFalse);
      expect(
          updatedDisabled.tomlText
              .contains('server_exposure_scope = "disabled"'),
          isTrue);
      expect(
          updatedDisabled.tomlText
              .contains('expose_builtin_tools_as_server = false'),
          isTrue);

      final ConfigOverviewDto updatedGeneral = await gateway.apply(
        const McpServerExposureScopePatch(McpServerExposureScopeUi.general),
      );
      final SettingsState stateGeneral = SettingsState.fromDto(updatedGeneral);
      expect(stateGeneral.mcpServerExposureScope,
          McpServerExposureScopeUi.general);
      expect(stateGeneral.exposeBuiltinToolsAsServer, isTrue);
      expect(
          updatedGeneral.tomlText.contains('server_exposure_scope = "general"'),
          isTrue);
      expect(
          updatedGeneral.tomlText
              .contains('expose_builtin_tools_as_server = true'),
          isTrue);
    });

    test('BrowserSettingsConfigGateway roundtrips McpServerAuthTokenPatch',
        () async {
      final BrowserSettingsConfigGateway gateway =
          BrowserSettingsConfigGateway();

      final ConfigOverviewDto updatedWithToken = await gateway.apply(
        const McpServerAuthTokenPatch('secret_token_abc_123'),
      );
      final SettingsState stateWithToken =
          SettingsState.fromDto(updatedWithToken);
      expect(stateWithToken.mcpServerAuthToken, 'secret_token_abc_123');
      expect(
          updatedWithToken.tomlText
              .contains('server_auth_token = "secret_token_abc_123"'),
          isTrue);

      final ConfigOverviewDto clearedToken = await gateway.apply(
        const McpServerAuthTokenPatch(null),
      );
      final SettingsState stateCleared = SettingsState.fromDto(clearedToken);
      expect(stateCleared.mcpServerAuthToken, '');
      expect(clearedToken.tomlText.contains('server_auth_token'), isFalse);
    });

    test('SettingsProvider dispatches typed patches without RawTomlPatch',
        () async {
      final RecordingConfigGateway gateway = RecordingConfigGateway(
        current: baseConfigDto,
        reduce: (ConfigOverviewDto dto, SettingsPatch patch) {
          if (patch is McpServerExposureScopePatch) {
            final String toml =
                BrowserSettingsConfigGateway.updateMcpExposureScopeInToml(
              dto.tomlText,
              patch.scope,
            );
            return copyDto(dto, tomlText: toml);
          }
          if (patch is McpServerAuthTokenPatch) {
            final String toml =
                BrowserSettingsConfigGateway.updateMcpAuthTokenInToml(
              dto.tomlText,
              patch.token,
            );
            return copyDto(dto, tomlText: toml);
          }
          if (patch is ShellUseInternalShellPatch) {
            return copyDto(
              dto,
              shell: ConfigShellSectionDto(
                useInternalShell: patch.useInternalShell,
                compiledWithInternalShell: dto.shell.compiledWithInternalShell,
                fullShell: dto.shell.fullShell,
                timeoutSecs: dto.shell.timeoutSecs,
                maxOutputBytes: dto.shell.maxOutputBytes,
                allowedCommands: dto.shell.allowedCommands,
                deniedCommands: dto.shell.deniedCommands,
              ),
            );
          }
          return RecordingConfigGateway.reduceCommonPatches(dto, patch);
        },
      );
      final KeystoreSecureTokenStorage tokens =
          KeystoreSecureTokenStorage(forceVolatileTestMode: true);
      final ConfigProjectionNotifier notifier = ConfigProjectionNotifier(
        gateway: gateway,
        secureTokenStorage: tokens,
      );
      addTearDown(notifier.dispose);
      await notifier.initialLoad;

      await notifier
          .setMcpServerExposureScope(McpServerExposureScopeUi.unixSocketOnly);
      expect(gateway.applied.last, isA<McpServerExposureScopePatch>());
      expect((gateway.applied.last as McpServerExposureScopePatch).scope,
          McpServerExposureScopeUi.unixSocketOnly);
      expect(notifier.state.mcpServerExposureScope,
          McpServerExposureScopeUi.unixSocketOnly);

      await notifier.setMcpServerAuthToken('auth_token_test_xyz');
      expect(gateway.applied.last, isA<McpServerAuthTokenPatch>());
      expect((gateway.applied.last as McpServerAuthTokenPatch).token,
          'auth_token_test_xyz');
      expect(notifier.state.mcpServerAuthToken, 'auth_token_test_xyz');

      await notifier.setShellUseInternalShell(false);
      expect(gateway.applied.last, isA<ShellUseInternalShellPatch>());
      expect(
          (gateway.applied.last as ShellUseInternalShellPatch).useInternalShell,
          isFalse);
      expect(notifier.state.shellUseInternalShell, isFalse);

      for (final SettingsPatch patch in gateway.applied) {
        expect(patch, isNot(isA<RawTomlPatch>()),
            reason:
                'Dispatched patches must be strongly-typed, never RawTomlPatch');
      }
    });

    test(
        'SettingsState projects custom [agents.<id>] presets from TOML without regex',
        () {
      const String customToml = '''
[routing]
default = "local"

[agents.deep_analyst]
name = "Deep Analyst"
system_prompt = "You analyze problems deeply."

[agents.code_reviewer]
name = "Code Reviewer"

[mcp]
server_exposure_scope = "unix_socket_only"
server_auth_token = "tok_789"
''';

      final ConfigOverviewDto dto = copyDto(
        baseConfigDto,
        tomlText: customToml,
      );

      final SettingsState state = SettingsState.fromDto(dto);
      expect(state.mcpServerExposureScope,
          McpServerExposureScopeUi.unixSocketOnly);
      expect(state.mcpServerAuthToken, 'tok_789');
      expect(state.availablePresets.contains('deep_analyst'), isTrue);
      expect(state.availablePresets.contains('code_reviewer'), isTrue);
      expect(state.availablePresets.contains('assistant'), isTrue);
      expect(state.availablePresets.contains('rust_ace'), isFalse);
      expect(state.activePreset, 'coder');
    });

    test('Zero RegExp in settings_state.dart and settings_provider.dart', () {
      final File stateFile =
          File('lib/src/features/settings/models/settings_state.dart');
      expect(stateFile.existsSync(), isTrue);
      final String stateContent = stateFile.readAsStringSync();
      expect(
        stateContent.contains('RegExp'),
        isFalse,
        reason: 'settings_state.dart must have 0 occurrences of RegExp',
      );

      final File providerFile =
          File('lib/src/features/settings/providers/settings_provider.dart');
      expect(providerFile.existsSync(), isTrue);
      final String providerContent = providerFile.readAsStringSync();
      expect(
        providerContent.contains('RegExp'),
        isFalse,
        reason: 'settings_provider.dart must have 0 occurrences of RegExp',
      );
      expect(
        providerContent.contains('_replaceInternalShellInToml'),
        isFalse,
        reason: '_replaceInternalShellInToml must be completely deleted',
      );
    });

    group(
        'Gate R — McpServerExposureScopeUi & McpServerExposureScopePatch wire validation rejects invalid inputs',
        () {
      test('rejects unknown exposure scope wire values with ArgumentError', () {
        const List<String> invalidWireValues = <String>[
          'bogus_scope',
          'invalid_scope',
          'public_internet',
          'wide_open',
          'remote_world',
          '192.168.1.1',
          'random',
          '',
          '   ',
        ];

        for (final String invalid in invalidWireValues) {
          expect(
            () => McpServerExposureScopeUi.fromWire(invalid),
            throwsA(isA<ArgumentError>()),
            reason:
                'McpServerExposureScopeUi.fromWire("$invalid") must throw ArgumentError',
          );
          expect(
            () => McpServerExposureScopePatch.fromWire(invalid),
            throwsA(isA<ArgumentError>()),
            reason:
                'McpServerExposureScopePatch.fromWire("$invalid") must throw ArgumentError',
          );
        }
      });

      test('accepts all canonical and alias scope wire values', () {
        expect(
          McpServerExposureScopePatch.fromWire('disabled').scope,
          McpServerExposureScopeUi.disabled,
        );
        expect(
          McpServerExposureScopePatch.fromWire('off').scope,
          McpServerExposureScopeUi.disabled,
        );
        expect(
          McpServerExposureScopePatch.fromWire('none').scope,
          McpServerExposureScopeUi.disabled,
        );
        expect(
          McpServerExposureScopePatch.fromWire('false').scope,
          McpServerExposureScopeUi.disabled,
        );
        expect(
          McpServerExposureScopePatch.fromWire('unix_socket_only').scope,
          McpServerExposureScopeUi.unixSocketOnly,
        );
        expect(
          McpServerExposureScopePatch.fromWire('unix').scope,
          McpServerExposureScopeUi.unixSocketOnly,
        );
        expect(
          McpServerExposureScopePatch.fromWire('ipc').scope,
          McpServerExposureScopeUi.unixSocketOnly,
        );
        expect(
          McpServerExposureScopePatch.fromWire('loopback_only').scope,
          McpServerExposureScopeUi.loopbackOnly,
        );
        expect(
          McpServerExposureScopePatch.fromWire('localhost').scope,
          McpServerExposureScopeUi.loopbackOnly,
        );
        expect(
          McpServerExposureScopePatch.fromWire('127.0.0.1').scope,
          McpServerExposureScopeUi.loopbackOnly,
        );
        expect(
          McpServerExposureScopePatch.fromWire('general').scope,
          McpServerExposureScopeUi.general,
        );
        expect(
          McpServerExposureScopePatch.fromWire('lan').scope,
          McpServerExposureScopeUi.general,
        );
        expect(
          McpServerExposureScopePatch.fromWire('mesh').scope,
          McpServerExposureScopeUi.general,
        );
        expect(
          McpServerExposureScopePatch.fromWire('0.0.0.0').scope,
          McpServerExposureScopeUi.general,
        );
      });
    });
  });
}
