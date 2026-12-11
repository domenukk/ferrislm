import 'dart:async';

import 'package:ferrislm_app/src/features/project/models/project_workspace.dart';
import 'package:ferrislm_app/src/features/project/presentation/file_preview_workbench/rich_editor_widget.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_config_gateway.dart';
import 'package:ferrislm_app/src/features/settings/data/settings_patch.dart';
import 'package:ferrislm_app/src/features/settings/presentation/pages/appearance_settings_page.dart';
import 'package:ferrislm_app/src/features/settings/presentation/widgets/keybindings_settings_card.dart';
import 'package:ferrislm_app/src/rust/api/config.dart'
    hide ConfigKeybindingsDto;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';
import 'package:flutter_test/flutter_test.dart';

import 'recording_config_gateway.dart';

class _FakeKeybindingsSettingsGateway
    implements SettingsConfigGateway, SettingsTierPatchReceiver {
  _FakeKeybindingsSettingsGateway({
    ConfigKeybindingsDto initialKeybindings = const ConfigKeybindingsDto(),
  }) : _dto = _buildDto(initialKeybindings);

  ConfigOverviewDto _dto;
  final List<KeybindingsConfigPatch> appliedKeybindingsPatches =
      <KeybindingsConfigPatch>[];
  final StreamController<ConfigOverviewDto> _updates =
      StreamController<ConfigOverviewDto>.broadcast();

  static ConfigOverviewDto _buildDto(ConfigKeybindingsDto keybindings) {
    final String tomlText = keybindings.applyToTomlText('');
    return copyDto(
      baseConfigDto,
      tomlText: tomlText,
      storeDescription: 'Filesystem (/tmp/agent.toml)',
      provenance: const <ConfigProvenanceItemDto>[
        ConfigProvenanceItemDto(
          key: 'keybindings.vim_mode',
          layer: 'user',
          sourceDetail: '/tmp/agent.toml',
        ),
        ConfigProvenanceItemDto(
          key: 'keybindings.leader_key',
          layer: 'workspace',
          sourceDetail: '.flm/agent.toml',
        ),
      ],
    );
  }

  @override
  Future<ConfigOverviewDto> snapshot() async => _dto;

  @override
  Future<ConfigOverviewDto> apply(SettingsPatch patch) async {
    if (patch is RawTomlPatch) {
      final ConfigKeybindingsDto parsed =
          ConfigKeybindingsDto.fromTomlText(patch.toml);
      _dto = _buildDto(parsed);
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Future<ConfigOverviewDto> handleTierPatch(dynamic patch) async {
    if (patch is KeybindingsConfigPatch) {
      appliedKeybindingsPatches.add(patch);
      _dto = _buildDto(patch.toDto());
      _updates.add(_dto);
    }
    return _dto;
  }

  @override
  Stream<ConfigOverviewDto> updates() => _updates.stream;
}

Widget _wrapAppearancePage(_FakeKeybindingsSettingsGateway gateway) {
  return ProviderScope(
    overrides: <Override>[
      settingsConfigGatewayProvider.overrideWithValue(gateway),
    ],
    child: const MaterialApp(
      home: Scaffold(
        body: AppearanceSettingsPage(),
      ),
    ),
  );
}

void main() {
  setUp(() {
    activeEditorKeybindingsNotifier.value = const ConfigKeybindingsDto();
  });

  group('KeybindingsSettingsCard (L150.C.2)', () {
    testWidgets(
      'renders KeybindingsSettingsCard in AppearanceSettingsPage with default values (vimMode=false, leaderKey=<Space>) and provenance badges',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1280, 1800));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final _FakeKeybindingsSettingsGateway gateway =
            _FakeKeybindingsSettingsGateway();

        await tester.pumpWidget(_wrapAppearancePage(gateway));
        await tester.pumpAndSettle();

        expect(find.byKey(KeybindingsSettingsCard.cardKey), findsOneWidget);
        expect(
          find.text('Keyboard & Editor Keybindings'),
          findsOneWidget,
        );

        final SwitchListTile vimSwitch = tester.widget<SwitchListTile>(
          find.byKey(KeybindingsSettingsCard.vimModeSwitchKey),
        );
        expect(vimSwitch.value, isFalse);

        // Leader key section is hidden while Modal Vim Editing is OFF.
        expect(find.byKey(KeybindingsSettingsCard.leaderKeyFieldKey),
            findsNothing);

        expect(activeEditorKeybindingsNotifier.value.vimMode, isFalse);
        expect(activeEditorKeybindingsNotifier.value.leaderKey, '<Space>');
      },
    );

    testWidgets(
      'toggling Vim mode and changing leader key persists [keybindings] to agent.toml and binds modal editing in FlmRichCodeEditor',
      (WidgetTester tester) async {
        await tester.binding.setSurfaceSize(const Size(1280, 2200));
        addTearDown(() => tester.binding.setSurfaceSize(null));

        final _FakeKeybindingsSettingsGateway gateway =
            _FakeKeybindingsSettingsGateway();
        final TextEditingController editorController =
            TextEditingController(text: 'fn main() {\n  let x = 42;\n}');
        addTearDown(editorController.dispose);

        const ProjectFileItem sampleFile = ProjectFileItem(
          path: 'src/main.rs',
          name: 'main.rs',
          isDirectory: false,
          sizeBytes: 27,
          content: 'fn main() {\n  let x = 42;\n}',
        );

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: Column(
                  children: <Widget>[
                    const Expanded(child: AppearanceSettingsPage()),
                    SizedBox(
                      height: 360,
                      child: FlmRichCodeEditor(
                        item: sampleFile,
                        controller: editorController,
                        wordWrap: false,
                        onWordWrapChanged: (_) {},
                        onSave: () {},
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        // Gate R baseline: while Vim mode is disabled in UI, no Vim badge is shown
        // and Escape + h/l do not activate Vim normal-mode cursor motion.
        expect(find.byKey(FlmRichCodeEditor.vimModeBadgeKey), findsNothing);
        editorController.selection = const TextSelection.collapsed(offset: 5);
        final VimModalKeyResult disabledResult =
            CodeEditorTextActions.handleVimModalKey(
          event: const KeyDownEvent(
            physicalKey: PhysicalKeyboardKey.keyH,
            logicalKey: LogicalKeyboardKey.keyH,
            character: 'h',
            timeStamp: Duration.zero,
          ),
          vimModeEnabled: activeEditorKeybindingsNotifier.value.vimMode,
          currentMode: VimEditorMode.normal,
          value: editorController.value,
        );
        expect(disabledResult.handled, isFalse);
        expect(disabledResult.mode, VimEditorMode.insert);
        expect(disabledResult.value.selection.baseOffset, 5);

        // Toggle Vim Mode on in KeybindingsSettingsCard.
        await tester.ensureVisible(
          find.byKey(KeybindingsSettingsCard.vimModeSwitchKey),
        );
        await tester.tap(find.byKey(KeybindingsSettingsCard.vimModeSwitchKey));
        await tester.pumpAndSettle();

        expect(activeEditorKeybindingsNotifier.value.vimMode, isTrue);
        expect(gateway.appliedKeybindingsPatches, hasLength(1));
        expect(gateway.appliedKeybindingsPatches.last.vimMode, isTrue);
        expect(gateway.appliedKeybindingsPatches.last.leaderKey, '<Space>');

        // Select comma ',' leader key preset chip.
        await tester.ensureVisible(
          find.byKey(KeybindingsSettingsCard.leaderPresetChipKey(',')),
        );
        await tester.tap(
          find.byKey(KeybindingsSettingsCard.leaderPresetChipKey(',')),
        );
        await tester.pumpAndSettle();

        expect(activeEditorKeybindingsNotifier.value.leaderKey, ',');
        expect(gateway.appliedKeybindingsPatches.last.vimMode, isTrue);
        expect(gateway.appliedKeybindingsPatches.last.leaderKey, ',');

        final ConfigOverviewDto persistedDto = await gateway.snapshot();
        expect(persistedDto.tomlText, contains('[keybindings]'));
        expect(persistedDto.tomlText, contains('vim_mode = true'));
        expect(persistedDto.tomlText, contains('leader_key = ","'));

        // FlmRichCodeEditor now displays the live Vim status badge.
        expect(find.byKey(FlmRichCodeEditor.vimModeBadgeKey), findsOneWidget);
        expect(find.text('VIM: INSERT · Leader ,'), findsOneWidget);

        // Focus the code editor TextField and exercise Escape -> NORMAL -> h/l/v/i.
        final Finder editorFieldFinder =
            find.byKey(const Key('file_inline_editor_field'));
        await tester.tap(editorFieldFinder);
        await tester.pumpAndSettle();
        editorController.selection = const TextSelection.collapsed(offset: 6);

        // Press Escape to enter NORMAL mode.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.escape);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(find.text('VIM: NORMAL · Leader ,'), findsOneWidget);

        // Press 'h' in NORMAL mode -> moves cursor left from 6 to 5 without mutating text.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyH, character: 'h');
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyH);
        await tester.pumpAndSettle();
        expect(editorController.selection.baseOffset, 5);
        expect(editorController.text, 'fn main() {\n  let x = 42;\n}');

        // Press 'l' in NORMAL mode -> moves cursor right from 5 to 6.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyL, character: 'l');
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyL);
        await tester.pumpAndSettle();
        expect(editorController.selection.baseOffset, 6);

        // Press 'v' in NORMAL mode -> enters VISUAL mode.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyV, character: 'v');
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyV);
        await tester.pumpAndSettle();
        expect(find.text('VIM: VISUAL · Leader ,'), findsOneWidget);

        // Press Escape -> returns to NORMAL mode, then 'i' -> returns to INSERT mode.
        await tester.sendKeyDownEvent(LogicalKeyboardKey.escape);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.escape);
        await tester.pumpAndSettle();
        expect(find.text('VIM: NORMAL · Leader ,'), findsOneWidget);

        await tester.sendKeyDownEvent(LogicalKeyboardKey.keyI, character: 'i');
        await tester.sendKeyUpEvent(LogicalKeyboardKey.keyI);
        await tester.pumpAndSettle();
        expect(find.text('VIM: INSERT · Leader ,'), findsOneWidget);

        // Reset defaults restores vimMode=false and leaderKey=<Space>.
        await tester.ensureVisible(
          find.byKey(KeybindingsSettingsCard.resetDefaultsKey),
        );
        await tester.tap(find.byKey(KeybindingsSettingsCard.resetDefaultsKey));
        await tester.pumpAndSettle();

        expect(activeEditorKeybindingsNotifier.value.vimMode, isFalse);
        expect(activeEditorKeybindingsNotifier.value.leaderKey, '<Space>');
        expect(find.byKey(FlmRichCodeEditor.vimModeBadgeKey), findsNothing);
      },
    );

    test('KeybindingsConfigPatch wire policy and TOML roundtrip', () {
      final KeybindingsConfigPatch patch = SettingsKeybindingsPatch.keybindings(
        vimMode: true,
        leaderKey: ',',
      );
      expect(
        structuredConfigPatchJson(patch),
        equals(<String, Object?>{
          'kind': 'keybindings',
          'vim_mode': true,
          'leader_key': ',',
        }),
      );

      final String updatedToml = patch.toDto().applyToTomlText('');
      expect(updatedToml, contains('[keybindings]'));
      expect(updatedToml, contains('vim_mode = true'));
      expect(updatedToml, contains('leader_key = ","'));

      final ConfigKeybindingsDto reparsed =
          ConfigKeybindingsDto.fromTomlText(updatedToml);
      expect(reparsed.vimMode, isTrue);
      expect(reparsed.leaderKey, ',');
    });

    testWidgets(
      'custom leader key input appears only when Custom chip is selected under Vim mode and persists on submit',
      (WidgetTester tester) async {
        final _FakeKeybindingsSettingsGateway gateway =
            _FakeKeybindingsSettingsGateway();

        await tester.pumpWidget(
          ProviderScope(
            overrides: <Override>[
              settingsConfigGatewayProvider.overrideWithValue(gateway),
            ],
            child: MaterialApp(
              home: Scaffold(
                body: SingleChildScrollView(
                  child: KeybindingsSettingsCard(gateway: gateway),
                ),
              ),
            ),
          ),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(KeybindingsSettingsCard.leaderKeyFieldKey),
          findsNothing,
        );

        await tester.tap(find.byKey(KeybindingsSettingsCard.vimModeSwitchKey));
        await tester.pumpAndSettle();

        // Still no duplicate <Space> TextField while <Space> preset chip is selected.
        expect(
          find.byKey(KeybindingsSettingsCard.leaderKeyFieldKey),
          findsNothing,
        );

        await tester.tap(
          find.byKey(KeybindingsSettingsCard.leaderPresetChipKey('custom')),
        );
        await tester.pumpAndSettle();

        expect(
          find.byKey(KeybindingsSettingsCard.leaderKeyFieldKey),
          findsOneWidget,
        );
        await tester.enterText(
          find.byKey(KeybindingsSettingsCard.leaderKeyFieldKey),
          ';',
        );
        await tester.testTextInput.receiveAction(TextInputAction.done);
        await tester.pumpAndSettle();

        expect(gateway.appliedKeybindingsPatches.last.vimMode, isTrue);
        expect(gateway.appliedKeybindingsPatches.last.leaderKey, ';');
      },
    );
  });
}
