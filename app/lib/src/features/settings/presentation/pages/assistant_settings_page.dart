import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../providers/settings_provider.dart';
import '../preset_manager.dart';
import '../widgets/autoresume_policy_card.dart';
import '../widgets/heartbeat_config_card.dart';
import '../widgets/memory_vault_card.dart';
import '../widgets/settings_page_list.dart';
import '../widgets/tts_response_mode_card.dart';

/// Settings › Assistant — system-prompt presets, file-backed Markdown Memory Vault & Persona
/// (`SOUL.md`, `USER.md`, `MEMORY.md`), spoken-response policy, autoresume, and
/// Two-Stage Heartbeat (`HEARTBEAT.md` / `heartbeat.py`).
///
/// Generation sampling parameters live canonically in `ModelsBackendSettingsPage`
/// (`GenerationSamplingCard`), and trajectory compression/retention lives canonically
/// in `DeveloperSettingsPage` (`TrajectoryMaintenanceCard`).
class AssistantSettingsPage extends ConsumerWidget {
  const AssistantSettingsPage({super.key});

  @override
  Widget build(BuildContext context, WidgetRef ref) {
    final settings = ref.watch(settingsProvider);
    final notifier = ref.read(settingsProvider.notifier);

    return SettingsPageList(
      children: <Widget>[
        PresetManager(
          activePreset: settings.activePreset,
          availablePresets: settings.availablePresets,
          onSelectPreset: notifier.setActivePreset,
        ),
        const MemoryVaultCard(),
        TtsResponseModeCard(
          selectedMode: settings.ttsResponseMode,
          onSelectMode: notifier.setTtsResponseMode,
        ),
        const AutoresumePolicyCard(),
        const HeartbeatConfigCard(),
      ],
    );
  }
}
