import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../model/providers/model_manager_provider.dart';
import '../presentation/tune_assistant_sheet.dart';
import '../providers/agent_config_provider.dart';
import '../providers/settings_provider.dart';
import 'settings_category.dart';

/// Strongly-typed search index entry mapping setting titles, live values & dynamic items to a [SettingsCategory].
class SettingsSearchEntry {
  final String title;
  final String description;
  final SettingsCategory category;

  const SettingsSearchEntry({
    required this.title,
    required this.description,
    required this.category,
  });

  /// Baseline static catalog used when no [WidgetRef] is available.
  static const List<SettingsSearchEntry> catalog = <SettingsSearchEntry>[
    SettingsSearchEntry(
      title: 'Theme Mode (System / Light / Dark / Lights Out)',
      description: 'Color palette, contrast, and light/dark visual mode',
      category: SettingsCategory.appearance,
    ),
    SettingsSearchEntry(
      title: 'Desktop Workspace, Sidebars & Zen Focus Mode',
      description: 'Left conversation rail, right workbench tab, focus mode',
      category: SettingsCategory.appearance,
    ),
    SettingsSearchEntry(
      title: 'Inference Backend (Local / WebGPU / Remote Cloud API)',
      description:
          'On-device GPU/CPU, Gemini API, OpenAI, OpenRouter, ferrisLM Server',
      category: SettingsCategory.modelsAndBackend,
    ),
    SettingsSearchEntry(
      title: 'Models & Routing Tiers',
      description:
          'Active routing tiers, subagent model routing, and remote endpoints',
      category: SettingsCategory.modelsAndBackend,
    ),
    SettingsSearchEntry(
      title: 'MoE Routing, Expert Cache & Shader Bounds Checking',
      description:
          'Active expert limits, disk streaming, and shader bounds checking',
      category: SettingsCategory.modelsAndBackend,
    ),
    SettingsSearchEntry(
      title: 'LoRA Adapters & Training / Distillation Studio',
      description:
          'Fine-tuned style and task weights, QLoRA, and teacher-student distillation',
      category: SettingsCategory.modelsAndBackend,
    ),
    SettingsSearchEntry(
      title: 'Speed & Throughput Benchmark',
      description:
          'Measure first-token latency, decode tok/s, and memory usage on the active model',
      category: SettingsCategory.modelsAndBackend,
    ),
    SettingsSearchEntry(
      title: 'Memory & Hardware',
      description:
          'Memory limit slider and Dedicated, Balanced, or Background memory profiles',
      category: SettingsCategory.modelsAndBackend,
    ),
    SettingsSearchEntry(
      title: 'Default Context Window',
      description: '4K–128K default token window for local conversations',
      category: SettingsCategory.modelsAndBackend,
    ),
    SettingsSearchEntry(
      title: 'Hugging Face Mirror URL & Access Token',
      description: 'Configure hf-mirror.com and access token for gated models',
      category: SettingsCategory.modelsAndBackend,
    ),
    SettingsSearchEntry(
      title: 'Assistant Presets',
      description: 'Default assistant, Coder, Concise, and Deep Reasoning',
      category: SettingsCategory.assistant,
    ),
    SettingsSearchEntry(
      title: 'Memory Vault & Persona (Persona, About You, Notes)',
      description:
          'Persistent instructions, saved facts, and searchable memory topics',
      category: SettingsCategory.assistant,
    ),
    SettingsSearchEntry(
      title: 'Default Generation Parameters (Temperature, Top-P, Max Tokens)',
      description:
          'Default sampling creativity, output length, and reproducibility seed',
      category: SettingsCategory.modelsAndBackend,
    ),
    SettingsSearchEntry(
      title: 'Voice & Spoken Responses and Autoresume',
      description:
          'Spoken reply mode and session restore policy after reload or restart',
      category: SettingsCategory.assistant,
    ),
    SettingsSearchEntry(
      title: 'Scheduled Check-Ins',
      description:
          'Periodic background check-in interval, quiet hours, and manual run',
      category: SettingsCategory.assistant,
    ),
    SettingsSearchEntry(
      title: 'History & Storage Retention',
      description:
          'Automatic conversation compression, artifact cleanup, retention, and bookmarks',
      category: SettingsCategory.developer,
    ),
    SettingsSearchEntry(
      title: 'MCP Servers, Tool Permissions & Traffic Log',
      description:
          'Import mcp.json, inspect MCP traffic, toggle built-in tools, Python HTTP & filesystem',
      category: SettingsCategory.toolsAndAgents,
    ),
    SettingsSearchEntry(
      title: 'Skills & Repository Installer',
      description:
          'Workspace and global skill index, safety checks, and Git installer',
      category: SettingsCategory.toolsAndAgents,
    ),
    SettingsSearchEntry(
      title: 'Shell & Execution Engine',
      description:
          'Sandboxed mobile shell, Termux commands, desktop shell, and default runtime',
      category: SettingsCategory.toolsAndAgents,
    ),
    SettingsSearchEntry(
      title: 'Web Search & Browser Sandbox',
      description:
          'Search providers, page extraction, browser isolation, and local network blocking',
      category: SettingsCategory.toolsAndAgents,
    ),
    SettingsSearchEntry(
      title: 'Tool Permissions (Approve / Ask / Deny)',
      description:
          'Per-class and per-tool approval rules plus memory and execution limits',
      category: SettingsCategory.toolsAndAgents,
    ),
    SettingsSearchEntry(
      title: 'Agent Loop & Tool Execution',
      description:
          'Max turn steps, tool timeouts, and background task thresholds',
      category: SettingsCategory.toolsAndAgents,
    ),
    SettingsSearchEntry(
      title: 'Embedded Inference & MCP Server (ferrisLM Server)',
      description:
          'Serve OpenAI, Anthropic, Gemini, Ollama & MCP on localhost or LAN with per-key quotas',
      category: SettingsCategory.toolsAndAgents,
    ),
    SettingsSearchEntry(
      title: 'Messaging Channels & Webhooks',
      description:
          'Telegram, Discord, Slack, Matrix, WhatsApp bridges and signed webhooks',
      category: SettingsCategory.toolsAndAgents,
    ),
    SettingsSearchEntry(
      title:
          'Default Session Mode (Standard / Anonymous / Plan / Auto-Approve)',
      description: 'Choose the default safety mode for new conversations',
      category: SettingsCategory.securityAndPrivacy,
    ),
    SettingsSearchEntry(
      title: 'Privacy & Network',
      description:
          'Block local network access and control outbound connection rules',
      category: SettingsCategory.securityAndPrivacy,
    ),
    SettingsSearchEntry(
      title: 'Device & OS Capabilities',
      description: 'Permissions wizard and background execution settings',
      category: SettingsCategory.securityAndPrivacy,
    ),
    SettingsSearchEntry(
      title: 'Turn Profiler, Expert Heatmap & Telemetry',
      description:
          'Live speed overlay, expert routing heatmap, layer latency, and configuration file',
      category: SettingsCategory.developer,
    ),
    SettingsSearchEntry(
      title: 'Export / Import App State, Activity & Alerts & Storage Analyzer',
      description:
          'Back up or restore app state, view recent alerts, run setup wizard, and inspect storage',
      category: SettingsCategory.developer,
    ),
  ];

  /// Dynamically builds the complete live search index from current provider states,
  /// indexing every installed/catalogue model, MCP server, built-in tool, preset, and live value.
  static List<SettingsSearchEntry> buildDynamicCatalog(WidgetRef ref) {
    final settings = ref.watch(settingsProvider);
    final catalogue = ref.watch(modelManagerProvider);
    final agentConfig = ref.watch(agentConfigProvider).config;

    final List<SettingsSearchEntry> dynamicEntries = <SettingsSearchEntry>[
      SettingsSearchEntry(
        title: 'Theme Mode (${settings.themeMode.name})',
        description:
            'Active theme: ${settings.themeMode.name} • System, Light, Dark, Lights Out OLED',
        category: SettingsCategory.appearance,
      ),
      ...catalog.skip(1),
      SettingsSearchEntry(
        title:
            'Live Sampling: Temp ${settings.temperature.toStringAsFixed(2)} • Top-P ${settings.topP.toStringAsFixed(2)} • Max ${settings.maxOutputTokens} tok',
        description:
            'Seed: ${settings.seed?.toString() ?? 'Random'} • Context: ${settings.maxContextLength} tokens',
        category: SettingsCategory.modelsAndBackend,
      ),
      SettingsSearchEntry(
        title:
            'Live Sandbox Budget: ${agentConfig.maxToolMemoryMb} MB RAM • ${agentConfig.maxTraversalEntries} Traversal Entries',
        description:
            'Python suspensions: ${agentConfig.maxPythonSuspensions} • Shell allowlist: ${agentConfig.shellCommandPatterns.length} patterns',
        category: SettingsCategory.securityAndPrivacy,
      ),
      for (final model in catalogue.models)
        SettingsSearchEntry(
          title: 'Model: ${model.name} (${model.id})',
          description:
              '${model.description} • ${model.id.startsWith('cloud:') ? 'Remote API' : 'On-Device'} checkpoint',
          category: SettingsCategory.modelsAndBackend,
        ),
      for (final persona in PresetPersonaInfo.builtInPersonas)
        SettingsSearchEntry(
          title: 'Persona Preset: ${persona.title} (${persona.id})',
          description: persona.subtitle,
          category: SettingsCategory.assistant,
        ),
      for (final presetName in settings.availablePresets.where(
        (String p) => !PresetPersonaInfo.builtInPersonas
            .any((PresetPersonaInfo b) => b.id == p),
      ))
        SettingsSearchEntry(
          title: 'Persona Preset: $presetName',
          description: 'Custom system prompt persona preset ($presetName)',
          category: SettingsCategory.assistant,
        ),
      for (final server in settings.mcpServers.values)
        SettingsSearchEntry(
          title: 'MCP Server: ${server.id}',
          description:
              '${server.transportSummary} (${server.enabled ? 'enabled' : 'disabled'})',
          category: SettingsCategory.toolsAndAgents,
        ),
      for (final tool in settings.enabledTools.entries)
        SettingsSearchEntry(
          title: 'Agent Tool: ${tool.key}',
          description: tool.value ? 'Enabled' : 'Disabled',
          category: SettingsCategory.toolsAndAgents,
        ),
      for (final pattern in agentConfig.shellCommandPatterns)
        SettingsSearchEntry(
          title: 'Allowlisted Shell Pattern: $pattern',
          description: 'Desktop shell command allowlist rule',
          category: SettingsCategory.securityAndPrivacy,
        ),
    ];
    return dynamicEntries;
  }
}
