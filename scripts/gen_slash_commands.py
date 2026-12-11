#!/usr/bin/env python3
"""Generate the Dart slash command and system descriptors table from Rust sources.

Source of truth:
  - crates/flm-agent/src/parsing/commands/mod.rs (define_slash_commands!, ALL_THINKING_MODE_DESCRIPTORS)
  - crates/flm-agent/src/context/budget.rs (ALL_COMPACTION_MODE_DESCRIPTORS)
  - crates/flm-config/src/schema/mod.rs (ALL_SESSION_MODE_DESCRIPTORS)
  - crates/flm-agent/src/names.rs (ALL_BUILTIN_TOOL_DESCRIPTORS, COMPACTION_MODEL_NAME, COMPACTION_TITLE)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gen_worker_protocol import format_dart_source

COMMANDS_RS = Path("crates/flm-agent/src/parsing/commands/mod.rs")
BUDGET_RS = Path("crates/flm-agent/src/context/budget.rs")
CONFIG_SCHEMA_RS = Path("crates/flm-config/src/schema/mod.rs")
NAMES_RS = Path("crates/flm-agent/src/names.rs")
TIERS_RS = Path("crates/flm-config/src/tiers/mod.rs")
TIER_DESCRIPTORS_RS = Path("crates/flm-config/src/tiers/descriptors.rs")
TARGET_DART = Path("app/lib/src/features/composer/models/slash_command_descriptors_generated.dart")
BUILTIN_TOOLS_TARGET_DART = Path(
    "app/lib/src/features/composer/models/builtin_tool_descriptors_generated.dart"
)
MODEL_TIERS_TARGET_DART = Path(
    "app/lib/src/features/composer/models/model_tier_descriptors_generated.dart"
)


def parse_slash_commands(commands_rs: str) -> list[dict[str, str | bool]]:
    """Parse slash command definitions from define_slash_commands! in commands.rs."""
    block_re = re.compile(
        r'([A-Za-z0-9_]+)\s*\{\s*name:\s*"(/[^"]+)",\s*description:\s*"([^"]+)",\s*usage:\s*"([^"]+)",\s*icon:\s*"([^"]+)",\s*category:\s*"([^"]+)",\s*is_destructive:\s*(true|false),',
        re.DOTALL,
    )
    results: list[dict[str, str | bool]] = []
    for match in block_re.finditer(commands_rs):
        results.append({
            "variant": match.group(1),
            "name": match.group(2),
            "description": match.group(3),
            "usage": match.group(4),
            "icon": match.group(5),
            "category": match.group(6),
            "is_destructive": match.group(7) == "true",
        })
    return results


def parse_thinking_modes(commands_rs: str) -> list[dict[str, str | bool]]:
    item_re = re.compile(
        r'ThinkingModeDescriptor\s*\{\s*id:\s*"([^"]+)",\s*title:\s*"([^"]+)",\s*short_label:\s*"([^"]+)",\s*slash_command:\s*"([^"]+)",\s*description:\s*"([^"]+)",\s*is_thinking_enabled:\s*(true|false),?\s*\}',
        re.DOTALL,
    )
    results: list[dict[str, str | bool]] = []
    for match in item_re.finditer(commands_rs):
        results.append({
            "id": match.group(1),
            "title": match.group(2),
            "short_label": match.group(3),
            "slash_command": match.group(4),
            "description": match.group(5),
            "is_thinking_enabled": match.group(6) == "true",
        })
    return results


def parse_compaction_modes(budget_rs: str) -> list[dict[str, str]]:
    item_re = re.compile(
        r'CompactionModeDescriptor\s*\{\s*id:\s*"([^"]+)",\s*title:\s*"([^"]+)",\s*subtitle:\s*"([^"]+)",\s*slash_command:\s*"([^"]+)",\s*description:\s*"([^"]+)",?\s*\}',
        re.DOTALL,
    )
    results: list[dict[str, str]] = []
    for match in item_re.finditer(budget_rs):
        results.append({
            "id": match.group(1),
            "title": match.group(2),
            "subtitle": match.group(3),
            "slash_command": match.group(4),
            "description": match.group(5),
        })
    return results


def parse_session_modes(schema_rs: str) -> list[dict[str, str | bool]]:
    item_re = re.compile(
        r'SessionModeDescriptor\s*\{\s*id:\s*"([^"]+)",\s*title:\s*"([^"]+)",\s*chip_label:\s*"([^"]+)",\s*description:\s*"([^"]+)",\s*is_elevated_risk:\s*(true|false),\s*requires_consent:\s*(true|false),?\s*\}',
        re.DOTALL,
    )
    results: list[dict[str, str | bool]] = []
    for match in item_re.finditer(schema_rs):
        results.append({
            "id": match.group(1),
            "title": match.group(2),
            "chip_label": match.group(3),
            "description": match.group(4),
            "is_elevated_risk": match.group(5) == "true",
            "requires_consent": match.group(6) == "true",
        })
    return results


def parse_builtin_tools(names_rs: str) -> list[dict[str, str | bool]]:
    str_consts = dict(re.findall(r'pub const ([A-Z0-9_]+): &str = "([^"]+)";', names_rs))
    item_re = re.compile(
        r'BuiltinToolDescriptor\s*\{\s*wire_name:\s*([A-Za-z0-9_"]+),\s*display_name:\s*"([^"]+)",\s*description:\s*"([^"]+)",\s*is_recommended:\s*(true|false),?\s*\}',
        re.DOTALL,
    )
    results: list[dict[str, str | bool]] = []
    for match in item_re.finditer(names_rs):
        raw_wire = match.group(1).strip()
        if raw_wire.startswith('"') and raw_wire.endswith('"'):
            wire_name = raw_wire[1:-1]
        else:
            wire_name = str_consts.get(raw_wire, raw_wire)
        results.append({
            "wire_name": wire_name,
            "display_name": match.group(2),
            "description": match.group(3),
            "is_recommended": match.group(4) == "true",
        })
    return results


def parse_compaction_constants(names_rs: str) -> tuple[str, str]:
    str_consts = dict(re.findall(r'pub const ([A-Z0-9_]+): &str = "([^"]+)";', names_rs))
    model_name = str_consts.get("COMPACTION_MODEL_NAME", "compaction")
    title = str_consts.get("COMPACTION_TITLE", "⚡ Context Compacted")
    return model_name, title


def cmd_name_to_kind(name: str) -> str:
    clean = name.strip().lower().lstrip("/")
    if clean == "security-review":
        return "securityReview"
    if clean == "new":
        return "newConv"
    if clean == "user-skill":
        return "userSkill"
    parts = clean.replace("-", "_").split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def render_dart(
    commands: list[dict[str, str | bool]],
    compaction_modes: list[dict[str, str]],
    thinking_modes: list[dict[str, str | bool]],
    session_modes: list[dict[str, str | bool]],
    builtin_tools: list[dict[str, str | bool]],
    compaction_model_name: str,
    compaction_title: str,
) -> str:
    enum_variants = []
    switch_arms = []
    for cmd in commands:
        name = str(cmd["name"])
        clean = name.lstrip("/")
        kind = cmd_name_to_kind(name)
        enum_variants.append(kind)
        switch_arms.append(f"      '{clean}' => SlashCommandKind.{kind},")
    enum_variants.append("userSkill")
    switch_arms.append("      _ => SlashCommandKind.userSkill,")

    enum_body = ",\n  ".join(enum_variants) + ";\n"
    switch_body = "\n".join(switch_arms)

    cmd_entries = []
    for cmd in commands:
        cmd_entries.append(
            f"    CanonicalSlashCommandDescriptor(\n"
            f"      name: '{cmd['name']}',\n"
            f"      description: '{cmd['description']}',\n"
            f"      usage: '{cmd['usage']}',\n"
            f"      icon: '{cmd['icon']}',\n"
            f"      category: '{cmd['category']}',\n"
            f"      isDestructive: {'true' if cmd['is_destructive'] else 'false'},\n"
            f"    ),"
        )
    cmd_rows = "\n".join(cmd_entries)

    compaction_entries = []
    for mode in compaction_modes:
        compaction_entries.append(
            f"    CanonicalCompactionModeDescriptor(\n"
            f"      id: '{mode['id']}',\n"
            f"      title: '{mode['title']}',\n"
            f"      subtitle: '{mode['subtitle']}',\n"
            f"      slashCommand: '{mode['slash_command']}',\n"
            f"      description: '{mode['description']}',\n"
            f"    ),"
        )
    compaction_rows = "\n".join(compaction_entries)

    thinking_entries = []
    for mode in thinking_modes:
        thinking_entries.append(
            f"    CanonicalThinkingModeDescriptor(\n"
            f"      id: '{mode['id']}',\n"
            f"      title: '{mode['title']}',\n"
            f"      shortLabel: '{mode['short_label']}',\n"
            f"      slashCommand: '{mode['slash_command']}',\n"
            f"      description: '{mode['description']}',\n"
            f"      isThinkingEnabled: {'true' if mode['is_thinking_enabled'] else 'false'},\n"
            f"    ),"
        )
    thinking_rows = "\n".join(thinking_entries)

    session_entries = []
    for mode in session_modes:
        session_entries.append(
            f"    CanonicalSessionModeDescriptor(\n"
            f"      id: '{mode['id']}',\n"
            f"      title: '{mode['title']}',\n"
            f"      chipLabel: '{mode['chip_label']}',\n"
            f"      description: '{mode['description']}',\n"
            f"      isElevatedRisk: {'true' if mode['is_elevated_risk'] else 'false'},\n"
            f"      requiresConsent: {'true' if mode['requires_consent'] else 'false'},\n"
            f"    ),"
        )
    session_rows = "\n".join(session_entries)

    tool_entries = []
    for tool in builtin_tools:
        tool_entries.append(
            f"    CanonicalBuiltinToolDescriptor(\n"
            f"      wireName: '{tool['wire_name']}',\n"
            f"      displayName: '{tool['display_name']}',\n"
            f"      description: '{tool['description']}',\n"
            f"      isRecommended: {'true' if tool['is_recommended'] else 'false'},\n"
            f"    ),"
        )
    tool_rows = "\n".join(tool_entries)

    raw_dart = f"""// GENERATED CODE - DO NOT MODIFY BY HAND.
// Source of truth:
//   - crates/flm-agent/src/parsing/commands/mod.rs (define_slash_commands!, ALL_THINKING_MODE_DESCRIPTORS)
//   - crates/flm-agent/src/context/budget.rs (ALL_COMPACTION_MODE_DESCRIPTORS)
//   - crates/flm-config/src/schema/mod.rs (ALL_SESSION_MODE_DESCRIPTORS)
//   - crates/flm-agent/src/names.rs (ALL_BUILTIN_TOOL_DESCRIPTORS)
// Regenerate with: python3 scripts/gen_slash_commands.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';

export 'builtin_tool_descriptors_generated.dart';

/// Strongly-typed canonical slash command descriptor mirrored from Rust SSOT.
@immutable
class CanonicalSlashCommandDescriptor {{
  final String name;
  final String description;
  final String usage;
  final String icon;
  final String category;
  final bool isDestructive;

  const CanonicalSlashCommandDescriptor({{
    required this.name,
    required this.description,
    required this.usage,
    required this.icon,
    required this.category,
    required this.isDestructive,
  }});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalSlashCommandDescriptor &&
          other.name == name &&
          other.description == description &&
          other.usage == usage &&
          other.icon == icon &&
          other.category == category &&
          other.isDestructive == isDestructive);

  @override
  int get hashCode => Object.hash(
        name,
        description,
        usage,
        icon,
        category,
        isDestructive,
      );
}}

/// Canonical enum of all slash command kinds generated from Rust SSOT.
enum SlashCommandKind {{
  {enum_body}

  /// Resolves [cmd] (e.g. `\"/advisor\"` or `\"advisor\"`) to its corresponding [SlashCommandKind].
  static SlashCommandKind fromCommand(String cmd) {{
    final clean = cmd.trim().toLowerCase().replaceAll(RegExp(r'^/+'), '');
    return switch (clean) {{
{switch_body}
    }};
  }}
}}

/// Canonical table of slash commands generated from Rust backend SSOT.
abstract final class GeneratedSlashCommands {{
  static const List<CanonicalSlashCommandDescriptor> all =
      <CanonicalSlashCommandDescriptor>[
{cmd_rows}
  ];

  /// Resolves [name] (e.g. `\"/help\"` or `\"help\"`) to its canonical descriptor.
  static CanonicalSlashCommandDescriptor? tryResolve(String name) {{
    final normalized =
        name.trim().toLowerCase().replaceAll(RegExp(r'^/+'), '');
    for (final cmd in all) {{
      final clean = cmd.name.replaceAll(RegExp(r'^/+'), '');
      if (clean == normalized) {{
        return cmd;
      }}
    }}
    return null;
  }}
}}

/// Strongly-typed canonical compaction mode descriptor mirrored from Rust SSOT.
@immutable
class CanonicalCompactionModeDescriptor {{
  final String id;
  final String title;
  final String subtitle;
  final String slashCommand;
  final String description;

  const CanonicalCompactionModeDescriptor({{
    required this.id,
    required this.title,
    required this.subtitle,
    required this.slashCommand,
    required this.description,
  }});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalCompactionModeDescriptor &&
          other.id == id &&
          other.title == title &&
          other.subtitle == subtitle &&
          other.slashCommand == slashCommand &&
          other.description == description);

  @override
  int get hashCode => Object.hash(
        id,
        title,
        subtitle,
        slashCommand,
        description,
      );
}}

/// Canonical table of compaction modes generated from Rust backend SSOT.
abstract final class GeneratedCompactionModes {{
  /// Model identifier assigned to synthesized context compaction summary records.
  static const String kCompactionModelName = '{compaction_model_name}';

  /// Title prefix displayed for compacted summary messages.
  static const String kContextCompactedTitle = '{compaction_title}';

  static const List<CanonicalCompactionModeDescriptor> all =
      <CanonicalCompactionModeDescriptor>[
{compaction_rows}
  ];

  /// Resolves [idOrCommand] to its canonical compaction mode descriptor.
  static CanonicalCompactionModeDescriptor? tryResolve(String idOrCommand) {{
    final normalized = idOrCommand.trim().toLowerCase();
    for (final entry in all) {{
      if (entry.id.toLowerCase() == normalized ||
          entry.slashCommand.toLowerCase() == normalized) {{
        return entry;
      }}
    }}
    return null;
  }}
}}

/// Strongly-typed canonical thinking mode descriptor mirrored from Rust SSOT.
@immutable
class CanonicalThinkingModeDescriptor {{
  final String id;
  final String title;
  final String shortLabel;
  final String slashCommand;
  final String description;
  final bool isThinkingEnabled;

  const CanonicalThinkingModeDescriptor({{
    required this.id,
    required this.title,
    required this.shortLabel,
    required this.slashCommand,
    required this.description,
    required this.isThinkingEnabled,
  }});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalThinkingModeDescriptor &&
          other.id == id &&
          other.title == title &&
          other.shortLabel == shortLabel &&
          other.slashCommand == slashCommand &&
          other.description == description &&
          other.isThinkingEnabled == isThinkingEnabled);

  @override
  int get hashCode => Object.hash(
        id,
        title,
        shortLabel,
        slashCommand,
        description,
        isThinkingEnabled,
      );
}}

/// Canonical table of reasoning thinking modes generated from Rust backend SSOT.
abstract final class GeneratedThinkingModes {{
  static const List<CanonicalThinkingModeDescriptor> all =
      <CanonicalThinkingModeDescriptor>[
{thinking_rows}
  ];

  /// Resolves [idOrCommand] to its canonical thinking mode descriptor.
  static CanonicalThinkingModeDescriptor? tryResolve(String idOrCommand) {{
    final normalized = idOrCommand.trim().toLowerCase();
    for (final entry in all) {{
      if (entry.id.toLowerCase() == normalized ||
          entry.slashCommand.toLowerCase() == normalized) {{
        return entry;
      }}
    }}
    return null;
  }}
}}

/// Strongly-typed canonical session mode descriptor mirrored from Rust SSOT.
@immutable
class CanonicalSessionModeDescriptor {{
  final String id;
  final String title;
  final String chipLabel;
  final String description;
  final bool isElevatedRisk;
  final bool requiresConsent;

  const CanonicalSessionModeDescriptor({{
    required this.id,
    required this.title,
    required this.chipLabel,
    required this.description,
    required this.isElevatedRisk,
    required this.requiresConsent,
  }});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalSessionModeDescriptor &&
          other.id == id &&
          other.title == title &&
          other.chipLabel == chipLabel &&
          other.description == description &&
          other.isElevatedRisk == isElevatedRisk &&
          other.requiresConsent == requiresConsent);

  @override
  int get hashCode => Object.hash(
        id,
        title,
        chipLabel,
        description,
        isElevatedRisk,
        requiresConsent,
      );
}}

/// Canonical table of session execution modes generated from Rust backend SSOT.
abstract final class GeneratedSessionModes {{
  static const List<CanonicalSessionModeDescriptor> all =
      <CanonicalSessionModeDescriptor>[
{session_rows}
  ];

  /// Resolves [idOrName] to its canonical session mode descriptor.
  static CanonicalSessionModeDescriptor? tryResolve(String idOrName) {{
    final normalized = idOrName.trim().toLowerCase();
    for (final entry in all) {{
      if (entry.id.toLowerCase() == normalized ||
          entry.title.toLowerCase() == normalized ||
          entry.chipLabel.toLowerCase() == normalized) {{
        return entry;
      }}
    }}
    return null;
  }}
}}
"""
    return format_dart_source(raw_dart)


def render_builtin_tools_dart(builtin_tools: list[dict[str, str | bool]]) -> str:
    tool_entries = []
    for tool in builtin_tools:
        tool_entries.append(
            f"    CanonicalBuiltinToolDescriptor(\n"
            f"      wireName: '{tool['wire_name']}',\n"
            f"      displayName: '{tool['display_name']}',\n"
            f"      description: '{tool['description']}',\n"
            f"      isRecommended: {'true' if tool['is_recommended'] else 'false'},\n"
            f"    ),"
        )
    tool_rows = "\n".join(tool_entries)

    raw_dart = f"""// GENERATED CODE - DO NOT MODIFY BY HAND.
// Source of truth:
//   - crates/flm-agent/src/names.rs (ALL_BUILTIN_TOOL_DESCRIPTORS)
// Regenerate with: python3 scripts/gen_slash_commands.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';

/// Strongly-typed canonical built-in tool descriptor mirrored from Rust SSOT.
@immutable
class CanonicalBuiltinToolDescriptor {{
  final String wireName;
  final String displayName;
  final String description;
  final bool isRecommended;

  const CanonicalBuiltinToolDescriptor({{
    required this.wireName,
    required this.displayName,
    required this.description,
    required this.isRecommended,
  }});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalBuiltinToolDescriptor &&
          other.wireName == wireName &&
          other.displayName == displayName &&
          other.description == description &&
          other.isRecommended == isRecommended);

  @override
  int get hashCode => Object.hash(
        wireName,
        displayName,
        description,
        isRecommended,
      );
}}

/// Canonical table of built-in agent tools generated from Rust backend SSOT.
abstract final class GeneratedBuiltinTools {{
  static const List<CanonicalBuiltinToolDescriptor> all =
      <CanonicalBuiltinToolDescriptor>[
{tool_rows}
  ];

  /// Returns only the tools recommended by default for new agents.
  static List<CanonicalBuiltinToolDescriptor> get recommended =>
      all.where((t) => t.isRecommended).toList();

  /// Resolves [wireName] to its canonical built-in tool descriptor.
  static CanonicalBuiltinToolDescriptor? tryResolve(String wireName) {{
    final normalized = wireName.trim().toLowerCase();
    for (final entry in all) {{
      if (entry.wireName.toLowerCase() == normalized) {{
        return entry;
      }}
    }}
    return null;
  }}
}}
"""
    return format_dart_source(raw_dart)


def render_from_repo(root: Path) -> str:
    """Render the Dart slash command source for the repository rooted at [root]."""
    commands_rs = (root / COMMANDS_RS).read_text(encoding="utf-8")
    budget_rs = (root / BUDGET_RS).read_text(encoding="utf-8")
    schema_rs = (root / CONFIG_SCHEMA_RS).read_text(encoding="utf-8")
    names_rs = (root / NAMES_RS).read_text(encoding="utf-8")

    commands = parse_slash_commands(commands_rs)
    compaction_modes = parse_compaction_modes(budget_rs)
    thinking_modes = parse_thinking_modes(commands_rs)
    session_modes = parse_session_modes(schema_rs)
    builtin_tools = parse_builtin_tools(names_rs)
    model_name, title = parse_compaction_constants(names_rs)

    return render_dart(
        commands,
        compaction_modes,
        thinking_modes,
        session_modes,
        builtin_tools,
        model_name,
        title,
    )


def parse_model_tiers(
    tiers_rs: str,
    tier_descriptors_rs: str,
) -> list[dict[str, str | bool]]:
    str_consts = dict(re.findall(r'pub const ([A-Z0-9_]+): &str = "([^"]+)";', tiers_rs))
    item_re = re.compile(
        r'ModelTierDescriptor\s*\{\s*'
        r'id:\s*([A-Za-z0-9_"]+),\s*'
        r'short_label:\s*"([^"]+)",\s*'
        r'label:\s*"([^"]+)",\s*'
        r'range_label:\s*"([^"]+)",\s*'
        r'role_title:\s*"([^"]+)",\s*'
        r'best_for:\s*"([^"]+)",\s*'
        r'triage_guardrail:\s*"([^"]*)",\s*'
        r'is_cloud:\s*(true|false),?\s*\}',
        re.DOTALL,
    )
    results: list[dict[str, str | bool]] = []
    for match in item_re.finditer(tier_descriptors_rs):
        raw_id = match.group(1).strip()
        tier_id = (
            raw_id[1:-1]
            if raw_id.startswith('"') and raw_id.endswith('"')
            else str_consts[raw_id]
        )
        results.append({
            "id": tier_id,
            "short_label": match.group(2),
            "label": match.group(3),
            "range_label": match.group(4),
            "role_title": match.group(5),
            "best_for": match.group(6),
            "triage_guardrail": match.group(7),
            "is_cloud": match.group(8) == "true",
        })
    if len(results) != 7:
        raise ValueError(
            f"Expected 7 ModelTierDescriptor entries in {TIER_DESCRIPTORS_RS}, found {len(results)}"
        )
    return results


def render_model_tiers_dart(tiers: list[dict[str, str | bool]]) -> str:
    rows = "\n".join(
        f"    CanonicalModelTierDescriptor(\n"
        f"      id: '{t['id']}',\n"
        f"      shortLabel: '{t['short_label']}',\n"
        f"      label: '{t['label']}',\n"
        f"      rangeLabel: '{t['range_label']}',\n"
        f"      roleTitle: '{t['role_title']}',\n"
        f"      bestFor: '{t['best_for']}',\n"
        f"      isCloud: {'true' if t['is_cloud'] else 'false'},\n"
        f"    ),"
        for t in tiers
    )
    raw_dart = f"""// GENERATED CODE - DO NOT MODIFY BY HAND.
// Source of truth:
//   - crates/flm-config/src/tiers/descriptors.rs (ALL_MODEL_TIER_DESCRIPTORS)
// Regenerate with: python3 scripts/gen_slash_commands.py
// Checked in CI by: python3 scripts/check_generated.py
import 'package:flutter/foundation.dart';

/// Canonical model tier capability and selection descriptor mirrored from Rust SSOT.
///
/// Shared directly with the pre-agent auto-routing triage prompt and CLI `flm models`.
@immutable
class CanonicalModelTierDescriptor {{
  final String id;
  final String shortLabel;
  final String label;
  final String rangeLabel;
  final String roleTitle;
  final String bestFor;
  final bool isCloud;

  const CanonicalModelTierDescriptor({{
    required this.id,
    required this.shortLabel,
    required this.label,
    required this.rangeLabel,
    required this.roleTitle,
    required this.bestFor,
    required this.isCloud,
  }});

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      (other is CanonicalModelTierDescriptor &&
          other.id == id &&
          other.shortLabel == shortLabel &&
          other.label == label &&
          other.rangeLabel == rangeLabel &&
          other.roleTitle == roleTitle &&
          other.bestFor == bestFor &&
          other.isCloud == isCloud);

  @override
  int get hashCode => Object.hash(
        id,
        shortLabel,
        label,
        rangeLabel,
        roleTitle,
        bestFor,
        isCloud,
      );
}}

/// Canonical table of model routing tiers generated from Rust backend SSOT.
abstract final class GeneratedModelTiers {{
  static const List<CanonicalModelTierDescriptor> all =
      <CanonicalModelTierDescriptor>[
{rows}
  ];

  /// Resolves [id] (`tiny`, `small`, `medium`, `large`, `xlarge`, `small_cloud`, `large_cloud`)
  /// to its canonical descriptor.
  static CanonicalModelTierDescriptor resolve(String id) {{
    final String normalized = id.trim().toLowerCase();
    for (final CanonicalModelTierDescriptor entry in all) {{
      if (entry.id == normalized) {{
        return entry;
      }}
    }}
    throw ArgumentError.value(id, 'id', 'Unknown model tier id');
  }}
}}
"""
    return format_dart_source(raw_dart)


def render_model_tiers_from_repo(root: Path) -> str:
    """Render the Dart model tier descriptors source for the repository rooted at [root]."""
    tiers_rs = (root / TIERS_RS).read_text(encoding="utf-8")
    tier_descriptors_rs = (root / TIER_DESCRIPTORS_RS).read_text(encoding="utf-8")
    return render_model_tiers_dart(parse_model_tiers(tiers_rs, tier_descriptors_rs))


def render_builtin_tools_from_repo(root: Path) -> str:
    """Render the Dart built-in tools descriptor source for the repository rooted at [root]."""
    names_rs = (root / NAMES_RS).read_text(encoding="utf-8")
    builtin_tools = parse_builtin_tools(names_rs)
    return render_builtin_tools_dart(builtin_tools)


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    generated = render_from_repo(root)
    (root / TARGET_DART).write_text(generated, encoding="utf-8")
    print(f"Generated {TARGET_DART} ({len(generated.splitlines())} lines)")
    tools_generated = render_builtin_tools_from_repo(root)
    (root / BUILTIN_TOOLS_TARGET_DART).write_text(tools_generated, encoding="utf-8")
    print(f"Generated {BUILTIN_TOOLS_TARGET_DART} ({len(tools_generated.splitlines())} lines)")
    tiers_generated = render_model_tiers_from_repo(root)
    (root / MODEL_TIERS_TARGET_DART).write_text(tiers_generated, encoding="utf-8")
    print(f"Generated {MODEL_TIERS_TARGET_DART} ({len(tiers_generated.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
