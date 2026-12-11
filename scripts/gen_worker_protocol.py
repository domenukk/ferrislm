#!/usr/bin/env python3
"""Generate strongly-typed Dart worker protocol classes from crates/flm-web/src/protocol.rs (L67.6.1, L67.6.5)."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _repo_files import resolve_dart_binary  # noqa: E402
import gen_worker_protocol_markdown as markdown_fragments  # noqa: E402


def format_dart_source(source: str) -> str:
    """Run `dart format` over generated source so it satisfies the CI format gate."""
    dart_bin = resolve_dart_binary()
    if not dart_bin:
        return source
    app_dir = Path(__file__).resolve().parent.parent / "app"
    try:
        result = subprocess.run(
            [
                dart_bin,
                "format",
                "--output=show",
                "--summary=none",
                "--stdin-name=lib/generated.dart",
            ],
            cwd=app_dir if app_dir.is_dir() else None,
            input=source,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(f"dart format failed on generated source:\n{result.stderr}")
        return result.stdout.replace("\r\n", "\n")
    except FileNotFoundError:
        return source


EXPECTED_REQUEST_VARIANTS: tuple[tuple[str, str], ...] = (
    ("Initialize", "initialize"),
    ("Generate", "generate"),
    ("Abort", "abort"),
    ("Probe", "probe"),
    ("DownloadHfModel", "download_hf_model"),
    ("ListCachedOpfsModels", "list_cached_opfs_models"),
    ("DeleteOpfsModel", "delete_opfs_model"),
    *markdown_fragments.REQUEST_VARIANTS,
    ("ConfigSnapshot", "config_snapshot"),
    ("ConfigApplyKeyValues", "config_apply_key_values"),
    ("BenchKvCache", "bench_kv_cache"),
)

EXPECTED_RESPONSE_VARIANTS: tuple[tuple[str, str], ...] = (
    ("InitResult", "init_result"),
    ("TokenChunk", "token_chunk"),
    ("ToolCalls", "tool_calls"),
    ("Finish", "finish"),
    ("Error", "error"),
    ("ProbeResult", "probe_result"),
    ("DownloadProgress", "download_progress"),
    ("CachedModelsList", "cached_models_list"),
    ("ModelDeleted", "model_deleted"),
    *markdown_fragments.RESPONSE_VARIANTS,
    ("ConfigSnapshotReady", "config_snapshot_ready"),
    ("KvCacheBenchReport", "kv_cache_bench_report"),
)


def pascal_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def extract_enum_variants(rust_source: str, enum_name: str) -> list[tuple[str, str]]:
    pattern = re.compile(
        rf"#\[serde\(tag\s*=\s*\"type\",\s*rename_all\s*=\s*\"snake_case\"\)\]\s*pub\s+enum\s+{enum_name}\s*\{{(.*?)\n\}}",
        re.DOTALL,
    )
    match = pattern.search(rust_source)
    if not match:
        raise RuntimeError(f"Could not find {enum_name} in protocol.rs")
    body = match.group(1)
    variants: list[tuple[str, str]] = []
    depth = 0
    for raw_line in body.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        if depth == 0:
            m = re.match(r"^([A-Z][A-Za-z0-9_]*)\b", line)
            if m:
                pascal = m.group(1)
                variants.append((pascal, pascal_to_snake(pascal)))
        depth += line.count("{") + line.count("(")
        depth -= line.count("}") + line.count(")")
    return variants


GENERATED_DIR = "app/lib/src/core/services/worker_protocol_generated"
BARREL_FILE = "app/lib/src/core/services/worker_protocol_generated.dart"


def _module_header(description: str, tags_doc: str, imports: list[str]) -> str:
    """Common header for one generated module."""
    import_lines = "\n".join(f"import '{imp}';" for imp in imports)
    return (
        "// GENERATED CODE - DO NOT MODIFY BY HAND.\n"
        f"// {description}\n"
        "// Source of truth: crates/flm-web/src/protocol.rs\n"
        "// Regenerate with: python3 scripts/gen_worker_protocol.py\n"
        "// Checked in CI by: python3 scripts/check_generated.py\n"
        f"{tags_doc}"
        f"{import_lines}\n"
    )


def render_dart_sources(
    request_variants: list[tuple[str, str]],
    response_variants: list[tuple[str, str]],
) -> dict[str, str]:
    if tuple(request_variants) != EXPECTED_REQUEST_VARIANTS:
        raise RuntimeError(
            f"WorkerRequest variants in protocol.rs {request_variants} do not match expected {EXPECTED_REQUEST_VARIANTS}"
        )
    if tuple(response_variants) != EXPECTED_RESPONSE_VARIANTS:
        raise RuntimeError(
            f"WorkerResponse variants in protocol.rs {response_variants} do not match expected {EXPECTED_RESPONSE_VARIANTS}"
        )

    req_tags_doc = ", ".join(f'`"{wire}"`' for _, wire in request_variants)
    resp_tags_doc = ", ".join(f'`"{wire}"`' for _, wire in response_variants)

    tags_doc = f"// WorkerRequest tags: {req_tags_doc}\n// WorkerResponse tags: {resp_tags_doc}\n"
    wire = _module_header("Wire discriminators and strict field readers.", tags_doc, []) + f"""
const String kWorkerProtocolTypeKey = 'type';
const String kWorkerProtocolTopKKey = 'top_k';
const String kWorkerProtocolSeedKey = 'seed';
const String kWorkerProtocolSessionIdKey = 'session_id';
const String kWorkerProtocolEnableThinkingKey = 'enable_thinking';
const String kWorkerProtocolReasoningBudgetKey = 'reasoning_budget';
const String kWorkerProtocolClientHandlesToolCallsKey = 'client_handles_tool_calls';
const String kWorkerProtocolTypeToolCalls = 'tool_calls';
/// Reads a required integer field of [variant], throwing [FormatException] when absent or non-numeric.
int requireWorkerInt(Map<String, dynamic> map, String key, String variant) {{
  final Object? value = map[key];
  if (value is num) return value.toInt();
  throw FormatException('$variant is missing numeric field "$key": $map');
}}
/// Reads a required floating-point field of [variant], throwing [FormatException] when absent or non-numeric.
double requireWorkerDouble(Map<String, dynamic> map, String key, String variant) {{
  final Object? value = map[key];
  if (value is num) return value.toDouble();
  throw FormatException('$variant is missing numeric field "$key": $map');
}}
/// Reads a required string field of [variant], throwing [FormatException] when absent or not a string.
String requireWorkerString(Map<String, dynamic> map, String key, String variant) {{
  final Object? value = map[key];
  if (value is String) return value;
  throw FormatException('$variant is missing string field "$key": $map');
}}
/// Reads a required boolean field of [variant], throwing [FormatException] when absent or not a bool.
bool requireWorkerBool(Map<String, dynamic> map, String key, String variant) {{
  final Object? value = map[key];
  if (value is bool) return value;
  throw FormatException('$variant is missing boolean field "$key": $map');
}}
/// Reads a required list field of [variant], throwing [FormatException] when absent or not a list.
List<Object?> requireWorkerList(Map<String, dynamic> map, String key, String variant) {{
  final Object? value = map[key];
  if (value is List) return value;
  throw FormatException('$variant is missing list field "$key": $map');
}}
/// Reads a required object field of [variant], throwing [FormatException] when absent or not a map.
Map<String, dynamic> requireWorkerMap(Map<String, dynamic> map, String key, String variant) {{
  final Object? value = map[key];
  if (value is Map) return Map<String, dynamic>.from(value);
  throw FormatException('$variant is missing object field "$key": $map');
}}
{markdown_fragments.WIRE_HELPERS}/// Canonical `snake_case` wire discriminator tags for `WorkerRequest`.
enum WorkerRequestWireType {{
  initialize('initialize'),
  generate('generate'),
  abort('abort'),
  probe('probe'),
  downloadHfModel('download_hf_model'),
  listCachedOpfsModels('list_cached_opfs_models'),
  deleteOpfsModel('delete_opfs_model'),
{markdown_fragments.REQUEST_WIRE_ENTRIES}
  const WorkerRequestWireType(this.wireName);
  final String wireName;
  /// Parses a strict `snake_case` wire tag, throwing [FormatException] on legacy PascalCase or unknown tags.
  static WorkerRequestWireType fromWireName(String raw) {{
    for (final WorkerRequestWireType candidate in WorkerRequestWireType.values) {{
      if (candidate.wireName == raw) {{
        return candidate;
      }}
    }}
    throw FormatException(
      'Unsupported or non-snake_case WorkerRequest discriminator "$raw"',
    );
  }}
}}
/// Canonical `snake_case` wire discriminator tags for `WorkerResponse`.
enum WorkerResponseWireType {{
  initResult('init_result'),
  tokenChunk('token_chunk'),
  toolCalls(kWorkerProtocolTypeToolCalls),
  finish('finish'),
  error('error'),
  probeResult('probe_result'),
  downloadProgress('download_progress'),
  cachedModelsList('cached_models_list'),
  modelDeleted('model_deleted'),
{markdown_fragments.RESPONSE_WIRE_ENTRIES}
  const WorkerResponseWireType(this.wireName);
  final String wireName;
  /// Parses a strict `snake_case` wire tag, throwing [FormatException] on legacy PascalCase or unknown tags.
  static WorkerResponseWireType fromWireName(String raw) {{
    for (final WorkerResponseWireType candidate in WorkerResponseWireType.values) {{
      if (candidate.wireName == raw) {{
        return candidate;
      }}
    }}
    throw FormatException(
      'Unsupported or non-snake_case WorkerResponse discriminator "$raw"',
    );
  }}
}}
/// Message author role matching `flm_agent::Role` (`System`, `User`, `Assistant`, `Tool`).
enum WorkerChatRole {{
  system('System'),
  user('User'),
  assistant('Assistant'),
  tool('Tool');
  const WorkerChatRole(this.wireName);
  final String wireName;
  static WorkerChatRole fromWireName(String raw) {{
    final String normalized = raw.trim().toLowerCase();
    return switch (normalized) {{
      'system' => WorkerChatRole.system,
      'user' => WorkerChatRole.user,
      'assistant' => WorkerChatRole.assistant,
      'tool' => WorkerChatRole.tool,
      _ => throw FormatException('Unknown WorkerChatRole "$raw"'),
    }};
  }}
}}
"""
    payloads = _module_header("Chat, download-progress, OPFS and capability payloads.", "", ["package:flutter/foundation.dart", "wire.dart"]) + f"""
/// Single content segment inside a [WorkerChatMessage] matching `flm_agent::ContentPart`.
@immutable sealed class WorkerContentPart {{
  const WorkerContentPart();
  const factory WorkerContentPart.text(String text) = WorkerContentPartText;
  const factory WorkerContentPart.reasoning(String text) =
      WorkerContentPartReasoning;
  Map<String, dynamic> toJson();
  /// Parses the externally tagged `flm_agent::ContentPart` shape (`{{"Text": ..}}` / `{{"Reasoning": ..}}`).
  factory WorkerContentPart.fromJson(Object? raw) {{
    if (raw is Map) {{
      final Map<String, dynamic> map = Map<String, dynamic>.from(raw);
      if (map.containsKey('Text')) {{
        return WorkerContentPart.text(requireWorkerString(map, 'Text', 'ContentPart::Text'));
      }}
      if (map.containsKey('Reasoning')) {{
        return WorkerContentPart.reasoning(requireWorkerString(map, 'Reasoning', 'ContentPart::Reasoning'));
      }}
    }}
    throw FormatException('Invalid WorkerContentPart payload: $raw');
  }}
}}
@immutable final class WorkerContentPartText extends WorkerContentPart {{
  final String text;
  const WorkerContentPartText(this.text);
  @override Map<String, dynamic> toJson() => <String, dynamic>{{'Text': text}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerContentPartText && other.text == text);
  @override int get hashCode => text.hashCode;
}}
@immutable final class WorkerContentPartReasoning extends WorkerContentPart {{
  final String text;
  const WorkerContentPartReasoning(this.text);
  @override Map<String, dynamic> toJson() => <String, dynamic>{{'Reasoning': text}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerContentPartReasoning && other.text == text);
  @override int get hashCode => text.hashCode;
}}
/// Metadata attached to a [WorkerChatMessage] matching `flm_agent::MessageMeta`.
@immutable class WorkerMessageMeta {{
  final int? tokenCount;
  final String? model;
  final int? createdAt;
  final String? stats;
  final String? parent;
  const WorkerMessageMeta({{this.tokenCount, this.model, this.createdAt, this.stats, this.parent,}});
  Map<String, dynamic> toJson() => <String, dynamic>{{
        'token_count': tokenCount,
        'model': model,
        'created_at': createdAt,
        'stats': stats,
        'parent': parent,
      }};
  /// Parses `flm_agent::MessageMeta`; every field is `Option` in Rust and stays nullable here.
  factory WorkerMessageMeta.fromJson(Map<String, dynamic> json) {{
    return WorkerMessageMeta(
      tokenCount: (json['token_count'] as num?)?.toInt(),
      model: json['model'] as String?,
      createdAt: (json['created_at'] as num?)?.toInt(),
      stats: json['stats'] as String?,
      parent: json['parent'] as String?,
    );
  }}
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerMessageMeta && other.tokenCount == tokenCount && other.model == model && other.createdAt == createdAt && other.stats == stats && other.parent == parent);
  @override int get hashCode => Object.hash(tokenCount, model, createdAt, stats, parent);
}}
/// Structured conversation message matching `flm_agent::Message`.
@immutable class WorkerChatMessage {{
  final String id;
  final WorkerChatRole role;
  final List<WorkerContentPart> content;
  final WorkerMessageMeta meta;
  const WorkerChatMessage({{required this.id, required this.role, required this.content, this.meta = const WorkerMessageMeta(),}});
  factory WorkerChatMessage.text({{
    required String id,
    required WorkerChatRole role,
    required String text,
    WorkerMessageMeta meta = const WorkerMessageMeta(),
  }}) {{
    return WorkerChatMessage(
      id: id,
      role: role,
      content: <WorkerContentPart>[WorkerContentPart.text(text)],
      meta: meta,
    );
  }}
  Map<String, dynamic> toJson() => <String, dynamic>{{
        'id': id,
        'role': role.wireName,
        'content': content.map((WorkerContentPart p) => p.toJson()).toList(),
        'meta': meta.toJson(),
      }};
  factory WorkerChatMessage.fromJson(Map<String, dynamic> json) {{
    const String variant = 'Message';
    final String id = requireWorkerString(json, 'id', variant);
    final WorkerChatRole role = WorkerChatRole.fromWireName(requireWorkerString(json, 'role', variant));
    final Object? rawContent = json['content'];
    if (rawContent is! List) {{
      throw FormatException('$variant is missing list field "content": $json');
    }}
    final List<WorkerContentPart> parts = rawContent
        .map((Object? item) => WorkerContentPart.fromJson(item))
        .toList(growable: false);
    final Object? rawMeta = json['meta'];
    if (rawMeta is! Map) {{
      throw FormatException('$variant is missing object field "meta": $json');
    }}
    return WorkerChatMessage(
      id: id,
      role: role,
      content: parts,
      meta: WorkerMessageMeta.fromJson(Map<String, dynamic>.from(rawMeta)),
    );
  }}
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerChatMessage && other.id == id && other.role == role && listEquals(other.content, content) && other.meta == meta);
  @override int get hashCode => Object.hash(id, role, Object.hashAll(content), meta);
}}
/// Structured tool call item matching `flm_web::WorkerToolCallItem`.
@immutable class WorkerToolCallItem {{
  final String id;
  final String name;
  final String argumentsJson;
  const WorkerToolCallItem({{required this.id, required this.name, required this.argumentsJson,}});
  Map<String, dynamic> toJson() => <String, dynamic>{{'id': id, 'name': name, 'arguments_json': argumentsJson,}};
  factory WorkerToolCallItem.fromJson(Object? raw) {{
    if (raw is Map) {{
      const String variant = 'WorkerToolCallItem';
      final Map<String, dynamic> map = Map<String, dynamic>.from(raw);
      return WorkerToolCallItem(
        id: requireWorkerString(map, 'id', variant),
        name: requireWorkerString(map, 'name', variant),
        argumentsJson: requireWorkerString(map, 'arguments_json', variant),
      );
    }}
    throw FormatException('Invalid WorkerToolCallItem payload: $raw');
  }}
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerToolCallItem && other.id == id && other.name == name && other.argumentsJson == argumentsJson);
  @override int get hashCode => Object.hash(id, name, argumentsJson);
}}
/// Summary of a verified HuggingFace model cached in browser OPFS (`flm_web::OpfsCachedModelEntry`).
@immutable class WorkerOpfsCachedModelEntry {{
  final String repoId;
  final int totalBytes;
  final int verifiedFiles;
  const WorkerOpfsCachedModelEntry({{required this.repoId, required this.totalBytes, required this.verifiedFiles,}});
  Map<String, dynamic> toJson() => <String, dynamic>{{
        'repo_id': repoId,
        'total_bytes': totalBytes,
        'verified_files': verifiedFiles,
      }};
  factory WorkerOpfsCachedModelEntry.fromJson(Object? raw) {{
    if (raw is Map) {{
      const String variant = 'OpfsCachedModelEntry';
      final Map<String, dynamic> map = Map<String, dynamic>.from(raw);
      return WorkerOpfsCachedModelEntry(
        repoId: requireWorkerString(map, 'repo_id', variant).trim(),
        totalBytes: requireWorkerInt(map, 'total_bytes', variant),
        verifiedFiles: requireWorkerInt(map, 'verified_files', variant),
      );
    }}
    throw FormatException('Invalid WorkerOpfsCachedModelEntry payload: $raw');
  }}
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerOpfsCachedModelEntry && other.repoId == repoId && other.totalBytes == totalBytes && other.verifiedFiles == verifiedFiles);
  @override int get hashCode => Object.hash(repoId, totalBytes, verifiedFiles);
}}
/// Granular download progress payload matching `flm_web::DownloadProgress`.
@immutable sealed class WorkerDownloadProgressPayload {{
  const WorkerDownloadProgressPayload();
  const factory WorkerDownloadProgressPayload.downloading({{required int doneBytes, required int totalBytes, required double bytesPerS, int? etaSecs,}}) = WorkerDownloadProgressDownloading;
  const factory WorkerDownloadProgressPayload.verifying({{required int bytesDone, required int bytesTotal,}}) = WorkerDownloadProgressVerifying;
  const factory WorkerDownloadProgressPayload.ready({{required String path, required int bytesOnDisk,}}) = WorkerDownloadProgressReady;
  const factory WorkerDownloadProgressPayload.failed({{required String error,}}) = WorkerDownloadProgressFailed;
  Map<String, dynamic> toJson();
  factory WorkerDownloadProgressPayload.fromJson(Map<String, dynamic> json) {{
    if (json.containsKey('Downloading') && json['Downloading'] is Map) {{
      const String variant = 'WorkerDownloadProgressPayload.Downloading';
      final Map<String, dynamic> inner =
          Map<String, dynamic>.from(json['Downloading'] as Map);
      return WorkerDownloadProgressPayload.downloading(
        doneBytes: requireWorkerInt(inner, 'done_bytes', variant),
        totalBytes: requireWorkerInt(inner, 'total_bytes', variant),
        bytesPerS: requireWorkerDouble(inner, 'bytes_per_s', variant),
        etaSecs: (inner['eta_secs'] as num?)?.toInt(),
      );
    }}
    if (json.containsKey('Verifying') && json['Verifying'] is Map) {{
      const String variant = 'WorkerDownloadProgressPayload.Verifying';
      final Map<String, dynamic> inner =
          Map<String, dynamic>.from(json['Verifying'] as Map);
      return WorkerDownloadProgressPayload.verifying(
        bytesDone: requireWorkerInt(inner, 'bytes_done', variant),
        bytesTotal: requireWorkerInt(inner, 'bytes_total', variant),
      );
    }}
    if (json.containsKey('Ready') && json['Ready'] is Map) {{
      const String variant = 'WorkerDownloadProgressPayload.Ready';
      final Map<String, dynamic> inner =
          Map<String, dynamic>.from(json['Ready'] as Map);
      return WorkerDownloadProgressPayload.ready(
        path: requireWorkerString(inner, 'path', variant),
        bytesOnDisk: requireWorkerInt(inner, 'bytes_on_disk', variant),
      );
    }}
    if (json.containsKey('Failed') && json['Failed'] is Map) {{
      const String variant = 'WorkerDownloadProgressPayload.Failed';
      final Map<String, dynamic> inner =
          Map<String, dynamic>.from(json['Failed'] as Map);
      return WorkerDownloadProgressPayload.failed(
        error: requireWorkerString(inner, 'error', variant),
      );
    }}
    throw FormatException(
      'Invalid WorkerDownloadProgressPayload: expected one of Downloading/Verifying/Ready/Failed, got $json',
    );
  }}
}}
@immutable final class WorkerDownloadProgressDownloading
    extends WorkerDownloadProgressPayload {{
  final int doneBytes;
  final int totalBytes;
  final double bytesPerS;
  final int? etaSecs;
  const WorkerDownloadProgressDownloading({{required this.doneBytes, required this.totalBytes, required this.bytesPerS, this.etaSecs,}});
  @override Map<String, dynamic> toJson() => <String, dynamic>{{
        'Downloading': <String, dynamic>{{
          'done_bytes': doneBytes,
          'total_bytes': totalBytes,
          'bytes_per_s': bytesPerS,
          'eta_secs': etaSecs,
        }},
      }};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerDownloadProgressDownloading && other.doneBytes == doneBytes && other.totalBytes == totalBytes && other.bytesPerS == bytesPerS && other.etaSecs == etaSecs);
  @override int get hashCode => Object.hash(doneBytes, totalBytes, bytesPerS, etaSecs);
}}
@immutable final class WorkerDownloadProgressVerifying
    extends WorkerDownloadProgressPayload {{
  final int bytesDone;
  final int bytesTotal;
  const WorkerDownloadProgressVerifying({{required this.bytesDone, required this.bytesTotal,}});
  @override Map<String, dynamic> toJson() => <String, dynamic>{{
        'Verifying': <String, dynamic>{{
          'bytes_done': bytesDone,
          'bytes_total': bytesTotal,
        }},
      }};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerDownloadProgressVerifying && other.bytesDone == bytesDone && other.bytesTotal == bytesTotal);
  @override int get hashCode => Object.hash(bytesDone, bytesTotal);
}}
@immutable final class WorkerDownloadProgressReady extends WorkerDownloadProgressPayload {{
  final String path;
  final int bytesOnDisk;
  const WorkerDownloadProgressReady({{required this.path, required this.bytesOnDisk,}});
  @override Map<String, dynamic> toJson() => <String, dynamic>{{
        'Ready': <String, dynamic>{{
          'path': path,
          'bytes_on_disk': bytesOnDisk,
        }},
      }};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerDownloadProgressReady && other.path == path && other.bytesOnDisk == bytesOnDisk);
  @override int get hashCode => Object.hash(path, bytesOnDisk);
}}
@immutable final class WorkerDownloadProgressFailed extends WorkerDownloadProgressPayload {{
  final String error;
  const WorkerDownloadProgressFailed({{required this.error}});
  @override Map<String, dynamic> toJson() => <String, dynamic>{{
        'Failed': <String, dynamic>{{
          'error': error,
        }},
      }};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerDownloadProgressFailed && other.error == error);
  @override int get hashCode => error.hashCode;
}}
/// Capability probe status matching `flm_web::WebGpuCapabilityStatus`.
///
/// Wire shape is the serde internally tagged form `{{"status": "<name>", ..fields}}`;
/// the `status` names are pinned by `crates/flm-web/tests/test_probe_status_wire.rs`.
@immutable sealed class WorkerCapabilityProbeStatus {{
  const WorkerCapabilityProbeStatus();
  /// Key carrying the variant name.
  static const String statusKey = 'status';
  /// Wire name of [WorkerCapabilitySupported].
  static const String supportedWireName = 'supported';
  /// Wire name of [WorkerCapabilityMissingWebGpu] (`WebGpuCapabilityStatus::as_str`).
  static const String missingWebGpuWireName = 'missing_webgpu';
  /// Wire name of [WorkerCapabilityInsufficientLimits].
  static const String insufficientLimitsWireName = 'insufficient_limits';
  /// Wire name of [WorkerCapabilityQuotaRefused].
  static const String quotaRefusedWireName = 'quota_refused';
  /// Wire name of [WorkerCapabilityPersistenceRefused].
  static const String persistenceRefusedWireName = 'persistence_refused';
  /// Wire name of [WorkerCapabilityModelMissing].
  static const String modelMissingWireName = 'model_missing';
  const factory WorkerCapabilityProbeStatus.supported() =
      WorkerCapabilitySupported;
  const factory WorkerCapabilityProbeStatus.missingWebGpu() =
      WorkerCapabilityMissingWebGpu;
  const factory WorkerCapabilityProbeStatus.insufficientLimits({{required String reason,}}) = WorkerCapabilityInsufficientLimits;
  const factory WorkerCapabilityProbeStatus.quotaRefused({{required int requiredBytes, required int availableBytes,}}) = WorkerCapabilityQuotaRefused;
  const factory WorkerCapabilityProbeStatus.persistenceRefused() =
      WorkerCapabilityPersistenceRefused;
  const factory WorkerCapabilityProbeStatus.modelMissing({{required String modelName,}}) = WorkerCapabilityModelMissing;
  /// Wire name carried under [statusKey].
  String get wireName;
  Map<String, dynamic> toJsonFields();
  /// Parses the flat `status`-keyed form; anything else is a [FormatException].
  factory WorkerCapabilityProbeStatus.fromJson(Map<String, dynamic> json) {{
    const String variant = 'WebGpuCapabilityStatus';
    final String rawStatus = requireWorkerString(json, statusKey, variant).trim();
    return switch (rawStatus) {{
      supportedWireName => const WorkerCapabilityProbeStatus.supported(),
      missingWebGpuWireName =>
        const WorkerCapabilityProbeStatus.missingWebGpu(),
      persistenceRefusedWireName =>
        const WorkerCapabilityProbeStatus.persistenceRefused(),
      insufficientLimitsWireName => WorkerCapabilityProbeStatus.insufficientLimits(
          reason: requireWorkerString(json, 'reason', variant),
        ),
      quotaRefusedWireName => WorkerCapabilityProbeStatus.quotaRefused(
          requiredBytes: requireWorkerInt(json, 'required_bytes', variant),
          availableBytes: requireWorkerInt(json, 'available_bytes', variant),
        ),
      modelMissingWireName => WorkerCapabilityProbeStatus.modelMissing(
          modelName: requireWorkerString(json, 'model_name', variant),
        ),
      _ => throw FormatException('Unknown $variant "$rawStatus": $json'),
    }};
  }}
}}
@immutable final class WorkerCapabilitySupported extends WorkerCapabilityProbeStatus {{
  const WorkerCapabilitySupported();
  @override String get wireName => WorkerCapabilityProbeStatus.supportedWireName;
  @override Map<String, dynamic> toJsonFields() =>
      <String, dynamic>{{WorkerCapabilityProbeStatus.statusKey: wireName}};
  @override bool operator ==(Object other) =>
      identical(this, other) || other is WorkerCapabilitySupported;
  @override int get hashCode => 1;
}}
@immutable final class WorkerCapabilityMissingWebGpu extends WorkerCapabilityProbeStatus {{
  const WorkerCapabilityMissingWebGpu();
  @override String get wireName => WorkerCapabilityProbeStatus.missingWebGpuWireName;
  @override Map<String, dynamic> toJsonFields() =>
      <String, dynamic>{{WorkerCapabilityProbeStatus.statusKey: wireName}};
  @override bool operator ==(Object other) =>
      identical(this, other) || other is WorkerCapabilityMissingWebGpu;
  @override int get hashCode => 2;
}}
@immutable final class WorkerCapabilityInsufficientLimits
    extends WorkerCapabilityProbeStatus {{
  final String reason;
  const WorkerCapabilityInsufficientLimits({{required this.reason}});
  @override String get wireName => WorkerCapabilityProbeStatus.insufficientLimitsWireName;
  @override Map<String, dynamic> toJsonFields() => <String, dynamic>{{
        WorkerCapabilityProbeStatus.statusKey: wireName,
        'reason': reason,
      }};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerCapabilityInsufficientLimits && other.reason == reason);
  @override int get hashCode => reason.hashCode;
}}
@immutable final class WorkerCapabilityQuotaRefused extends WorkerCapabilityProbeStatus {{
  final int requiredBytes;
  final int availableBytes;
  const WorkerCapabilityQuotaRefused({{required this.requiredBytes, required this.availableBytes,}});
  @override String get wireName => WorkerCapabilityProbeStatus.quotaRefusedWireName;
  @override Map<String, dynamic> toJsonFields() => <String, dynamic>{{
        WorkerCapabilityProbeStatus.statusKey: wireName,
        'required_bytes': requiredBytes,
        'available_bytes': availableBytes,
      }};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerCapabilityQuotaRefused && other.requiredBytes == requiredBytes && other.availableBytes == availableBytes);
  @override int get hashCode => Object.hash(requiredBytes, availableBytes);
}}
@immutable final class WorkerCapabilityPersistenceRefused
    extends WorkerCapabilityProbeStatus {{
  const WorkerCapabilityPersistenceRefused();
  @override String get wireName => WorkerCapabilityProbeStatus.persistenceRefusedWireName;
  @override Map<String, dynamic> toJsonFields() =>
      <String, dynamic>{{WorkerCapabilityProbeStatus.statusKey: wireName}};
  @override bool operator ==(Object other) =>
      identical(this, other) || other is WorkerCapabilityPersistenceRefused;
  @override int get hashCode => 5;
}}
@immutable final class WorkerCapabilityModelMissing extends WorkerCapabilityProbeStatus {{
  final String modelName;
  const WorkerCapabilityModelMissing({{required this.modelName}});
  @override String get wireName => WorkerCapabilityProbeStatus.modelMissingWireName;
  @override Map<String, dynamic> toJsonFields() => <String, dynamic>{{
        WorkerCapabilityProbeStatus.statusKey: wireName,
        'model_name': modelName,
      }};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerCapabilityModelMissing && other.modelName == modelName);
  @override int get hashCode => modelName.hashCode;
}}
"""
    requests = _module_header("WorkerRequest messages.", "", ["dart:convert", "package:flutter/foundation.dart", "payloads.dart", "wire.dart"]) + f"""
/// Sealed Dart protocol representation of `flm_web::WorkerRequest` (`L67.6.1`).
@immutable sealed class WorkerRequestMessage {{
  const WorkerRequestMessage();
  const factory WorkerRequestMessage.initialize({{required String modelName, int? maxContextLength,}}) = WorkerRequestInitialize;
  const factory WorkerRequestMessage.generate({{required int requestId, required List<WorkerChatMessage> messages, required double temperature, required double topP, int? topK, int? maxTokens, int? seed, String? sessionId, bool? enableThinking, int? reasoningBudget, bool? clientHandlesToolCalls,}}) = WorkerRequestGenerate;
  const factory WorkerRequestMessage.abort({{required int requestId,}}) = WorkerRequestAbort;
  const factory WorkerRequestMessage.probe() = WorkerRequestProbe;
  const factory WorkerRequestMessage.downloadHfModel({{required int requestId, required String repoId, String? revision, String? hfToken, String? baseUrl,}}) = WorkerRequestDownloadHfModel;
  const factory WorkerRequestMessage.listCachedOpfsModels({{required int requestId,}}) = WorkerRequestListCachedOpfsModels;
  const factory WorkerRequestMessage.deleteOpfsModel({{required int requestId, required String repoId,}}) = WorkerRequestDeleteOpfsModel;
{markdown_fragments.REQUEST_FACTORIES}
  WorkerRequestWireType get wireType;
  Map<String, dynamic> toJson();
  String toJsonString() => jsonEncode(toJson());
  factory WorkerRequestMessage.fromJsonString(String raw) {{
    final Object? decoded = jsonDecode(raw);
    if (decoded is! Map) {{
      throw FormatException('Expected JSON object for WorkerRequestMessage');
    }}
    return WorkerRequestMessage.fromJson(Map<String, dynamic>.from(decoded));
  }}
  factory WorkerRequestMessage.fromJson(Map<String, dynamic> json) {{
    final Object? rawTag = json[kWorkerProtocolTypeKey];
    if (rawTag is! String) {{
      throw const FormatException('Missing "type" string in WorkerRequest JSON');
    }}
    final WorkerRequestWireType kind = WorkerRequestWireType.fromWireName(rawTag);
    final String variant = 'WorkerRequest::${{kind.wireName}}';
    return switch (kind) {{
      WorkerRequestWireType.initialize => WorkerRequestInitialize(
          modelName: requireWorkerString(json, 'model_name', variant),
          maxContextLength: (json['max_context_length'] as num?)?.toInt(),
        ),
      WorkerRequestWireType.generate => WorkerRequestGenerate(
          requestId: requireWorkerInt(json, 'request_id', variant),
          messages: requireWorkerList(json, 'messages', variant)
              .map(
                (Object? item) => WorkerChatMessage.fromJson(
                  Map<String, dynamic>.from(item as Map),
                ),
              )
              .toList(growable: false),
          temperature: requireWorkerDouble(json, 'temperature', variant),
          topP: requireWorkerDouble(json, 'top_p', variant),
          topK: (json[kWorkerProtocolTopKKey] as num?)?.toInt(),
          maxTokens: (json['max_tokens'] as num?)?.toInt(),
          seed: (json[kWorkerProtocolSeedKey] as num?)?.toInt(),
          sessionId: json[kWorkerProtocolSessionIdKey] as String?,
          enableThinking: json[kWorkerProtocolEnableThinkingKey] as bool?,
          reasoningBudget:
              (json[kWorkerProtocolReasoningBudgetKey] as num?)?.toInt(),
          clientHandlesToolCalls:
              json[kWorkerProtocolClientHandlesToolCallsKey] as bool?,
        ),
      WorkerRequestWireType.abort => WorkerRequestAbort(
          requestId: requireWorkerInt(json, 'request_id', variant),
        ),
      WorkerRequestWireType.probe => const WorkerRequestProbe(),
      WorkerRequestWireType.downloadHfModel => WorkerRequestDownloadHfModel(
          requestId: requireWorkerInt(json, 'request_id', variant),
          repoId: requireWorkerString(json, 'repo_id', variant),
          revision: json['revision'] as String?,
          hfToken: json['hf_token'] as String?,
          baseUrl: json['base_url'] as String?,
        ),
      WorkerRequestWireType.listCachedOpfsModels =>
        WorkerRequestListCachedOpfsModels(
          requestId: requireWorkerInt(json, 'request_id', variant),
        ),
      WorkerRequestWireType.deleteOpfsModel => WorkerRequestDeleteOpfsModel(
          requestId: requireWorkerInt(json, 'request_id', variant),
          repoId: requireWorkerString(json, 'repo_id', variant),
        ),
{markdown_fragments.REQUEST_FROM_JSON_ARMS}
    }};
  }}
}}
@immutable final class WorkerRequestInitialize extends WorkerRequestMessage {{
  final String modelName;
  final int? maxContextLength;
  const WorkerRequestInitialize({{required this.modelName, this.maxContextLength,}});
  @override WorkerRequestWireType get wireType => WorkerRequestWireType.initialize;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'model_name': modelName, 'max_context_length': maxContextLength,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerRequestInitialize && other.modelName == modelName && other.maxContextLength == maxContextLength);
  @override int get hashCode => Object.hash(wireType, modelName, maxContextLength);
}}
@immutable final class WorkerRequestGenerate extends WorkerRequestMessage {{
  final int requestId;
  final List<WorkerChatMessage> messages;
  final double temperature;
  final double topP;
  final int? topK;
  final int? maxTokens;
  final int? seed;
  final String? sessionId;
  final bool? enableThinking;
  final int? reasoningBudget;
  final bool? clientHandlesToolCalls;
  const WorkerRequestGenerate({{required this.requestId, required this.messages, required this.temperature, required this.topP, this.topK, this.maxTokens, this.seed, this.sessionId, this.enableThinking, this.reasoningBudget, this.clientHandlesToolCalls,}});
  @override WorkerRequestWireType get wireType => WorkerRequestWireType.generate;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'messages': messages.map((WorkerChatMessage m) => m.toJson()).toList(), 'temperature': temperature, 'top_p': topP, if (topK != null) kWorkerProtocolTopKKey: topK, 'max_tokens': maxTokens, if (seed != null) kWorkerProtocolSeedKey: seed, if (sessionId != null) kWorkerProtocolSessionIdKey: sessionId, if (enableThinking != null) kWorkerProtocolEnableThinkingKey: enableThinking, if (reasoningBudget != null) kWorkerProtocolReasoningBudgetKey: reasoningBudget, if (clientHandlesToolCalls == true) kWorkerProtocolClientHandlesToolCallsKey: true,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerRequestGenerate && other.requestId == requestId && listEquals(other.messages, messages) && (other.temperature - temperature).abs() < 1e-6 && (other.topP - topP).abs() < 1e-6 && other.topK == topK && other.maxTokens == maxTokens && other.seed == seed && other.sessionId == sessionId && other.enableThinking == enableThinking && other.reasoningBudget == reasoningBudget && (other.clientHandlesToolCalls ?? false) == (clientHandlesToolCalls ?? false));
  @override int get hashCode => Object.hash(wireType, requestId, Object.hashAll(messages), temperature, topP, topK, maxTokens, seed, sessionId, enableThinking, reasoningBudget, clientHandlesToolCalls ?? false);
}}
@immutable final class WorkerRequestAbort extends WorkerRequestMessage {{
  final int requestId;
  const WorkerRequestAbort({{required this.requestId}});
  @override WorkerRequestWireType get wireType => WorkerRequestWireType.abort;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerRequestAbort && other.requestId == requestId);
  @override int get hashCode => Object.hash(wireType, requestId);
}}
@immutable final class WorkerRequestProbe extends WorkerRequestMessage {{
  const WorkerRequestProbe();
  @override WorkerRequestWireType get wireType => WorkerRequestWireType.probe;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName,}};
  @override bool operator ==(Object other) =>
      identical(this, other) || other is WorkerRequestProbe;
  @override int get hashCode => wireType.hashCode;
}}
@immutable final class WorkerRequestDownloadHfModel extends WorkerRequestMessage {{
  final int requestId;
  final String repoId;
  final String? revision;
  final String? hfToken;
  final String? baseUrl;
  const WorkerRequestDownloadHfModel({{required this.requestId, required this.repoId, this.revision, this.hfToken, this.baseUrl,}});
  @override WorkerRequestWireType get wireType => WorkerRequestWireType.downloadHfModel;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'repo_id': repoId, 'revision': revision, 'hf_token': hfToken, 'base_url': baseUrl,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerRequestDownloadHfModel && other.requestId == requestId && other.repoId == repoId && other.revision == revision && other.hfToken == hfToken && other.baseUrl == baseUrl);
  @override int get hashCode => Object.hash(wireType, requestId, repoId, revision, hfToken, baseUrl);
}}
@immutable final class WorkerRequestListCachedOpfsModels extends WorkerRequestMessage {{
  final int requestId;
  const WorkerRequestListCachedOpfsModels({{required this.requestId}});
  @override WorkerRequestWireType get wireType =>
      WorkerRequestWireType.listCachedOpfsModels;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerRequestListCachedOpfsModels && other.requestId == requestId);
  @override int get hashCode => Object.hash(wireType, requestId);
}}
@immutable final class WorkerRequestDeleteOpfsModel extends WorkerRequestMessage {{
  final int requestId;
  final String repoId;
  const WorkerRequestDeleteOpfsModel({{required this.requestId, required this.repoId,}});
  @override WorkerRequestWireType get wireType => WorkerRequestWireType.deleteOpfsModel;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'repo_id': repoId,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerRequestDeleteOpfsModel && other.requestId == requestId && other.repoId == repoId);
  @override int get hashCode => Object.hash(wireType, requestId, repoId);
}}
{markdown_fragments.REQUEST_CLASSES}"""
    responses = _module_header("WorkerResponse messages.", "", ["dart:convert", "package:collection/collection.dart", "package:flutter/foundation.dart", "payloads.dart", "wire.dart"]) + f"""
/// Sealed Dart protocol representation of `flm_web::WorkerResponse` (`L67.6.1`).
@immutable sealed class WorkerResponseMessage {{
  const WorkerResponseMessage();
  const factory WorkerResponseMessage.initResult({{required bool success, String? error,}}) = WorkerResponseInitResult;
  const factory WorkerResponseMessage.tokenChunk({{required int requestId, required String text, required bool isReasoning,}}) = WorkerResponseTokenChunk;
  const factory WorkerResponseMessage.toolCalls({{required int requestId, required List<WorkerToolCallItem> calls,}}) = WorkerResponseToolCalls;
  const factory WorkerResponseMessage.finish({{required int requestId, required String reason,}}) = WorkerResponseFinish;
  const factory WorkerResponseMessage.error({{required int requestId, required String error,}}) = WorkerResponseError;
  const factory WorkerResponseMessage.probeResult(
    WorkerCapabilityProbeStatus status,
  ) = WorkerResponseProbeResult;
  const factory WorkerResponseMessage.downloadProgress({{required int requestId, required String repoId, required WorkerDownloadProgressPayload progress,}}) = WorkerResponseDownloadProgress;
  const factory WorkerResponseMessage.cachedModelsList({{required int requestId, required List<WorkerOpfsCachedModelEntry> models,}}) = WorkerResponseCachedModelsList;
  const factory WorkerResponseMessage.modelDeleted({{required int requestId, required String repoId,}}) = WorkerResponseModelDeleted;
{markdown_fragments.RESPONSE_FACTORIES}
  WorkerResponseWireType get wireType;
  int? get requestId;
  Map<String, dynamic> toJson();
  String toJsonString() => jsonEncode(toJson());
  factory WorkerResponseMessage.fromJsonString(String raw) {{
    final Object? decoded = jsonDecode(raw);
    if (decoded is! Map) {{
      throw FormatException('Expected JSON object for WorkerResponseMessage');
    }}
    return WorkerResponseMessage.fromJson(Map<String, dynamic>.from(decoded));
  }}
  factory WorkerResponseMessage.fromJson(Map<String, dynamic> json) {{
    final Object? rawTag = json[kWorkerProtocolTypeKey];
    if (rawTag is! String) {{
      throw const FormatException('Missing "type" string in WorkerResponse JSON');
    }}
    final WorkerResponseWireType kind =
        WorkerResponseWireType.fromWireName(rawTag);
    final String variant = 'WorkerResponse::${{kind.wireName}}';
    return switch (kind) {{
      WorkerResponseWireType.initResult => WorkerResponseInitResult(
          success: requireWorkerBool(json, 'success', variant),
          error: json['error'] as String?,
        ),
      WorkerResponseWireType.tokenChunk => WorkerResponseTokenChunk(
          requestId: requireWorkerInt(json, 'request_id', variant),
          text: requireWorkerString(json, 'text', variant),
          isReasoning: requireWorkerBool(json, 'is_reasoning', variant),
        ),
      WorkerResponseWireType.toolCalls => WorkerResponseToolCalls(
          requestId: requireWorkerInt(json, 'request_id', variant),
          calls: requireWorkerList(json, 'calls', variant)
              .map((Object? item) => WorkerToolCallItem.fromJson(item))
              .toList(growable: false),
        ),
      WorkerResponseWireType.finish => WorkerResponseFinish(
          requestId: requireWorkerInt(json, 'request_id', variant),
          reason: requireWorkerString(json, 'reason', variant),
        ),
      WorkerResponseWireType.error => WorkerResponseError(
          requestId: requireWorkerInt(json, 'request_id', variant),
          error: requireWorkerString(json, 'error', variant),
        ),
      WorkerResponseWireType.probeResult => WorkerResponseProbeResult(
          WorkerCapabilityProbeStatus.fromJson(json),
        ),
      WorkerResponseWireType.downloadProgress => WorkerResponseDownloadProgress(
          requestId: requireWorkerInt(json, 'request_id', variant),
          repoId: requireWorkerString(json, 'repo_id', variant),
          progress: WorkerDownloadProgressPayload.fromJson(
            requireWorkerMap(json, 'progress', variant),
          ),
        ),
      WorkerResponseWireType.cachedModelsList => WorkerResponseCachedModelsList(
          requestId: requireWorkerInt(json, 'request_id', variant),
          models: requireWorkerList(json, 'models', variant)
              .map(
                (Object? entry) => WorkerOpfsCachedModelEntry.fromJson(entry),
              )
              .toList(growable: false),
        ),
      WorkerResponseWireType.modelDeleted => WorkerResponseModelDeleted(
          requestId: requireWorkerInt(json, 'request_id', variant),
          repoId: requireWorkerString(json, 'repo_id', variant),
        ),
{markdown_fragments.RESPONSE_FROM_JSON_ARMS}
    }};
  }}
}}
@immutable final class WorkerResponseInitResult extends WorkerResponseMessage {{
  final bool success;
  final String? error;
  const WorkerResponseInitResult({{required this.success, this.error,}});
  @override WorkerResponseWireType get wireType => WorkerResponseWireType.initResult;
  @override int? get requestId => null;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'success': success, 'error': error,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseInitResult && other.success == success && other.error == error);
  @override int get hashCode => Object.hash(wireType, success, error);
}}
@immutable final class WorkerResponseTokenChunk extends WorkerResponseMessage {{
  @override final int requestId;
  final String text;
  final bool isReasoning;
  const WorkerResponseTokenChunk({{required this.requestId, required this.text, required this.isReasoning,}});
  @override WorkerResponseWireType get wireType => WorkerResponseWireType.tokenChunk;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'text': text, 'is_reasoning': isReasoning,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseTokenChunk && other.requestId == requestId && other.text == text && other.isReasoning == isReasoning);
  @override int get hashCode => Object.hash(wireType, requestId, text, isReasoning);
}}
@immutable final class WorkerResponseToolCalls extends WorkerResponseMessage {{
  @override final int requestId;
  final List<WorkerToolCallItem> calls;
  const WorkerResponseToolCalls({{required this.requestId, required this.calls,}});
  @override WorkerResponseWireType get wireType => WorkerResponseWireType.toolCalls;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'calls': calls.map((WorkerToolCallItem c) => c.toJson()).toList(),}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseToolCalls && other.requestId == requestId && listEquals(other.calls, calls));
  @override int get hashCode => Object.hash(wireType, requestId, Object.hashAll(calls));
}}
@immutable final class WorkerResponseFinish extends WorkerResponseMessage {{
  @override final int requestId;
  final String reason;
  const WorkerResponseFinish({{required this.requestId, required this.reason,}});
  @override WorkerResponseWireType get wireType => WorkerResponseWireType.finish;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'reason': reason,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseFinish && other.requestId == requestId && other.reason == reason);
  @override int get hashCode => Object.hash(wireType, requestId, reason);
}}
@immutable final class WorkerResponseError extends WorkerResponseMessage {{
  @override final int requestId;
  final String error;
  const WorkerResponseError({{required this.requestId, required this.error,}});
  @override WorkerResponseWireType get wireType => WorkerResponseWireType.error;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'error': error,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseError && other.requestId == requestId && other.error == error);
  @override int get hashCode => Object.hash(wireType, requestId, error);
}}
@immutable final class WorkerResponseProbeResult extends WorkerResponseMessage {{
  final WorkerCapabilityProbeStatus status;
  const WorkerResponseProbeResult(this.status);
  @override WorkerResponseWireType get wireType => WorkerResponseWireType.probeResult;
  @override int? get requestId => null;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, ...status.toJsonFields(),}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseProbeResult && other.status == status);
  @override int get hashCode => Object.hash(wireType, status);
}}
@immutable final class WorkerResponseDownloadProgress extends WorkerResponseMessage {{
  @override final int requestId;
  final String repoId;
  final WorkerDownloadProgressPayload progress;
  const WorkerResponseDownloadProgress({{required this.requestId, required this.repoId, required this.progress,}});
  @override WorkerResponseWireType get wireType =>
      WorkerResponseWireType.downloadProgress;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'repo_id': repoId, 'progress': progress.toJson(),}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseDownloadProgress && other.requestId == requestId && other.repoId == repoId && other.progress == progress);
  @override int get hashCode => Object.hash(wireType, requestId, repoId, progress);
}}
@immutable final class WorkerResponseCachedModelsList extends WorkerResponseMessage {{
  @override final int requestId;
  final List<WorkerOpfsCachedModelEntry> models;
  const WorkerResponseCachedModelsList({{required this.requestId, required this.models,}});
  @override WorkerResponseWireType get wireType =>
      WorkerResponseWireType.cachedModelsList;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'models': models.map((WorkerOpfsCachedModelEntry m) => m.toJson()).toList(),}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseCachedModelsList && other.requestId == requestId && listEquals(other.models, models));
  @override int get hashCode => Object.hash(wireType, requestId, Object.hashAll(models));
}}
@immutable final class WorkerResponseModelDeleted extends WorkerResponseMessage {{
  @override final int requestId;
  final String repoId;
  const WorkerResponseModelDeleted({{required this.requestId, required this.repoId,}});
  @override WorkerResponseWireType get wireType => WorkerResponseWireType.modelDeleted;
  @override Map<String, dynamic> toJson() => <String, dynamic>{{kWorkerProtocolTypeKey: wireType.wireName, 'request_id': requestId, 'repo_id': repoId,}};
  @override bool operator ==(Object other) => identical(this, other) || (other is WorkerResponseModelDeleted && other.requestId == requestId && other.repoId == repoId);
  @override int get hashCode => Object.hash(wireType, requestId, repoId);
}}
{markdown_fragments.RESPONSE_CLASSES}"""
    verdict = _module_header("Browser model verdict derived from browser API support and the worker's typed capability probe.", "", ["package:flutter/foundation.dart", "payloads.dart"]) + f"""
/// Pre-download browser capability verdict status (`L67.6.5`).
///
/// Only facts the client can observe are encoded: browser API support, adapter
/// presence and the typed `WebGpuCapabilityStatus` reported by the worker. Per-model
/// byte requirements are not part of the worker protocol, so they are never guessed here.
enum BrowserModelVerdictStatus {{
  runnable(
    wireName: 'runnable',
    displayTitle: 'Runnable on WebGPU Adapter',
    blocksDownload: false,
  ),
  probePending(
    wireName: 'probe_pending',
    displayTitle: 'Capability Probe Pending',
    blocksDownload: false,
  ),
  needsMoreStorage(
    wireName: 'needs_more_storage',
    displayTitle: 'Insufficient Browser OPFS Storage Quota',
    blocksDownload: true,
  ),
  insufficientAdapterLimits(
    wireName: 'insufficient_adapter_limits',
    displayTitle: 'WebGPU Adapter Limits Insufficient',
    blocksDownload: true,
  ),
  persistenceRefused(
    wireName: 'persistence_refused',
    displayTitle: 'Persistent Storage Refused',
    blocksDownload: true,
  ),
  noWebGpuAdapter(
    wireName: 'no_webgpu_adapter',
    displayTitle: 'No WebGPU Adapter Available',
    blocksDownload: true,
  ),
  unsupportedBrowser(
    wireName: 'unsupported_browser',
    displayTitle: 'Unsupported Browser Environment',
    blocksDownload: true,
  ),
  workerUnavailable(
    wireName: 'worker_unavailable',
    displayTitle: 'WebGPU Worker Unavailable',
    blocksDownload: true,
  );
  const BrowserModelVerdictStatus({{required this.wireName, required this.displayTitle, required this.blocksDownload,}});
  final String wireName;
  final String displayTitle;
  /// Whether the client refuses to start a download in this status.
  final bool blocksDownload;
}}
/// Evaluated browser model verdict combining browser API support and the worker probe (`L67.6.5`).
@immutable class BrowserModelVerdict {{
  /// Reason shown while the worker has not yet answered a capability probe.
  static const String probePendingReason =
      'The WebGPU worker has not reported a capability probe yet; storage and adapter limits are enforced by the worker during download.';
  final BrowserModelVerdictStatus status;
  final String reason;
  final int? requiredBytes;
  final int? availableBytes;
  const BrowserModelVerdict({{required this.status, required this.reason, this.requiredBytes, this.availableBytes,}});
  const BrowserModelVerdict.runnable({{
    this.reason = 'WebGPU adapter and OPFS storage preconditions reported as satisfied.',
  }})  : status = BrowserModelVerdictStatus.runnable,
        requiredBytes = null,
        availableBytes = null;
  const BrowserModelVerdict.probePending()
      : status = BrowserModelVerdictStatus.probePending,
        reason = probePendingReason,
        requiredBytes = null,
        availableBytes = null;
  factory BrowserModelVerdict.needsMoreStorage({{
    required int requiredBytes,
    required int availableBytes,
  }}) =>
      BrowserModelVerdict(
        status: BrowserModelVerdictStatus.needsMoreStorage,
        requiredBytes: requiredBytes,
        availableBytes: availableBytes,
        reason:
            'Worker reports the model requires $requiredBytes bytes of OPFS storage, but only $availableBytes bytes are available.',
      );
  const BrowserModelVerdict.insufficientAdapterLimits({{required this.reason}})
      : status = BrowserModelVerdictStatus.insufficientAdapterLimits,
        requiredBytes = null,
        availableBytes = null;
  const BrowserModelVerdict.persistenceRefused({{
    this.reason =
        'The browser or user refused persistent storage; cached model weights could be evicted.',
  }})  : status = BrowserModelVerdictStatus.persistenceRefused,
        requiredBytes = null,
        availableBytes = null;
  const BrowserModelVerdict.noWebGpuAdapter({{
    this.reason =
        'No WebGPU adapter (navigator.gpu) was detected in this browser.',
  }})  : status = BrowserModelVerdictStatus.noWebGpuAdapter,
        requiredBytes = null,
        availableBytes = null;
  const BrowserModelVerdict.unsupportedBrowser({{
    this.reason =
        'Browser lacks OPFS FileSystemSyncAccessHandle or Dedicated Web Worker support.',
  }})  : status = BrowserModelVerdictStatus.unsupportedBrowser,
        requiredBytes = null,
        availableBytes = null;
  /// Verdict for a Dedicated Worker that failed to spawn or crashed; [reason] is the transport error.
  const BrowserModelVerdict.workerUnavailable({{required this.reason}})
      : status = BrowserModelVerdictStatus.workerUnavailable,
        requiredBytes = null,
        availableBytes = null;
  /// True when the client-side gate lets a download start.
  bool get isRunnable => !status.blocksDownload;
  /// True when the UI should surface [status] and [reason] to the user.
  bool get showsDiagnostic => status != BrowserModelVerdictStatus.runnable;
  /// Maps browser support flags, an observed worker transport failure and the worker probe onto a typed verdict.
  factory BrowserModelVerdict.evaluate({{
    required bool supportsBrowserApis,
    required bool hasWebGpuAdapter,
    required WorkerCapabilityProbeStatus? probeStatus,
    String? workerFailure,
  }}) {{
    if (workerFailure != null) {{
      return BrowserModelVerdict.workerUnavailable(reason: workerFailure);
    }}
    if (!supportsBrowserApis) {{
      return const BrowserModelVerdict.unsupportedBrowser();
    }}
    if (!hasWebGpuAdapter) {{
      return const BrowserModelVerdict.noWebGpuAdapter();
    }}
    return switch (probeStatus) {{
      null => const BrowserModelVerdict.probePending(),
      WorkerCapabilitySupported() => const BrowserModelVerdict.runnable(),
      WorkerCapabilityModelMissing(:final String modelName) =>
        BrowserModelVerdict.runnable(
          reason:
              'Model "$modelName" is not cached in OPFS yet; adapter and storage preconditions are satisfied.',
        ),
      WorkerCapabilityMissingWebGpu() =>
        const BrowserModelVerdict.noWebGpuAdapter(),
      WorkerCapabilityQuotaRefused(
        :final int requiredBytes,
        :final int availableBytes
      ) =>
        BrowserModelVerdict.needsMoreStorage(
          requiredBytes: requiredBytes,
          availableBytes: availableBytes,
        ),
      WorkerCapabilityInsufficientLimits(:final String reason) =>
        BrowserModelVerdict.insufficientAdapterLimits(reason: reason),
      WorkerCapabilityPersistenceRefused() =>
        const BrowserModelVerdict.persistenceRefused(),
    }};
  }}
  @override bool operator ==(Object other) => identical(this, other) || (other is BrowserModelVerdict && other.status == status && other.reason == reason && other.requiredBytes == requiredBytes && other.availableBytes == availableBytes);
  @override int get hashCode => Object.hash(status, reason, requiredBytes, availableBytes);
}}

"""
    barrel = (
        "// GENERATED CODE - DO NOT MODIFY BY HAND.\n"
        "// Barrel for the generated worker protocol modules (split to keep every file < 1200 lines).\n"
        "// Regenerate with: python3 scripts/gen_worker_protocol.py\n"
        "export 'worker_protocol_generated/payloads.dart';\n"
        "export 'worker_protocol_generated/requests.dart';\n"
        "export 'worker_protocol_generated/responses.dart';\n"
        "export 'worker_protocol_generated/verdict.dart';\n"
        "export 'worker_protocol_generated/wire.dart';\n"
    )
    return {
        BARREL_FILE: format_dart_source(barrel),
        f"{GENERATED_DIR}/wire.dart": format_dart_source(wire),
        f"{GENERATED_DIR}/payloads.dart": format_dart_source(payloads),
        f"{GENERATED_DIR}/requests.dart": format_dart_source(requests),
        f"{GENERATED_DIR}/responses.dart": format_dart_source(responses),
        f"{GENERATED_DIR}/verdict.dart": format_dart_source(verdict),
    }


def render_sources_from_repo(root: Path) -> dict[str, str]:
    """Render every generated module for the repository rooted at [root]."""
    rust_source = (root / "crates/flm-web/src/protocol.rs").read_text(encoding="utf-8")
    return render_dart_sources(
        extract_enum_variants(rust_source, "WorkerRequest"),
        extract_enum_variants(rust_source, "WorkerResponse"),
    )


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    for rel_path, generated in render_sources_from_repo(root).items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(generated, encoding="utf-8")
        print(f"Generated {rel_path} ({len(generated.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
