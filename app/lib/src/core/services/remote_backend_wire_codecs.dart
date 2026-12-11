import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter/foundation.dart' show kIsWeb;

import '../../features/composer/models/line_review_comment.dart';
import '../../features/model/presentation/cloud_tier_models.dart'
    show CloudProviderPresetOption;
import '../../features/settings/data/sampling_defaults_config_dto.dart';
import '../../rust/api/mirror/models.dart'
    show AttachmentRef, LineCommentAnchor;
import '../constants/remote_wire_protocol_constants.dart';
import 'attachment_store_service.dart';
import 'effective_turn_profile.dart';
import 'remote_backend_protocol.dart';

export 'remote_backend_wire_keys.dart';

/// Remote API wire dialect selected from configured provider, model prefix, or endpoint host.
enum RemoteProviderDialect {
  flmServe(wireName: 'flm_serve', displayLabel: 'ferrisLM'),
  openAiCloud(wireName: 'openai', displayLabel: 'OpenAI'),
  anthropic(wireName: 'anthropic', displayLabel: 'Anthropic'),
  gemini(wireName: 'gemini', displayLabel: 'Gemini');

  /// Canonical wire dialect slug.
  final String wireName;

  /// Human-readable provider label used in request validation messages.
  final String displayLabel;

  const RemoteProviderDialect({
    required this.wireName,
    required this.displayLabel,
  });

  static final Map<String, RemoteProviderDialect> _byWireName =
      <String, RemoteProviderDialect>{
    for (final RemoteProviderDialect entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [RemoteProviderDialect], or `null` if unrecognized.
  static RemoteProviderDialect? tryFromWire(String raw) => _byWireName[raw];

  bool get isFlmServe => this == RemoteProviderDialect.flmServe;

  /// Resolves the active [RemoteProviderDialect] for a request.
  static RemoteProviderDialect resolve({
    required String baseUrl,
    String? providerWire,
    String? modelOverride,
  }) {
    final String model =
        (modelOverride ?? RemoteWireValues.emptyText).trim().toLowerCase();
    final RemoteCloudModelPrefix? modelPrefix =
        RemoteCloudModelPrefix.tryMatchPrefix(model);
    if (modelPrefix != null) {
      return switch (modelPrefix) {
        RemoteCloudModelPrefix.anthropic => RemoteProviderDialect.anthropic,
        RemoteCloudModelPrefix.google ||
        RemoteCloudModelPrefix.gemini =>
          RemoteProviderDialect.gemini,
        RemoteCloudModelPrefix.flmServe => RemoteProviderDialect.flmServe,
      };
    }

    final Uri? parsed = Uri.tryParse(baseUrl.trim());
    final String host =
        (parsed?.host ?? RemoteWireValues.emptyText).toLowerCase();
    final String path =
        (parsed?.path ?? RemoteWireValues.emptyText).toLowerCase();
    if (host.contains(RemoteWireEndpoints.anthropicHost)) {
      return RemoteProviderDialect.anthropic;
    }
    final bool isOpenAiCompatPath =
        path.contains(RemoteWireEndpoints.openAiCompatPathSegment);
    if (host.contains(RemoteWireEndpoints.geminiHost) && !isOpenAiCompatPath) {
      return RemoteProviderDialect.gemini;
    }

    final CloudProviderPresetOption? preset =
        CloudProviderPresetOption.tryFromRemoteProviderWire(providerWire);
    if (preset == CloudProviderPresetOption.anthropic) {
      return RemoteProviderDialect.anthropic;
    }
    if (preset == CloudProviderPresetOption.google && !isOpenAiCompatPath) {
      return RemoteProviderDialect.gemini;
    }
    if (preset == CloudProviderPresetOption.flmServe) {
      return RemoteProviderDialect.flmServe;
    }
    if (preset != null ||
        RemoteWireEndpoints.externalOpenAiHosts.any(host.contains) ||
        model.startsWith(RemoteBackendProtocol.cloudCataloguePrefix)) {
      return RemoteProviderDialect.openAiCloud;
    }
    return RemoteProviderDialect.flmServe;
  }
}

/// Built-in client-side workspace/shell tool declarations advertised to remote cloud models.
abstract final class RemoteClientToolDefinitions {
  static const Map<String, Object?> _kStringParamSchema = <String, Object?>{
    RemoteWireKeys.type: RemoteWireValues.jsonSchemaString,
  };

  static const List<Map<String, Object?>> openAiTools = <Map<String, Object?>>[
    <String, Object?>{
      RemoteWireKeys.type: RemoteWireValues.toolTypeFunction,
      RemoteWireKeys.function: <String, Object?>{
        RemoteWireKeys.name: RemoteWireValues.toolPwd,
        RemoteWireKeys.description: RemoteWireValues.toolPwdDescription,
        RemoteWireKeys.parameters: <String, Object?>{
          RemoteWireKeys.type: RemoteWireValues.jsonSchemaObject,
          RemoteWireKeys.properties: <String, Object?>{},
        },
      },
    },
    <String, Object?>{
      RemoteWireKeys.type: RemoteWireValues.toolTypeFunction,
      RemoteWireKeys.function: <String, Object?>{
        RemoteWireKeys.name: RemoteWireValues.toolListDir,
        RemoteWireKeys.description: RemoteWireValues.toolListDirDescription,
        RemoteWireKeys.parameters: <String, Object?>{
          RemoteWireKeys.type: RemoteWireValues.jsonSchemaObject,
          RemoteWireKeys.properties: <String, Object?>{
            RemoteWireKeys.path: _kStringParamSchema,
          },
        },
      },
    },
    <String, Object?>{
      RemoteWireKeys.type: RemoteWireValues.toolTypeFunction,
      RemoteWireKeys.function: <String, Object?>{
        RemoteWireKeys.name: RemoteWireValues.toolReadFile,
        RemoteWireKeys.description: RemoteWireValues.toolReadFileDescription,
        RemoteWireKeys.parameters: <String, Object?>{
          RemoteWireKeys.type: RemoteWireValues.jsonSchemaObject,
          RemoteWireKeys.properties: <String, Object?>{
            RemoteWireKeys.path: _kStringParamSchema,
          },
          RemoteWireKeys.required: <String>[RemoteWireKeys.path],
        },
      },
    },
    <String, Object?>{
      RemoteWireKeys.type: RemoteWireValues.toolTypeFunction,
      RemoteWireKeys.function: <String, Object?>{
        RemoteWireKeys.name: RemoteWireValues.toolWriteFile,
        RemoteWireKeys.description: RemoteWireValues.toolWriteFileDescription,
        RemoteWireKeys.parameters: <String, Object?>{
          RemoteWireKeys.type: RemoteWireValues.jsonSchemaObject,
          RemoteWireKeys.properties: <String, Object?>{
            RemoteWireKeys.path: _kStringParamSchema,
            RemoteWireKeys.content: _kStringParamSchema,
          },
          RemoteWireKeys.required: <String>[
            RemoteWireKeys.path,
            RemoteWireKeys.content,
          ],
        },
      },
    },
    <String, Object?>{
      RemoteWireKeys.type: RemoteWireValues.toolTypeFunction,
      RemoteWireKeys.function: <String, Object?>{
        RemoteWireKeys.name: RemoteWireValues.toolShell,
        RemoteWireKeys.description: RemoteWireValues.toolShellDescription,
        RemoteWireKeys.parameters: <String, Object?>{
          RemoteWireKeys.type: RemoteWireValues.jsonSchemaObject,
          RemoteWireKeys.properties: <String, Object?>{
            RemoteWireKeys.command: _kStringParamSchema,
          },
          RemoteWireKeys.required: <String>[RemoteWireKeys.command],
        },
      },
    },
  ];

  static List<Map<String, Object?>> filterOpenAiTools(
    Set<String>? enabledTools,
  ) {
    if (enabledTools == null) return openAiTools;
    return <Map<String, Object?>>[
      for (final Map<String, Object?> tool in openAiTools)
        if (_isOpenAiToolAllowed(tool, enabledTools)) tool,
    ];
  }

  static bool _isOpenAiToolAllowed(
    Map<String, Object?> tool,
    Set<String> enabledTools,
  ) {
    final Object? fn = tool[RemoteWireKeys.function];
    final String name = fn is Map<String, Object?>
        ? (fn[RemoteWireKeys.name] as String? ?? RemoteWireValues.emptyText)
        : RemoteWireValues.emptyText;
    return EffectiveToolFilter.isToolAllowed(name, enabledTools);
  }

  static List<Map<String, Object?>> get anthropicTools =>
      <Map<String, Object?>>[
        for (final Map<String, Object?> tool in openAiTools)
          _toAnthropicTool(tool),
      ];

  static List<Map<String, Object?>> filterAnthropicTools(
    Set<String>? enabledTools,
  ) =>
      <Map<String, Object?>>[
        for (final Map<String, Object?> tool in filterOpenAiTools(enabledTools))
          _toAnthropicTool(tool),
      ];

  static Map<String, Object?> _toAnthropicTool(Map<String, Object?> tool) {
    final Map<String, Object?> fn =
        tool[RemoteWireKeys.function] as Map<String, Object?>;
    return <String, Object?>{
      RemoteWireKeys.name: fn[RemoteWireKeys.name],
      RemoteWireKeys.description: fn[RemoteWireKeys.description],
      RemoteWireKeys.inputSchema: fn[RemoteWireKeys.parameters],
    };
  }

  static List<Map<String, Object?>> get geminiFunctionDeclarations =>
      <Map<String, Object?>>[
        for (final Map<String, Object?> tool in openAiTools)
          _toGeminiFunctionDeclaration(tool),
      ];

  static List<Map<String, Object?>> filterGeminiFunctionDeclarations(
    Set<String>? enabledTools,
  ) =>
      <Map<String, Object?>>[
        for (final Map<String, Object?> tool in filterOpenAiTools(enabledTools))
          _toGeminiFunctionDeclaration(tool),
      ];

  static Map<String, Object?> _toGeminiFunctionDeclaration(
    Map<String, Object?> tool,
  ) {
    final Map<String, Object?> fn =
        tool[RemoteWireKeys.function] as Map<String, Object?>;
    return <String, Object?>{
      RemoteWireKeys.name: fn[RemoteWireKeys.name],
      RemoteWireKeys.description: fn[RemoteWireKeys.description],
      RemoteWireKeys.parameters: fn[RemoteWireKeys.parameters],
    };
  }
}

/// Multi-provider URL, header, multimodal payload, and SSE decoders for [RemoteBackendService].
abstract final class RemoteProviderWireCodec {
  static const String anthropicMessagesRoute =
      RemoteWireEndpoints.anthropicMessagesRoute;
  static const String anthropicVersion = RemoteWireEndpoints.anthropicVersion;

  static String _requireExplicitWireModel(
    String? rawModel,
    RemoteProviderDialect dialect,
  ) {
    final String? normalized =
        RemoteBackendProtocol.normalizeWireModelId(rawModel);
    if (normalized == null || normalized.isEmpty) {
      throw ArgumentError.value(
        rawModel,
        RemoteWireValues.modelOverrideArgName,
        'An explicit remote model ID is required for ${dialect.displayLabel} requests '
        '(configure a remote default model in Settings or pass a model override).',
      );
    }
    return normalized;
  }

  /// Joins [normalizedBaseUrl] and [route] without duplicating `/v1` or `/v1beta` segments.
  static Uri resolveRouteUri(String normalizedBaseUrl, String route) {
    final String cleanBase =
        RemoteBackendProtocol.normalizeBaseUrl(normalizedBaseUrl);
    String cleanRoute = route.startsWith(RemoteBackendProtocol.slashSeparator)
        ? route
        : '${RemoteBackendProtocol.slashSeparator}$route';
    if (cleanBase.endsWith(RemoteWireEndpoints.v1Segment) &&
        cleanRoute.startsWith(RemoteWireEndpoints.v1Prefix)) {
      cleanRoute = cleanRoute.substring(RemoteWireEndpoints.v1Segment.length);
    } else if (cleanBase.endsWith(RemoteWireEndpoints.v1BetaSegment) &&
        cleanRoute == RemoteBackendProtocol.modelsRoute) {
      cleanRoute = RemoteWireEndpoints.modelsRouteSuffix;
    } else if (cleanBase.endsWith(RemoteWireEndpoints.v1BetaSegment) &&
        cleanRoute.startsWith(RemoteWireEndpoints.v1BetaPrefix)) {
      cleanRoute =
          cleanRoute.substring(RemoteWireEndpoints.v1BetaSegment.length);
    }
    return Uri.parse('$cleanBase$cleanRoute');
  }

  /// Builds the Gemini `:streamGenerateContent?alt=sse` endpoint URI.
  ///
  /// Throws [ArgumentError] when [rawModel] is null or blank so requests never
  /// silently fall back to a hardcoded commercial cloud model name.
  static Uri buildGeminiStreamUri(String normalizedBaseUrl, String? rawModel) {
    String cleanBase =
        RemoteBackendProtocol.normalizeBaseUrl(normalizedBaseUrl);
    if (!cleanBase.endsWith(RemoteWireEndpoints.v1BetaSegment) &&
        !cleanBase.contains(RemoteWireEndpoints.v1Segment)) {
      cleanBase = '$cleanBase${RemoteWireEndpoints.v1BetaSegment}';
    }
    String model =
        _requireExplicitWireModel(rawModel, RemoteProviderDialect.gemini);
    if (model
        .toLowerCase()
        .startsWith(RemoteWireEndpoints.geminiModelResourcePrefix)) {
      model = model
          .substring(RemoteWireEndpoints.geminiModelResourcePrefix.length)
          .trim();
    }
    if (model.isEmpty) {
      throw ArgumentError.value(
        rawModel,
        RemoteWireValues.modelOverrideArgName,
        'An explicit remote model ID is required for '
        '${RemoteProviderDialect.gemini.displayLabel} requests.',
      );
    }
    return Uri.parse(
      '$cleanBase${RemoteWireEndpoints.geminiModelsSegment}'
      '${Uri.encodeComponent(model)}'
      '${RemoteWireEndpoints.geminiStreamGenerateContentSuffix}',
    );
  }

  /// Builds dialect-appropriate auth & content-type headers without CORS-breaking `x-flm-*` headers on cloud hosts.
  static Map<String, String> buildHeaders({
    required RemoteProviderDialect dialect,
    required String bearerToken,
    bool isSse = false,
  }) {
    final String cleanToken = bearerToken.trim();
    final Map<String, String> headers = <String, String>{
      RemoteHttpHeaders.contentType: RemoteMimeTypes.applicationJson,
      RemoteHttpHeaders.accept: isSse
          ? RemoteHttpHeaders.acceptSsePreferred
          : RemoteHttpHeaders.acceptJsonPreferred,
    };
    switch (dialect) {
      case RemoteProviderDialect.anthropic:
        headers[RemoteHttpHeaders.anthropicVersion] = anthropicVersion;
        if (kIsWeb) {
          headers[RemoteHttpHeaders.anthropicDirectBrowserAccess] =
              RemoteHttpHeaders.trueLiteral;
        }
        if (cleanToken.isNotEmpty) {
          headers[RemoteHttpHeaders.anthropicApiKey] = cleanToken;
        }
      case RemoteProviderDialect.gemini:
        if (cleanToken.isNotEmpty) {
          headers[RemoteHttpHeaders.geminiApiKey] = cleanToken;
        }
      case RemoteProviderDialect.flmServe:
      case RemoteProviderDialect.openAiCloud:
        if (cleanToken.isNotEmpty) {
          headers[RemoteHttpHeaders.authorization] =
              '${RemoteHttpHeaders.bearerPrefix}$cleanToken';
        }
    }
    return headers;
  }

  static String formatPromptWithLineComments(
    String text,
    List<LineCommentAnchor> lineComments,
  ) =>
      LineReviewComment.injectWireAnchorsIfMissing(text, lineComments);

  /// Builds the request payload for OpenAI / `flm-serve` `/v1/chat/completions`.
  ///
  /// Throws [ArgumentError] when [dialect] is a third-party OpenAI-compatible
  /// cloud endpoint (`!dialect.isFlmServe`) and [modelOverride] is null or blank.
  static Map<String, Object?> buildOpenAiPayload({
    required RemoteProviderDialect dialect,
    required List<RemoteHistoryMessage> history,
    String? modelOverride,
    SamplingParameters? sampling,
    bool includeTools = false,
    bool? enableThinking,
    String? systemPrompt,
    Set<String>? enabledTools,
  }) {
    final String? model = dialect.isFlmServe
        ? RemoteBackendProtocol.normalizeWireModelId(modelOverride)
        : _requireExplicitWireModel(
            modelOverride,
            RemoteProviderDialect.openAiCloud,
          );
    final String? cleanSystem = systemPrompt?.trim();
    final List<Map<String, Object?>> wireMessages = <Map<String, Object?>>[
      if (cleanSystem != null && cleanSystem.isNotEmpty)
        <String, Object?>{
          RemoteWireKeys.role: RemoteWireValues.roleSystem,
          RemoteWireKeys.content: cleanSystem,
        },
      for (final RemoteHistoryMessage m in history) _toOpenAiWireMessage(m),
    ];
    final List<Map<String, Object?>> filteredTools =
        includeTools && !dialect.isFlmServe
            ? RemoteClientToolDefinitions.filterOpenAiTools(enabledTools)
            : const <Map<String, Object?>>[];
    return <String, Object?>{
      if (model != null && model.isNotEmpty) RemoteWireKeys.model: model,
      RemoteWireKeys.messages: wireMessages,
      RemoteWireKeys.stream: true,
      if (dialect.isFlmServe)
        RemoteWireKeys.enableThinking: enableThinking ?? true,
      RemoteWireKeys.temperature:
          sampling?.temperature ?? ConfigSamplingSectionDto.defaultTemperature,
      RemoteWireKeys.topP:
          sampling?.topP ?? ConfigSamplingSectionDto.defaultTopP,
      if (dialect.isFlmServe && sampling?.topK != null)
        RemoteWireKeys.topK: sampling!.topK,
      if (sampling?.maxOutputTokens != null)
        RemoteWireKeys.maxTokens: sampling!.maxOutputTokens,
      if (sampling?.seed != null) RemoteWireKeys.seed: sampling!.seed,
      if (filteredTools.isNotEmpty) RemoteWireKeys.tools: filteredTools,
    };
  }

  static bool _isTextLikeAttachment(String lowerMime, String filename) {
    final String cleanMime =
        lowerMime.split(RemoteMimeTypes.parameterSeparator).first.trim();
    if (cleanMime.startsWith(RemoteMimeTypes.textPrefix) ||
        RemoteMimeTypes.exactTextLikeMimes.contains(cleanMime) ||
        RemoteMimeTypes.structuredTextSuffixes.any(cleanMime.endsWith)) {
      return true;
    }
    final String lowerName = filename.trim().toLowerCase();
    final int dot = lowerName.lastIndexOf(RemoteMimeTypes.extensionDot);
    if (dot >= 0) {
      final String ext = lowerName.substring(dot);
      if (RemoteMimeTypes.textLikeExtensions.contains(ext)) {
        return true;
      }
    }
    return false;
  }

  static String _resolveOpenAiAudioFormat(String lowerMime, String filename) {
    final String cleanMime =
        lowerMime.split(RemoteMimeTypes.parameterSeparator).first.trim();
    final String lowerName = filename.trim().toLowerCase();
    final RemoteOpenAiAudioFormat? matched =
        RemoteOpenAiAudioFormat.tryFromMimeOrFilename(cleanMime, lowerName);
    if (matched != null) {
      return matched.wireName;
    }
    if (cleanMime.startsWith(RemoteMimeTypes.audioPrefix)) {
      String sub =
          cleanMime.substring(RemoteMimeTypes.audioPrefix.length).trim();
      if (sub.startsWith(RemoteMimeTypes.experimentalSubtypePrefix)) {
        sub = sub.substring(RemoteMimeTypes.experimentalSubtypePrefix.length);
      }
      if (sub.isNotEmpty) {
        return sub;
      }
    }
    return RemoteOpenAiAudioFormat.mp3.wireName;
  }

  static Map<Object?, Object?> _decodeToolArgumentsObject(
    String argumentsJson,
  ) {
    try {
      final Object? decoded = jsonDecode(argumentsJson);
      return decoded is Map<Object?, Object?>
          ? decoded
          : const <String, Object?>{};
    } on FormatException {
      return <String, Object?>{RemoteWireKeys.raw: argumentsJson};
    }
  }

  static Map<String, Object?> _toOpenAiWireMessage(RemoteHistoryMessage msg) {
    if (msg.role == RemoteHistoryRole.tool) {
      return <String, Object?>{
        RemoteWireKeys.role: RemoteHistoryRole.tool.wireName,
        RemoteWireKeys.toolCallId:
            msg.toolCallId ?? RemoteWireValues.defaultOpenAiToolCallId,
        RemoteWireKeys.content: msg.content,
      };
    }
    if (msg.role == RemoteHistoryRole.assistant && msg.toolCalls.isNotEmpty) {
      return <String, Object?>{
        RemoteWireKeys.role: RemoteHistoryRole.assistant.wireName,
        if (msg.content.isNotEmpty) RemoteWireKeys.content: msg.content,
        RemoteWireKeys.toolCalls: <Map<String, Object?>>[
          for (final RemoteRecordedToolCall tc in msg.toolCalls)
            <String, Object?>{
              RemoteWireKeys.id: tc.id,
              RemoteWireKeys.type: RemoteWireValues.toolTypeFunction,
              RemoteWireKeys.function: <String, Object?>{
                RemoteWireKeys.name: tc.name,
                RemoteWireKeys.arguments: tc.argumentsJson,
              },
            },
        ],
      };
    }
    final String effectiveText =
        formatPromptWithLineComments(msg.content, msg.lineComments);
    if (msg.attachments.isEmpty) {
      return <String, Object?>{
        RemoteWireKeys.role: msg.role.wireName,
        RemoteWireKeys.content: effectiveText,
      };
    }
    final List<Map<String, Object?>> parts = <Map<String, Object?>>[];
    if (effectiveText.isNotEmpty) {
      parts.add(<String, Object?>{
        RemoteWireKeys.type: RemoteOpenAiContentPartType.text.wireName,
        RemoteWireKeys.text: effectiveText,
      });
    }
    for (final AttachmentRef att in msg.attachments) {
      final Uint8List? bytes =
          AttachmentStoreService.instance.tryGetBytesForRef(att);
      if (bytes == null || bytes.isEmpty) continue;
      final String b64 = base64Encode(bytes);
      final String mime = att.mimeType.toLowerCase();
      if (mime.startsWith(RemoteMimeTypes.imagePrefix)) {
        parts.add(<String, Object?>{
          RemoteWireKeys.type: RemoteOpenAiContentPartType.imageUrl.wireName,
          RemoteWireKeys.imageUrl: <String, Object?>{
            RemoteWireKeys.url:
                RemoteWireValues.formatDataUri(att.mimeType, b64),
          },
        });
      } else if (mime.startsWith(RemoteMimeTypes.videoPrefix)) {
        parts.add(<String, Object?>{
          RemoteWireKeys.type: RemoteOpenAiContentPartType.videoUrl.wireName,
          RemoteWireKeys.videoUrl: <String, Object?>{
            RemoteWireKeys.url:
                RemoteWireValues.formatDataUri(att.mimeType, b64),
          },
        });
      } else if (mime.startsWith(RemoteMimeTypes.audioPrefix)) {
        final String fmt = _resolveOpenAiAudioFormat(mime, att.name);
        parts.add(<String, Object?>{
          RemoteWireKeys.type: RemoteOpenAiContentPartType.inputAudio.wireName,
          RemoteWireKeys.inputAudio: <String, Object?>{
            RemoteWireKeys.data: b64,
            RemoteWireKeys.format: fmt,
          },
        });
      } else {
        parts.add(<String, Object?>{
          RemoteWireKeys.type: RemoteOpenAiContentPartType.file.wireName,
          RemoteWireKeys.file: <String, Object?>{
            RemoteWireKeys.filename: att.name,
            RemoteWireKeys.fileData:
                RemoteWireValues.formatDataUri(att.mimeType, b64),
          },
        });
      }
    }
    return <String, Object?>{
      RemoteWireKeys.role: msg.role.wireName,
      RemoteWireKeys.content: parts.isEmpty ? effectiveText : parts,
    };
  }

  /// Builds the request payload for Anthropic `/v1/messages`.
  ///
  /// Throws [ArgumentError] when [modelOverride] is null or blank so requests
  /// never silently fall back to a hardcoded commercial cloud model name.
  static Map<String, Object?> buildAnthropicPayload({
    required List<RemoteHistoryMessage> history,
    String? modelOverride,
    SamplingParameters? sampling,
    bool includeTools = true,
    String? systemPrompt,
    bool? enableThinking,
    int? reasoningBudget,
    Set<String>? enabledTools,
  }) {
    final String model = _requireExplicitWireModel(
        modelOverride, RemoteProviderDialect.anthropic);
    final List<Map<String, Object?>> wireMessages = <Map<String, Object?>>[];
    for (final RemoteHistoryMessage m in history) {
      final String wireRole = m.role == RemoteHistoryRole.assistant
          ? RemoteHistoryRole.assistant.wireName
          : RemoteHistoryRole.user.wireName;
      final List<Map<String, Object?>> blocks = _toAnthropicBlocks(m);
      if (blocks.isEmpty) continue;
      if (wireMessages.isNotEmpty &&
          wireMessages.last[RemoteWireKeys.role] == wireRole) {
        final List<Map<String, Object?>> prevBlocks = wireMessages
            .last[RemoteWireKeys.content] as List<Map<String, Object?>>;
        prevBlocks.addAll(blocks);
      } else {
        wireMessages.add(<String, Object?>{
          RemoteWireKeys.role: wireRole,
          RemoteWireKeys.content: blocks,
        });
      }
    }
    final String? cleanSystem = systemPrompt?.trim();
    // Dart RemoteHistoryMessage does not preserve signed Anthropic thinking/redacted_thinking
    // blocks across prior assistant tool_use turns; disable thinking on follow-up tool steps
    // to match Rust anthropic.rs and avoid Anthropic HTTP 400.
    final bool hasPriorAssistantToolUse = history.any(
      (RemoteHistoryMessage m) =>
          m.role == RemoteHistoryRole.assistant && m.toolCalls.isNotEmpty,
    );
    final bool thinkingEnabled =
        enableThinking == true && !hasPriorAssistantToolUse;
    int maxTokens =
        sampling?.maxOutputTokens ?? ConfigSamplingSectionDto.defaultOutputCap;
    Map<String, Object?>? thinkingPayload;
    if (thinkingEnabled) {
      final int requestedBudget = reasoningBudget ??
          RemoteWireProtocolConstants.anthropicDefaultThinkingBudgetTokens;
      final int budgetTokens = requestedBudget <
              RemoteWireProtocolConstants.anthropicMinThinkingBudgetTokens
          ? RemoteWireProtocolConstants.anthropicMinThinkingBudgetTokens
          : requestedBudget;
      if (maxTokens <= budgetTokens) {
        maxTokens = budgetTokens +
            RemoteWireProtocolConstants.anthropicMinThinkingBudgetTokens;
      }
      thinkingPayload = <String, Object?>{
        RemoteWireKeys.type: RemoteWireValues.anthropicThinkingEnabled,
        RemoteWireKeys.budgetTokens: budgetTokens,
      };
    }
    final List<Map<String, Object?>> filteredTools = includeTools
        ? RemoteClientToolDefinitions.filterAnthropicTools(enabledTools)
        : const <Map<String, Object?>>[];
    return <String, Object?>{
      RemoteWireKeys.model: model,
      RemoteWireKeys.maxTokens: maxTokens,
      RemoteWireKeys.stream: true,
      if (cleanSystem != null && cleanSystem.isNotEmpty)
        RemoteWireKeys.system: cleanSystem,
      RemoteWireKeys.messages: wireMessages,
      if (thinkingPayload != null) RemoteWireKeys.thinking: thinkingPayload,
      // Claude 4.x rejects simultaneous temperature + top_p; emit only temperature (+ optional top_k),
      // matching Rust anthropic.rs.
      if (!thinkingEnabled && sampling != null) ...<String, Object?>{
        RemoteWireKeys.temperature: sampling.temperature,
        if (sampling.topK != null) RemoteWireKeys.topK: sampling.topK,
      },
      if (filteredTools.isNotEmpty) RemoteWireKeys.tools: filteredTools,
    };
  }

  static List<Map<String, Object?>> _toAnthropicBlocks(RemoteHistoryMessage m) {
    if (m.role == RemoteHistoryRole.tool) {
      return <Map<String, Object?>>[
        <String, Object?>{
          RemoteWireKeys.type:
              RemoteAnthropicContentBlockType.toolResult.wireName,
          RemoteWireKeys.toolUseId:
              m.toolCallId ?? RemoteWireValues.defaultAnthropicToolUseId,
          RemoteWireKeys.content: m.content,
        },
      ];
    }
    final List<Map<String, Object?>> blocks = <Map<String, Object?>>[];
    for (final AttachmentRef att in m.attachments) {
      final Uint8List? bytes =
          AttachmentStoreService.instance.tryGetBytesForRef(att);
      if (bytes == null || bytes.isEmpty) continue;
      final String mime = att.mimeType.toLowerCase();
      if (mime.startsWith(RemoteMimeTypes.imagePrefix)) {
        blocks.add(<String, Object?>{
          RemoteWireKeys.type: RemoteAnthropicContentBlockType.image.wireName,
          RemoteWireKeys.source: <String, Object?>{
            RemoteWireKeys.type: RemoteWireValues.sourceTypeBase64,
            RemoteWireKeys.mediaType: att.mimeType,
            RemoteWireKeys.data: base64Encode(bytes),
          },
        });
      } else if (mime == RemoteMimeTypes.applicationPdf) {
        blocks.add(<String, Object?>{
          RemoteWireKeys.type:
              RemoteAnthropicContentBlockType.document.wireName,
          RemoteWireKeys.source: <String, Object?>{
            RemoteWireKeys.type: RemoteWireValues.sourceTypeBase64,
            RemoteWireKeys.mediaType: att.mimeType,
            RemoteWireKeys.data: base64Encode(bytes),
          },
        });
      } else if (_isTextLikeAttachment(mime, att.name)) {
        final String decoded = utf8.decode(bytes, allowMalformed: true);
        blocks.add(<String, Object?>{
          RemoteWireKeys.type: RemoteAnthropicContentBlockType.text.wireName,
          RemoteWireKeys.text:
              RemoteWireValues.formatAnthropicTextAttachment(att.name, decoded),
        });
      } else {
        blocks.add(<String, Object?>{
          RemoteWireKeys.type: RemoteAnthropicContentBlockType.text.wireName,
          RemoteWireKeys.text:
              RemoteWireValues.formatAnthropicUnsupportedAttachment(
            att.name,
            att.mimeType,
          ),
        });
      }
    }
    final String text = formatPromptWithLineComments(m.content, m.lineComments);
    if (text.isNotEmpty) {
      blocks.add(<String, Object?>{
        RemoteWireKeys.type: RemoteAnthropicContentBlockType.text.wireName,
        RemoteWireKeys.text: text,
      });
    }
    for (final RemoteRecordedToolCall tc in m.toolCalls) {
      blocks.add(<String, Object?>{
        RemoteWireKeys.type: RemoteAnthropicContentBlockType.toolUse.wireName,
        RemoteWireKeys.id: tc.id,
        RemoteWireKeys.name: tc.name,
        RemoteWireKeys.input: _decodeToolArgumentsObject(tc.argumentsJson),
      });
    }
    return blocks;
  }

  static String _extractBareGeminiSlug(String modelId) {
    String bare = modelId.trim();
    final int slashIdx = bare.lastIndexOf(RemoteBackendProtocol.slashSeparator);
    if (slashIdx >= 0) {
      bare = bare.substring(slashIdx + 1);
    }
    final int colonIdx = bare.indexOf(RemoteWireValues.modelVariantSeparator);
    if (colonIdx >= 0) {
      bare = bare.substring(0, colonIdx);
    }
    return bare.trim().toLowerCase();
  }

  /// Returns `true` when [modelId] identifies a Gemini thinking-capable family
  /// (`gemini-2.5*`, `gemini-3*`, or `*-thinking*`), matching Rust `remote_wire.rs`.
  static bool isGeminiThinkingCapableSlug(String modelId) {
    final String bare = _extractBareGeminiSlug(modelId);
    return bare.startsWith(RemoteWireValues.gemini25FamilyPrefix) ||
        bare.startsWith(RemoteWireValues.gemini3FamilyPrefix) ||
        bare.contains(RemoteWireValues.geminiThinkingToken);
  }

  /// Returns `true` when [modelId] identifies a Gemini model where `thinkingBudget: 0`
  /// is rejected (`gemini-2.5-pro*`, `gemini-3*`, or thinking-capable `*-pro*`), matching Rust `remote_wire.rs`.
  static bool isGeminiThinkingMandatorySlug(String modelId) {
    final String bare = _extractBareGeminiSlug(modelId);
    return bare.startsWith(RemoteWireValues.gemini25ProFamilyPrefix) ||
        bare.startsWith(RemoteWireValues.gemini3FamilyPrefix) ||
        (isGeminiThinkingCapableSlug(bare) &&
            bare.contains(RemoteWireValues.geminiProVariantToken));
  }

  /// Builds the request payload for Gemini `:streamGenerateContent?alt=sse`.
  static Map<String, Object?> buildGeminiPayload({
    required List<RemoteHistoryMessage> history,
    String? modelOverride,
    SamplingParameters? sampling,
    bool includeTools = true,
    String? systemPrompt,
    bool? enableThinking,
    int? reasoningBudget,
    Set<String>? enabledTools,
  }) {
    final List<Map<String, Object?>> contents = <Map<String, Object?>>[];
    for (final RemoteHistoryMessage m in history) {
      final String wireRole = m.role == RemoteHistoryRole.assistant
          ? RemoteGeminiRole.model.wireName
          : RemoteGeminiRole.user.wireName;
      final List<Map<String, Object?>> parts = _toGeminiParts(m);
      if (parts.isEmpty) continue;
      if (contents.isNotEmpty &&
          contents.last[RemoteWireKeys.role] == wireRole) {
        (contents.last[RemoteWireKeys.parts] as List<Map<String, Object?>>)
            .addAll(parts);
      } else {
        contents.add(<String, Object?>{
          RemoteWireKeys.role: wireRole,
          RemoteWireKeys.parts: parts,
        });
      }
    }
    final String? cleanSystem = systemPrompt?.trim();
    final String normalizedModel =
        (modelOverride ?? RemoteWireValues.emptyText).trim();
    final bool isGenericGeminiAlias = normalizedModel.isEmpty ||
        normalizedModel.toLowerCase() ==
            RemoteWireValues.geminiGenericModelAlias;
    final bool thinkingCapable =
        !isGenericGeminiAlias && isGeminiThinkingCapableSlug(normalizedModel);
    final bool mandatoryThinking =
        !isGenericGeminiAlias && isGeminiThinkingMandatorySlug(normalizedModel);
    final Map<String, Object?>? thinkingConfig = switch (enableThinking) {
      true => (thinkingCapable || isGenericGeminiAlias)
          ? <String, Object?>{
              RemoteWireKeys.includeThoughts: true,
              if (reasoningBudget != null && reasoningBudget > 0)
                RemoteWireKeys.thinkingBudget: reasoningBudget,
            }
          : null,
      false =>
        (mandatoryThinking || (!thinkingCapable && !isGenericGeminiAlias))
            ? null
            : <String, Object?>{
                RemoteWireKeys.includeThoughts: false,
                RemoteWireKeys.thinkingBudget:
                    RemoteWireProtocolConstants.geminiDisabledThinkingBudget,
              },
      null => thinkingCapable
          ? <String, Object?>{
              RemoteWireKeys.includeThoughts: true,
              RemoteWireKeys.thinkingBudget:
                  RemoteWireProtocolConstants.geminiDynamicThinkingBudget,
            }
          : null,
    };
    final List<Map<String, Object?>> filteredDecls = includeTools
        ? RemoteClientToolDefinitions.filterGeminiFunctionDeclarations(
            enabledTools,
          )
        : const <Map<String, Object?>>[];
    return <String, Object?>{
      if (cleanSystem != null && cleanSystem.isNotEmpty)
        RemoteWireKeys.systemInstruction: <String, Object?>{
          RemoteWireKeys.parts: <Map<String, Object?>>[
            <String, Object?>{RemoteWireKeys.text: cleanSystem},
          ],
        },
      RemoteWireKeys.contents: contents,
      RemoteWireKeys.generationConfig: <String, Object?>{
        RemoteWireKeys.temperature: sampling?.temperature ??
            ConfigSamplingSectionDto.defaultTemperature,
        RemoteWireKeys.geminiTopP:
            sampling?.topP ?? ConfigSamplingSectionDto.defaultTopP,
        if (sampling?.topK != null) RemoteWireKeys.geminiTopK: sampling!.topK,
        if (sampling?.maxOutputTokens != null)
          RemoteWireKeys.maxOutputTokens: sampling!.maxOutputTokens,
        if (sampling?.seed != null) RemoteWireKeys.seed: sampling!.seed,
        if (thinkingConfig != null)
          RemoteWireKeys.thinkingConfig: thinkingConfig,
      },
      if (filteredDecls.isNotEmpty)
        RemoteWireKeys.tools: <Map<String, Object?>>[
          <String, Object?>{
            RemoteWireKeys.functionDeclarations: filteredDecls,
          },
        ],
    };
  }

  static List<Map<String, Object?>> _toGeminiParts(RemoteHistoryMessage m) {
    if (m.role == RemoteHistoryRole.tool) {
      return <Map<String, Object?>>[
        <String, Object?>{
          RemoteWireKeys.functionResponse: <String, Object?>{
            RemoteWireKeys.name:
                m.toolName ?? RemoteWireValues.defaultGeminiToolName,
            RemoteWireKeys.response: <String, Object?>{
              RemoteWireKeys.output: m.content,
            },
          },
        },
      ];
    }
    final List<Map<String, Object?>> parts = <Map<String, Object?>>[];
    for (final AttachmentRef att in m.attachments) {
      final Uint8List? bytes =
          AttachmentStoreService.instance.tryGetBytesForRef(att);
      if (bytes == null || bytes.isEmpty) continue;
      parts.add(<String, Object?>{
        RemoteWireKeys.inlineData: <String, Object?>{
          RemoteWireKeys.mimeType: att.mimeType,
          RemoteWireKeys.data: base64Encode(bytes),
        },
      });
    }
    final String text = formatPromptWithLineComments(m.content, m.lineComments);
    if (text.isNotEmpty) {
      parts.add(<String, Object?>{RemoteWireKeys.text: text});
    }
    for (final RemoteRecordedToolCall tc in m.toolCalls) {
      parts.add(<String, Object?>{
        RemoteWireKeys.functionCall: <String, Object?>{
          RemoteWireKeys.name: tc.name,
          RemoteWireKeys.args: _decodeToolArgumentsObject(tc.argumentsJson),
        },
      });
    }
    return parts;
  }

  /// Decodes an Anthropic `/v1/messages` SSE JSON payload into [RemoteSseDelta].
  static RemoteSseDelta decodeAnthropicChunk(String jsonStr) {
    final Object? parsed = jsonDecode(
      RemoteBackendProtocol.normalizeSseDataPayload(jsonStr),
    );
    if (parsed is! Map<String, Object?>) {
      throw FormatException(
        RemoteWireValues.anthropicChunkNotObjectError,
        jsonStr,
      );
    }
    final RemoteAnthropicSseEventType? eventType =
        RemoteAnthropicSseEventType.tryFromWire(
      (parsed[RemoteWireKeys.type] ?? RemoteWireValues.emptyText).toString(),
    );
    if (eventType == null) {
      return const RemoteSseDelta(reasoning: null, content: null);
    }
    return switch (eventType) {
      RemoteAnthropicSseEventType.error => _decodeAnthropicError(parsed),
      RemoteAnthropicSseEventType.messageStart =>
        _decodeAnthropicMessageStart(parsed),
      RemoteAnthropicSseEventType.contentBlockStart =>
        _decodeAnthropicContentBlockStart(parsed),
      RemoteAnthropicSseEventType.contentBlockDelta =>
        _decodeAnthropicContentBlockDelta(parsed),
      RemoteAnthropicSseEventType.messageDelta =>
        _decodeAnthropicMessageDelta(parsed),
      RemoteAnthropicSseEventType.messageStop => const RemoteSseDelta(
          reasoning: null,
          content: null,
          finishReason: RemoteWireValues.finishReasonStop,
          isStreamTerminal: true,
        ),
    };
  }

  static RemoteSseDelta _decodeAnthropicError(Map<String, Object?> parsed) {
    final Object? err = parsed[RemoteWireKeys.error];
    final String msg = err is Map<Object?, Object?>
        ? (err[RemoteWireKeys.message] ?? err.toString()).toString()
        : (err?.toString() ?? RemoteWireValues.defaultAnthropicApiError);
    return RemoteSseDelta(reasoning: null, content: null, errorMessage: msg);
  }

  static RemoteSseDelta _decodeAnthropicMessageStart(
    Map<String, Object?> parsed,
  ) {
    final Object? msg = parsed[RemoteWireKeys.message];
    final String? compId =
        msg is Map<Object?, Object?> ? msg[RemoteWireKeys.id] as String? : null;
    final Object? usage =
        msg is Map<Object?, Object?> ? msg[RemoteWireKeys.usage] : null;
    final int? inTokens = usage is Map<Object?, Object?>
        ? (usage[RemoteWireKeys.inputTokens] as num?)?.toInt()
        : null;
    return RemoteSseDelta(
      reasoning: null,
      content: null,
      completionId: compId,
      promptTokens: inTokens,
    );
  }

  static RemoteSseDelta _decodeAnthropicContentBlockStart(
    Map<String, Object?> parsed,
  ) {
    final int idx = (parsed[RemoteWireKeys.index] as num?)?.toInt() ?? 0;
    final Object? block = parsed[RemoteWireKeys.contentBlock];
    if (block is Map<Object?, Object?>) {
      final Object? rawBlockType = block[RemoteWireKeys.type];
      if (rawBlockType is String &&
          RemoteAnthropicContentBlockType.tryFromWire(rawBlockType) ==
              RemoteAnthropicContentBlockType.toolUse) {
        return RemoteSseDelta(
          reasoning: null,
          content: null,
          toolCallDeltas: <RemoteStreamedToolCallDelta>[
            RemoteStreamedToolCallDelta(
              index: idx,
              id: block[RemoteWireKeys.id] as String?,
              name: block[RemoteWireKeys.name] as String?,
            ),
          ],
        );
      }
    }
    return const RemoteSseDelta(reasoning: null, content: null);
  }

  static RemoteSseDelta _decodeAnthropicContentBlockDelta(
    Map<String, Object?> parsed,
  ) {
    final int idx = (parsed[RemoteWireKeys.index] as num?)?.toInt() ?? 0;
    final Object? delta = parsed[RemoteWireKeys.delta];
    if (delta is! Map<Object?, Object?>) {
      return const RemoteSseDelta(reasoning: null, content: null);
    }
    final RemoteAnthropicDeltaType? deltaType =
        RemoteAnthropicDeltaType.tryFromWire(
      (delta[RemoteWireKeys.type] ?? RemoteWireValues.emptyText).toString(),
    );
    if (deltaType == null) {
      return const RemoteSseDelta(reasoning: null, content: null);
    }
    return switch (deltaType) {
      RemoteAnthropicDeltaType.textDelta => RemoteSseDelta(
          reasoning: null,
          content: delta[RemoteWireKeys.text] as String?,
        ),
      RemoteAnthropicDeltaType.thinkingDelta => RemoteSseDelta(
          reasoning: delta[RemoteWireKeys.thinking] as String?,
          content: null,
        ),
      RemoteAnthropicDeltaType.inputJsonDelta => RemoteSseDelta(
          reasoning: null,
          content: null,
          toolCallDeltas: <RemoteStreamedToolCallDelta>[
            RemoteStreamedToolCallDelta(
              index: idx,
              argumentsFragment: delta[RemoteWireKeys.partialJson] as String?,
            ),
          ],
        ),
    };
  }

  static RemoteSseDelta _decodeAnthropicMessageDelta(
    Map<String, Object?> parsed,
  ) {
    final Object? delta = parsed[RemoteWireKeys.delta];
    final String? stopReason = delta is Map<Object?, Object?>
        ? delta[RemoteWireKeys.stopReason] as String?
        : null;
    return RemoteSseDelta(
      reasoning: null,
      content: null,
      finishReason: stopReason,
    );
  }

  /// Decodes a Gemini `:streamGenerateContent?alt=sse` JSON payload into [RemoteSseDelta].
  ///
  /// Uses [stepIndex] and step-scoped [allocateToolIndex] so multiple `functionCall` SSE frames
  /// within one agent step never overwrite slot `0` and tool call IDs never collide across steps.
  static RemoteSseDelta decodeGeminiChunk(
    String jsonStr, {
    int stepIndex = 0,
    int Function()? allocateToolIndex,
  }) {
    final Object? parsed = jsonDecode(
      RemoteBackendProtocol.normalizeSseDataPayload(jsonStr),
    );
    if (parsed is! Map<String, Object?>) {
      throw FormatException(
        RemoteWireValues.geminiChunkNotObjectError,
        jsonStr,
      );
    }
    final Object? err = parsed[RemoteWireKeys.error];
    if (err != null) {
      final String msg = err is Map<Object?, Object?>
          ? (err[RemoteWireKeys.message] ?? err.toString()).toString()
          : err.toString();
      return RemoteSseDelta(reasoning: null, content: null, errorMessage: msg);
    }
    final Object? usage = parsed[RemoteWireKeys.usageMetadata];
    final int? promptToks = usage is Map<Object?, Object?>
        ? (usage[RemoteWireKeys.promptTokenCount] as num?)?.toInt()
        : null;
    final Object? candidates = parsed[RemoteWireKeys.candidates];
    if (candidates is! List<Object?> || candidates.isEmpty) {
      return RemoteSseDelta(
        reasoning: null,
        content: null,
        promptTokens: promptToks,
      );
    }
    final Object? first = candidates.first;
    if (first is! Map<Object?, Object?>) {
      return RemoteSseDelta(
        reasoning: null,
        content: null,
        promptTokens: promptToks,
      );
    }
    final String? finishReason = first[RemoteWireKeys.finishReason] as String?;
    final Object? contentObj = first[RemoteWireKeys.content];
    final Object? rawParts = contentObj is Map<Object?, Object?>
        ? contentObj[RemoteWireKeys.parts]
        : null;
    final List<Object?> parts =
        rawParts is List<Object?> ? rawParts : const <Object?>[];
    final StringBuffer textBuf = StringBuffer();
    final StringBuffer reasonBuf = StringBuffer();
    final List<RemoteStreamedToolCallDelta> toolCalls =
        <RemoteStreamedToolCallDelta>[];
    int fallbackLocalIdx = 0;
    for (final Object? part in parts) {
      if (part is! Map<Object?, Object?>) continue;
      final Object? rawText = part[RemoteWireKeys.text];
      final Object? rawFunctionCall = part[RemoteWireKeys.functionCall];
      if (part[RemoteWireKeys.thought] == true && rawText is String) {
        reasonBuf.write(rawText);
      } else if (rawText is String) {
        textBuf.write(rawText);
      } else if (rawFunctionCall is Map<Object?, Object?>) {
        final String fnName =
            (rawFunctionCall[RemoteWireKeys.name] ?? RemoteWireValues.emptyText)
                .toString();
        final String argsJson = jsonEncode(
          rawFunctionCall[RemoteWireKeys.args] ?? const <String, Object?>{},
        );
        final int idx = allocateToolIndex != null
            ? allocateToolIndex()
            : fallbackLocalIdx++;
        toolCalls.add(
          RemoteStreamedToolCallDelta(
            index: idx,
            id: RemoteWireValues.geminiToolCallId(stepIndex, idx),
            name: fnName,
            argumentsFragment: argsJson,
          ),
        );
      }
    }
    return RemoteSseDelta(
      reasoning: reasonBuf.isEmpty ? null : reasonBuf.toString(),
      content: textBuf.isEmpty ? null : textBuf.toString(),
      promptTokens: promptToks,
      finishReason: finishReason,
      toolCallDeltas: toolCalls,
    );
  }
}
