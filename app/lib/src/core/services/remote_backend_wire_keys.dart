/// Strongly-typed `cloud:<provider>/` model-override prefixes mapped to provider wire dialects.
enum RemoteCloudModelPrefix {
  anthropic('cloud:anthropic/'),
  google('cloud:google/'),
  gemini('cloud:gemini/'),
  flmServe('cloud:flm_serve/');

  final String wireName;
  const RemoteCloudModelPrefix(this.wireName);

  static final Map<String, RemoteCloudModelPrefix> _byWireName =
      <String, RemoteCloudModelPrefix>{
    for (final RemoteCloudModelPrefix entry in values) entry.wireName: entry,
  };

  /// Resolves an exact wire prefix into [RemoteCloudModelPrefix], or `null` if unrecognized.
  static RemoteCloudModelPrefix? tryFromWire(String raw) => _byWireName[raw];

  /// Returns the matching [RemoteCloudModelPrefix] when [lowerModelId] starts with one.
  static RemoteCloudModelPrefix? tryMatchPrefix(String lowerModelId) {
    for (final RemoteCloudModelPrefix entry in values) {
      if (lowerModelId.startsWith(entry.wireName)) {
        return entry;
      }
    }
    return null;
  }
}

/// Strongly-typed built-in client-side tool wire names advertised to remote cloud models.
enum RemoteClientToolName {
  pwd(RemoteWireValues.toolPwd),
  listDir(RemoteWireValues.toolListDir),
  readFile(RemoteWireValues.toolReadFile),
  writeFile(RemoteWireValues.toolWriteFile),
  shell(RemoteWireValues.toolShell);

  final String wireName;
  const RemoteClientToolName(this.wireName);

  static final Map<String, RemoteClientToolName> _byWireName =
      <String, RemoteClientToolName>{
    for (final RemoteClientToolName entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [RemoteClientToolName], or `null` if unrecognized.
  static RemoteClientToolName? tryFromWire(String raw) => _byWireName[raw];
}

/// Strongly-typed OpenAI-compatible multimodal message content part `type` discriminators.
enum RemoteOpenAiContentPartType {
  text('text'),
  imageUrl('image_url'),
  videoUrl('video_url'),
  inputAudio('input_audio'),
  file('file');

  final String wireName;
  const RemoteOpenAiContentPartType(this.wireName);

  static final Map<String, RemoteOpenAiContentPartType> _byWireName =
      <String, RemoteOpenAiContentPartType>{
    for (final RemoteOpenAiContentPartType entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [RemoteOpenAiContentPartType], or `null` if unrecognized.
  static RemoteOpenAiContentPartType? tryFromWire(String raw) =>
      _byWireName[raw];
}

/// Strongly-typed OpenAI `input_audio.format` wire identifiers with ordered MIME/extension matching.
enum RemoteOpenAiAudioFormat {
  wav(
    'wav',
    mimeSubstrings: <String>[RemoteMimeTypes.audioTokenWav],
    fileExtensions: <String>[RemoteMimeTypes.extWav],
  ),
  mp3(
    'mp3',
    exactMimes: <String>[RemoteMimeTypes.audioMpeg, RemoteMimeTypes.audioMp3],
    fileExtensions: <String>[RemoteMimeTypes.extMp3],
  ),
  webm(
    'webm',
    mimeSubstrings: <String>[RemoteMimeTypes.audioTokenWebm],
    fileExtensions: <String>[RemoteMimeTypes.extWebm],
  ),
  ogg(
    'ogg',
    mimeSubstrings: <String>[
      RemoteMimeTypes.audioTokenOgg,
      RemoteMimeTypes.audioTokenOpus,
    ],
    fileExtensions: <String>[RemoteMimeTypes.extOgg, RemoteMimeTypes.extOpus],
  ),
  flac(
    'flac',
    mimeSubstrings: <String>[RemoteMimeTypes.audioTokenFlac],
    fileExtensions: <String>[RemoteMimeTypes.extFlac],
  ),
  m4a(
    'm4a',
    exactMimes: <String>[RemoteMimeTypes.audioMp4],
    mimeSubstrings: <String>[
      RemoteMimeTypes.audioTokenMp4,
      RemoteMimeTypes.audioTokenM4a,
      RemoteMimeTypes.audioTokenAac,
    ],
    fileExtensions: <String>[
      RemoteMimeTypes.extM4a,
      RemoteMimeTypes.extMp4,
      RemoteMimeTypes.extAac,
    ],
  );

  final String wireName;
  final List<String> exactMimes;
  final List<String> mimeSubstrings;
  final List<String> fileExtensions;

  const RemoteOpenAiAudioFormat(
    this.wireName, {
    this.exactMimes = const <String>[],
    this.mimeSubstrings = const <String>[],
    this.fileExtensions = const <String>[],
  });

  static final Map<String, RemoteOpenAiAudioFormat> _byWireName =
      <String, RemoteOpenAiAudioFormat>{
    for (final RemoteOpenAiAudioFormat entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [RemoteOpenAiAudioFormat], or `null` if unrecognized.
  static RemoteOpenAiAudioFormat? tryFromWire(String raw) => _byWireName[raw];

  /// Returns `true` when [cleanMime] or [lowerName] maps to this audio format.
  bool matches(String cleanMime, String lowerName) =>
      exactMimes.contains(cleanMime) ||
      mimeSubstrings.any(cleanMime.contains) ||
      fileExtensions.any(lowerName.endsWith);

  /// Matches [cleanMime] and [lowerName] against known OpenAI audio formats in priority order.
  static RemoteOpenAiAudioFormat? tryFromMimeOrFilename(
    String cleanMime,
    String lowerName,
  ) {
    for (final RemoteOpenAiAudioFormat format in values) {
      if (format.matches(cleanMime, lowerName)) {
        return format;
      }
    }
    return null;
  }
}

/// Strongly-typed Anthropic `/v1/messages` content block `type` wire discriminators.
enum RemoteAnthropicContentBlockType {
  text('text'),
  image('image'),
  document('document'),
  toolUse('tool_use'),
  toolResult('tool_result');

  final String wireName;
  const RemoteAnthropicContentBlockType(this.wireName);

  static final Map<String, RemoteAnthropicContentBlockType> _byWireName =
      <String, RemoteAnthropicContentBlockType>{
    for (final RemoteAnthropicContentBlockType entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [RemoteAnthropicContentBlockType], or `null` if unrecognized.
  static RemoteAnthropicContentBlockType? tryFromWire(String raw) =>
      _byWireName[raw];
}

/// Strongly-typed Anthropic `/v1/messages` SSE event `type` discriminators.
enum RemoteAnthropicSseEventType {
  error('error'),
  messageStart('message_start'),
  contentBlockStart('content_block_start'),
  contentBlockDelta('content_block_delta'),
  messageDelta('message_delta'),
  messageStop('message_stop');

  final String wireName;
  const RemoteAnthropicSseEventType(this.wireName);

  static final Map<String, RemoteAnthropicSseEventType> _byWireName =
      <String, RemoteAnthropicSseEventType>{
    for (final RemoteAnthropicSseEventType entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [RemoteAnthropicSseEventType], or `null` if unrecognized.
  static RemoteAnthropicSseEventType? tryFromWire(String raw) =>
      _byWireName[raw];
}

/// Strongly-typed Anthropic `content_block_delta.delta.type` wire discriminators.
enum RemoteAnthropicDeltaType {
  textDelta('text_delta'),
  thinkingDelta('thinking_delta'),
  inputJsonDelta('input_json_delta');

  final String wireName;
  const RemoteAnthropicDeltaType(this.wireName);

  static final Map<String, RemoteAnthropicDeltaType> _byWireName =
      <String, RemoteAnthropicDeltaType>{
    for (final RemoteAnthropicDeltaType entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [RemoteAnthropicDeltaType], or `null` if unrecognized.
  static RemoteAnthropicDeltaType? tryFromWire(String raw) => _byWireName[raw];
}

/// Strongly-typed Gemini `contents[].role` wire identifiers.
enum RemoteGeminiRole {
  user('user'),
  model('model');

  final String wireName;
  const RemoteGeminiRole(this.wireName);

  static final Map<String, RemoteGeminiRole> _byWireName =
      <String, RemoteGeminiRole>{
    for (final RemoteGeminiRole entry in values) entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [RemoteGeminiRole], or `null` if unrecognized.
  static RemoteGeminiRole? tryFromWire(String raw) => _byWireName[raw];
}

/// Endpoint hostnames, route segments, prefixes, and API versions for remote wire codecs.
abstract final class RemoteWireEndpoints {
  static const String anthropicHost = 'api.anthropic.com';
  static const String geminiHost = 'generativelanguage.googleapis.com';
  static const Set<String> externalOpenAiHosts = <String>{
    'api.openai.com',
    'openrouter.ai',
    'api.groq.com',
    'api.mistral.ai',
    'api.deepseek.com',
  };
  static const String openAiCompatPathSegment = '/openai';

  static const String anthropicMessagesRoute = '/v1/messages';
  static const String anthropicVersion = '2023-06-01';

  static const String v1Segment = '/v1';
  static const String v1Prefix = '/v1/';
  static const String v1BetaSegment = '/v1beta';
  static const String v1BetaPrefix = '/v1beta/';
  static const String modelsRouteSuffix = '/models';
  static const String geminiModelsSegment = '/models/';
  static const String geminiModelResourcePrefix = 'models/';
  static const String geminiStreamGenerateContentSuffix =
      ':streamGenerateContent?alt=sse';
}

/// Standard HTTP header names and values used across remote provider dialects.
abstract final class RemoteHttpHeaders {
  static const String contentType = 'Content-Type';
  static const String accept = 'Accept';
  static const String authorization = 'Authorization';
  static const String anthropicVersion = 'anthropic-version';
  static const String anthropicDirectBrowserAccess =
      'anthropic-dangerous-direct-browser-access';
  static const String anthropicApiKey = 'x-api-key';
  static const String geminiApiKey = 'x-goog-api-key';

  static const String acceptSsePreferred =
      'text/event-stream, application/json';
  static const String acceptJsonPreferred =
      'application/json, text/event-stream';
  static const String bearerPrefix = 'Bearer ';
  static const String trueLiteral = 'true';
}

/// JSON wire field keys shared across OpenAI, Anthropic, and Gemini payloads and SSE frames.
abstract final class RemoteWireKeys {
  // Shared & OpenAI request / tool / message keys
  static const String type = 'type';
  static const String function = 'function';
  static const String name = 'name';
  static const String description = 'description';
  static const String parameters = 'parameters';
  static const String properties = 'properties';
  static const String required = 'required';
  static const String path = 'path';
  static const String content = 'content';
  static const String command = 'command';
  static const String model = 'model';
  static const String messages = 'messages';
  static const String stream = 'stream';
  static const String enableThinking = 'enable_thinking';
  static const String temperature = 'temperature';
  static const String topP = 'top_p';
  static const String topK = 'top_k';
  static const String maxTokens = 'max_tokens';
  static const String seed = 'seed';
  static const String tools = 'tools';
  static const String role = 'role';
  static const String toolCallId = 'tool_call_id';
  static const String toolCalls = 'tool_calls';
  static const String id = 'id';
  static const String arguments = 'arguments';
  static const String text = 'text';
  static const String imageUrl = 'image_url';
  static const String url = 'url';
  static const String videoUrl = 'video_url';
  static const String inputAudio = 'input_audio';
  static const String data = 'data';
  static const String format = 'format';
  static const String file = 'file';
  static const String filename = 'filename';
  static const String fileData = 'file_data';
  static const String raw = 'raw';

  // Anthropic request & SSE keys
  static const String system = 'system';
  static const String budgetTokens = 'budget_tokens';
  static const String inputSchema = 'input_schema';
  static const String toolUseId = 'tool_use_id';
  static const String source = 'source';
  static const String mediaType = 'media_type';
  static const String input = 'input';
  static const String error = 'error';
  static const String message = 'message';
  static const String usage = 'usage';
  static const String inputTokens = 'input_tokens';
  static const String index = 'index';
  static const String contentBlock = 'content_block';
  static const String delta = 'delta';
  static const String thinking = 'thinking';
  static const String partialJson = 'partial_json';
  static const String stopReason = 'stop_reason';

  // Gemini request & SSE keys
  static const String systemInstruction = 'systemInstruction';
  static const String thinkingConfig = 'thinkingConfig';
  static const String includeThoughts = 'includeThoughts';
  static const String thinkingBudget = 'thinkingBudget';
  static const String contents = 'contents';
  static const String parts = 'parts';
  static const String generationConfig = 'generationConfig';
  static const String geminiTopP = 'topP';
  static const String geminiTopK = 'topK';
  static const String maxOutputTokens = 'maxOutputTokens';
  static const String functionDeclarations = 'functionDeclarations';
  static const String functionResponse = 'functionResponse';
  static const String response = 'response';
  static const String output = 'output';
  static const String inlineData = 'inlineData';
  static const String mimeType = 'mimeType';
  static const String functionCall = 'functionCall';
  static const String args = 'args';
  static const String usageMetadata = 'usageMetadata';
  static const String promptTokenCount = 'promptTokenCount';
  static const String candidates = 'candidates';
  static const String finishReason = 'finishReason';
  static const String thought = 'thought';
}

/// Canonical JSON schema values, client tool metadata, defaults, and wire formatters.
abstract final class RemoteWireValues {
  static const String emptyText = '';
  static const String roleSystem = 'system';
  static const String anthropicThinkingEnabled = 'enabled';
  static const String modelVariantSeparator = ':';
  static const String geminiGenericModelAlias = 'gemini';
  static const String gemini25FamilyPrefix = 'gemini-2.5';
  static const String gemini25ProFamilyPrefix = 'gemini-2.5-pro';
  static const String gemini3FamilyPrefix = 'gemini-3';
  static const String geminiThinkingToken = '-thinking';
  static const String geminiProVariantToken = '-pro';
  static const String toolTypeFunction = 'function';
  static const String jsonSchemaObject = 'object';
  static const String jsonSchemaString = 'string';

  static const String toolPwd = 'pwd';
  static const String toolPwdDescription =
      'Print active workspace directory path.';
  static const String toolListDir = 'list_dir';
  static const String toolListDirDescription =
      'List files and directories at path.';
  static const String toolReadFile = 'read_file';
  static const String toolReadFileDescription =
      'Read UTF-8 text file from workspace.';
  static const String toolWriteFile = 'write_file';
  static const String toolWriteFileDescription =
      'Write UTF-8 text file inside workspace.';
  static const String toolShell = 'shell';
  static const String toolShellDescription = 'Execute sandboxed shell command.';

  static const String sourceTypeBase64 = 'base64';
  static const String defaultOpenAiToolCallId = 'call_0';
  static const String defaultAnthropicToolUseId = 'toolu_0';
  static const String defaultGeminiToolName = 'tool';
  static const String finishReasonStop = 'stop';
  static const String modelOverrideArgName = 'modelOverride';
  static const String defaultAnthropicApiError = 'Anthropic API error';
  static const String anthropicChunkNotObjectError =
      'Anthropic SSE chunk is not a JSON object';
  static const String geminiChunkNotObjectError =
      'Gemini SSE chunk is not a JSON object';
  static const String geminiCallIdPrefix = 'gemini_call_';

  /// Builds a step- and index-scoped synthetic Gemini tool call ID.
  static String geminiToolCallId(int stepIndex, int toolIndex) =>
      '$geminiCallIdPrefix${stepIndex}_$toolIndex';

  /// Builds a `data:<mimeType>;base64,<base64Data>` inline media URI.
  static String formatDataUri(String mimeType, String base64Data) =>
      '${RemoteMimeTypes.dataUriPrefix}$mimeType'
      '${RemoteMimeTypes.dataUriBase64Infix}$base64Data';

  /// Wraps a decoded UTF-8 text attachment for Anthropic message blocks.
  static String formatAnthropicTextAttachment(String filename, String text) =>
      '<attachment filename="$filename">$text</attachment>';

  /// Formats the unsupported binary attachment notice for Anthropic message blocks.
  static String formatAnthropicUnsupportedAttachment(
    String filename,
    String mimeType,
  ) =>
      '[Unsupported binary attachment: $filename ($mimeType)]';
}

/// MIME prefixes, exact MIME types, audio tokens, and text file extensions for attachment encoding.
abstract final class RemoteMimeTypes {
  static const String parameterSeparator = ';';
  static const String extensionDot = '.';
  static const String dataUriPrefix = 'data:';
  static const String dataUriBase64Infix = ';base64,';
  static const String experimentalSubtypePrefix = 'x-';

  static const String textPrefix = 'text/';
  static const String imagePrefix = 'image/';
  static const String videoPrefix = 'video/';
  static const String audioPrefix = 'audio/';

  static const String applicationJson = 'application/json';
  static const String applicationPdf = 'application/pdf';
  static const String audioMpeg = 'audio/mpeg';
  static const String audioMp3 = 'audio/mp3';
  static const String audioMp4 = 'audio/mp4';

  static const String audioTokenWav = 'wav';
  static const String audioTokenWebm = 'webm';
  static const String audioTokenOgg = 'ogg';
  static const String audioTokenOpus = 'opus';
  static const String audioTokenFlac = 'flac';
  static const String audioTokenMp4 = 'mp4';
  static const String audioTokenM4a = 'm4a';
  static const String audioTokenAac = 'aac';

  static const String extWav = '.wav';
  static const String extMp3 = '.mp3';
  static const String extWebm = '.webm';
  static const String extOgg = '.ogg';
  static const String extOpus = '.opus';
  static const String extFlac = '.flac';
  static const String extM4a = '.m4a';
  static const String extMp4 = '.mp4';
  static const String extAac = '.aac';

  static const Set<String> exactTextLikeMimes = <String>{
    applicationJson,
    'application/xml',
    'application/javascript',
    'application/typescript',
    'application/x-yaml',
    'application/yaml',
    'application/toml',
    'application/sql',
  };

  static const List<String> structuredTextSuffixes = <String>['+json', '+xml'];

  static const Set<String> textLikeExtensions = <String>{
    '.txt',
    '.md',
    '.markdown',
    '.json',
    '.jsonl',
    '.csv',
    '.tsv',
    '.xml',
    '.yaml',
    '.yml',
    '.toml',
    '.ini',
    '.cfg',
    '.html',
    '.htm',
    '.css',
    '.js',
    '.mjs',
    '.ts',
    '.tsx',
    '.jsx',
    '.py',
    '.rs',
    '.dart',
    '.kt',
    '.kts',
    '.swift',
    '.go',
    '.java',
    '.c',
    '.cc',
    '.cpp',
    '.h',
    '.hpp',
    '.sh',
    '.sql',
    '.wgsl',
    '.log',
  };
}
