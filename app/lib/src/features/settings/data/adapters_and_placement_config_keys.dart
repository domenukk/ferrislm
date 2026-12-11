/// Wire keys, strongly-typed TOML schema enums, and TOML syntax tokens for
/// `ConfigAdaptersAndPlacementDto`.
library;

/// Canonical TOML key names for `[engine.placement]`, `[placement]`,
/// `[adapters]`, inline tables, and `[[placement.*]]` array-table entries.
abstract final class AdaptersPlacementTomlKeys {
  // Section-level keys
  static const String splitMode = 'split_mode';
  static const String layerRange = 'layer_range';
  static const String routingMode = 'routing_mode';
  static const String activationDtype = 'activation_dtype';
  static const String topology = 'topology';
  static const String remote = 'remote';
  static const String peers = 'peers';
  static const String controlVectors = 'control_vectors';
  static const String controlVectorLayers = 'control_vector_layers';

  // Inline-table and array-table entry keys
  static const String path = 'path';
  static const String scale = 'scale';
  static const String url = 'url';
  static const String layers = 'layers';
  static const String tokenRef = 'token_ref';
  static const String name = 'name';
  static const String slug = 'slug';
  static const String roles = 'roles';
  static const String routing = 'routing';
  static const String pipeline = 'pipeline';
  static const String mcp = 'mcp';
  static const String status = 'status';
  static const String hostedModels = 'hosted_models';

  // `[placement.peers.roles]` and inline `roles = { ... }` field keys
  static const String requestRouting = 'request_routing';
  static const String layerRangeWorker = 'layer_range_worker';
  static const String mcpTools = 'mcp_tools';
}

/// Closed set of TOML table sections recognized by
/// `ConfigAdaptersAndPlacementDto`.
enum AdaptersPlacementTomlSection {
  enginePlacement('engine.placement'),
  placement('placement'),
  adapters('adapters'),
  placementRemote('placement.remote'),
  placementPeers('placement.peers'),
  placementPeersRoles('placement.peers.roles');

  const AdaptersPlacementTomlSection(this.wireName);

  /// Canonical TOML table header name without surrounding brackets.
  final String wireName;

  static final Map<String, AdaptersPlacementTomlSection> _byWireName =
      <String, AdaptersPlacementTomlSection>{
    for (final AdaptersPlacementTomlSection entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [AdaptersPlacementTomlSection], or `null` if
  /// unrecognized.
  static AdaptersPlacementTomlSection? tryFromWire(String raw) =>
      _byWireName[raw];
}

/// Closed set of inline TOML array targets parsed into typed DTO lists.
enum AdaptersPlacementArrayTarget {
  controlVectors(AdaptersPlacementTomlKeys.controlVectors),
  remotePeers(AdaptersPlacementTomlKeys.remote),
  clusterPeers(AdaptersPlacementTomlKeys.peers);

  const AdaptersPlacementArrayTarget(this.wireName);

  /// Canonical TOML key name for this inline-array target.
  final String wireName;

  static final Map<String, AdaptersPlacementArrayTarget> _byWireName =
      <String, AdaptersPlacementArrayTarget>{
    for (final AdaptersPlacementArrayTarget entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [AdaptersPlacementArrayTarget], or `null` if
  /// unrecognized.
  static AdaptersPlacementArrayTarget? tryFromWire(String raw) =>
      _byWireName[raw];
}

/// Closed set of `(section, key)` bindings parsed and upserted across
/// `[engine.placement]`, `[placement]`, and `[adapters]`.
enum AdaptersPlacementTomlField {
  splitMode(
    AdaptersPlacementTomlSection.enginePlacement,
    AdaptersPlacementTomlKeys.splitMode,
  ),
  workerLayerRange(
    AdaptersPlacementTomlSection.placement,
    AdaptersPlacementTomlKeys.layerRange,
  ),
  routingMode(
    AdaptersPlacementTomlSection.placement,
    AdaptersPlacementTomlKeys.routingMode,
  ),
  activationDtype(
    AdaptersPlacementTomlSection.placement,
    AdaptersPlacementTomlKeys.activationDtype,
  ),
  topology(
    AdaptersPlacementTomlSection.placement,
    AdaptersPlacementTomlKeys.topology,
  ),
  remotePeers(
    AdaptersPlacementTomlSection.placement,
    AdaptersPlacementTomlKeys.remote,
    arrayTarget: AdaptersPlacementArrayTarget.remotePeers,
  ),
  clusterPeers(
    AdaptersPlacementTomlSection.placement,
    AdaptersPlacementTomlKeys.peers,
    arrayTarget: AdaptersPlacementArrayTarget.clusterPeers,
  ),
  controlVectors(
    AdaptersPlacementTomlSection.adapters,
    AdaptersPlacementTomlKeys.controlVectors,
    arrayTarget: AdaptersPlacementArrayTarget.controlVectors,
  ),
  controlVectorLayers(
    AdaptersPlacementTomlSection.adapters,
    AdaptersPlacementTomlKeys.controlVectorLayers,
  );

  const AdaptersPlacementTomlField(
    this.section,
    this.wireName, {
    this.arrayTarget,
  });

  /// Owning TOML table section.
  final AdaptersPlacementTomlSection section;

  /// Canonical TOML key name inside [section].
  final String wireName;

  /// Associated inline-array target when this field holds an inline table list.
  final AdaptersPlacementArrayTarget? arrayTarget;

  static final Map<String, AdaptersPlacementTomlField> _byWireName =
      <String, AdaptersPlacementTomlField>{
    for (final AdaptersPlacementTomlField entry in values)
      entry.wireName: entry,
  };

  static final Map<AdaptersPlacementTomlSection,
          Map<String, AdaptersPlacementTomlField>> _bySectionAndWireName =
      _buildSectionLookup();

  static Map<AdaptersPlacementTomlSection,
      Map<String, AdaptersPlacementTomlField>> _buildSectionLookup() {
    final Map<AdaptersPlacementTomlSection,
            Map<String, AdaptersPlacementTomlField>>
        map = <AdaptersPlacementTomlSection,
            Map<String, AdaptersPlacementTomlField>>{};
    for (final AdaptersPlacementTomlField entry in values) {
      map.putIfAbsent(
        entry.section,
        () => <String, AdaptersPlacementTomlField>{},
      )[entry.wireName] = entry;
    }
    return map;
  }

  /// Resolves [raw] into a typed [AdaptersPlacementTomlField], or `null` if
  /// unrecognized.
  static AdaptersPlacementTomlField? tryFromWire(String raw) =>
      _byWireName[raw];

  /// Resolves a `(section, key)` pair into a typed
  /// [AdaptersPlacementTomlField], or `null` if unrecognized.
  static AdaptersPlacementTomlField? tryFromSectionAndKey(
    AdaptersPlacementTomlSection section,
    String key,
  ) =>
      _bySectionAndWireName[section]?[key];
}

/// Closed set of `[[placement.*]]` TOML array-of-tables entry kinds.
enum AdaptersPlacementArrayTableKind {
  remote(AdaptersPlacementTomlKeys.remote),
  peers(AdaptersPlacementTomlKeys.peers);

  const AdaptersPlacementArrayTableKind(this.wireName);

  /// Canonical array-table suffix.
  final String wireName;

  static final Map<String, AdaptersPlacementArrayTableKind> _byWireName =
      <String, AdaptersPlacementArrayTableKind>{
    for (final AdaptersPlacementArrayTableKind entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [AdaptersPlacementArrayTableKind], or `null`
  /// if unrecognized.
  static AdaptersPlacementArrayTableKind? tryFromWire(String raw) =>
      _byWireName[raw];
}

/// Closed set of role boolean keys inside `[placement.peers.roles]` and inline
/// `roles = { ... }` tables.
enum AdaptersPlacementRoleTableKey {
  requestRouting(
    AdaptersPlacementTomlKeys.requestRouting,
    AdaptersPlacementTomlKeys.routing,
  ),
  layerRangeWorker(
    AdaptersPlacementTomlKeys.layerRangeWorker,
    AdaptersPlacementTomlKeys.pipeline,
  ),
  mcpTools(
    AdaptersPlacementTomlKeys.mcpTools,
    AdaptersPlacementTomlKeys.mcp,
  );

  const AdaptersPlacementRoleTableKey(this.wireName, this.flatEntryKey);

  /// Canonical nested role key name in TOML.
  final String wireName;

  /// Normalized flat entry key written into the pending peer table map.
  final String flatEntryKey;

  static final Map<String, AdaptersPlacementRoleTableKey> _byWireName =
      <String, AdaptersPlacementRoleTableKey>{
    for (final AdaptersPlacementRoleTableKey entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [AdaptersPlacementRoleTableKey], or `null` if
  /// unrecognized.
  static AdaptersPlacementRoleTableKey? tryFromWire(String raw) =>
      _byWireName[raw];
}

/// Closed set of comma-separated role tokens accepted in
/// `[placement].peers[].roles`.
enum AdaptersPlacementRoleWireToken {
  routing(AdaptersPlacementTomlKeys.routing, enablesRouting: true),
  pair('pair', enablesRouting: true),
  pipeline(AdaptersPlacementTomlKeys.pipeline, enablesPipeline: true),
  layers(AdaptersPlacementTomlKeys.layers, enablesPipeline: true),
  mcp(AdaptersPlacementTomlKeys.mcp, enablesMcp: true),
  tools('tools', enablesMcp: true),
  all(
    'all',
    enablesRouting: true,
    enablesPipeline: true,
    enablesMcp: true,
  );

  const AdaptersPlacementRoleWireToken(
    this.wireName, {
    this.enablesRouting = false,
    this.enablesPipeline = false,
    this.enablesMcp = false,
  });

  /// Canonical lower-case CSV role wire token.
  final String wireName;

  /// Whether this token enables request routing (`PAIR`).
  final bool enablesRouting;

  /// Whether this token enables layer-range pipeline execution.
  final bool enablesPipeline;

  /// Whether this token enables MCP tool hosting.
  final bool enablesMcp;

  static final Map<String, AdaptersPlacementRoleWireToken> _byWireName =
      <String, AdaptersPlacementRoleWireToken>{
    for (final AdaptersPlacementRoleWireToken entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] (trimmed and lower-cased) into a typed
  /// [AdaptersPlacementRoleWireToken], or `null` if unrecognized.
  static AdaptersPlacementRoleWireToken? tryFromWire(String raw) =>
      _byWireName[raw.trim().toLowerCase()];
}

/// Closed set of TOML boolean literals.
enum AdaptersPlacementTomlBoolWire {
  trueValue('true'),
  falseValue('false');

  const AdaptersPlacementTomlBoolWire(this.wireName);

  /// Canonical TOML boolean literal.
  final String wireName;

  static final Map<String, AdaptersPlacementTomlBoolWire> _byWireName =
      <String, AdaptersPlacementTomlBoolWire>{
    for (final AdaptersPlacementTomlBoolWire entry in values)
      entry.wireName: entry,
  };

  /// Resolves [raw] into a typed [AdaptersPlacementTomlBoolWire], or `null` if
  /// unrecognized.
  static AdaptersPlacementTomlBoolWire? tryFromWire(String raw) =>
      _byWireName[raw];

  /// Returns `true` unless [raw] is explicitly the TOML `false` literal.
  static bool isNotFalse(String? raw) =>
      raw == null || tryFromWire(raw) != falseValue;
}

/// TOML lexical delimiters and formatting helpers for
/// `ConfigAdaptersAndPlacementDto`.
abstract final class AdaptersPlacementTomlSyntax {
  static const String empty = '';
  static const String space = ' ';
  static const String newline = '\n';
  static const String blankLineSeparator = '\n\n';
  static const String equals = '=';
  static const String keyValueSeparator = ' = ';
  static const String comma = ',';
  static const String commentHash = '#';
  static const String backslash = r'\';
  static const String doubleQuote = '"';
  static const String singleQuote = "'";
  static const String openBracket = '[';
  static const String closeBracket = ']';
  static const String doubleOpenBracket = '[[';
  static const String doubleCloseBracket = ']]';
  static const String openBrace = '{';
  static const String closeBrace = '}';
  static const String multilineArrayItemIndent = '\n  ';
  static const String multilineArrayItemSeparator = ',\n  ';
  static const String multilineArrayClose = ',\n]';
  static const int minQuotedLength = 2;

  /// Wraps [value] in TOML basic double quotes.
  static String quoteString(String value) => '$doubleQuote$value$doubleQuote';

  /// Formats a single `key = formattedValue` TOML assignment line.
  static String formatAssignment(String key, String formattedValue) =>
      '$key$keyValueSeparator$formattedValue';

  /// Formats a new `[section]` block containing one assignment line.
  static String formatSectionBlock(
    String section,
    String key,
    String formattedValue,
  ) =>
      '$openBracket$section$closeBracket$newline'
      '${formatAssignment(key, formattedValue)}$newline';

  /// Formats [items] as a multiline TOML array literal.
  static String formatMultilineArray(Iterable<String> items) =>
      '$openBracket$multilineArrayItemIndent'
      '${items.join(multilineArrayItemSeparator)}'
      '$multilineArrayClose';
}
