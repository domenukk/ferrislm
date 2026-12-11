import 'package:flutter/foundation.dart';

import '../../../rust/api/config.dart' as frb_config;
import 'adapters_and_placement_config_keys.dart';
import 'settings_patch.dart';

export 'adapters_and_placement_config_keys.dart';

part 'adapters_and_placement_models.dart';
part 'adapters_and_placement_patch.dart';

/// DTO representing adapters, hardware split placement, distributed layer-range peers, and cluster routing (`L151.B.3`, `L162.D.1`).
final class ConfigAdaptersAndPlacementDto {
  const ConfigAdaptersAndPlacementDto({
    this.splitMode = defaultSplitMode,
    this.routingMode = defaultRoutingMode,
    this.activationDtype = defaultActivationDtype,
    this.topology = defaultTopology,
    this.controlVectors = const <ControlVectorEntryDto>[],
    this.controlVectorLayers,
    this.workerLayerRange,
    this.remotePeers = const <PlacementRemotePeerDto>[],
    this.clusterPeers = const <ClusterPeerEntryDto>[],
  });

  factory ConfigAdaptersAndPlacementDto.checked({
    SplitModeUi splitMode = defaultSplitMode,
    ClusterRoutingModeUi routingMode = defaultRoutingMode,
    WireActivationDTypeUi activationDtype = defaultActivationDtype,
    PipelineTopologyUi topology = defaultTopology,
    List<ControlVectorEntryDto> controlVectors =
        const <ControlVectorEntryDto>[],
    LayerRangeDto? controlVectorLayers,
    LayerRangeDto? workerLayerRange,
    List<PlacementRemotePeerDto> remotePeers = const <PlacementRemotePeerDto>[],
    List<ClusterPeerEntryDto> clusterPeers = const <ClusterPeerEntryDto>[],
  }) {
    validateBounds(
      controlVectors: controlVectors,
      controlVectorLayers: controlVectorLayers,
      workerLayerRange: workerLayerRange,
      remotePeers: remotePeers,
      clusterPeers: clusterPeers,
    );
    return ConfigAdaptersAndPlacementDto(
      splitMode: splitMode,
      routingMode: routingMode,
      activationDtype: activationDtype,
      topology: topology,
      controlVectors: List<ControlVectorEntryDto>.unmodifiable(controlVectors),
      controlVectorLayers: controlVectorLayers,
      workerLayerRange: workerLayerRange,
      remotePeers: List<PlacementRemotePeerDto>.unmodifiable(remotePeers),
      clusterPeers: List<ClusterPeerEntryDto>.unmodifiable(clusterPeers),
    );
  }

  static const SplitModeUi defaultSplitMode = SplitModeUi.none;
  static const ClusterRoutingModeUi defaultRoutingMode =
      ClusterRoutingModeUi.auto;
  static const WireActivationDTypeUi defaultActivationDtype =
      WireActivationDTypeUi.auto;
  static const PipelineTopologyUi defaultTopology = PipelineTopologyUi.auto;
  final SplitModeUi splitMode;
  final ClusterRoutingModeUi routingMode;
  final WireActivationDTypeUi activationDtype;
  final PipelineTopologyUi topology;
  final List<ControlVectorEntryDto> controlVectors;
  final LayerRangeDto? controlVectorLayers;
  final LayerRangeDto? workerLayerRange;
  final List<PlacementRemotePeerDto> remotePeers;
  final List<ClusterPeerEntryDto> clusterPeers;

  void validate() => validateBounds(
        controlVectors: controlVectors,
        controlVectorLayers: controlVectorLayers,
        workerLayerRange: workerLayerRange,
        remotePeers: remotePeers,
        clusterPeers: clusterPeers,
      );

  static void validateBounds({
    List<ControlVectorEntryDto>? controlVectors,
    LayerRangeDto? controlVectorLayers,
    LayerRangeDto? workerLayerRange,
    List<PlacementRemotePeerDto>? remotePeers,
    List<ClusterPeerEntryDto>? clusterPeers,
  }) {
    controlVectorLayers?.validate();
    workerLayerRange?.validate();
    if (controlVectors != null) {
      for (final ControlVectorEntryDto entry in controlVectors) {
        entry.validate();
      }
    }
    if (remotePeers != null) {
      for (final PlacementRemotePeerDto peer in remotePeers) {
        peer.validate();
      }
    }
    if (clusterPeers != null) {
      for (final ClusterPeerEntryDto peer in clusterPeers) {
        peer.validate();
      }
    }
  }

  ConfigAdaptersAndPlacementDto copyWith({
    SplitModeUi? splitMode,
    ClusterRoutingModeUi? routingMode,
    WireActivationDTypeUi? activationDtype,
    PipelineTopologyUi? topology,
    List<ControlVectorEntryDto>? controlVectors,
    LayerRangeDto? controlVectorLayers,
    bool clearControlVectorLayers = false,
    LayerRangeDto? workerLayerRange,
    bool clearWorkerLayerRange = false,
    List<PlacementRemotePeerDto>? remotePeers,
    List<ClusterPeerEntryDto>? clusterPeers,
  }) {
    return ConfigAdaptersAndPlacementDto.checked(
      splitMode: splitMode ?? this.splitMode,
      routingMode: routingMode ?? this.routingMode,
      activationDtype: activationDtype ?? this.activationDtype,
      topology: topology ?? this.topology,
      controlVectors: controlVectors ?? this.controlVectors,
      controlVectorLayers: clearControlVectorLayers
          ? null
          : (controlVectorLayers ?? this.controlVectorLayers),
      workerLayerRange: clearWorkerLayerRange
          ? null
          : (workerLayerRange ?? this.workerLayerRange),
      remotePeers: remotePeers ?? this.remotePeers,
      clusterPeers: clusterPeers ?? this.clusterPeers,
    );
  }

  static void _appendControlVectors(
    String raw,
    List<ControlVectorEntryDto> controlVectors,
  ) {
    for (final Map<String, String> t in _parseInlineTables(raw)) {
      final String? p = t[AdaptersPlacementTomlKeys.path];
      if (p != null && p.trim().isNotEmpty) {
        final String? rawScale = t[AdaptersPlacementTomlKeys.scale];
        final double s = rawScale != null
            ? (double.tryParse(rawScale) ?? ControlVectorEntryDto.defaultScale)
            : ControlVectorEntryDto.defaultScale;
        if (s >= ControlVectorEntryDto.minScale &&
            s <= ControlVectorEntryDto.maxScale) {
          controlVectors.add(ControlVectorEntryDto(path: p, scale: s));
        }
      }
    }
  }

  static void _appendRemotePeers(
    String raw,
    List<PlacementRemotePeerDto> remotePeers,
  ) {
    for (final Map<String, String> t in _parseInlineTables(raw)) {
      final String? u = t[AdaptersPlacementTomlKeys.url];
      final String? l = t[AdaptersPlacementTomlKeys.layers];
      if (u != null && l != null) {
        final LayerRangeDto? range = LayerRangeDto.tryParse(l);
        if (range != null) {
          remotePeers.add(
            PlacementRemotePeerDto(
              url: u,
              layers: range,
              tokenRef: t[AdaptersPlacementTomlKeys.tokenRef],
            ),
          );
        }
      }
    }
  }

  static void _appendClusterPeers(
    String raw,
    List<ClusterPeerEntryDto> clusterPeers,
  ) {
    for (final Map<String, String> t in _parseInlineTables(raw)) {
      final String? slug = t[AdaptersPlacementTomlKeys.name] ??
          t[AdaptersPlacementTomlKeys.slug];
      final String? url = t[AdaptersPlacementTomlKeys.url];
      if (slug != null &&
          slug.trim().isNotEmpty &&
          url != null &&
          url.trim().isNotEmpty) {
        final String? rolesRaw = t[AdaptersPlacementTomlKeys.roles];
        bool routing = true;
        bool pipeline = true;
        bool mcp = true;
        if (rolesRaw != null && rolesRaw.trim().isNotEmpty) {
          final String trimmedRoles = rolesRaw.trim();
          if (trimmedRoles.startsWith(AdaptersPlacementTomlSyntax.openBrace) &&
              trimmedRoles.endsWith(AdaptersPlacementTomlSyntax.closeBrace)) {
            final Map<String, String> roleFields = _parseInlineTableFields(
              trimmedRoles.substring(1, trimmedRoles.length - 1),
            );
            routing = AdaptersPlacementTomlBoolWire.isNotFalse(
              roleFields[AdaptersPlacementRoleTableKey.requestRouting.wireName],
            );
            pipeline = AdaptersPlacementTomlBoolWire.isNotFalse(
              roleFields[
                  AdaptersPlacementRoleTableKey.layerRangeWorker.wireName],
            );
            mcp = AdaptersPlacementTomlBoolWire.isNotFalse(
              roleFields[AdaptersPlacementRoleTableKey.mcpTools.wireName],
            );
          } else {
            routing = false;
            pipeline = false;
            mcp = false;
            for (final String token
                in trimmedRoles.split(AdaptersPlacementTomlSyntax.comma)) {
              final AdaptersPlacementRoleWireToken? parsed =
                  AdaptersPlacementRoleWireToken.tryFromWire(token);
              if (parsed == null) continue;
              if (parsed.enablesRouting) routing = true;
              if (parsed.enablesPipeline) pipeline = true;
              if (parsed.enablesMcp) mcp = true;
            }
          }
        } else {
          routing = AdaptersPlacementTomlBoolWire.isNotFalse(
            t[AdaptersPlacementTomlKeys.routing],
          );
          pipeline = AdaptersPlacementTomlBoolWire.isNotFalse(
            t[AdaptersPlacementTomlKeys.pipeline],
          );
          mcp = AdaptersPlacementTomlBoolWire.isNotFalse(
            t[AdaptersPlacementTomlKeys.mcp],
          );
        }
        if (!routing && !pipeline && !mcp) {
          routing = true;
        }
        clusterPeers.add(
          ClusterPeerEntryDto(
            slug: slug.trim(),
            url: url.trim(),
            tokenRef: t[AdaptersPlacementTomlKeys.tokenRef],
            routing: routing,
            pipeline: pipeline,
            mcp: mcp,
            layers: LayerRangeDto.tryParse(
              t[AdaptersPlacementTomlKeys.layerRange] ??
                  t[AdaptersPlacementTomlKeys.layers],
            ),
            status: t[AdaptersPlacementTomlKeys.status] ??
                ClusterPeerEntryDto.defaultStatus,
            hostedModels: _parseTomlStringList(
              t[AdaptersPlacementTomlKeys.hostedModels],
            ),
          ),
        );
      }
    }
  }

  static List<String> _parseTomlStringList(String? raw) {
    if (raw == null) return const <String>[];
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) return const <String>[];
    final String inner =
        (trimmed.startsWith(AdaptersPlacementTomlSyntax.openBracket) &&
                trimmed.endsWith(AdaptersPlacementTomlSyntax.closeBracket))
            ? trimmed.substring(1, trimmed.length - 1).trim()
            : trimmed;
    if (inner.isEmpty) return const <String>[];
    return _splitTopLevelComma(inner)
        .map(_unquote)
        .map((String s) => s.trim())
        .where((String s) => s.isNotEmpty)
        .toList(growable: false);
  }

  static void _flushTomlArray({
    required AdaptersPlacementArrayTarget? target,
    required String raw,
    required List<ControlVectorEntryDto> controlVectors,
    required List<PlacementRemotePeerDto> remotePeers,
    required List<ClusterPeerEntryDto> clusterPeers,
  }) {
    if (target == null) return;
    switch (target) {
      case AdaptersPlacementArrayTarget.controlVectors:
        _appendControlVectors(raw, controlVectors);
      case AdaptersPlacementArrayTarget.remotePeers:
        _appendRemotePeers(raw, remotePeers);
      case AdaptersPlacementArrayTarget.clusterPeers:
        _appendClusterPeers(raw, clusterPeers);
    }
  }

  static ConfigAdaptersAndPlacementDto fromToml(String tomlText) {
    final List<String> lines =
        tomlText.split(AdaptersPlacementTomlSyntax.newline);
    AdaptersPlacementTomlSection? currentSection;
    SplitModeUi splitMode = defaultSplitMode;
    ClusterRoutingModeUi routingMode = defaultRoutingMode;
    WireActivationDTypeUi activationDtype = defaultActivationDtype;
    PipelineTopologyUi topology = defaultTopology;
    final List<ControlVectorEntryDto> controlVectors =
        <ControlVectorEntryDto>[];
    LayerRangeDto? controlVectorLayers;
    LayerRangeDto? workerLayerRange;
    final List<PlacementRemotePeerDto> remotePeers = <PlacementRemotePeerDto>[];
    final List<ClusterPeerEntryDto> clusterPeers = <ClusterPeerEntryDto>[];

    AdaptersPlacementArrayTarget? activeArrayTarget;
    int arrayDepth = 0;
    final StringBuffer arrayBuffer = StringBuffer();
    AdaptersPlacementArrayTableKind? tableEntryKind;
    Map<String, String>? currentTableEntry;

    void flushTableEntry() {
      final Map<String, String>? entry = currentTableEntry;
      final AdaptersPlacementArrayTableKind? kind = tableEntryKind;
      currentTableEntry = null;
      tableEntryKind = null;
      if (entry == null || entry.isEmpty || kind == null) return;
      switch (kind) {
        case AdaptersPlacementArrayTableKind.remote:
          final String? u = entry[AdaptersPlacementTomlKeys.url];
          final String? l = entry[AdaptersPlacementTomlKeys.layers];
          final LayerRangeDto? range = LayerRangeDto.tryParse(l);
          if (u != null && range != null) {
            remotePeers.add(
              PlacementRemotePeerDto(
                url: u,
                layers: range,
                tokenRef: entry[AdaptersPlacementTomlKeys.tokenRef],
              ),
            );
          }
        case AdaptersPlacementArrayTableKind.peers:
          final String? slug = entry[AdaptersPlacementTomlKeys.name] ??
              entry[AdaptersPlacementTomlKeys.slug];
          final String? url = entry[AdaptersPlacementTomlKeys.url];
          if (slug != null &&
              slug.trim().isNotEmpty &&
              url != null &&
              url.trim().isNotEmpty) {
            final bool routing = AdaptersPlacementTomlBoolWire.isNotFalse(
              entry[AdaptersPlacementTomlKeys.routing],
            );
            final bool pipeline = AdaptersPlacementTomlBoolWire.isNotFalse(
              entry[AdaptersPlacementTomlKeys.pipeline],
            );
            final bool mcp = AdaptersPlacementTomlBoolWire.isNotFalse(
              entry[AdaptersPlacementTomlKeys.mcp],
            );
            clusterPeers.add(
              ClusterPeerEntryDto(
                slug: slug.trim(),
                url: url.trim(),
                tokenRef: entry[AdaptersPlacementTomlKeys.tokenRef],
                routing: (!routing && !pipeline && !mcp) ? true : routing,
                pipeline: pipeline,
                mcp: mcp,
                layers: LayerRangeDto.tryParse(
                  entry[AdaptersPlacementTomlKeys.layerRange] ??
                      entry[AdaptersPlacementTomlKeys.layers],
                ),
                status: entry[AdaptersPlacementTomlKeys.status] ??
                    ClusterPeerEntryDto.defaultStatus,
                hostedModels: _parseTomlStringList(
                  entry[AdaptersPlacementTomlKeys.hostedModels],
                ),
              ),
            );
          }
      }
    }

    void flushArray() {
      _flushTomlArray(
        target: activeArrayTarget,
        raw: arrayBuffer.toString(),
        controlVectors: controlVectors,
        remotePeers: remotePeers,
        clusterPeers: clusterPeers,
      );
      activeArrayTarget = null;
      arrayDepth = 0;
      arrayBuffer.clear();
    }

    for (final String rawLine in lines) {
      final String uncommented = _stripTomlComment(rawLine).trim();
      if (activeArrayTarget != null) {
        arrayBuffer.write('${AdaptersPlacementTomlSyntax.space}$uncommented');
        arrayDepth += _bracketDeltaOutsideQuotes(uncommented);
        if (arrayDepth <= 0) flushArray();
        continue;
      }
      if (uncommented.startsWith(AdaptersPlacementTomlSyntax.openBracket) &&
          uncommented.endsWith(AdaptersPlacementTomlSyntax.closeBracket)) {
        flushArray();
        final bool isArrayTable = uncommented
                .startsWith(AdaptersPlacementTomlSyntax.doubleOpenBracket) &&
            uncommented
                .endsWith(AdaptersPlacementTomlSyntax.doubleCloseBracket);
        final AdaptersPlacementTomlSection? nextSection =
            AdaptersPlacementTomlSection.tryFromWire(
          _parseSectionHeader(uncommented),
        );
        if (isArrayTable &&
            nextSection == AdaptersPlacementTomlSection.placementRemote) {
          flushTableEntry();
          tableEntryKind = AdaptersPlacementArrayTableKind.remote;
          currentTableEntry = <String, String>{};
        } else if (isArrayTable &&
            nextSection == AdaptersPlacementTomlSection.placementPeers) {
          flushTableEntry();
          tableEntryKind = AdaptersPlacementArrayTableKind.peers;
          currentTableEntry = <String, String>{};
        } else if (!isArrayTable &&
            nextSection == AdaptersPlacementTomlSection.placementPeersRoles &&
            tableEntryKind == AdaptersPlacementArrayTableKind.peers &&
            currentTableEntry != null) {
          // Keep currentTableEntry open for role fields.
        } else {
          flushTableEntry();
        }
        currentSection = nextSection;
        continue;
      }
      final int eqIdx = uncommented.indexOf(AdaptersPlacementTomlSyntax.equals);
      if (eqIdx <= 0) continue;
      final String key = uncommented.substring(0, eqIdx).trim();
      final String valStr = uncommented.substring(eqIdx + 1).trim();

      final Map<String, String>? activeEntry = currentTableEntry;
      if (activeEntry != null &&
          (currentSection == AdaptersPlacementTomlSection.placementRemote ||
              currentSection == AdaptersPlacementTomlSection.placementPeers)) {
        activeEntry[key] = _unquote(valStr);
        continue;
      }
      if (activeEntry != null &&
          currentSection == AdaptersPlacementTomlSection.placementPeersRoles) {
        final AdaptersPlacementRoleTableKey? roleKey =
            AdaptersPlacementRoleTableKey.tryFromWire(key);
        if (roleKey != null) {
          activeEntry[roleKey.flatEntryKey] = _unquote(valStr);
        }
        continue;
      }

      final AdaptersPlacementTomlSection? section = currentSection;
      if (section == null) continue;
      final AdaptersPlacementTomlField? field =
          AdaptersPlacementTomlField.tryFromSectionAndKey(section, key);
      if (field == null) continue;

      switch (field) {
        case AdaptersPlacementTomlField.splitMode:
          splitMode = SplitModeUi.fromString(_unquote(valStr));
        case AdaptersPlacementTomlField.workerLayerRange:
          workerLayerRange = LayerRangeDto.tryParse(_unquote(valStr));
        case AdaptersPlacementTomlField.routingMode:
          routingMode = ClusterRoutingModeUi.fromString(_unquote(valStr));
        case AdaptersPlacementTomlField.activationDtype:
          activationDtype = WireActivationDTypeUi.fromString(_unquote(valStr));
        case AdaptersPlacementTomlField.topology:
          topology = PipelineTopologyUi.fromString(_unquote(valStr));
        case AdaptersPlacementTomlField.controlVectorLayers:
          controlVectorLayers = LayerRangeDto.tryParse(valStr);
        case AdaptersPlacementTomlField.remotePeers:
        case AdaptersPlacementTomlField.clusterPeers:
        case AdaptersPlacementTomlField.controlVectors:
          final AdaptersPlacementArrayTarget? arrayTarget = field.arrayTarget;
          if (arrayTarget != null &&
              valStr.startsWith(AdaptersPlacementTomlSyntax.openBracket)) {
            final int delta = _bracketDeltaOutsideQuotes(valStr);
            if (delta <= 0) {
              _flushTomlArray(
                target: arrayTarget,
                raw: valStr,
                controlVectors: controlVectors,
                remotePeers: remotePeers,
                clusterPeers: clusterPeers,
              );
            } else {
              activeArrayTarget = arrayTarget;
              arrayDepth = delta;
              arrayBuffer.write(valStr);
            }
          }
      }
    }
    flushArray();
    flushTableEntry();

    return ConfigAdaptersAndPlacementDto(
      splitMode: splitMode,
      routingMode: routingMode,
      activationDtype: activationDtype,
      topology: topology,
      controlVectors: List<ControlVectorEntryDto>.unmodifiable(controlVectors),
      controlVectorLayers: controlVectorLayers,
      workerLayerRange: workerLayerRange,
      remotePeers: List<PlacementRemotePeerDto>.unmodifiable(remotePeers),
      clusterPeers: List<ClusterPeerEntryDto>.unmodifiable(clusterPeers),
    );
  }

  static String _parseSectionHeader(String uncommented) {
    final bool isDouble = uncommented
            .startsWith(AdaptersPlacementTomlSyntax.doubleOpenBracket) &&
        uncommented.endsWith(AdaptersPlacementTomlSyntax.doubleCloseBracket);
    final int trimWidth = isDouble
        ? AdaptersPlacementTomlSyntax.doubleOpenBracket.length
        : AdaptersPlacementTomlSyntax.openBracket.length;
    return uncommented
        .substring(trimWidth, uncommented.length - trimWidth)
        .trim();
  }

  String applyToTomlText(String tomlText) {
    validate();
    String updated = tomlText;
    updated = upsertSectionKeyInToml(
      updated,
      AdaptersPlacementTomlField.splitMode.section.wireName,
      AdaptersPlacementTomlField.splitMode.wireName,
      AdaptersPlacementTomlSyntax.quoteString(splitMode.wireName),
    );
    updated = upsertSectionKeyInToml(
      updated,
      AdaptersPlacementTomlField.routingMode.section.wireName,
      AdaptersPlacementTomlField.routingMode.wireName,
      AdaptersPlacementTomlSyntax.quoteString(routingMode.wireName),
    );
    updated = upsertSectionKeyInToml(
      updated,
      AdaptersPlacementTomlField.activationDtype.section.wireName,
      AdaptersPlacementTomlField.activationDtype.wireName,
      activationDtype == WireActivationDTypeUi.auto
          ? null
          : AdaptersPlacementTomlSyntax.quoteString(activationDtype.wireName),
    );
    updated = upsertSectionKeyInToml(
      updated,
      AdaptersPlacementTomlField.topology.section.wireName,
      AdaptersPlacementTomlField.topology.wireName,
      topology == PipelineTopologyUi.auto
          ? null
          : AdaptersPlacementTomlSyntax.quoteString(topology.wireName),
    );
    updated = upsertSectionKeyInToml(
      updated,
      AdaptersPlacementTomlField.workerLayerRange.section.wireName,
      AdaptersPlacementTomlField.workerLayerRange.wireName,
      workerLayerRange != null
          ? AdaptersPlacementTomlSyntax.quoteString(
              workerLayerRange!.toDotRange(),
            )
          : null,
    );
    updated = upsertSectionKeyInToml(
      updated,
      AdaptersPlacementTomlField.remotePeers.section.wireName,
      AdaptersPlacementTomlField.remotePeers.wireName,
      remotePeers.isEmpty
          ? null
          : AdaptersPlacementTomlSyntax.formatMultilineArray(
              remotePeers.map(
                (PlacementRemotePeerDto p) => p.toTomlInline(),
              ),
            ),
    );
    updated = upsertSectionKeyInToml(
      updated,
      AdaptersPlacementTomlField.clusterPeers.section.wireName,
      AdaptersPlacementTomlField.clusterPeers.wireName,
      clusterPeers.isEmpty
          ? null
          : AdaptersPlacementTomlSyntax.formatMultilineArray(
              clusterPeers.map(
                (ClusterPeerEntryDto p) => p.toTomlInline(),
              ),
            ),
    );
    updated = upsertSectionKeyInToml(
      updated,
      AdaptersPlacementTomlField.controlVectors.section.wireName,
      AdaptersPlacementTomlField.controlVectors.wireName,
      controlVectors.isEmpty
          ? null
          : AdaptersPlacementTomlSyntax.formatMultilineArray(
              controlVectors.map(
                (ControlVectorEntryDto cv) => cv.toTomlInline(),
              ),
            ),
    );
    updated = upsertSectionKeyInToml(
      updated,
      AdaptersPlacementTomlField.controlVectorLayers.section.wireName,
      AdaptersPlacementTomlField.controlVectorLayers.wireName,
      controlVectorLayers?.toArrayLiteral(),
    );
    return updated;
  }

  static String upsertSectionKeyInToml(
    String tomlText,
    String section,
    String key,
    String? formattedValue,
  ) {
    final List<String> lines =
        tomlText.split(AdaptersPlacementTomlSyntax.newline);
    final List<String> newLines = <String>[];
    bool inTargetSection = false;
    bool targetSectionFound = false;
    int? sectionHeaderLineIdx;
    bool keyProcessed = false;
    int skippingArrayDepth = 0;

    for (int idx = 0; idx < lines.length; idx++) {
      final String rawLine = lines[idx];
      final String uncommented = _stripTomlComment(rawLine).trim();

      if (skippingArrayDepth > 0) {
        skippingArrayDepth += _bracketDeltaOutsideQuotes(uncommented);
        continue;
      }

      if (uncommented.startsWith(AdaptersPlacementTomlSyntax.openBracket) &&
          uncommented.endsWith(AdaptersPlacementTomlSyntax.closeBracket)) {
        final String secName = _parseSectionHeader(uncommented);
        if (secName == section) {
          inTargetSection = true;
          targetSectionFound = true;
          sectionHeaderLineIdx = newLines.length;
          newLines.add(rawLine);
          continue;
        } else if (inTargetSection) {
          inTargetSection = false;
        }
      }

      if (inTargetSection && !keyProcessed) {
        final String uncommentedField = _stripTomlComment(rawLine);
        final int eqIdx =
            uncommentedField.indexOf(AdaptersPlacementTomlSyntax.equals);
        if (eqIdx > 0 && uncommentedField.substring(0, eqIdx).trim() == key) {
          keyProcessed = true;
          final String valPart = uncommentedField.substring(eqIdx + 1).trim();
          if (valPart.startsWith(AdaptersPlacementTomlSyntax.openBracket)) {
            final int delta = _bracketDeltaOutsideQuotes(valPart);
            if (delta > 0) skippingArrayDepth = delta;
          }
          if (formattedValue == null) continue;

          final int indentLen = rawLine.length - rawLine.trimLeft().length;
          final String indent = rawLine.substring(0, indentLen);
          final int commentIdx = _findUnquotedCommentIndex(rawLine);
          final String comment = commentIdx >= 0
              ? '${AdaptersPlacementTomlSyntax.space}${rawLine.substring(commentIdx)}'
              : AdaptersPlacementTomlSyntax.empty;
          newLines.add(
            '$indent${AdaptersPlacementTomlSyntax.formatAssignment(key, formattedValue)}$comment',
          );
          continue;
        }
      }
      newLines.add(rawLine);
    }

    return _finalizeUpsertToml(
      originalToml: tomlText,
      newLines: newLines,
      section: section,
      key: key,
      formattedValue: formattedValue,
      targetSectionFound: targetSectionFound,
      keyProcessed: keyProcessed,
      sectionHeaderLineIdx: sectionHeaderLineIdx,
    );
  }

  static String _finalizeUpsertToml({
    required String originalToml,
    required List<String> newLines,
    required String section,
    required String key,
    required String? formattedValue,
    required bool targetSectionFound,
    required bool keyProcessed,
    required int? sectionHeaderLineIdx,
  }) {
    if (!targetSectionFound) {
      if (formattedValue == null) return originalToml;
      final String trimmed = originalToml.trimRight();
      final String block = AdaptersPlacementTomlSyntax.formatSectionBlock(
        section,
        key,
        formattedValue,
      );
      if (trimmed.isEmpty) return block;
      return '$trimmed${AdaptersPlacementTomlSyntax.blankLineSeparator}$block';
    }
    if (!keyProcessed &&
        formattedValue != null &&
        sectionHeaderLineIdx != null) {
      newLines.insert(
        sectionHeaderLineIdx + 1,
        AdaptersPlacementTomlSyntax.formatAssignment(key, formattedValue),
      );
    }
    String result = newLines.join(AdaptersPlacementTomlSyntax.newline);
    if (originalToml.endsWith(AdaptersPlacementTomlSyntax.newline) &&
        !result.endsWith(AdaptersPlacementTomlSyntax.newline)) {
      result = '$result${AdaptersPlacementTomlSyntax.newline}';
    }
    return result;
  }

  static int _bracketDeltaOutsideQuotes(String text) {
    int delta = 0;
    bool inDouble = false;
    bool inSingle = false;
    for (int i = 0; i < text.length; i++) {
      final String ch = text[i];
      if (ch == AdaptersPlacementTomlSyntax.backslash &&
          inDouble &&
          i + 1 < text.length) {
        i++;
        continue;
      }
      if (ch == AdaptersPlacementTomlSyntax.doubleQuote && !inSingle) {
        inDouble = !inDouble;
      } else if (ch == AdaptersPlacementTomlSyntax.singleQuote && !inDouble) {
        inSingle = !inSingle;
      } else if (!inDouble && !inSingle) {
        if (ch == AdaptersPlacementTomlSyntax.openBracket) {
          delta++;
        } else if (ch == AdaptersPlacementTomlSyntax.closeBracket) {
          delta--;
        }
      }
    }
    return delta;
  }

  static List<String> _splitTopLevelComma(String content) {
    final List<String> parts = <String>[];
    final StringBuffer current = StringBuffer();
    bool inDoubleQuotes = false;
    bool inSingleQuotes = false;
    int bracketDepth = 0;
    int braceDepth = 0;
    for (int i = 0; i < content.length; i++) {
      final String ch = content[i];
      if (ch == AdaptersPlacementTomlSyntax.backslash &&
          inDoubleQuotes &&
          i + 1 < content.length) {
        current.write(ch);
        current.write(content[i + 1]);
        i++;
        continue;
      }
      if (ch == AdaptersPlacementTomlSyntax.doubleQuote && !inSingleQuotes) {
        inDoubleQuotes = !inDoubleQuotes;
        current.write(ch);
      } else if (ch == AdaptersPlacementTomlSyntax.singleQuote &&
          !inDoubleQuotes) {
        inSingleQuotes = !inSingleQuotes;
        current.write(ch);
      } else if (!inDoubleQuotes && !inSingleQuotes) {
        if (ch == AdaptersPlacementTomlSyntax.openBracket) {
          bracketDepth++;
          current.write(ch);
        } else if (ch == AdaptersPlacementTomlSyntax.closeBracket) {
          if (bracketDepth > 0) bracketDepth--;
          current.write(ch);
        } else if (ch == AdaptersPlacementTomlSyntax.openBrace) {
          braceDepth++;
          current.write(ch);
        } else if (ch == AdaptersPlacementTomlSyntax.closeBrace) {
          if (braceDepth > 0) braceDepth--;
          current.write(ch);
        } else if (ch == AdaptersPlacementTomlSyntax.comma &&
            bracketDepth == 0 &&
            braceDepth == 0) {
          parts.add(current.toString());
          current.clear();
        } else {
          current.write(ch);
        }
      } else {
        current.write(ch);
      }
    }
    if (current.isNotEmpty) {
      parts.add(current.toString());
    }
    return parts;
  }

  static List<Map<String, String>> _parseInlineTables(String rawArray) {
    final List<Map<String, String>> result = <Map<String, String>>[];
    bool inDouble = false;
    bool inSingle = false;
    int braceDepth = 0;
    int tableStart = -1;

    for (int i = 0; i < rawArray.length; i++) {
      final String ch = rawArray[i];
      if (ch == AdaptersPlacementTomlSyntax.backslash &&
          inDouble &&
          i + 1 < rawArray.length) {
        i++;
        continue;
      }
      if (ch == AdaptersPlacementTomlSyntax.doubleQuote && !inSingle) {
        inDouble = !inDouble;
      } else if (ch == AdaptersPlacementTomlSyntax.singleQuote && !inDouble) {
        inSingle = !inSingle;
      } else if (!inDouble && !inSingle) {
        if (ch == AdaptersPlacementTomlSyntax.openBrace) {
          if (braceDepth == 0) {
            tableStart = i + 1;
          }
          braceDepth++;
        } else if (ch == AdaptersPlacementTomlSyntax.closeBrace) {
          braceDepth--;
          if (braceDepth == 0 && tableStart >= 0) {
            final Map<String, String> map =
                _parseInlineTableFields(rawArray.substring(tableStart, i));
            if (map.isNotEmpty) {
              result.add(map);
            }
            tableStart = -1;
          }
        }
      }
    }
    return result;
  }

  static Map<String, String> _parseInlineTableFields(String content) {
    final Map<String, String> map = <String, String>{};
    for (final String kv in _splitTopLevelComma(content)) {
      final int eq = kv.indexOf(AdaptersPlacementTomlSyntax.equals);
      if (eq > 0) {
        map[kv.substring(0, eq).trim()] = _unquote(kv.substring(eq + 1).trim());
      }
    }
    return map;
  }

  static int _findUnquotedCommentIndex(String line) {
    bool inDouble = false;
    bool inSingle = false;
    for (int i = 0; i < line.length; i++) {
      final String ch = line[i];
      if (ch == AdaptersPlacementTomlSyntax.backslash &&
          inDouble &&
          i + 1 < line.length) {
        i++;
        continue;
      }
      if (ch == AdaptersPlacementTomlSyntax.doubleQuote && !inSingle) {
        inDouble = !inDouble;
      } else if (ch == AdaptersPlacementTomlSyntax.singleQuote && !inDouble) {
        inSingle = !inSingle;
      } else if (ch == AdaptersPlacementTomlSyntax.commentHash &&
          !inDouble &&
          !inSingle) {
        return i;
      }
    }
    return -1;
  }

  static String _stripTomlComment(String line) {
    final int idx = _findUnquotedCommentIndex(line);
    return idx >= 0 ? line.substring(0, idx) : line;
  }

  static String _unquote(String val) {
    final String trimmed = val.trim();
    if (trimmed.length >= AdaptersPlacementTomlSyntax.minQuotedLength &&
        trimmed.startsWith(AdaptersPlacementTomlSyntax.doubleQuote) &&
        trimmed.endsWith(AdaptersPlacementTomlSyntax.doubleQuote)) {
      final String inner = trimmed.substring(1, trimmed.length - 1);
      final StringBuffer out = StringBuffer();
      for (int i = 0; i < inner.length; i++) {
        if (inner[i] == AdaptersPlacementTomlSyntax.backslash &&
            i + 1 < inner.length) {
          final String next = inner[i + 1];
          if (next == AdaptersPlacementTomlSyntax.doubleQuote ||
              next == AdaptersPlacementTomlSyntax.backslash) {
            out.write(next);
            i++;
            continue;
          }
        }
        out.write(inner[i]);
      }
      return out.toString();
    }
    if (trimmed.length >= AdaptersPlacementTomlSyntax.minQuotedLength &&
        trimmed.startsWith(AdaptersPlacementTomlSyntax.singleQuote) &&
        trimmed.endsWith(AdaptersPlacementTomlSyntax.singleQuote)) {
      return trimmed.substring(1, trimmed.length - 1);
    }
    return trimmed;
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is ConfigAdaptersAndPlacementDto &&
          other.splitMode == splitMode &&
          other.routingMode == routingMode &&
          other.activationDtype == activationDtype &&
          other.topology == topology &&
          listEquals(other.controlVectors, controlVectors) &&
          other.controlVectorLayers == controlVectorLayers &&
          other.workerLayerRange == workerLayerRange &&
          listEquals(other.remotePeers, remotePeers) &&
          listEquals(other.clusterPeers, clusterPeers);

  @override
  int get hashCode => Object.hash(
        splitMode,
        routingMode,
        activationDtype,
        topology,
        Object.hashAll(controlVectors),
        controlVectorLayers,
        workerLayerRange,
        Object.hashAll(remotePeers),
        Object.hashAll(clusterPeers),
      );

  @override
  String toString() =>
      'ConfigAdaptersAndPlacementDto(splitMode: ${splitMode.wireName}, '
      'routingMode: ${routingMode.wireName}, '
      'activationDtype: ${activationDtype.wireName}, '
      'topology: ${topology.wireName}, '
      'controlVectors: ${controlVectors.length}, '
      'controlVectorLayers: $controlVectorLayers, '
      'workerLayerRange: $workerLayerRange, '
      'remotePeers: ${remotePeers.length}, '
      'clusterPeers: ${clusterPeers.length})';
}

extension ConfigOverviewDtoAdaptersAndPlacementExtension
    on frb_config.ConfigOverviewDto {
  ConfigAdaptersAndPlacementDto get adaptersAndPlacementConfig =>
      ConfigAdaptersAndPlacementDto.fromToml(tomlText);
}
