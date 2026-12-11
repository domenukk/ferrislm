import 'package:flutter/foundation.dart';

import '../../../core/constants/string_constants.dart';

/// Single node in a parsed Mermaid diagram (`L145.C.2`).
@immutable
class MermaidNode {
  final String id;
  final String label;
  final String? sublabel;

  const MermaidNode({
    required this.id,
    required this.label,
    this.sublabel,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is MermaidNode &&
          other.id == id &&
          other.label == label &&
          other.sublabel == sublabel;

  @override
  int get hashCode => Object.hash(id, label, sublabel);

  @override
  String toString() =>
      'MermaidNode(id: "$id", label: "$label", sublabel: $sublabel)';
}

/// Directional edge between two nodes in a Mermaid diagram (`L145.C.2`).
@immutable
class MermaidEdge {
  final String fromId;
  final String toId;
  final String? label;

  const MermaidEdge({
    required this.fromId,
    required this.toId,
    this.label,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is MermaidEdge &&
          other.fromId == fromId &&
          other.toId == toId &&
          other.label == label;

  @override
  int get hashCode => Object.hash(fromId, toId, label);

  @override
  String toString() =>
      'MermaidEdge(from: "$fromId", to: "$toId", label: $label)';
}

/// Parsed structural representation of a Mermaid flowchart or diagram (`L145.C.2`).
@immutable
class MermaidParsedGraph {
  final String diagramType;
  final String direction;
  final List<MermaidNode> nodes;
  final List<MermaidEdge> edges;

  const MermaidParsedGraph({
    required this.diagramType,
    required this.direction,
    required this.nodes,
    required this.edges,
  });

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is MermaidParsedGraph &&
          other.diagramType == diagramType &&
          other.direction == direction &&
          listEquals(other.nodes, nodes) &&
          listEquals(other.edges, edges);

  @override
  int get hashCode => Object.hash(
        diagramType,
        direction,
        Object.hashAll(nodes),
        Object.hashAll(edges),
      );
}

/// Pure Dart parser for Mermaid flowchart & graph syntax (`L145.C.2`).
class MermaidDiagramParser {
  const MermaidDiagramParser();

  /// Parses [raw] Mermaid markdown/syntax into a strongly-typed [MermaidParsedGraph].
  MermaidParsedGraph parse(String raw) {
    final List<String> lines =
        raw.split('\n').map((String l) => l.trim()).toList();
    String diagramType = 'Flowchart';
    String direction = 'TD';
    final List<MermaidNode> nodes = <MermaidNode>[];
    final List<MermaidEdge> edges = <MermaidEdge>[];

    for (final String line in lines) {
      if (line.isEmpty || line.startsWith('%%') || line.startsWith('```')) {
        continue;
      }
      final String lower = line.toLowerCase();
      if (lower == 'end' ||
          lower == 'subgraph' ||
          lower.startsWith('subgraph ') ||
          lower.startsWith('style ') ||
          lower.startsWith('classdef ') ||
          lower.startsWith('class ') ||
          lower.startsWith('click ')) {
        continue;
      }
      if (lower.startsWith('direction ')) {
        final List<String> dirParts = line.split(RegExp(r'\s+'));
        if (dirParts.length > 1) {
          direction = dirParts[1].replaceAll(';', '').toUpperCase();
        }
        continue;
      }

      if (line.startsWith('graph ') || line.startsWith('flowchart ')) {
        diagramType = 'Flowchart';
        final List<String> parts = line.split(RegExp(r'\s+'));
        if (parts.length > 1) {
          direction = parts[1].replaceAll(';', '').toUpperCase();
        }
      } else if (line.startsWith('sequenceDiagram')) {
        diagramType = 'Sequence Diagram';
      } else if (line.startsWith('stateDiagram')) {
        diagramType = 'State Diagram';
      } else if (line.startsWith('classDiagram')) {
        diagramType = 'Class Diagram';
      } else if (line.startsWith('erDiagram')) {
        diagramType = 'Entity Relationship Diagram';
      } else {
        _parseMermaidLine(line, nodes, edges);
      }
    }

    if (nodes.isEmpty) {
      nodes.add(
        const MermaidNode(
          id: StringConstants.workspaceRoot,
          label: 'Diagram Node',
        ),
      );
    }

    return MermaidParsedGraph(
      diagramType: diagramType,
      direction: direction,
      nodes: nodes,
      edges: edges,
    );
  }

  void _upsertNode(List<MermaidNode> nodes, MermaidNode candidate) {
    if (candidate.id.isEmpty || candidate.label.isEmpty) return;
    final int existingIdx =
        nodes.indexWhere((MermaidNode n) => n.id == candidate.id);
    if (existingIdx < 0) {
      nodes.add(candidate);
      return;
    }
    final MermaidNode existing = nodes[existingIdx];
    final bool existingIsBare =
        existing.label == existing.id && existing.sublabel == null;
    final bool candidateIsRicher =
        candidate.label != candidate.id || candidate.sublabel != null;
    if (existingIsBare && candidateIsRicher) {
      nodes[existingIdx] = candidate;
    }
  }

  void _parseMermaidLine(
    String line,
    List<MermaidNode> nodes,
    List<MermaidEdge> edges,
  ) {
    final RegExp arrowPattern = RegExp(r'(-->|---|->>|==>|-.->)');
    if (line.contains(arrowPattern)) {
      final List<String> parts = line.split(arrowPattern);
      if (parts.length >= 2) {
        final String left = parts[0].trim();
        final String right = parts[1].replaceAll(RegExp(r'\|.*?\|'), '').trim();

        final MermaidNode nodeA = extractNode(left);
        final MermaidNode nodeB = extractNode(right);

        _upsertNode(nodes, nodeA);
        _upsertNode(nodes, nodeB);

        final RegExpMatch? edgeLabelMatch =
            RegExp(r'\|(.*?)\|').firstMatch(line);
        final String? edgeLabel = edgeLabelMatch?.group(1)?.trim();

        edges.add(
          MermaidEdge(fromId: nodeA.id, toId: nodeB.id, label: edgeLabel),
        );
      }
    } else {
      final MermaidNode node = extractNode(line);
      _upsertNode(nodes, node);
    }
  }

  /// Extracts a [MermaidNode] from a single node definition string.
  MermaidNode extractNode(String text) {
    // Formats: id["Label<br/>Sublabel"], id["Label"], id[Label], id(Label), id[(Label)], id
    final RegExpMatch? sublabelMatch = RegExp(
      r'([A-Za-z0-9_]+)\s*\["?(.*?)<br\s*/?>(.*?)"?\]',
    ).firstMatch(text);
    if (sublabelMatch != null) {
      return MermaidNode(
        id: sublabelMatch.group(1)!,
        label: cleanMermaidLabel(sublabelMatch.group(2)!),
        sublabel: cleanMermaidLabel(sublabelMatch.group(3)!),
      );
    }

    final RegExpMatch? bracketMatch =
        RegExp(r'([A-Za-z0-9_]+)\s*\["?(.*?)"?\]').firstMatch(text);
    if (bracketMatch != null) {
      return MermaidNode(
        id: bracketMatch.group(1)!,
        label: cleanMermaidLabel(bracketMatch.group(2)!),
      );
    }

    final RegExpMatch? diamondMatch =
        RegExp(r'([A-Za-z0-9_]+)\s*\{"?(.*?)"?\}').firstMatch(text);
    if (diamondMatch != null) {
      return MermaidNode(
        id: diamondMatch.group(1)!,
        label: cleanMermaidLabel(diamondMatch.group(2)!),
      );
    }

    final RegExpMatch? stadiumMatch =
        RegExp(r'([A-Za-z0-9_]+)\s*\(\["?(.*?)"?\]\)').firstMatch(text);
    if (stadiumMatch != null) {
      return MermaidNode(
        id: stadiumMatch.group(1)!,
        label: cleanMermaidLabel(stadiumMatch.group(2)!),
      );
    }

    final RegExpMatch? cylinderMatch =
        RegExp(r'([A-Za-z0-9_]+)\s*\[\("?(.*?)"?\)\]').firstMatch(text);
    if (cylinderMatch != null) {
      return MermaidNode(
        id: cylinderMatch.group(1)!,
        label: cleanMermaidLabel(cylinderMatch.group(2)!),
      );
    }

    final RegExpMatch? circleMatch =
        RegExp(r'([A-Za-z0-9_]+)\s*\(\("?(.*?)"?\)\)').firstMatch(text);
    if (circleMatch != null) {
      return MermaidNode(
        id: circleMatch.group(1)!,
        label: cleanMermaidLabel(circleMatch.group(2)!),
      );
    }

    final RegExpMatch? parenMatch =
        RegExp(r'([A-Za-z0-9_]+)\s*\("?(.*?)"?\)').firstMatch(text);
    if (parenMatch != null) {
      return MermaidNode(
        id: parenMatch.group(1)!,
        label: cleanMermaidLabel(parenMatch.group(2)!),
      );
    }

    final String cleaned =
        text.replaceAll(RegExp(r'[^A-Za-z0-9_ ]'), '').trim();
    return MermaidNode(id: cleaned, label: cleaned);
  }

  /// Cleans quotation marks and enclosing brackets from [raw].
  static String cleanMermaidLabel(String raw) {
    String label = raw.trim();
    while ((label.startsWith('"') && label.endsWith('"')) ||
        (label.startsWith("'") && label.endsWith("'")) ||
        (label.startsWith('(') && label.endsWith(')')) ||
        (label.startsWith('[') && label.endsWith(']')) ||
        (label.startsWith('{') && label.endsWith('}'))) {
      if (label.length <= 1) break;
      label = label.substring(1, label.length - 1).trim();
    }
    return label;
  }
}
