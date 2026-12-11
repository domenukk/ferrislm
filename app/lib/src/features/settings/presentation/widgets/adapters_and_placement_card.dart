import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../../../rust/api/embedded_server.dart' as frb_embedded_server;
import '../../data/settings_config_gateway.dart';
import 'adapters_cluster_peers_section.dart';
import 'adapters_control_vectors_section.dart';
import 'adapters_remote_peers_section.dart';
import 'adapters_split_mode_and_range_section.dart';
import 'collapsible_settings_card.dart';

export 'adapters_cluster_peers_section.dart';
export 'adapters_control_vectors_section.dart';
export 'adapters_remote_peers_section.dart';
export 'adapters_split_mode_and_range_section.dart';

/// Settings › Models & Hardware card exposing `[adapters]` (control vectors/activation steering),
/// `[engine.placement]` (multi-GPU split mode), and `[placement]` (worker layer range & remote peers) (`L151.B.3`).
class AdaptersAndPlacementCard extends ConsumerStatefulWidget {
  const AdaptersAndPlacementCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.onChanged,
    this.collapsible = false,
    this.initiallyExpanded = true,
  });

  final SettingsConfigGateway? gateway;
  final ConfigAdaptersAndPlacementDto? initialConfig;
  final ValueChanged<ConfigAdaptersAndPlacementDto>? onChanged;
  final bool collapsible;
  final bool initiallyExpanded;

  static const Key cardKey =
      Key(EngineSettingsConstants.adaptersPlacementCardKey);
  static const Key splitModeSegmentedButtonKey =
      Key(EngineSettingsConstants.adaptersSplitModeSegmentedButtonKey);
  static const Key workerLayerRangeFieldKey =
      Key(EngineSettingsConstants.adaptersWorkerLayerRangeFieldKey);
  static const Key controlVectorsListKey =
      Key(EngineSettingsConstants.adaptersControlVectorsListKey);
  static const Key addControlVectorButtonKey =
      Key(EngineSettingsConstants.adaptersAddControlVectorButtonKey);
  static const Key controlVectorPathFieldKey =
      Key(EngineSettingsConstants.adaptersControlVectorPathFieldKey);
  static const Key controlVectorScaleSliderKey =
      Key(EngineSettingsConstants.adaptersControlVectorScaleSliderKey);
  static const Key controlVectorScaleValueKey =
      Key(EngineSettingsConstants.adaptersControlVectorScaleValueKey);
  static const Key confirmAddControlVectorButtonKey =
      Key(EngineSettingsConstants.adaptersConfirmAddControlVectorButtonKey);
  static const Key controlVectorLayersFieldKey =
      Key(EngineSettingsConstants.adaptersControlVectorLayersFieldKey);
  static const Key remotePeersListKey =
      Key(EngineSettingsConstants.adaptersRemotePeersListKey);
  static const Key addRemotePeerButtonKey =
      Key(EngineSettingsConstants.adaptersAddRemotePeerButtonKey);
  static const Key remotePeerUrlFieldKey =
      Key(EngineSettingsConstants.adaptersRemotePeerUrlFieldKey);
  static const Key remotePeerLayersFieldKey =
      Key(EngineSettingsConstants.adaptersRemotePeerLayersFieldKey);
  static const Key confirmAddRemotePeerButtonKey =
      Key(EngineSettingsConstants.adaptersConfirmAddRemotePeerButtonKey);
  static const Key clusterRoutingModeSelectorKey =
      Key(EngineSettingsConstants.adaptersClusterRoutingModeSelectorKey);
  static const Key activationDtypeSelectorKey =
      Key(EngineSettingsConstants.adaptersActivationDtypeSelectorKey);
  static const Key pipelineTopologySelectorKey =
      Key(EngineSettingsConstants.adaptersPipelineTopologySelectorKey);
  static const Key clusterPairUriFieldKey =
      Key(EngineSettingsConstants.adaptersClusterPairUriFieldKey);
  static const Key clusterPairNodeButtonKey =
      Key(EngineSettingsConstants.adaptersClusterPairNodeButtonKey);
  static const Key clusterPeersSummaryKey =
      Key(EngineSettingsConstants.adaptersClusterPeersSummaryKey);
  static const Key clusterPeersToggleButtonKey =
      Key(EngineSettingsConstants.adaptersClusterPeersToggleButtonKey);
  static const Key clusterPeersListKey =
      Key(EngineSettingsConstants.adaptersClusterPeersListKey);
  static const Key errorBannerKey =
      Key(EngineSettingsConstants.adaptersPlacementErrorBannerKey);

  static const String cardTitle = EngineSettingsConstants.adaptersCardTitle;
  static const String cardCompactTitle = 'Adapters & Placement';
  static const String cardSubtitle =
      EngineSettingsConstants.adaptersCardSubtitle;
  static const String splitModeNoneLabel = 'None';
  static const String splitModeLayerLabel = 'Layer';
  static const String splitModeRowLabel = 'Row';
  static const String cancelButtonLabel = 'Cancel';
  static const String addButtonLabel = 'Add';
  static const String addVectorButtonLabel = 'Add Vector';
  static const String addPeerButtonLabel = 'Add Peer';
  static const String scalePrefix = 'Scale: ';
  static const String scaleSuffix = 'x';
  static const String layersPrefix = 'Layers ';

  static String invalidLayerRangeError(String input) =>
      'Invalid layer range "$input" (expected start..end, e.g. 0..16).';

  static Key splitModeSegmentKey(SplitModeUi mode) =>
      Key('adapters_split_mode_segment_${mode.name}');
  static Key removeCvButtonKey(int index) => Key('adapters_remove_cv_$index');
  static Key removePeerButtonKey(int index) =>
      Key('placement_remove_peer_$index');
  static Key clusterRoutingModeSegmentKey(ClusterRoutingModeUi mode) =>
      Key('placement_cluster_routing_mode_${mode.name}');
  static Key activationDtypeChipKey(WireActivationDTypeUi dtype) =>
      Key('placement_activation_dtype_${dtype.name}');
  static Key pipelineTopologyChipKey(PipelineTopologyUi topology) =>
      Key('placement_pipeline_topology_${topology.name}');
  static Key removeClusterPeerButtonKey(int index) =>
      Key('placement_remove_cluster_peer_$index');

  @override
  ConsumerState<AdaptersAndPlacementCard> createState() =>
      _AdaptersAndPlacementCardState();
}

class _AdaptersAndPlacementCardState
    extends ConsumerState<AdaptersAndPlacementCard> {
  late ConfigAdaptersAndPlacementDto _config;
  late final TextEditingController _workerRangeController;
  String? _errorMessage;
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigAdaptersAndPlacementDto();
    _workerRangeController = TextEditingController(
      text: _config.workerLayerRange?.toDotRange() ?? '',
    );
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant AdaptersAndPlacementCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(_updatesSub, tag: 'AdaptersAndPlacementCard'),
      );
      _updatesSub = null;
      _hydrateFromGateway();
    } else if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
        _syncControllers();
      });
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(_updatesSub, tag: 'AdaptersAndPlacementCard'),
    );
    _workerRangeController.dispose();
    super.dispose();
  }

  void _syncControllers() {
    final String currentWorkerRange =
        _config.workerLayerRange?.toDotRange() ?? '';
    if (_workerRangeController.text != currentWorkerRange) {
      _workerRangeController.text = currentWorkerRange;
    }
  }

  void _hydrateFromGateway() {
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'AdaptersAndPlacementCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) return;
        setState(() {
          _config = dto.adaptersAndPlacementConfig;
          _syncControllers();
        });
        if (_config.clusterPeers.isEmpty) {
          _hydrateFfiClusterPeers();
        }
      },
    );

    try {
      _updatesSub = gateway.updates().listen(
        (frb_config.ConfigOverviewDto dto) {
          if (!mounted) return;
          setState(() {
            _config = dto.adaptersAndPlacementConfig;
            _syncControllers();
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
            '[AdaptersAndPlacementCard] updates stream error: $err\n$st',
          );
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[AdaptersAndPlacementCard] updates subscription skipped: $err',
      );
    }
  }

  void _hydrateFfiClusterPeers() {
    if (!frb_embedded_server
        .EmbeddedServerFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    runFutureSafely<List<frb_embedded_server.ClusterPeerSummaryDto>>(
      frb_embedded_server.listClusterPeers,
      tag: 'AdaptersAndPlacementCard.listClusterPeers',
      onValue: (List<frb_embedded_server.ClusterPeerSummaryDto> peers) {
        if (!mounted || peers.isEmpty || _config.clusterPeers.isNotEmpty) {
          return;
        }
        final List<ClusterPeerEntryDto> mapped = peers
            .map(
              (frb_embedded_server.ClusterPeerSummaryDto p) =>
                  ClusterPeerEntryDto(
                slug: p.slug,
                url: p.url,
                tokenRef: p.tokenRef,
                routing: p.routingEnabled,
                pipeline: p.pipelineEnabled,
                mcp: p.mcpEnabled,
                layers:
                    p.layers != null ? LayerRangeDto.tryParse(p.layers!) : null,
                status: p.status,
                hostedModels: p.hostedModels,
              ),
            )
            .toList();
        setState(() {
          _config = _config.copyWith(clusterPeers: mapped);
        });
      },
    );
  }

  Future<void> _applyPatch(AdaptersAndPlacementPatch patch) async {
    final ConfigAdaptersAndPlacementDto next = patch.toDto(base: _config);
    setState(() {
      _errorMessage = null;
      _config = next;
    });
    widget.onChanged?.call(next);

    try {
      await _effectiveGateway.applyPatch(patch);
    } on Object catch (err, st) {
      debugPrint('[AdaptersAndPlacementCard] applyPatch error: $err\n$st');
      if (!mounted) {
        return;
      }
      setState(() {
        _errorMessage = err.toString();
      });
    }
  }

  void _handleWorkerRangeSubmitted(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) {
      _applyPatch(AdaptersAndPlacementPatch(clearWorkerLayerRange: true));
      return;
    }
    final LayerRangeDto? parsed = LayerRangeDto.tryParse(trimmed);
    if (parsed != null) {
      _applyPatch(AdaptersAndPlacementPatch(workerLayerRange: parsed));
    } else {
      setState(() {
        _errorMessage =
            AdaptersAndPlacementCard.invalidLayerRangeError(trimmed);
      });
    }
  }

  void _handleCvLayersSubmitted(String raw) {
    final String trimmed = raw.trim();
    if (trimmed.isEmpty) {
      _applyPatch(AdaptersAndPlacementPatch(clearControlVectorLayers: true));
      return;
    }
    final LayerRangeDto? parsed = LayerRangeDto.tryParse(trimmed);
    if (parsed != null) {
      _applyPatch(AdaptersAndPlacementPatch(controlVectorLayers: parsed));
    } else {
      setState(() {
        _errorMessage =
            AdaptersAndPlacementCard.invalidLayerRangeError(trimmed);
      });
    }
  }

  void _handleAddControlVector(String path, double scale) {
    try {
      final ControlVectorEntryDto entry =
          ControlVectorEntryDto.checked(path: path, scale: scale);
      final List<ControlVectorEntryDto> nextList = <ControlVectorEntryDto>[
        ..._config.controlVectors,
        entry,
      ];
      _applyPatch(AdaptersAndPlacementPatch(controlVectors: nextList));
    } on ArgumentError catch (err) {
      debugPrint('[AdaptersAndPlacementCard] invalid control vector: $err');
      setState(() {
        _errorMessage = err.message?.toString() ?? err.toString();
      });
    }
  }

  void _handleRemoveControlVector(int index) {
    final List<ControlVectorEntryDto> nextList =
        List<ControlVectorEntryDto>.from(_config.controlVectors)
          ..removeAt(index);
    if (nextList.isEmpty) {
      _applyPatch(AdaptersAndPlacementPatch(clearControlVectors: true));
    } else {
      _applyPatch(AdaptersAndPlacementPatch(controlVectors: nextList));
    }
  }

  bool _handleAddRemotePeer(String url, String layersText) {
    try {
      final LayerRangeDto layers = LayerRangeDto.parse(layersText);
      final PlacementRemotePeerDto peer =
          PlacementRemotePeerDto.checked(url: url, layers: layers);
      final List<PlacementRemotePeerDto> nextPeers = <PlacementRemotePeerDto>[
        ..._config.remotePeers,
        peer,
      ];
      _applyPatch(AdaptersAndPlacementPatch(remotePeers: nextPeers));
      return true;
    } on ArgumentError catch (err) {
      debugPrint('[AdaptersAndPlacementCard] invalid remote peer: $err');
      setState(() {
        _errorMessage = err.message?.toString() ?? err.toString();
      });
      return false;
    }
  }

  void _handleRemoveRemotePeer(int index) {
    final List<PlacementRemotePeerDto> nextPeers =
        List<PlacementRemotePeerDto>.from(_config.remotePeers)..removeAt(index);
    if (nextPeers.isEmpty) {
      _applyPatch(AdaptersAndPlacementPatch(clearRemotePeers: true));
    } else {
      _applyPatch(AdaptersAndPlacementPatch(remotePeers: nextPeers));
    }
  }

  void _handleClusterRoutingModeChanged(ClusterRoutingModeUi mode) {
    _applyPatch(AdaptersAndPlacementPatch(routingMode: mode));
  }

  void _handleActivationDtypeChanged(WireActivationDTypeUi dtype) {
    _applyPatch(AdaptersAndPlacementPatch(activationDtype: dtype));
  }

  void _handlePipelineTopologyChanged(PipelineTopologyUi topology) {
    _applyPatch(AdaptersAndPlacementPatch(topology: topology));
  }

  bool _handlePairClusterNodeUri(String rawUri) {
    try {
      final ClusterPeerEntryDto parsed =
          ClusterPairingUriValidator.parse(rawUri);
      final List<ClusterPeerEntryDto> nextPeers =
          List<ClusterPeerEntryDto>.from(_config.clusterPeers);
      final int existingIndex = nextPeers.indexWhere(
        (ClusterPeerEntryDto p) => p.slug == parsed.slug,
      );
      if (existingIndex >= 0) {
        nextPeers[existingIndex] = parsed;
      } else {
        nextPeers.add(parsed);
      }
      _applyPatch(AdaptersAndPlacementPatch(clusterPeers: nextPeers));
      if (frb_embedded_server
          .EmbeddedServerFfiBindings.isActiveOrRustInitialized) {
        runFutureSafely<frb_embedded_server.ClusterPeerSummaryDto>(
          () => frb_embedded_server.pairClusterNodeUri(uri: rawUri),
          tag: 'AdaptersAndPlacementCard.pairClusterNodeUri',
          onValue: (_) {},
        );
      }
      return true;
    } on ArgumentError catch (err) {
      debugPrint('[AdaptersAndPlacementCard] invalid cluster pair URI: $err');
      setState(() {
        _errorMessage = err.message?.toString() ?? err.toString();
      });
      return false;
    } on FormatException catch (err) {
      debugPrint('[AdaptersAndPlacementCard] malformed cluster pair URI: $err');
      setState(() {
        _errorMessage = err.message;
      });
      return false;
    }
  }

  void _handleRemoveClusterPeer(int index) {
    final List<ClusterPeerEntryDto> nextPeers =
        List<ClusterPeerEntryDto>.from(_config.clusterPeers);
    final ClusterPeerEntryDto removed = nextPeers.removeAt(index);
    if (nextPeers.isEmpty) {
      _applyPatch(AdaptersAndPlacementPatch(clearClusterPeers: true));
    } else {
      _applyPatch(AdaptersAndPlacementPatch(clusterPeers: nextPeers));
    }
    if (frb_embedded_server
        .EmbeddedServerFfiBindings.isActiveOrRustInitialized) {
      runFutureSafely<bool>(
        () => frb_embedded_server.removeClusterPeer(slugOrUrl: removed.slug),
        tag: 'AdaptersAndPlacementCard.removeClusterPeer',
        onValue: (_) {},
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final String splitLabel = switch (_config.splitMode) {
      SplitModeUi.none => AdaptersAndPlacementCard.splitModeNoneLabel,
      SplitModeUi.layer => AdaptersAndPlacementCard.splitModeLayerLabel,
      SplitModeUi.row => AdaptersAndPlacementCard.splitModeRowLabel,
    };
    final int peerCount =
        _config.remotePeers.length + _config.clusterPeers.length;
    final String summary =
        'Split: $splitLabel · ${_config.controlVectors.length} vectors · $peerCount peers';

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isNarrow = constraints.maxWidth <
            LayoutConstants.adaptersCardTitleCompactBreakpoint;
        final String effectiveTitle = isNarrow
            ? AdaptersAndPlacementCard.cardCompactTitle
            : AdaptersAndPlacementCard.cardTitle;
        return CollapsibleSettingsCard(
          cardKey: AdaptersAndPlacementCard.cardKey,
          margin: const EdgeInsets.only(bottom: LayoutConstants.spacingMedium),
          icon: Icons.layers_outlined,
          title: effectiveTitle,
          summary: summary,
          collapsible: widget.collapsible,
          initiallyExpanded: widget.initiallyExpanded,
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              const SizedBox(height: LayoutConstants.spacingTiny),
              Text(
                AdaptersAndPlacementCard.cardSubtitle,
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                ),
              ),
              if (_errorMessage != null) ...<Widget>[
                const SizedBox(height: LayoutConstants.spacingSmall),
                Container(
                  key: AdaptersAndPlacementCard.errorBannerKey,
                  padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
                  decoration: BoxDecoration(
                    color: theme.colorScheme.errorContainer,
                    borderRadius:
                        BorderRadius.circular(LayoutConstants.radiusSmall),
                  ),
                  child: Row(
                    children: <Widget>[
                      Icon(
                        Icons.error_outline,
                        size: LayoutConstants.iconSizeSmallMedium,
                        color: theme.colorScheme.onErrorContainer,
                      ),
                      const SizedBox(width: LayoutConstants.spacingSmall),
                      Expanded(
                        child: Text(
                          _errorMessage!,
                          style: theme.textTheme.bodySmall?.copyWith(
                            color: theme.colorScheme.onErrorContainer,
                          ),
                        ),
                      ),
                    ],
                  ),
                ),
              ],
              const SizedBox(height: LayoutConstants.spacingSmall),
              AdaptersSplitModeAndRangeSection(
                splitMode: _config.splitMode,
                workerRangeController: _workerRangeController,
                onSplitModeChanged: (SplitModeUi mode) {
                  _applyPatch(AdaptersAndPlacementPatch(splitMode: mode));
                },
                onWorkerRangeSubmitted: _handleWorkerRangeSubmitted,
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              AdaptersControlVectorsSection(
                controlVectors: _config.controlVectors,
                controlVectorLayers: _config.controlVectorLayers,
                onCvLayersSubmitted: _handleCvLayersSubmitted,
                onAddVector: _handleAddControlVector,
                onRemoveVector: _handleRemoveControlVector,
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              AdaptersRemotePeersSection(
                remotePeers: _config.remotePeers,
                onAddPeer: _handleAddRemotePeer,
                onRemovePeer: _handleRemoveRemotePeer,
              ),
              const SizedBox(height: LayoutConstants.spacingSmall),
              AdaptersClusterPeersSection(
                routingMode: _config.routingMode,
                activationDtype: _config.activationDtype,
                topology: _config.topology,
                clusterPeers: _config.clusterPeers,
                onRoutingModeChanged: _handleClusterRoutingModeChanged,
                onActivationDtypeChanged: _handleActivationDtypeChanged,
                onTopologyChanged: _handlePipelineTopologyChanged,
                onPairClusterNode: _handlePairClusterNodeUri,
                onRemoveClusterPeer: _handleRemoveClusterPeer,
              ),
            ],
          ),
        );
      },
    );
  }
}
