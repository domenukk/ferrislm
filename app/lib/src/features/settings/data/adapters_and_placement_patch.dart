part of 'adapters_and_placement_config_dto.dart';

/// Dynamic patch for `[adapters]`, `[engine.placement]`, and `[placement]` (`L151.B.3`, `L162.D.1`).
final class AdaptersAndPlacementPatch implements SettingsGatewayPatch {
  AdaptersAndPlacementPatch({
    this.splitMode,
    this.routingMode,
    this.activationDtype,
    this.topology,
    this.controlVectors,
    this.clearControlVectors = false,
    this.controlVectorLayers,
    this.clearControlVectorLayers = false,
    this.workerLayerRange,
    this.clearWorkerLayerRange = false,
    this.remotePeers,
    this.clearRemotePeers = false,
    this.clusterPeers,
    this.clearClusterPeers = false,
  });

  factory AdaptersAndPlacementPatch.fromDto(
          ConfigAdaptersAndPlacementDto dto) =>
      AdaptersAndPlacementPatch(
        splitMode: dto.splitMode,
        routingMode: dto.routingMode,
        activationDtype: dto.activationDtype,
        topology: dto.topology,
        controlVectors: dto.controlVectors,
        controlVectorLayers: dto.controlVectorLayers,
        workerLayerRange: dto.workerLayerRange,
        remotePeers: dto.remotePeers,
        clusterPeers: dto.clusterPeers,
      );

  final SplitModeUi? splitMode;
  final ClusterRoutingModeUi? routingMode;
  final WireActivationDTypeUi? activationDtype;
  final PipelineTopologyUi? topology;
  final List<ControlVectorEntryDto>? controlVectors;
  final bool clearControlVectors;
  final LayerRangeDto? controlVectorLayers;
  final bool clearControlVectorLayers;
  final LayerRangeDto? workerLayerRange;
  final bool clearWorkerLayerRange;
  final List<PlacementRemotePeerDto>? remotePeers;
  final bool clearRemotePeers;
  final List<ClusterPeerEntryDto>? clusterPeers;
  final bool clearClusterPeers;

  @override
  void validate() => validateBounds();

  void validateBounds() {
    if (splitMode == null &&
        routingMode == null &&
        activationDtype == null &&
        topology == null &&
        controlVectors == null &&
        !clearControlVectors &&
        controlVectorLayers == null &&
        !clearControlVectorLayers &&
        workerLayerRange == null &&
        !clearWorkerLayerRange &&
        remotePeers == null &&
        !clearRemotePeers &&
        clusterPeers == null &&
        !clearClusterPeers) {
      throw ArgumentError(
          'AdaptersAndPlacementPatch must specify at least one field or clear flag');
    }
    controlVectorLayers?.validate();
    workerLayerRange?.validate();
    if (controlVectors != null) {
      for (final ControlVectorEntryDto entry in controlVectors!) {
        entry.validate();
      }
    }
    if (remotePeers != null) {
      for (final PlacementRemotePeerDto peer in remotePeers!) {
        peer.validate();
      }
    }
    if (clusterPeers != null) {
      for (final ClusterPeerEntryDto peer in clusterPeers!) {
        peer.validate();
      }
    }
  }

  ConfigAdaptersAndPlacementDto toDto({ConfigAdaptersAndPlacementDto? base}) {
    validate();
    final ConfigAdaptersAndPlacementDto resolvedBase =
        base ?? const ConfigAdaptersAndPlacementDto();

    return ConfigAdaptersAndPlacementDto.checked(
      splitMode: splitMode ?? resolvedBase.splitMode,
      routingMode: routingMode ?? resolvedBase.routingMode,
      activationDtype: activationDtype ?? resolvedBase.activationDtype,
      topology: topology ?? resolvedBase.topology,
      controlVectors: clearControlVectors
          ? const <ControlVectorEntryDto>[]
          : (controlVectors ?? resolvedBase.controlVectors),
      controlVectorLayers: clearControlVectorLayers
          ? null
          : (controlVectorLayers ?? resolvedBase.controlVectorLayers),
      workerLayerRange: clearWorkerLayerRange
          ? null
          : (workerLayerRange ?? resolvedBase.workerLayerRange),
      remotePeers: clearRemotePeers
          ? const <PlacementRemotePeerDto>[]
          : (remotePeers ?? resolvedBase.remotePeers),
      clusterPeers: clearClusterPeers
          ? const <ClusterPeerEntryDto>[]
          : (clusterPeers ?? resolvedBase.clusterPeers),
    );
  }

  String applyToTomlText(String tomlText) {
    validate();
    final ConfigAdaptersAndPlacementDto base =
        ConfigAdaptersAndPlacementDto.fromToml(tomlText);
    final ConfigAdaptersAndPlacementDto next = toDto(base: base);
    return next.applyToTomlText(tomlText);
  }

  @override
  bool operator ==(Object other) =>
      identical(this, other) ||
      other is AdaptersAndPlacementPatch &&
          other.splitMode == splitMode &&
          other.routingMode == routingMode &&
          other.activationDtype == activationDtype &&
          other.topology == topology &&
          listEquals(other.controlVectors, controlVectors) &&
          other.clearControlVectors == clearControlVectors &&
          other.controlVectorLayers == controlVectorLayers &&
          other.clearControlVectorLayers == clearControlVectorLayers &&
          other.workerLayerRange == workerLayerRange &&
          other.clearWorkerLayerRange == clearWorkerLayerRange &&
          listEquals(other.remotePeers, remotePeers) &&
          other.clearRemotePeers == clearRemotePeers &&
          listEquals(other.clusterPeers, clusterPeers) &&
          other.clearClusterPeers == clearClusterPeers;

  @override
  int get hashCode => Object.hash(
        splitMode,
        routingMode,
        activationDtype,
        topology,
        controlVectors == null ? null : Object.hashAll(controlVectors!),
        clearControlVectors,
        controlVectorLayers,
        clearControlVectorLayers,
        workerLayerRange,
        clearWorkerLayerRange,
        remotePeers == null ? null : Object.hashAll(remotePeers!),
        clearRemotePeers,
        clusterPeers == null ? null : Object.hashAll(clusterPeers!),
        clearClusterPeers,
      );
}
