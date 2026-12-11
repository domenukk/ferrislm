import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../data/adapters_and_placement_config_dto.dart';
import 'adapters_and_placement_card.dart';

/// Section rendering `[placement]` cluster routing mode, wire precision (`activation_dtype`),
/// transport topology (`topology`), 1-click `flm-node://pair?...` node pairing, and a compact
/// collapsible paired-device list that stays bounded even with 20+ phones (`L162.D.1`).
class AdaptersClusterPeersSection extends StatefulWidget {
  final ClusterRoutingModeUi routingMode;
  final WireActivationDTypeUi activationDtype;
  final PipelineTopologyUi topology;
  final List<ClusterPeerEntryDto> clusterPeers;
  final ValueChanged<ClusterRoutingModeUi> onRoutingModeChanged;
  final ValueChanged<WireActivationDTypeUi> onActivationDtypeChanged;
  final ValueChanged<PipelineTopologyUi> onTopologyChanged;
  final bool Function(String uri) onPairClusterNode;
  final ValueChanged<int> onRemoveClusterPeer;

  const AdaptersClusterPeersSection({
    super.key,
    required this.routingMode,
    this.activationDtype = ConfigAdaptersAndPlacementDto.defaultActivationDtype,
    this.topology = ConfigAdaptersAndPlacementDto.defaultTopology,
    required this.clusterPeers,
    required this.onRoutingModeChanged,
    required this.onActivationDtypeChanged,
    required this.onTopologyChanged,
    required this.onPairClusterNode,
    required this.onRemoveClusterPeer,
  });

  @override
  State<AdaptersClusterPeersSection> createState() =>
      _AdaptersClusterPeersSectionState();
}

class _AdaptersClusterPeersSectionState
    extends State<AdaptersClusterPeersSection> {
  late final TextEditingController _pairUriController;
  bool _showAllPeers = false;

  @override
  void initState() {
    super.initState();
    _pairUriController = TextEditingController();
  }

  @override
  void dispose() {
    _pairUriController.dispose();
    super.dispose();
  }

  void _handlePairSubmitted() {
    final bool paired = widget.onPairClusterNode(_pairUriController.text);
    if (paired) {
      _pairUriController.clear();
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.adaptersCompactWidthBreakpoint;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Text(
              isCompact
                  ? EngineSettingsConstants.adaptersClusterSectionCompactTitle
                  : EngineSettingsConstants.adaptersClusterSectionTitle,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.bold,
              ),
              overflow: TextOverflow.ellipsis,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            _buildSectionLabel(
              theme,
              EngineSettingsConstants.adaptersClusterRoutingModeLabel,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            _buildChipSelector<ClusterRoutingModeUi>(
              selectorKey:
                  AdaptersAndPlacementCard.clusterRoutingModeSelectorKey,
              values: ClusterRoutingModeUi.values,
              selected: widget.routingMode,
              chipKey: AdaptersAndPlacementCard.clusterRoutingModeSegmentKey,
              labelOf: (ClusterRoutingModeUi mode) =>
                  isCompact ? mode.compactLabel : mode.displayName,
              onSelected: widget.onRoutingModeChanged,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildSectionLabel(
              theme,
              EngineSettingsConstants.adaptersActivationDtypeLabel,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            _buildChipSelector<WireActivationDTypeUi>(
              selectorKey: AdaptersAndPlacementCard.activationDtypeSelectorKey,
              values: WireActivationDTypeUi.values,
              selected: widget.activationDtype,
              chipKey: AdaptersAndPlacementCard.activationDtypeChipKey,
              labelOf: (WireActivationDTypeUi dtype) =>
                  isCompact ? dtype.compactLabel : dtype.label,
              onSelected: widget.onActivationDtypeChanged,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildSectionLabel(
              theme,
              EngineSettingsConstants.adaptersPipelineTopologyLabel,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            _buildChipSelector<PipelineTopologyUi>(
              selectorKey: AdaptersAndPlacementCard.pipelineTopologySelectorKey,
              values: PipelineTopologyUi.values,
              selected: widget.topology,
              chipKey: AdaptersAndPlacementCard.pipelineTopologyChipKey,
              labelOf: (PipelineTopologyUi topo) =>
                  isCompact ? topo.compactLabel : topo.label,
              onSelected: widget.onTopologyChanged,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildPairUriRow(theme, isCompact),
            const SizedBox(height: LayoutConstants.spacingTiny),
            _buildClusterPeersList(theme),
          ],
        );
      },
    );
  }

  Widget _buildSectionLabel(ThemeData theme, String label) {
    return Text(
      label,
      style: theme.textTheme.labelMedium?.copyWith(
        fontWeight: FontWeight.w600,
      ),
      overflow: TextOverflow.ellipsis,
    );
  }

  Widget _buildChipSelector<T>({
    required Key selectorKey,
    required List<T> values,
    required T selected,
    required Key Function(T) chipKey,
    required String Function(T) labelOf,
    required ValueChanged<T> onSelected,
  }) {
    return KeyedSubtree(
      key: selectorKey,
      child: Wrap(
        spacing: LayoutConstants.spacingSmall,
        runSpacing: LayoutConstants.spacingTiny,
        children: values.map((T option) {
          final bool isSelected = selected == option;
          return ChoiceChip(
            key: chipKey(option),
            label: Text(
              labelOf(option),
              overflow: TextOverflow.ellipsis,
            ),
            selected: isSelected,
            side: BorderSide.none,
            visualDensity: VisualDensity.compact,
            onSelected: (bool next) {
              if (next) {
                onSelected(option);
              }
            },
          );
        }).toList(growable: false),
      ),
    );
  }

  Widget _buildPairUriRow(ThemeData theme, bool isCompact) {
    final Widget pairField = TextField(
      key: AdaptersAndPlacementCard.clusterPairUriFieldKey,
      controller: _pairUriController,
      style: theme.textTheme.bodyMedium?.copyWith(
        fontFamily: ThemeConstants.monospaceFontFamily,
        fontFamilyFallback: ThemeConstants.monospaceFontFallback,
      ),
      decoration: InputDecoration(
        labelText: EngineSettingsConstants.adaptersClusterPairUriLabel,
        hintText: EngineSettingsConstants.adaptersClusterPairUriHint,
        isDense: true,
        filled: true,
        fillColor: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: LayoutConstants.subtleBorderAlpha,
        ),
        border: OutlineInputBorder(
          borderSide: BorderSide.none,
          borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
        ),
        prefixIcon: Icon(
          Icons.link,
          size: LayoutConstants.iconSizeSmallMedium,
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
      onSubmitted: (String _) => _handlePairSubmitted(),
    );

    final Widget pairButton = FilledButton.tonalIcon(
      key: AdaptersAndPlacementCard.clusterPairNodeButtonKey,
      onPressed: _handlePairSubmitted,
      icon: Icon(
        Icons.add_link,
        size: LayoutConstants.iconSizeSmall,
        color: theme.colorScheme.onSecondaryContainer,
      ),
      label: Text(
        isCompact
            ? EngineSettingsConstants.adaptersClusterPairCompactButtonLabel
            : EngineSettingsConstants.adaptersClusterPairButtonLabel,
      ),
    );

    if (isCompact) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          pairField,
          const SizedBox(height: LayoutConstants.spacingTiny),
          Align(
            alignment: Alignment.centerRight,
            child: pairButton,
          ),
        ],
      );
    }

    return Row(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Expanded(child: pairField),
        const SizedBox(width: LayoutConstants.spacingSmall),
        pairButton,
      ],
    );
  }

  Widget _buildClusterPeersList(ThemeData theme) {
    final int total = widget.clusterPeers.length;
    if (total == 0) {
      return Padding(
        padding: const EdgeInsets.symmetric(
          vertical: LayoutConstants.spacingTiny,
        ),
        child: Text(
          EngineSettingsConstants.adaptersNoClusterPeersText,
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      );
    }

    final bool hasOverflow =
        total > EngineSettingsConstants.adaptersClusterInitialVisiblePeers;
    final String summaryText = total == 1
        ? EngineSettingsConstants.adaptersClusterPairedDeviceSingular
        : '$total${EngineSettingsConstants.adaptersClusterPairedDevicesSuffix}';
    final int previewCount = hasOverflow
        ? EngineSettingsConstants.adaptersClusterInitialVisiblePeers
        : total;

    final Widget listBody = (hasOverflow && _showAllPeers)
        ? ConstrainedBox(
            constraints: const BoxConstraints(
              maxHeight:
                  EngineSettingsConstants.adaptersClusterExpandedMaxHeight,
            ),
            child: ListView.builder(
              shrinkWrap: true,
              itemCount: total,
              itemBuilder: (BuildContext context, int index) {
                return _buildClusterPeerTile(
                  theme,
                  widget.clusterPeers[index],
                  index,
                );
              },
            ),
          )
        : Column(
            children: List<Widget>.generate(
              previewCount,
              (int index) => _buildClusterPeerTile(
                theme,
                widget.clusterPeers[index],
                index,
              ),
            ),
          );

    return Column(
      key: AdaptersAndPlacementCard.clusterPeersListKey,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        Row(
          children: <Widget>[
            Expanded(
              child: Text(
                summaryText,
                key: AdaptersAndPlacementCard.clusterPeersSummaryKey,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.labelMedium?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant,
                  fontFeatures: const <FontFeature>[
                    FontFeature.tabularFigures(),
                  ],
                ),
              ),
            ),
            if (hasOverflow)
              TextButton.icon(
                key: AdaptersAndPlacementCard.clusterPeersToggleButtonKey,
                style: TextButton.styleFrom(
                  visualDensity: VisualDensity.compact,
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingSmall,
                  ),
                ),
                onPressed: () {
                  setState(() {
                    _showAllPeers = !_showAllPeers;
                  });
                },
                icon: Icon(
                  _showAllPeers ? Icons.expand_less : Icons.expand_more,
                  size: LayoutConstants.iconSizeSmallMedium,
                  color: theme.colorScheme.onSurfaceVariant,
                ),
                label: Text(
                  _showAllPeers
                      ? EngineSettingsConstants.adaptersClusterShowFewerLabel
                      : '${EngineSettingsConstants.adaptersClusterShowAllPrefix}$total',
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                    fontFeatures: const <FontFeature>[
                      FontFeature.tabularFigures(),
                    ],
                  ),
                ),
              ),
          ],
        ),
        const SizedBox(height: LayoutConstants.spacingMicro),
        listBody,
      ],
    );
  }

  Widget _buildClusterPeerTile(
    ThemeData theme,
    ClusterPeerEntryDto peer,
    int index,
  ) {
    final bool isHealthy =
        peer.status.toLowerCase() == ClusterPeerEntryDto.defaultStatus;
    final String statusLabel = isHealthy
        ? EngineSettingsConstants.adaptersClusterStatusHealthyLabel
        : EngineSettingsConstants.adaptersClusterStatusUnreachableLabel;

    return Container(
      margin: const EdgeInsets.only(bottom: LayoutConstants.spacingTiny),
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: LayoutConstants.subtleBorderAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Icon(
            Icons.hub_outlined,
            size: LayoutConstants.iconSizeSmallMedium,
            color: isHealthy
                ? theme.colorScheme.onSurfaceVariant
                : theme.colorScheme.error,
          ),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: _buildClusterPeerDetails(
              theme: theme,
              peer: peer,
              isHealthy: isHealthy,
              statusLabel: statusLabel,
            ),
          ),
          IconButton(
            key: AdaptersAndPlacementCard.removeClusterPeerButtonKey(index),
            visualDensity: VisualDensity.compact,
            icon: Icon(
              Icons.delete_outline,
              size: LayoutConstants.iconSizeSmallMedium,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            onPressed: () => widget.onRemoveClusterPeer(index),
          ),
        ],
      ),
    );
  }

  Widget _buildClusterPeerDetails({
    required ThemeData theme,
    required ClusterPeerEntryDto peer,
    required bool isHealthy,
    required String statusLabel,
  }) {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _buildClusterPeerBadgesWrap(
          theme: theme,
          peer: peer,
          isHealthy: isHealthy,
          statusLabel: statusLabel,
        ),
        const SizedBox(height: LayoutConstants.spacingMicro),
        Text(
          peer.url,
          maxLines: 2,
          overflow: TextOverflow.ellipsis,
          style: theme.textTheme.bodySmall?.copyWith(
            fontFamily: ThemeConstants.monospaceFontFamily,
            fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
        if (peer.layers != null) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingMicro),
          Text(
            '${AdaptersAndPlacementCard.layersPrefix}${peer.layers!.toDotRange()}',
            style: theme.textTheme.bodySmall?.copyWith(
              fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
            ),
          ),
        ],
        if (peer.hostedModels.isNotEmpty) ...<Widget>[
          const SizedBox(height: LayoutConstants.spacingMicro),
          Text(
            '${EngineSettingsConstants.adaptersClusterModelsPrefix}${peer.hostedModels.join(', ')}',
            style: theme.textTheme.bodySmall?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
          ),
        ],
      ],
    );
  }

  Widget _buildClusterPeerBadgesWrap({
    required ThemeData theme,
    required ClusterPeerEntryDto peer,
    required bool isHealthy,
    required String statusLabel,
  }) {
    return Row(
      children: <Widget>[
        Expanded(
          child: FittedBox(
            fit: BoxFit.scaleDown,
            alignment: Alignment.centerLeft,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Text(
                  peer.slug,
                  style: theme.textTheme.bodyMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                    fontFamily: ThemeConstants.monospaceFontFamily,
                    fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                _buildBadgePill(
                  theme: theme,
                  label: statusLabel,
                  backgroundColor: isHealthy
                      ? theme.colorScheme.primaryContainer
                      : theme.colorScheme.errorContainer,
                  foregroundColor: isHealthy
                      ? theme.colorScheme.onPrimaryContainer
                      : theme.colorScheme.onErrorContainer,
                ),
                if (peer.routing) ...<Widget>[
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  _buildRolePill(
                    theme,
                    EngineSettingsConstants.adaptersClusterRoleRoutingLabel,
                  ),
                ],
                if (peer.pipeline) ...<Widget>[
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  _buildRolePill(
                    theme,
                    EngineSettingsConstants.adaptersClusterRolePipelineLabel,
                  ),
                ],
                if (peer.mcp) ...<Widget>[
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  _buildRolePill(
                    theme,
                    EngineSettingsConstants.adaptersClusterRoleMcpLabel,
                  ),
                ],
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _buildRolePill(ThemeData theme, String label) {
    return _buildBadgePill(
      theme: theme,
      label: label,
      backgroundColor: theme.colorScheme.secondaryContainer,
      foregroundColor: theme.colorScheme.onSecondaryContainer,
    );
  }

  Widget _buildBadgePill({
    required ThemeData theme,
    required String label,
    required Color backgroundColor,
    required Color foregroundColor,
  }) {
    return Container(
      padding: const EdgeInsets.symmetric(
        horizontal: LayoutConstants.spacingSmall,
        vertical: LayoutConstants.spacingMicro,
      ),
      decoration: BoxDecoration(
        color: backgroundColor,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Text(
        label,
        style: theme.textTheme.labelSmall?.copyWith(
          color: foregroundColor,
          fontSize: LayoutConstants.fontSizeMicro,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}
