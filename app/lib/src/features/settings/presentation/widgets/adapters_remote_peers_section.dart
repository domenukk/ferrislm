import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../data/adapters_and_placement_config_dto.dart';
import 'adapters_and_placement_card.dart';

/// Section rendering active Placement Remote Peers and inline add form.
class AdaptersRemotePeersSection extends StatefulWidget {
  final List<PlacementRemotePeerDto> remotePeers;
  final bool Function(String url, String layersText) onAddPeer;
  final ValueChanged<int> onRemovePeer;

  const AdaptersRemotePeersSection({
    super.key,
    required this.remotePeers,
    required this.onAddPeer,
    required this.onRemovePeer,
  });

  @override
  State<AdaptersRemotePeersSection> createState() =>
      _AdaptersRemotePeersSectionState();
}

class _AdaptersRemotePeersSectionState
    extends State<AdaptersRemotePeersSection> {
  late final TextEditingController _newPeerUrlController;
  late final TextEditingController _newPeerLayersController;
  bool _isAddingPeer = false;

  @override
  void initState() {
    super.initState();
    _newPeerUrlController = TextEditingController();
    _newPeerLayersController = TextEditingController();
  }

  @override
  void dispose() {
    _newPeerUrlController.dispose();
    _newPeerLayersController.dispose();
    super.dispose();
  }

  void _handleAdd() {
    final String url = _newPeerUrlController.text.trim();
    final String layersText = _newPeerLayersController.text.trim();
    if (url.isEmpty || layersText.isEmpty) return;
    final bool added = widget.onAddPeer(url, layersText);
    if (!added) return;
    setState(() {
      _isAddingPeer = false;
      _newPeerUrlController.clear();
      _newPeerLayersController.clear();
    });
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _buildHeader(theme),
        const SizedBox(height: LayoutConstants.spacingTiny),
        if (_isAddingPeer) ...<Widget>[
          _buildAddPeerForm(theme),
          const SizedBox(height: LayoutConstants.spacingTiny),
        ],
        _buildActivePeersList(theme),
      ],
    );
  }

  Widget _buildHeader(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.adaptersCompactWidthBreakpoint;
        return Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            Expanded(
              child: Text(
                isCompact
                    ? EngineSettingsConstants.adaptersRemotePeersCompactLabel
                    : EngineSettingsConstants.adaptersRemotePeersLabel,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
                overflow: TextOverflow.ellipsis,
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            FilledButton.tonalIcon(
              key: AdaptersAndPlacementCard.addRemotePeerButtonKey,
              onPressed: () => setState(() => _isAddingPeer = !_isAddingPeer),
              icon: Icon(
                _isAddingPeer ? Icons.close : Icons.add,
                size: LayoutConstants.iconSizeSmall,
              ),
              label: Text(
                _isAddingPeer
                    ? AdaptersAndPlacementCard.cancelButtonLabel
                    : (isCompact
                        ? AdaptersAndPlacementCard.addButtonLabel
                        : AdaptersAndPlacementCard.addPeerButtonLabel),
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _buildAddPeerForm(ThemeData theme) {
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingSmall),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: LayoutConstants.subtleBorderAlpha,
        ),
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          TextField(
            key: AdaptersAndPlacementCard.remotePeerUrlFieldKey,
            controller: _newPeerUrlController,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
            decoration: const InputDecoration(
              labelText: EngineSettingsConstants.adaptersPeerUrlLabel,
              isDense: true,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          TextField(
            key: AdaptersAndPlacementCard.remotePeerLayersFieldKey,
            controller: _newPeerLayersController,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
            decoration: const InputDecoration(
              labelText: EngineSettingsConstants.adaptersPeerLayersLabel,
              isDense: true,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          Align(
            alignment: Alignment.centerRight,
            child: FilledButton(
              key: AdaptersAndPlacementCard.confirmAddRemotePeerButtonKey,
              onPressed: _handleAdd,
              child: const Text(AdaptersAndPlacementCard.addButtonLabel),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildActivePeersList(ThemeData theme) {
    if (widget.remotePeers.isEmpty) {
      return Padding(
        padding: const EdgeInsets.symmetric(
          vertical: LayoutConstants.spacingTiny,
        ),
        child: Text(
          EngineSettingsConstants.adaptersNoRemotePeersText,
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      );
    }

    return Column(
      key: AdaptersAndPlacementCard.remotePeersListKey,
      children: List<Widget>.generate(
        widget.remotePeers.length,
        (int index) {
          final PlacementRemotePeerDto peer = widget.remotePeers[index];
          return ListTile(
            dense: true,
            visualDensity: VisualDensity.compact,
            contentPadding: EdgeInsets.zero,
            minLeadingWidth: LayoutConstants.iconSizeSmallMedium,
            horizontalTitleGap: LayoutConstants.spacingSmall,
            leading: const Icon(
              Icons.cloud_outlined,
              size: LayoutConstants.iconSizeSmallMedium,
            ),
            title: Text(
              peer.url,
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              ),
            ),
            subtitle: Text(
              '${AdaptersAndPlacementCard.layersPrefix}${peer.layers.toDotRange()}',
            ),
            trailing: IconButton(
              key: AdaptersAndPlacementCard.removePeerButtonKey(index),
              visualDensity: VisualDensity.compact,
              icon: const Icon(
                Icons.delete_outline,
                size: LayoutConstants.iconSizeSmallMedium,
              ),
              onPressed: () => widget.onRemovePeer(index),
            ),
          );
        },
      ),
    );
  }
}
