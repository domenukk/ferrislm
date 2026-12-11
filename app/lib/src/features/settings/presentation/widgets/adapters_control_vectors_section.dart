import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/widgets/flm_setting_slider.dart';
import '../../data/adapters_and_placement_config_dto.dart';
import 'adapters_and_placement_card.dart';

/// Section rendering active Control Vectors (activation steering) and inline add form.
class AdaptersControlVectorsSection extends StatefulWidget {
  final List<ControlVectorEntryDto> controlVectors;
  final LayerRangeDto? controlVectorLayers;
  final ValueChanged<String> onCvLayersSubmitted;
  final void Function(String path, double scale) onAddVector;
  final ValueChanged<int> onRemoveVector;

  const AdaptersControlVectorsSection({
    super.key,
    required this.controlVectors,
    required this.controlVectorLayers,
    required this.onCvLayersSubmitted,
    required this.onAddVector,
    required this.onRemoveVector,
  });

  @override
  State<AdaptersControlVectorsSection> createState() =>
      _AdaptersControlVectorsSectionState();
}

class _AdaptersControlVectorsSectionState
    extends State<AdaptersControlVectorsSection> {
  late final TextEditingController _cvLayersController;
  late final TextEditingController _newCvPathController;
  double _newCvScale = ControlVectorEntryDto.defaultScale;
  bool _isAddingCv = false;

  @override
  void initState() {
    super.initState();
    _cvLayersController = TextEditingController(
      text: widget.controlVectorLayers?.toArrayLiteral() ?? '',
    );
    _newCvPathController = TextEditingController();
  }

  @override
  void didUpdateWidget(covariant AdaptersControlVectorsSection oldWidget) {
    super.didUpdateWidget(oldWidget);
    final String currentCvLayers =
        widget.controlVectorLayers?.toArrayLiteral() ?? '';
    if (_cvLayersController.text != currentCvLayers) {
      _cvLayersController.text = currentCvLayers;
    }
  }

  @override
  void dispose() {
    _cvLayersController.dispose();
    _newCvPathController.dispose();
    super.dispose();
  }

  void _handleAdd() {
    final String path = _newCvPathController.text.trim();
    if (path.isEmpty) return;
    widget.onAddVector(path, _newCvScale);
    setState(() {
      _isAddingCv = false;
      _newCvPathController.clear();
      _newCvScale = ControlVectorEntryDto.defaultScale;
    });
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        _buildHeaderAndLayersField(theme),
        const SizedBox(height: LayoutConstants.spacingTiny),
        if (_isAddingCv) ...<Widget>[
          _buildAddVectorForm(theme),
          const SizedBox(height: LayoutConstants.spacingTiny),
        ],
        _buildActiveVectorsList(theme),
      ],
    );
  }

  Widget _buildHeaderAndLayersField(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.adaptersCompactWidthBreakpoint;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: <Widget>[
                Expanded(
                  child: Text(
                    isCompact
                        ? EngineSettingsConstants
                            .adaptersControlVectorsCompactLabel
                        : EngineSettingsConstants.adaptersControlVectorsLabel,
                    style: theme.textTheme.titleSmall?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                FilledButton.tonalIcon(
                  key: AdaptersAndPlacementCard.addControlVectorButtonKey,
                  onPressed: () => setState(() => _isAddingCv = !_isAddingCv),
                  icon: Icon(
                    _isAddingCv ? Icons.close : Icons.add,
                    size: LayoutConstants.iconSizeSmall,
                  ),
                  label: Text(
                    _isAddingCv
                        ? AdaptersAndPlacementCard.cancelButtonLabel
                        : (isCompact
                            ? AdaptersAndPlacementCard.addButtonLabel
                            : AdaptersAndPlacementCard.addVectorButtonLabel),
                  ),
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            TextField(
              key: AdaptersAndPlacementCard.controlVectorLayersFieldKey,
              controller: _cvLayersController,
              style: theme.textTheme.bodyMedium?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                fontFeatures: const <FontFeature>[
                  FontFeature.tabularFigures(),
                ],
              ),
              decoration: InputDecoration(
                labelText: isCompact
                    ? EngineSettingsConstants.adaptersCvLayerRangeCompactLabel
                    : EngineSettingsConstants.adaptersCvLayerRangeLabel,
                hintText: EngineSettingsConstants.adaptersCvLayerRangeHint,
                isDense: true,
                prefixIcon: const Icon(
                  Icons.tune,
                  size: LayoutConstants.iconSizeSmallMedium,
                ),
              ),
              onSubmitted: widget.onCvLayersSubmitted,
            ),
          ],
        );
      },
    );
  }

  Widget _buildAddVectorForm(ThemeData theme) {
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
            key: AdaptersAndPlacementCard.controlVectorPathFieldKey,
            controller: _newCvPathController,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontFamily: ThemeConstants.monospaceFontFamily,
              fontFamilyFallback: ThemeConstants.monospaceFontFallback,
            ),
            decoration: const InputDecoration(
              labelText: EngineSettingsConstants.adaptersCvPathLabel,
              isDense: true,
            ),
          ),
          const SizedBox(height: LayoutConstants.spacingSmall),
          FlmSettingSlider(
            label:
                AdaptersAndPlacementCard.scalePrefix.replaceAll(':', '').trim(),
            valueLabel:
                '${_newCvScale >= 0 ? '+' : ''}${_newCvScale.toStringAsFixed(2)}${AdaptersAndPlacementCard.scaleSuffix}',
            valueKey: AdaptersAndPlacementCard.controlVectorScaleValueKey,
            sliderKey: AdaptersAndPlacementCard.controlVectorScaleSliderKey,
            value: _newCvScale,
            min: ControlVectorEntryDto.minScale,
            max: ControlVectorEntryDto.maxScale,
            divisions: LayoutConstants.adaptersControlVectorScaleDivisions,
            compact: true,
            useAccentReadout: false,
            onChanged: (double val) => setState(() => _newCvScale = val),
          ),
          Align(
            alignment: Alignment.centerRight,
            child: FilledButton(
              key: AdaptersAndPlacementCard.confirmAddControlVectorButtonKey,
              onPressed: _handleAdd,
              child: const Text(AdaptersAndPlacementCard.addButtonLabel),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildActiveVectorsList(ThemeData theme) {
    if (widget.controlVectors.isEmpty) {
      return Padding(
        padding: const EdgeInsets.symmetric(
          vertical: LayoutConstants.spacingTiny,
        ),
        child: Text(
          EngineSettingsConstants.adaptersNoControlVectorsText,
          style: theme.textTheme.bodySmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      );
    }

    return Column(
      key: AdaptersAndPlacementCard.controlVectorsListKey,
      children: List<Widget>.generate(
        widget.controlVectors.length,
        (int index) {
          final ControlVectorEntryDto cv = widget.controlVectors[index];
          return ListTile(
            dense: true,
            visualDensity: VisualDensity.compact,
            contentPadding: EdgeInsets.zero,
            minLeadingWidth: LayoutConstants.iconSizeSmall,
            horizontalTitleGap: LayoutConstants.spacingSmall,
            leading: const Icon(
              Icons.arrow_forward,
              size: LayoutConstants.iconSizeSmall,
            ),
            title: Text(
              cv.path,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
              ),
            ),
            trailing: Row(
              mainAxisSize: MainAxisSize.min,
              children: <Widget>[
                Chip(
                  visualDensity: VisualDensity.compact,
                  materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  labelPadding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingTiny,
                  ),
                  label: Text(
                    '${cv.scale >= 0 ? '+' : ''}${cv.scale.toStringAsFixed(2)}${AdaptersAndPlacementCard.scaleSuffix}',
                    style: const TextStyle(
                      fontSize: LayoutConstants.fontSizeMicro,
                      fontFamily: ThemeConstants.monospaceFontFamily,
                      fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                      fontFeatures: <FontFeature>[
                        FontFeature.tabularFigures(),
                      ],
                    ),
                  ),
                ),
                IconButton(
                  key: AdaptersAndPlacementCard.removeCvButtonKey(index),
                  visualDensity: VisualDensity.compact,
                  icon: const Icon(
                    Icons.delete_outline,
                    size: LayoutConstants.iconSizeSmallMedium,
                  ),
                  onPressed: () => widget.onRemoveVector(index),
                ),
              ],
            ),
          );
        },
      ),
    );
  }
}
