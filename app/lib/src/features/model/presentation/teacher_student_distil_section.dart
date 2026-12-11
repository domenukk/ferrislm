import 'package:flutter/material.dart';

import '../../../core/constants/layout_constants.dart';
import '../../../core/widgets/flm_setting_slider.dart';
import 'model_training_studio_types.dart';

/// Interactive configuration section for Teacher -> Student on-device distillation.
///
/// Configures teacher model checkpoint, distillation target mode (full student vs speculative sidecar/MTP head),
/// sparse teacher top-k logit density, and sparse KL divergence vs cross-entropy loss blend.
class TeacherStudentDistilSection extends StatelessWidget {
  final TeacherModelPreset selectedTeacher;
  final SpeculativeDistilTargetPreset distilTarget;
  final int teacherTopK;
  final double klBlendAlpha;
  final ValueChanged<TeacherModelPreset> onTeacherChanged;
  final ValueChanged<SpeculativeDistilTargetPreset> onDistilTargetChanged;
  final ValueChanged<int> onTopKChanged;
  final ValueChanged<double> onKlAlphaChanged;

  const TeacherStudentDistilSection({
    super.key,
    required this.selectedTeacher,
    required this.distilTarget,
    required this.teacherTopK,
    required this.klBlendAlpha,
    required this.onTeacherChanged,
    required this.onDistilTargetChanged,
    required this.onTopKChanged,
    required this.onKlAlphaChanged,
  });

  Widget _buildDensityAndLossControls(BuildContext context, ThemeData theme) {
    final bool isCompact =
        MediaQuery.sizeOf(context).width < LayoutConstants.phoneBreakpoint;
    final Widget topKLabel = Text(
      'Sparse Teacher Top-K: K = $teacherTopK (${6 * teacherTopK + 4} B/pos)',
      style: theme.textTheme.bodySmall?.copyWith(
        fontFeatures: const <FontFeature>[FontFeature.tabularFigures()],
      ),
    );
    final Widget topKSelector = SegmentedButton<int>(
      showSelectedIcon: false,
      style: SegmentedButton.styleFrom(
        visualDensity: VisualDensity.compact,
        textStyle: const TextStyle(
          fontFeatures: <FontFeature>[FontFeature.tabularFigures()],
        ),
      ),
      segments: const <ButtonSegment<int>>[
        ButtonSegment<int>(value: 64, label: Text('K=64')),
        ButtonSegment<int>(value: 128, label: Text('K=128')),
        ButtonSegment<int>(value: 256, label: Text('K=256')),
      ],
      selected: <int>{teacherTopK},
      onSelectionChanged: (Set<int> s) {
        onTopKChanged(s.first);
      },
    );
    final Widget klSlider = FlmSettingSlider(
      label: 'Sparse KL vs. CE Blend',
      valueLabel: 'α = ${klBlendAlpha.toStringAsFixed(2)}',
      tooltipLabel: klBlendAlpha.toStringAsFixed(2),
      value: klBlendAlpha,
      min: 0.1,
      max: 0.95,
      divisions: 17,
      compact: true,
      readoutMinWidth: 68.0,
      useAccentReadout: false,
      onChanged: onKlAlphaChanged,
    );
    if (isCompact) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: <Widget>[
          topKLabel,
          const SizedBox(height: 6.0),
          topKSelector,
          const SizedBox(height: 10.0),
          klSlider,
        ],
      );
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: <Widget>[
        Row(
          children: <Widget>[
            Expanded(child: topKLabel),
            topKSelector,
          ],
        ),
        const SizedBox(height: 8.0),
        klSlider,
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: <Widget>[
        DropdownButtonFormField<TeacherModelPreset>(
          key: const Key('training_studio_teacher_model_dropdown'),
          isExpanded: true,
          value: selectedTeacher,
          decoration: const InputDecoration(
            labelText: 'Teacher Model (Local Large or Cloud)',
            isDense: true,
          ),
          items: TeacherModelPreset.values
              .map(
                (TeacherModelPreset preset) =>
                    DropdownMenuItem<TeacherModelPreset>(
                  value: preset,
                  child: Text(
                    preset.label,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              )
              .toList(growable: false),
          onChanged: (TeacherModelPreset? v) {
            if (v != null) onTeacherChanged(v);
          },
        ),
        const SizedBox(height: 10.0),
        Text(
          'Distillation Target Mode (Student Checkpoint vs. Speculative Sidecar)',
          style: theme.textTheme.labelLarge?.copyWith(
            fontWeight: FontWeight.bold,
          ),
        ),
        for (final SpeculativeDistilTargetPreset target
            in SpeculativeDistilTargetPreset.values)
          RadioListTile<SpeculativeDistilTargetPreset>(
            key: Key('distil_target_${target.id}'),
            dense: true,
            visualDensity: VisualDensity.compact,
            contentPadding: EdgeInsets.zero,
            value: target,
            groupValue: distilTarget,
            title: Text(target.label),
            subtitle: Text(target.subtitle),
            onChanged: (SpeculativeDistilTargetPreset? next) {
              if (next != null) onDistilTargetChanged(next);
            },
          ),
        const SizedBox(height: 8.0),
        _buildDensityAndLossControls(context, theme),
      ],
    );
  }
}
