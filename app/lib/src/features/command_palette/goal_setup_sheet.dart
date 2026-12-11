import 'package:flutter/material.dart';

import '../../core/constants/command_palette_constants.dart';
import '../../core/constants/layout_constants.dart';
import '../../core/constants/string_constants.dart';

/// Modal bottom sheet for configuring autonomous multi-turn /goal parameters.
class GoalSetupSheet extends StatefulWidget {
  final void Function(int budgetTokens, int maxMinutes, String stopConditions)
      onSubmit;

  const GoalSetupSheet({super.key, required this.onSubmit});

  @override
  State<GoalSetupSheet> createState() => _GoalSetupSheetState();
}

class _GoalSetupSheetState extends State<GoalSetupSheet> {
  static const double _numericFieldsRowBreakpoint = 340.0;
  static const double _compactMinutesLabelBreakpoint = 460.0;
  static const String _compactMinutesLabel = 'Time Limit (min)';

  final GlobalKey<FormState> _formKey = GlobalKey<FormState>();
  final TextEditingController _tokensController = TextEditingController(
    text: StudioAndAttachmentStrings.goalBudgetTokensDefault,
  );
  final TextEditingController _minutesController = TextEditingController(
    text: StudioAndAttachmentStrings.goalMaxMinutesDefault,
  );
  final TextEditingController _conditionsController = TextEditingController();

  @override
  void dispose() {
    _tokensController.dispose();
    _minutesController.dispose();
    _conditionsController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);

    return Material(
      key: const Key(CommandPaletteConstants.goalSetupSheetKey),
      color: theme.colorScheme.surfaceContainer,
      borderRadius: const BorderRadius.vertical(
        top: Radius.circular(LayoutConstants.radiusLarge),
      ),
      clipBehavior: Clip.antiAlias,
      child: Padding(
        padding: EdgeInsets.only(
          bottom: MediaQuery.of(context).viewInsets.bottom,
          left: LayoutConstants.spacingMedium,
          right: LayoutConstants.spacingMedium,
          top: LayoutConstants.spacingMedium,
        ),
        child: SingleChildScrollView(
          child: Form(
            key: _formKey,
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                _buildDragHandle(theme),
                _buildHeaderRow(theme),
                const SizedBox(height: LayoutConstants.spacingLarge),
                _buildNumericFieldsSection(theme),
                const SizedBox(height: LayoutConstants.spacingMedium),
                _buildConditionsField(theme),
                const SizedBox(height: LayoutConstants.spacingLarge),
                _buildSubmitButton(),
                const SizedBox(height: LayoutConstants.spacingLarge),
              ],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildNumericFieldsSection(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool useCompactMinutesLabel =
            constraints.maxWidth >= _numericFieldsRowBreakpoint &&
                constraints.maxWidth < _compactMinutesLabelBreakpoint;
        final Widget tokensField = _buildNumericField(
          theme: theme,
          fieldKey: const Key(CommandPaletteConstants.goalTokensFieldKey),
          controller: _tokensController,
          labelText: StudioAndAttachmentStrings.goalBudgetTokensLabel,
          hintText: StudioAndAttachmentStrings.goalBudgetTokensHint,
          prefixIcon: Icons.token_outlined,
        );
        final Widget minutesField = _buildNumericField(
          theme: theme,
          fieldKey: const Key(CommandPaletteConstants.goalMinutesFieldKey),
          controller: _minutesController,
          labelText: useCompactMinutesLabel
              ? _compactMinutesLabel
              : StudioAndAttachmentStrings.goalMaxMinutesLabel,
          hintText: StudioAndAttachmentStrings.goalMaxMinutesHint,
          prefixIcon: Icons.timer_outlined,
        );
        if (constraints.maxWidth >= _numericFieldsRowBreakpoint) {
          return Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              Expanded(child: tokensField),
              const SizedBox(width: LayoutConstants.spacingMedium),
              Expanded(child: minutesField),
            ],
          );
        }
        return Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            tokensField,
            const SizedBox(height: LayoutConstants.spacingMedium),
            minutesField,
          ],
        );
      },
    );
  }

  Widget _buildDragHandle(ThemeData theme) {
    return Center(
      child: Container(
        width: LayoutConstants.bottomSheetHandleWidth,
        height: LayoutConstants.bottomSheetHandleHeight,
        margin: const EdgeInsets.only(bottom: LayoutConstants.spacingMedium),
        decoration: BoxDecoration(
          color: theme.colorScheme.onSurfaceVariant.withValues(
            alpha: CommandPaletteConstants.goalHandleAlpha,
          ),
          borderRadius: BorderRadius.circular(LayoutConstants.spacingMicro),
        ),
      ),
    );
  }

  Widget _buildHeaderRow(ThemeData theme) {
    return Row(
      children: <Widget>[
        Icon(
          Icons.flag_outlined,
          color: theme.colorScheme.onSurfaceVariant,
          size: LayoutConstants.iconSizeMedium,
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        Expanded(
          child: Text(
            StudioAndAttachmentStrings.setupGoal,
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        IconButton(
          icon: const Icon(
            Icons.close,
            size: LayoutConstants.iconSizeSmallMedium,
          ),
          tooltip: StringConstants.close,
          visualDensity: VisualDensity.compact,
          onPressed: () => Navigator.of(context).pop(),
        ),
      ],
    );
  }

  Widget _buildNumericField({
    required ThemeData theme,
    required Key fieldKey,
    required TextEditingController controller,
    required String labelText,
    required String hintText,
    required IconData prefixIcon,
  }) {
    return TextFormField(
      key: fieldKey,
      controller: controller,
      decoration: InputDecoration(
        labelText: labelText,
        hintText: hintText,
        prefixIcon: Icon(prefixIcon),
        filled: true,
        fillColor: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: CommandPaletteConstants.goalInputFillAlpha,
        ),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      keyboardType: TextInputType.number,
      validator: (String? val) {
        if (val == null || val.trim().isEmpty) {
          return StudioAndAttachmentStrings.fieldRequired;
        }
        final int? parsed = int.tryParse(val.trim());
        if (parsed == null || parsed <= 0) {
          return StudioAndAttachmentStrings.mustBeNumber;
        }
        return null;
      },
    );
  }

  Widget _buildConditionsField(ThemeData theme) {
    return TextFormField(
      key: const Key(CommandPaletteConstants.goalConditionsFieldKey),
      controller: _conditionsController,
      decoration: InputDecoration(
        labelText: StudioAndAttachmentStrings.goalStopConditionsLabel,
        hintText: StudioAndAttachmentStrings.goalStopConditionsHint,
        floatingLabelBehavior: FloatingLabelBehavior.always,
        prefixIcon: const Icon(Icons.stop_circle_outlined),
        filled: true,
        fillColor: theme.colorScheme.surfaceContainerHighest.withValues(
          alpha: CommandPaletteConstants.goalInputFillAlpha,
        ),
        border: OutlineInputBorder(
          borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        ),
      ),
      validator: (String? val) {
        if (val == null || val.trim().isEmpty) {
          return StudioAndAttachmentStrings.fieldRequired;
        }
        return null;
      },
    );
  }

  Widget _buildSubmitButton() {
    return SizedBox(
      width: double.infinity,
      child: FilledButton.icon(
        key: const Key(CommandPaletteConstants.goalSubmitButtonKey),
        icon: const Icon(Icons.play_arrow_rounded),
        style: FilledButton.styleFrom(
          padding: const EdgeInsets.symmetric(
            vertical: LayoutConstants.spacingMedium,
          ),
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
          ),
        ),
        onPressed: () {
          final FormState? form = _formKey.currentState;
          if (form != null && form.validate()) {
            final int? tokens = int.tryParse(_tokensController.text.trim());
            final int? mins = int.tryParse(_minutesController.text.trim());
            if (tokens != null && mins != null) {
              widget.onSubmit(
                tokens,
                mins,
                _conditionsController.text.trim(),
              );
            }
          }
        },
        label: const Text(StudioAndAttachmentStrings.startGoal),
      ),
    );
  }
}
