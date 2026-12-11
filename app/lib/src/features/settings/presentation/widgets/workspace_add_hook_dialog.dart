import 'package:flutter/material.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/theme_constants.dart';
import '../../data/instructions_and_hooks_config_dto.dart';
import 'workspace_instructions_and_hooks_card.dart';

/// Modal dialog for adding a lifecycle hook to the workspace configuration (`L151.B.4`).
class WorkspaceAddHookDialog extends StatefulWidget {
  const WorkspaceAddHookDialog({super.key});

  @override
  State<WorkspaceAddHookDialog> createState() => _WorkspaceAddHookDialogState();
}

class _WorkspaceAddHookDialogState extends State<WorkspaceAddHookDialog> {
  final GlobalKey<FormState> _formKey = GlobalKey<FormState>();
  late final TextEditingController _commandController;
  HookEventNameUi _selectedEvent = HookEventNameUi.preToolUse;
  HookErrorPolicyUi _selectedPolicy = HookErrorPolicyUi.failTurn;

  @override
  void initState() {
    super.initState();
    _commandController = TextEditingController();
  }

  @override
  void dispose() {
    _commandController.dispose();
    super.dispose();
  }

  Widget _buildEventDropdown() {
    return DropdownButtonFormField<HookEventNameUi>(
      key: WorkspaceInstructionsAndHooksCard.addHookEventDropdownKey,
      value: _selectedEvent,
      isExpanded: true,
      decoration: const InputDecoration(
        contentPadding: EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
      ),
      items: HookEventNameUi.values.map((HookEventNameUi e) {
        return DropdownMenuItem<HookEventNameUi>(
          value: e,
          child: Text(e.label),
        );
      }).toList(),
      onChanged: (HookEventNameUi? next) {
        if (next != null) {
          setState(() {
            _selectedEvent = next;
          });
        }
      },
    );
  }

  Widget _buildPolicyDropdown() {
    return DropdownButtonFormField<HookErrorPolicyUi>(
      key: WorkspaceInstructionsAndHooksCard.addHookPolicyDropdownKey,
      value: _selectedPolicy,
      isExpanded: true,
      decoration: const InputDecoration(
        contentPadding: EdgeInsets.symmetric(
          horizontal: LayoutConstants.spacingMedium,
          vertical: LayoutConstants.spacingSmall,
        ),
      ),
      items: HookErrorPolicyUi.values.map((HookErrorPolicyUi p) {
        return DropdownMenuItem<HookErrorPolicyUi>(
          value: p,
          child: Text(p.label),
        );
      }).toList(),
      onChanged: (HookErrorPolicyUi? next) {
        if (next != null) {
          setState(() {
            _selectedPolicy = next;
          });
        }
      },
    );
  }

  Widget _buildCommandField() {
    return TextFormField(
      key: WorkspaceInstructionsAndHooksCard.addHookCommandFieldKey,
      controller: _commandController,
      decoration: const InputDecoration(
        hintText: AgentSettingsConstants.workspaceHooksCommandHint,
      ),
      style: const TextStyle(
        fontFamily: ThemeConstants.monospaceFontFamily,
      ),
      validator: (String? value) {
        if (value == null || value.trim().isEmpty) {
          return AgentSettingsConstants.workspaceHooksCommandEmptyError;
        }
        return null;
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final bool isNarrow = MediaQuery.sizeOf(context).width <
        LayoutConstants.workspaceAddHookDialogWidth;
    return AlertDialog(
      key: WorkspaceInstructionsAndHooksCard.addHookDialogKey,
      insetPadding: isNarrow
          ? const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingLarge,
              vertical: LayoutConstants.spacingXLarge,
            )
          : const EdgeInsets.symmetric(
              horizontal: LayoutConstants.dialogInsetPaddingWide,
              vertical: LayoutConstants.spacingXLarge,
            ),
      title: const Text(AgentSettingsConstants.workspaceHooksAddDialogTitle),
      actionsOverflowButtonSpacing: LayoutConstants.spacingSmall,
      content: SizedBox(
        width: LayoutConstants.workspaceAddHookDialogWidth,
        child: Form(
          key: _formKey,
          child: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(
                  AgentSettingsConstants.workspaceHooksEventLabel,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                _buildEventDropdown(),
                const SizedBox(height: LayoutConstants.spacingMedium),
                Text(
                  AgentSettingsConstants.workspaceHooksPolicyLabel,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                _buildPolicyDropdown(),
                const SizedBox(height: LayoutConstants.spacingMedium),
                Text(
                  AgentSettingsConstants.workspaceHooksCommandLabel,
                  style: theme.textTheme.labelMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: LayoutConstants.spacingSmall),
                _buildCommandField(),
              ],
            ),
          ),
        ),
      ),
      actions: <Widget>[
        TextButton(
          key: WorkspaceInstructionsAndHooksCard.addHookCancelButtonKey,
          onPressed: () => Navigator.of(context).pop(null),
          child: const Text(
            AgentSettingsConstants.workspaceHooksCancelButtonLabel,
          ),
        ),
        FilledButton(
          key: WorkspaceInstructionsAndHooksCard.addHookConfirmButtonKey,
          onPressed: () {
            if (_formKey.currentState?.validate() ?? false) {
              Navigator.of(context).pop(
                HookConfigDto(
                  event: _selectedEvent,
                  command: _commandController.text.trim(),
                  onError: _selectedPolicy,
                ),
              );
            }
          },
          child: const Text(
            AgentSettingsConstants.workspaceHooksAddButtonLabel,
          ),
        ),
      ],
    );
  }
}
