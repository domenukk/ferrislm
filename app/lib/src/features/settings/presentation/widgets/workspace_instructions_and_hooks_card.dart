import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter_riverpod/flutter_riverpod.dart';

import '../../../../core/constants/agent_settings_constants.dart';
import '../../../../core/constants/layout_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../../core/utils/safe_async_helpers.dart';
import '../../../../rust/api/config.dart' as frb_config;
import '../../data/settings_config_gateway.dart';
import 'settings_card_header.dart';
import 'workspace_add_hook_dialog.dart';
import 'workspace_instructions_and_hooks_tiles.dart';

export 'workspace_add_hook_dialog.dart';
export 'workspace_instructions_and_hooks_tiles.dart';

/// Settings › Tools & Agents card exposing discovered workspace instructions
/// (`CLAUDE.md`, `AGENTS.md`, `.cursor/rules/*.mdc`) and lifecycle hooks (`L151.B.4`).
class WorkspaceInstructionsAndHooksCard extends ConsumerStatefulWidget {
  const WorkspaceInstructionsAndHooksCard({
    super.key,
    this.gateway,
    this.initialConfig,
    this.onChanged,
  });

  final SettingsConfigGateway? gateway;
  final ConfigInstructionsAndHooksDto? initialConfig;
  final ValueChanged<ConfigInstructionsAndHooksDto>? onChanged;

  static const Key cardKey =
      Key(AgentSettingsConstants.workspaceInstructionsCardKey);
  static const Key instructionsSectionKey =
      Key(AgentSettingsConstants.workspaceInstructionsSectionKey);
  static const Key hooksSectionKey =
      Key(AgentSettingsConstants.workspaceHooksSectionKey);
  static const Key emptyInstructionsKey =
      Key(AgentSettingsConstants.workspaceInstructionsEmptyKey);
  static const Key emptyHooksKey =
      Key(AgentSettingsConstants.workspaceHooksEmptyKey);
  static const Key addHookButtonKey =
      Key(AgentSettingsConstants.workspaceHooksAddButtonKey);
  static const Key addHookDialogKey =
      Key(AgentSettingsConstants.workspaceHooksAddDialogKey);
  static const Key addHookEventDropdownKey =
      Key(AgentSettingsConstants.workspaceHooksEventDropdownKey);
  static const Key addHookPolicyDropdownKey =
      Key(AgentSettingsConstants.workspaceHooksPolicyDropdownKey);
  static const Key addHookCommandFieldKey =
      Key(AgentSettingsConstants.workspaceHooksCommandFieldKey);
  static const Key addHookConfirmButtonKey =
      Key(AgentSettingsConstants.workspaceHooksConfirmButtonKey);
  static const Key addHookCancelButtonKey =
      Key(AgentSettingsConstants.workspaceHooksCancelButtonKey);

  static Key hookItemKey(int index) =>
      Key(AgentSettingsConstants.hookItemKey(index));
  static Key hookRemoveKey(int index) =>
      Key(AgentSettingsConstants.hookRemoveKey(index));
  static Key instructionItemKey(int index) =>
      Key(AgentSettingsConstants.instructionItemKey(index));

  static const String cardTitle =
      AgentSettingsConstants.workspaceInstructionsCardTitle;
  static const String cardCompactTitle =
      AgentSettingsConstants.workspaceInstructionsCardCompactTitle;
  static const String cardSubtitle =
      AgentSettingsConstants.workspaceInstructionsCardSubtitle;
  static const String instructionsSectionTitle =
      AgentSettingsConstants.workspaceInstructionsSectionTitle;
  static const String hooksSectionTitle =
      AgentSettingsConstants.workspaceHooksSectionTitle;
  static const String emptyInstructionsText =
      AgentSettingsConstants.workspaceInstructionsEmptyText;
  static const String emptyHooksText =
      AgentSettingsConstants.workspaceHooksEmptyText;
  static const String addHookButtonLabel =
      AgentSettingsConstants.workspaceHooksAddButtonLabel;

  @override
  ConsumerState<WorkspaceInstructionsAndHooksCard> createState() =>
      _WorkspaceInstructionsAndHooksCardState();
}

class _WorkspaceInstructionsAndHooksCardState
    extends ConsumerState<WorkspaceInstructionsAndHooksCard> {
  late ConfigInstructionsAndHooksDto _config;
  StreamSubscription<frb_config.ConfigOverviewDto>? _updatesSub;
  bool _saving = false;
  String? _errorText;

  SettingsConfigGateway get _effectiveGateway =>
      widget.gateway ?? ref.read(settingsConfigGatewayProvider);

  @override
  void initState() {
    super.initState();
    _config = widget.initialConfig ?? const ConfigInstructionsAndHooksDto();
    _hydrateFromGateway();
  }

  @override
  void didUpdateWidget(covariant WorkspaceInstructionsAndHooksCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.gateway != oldWidget.gateway) {
      unawaited(
        cancelSubscriptionSafely(
          _updatesSub,
          tag: 'WorkspaceInstructionsAndHooksCard',
        ),
      );
      _updatesSub = null;
      _hydrateFromGateway();
    } else if (widget.initialConfig != null &&
        widget.initialConfig != oldWidget.initialConfig) {
      setState(() {
        _config = widget.initialConfig!;
      });
    }
  }

  @override
  void dispose() {
    unawaited(
      cancelSubscriptionSafely(
        _updatesSub,
        tag: 'WorkspaceInstructionsAndHooksCard',
      ),
    );
    super.dispose();
  }

  void _hydrateFromGateway() {
    if (widget.initialConfig != null && widget.gateway == null) {
      return;
    }
    final SettingsConfigGateway gateway = _effectiveGateway;
    runFutureSafely<frb_config.ConfigOverviewDto>(
      gateway.snapshot,
      tag: 'WorkspaceInstructionsAndHooksCard',
      onValue: (frb_config.ConfigOverviewDto dto) {
        if (!mounted) {
          return;
        }
        setState(() {
          _config = dto.instructionsAndHooksConfig;
        });
      },
    );

    try {
      _updatesSub = gateway.updates().listen(
        (frb_config.ConfigOverviewDto dto) {
          if (!mounted) {
            return;
          }
          setState(() {
            _config = dto.instructionsAndHooksConfig;
          });
        },
        onError: (Object err, StackTrace st) {
          debugPrint(
              '[WorkspaceInstructionsAndHooksCard] stream update error: $err\n$st');
        },
      );
    } on Object catch (err) {
      debugPrint(
        '[WorkspaceInstructionsAndHooksCard] updates subscription skipped: $err',
      );
    }
  }

  Future<void> _applyPatch(HooksConfigPatch patch) async {
    final ConfigInstructionsAndHooksDto optimistic = patch.toDto(base: _config);
    setState(() {
      _config = optimistic;
      _saving = true;
      _errorText = null;
    });
    widget.onChanged?.call(optimistic);

    try {
      final frb_config.ConfigOverviewDto saved =
          await _effectiveGateway.applyPatch(patch);
      if (!mounted) {
        return;
      }
      setState(() {
        _config = saved.instructionsAndHooksConfig;
        _saving = false;
      });
    } on Object catch (err, st) {
      debugPrint(
          '[WorkspaceInstructionsAndHooksCard] applyPatch failed: $err\n$st');
      if (mounted) {
        setState(() {
          _saving = false;
          _errorText = err.toString();
        });
      }
    }
  }

  Future<void> _removeHook(int index) {
    return _applyPatch(SettingsHooksPatch.remove(index));
  }

  Future<void> _showAddHookDialog(BuildContext context) async {
    final HookConfigDto? result = await ModalGate.show<HookConfigDto>(
      context: context,
      builder: (BuildContext dialogContext) => const WorkspaceAddHookDialog(),
    );
    if (result != null) {
      await _applyPatch(SettingsHooksPatch.add(result));
    }
  }

  Widget _buildErrorBanner(ThemeData theme, ColorScheme scheme) {
    return Container(
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: scheme.errorContainer,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: Row(
        children: <Widget>[
          Icon(Icons.error_outline, color: scheme.onErrorContainer),
          const SizedBox(width: LayoutConstants.spacingSmall),
          Expanded(
            child: Text(
              _errorText!,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: scheme.onErrorContainer,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildInstructionsContainer(
    ThemeData theme,
    ColorScheme scheme,
    List<InstructionDocumentDto> instructions,
  ) {
    return Container(
      key: WorkspaceInstructionsAndHooksCard.instructionsSectionKey,
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: scheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: instructions.isEmpty
          ? Text(
              WorkspaceInstructionsAndHooksCard.emptyInstructionsText,
              key: WorkspaceInstructionsAndHooksCard.emptyInstructionsKey,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: scheme.onSurfaceVariant,
                fontStyle: FontStyle.italic,
              ),
            )
          : Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: List<Widget>.generate(
                instructions.length,
                (int index) {
                  final InstructionDocumentDto doc = instructions[index];
                  return Padding(
                    key: WorkspaceInstructionsAndHooksCard.instructionItemKey(
                      index,
                    ),
                    padding: EdgeInsets.only(
                      bottom: index == instructions.length - 1
                          ? 0
                          : LayoutConstants.spacingSmall,
                    ),
                    child: WorkspaceInstructionItemTile(
                      doc: doc,
                      index: index,
                    ),
                  );
                },
              ),
            ),
    );
  }

  Widget _buildHooksHeader(
    ThemeData theme,
    ColorScheme scheme,
    List<HookConfigDto> hooks,
  ) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact = constraints.maxWidth <
            LayoutConstants.workspaceHooksCompactBreakpoint;
        final Widget titleWidget = Row(
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Flexible(
              child: Text(
                WorkspaceInstructionsAndHooksCard.hooksSectionTitle,
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleSmall?.copyWith(
                  fontWeight: FontWeight.bold,
                ),
              ),
            ),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Badge(
              label: Text('${hooks.length}'),
              backgroundColor: scheme.secondaryContainer,
              textColor: scheme.onSecondaryContainer,
            ),
          ],
        );
        final Widget addBtn = FilledButton.tonalIcon(
          key: WorkspaceInstructionsAndHooksCard.addHookButtonKey,
          onPressed: _saving ? null : () => _showAddHookDialog(context),
          icon: const Icon(
            Icons.add,
            size: LayoutConstants.iconSizeSmall,
          ),
          label: const Text(
            WorkspaceInstructionsAndHooksCard.addHookButtonLabel,
          ),
        );

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              titleWidget,
              const SizedBox(height: LayoutConstants.spacingSmall),
              Align(
                alignment: Alignment.centerLeft,
                child: addBtn,
              ),
            ],
          );
        }
        return Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            titleWidget,
            addBtn,
          ],
        );
      },
    );
  }

  Widget _buildHooksContainer(
    ThemeData theme,
    ColorScheme scheme,
    List<HookConfigDto> hooks,
  ) {
    return Container(
      key: WorkspaceInstructionsAndHooksCard.hooksSectionKey,
      width: double.infinity,
      padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
      decoration: BoxDecoration(
        color: scheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusSmall),
      ),
      child: hooks.isEmpty
          ? Text(
              WorkspaceInstructionsAndHooksCard.emptyHooksText,
              key: WorkspaceInstructionsAndHooksCard.emptyHooksKey,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: scheme.onSurfaceVariant,
                fontStyle: FontStyle.italic,
              ),
            )
          : Column(
              children: List<Widget>.generate(hooks.length, (int index) {
                final HookConfigDto hook = hooks[index];
                return Container(
                  key: WorkspaceInstructionsAndHooksCard.hookItemKey(index),
                  margin: EdgeInsets.only(
                    bottom: index == hooks.length - 1
                        ? 0
                        : LayoutConstants.spacingSmall,
                  ),
                  padding: const EdgeInsets.symmetric(
                    horizontal: LayoutConstants.spacingMedium,
                    vertical: LayoutConstants.spacingSmall,
                  ),
                  decoration: BoxDecoration(
                    color: scheme.surface,
                    borderRadius: BorderRadius.circular(
                      LayoutConstants.radiusSmall,
                    ),
                  ),
                  child: WorkspaceHookItemTile(
                    hook: hook,
                    index: index,
                    saving: _saving,
                    onRemove: () => _removeHook(index),
                  ),
                );
              }),
            ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final ColorScheme scheme = theme.colorScheme;
    final List<InstructionDocumentDto> instructions = _config.instructions;
    final List<HookConfigDto> hooks = _config.hooks;

    return Card(
      key: WorkspaceInstructionsAndHooksCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            LayoutBuilder(
              builder: (BuildContext context, BoxConstraints constraints) {
                final bool isCompact = constraints.maxWidth <
                    LayoutConstants.workspaceInstructionsNarrowBreakpoint;
                return SettingsCardHeader(
                  icon: Icons.integration_instructions_outlined,
                  title: isCompact
                      ? WorkspaceInstructionsAndHooksCard.cardCompactTitle
                      : WorkspaceInstructionsAndHooksCard.cardTitle,
                );
              },
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              WorkspaceInstructionsAndHooksCard.cardSubtitle,
              style: theme.textTheme.bodySmall?.copyWith(
                color: scheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingMedium),
            if (_errorText != null) ...<Widget>[
              _buildErrorBanner(theme, scheme),
              const SizedBox(height: LayoutConstants.spacingMedium),
            ],
            Row(
              children: <Widget>[
                Flexible(
                  child: Text(
                    WorkspaceInstructionsAndHooksCard.instructionsSectionTitle,
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.titleSmall?.copyWith(
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                ),
                const SizedBox(width: LayoutConstants.spacingSmall),
                Badge(
                  label: Text('${instructions.length}'),
                  backgroundColor: scheme.secondaryContainer,
                  textColor: scheme.onSecondaryContainer,
                ),
              ],
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildInstructionsContainer(theme, scheme, instructions),
            const SizedBox(height: LayoutConstants.spacingLarge),
            _buildHooksHeader(theme, scheme, hooks),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildHooksContainer(theme, scheme, hooks),
          ],
        ),
      ),
    );
  }
}
