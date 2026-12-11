import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/notifications/modal_gate.dart';
import '../../../../rust/api/personal_assistant.dart';
import '../../../command_palette/command_palette_models.dart';
import '../../../command_palette/skill_consent_dialog.dart';
import 'settings_card_header.dart';

/// Calm, flat-divider card for inspecting, auditing, installing, and removing
/// Progressive Disclosure Skills (`SKILL.md`, `L138.H.3`).
class SkillsConfigCard extends StatefulWidget {
  const SkillsConfigCard({
    super.key,
    this.initialSkills,
    this.onInstall,
    this.onRemove,
  });

  final List<SkillAuditEntryDto>? initialSkills;
  final Future<SkillAuditEntryDto?> Function({
    required String repoOrPath,
    String? subpath,
    required bool global,
  })? onInstall;
  final Future<bool> Function({
    required String name,
    required bool global,
  })? onRemove;

  static const Key cardKey = Key(ToolActionConstants.skillsConfigCardKey);
  static const Key listKey = Key(ToolActionConstants.skillsListKey);
  static const Key installUrlFieldKey =
      Key(ToolActionConstants.skillsInstallUrlFieldKey);
  static const Key installSlugFieldKey =
      Key(ToolActionConstants.skillsInstallSlugFieldKey);
  static const Key installButtonKey =
      Key(ToolActionConstants.skillsInstallButtonKey);
  static const Key installGlobalSwitchKey =
      Key(ToolActionConstants.skillsInstallGlobalSwitchKey);
  static const Key statusTextKey = Key(ToolActionConstants.skillsStatusTextKey);

  static Key skillTileKey(String name) =>
      Key('${ToolActionConstants.skillTilePrefix}$name');
  static Key skillAuditBadgeKey(String name) =>
      Key('${ToolActionConstants.skillAuditBadgePrefix}$name');
  static Key skillRemoveButtonKey(String name) =>
      Key('${ToolActionConstants.skillRemoveButtonPrefix}$name');

  @override
  State<SkillsConfigCard> createState() => _SkillsConfigCardState();
}

class _SkillsConfigCardState extends State<SkillsConfigCard> {
  List<SkillAuditEntryDto> _skills = const <SkillAuditEntryDto>[];
  bool _installGlobal = false;
  String? _statusMessage;
  bool _statusIsError = false;

  late final TextEditingController _installUrlController;
  late final TextEditingController _installSubpathController;

  @override
  void initState() {
    super.initState();
    _installUrlController = TextEditingController();
    _installSubpathController = TextEditingController();
    if (widget.initialSkills != null) {
      _skills = widget.initialSkills!;
    } else {
      _loadSkills();
    }
  }

  @override
  void didUpdateWidget(covariant SkillsConfigCard oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.initialSkills != null &&
        widget.initialSkills != oldWidget.initialSkills) {
      setState(() {
        _skills = widget.initialSkills!;
      });
    }
  }

  @override
  void dispose() {
    _installUrlController.dispose();
    _installSubpathController.dispose();
    super.dispose();
  }

  Future<void> _loadSkills() async {
    if (!PersonalAssistantFfiBindings.isActiveOrRustInitialized) {
      return;
    }
    try {
      final List<SkillAuditEntryDto> loaded = await listSkillsAuditDto();
      if (!mounted) {
        return;
      }
      setState(() {
        _skills = loaded;
      });
    } on Object catch (err) {
      debugPrint('[SkillsConfigCard] listSkillsAuditDto failed: $err');
    }
  }

  Future<void> _installFromVcs() async {
    final String repoOrPath = _installUrlController.text.trim();
    final String subpath = _installSubpathController.text.trim();
    if (widget.onInstall != null) {
      try {
        final SkillAuditEntryDto? installed = await widget.onInstall!(
          repoOrPath: repoOrPath,
          subpath: subpath.isEmpty ? null : subpath,
          global: _installGlobal,
        );
        if (!mounted || installed == null) {
          return;
        }
        setState(() {
          _skills = <SkillAuditEntryDto>[
            ..._skills
                .where((SkillAuditEntryDto s) => s.name != installed.name),
            installed,
          ];
          _installUrlController.clear();
          _installSubpathController.clear();
          _statusMessage =
              'Installed ${installed.name} (${installed.scope}, ${installed.tokenCount} tok)';
          _statusIsError = !installed.eligible;
        });
      } on Object catch (err) {
        if (!mounted) {
          return;
        }
        setState(() {
          _statusMessage = SkillsConfigCardConstants.formatError(err);
          _statusIsError = true;
        });
      }
      return;
    }
    try {
      final SkillAuditEntryDto installed = await installSkillVcsDto(
        repoOrPath: repoOrPath,
        subpath: subpath.isEmpty ? null : subpath,
        global: _installGlobal,
      );
      final List<SkillAuditEntryDto> refreshed = await listSkillsAuditDto();
      if (!mounted) {
        return;
      }
      setState(() {
        _skills = refreshed;
        _installUrlController.clear();
        _installSubpathController.clear();
        _statusMessage =
            'Installed ${installed.name} (${installed.scope}, ${installed.tokenCount} tok)';
        _statusIsError = !installed.eligible;
      });
    } on Object catch (err) {
      if (!mounted) {
        return;
      }
      setState(() {
        _statusMessage = SkillsConfigCardConstants.formatError(err);
        _statusIsError = true;
      });
    }
  }

  Future<void> _removeSkill(SkillAuditEntryDto skill) async {
    final bool isGlobal = skill.scope == 'global';
    if (widget.onRemove != null) {
      try {
        final bool removed = await widget.onRemove!(
          name: skill.name,
          global: isGlobal,
        );
        if (!mounted) {
          return;
        }
        setState(() {
          if (removed) {
            _skills = _skills
                .where((SkillAuditEntryDto s) => s.name != skill.name)
                .toList();
          }
          _statusMessage = removed
              ? 'Removed ${skill.name}'
              : 'Skill ${skill.name} not found';
          _statusIsError = !removed;
        });
      } on Object catch (err) {
        if (!mounted) {
          return;
        }
        setState(() {
          _statusMessage = SkillsConfigCardConstants.formatError(err);
          _statusIsError = true;
        });
      }
      return;
    }
    try {
      final bool removed = await removeSkillDto(
        name: skill.name,
        global: isGlobal,
      );
      final List<SkillAuditEntryDto> refreshed = await listSkillsAuditDto();
      if (!mounted) {
        return;
      }
      setState(() {
        _skills = refreshed;
        _statusMessage =
            removed ? 'Removed ${skill.name}' : 'Skill ${skill.name} not found';
        _statusIsError = !removed;
      });
    } on Object catch (err) {
      if (!mounted) {
        return;
      }
      setState(() {
        _statusMessage = SkillsConfigCardConstants.formatError(err);
        _statusIsError = true;
      });
    }
  }

  Future<void> _inspectSkillConsent(SkillAuditEntryDto skill) async {
    final bool? granted = await ModalGate.show<bool>(
      context: context,
      builder: (_) => SkillConsentDialog(
        skill: SkillCardModel(
          id: skill.name,
          name: skill.name,
          description: skill.description,
          allowedTools: const <String>['use_skill', 'file_read'],
          consentState: skill.eligible
              ? ConsentState.consented
              : ConsentState.requiresConsent,
        ),
        bundledScripts: <String>['${skill.scope}/${skill.name}/SKILL.md'],
      ),
    );
    if (!mounted || granted == null) {
      return;
    }
    setState(() {
      _statusMessage = granted
          ? 'Consent granted for ${skill.name}'
          : 'Consent denied for ${skill.name}';
      _statusIsError = !granted;
    });
  }

  Widget _buildSkillAuditText(ThemeData theme, SkillAuditEntryDto skill) {
    return Text(
      skill.eligible
          ? 'Eligible • ${skill.tokenCount} tok'
          : 'Ineligible • ${skill.tokenCount} tok',
      key: SkillsConfigCard.skillAuditBadgeKey(skill.name),
      style: theme.textTheme.bodySmall?.copyWith(
        color: skill.eligible
            ? theme.colorScheme.onSurfaceVariant
            : theme.colorScheme.error,
        fontWeight: skill.eligible ? FontWeight.normal : FontWeight.w600,
      ),
    );
  }

  Widget _buildSkillTitle(
    ThemeData theme,
    SkillAuditEntryDto skill, {
    required bool compactSkillHeader,
  }) {
    final Widget badge = _buildSkillAuditText(theme, skill);
    if (compactSkillHeader) {
      return Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            skill.name,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontWeight: FontWeight.w600,
            ),
            maxLines: 1,
            overflow: TextOverflow.ellipsis,
          ),
          const SizedBox(height: LayoutConstants.spacingMicro),
          badge,
        ],
      );
    }
    return Row(
      children: <Widget>[
        Expanded(
          child: Text(
            skill.name,
            style: theme.textTheme.bodyMedium?.copyWith(
              fontWeight: FontWeight.w600,
            ),
            overflow: TextOverflow.ellipsis,
          ),
        ),
        const SizedBox(width: LayoutConstants.spacingSmall),
        badge,
      ],
    );
  }

  Widget _buildSkillTile(
    ThemeData theme,
    SkillAuditEntryDto skill, {
    required bool compactSkillHeader,
  }) {
    return ListTile(
      key: SkillsConfigCard.skillTileKey(skill.name),
      dense: true,
      contentPadding: EdgeInsets.zero,
      onTap: () => _inspectSkillConsent(skill),
      title: _buildSkillTitle(
        theme,
        skill,
        compactSkillHeader: compactSkillHeader,
      ),
      subtitle: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            '${skill.scope} — ${skill.description}',
            maxLines: 2,
            overflow: TextOverflow.ellipsis,
          ),
          if (!skill.eligible && skill.unmetReasons.isNotEmpty) ...<Widget>[
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              'Unmet: ${skill.unmetReasons.join(", ")}',
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.error,
              ),
            ),
          ],
        ],
      ),
      trailing: skill.scope == 'built-in'
          ? Icon(
              Icons.chevron_right_rounded,
              size: LayoutConstants.iconSizeSmallMedium,
              color: theme.colorScheme.onSurfaceVariant,
            )
          : IconButton(
              key: SkillsConfigCard.skillRemoveButtonKey(skill.name),
              icon: const Icon(
                Icons.delete_outline_rounded,
                size: LayoutConstants.iconSizeSmallMedium,
              ),
              tooltip: SkillsConfigCardConstants.removeSkillTooltip,
              onPressed: () => _removeSkill(skill),
            ),
    );
  }

  Widget _buildSkillsList(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints listConstraints) {
        final bool compactSkillHeader =
            listConstraints.maxWidth < LayoutConstants.skillsFormBreakpoint;
        return Column(
          key: SkillsConfigCard.listKey,
          children: <Widget>[
            for (int i = 0; i < _skills.length; i++) ...<Widget>[
              if (i > 0) const Divider(height: 1),
              _buildSkillTile(
                theme,
                _skills[i],
                compactSkillHeader: compactSkillHeader,
              ),
            ],
          ],
        );
      },
    );
  }

  Widget _buildUrlField() {
    return TextField(
      key: SkillsConfigCard.installUrlFieldKey,
      controller: _installUrlController,
      decoration: const InputDecoration(
        isDense: true,
        hintText: SkillsConfigCardConstants.installUrlHint,
      ),
    );
  }

  Widget _buildSubpathField() {
    return TextField(
      key: SkillsConfigCard.installSlugFieldKey,
      controller: _installSubpathController,
      decoration: const InputDecoration(
        isDense: true,
        hintText: SkillsConfigCardConstants.installSubpathHint,
      ),
    );
  }

  Widget _buildInstallButton() {
    return OutlinedButton.icon(
      key: SkillsConfigCard.installButtonKey,
      icon: const Icon(
        Icons.download_outlined,
        size: LayoutConstants.iconSizeSmall,
      ),
      label: const Text(SkillsConfigCardConstants.installButtonLabel),
      onPressed: _installFromVcs,
    );
  }

  Widget _buildInstallForm() {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) {
        final bool isCompact =
            constraints.maxWidth < LayoutConstants.skillsFormBreakpoint;
        final bool isVeryNarrow =
            constraints.maxWidth < LayoutConstants.skillsFormNarrowBreakpoint;

        if (isVeryNarrow) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildUrlField(),
              const SizedBox(height: LayoutConstants.spacingSmall),
              _buildSubpathField(),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Align(
                alignment: Alignment.centerRight,
                child: _buildInstallButton(),
              ),
            ],
          );
        }

        if (isCompact) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: <Widget>[
              _buildUrlField(),
              const SizedBox(height: LayoutConstants.spacingSmall),
              Row(
                children: <Widget>[
                  Expanded(child: _buildSubpathField()),
                  const SizedBox(width: LayoutConstants.spacingSmall),
                  _buildInstallButton(),
                ],
              ),
            ],
          );
        }

        return Row(
          children: <Widget>[
            Expanded(flex: 3, child: _buildUrlField()),
            const SizedBox(width: LayoutConstants.spacingSmall),
            Expanded(flex: 2, child: _buildSubpathField()),
            const SizedBox(width: LayoutConstants.spacingSmall),
            _buildInstallButton(),
          ],
        );
      },
    );
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    final int totalEligibleTokens = _skills
        .where((SkillAuditEntryDto s) => s.eligible)
        .fold<int>(0, (int acc, SkillAuditEntryDto s) => acc + s.tokenCount);

    return Card(
      key: SkillsConfigCard.cardKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            SettingsCardHeader(
              icon: Icons.extension_outlined,
              iconColor: theme.colorScheme.onSurfaceVariant,
              title: SkillsConfigCardConstants.cardTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingTiny),
            Text(
              SkillsConfigCardConstants.cardSubtitle(totalEligibleTokens),
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildSkillsList(theme),
            const Divider(height: LayoutConstants.spacingLarge),
            _buildInstallForm(),
            const SizedBox(height: LayoutConstants.spacingTiny),
            SwitchListTile(
              key: SkillsConfigCard.installGlobalSwitchKey,
              dense: true,
              contentPadding: EdgeInsets.zero,
              title: const Text(SkillsConfigCardConstants.installGlobalTitle),
              subtitle: const Text(
                SkillsConfigCardConstants.installGlobalSubtitle,
              ),
              value: _installGlobal,
              onChanged: (bool val) {
                setState(() {
                  _installGlobal = val;
                });
              },
            ),
            if (_statusMessage != null) ...<Widget>[
              const Divider(height: 1),
              Padding(
                padding:
                    const EdgeInsets.only(top: LayoutConstants.spacingSmall),
                child: Text(
                  _statusMessage!,
                  key: SkillsConfigCard.statusTextKey,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: _statusIsError
                        ? theme.colorScheme.error
                        : theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

/// Centralized layout strings and constants for [SkillsConfigCard].
abstract final class SkillsConfigCardConstants {
  static const String cardTitle = 'Skills';
  static String cardSubtitle(int tokens) => tokens > 0
      ? 'Workspace and global agent skills ($tokens tok).'
      : 'Workspace and global agent skills.';
  static const String installUrlHint = 'Git URL or local path…';
  static const String installSubpathHint = 'Subpath (optional)';
  static const String installButtonLabel = 'Install Skill';
  static const String installGlobalTitle =
      'Install into Global Skills Directory';
  static const String installGlobalSubtitle =
      'When off, installs into workspace .flm/skills/<name>/SKILL.md';
  static const String removeSkillTooltip = 'Remove skill';

  static String formatError(Object err) {
    String text = err.toString().trim();
    if (text.startsWith('Bad state: ')) {
      text = text.substring('Bad state: '.length);
    } else if (text.startsWith('Exception: ')) {
      text = text.substring('Exception: '.length);
    }
    return text;
  }
}
