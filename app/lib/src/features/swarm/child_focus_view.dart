import 'package:ferrislm_app/src/core/constants/layout_constants.dart';
import 'package:ferrislm_app/src/core/constants/string_constants.dart';
import 'package:ferrislm_app/src/core/constants/swarm_constants.dart';
import 'package:ferrislm_app/src/core/constants/theme_constants.dart';
import 'package:flutter/material.dart';

class ChildFocusView extends StatefulWidget {
  final String childRunId;
  final String? role;
  final List<String> liveTranscript;
  final void Function(String steerInstruction) onSteer;
  final VoidCallback onTakeOver;

  const ChildFocusView({
    super.key,
    required this.childRunId,
    this.role,
    required this.liveTranscript,
    required this.onSteer,
    required this.onTakeOver,
  });

  @override
  State<ChildFocusView> createState() => _ChildFocusViewState();
}

class _ChildFocusViewState extends State<ChildFocusView> {
  final TextEditingController _steerController = TextEditingController();

  @override
  void dispose() {
    _steerController.dispose();
    super.dispose();
  }

  void _submitSteer() {
    final text = _steerController.text.trim();
    if (text.isNotEmpty) {
      widget.onSteer(text);
      _steerController.clear();
    }
  }

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Material(
      key: const Key(SwarmConstants.childFocusViewKey),
      color: theme.colorScheme.surface,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: <Widget>[
            _buildHeader(theme),
            const SizedBox(height: LayoutConstants.spacingSmall),
            Expanded(child: _buildTranscriptContainer(theme)),
            const SizedBox(height: LayoutConstants.spacingSmall),
            _buildSteerComposer(),
          ],
        ),
      ),
    );
  }

  Widget _buildHeader(ThemeData theme) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints headerConstraints) {
        final bool hasRole =
            widget.role != null && widget.role!.trim().isNotEmpty;
        final Widget titleText = Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: <Widget>[
            Text(
              hasRole
                  ? '${StringConstants.focusPrefix}${widget.role}'
                  : '${StringConstants.focusPrefix}${widget.childRunId}',
              style: theme.textTheme.titleMedium?.copyWith(
                fontWeight: FontWeight.w600,
              ),
              maxLines: 2,
              overflow: TextOverflow.ellipsis,
            ),
            if (hasRole) ...<Widget>[
              const SizedBox(height: 2.0),
              Text(
                '${SwarmConstants.runIdPrefix}${widget.childRunId}',
                style: theme.textTheme.labelSmall?.copyWith(
                  color: theme.colorScheme.onSurfaceVariant.withValues(
                    alpha: 0.7,
                  ),
                  fontFamily: ThemeConstants.monospaceFontFamily,
                  fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                ),
              ),
            ],
          ],
        );
        final Widget takeOverButton = FilledButton.icon(
          key: const Key(SwarmConstants.childTakeOverButtonKey),
          icon: const Icon(Icons.waving_hand, size: 18),
          label: const Text(StudioAndAttachmentStrings.takeOverRun),
          onPressed: widget.onTakeOver,
        );
        if (headerConstraints.maxWidth < SwarmConstants.headerBreakpoint) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              titleText,
              const SizedBox(height: LayoutConstants.spacingSmall),
              Align(
                alignment: Alignment.centerRight,
                child: takeOverButton,
              ),
            ],
          );
        }
        return Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          children: <Widget>[
            Expanded(child: titleText),
            const SizedBox(width: LayoutConstants.spacingSmall),
            takeOverButton,
          ],
        );
      },
    );
  }

  Widget _buildTranscriptContainer(ThemeData theme) {
    return Container(
      key: const Key(SwarmConstants.childTranscriptContainerKey),
      padding: const EdgeInsets.symmetric(
        vertical: LayoutConstants.spacingSmall,
      ),
      decoration: BoxDecoration(
        color: theme.colorScheme.surfaceContainerHighest,
        borderRadius: BorderRadius.circular(LayoutConstants.radiusMedium),
        border: Border.all(
          color: theme.colorScheme.outlineVariant.withValues(alpha: 0.45),
        ),
      ),
      child: ListView.builder(
        itemCount: widget.liveTranscript.length,
        itemBuilder: (BuildContext context, int index) {
          return Padding(
            padding: const EdgeInsets.symmetric(
              horizontal: LayoutConstants.spacingMedium,
              vertical: 4,
            ),
            child: Text(
              widget.liveTranscript[index],
              style: const TextStyle(
                fontFamily: ThemeConstants.monospaceFontFamily,
                fontFamilyFallback: ThemeConstants.monospaceFontFallback,
                height: 1.4,
              ),
            ),
          );
        },
      ),
    );
  }

  Widget _buildSteerComposer() {
    return Row(
      children: <Widget>[
        Expanded(
          child: TextField(
            key: const Key(SwarmConstants.childSteerFieldKey),
            controller: _steerController,
            decoration: const InputDecoration(
              labelText: StudioAndAttachmentStrings.steerInstructionLabel,
              hintText: StringConstants.steerHintText,
            ),
            onSubmitted: (_) => _submitSteer(),
          ),
        ),
        IconButton(
          key: const Key(SwarmConstants.childSteerSendButtonKey),
          icon: const Icon(Icons.send),
          onPressed: _submitSteer,
        ),
      ],
    );
  }
}
