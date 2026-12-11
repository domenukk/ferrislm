import 'package:flutter/material.dart';

import '../../../../core/constants/layout_constants.dart';
import '../../../../core/constants/string_constants.dart';
import '../../../../core/constants/tool_action_constants.dart';
import '../../../../core/services/tts_service.dart';
import 'settings_card_header.dart';

/// Radio card selecting the spoken-response policy (`[voice].tts_response_mode`).
class TtsResponseModeCard extends StatelessWidget {
  const TtsResponseModeCard({
    super.key,
    required this.selectedMode,
    required this.onSelectMode,
  });

  static const String cardKey = ToolActionConstants.ttsResponseModeCardKey;
  static const Key cardWidgetKey = Key(cardKey);
  static const String tilePrefix = ToolActionConstants.ttsModeTilePrefix;

  static Key tileKey(TtsResponseMode mode) =>
      Key('$tilePrefix${mode.wireName}');

  final TtsResponseMode selectedMode;
  final ValueChanged<TtsResponseMode> onSelectMode;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Card(
      key: cardWidgetKey,
      child: Padding(
        padding: const EdgeInsets.all(LayoutConstants.spacingMedium),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: <Widget>[
            const SettingsCardHeader(
              icon: Icons.record_voice_over_outlined,
              title: StringConstants.voiceResponsesTitle,
            ),
            const SizedBox(height: LayoutConstants.spacingSmall),
            for (final TtsResponseMode mode in TtsResponseMode.values)
              RadioListTile<TtsResponseMode>(
                key: tileKey(mode),
                dense: true,
                contentPadding: EdgeInsets.zero,
                value: mode,
                groupValue: selectedMode,
                title: Text(mode.displayName),
                subtitle: Text(
                  mode.description,
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
                onChanged: (TtsResponseMode? nextMode) {
                  if (nextMode != null) {
                    onSelectMode(nextMode);
                  }
                },
              ),
          ],
        ),
      ),
    );
  }
}
